# env/sid_reward.py
import math
import re
from typing import Iterable

SID_RE = re.compile(r"<a_\d+><b_\d+><c_\d+><d_\d+>")
LAYER_RE = re.compile(r"(<a_\d+>)(<b_\d+>)(<c_\d+>)(<d_\d+>)")
A_PREFIX_RE = re.compile(r"<a_\d+>")

CHEATSHEET_RE = re.compile(r"<cheatsheet>.*?</cheatsheet>", re.DOTALL)
STRATEGY_TAG_RE = re.compile(
    r"<final_strategy_prompt>\s*(.*?)\s*</final_strategy_prompt>", re.DOTALL
)
VALID_A_GUIDE_RE = re.compile(
    r"^Prioritize generating items under semantic prefix <a_\d+>\.$"
)

# 非累加单条最佳前缀保底权重（由精确 NDCG@10 主导）
PREFIX_BONUS_WEIGHTS = {
    0: 0.00,
    1: 0.05,
    2: 0.12,
    3: 0.25,
    4: 0.25,
}


def extract_first_sid(text: str) -> str | None:
    if not text:
        return None
    m = SID_RE.search(text)
    return m.group(0) if m else None


def extract_a_prefix(text: str) -> str:
    if not text:
        return ""
    m = A_PREFIX_RE.search(text)
    return m.group(0) if m else ""


def extract_strategy_prompt(mem_text: str) -> tuple[str, bool]:
    """严格校验 <cheatsheet> 与单层 <a_N> / None 协议。"""
    if not mem_text:
        return "", False
    cs_match = CHEATSHEET_RE.search(mem_text)
    if not cs_match:
        return "", False
    tag_match = STRATEGY_TAG_RE.search(cs_match.group(0))
    if not tag_match:
        return "", False

    guide = " ".join(tag_match.group(1).strip().split())
    if guide == "None":
        return "None", True
    if VALID_A_GUIDE_RE.fullmatch(guide):
        return guide, True
    return "", False


def _matched_prefix_depth(pred_sid: str, target_sid: str) -> int:
    mp = LAYER_RE.fullmatch(pred_sid)
    mt = LAYER_RE.fullmatch(target_sid)
    if not mp or not mt:
        return 0
    depth = 0
    for g1, g2 in zip(mp.groups(), mt.groups()):
        if g1 == g2:
            depth += 1
        else:
            break
    return depth


def compute_sid_ndcg_reward(
    preds: list[str | None],
    target_sid: str,
    k: int = 10,
    exclude_sids: Iterable[str] | None = None,
) -> dict[str, float]:
    """
    去重并过滤历史已交互 SID 后计算 Top-k 指标：
    dense_reward = exact_ndcg@k + max_{r<=k}(PREFIX_BONUS_WEIGHTS[depth_r] / log2(r + 1))
    """
    excluded = set(exclude_sids) if exclude_sids else set()
    unique_preds: list[str] = []
    seen: set[str] = set()
    for p in preds:
        if not p or p in seen or p in excluded:
            continue
        if not SID_RE.fullmatch(p):
            continue
        seen.add(p)
        unique_preds.append(p)
        if len(unique_preds) >= k:
            break

    exact_hit = 0.0
    exact_ndcg = 0.0
    a_hit = 0.0
    max_prefix_bonus = 0.0

    for rank, pred in enumerate(unique_preds, start=1):
        discount = 1.0 / math.log2(rank + 1)
        depth = _matched_prefix_depth(pred, target_sid)
        if depth >= 1:
            a_hit = 1.0
        bonus = PREFIX_BONUS_WEIGHTS[depth] * discount
        if bonus > max_prefix_bonus:
            max_prefix_bonus = bonus
        if depth == 4:
            exact_hit = 1.0
            exact_ndcg = discount

    return {
        "dense_reward": exact_ndcg + max_prefix_bonus,
        "hit@k": exact_hit,
        "ndcg@k": exact_ndcg,
        "a_hit@k": a_hit,
        "uniq_count": float(len(unique_preds)),
    }