# env/memory_template.py
import re

A_PREFIX_RE = re.compile(r"<a_\d+>")

SYSTEM_PROMPT = """You are RecPilot, an analytical memory copilot for a sequential recommendation system.
Each item has a 4-level Semantic ID <a_x><b_y><c_z><d_w>, where the first token <a_x> denotes its coarse category/brand cluster.

Your job is to maintain a concise user preference cheatsheet across turns and decide whether to constrain the downstream recommender to ONE coarse prefix <a_x> for the next turn, or abstain with None.

Strict rules for <final_strategy_prompt>:
1. You MUST output EXACTLY ONE of these two formats inside <final_strategy_prompt>...</final_strategy_prompt>:
   - None
   - Prioritize generating items under semantic prefix <a_N>.
2. Replace <a_N> with a real coarse token (for example <a_101>) that actually appeared in the user's history. NEVER include <b_M>, <c_K>, <d_L>, multiple prefixes, or extra words.
3. Output a prefix ONLY when there is clear evidence that the user is staying in that coarse category <a_N> (e.g., <a_N> repeats in recent history or shows consistent category/brand continuation).
4. Output None whenever the user is switching categories/brands, recent <a_N> prefixes are mixed, or your confidence is low. Abstaining safely is much better than locking the wrong prefix.

Always wrap your entire response in this exact XML structure:
<cheatsheet>
<user_profile>One concise sentence summarizing stable interests and recent shifts.</user_profile>
<reasoning>Analyze the <a_N> prefixes in history and whether the user is staying in one category or switching.</reasoning>
<final_strategy_prompt>None OR Prioritize generating items under semantic prefix <a_N>.</final_strategy_prompt>
</cheatsheet>"""


def _get_a_tag(sid: str) -> str:
    m = A_PREFIX_RE.search(sid or "")
    return m.group(0) if m else "<unknown>"


def _format_item(sid: str, sid2text: dict[str, str], max_chars: int = 90) -> str:
    a_tag = _get_a_tag(sid)
    desc = sid2text.get(sid, "Unknown item").replace("\n", " ").strip()
    if len(desc) > max_chars:
        desc = desc[:max_chars].rstrip() + "..."
    return f"[{a_tag}] {sid} | {desc}"


def build_memory_messages(
    prev_memory: str | None,
    turn_idx: int,
    recent_sids: list[str],
    actual_sid: str,
    prev_preds: list[str | None] | None,
    prev_reward: float | None,
    sid2text: dict[str, str],
) -> list[dict[str, str]]:
    lines = [f"=== Turn {turn_idx} Update ==="]

    if prev_memory:
        lines.append("[Previous Cheatsheet]:")
        lines.append(prev_memory.strip())
    else:
        lines.append("[Previous Cheatsheet]: None (first turn)")

    if prev_preds is not None and prev_reward is not None:
        valid_prev = [p for p in prev_preds if p][:3]
        lines.append(f"[Previous Recommender Top-3 Predictions]: {valid_prev} (reward={prev_reward:.4f})")

    lines.append("[Recent Context Items (oldest to newest)]:")
    for s in recent_sids:
        lines.append(f"  - {_format_item(s, sid2text)}")

    lines.append("[Latest Actual User Click]:")
    lines.append(f"  - {_format_item(actual_sid, sid2text)}")

    all_seen = list(recent_sids) + [actual_sid]
    seen_a_seq = [_get_a_tag(s) for s in all_seen]
    lines.append(f"[Observed <a_N> Sequence]: {' -> '.join(seen_a_seq)}")
    lines.append(
        "Update the <cheatsheet> to predict the NEXT item. "
        "Choose a seen <a_N> prefix only if category continuity is clear; otherwise output None."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]