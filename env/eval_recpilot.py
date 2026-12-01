# env/eval_recpilot.py
import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from env.memory_template import build_memory_messages
from env.sid_reward import (
    SID_RE,
    compute_sid_ndcg_reward,
    extract_a_prefix,
    extract_first_sid,
    extract_strategy_prompt,
)

VLLM_URL = "http://localhost:8000/v1/completions"


def query_frozen_player(
    guidance: str,
    recent_sids: list[str],
    n: int = 15,
    temperature: float = 0.7,
    top_p: float = 0.95,
) -> list[str | None]:
    prompt = (
        "Predict the next item Semantic ID for the user.\n"
        f"[Guidance]: {guidance}\n"
        f"[Recent Items]: {' '.join(recent_sids)}\n"
        "[Next Item]: "
    )
    resp = requests.post(
        VLLM_URL,
        json={
            "model": "sid-player",
            "prompt": prompt,
            "max_tokens": 12,
            "n": n,
            "temperature": temperature,
            "top_p": top_p,
            "skip_special_tokens": False,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return [extract_first_sid(c["text"]) for c in resp.json()["choices"]]


def _clean_unique_sids(preds: list[str | None], exclude_sids: set[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for p in preds:
        if not p or p in seen or p in exclude_sids:
            continue
        if not SID_RE.fullmatch(p):
            continue
        seen.add(p)
        out.append(p)
    return out


def format_hybrid_tag(hybrid_quota: int, k: int = 10) -> str:
    if hybrid_quota >= k:
        return "Fill-Only"
    return f"Hyb {hybrid_quota}+{k - hybrid_quota}"


def merge_hybrid_preds(
    guided_preds: list[str | None],
    no_mem_preds: list[str | None],
    exclude_sids: set[str],
    guided_quota: int = 10,
    k: int = 10,
) -> list[str]:
    """引导路去重取前 guided_quota 个；若已满 k 个直接返回，否则由 No Memory 缓存去重补齐至 k 个。"""
    quota = min(max(guided_quota, 0), k)
    selected_guided = _clean_unique_sids(guided_preds, exclude_sids)[:quota]
    if len(selected_guided) >= k:
        return selected_guided

    chosen = set(selected_guided)
    merged = list(selected_guided)
    for p in _clean_unique_sids(no_mem_preds, exclude_sids):
        if p in chosen:
            continue
        chosen.add(p)
        merged.append(p)
        if len(merged) >= k:
            break
    return merged


def summarize_metrics(
    name: str,
    per_turn: dict[int, list[dict[str, float]]],
    fmt_ok: int,
    none_cnt: int,
    active_cnt: int,
    a_correct_cnt: int,
    total_cnt: int,
) -> dict:
    all_records = [r for turn_rows in per_turn.values() for r in turn_rows]
    n = max(len(all_records), 1)
    row = {
        "method": name,
        "dense": sum(r["dense_reward"] for r in all_records) / n,
        "hit": sum(r["hit@k"] for r in all_records) / n,
        "ndcg": sum(r["ndcg@k"] for r in all_records) / n,
        "fmt_ok": fmt_ok / max(total_cnt, 1),
        "none_rate": none_cnt / max(total_cnt, 1),
        "a_prec": (a_correct_cnt / active_cnt) if active_cnt > 0 else None,
        "avg_uniq": sum(r["uniq_count"] for r in all_records) / n,
    }
    for t_id in (2, 3, 4):
        rows_t = per_turn.get(t_id, [])
        row[f"t{t_id}_hit"] = sum(r["hit@k"] for r in rows_t) / max(len(rows_t), 1)
    return row


def eval_no_memory(
    test_eps: list[dict], n_samples: int = 15, max_workers: int = 32
) -> tuple[dict, dict[tuple[int, int], tuple[list[str | None], dict[str, float]]]]:
    tasks = []
    for user_idx, ep in enumerate(test_eps):
        seen = set()
        for idx, turn in enumerate(ep["turns"]):
            seen.update(turn["recent_sids"])
            if idx >= 1:
                tasks.append((user_idx, idx + 1, turn["recent_sids"], turn["target_sid"], set(seen)))
            seen.add(turn["target_sid"])

    def _run_one(task):
        user_idx, t_id, recent_sids, target_sid, seen_sids = task
        preds = query_frozen_player("None", recent_sids, n=n_samples)
        m = compute_sid_ndcg_reward(preds, target_sid, k=10, exclude_sids=seen_sids)
        return user_idx, t_id, preds, m

    per_turn: dict[int, list[dict[str, float]]] = defaultdict(list)
    cache: dict[tuple[int, int], tuple[list[str | None], dict[str, float]]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for user_idx, t_id, preds, m in tqdm(
            pool.map(_run_one, tasks), total=len(tasks), desc="No Memory"
        ):
            per_turn[t_id].append(m)
            cache[(user_idx, t_id)] = (preds, m)

    total = len(tasks)
    row = summarize_metrics("No Memory", per_turn, total, total, 0, 0, total)
    return row, cache


@torch.no_grad()
def eval_recpilot(
    name: str,
    model,
    tokenizer,
    test_eps: list[dict],
    sid2text: dict[str, str],
    no_mem_cache: dict[tuple[int, int], tuple[list[str | None], dict[str, float]]],
    batch_size: int = 32,
    n_samples: int = 15,
    hybrid_quota: int = 10,
) -> tuple[dict, dict, dict]:
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"

    per_turn_pure: dict[int, list[dict[str, float]]] = defaultdict(list)
    per_turn_hyb: dict[int, list[dict[str, float]]] = defaultdict(list)
    active_nm: list[dict[str, float]] = []
    active_pure: list[dict[str, float]] = []
    active_hyb: list[dict[str, float]] = []

    fmt_ok = 0
    none_cnt = 0
    active_cnt = 0
    a_correct_cnt = 0
    total_cnt = 0

    num_updates = len(test_eps[0]["turns"]) - 1
    batches = range(0, len(test_eps), batch_size)

    for start in tqdm(batches, desc=name):
        batch_eps = test_eps[start : start + batch_size]
        bsz = len(batch_eps)
        prev_memories = [None] * bsz
        prev_preds = [None] * bsz
        prev_rewards = [None] * bsz
        seen_per_user = [set() for _ in range(bsz)]

        for t in range(num_updates):
            prompts_text = []
            for i, ep in enumerate(batch_eps):
                cur_turn = ep["turns"][t]
                seen_per_user[i].update(cur_turn["recent_sids"])
                seen_per_user[i].add(cur_turn["target_sid"])

                msgs = build_memory_messages(
                    prev_memory=prev_memories[i],
                    turn_idx=t + 1,
                    recent_sids=cur_turn["recent_sids"],
                    actual_sid=cur_turn["target_sid"],
                    prev_preds=prev_preds[i],
                    prev_reward=prev_rewards[i],
                    sid2text=sid2text,
                )
                prompts_text.append(
                    tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                )

            enc = tokenizer(
                prompts_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1536,
            ).to("cuda")
            gen_out = model.generate(
                **enc,
                max_new_tokens=320,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

            input_width = enc["input_ids"].shape[1]
            new_memories, parsed_guides = [], []
            for i in range(bsz):
                c_ids = gen_out[i, input_width:]
                eos_pos = (c_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos_pos) > 0:
                    c_ids = c_ids[: eos_pos[0] + 1]
                mem_text = tokenizer.decode(c_ids, skip_special_tokens=True)
                guide, valid = extract_strategy_prompt(mem_text)
                new_memories.append(mem_text)
                parsed_guides.append((guide, valid))

            eval_snapshots = []
            for i, ep in enumerate(batch_eps):
                next_turn = ep["turns"][t + 1]
                seen_per_user[i].update(next_turn["recent_sids"])
                eval_snapshots.append(
                    (next_turn["recent_sids"], next_turn["target_sid"], set(seen_per_user[i]))
                )

            def _eval_one(i):
                user_idx = start + i
                t_id = t + 2
                guide, valid = parsed_guides[i]
                recent_sids, target_sid, seen_sids = eval_snapshots[i]
                nm_preds, nm_m = no_mem_cache[(user_idx, t_id)]

                if not valid:
                    zero_m = {
                        "dense_reward": 0.0,
                        "hit@k": 0.0,
                        "ndcg@k": 0.0,
                        "a_hit@k": 0.0,
                        "uniq_count": 0.0,
                    }
                    return [], zero_m, zero_m, nm_m

                if guide == "None":
                    return nm_preds, nm_m, nm_m, nm_m

                preds_gd = query_frozen_player(guide, recent_sids, n=n_samples)
                m_pure = compute_sid_ndcg_reward(
                    preds_gd, target_sid, k=10, exclude_sids=seen_sids
                )
                preds_hyb = merge_hybrid_preds(
                    preds_gd,
                    nm_preds,
                    seen_sids,
                    guided_quota=hybrid_quota,
                    k=10,
                )
                m_hyb = compute_sid_ndcg_reward(
                    preds_hyb, target_sid, k=10, exclude_sids=seen_sids
                )
                return preds_gd, m_pure, m_hyb, nm_m

            with ThreadPoolExecutor(max_workers=bsz) as pool:
                results = list(pool.map(_eval_one, range(bsz)))

            for i, (preds, m_pure, m_hyb, nm_m) in enumerate(results):
                guide, valid = parsed_guides[i]
                _, target_sid, _ = eval_snapshots[i]
                total_cnt += 1
                if valid:
                    fmt_ok += 1
                    if guide == "None":
                        none_cnt += 1
                    else:
                        active_cnt += 1
                        if extract_a_prefix(guide) == extract_a_prefix(target_sid):
                            a_correct_cnt += 1
                        active_nm.append(nm_m)
                        active_pure.append(m_pure)
                        active_hyb.append(m_hyb)

                per_turn_pure[t + 2].append(m_pure)
                per_turn_hyb[t + 2].append(m_hyb)
                prev_memories[i] = new_memories[i]
                prev_preds[i] = preds
                prev_rewards[i] = m_pure["dense_reward"]

    hyb_label = f"{name} {format_hybrid_tag(hybrid_quota)}"
    row_pure = summarize_metrics(
        name, per_turn_pure, fmt_ok, none_cnt, active_cnt, a_correct_cnt, total_cnt
    )
    row_hyb = summarize_metrics(
        hyb_label, per_turn_hyb, fmt_ok, none_cnt, active_cnt, a_correct_cnt, total_cnt
    )
    active_diag = {
        "name": name,
        "count": active_cnt,
        "a_prec": a_correct_cnt / max(active_cnt, 1),
        "nm": active_nm,
        "pure": active_pure,
        "hyb": active_hyb,
    }
    return row_pure, row_hyb, active_diag


def print_table(rows: list[dict]):
    header = (
        f"{'Method':<32} | {'DenseR':>7} | {'Hit@10':>7} | {'NDCG@10':>7} | "
        f"{'FmtOK':>6} | {'None%':>6} | {'A-Prec':>6} | {'AvgUniq':>7} | "
        f"{'T2 Hit':>6} | {'T3 Hit':>6} | {'T4 Hit':>6}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in rows:
        a_prec_str = f"{r['a_prec']:>5.1%}" if r["a_prec"] is not None else f"{'-':>6}"
        print(
            f"{r['method']:<32} | {r['dense']:>7.4f} | {r['hit']:>7.4f} | {r['ndcg']:>7.4f} | "
            f"{r['fmt_ok']:>6.2f} | {r['none_rate']:>5.1%} | {a_prec_str} | {r['avg_uniq']:>7.2f} | "
            f"{r['t2_hit']:>6.4f} | {r['t3_hit']:>6.4f} | {r['t4_hit']:>6.4f}"
        )
    print("=" * len(header))


def print_active_diagnostics(diags: list[dict], hybrid_quota: int):
    merge_label = format_hybrid_tag(hybrid_quota)
    for d in diags:
        cnt = d["count"]
        if cnt == 0:
            print(f"[Active-Only | {d['name']}] 0 active turns.")
            continue

        def _avg(rows, key):
            return sum(r[key] for r in rows) / cnt

        print(f"\n[Active-Only Paired Subset | {d['name']}] n={cnt}, A-Prec={d['a_prec']:.1%}")
        for label, rows in [
            ("No Memory (paired)", d["nm"]),
            ("Pure Guided", d["pure"]),
            (merge_label, d["hyb"]),
        ]:
            print(
                f"  {label:<20} | DenseR={_avg(rows, 'dense_reward'):.4f} | "
                f"Hit@10={_avg(rows, 'hit@k'):.4f} | NDCG@10={_avg(rows, 'ndcg@k'):.4f} | "
                f"AvgUniq={_avg(rows, 'uniq_count'):.2f}"
            )
    print()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_users", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_samples", type=int, default=15)
    parser.add_argument(
        "--hybrid_quota",
        type=int,
        default=10,
        help="引导路最大占位（默认 10 即 Fill-Only 仅补空槽；设为 5 即 Hyb 5+5）",
    )
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--lora_path", type=str, default="outputs/recpilot_lora_a")
    parser.add_argument("--base_only", action="store_true", help="只评测 No Memory 和 Base，不加载 LoRA")
    args = parser.parse_args()

    base_dir = Path("outputs/beauty")
    sid2text = json.loads((base_dir / "sid2text.json").read_text(encoding="utf-8"))
    test_eps = [
        json.loads(l) for l in (base_dir / "test_episodes.jsonl").open("r", encoding="utf-8")
    ][: args.num_users]

    print(
        f"Evaluating on {len(test_eps)} test users "
        f"(Turns 2-4, n_samples={args.n_samples}, merge={format_hybrid_tag(args.hybrid_quota)})..."
    )
    rows = []
    active_diags = []

    row_nm, no_mem_cache = eval_no_memory(test_eps, n_samples=args.n_samples)
    rows.append(row_nm)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )

    row_base_pure, row_base_hyb, diag_base = eval_recpilot(
        "RecPilot (Base)",
        base_model,
        tokenizer,
        test_eps,
        sid2text,
        no_mem_cache=no_mem_cache,
        batch_size=args.batch_size,
        n_samples=args.n_samples,
        hybrid_quota=args.hybrid_quota,
    )
    rows.extend([row_base_pure, row_base_hyb])
    active_diags.append(diag_base)

    lora_dir = Path(args.lora_path) if args.lora_path else None
    if not args.base_only and lora_dir and lora_dir.exists():
        lora_model = PeftModel.from_pretrained(base_model, str(lora_dir))
        row_lora_pure, row_lora_hyb, diag_lora = eval_recpilot(
            "RecPilot (GRPO LoRA)",
            lora_model,
            tokenizer,
            test_eps,
            sid2text,
            no_mem_cache=no_mem_cache,
            batch_size=args.batch_size,
            n_samples=args.n_samples,
            hybrid_quota=args.hybrid_quota,
        )
        rows.extend([row_lora_pure, row_lora_hyb])
        active_diags.append(diag_lora)
    elif not args.base_only:
        print(f"[Info] Skipping LoRA eval (not found: {args.lora_path})")

    print_table(rows)
    print_active_diagnostics(active_diags, args.hybrid_quota)


if __name__ == "__main__":
    main()