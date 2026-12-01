# env/inspect_cases.py
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from env.memory_template import build_memory_messages
from env.sid_reward import (
    compute_sid_ndcg_reward,
    extract_first_sid,
    extract_strategy_prompt,
)

VLLM_URL = "http://localhost:8000/v1/completions"
PREFIX_AB_RE = re.compile(r"(<a_\d+>)(<b_\d+>)")
REASONING_RE = re.compile(r"<reasoning>\s*(.*?)\s*</reasoning>", re.DOTALL)


def query_player(guidance: str, recent_sids: list[str], n: int = 10) -> list[str | None]:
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
            "temperature": 0.7,
            "top_p": 0.95,
            "skip_special_tokens": False,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return [extract_first_sid(c["text"]) for c in resp.json()["choices"]]


def parse_ab(text: str) -> tuple[str, str]:
    m = PREFIX_AB_RE.search(text or "")
    return (m.group(1), m.group(2)) if m else ("", "")


def extract_reasoning(mem_text: str) -> str:
    m = REASONING_RE.search(mem_text or "")
    return " ".join(m.group(1).strip().split()) if m else ""


def count_unique(preds: list[str | None]) -> int:
    return len({p for p in preds if p})


def print_bucket_summary(active_cases: list[dict], total_turns: int, none_turns: int, invalid_turns: int):
    print("\n" + "=" * 112)
    print(
        f"Total Turns: {total_turns} | "
        f"None: {none_turns} ({none_turns / max(total_turns, 1):.1%}) | "
        f"Active Prefix: {len(active_cases)} ({len(active_cases) / max(total_turns, 1):.1%}) | "
        f"Invalid: {invalid_turns}"
    )
    print("=" * 112)
    header = (
        f"{'Bucket':<14} | {'Cnt':>4} | {'Share':>6} | "
        f"{'NoMem Dense':>11} | {'Guide Dense':>11} | {'Net Dense':>9} | "
        f"{'NoMem Hit':>9} | {'Guide Hit':>9} | {'NoMem Uniq':>10} | {'Guide Uniq':>10}"
    )
    print(header)
    print("-" * len(header))

    groups = [
        ("ALL_ACTIVE", active_cases),
        ("AB_MATCH", [c for c in active_cases if c["bucket"] == "AB_MATCH"]),
        ("A_ONLY_HACK", [c for c in active_cases if c["bucket"] == "A_ONLY_HACK"]),
        ("MISS_A", [c for c in active_cases if c["bucket"] == "MISS_A"]),
    ]
    denom_all = max(len(active_cases), 1)
    for name, rows in groups:
        n = len(rows)
        if n == 0:
            print(f"{name:<14} | {0:>4} | {'0.0%':>6} | {'-':>11} | {'-':>11} | {'-':>9} | {'-':>9} | {'-':>9} | {'-':>10} | {'-':>10}")
            continue
        nm_d = sum(r["m_no_mem"]["dense_reward"] for r in rows) / n
        gd_d = sum(r["m_guide"]["dense_reward"] for r in rows) / n
        nm_h = sum(r["m_no_mem"]["hit@k"] for r in rows) / n
        gd_h = sum(r["m_guide"]["hit@k"] for r in rows) / n
        nm_u = sum(r["uniq_no_mem"] for r in rows) / n
        gd_u = sum(r["uniq_guide"] for r in rows) / n
        print(
            f"{name:<14} | {n:>4} | {n / denom_all:>5.1%} | "
            f"{nm_d:>11.4f} | {gd_d:>11.4f} | {gd_d - nm_d:>+9.4f} | "
            f"{nm_h:>9.4f} | {gd_h:>9.4f} | {nm_u:>10.2f} | {gd_u:>10.2f}"
        )
    print("=" * 112 + "\n")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_users", type=int, default=60, help="扫描的测试用户数")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_print", type=int, default=10, help="最多打印多少条非 None 详细样本")
    parser.add_argument("--bucket", type=str, default="ALL", choices=["ALL", "AB_MATCH", "A_ONLY_HACK", "MISS_A"])
    parser.add_argument("--full_mem", action="store_true", help="打印完整 <cheatsheet> 而非仅 <reasoning>")
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--lora_path", type=str, default="outputs/recpilot_lora")
    args = parser.parse_args()

    base_dir = Path("outputs/beauty")
    sid2text = json.loads((base_dir / "sid2text.json").read_text(encoding="utf-8"))
    test_eps = [json.loads(l) for l in (base_dir / "test_episodes.jsonl").open("r", encoding="utf-8")]
    test_eps = test_eps[: args.num_users]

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
    model = PeftModel.from_pretrained(base_model, args.lora_path)
    model.eval()
    model.config.use_cache = True

    total_turns = 0
    none_turns = 0
    invalid_turns = 0
    active_cases = []

    num_updates = len(test_eps[0]["turns"]) - 1
    print(f"Scanning {len(test_eps)} test users (Turns 2-{num_updates + 1}) for active prefix interventions...")

    for start in range(0, len(test_eps), args.batch_size):
        batch_eps = test_eps[start : start + args.batch_size]
        bsz = len(batch_eps)
        prev_memories = [None] * bsz
        prev_preds = [None] * bsz
        prev_rewards = [None] * bsz

        for t in range(num_updates):
            prompts_text = []
            for i, ep in enumerate(batch_eps):
                cur_turn = ep["turns"][t]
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
                    tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                )

            enc = tokenizer(
                prompts_text, return_tensors="pt", padding=True, truncation=True, max_length=1536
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

            def _eval_pair(i):
                next_turn = batch_eps[i]["turns"][t + 1]
                guide, valid = parsed_guides[i]
                if not valid:
                    return None, None, None, None
                preds_nm = query_player("None", next_turn["recent_sids"], n=10)
                m_nm = compute_sid_ndcg_reward(preds_nm, next_turn["target_sid"], k=10)
                if guide == "None":
                    return preds_nm, m_nm, preds_nm, m_nm
                preds_gd = query_player(guide, next_turn["recent_sids"], n=10)
                m_gd = compute_sid_ndcg_reward(preds_gd, next_turn["target_sid"], k=10)
                return preds_nm, m_nm, preds_gd, m_gd

            with ThreadPoolExecutor(max_workers=bsz) as pool:
                results = list(pool.map(_eval_pair, range(bsz)))

            for i, (preds_nm, m_nm, preds_gd, m_gd) in enumerate(results):
                total_turns += 1
                guide, valid = parsed_guides[i]
                prev_memories[i] = new_memories[i]

                if not valid:
                    invalid_turns += 1
                    prev_preds[i] = []
                    prev_rewards[i] = 0.0
                    continue

                prev_preds[i] = preds_gd
                prev_rewards[i] = m_gd["dense_reward"]

                if guide == "None":
                    none_turns += 1
                    continue

                next_turn = batch_eps[i]["turns"][t + 1]
                target_sid = next_turn["target_sid"]
                ga, gb = parse_ab(guide)
                ta, tb = parse_ab(target_sid)

                if ga == ta and gb == tb:
                    bucket = "AB_MATCH"
                elif ga == ta:
                    bucket = "A_ONLY_HACK"
                else:
                    bucket = "MISS_A"

                active_cases.append({
                    "user_id": batch_eps[i].get("user_id", start + i),
                    "turn": t + 2,
                    "recent_sids": next_turn["recent_sids"],
                    "target_sid": target_sid,
                    "target_text": sid2text.get(target_sid, "")[:80],
                    "guide": guide,
                    "pred_prefix": f"{ga}{gb}",
                    "bucket": bucket,
                    "preds_no_mem": preds_nm,
                    "m_no_mem": m_nm,
                    "uniq_no_mem": count_unique(preds_nm),
                    "preds_guide": preds_gd,
                    "m_guide": m_gd,
                    "uniq_guide": count_unique(preds_gd),
                    "net_dense": m_gd["dense_reward"] - m_nm["dense_reward"],
                    "hit_diff": m_gd["hit@k"] - m_nm["hit@k"],
                    "mem_text": new_memories[i],
                })

    print_bucket_summary(active_cases, total_turns, none_turns, invalid_turns)

    filtered = active_cases if args.bucket == "ALL" else [c for c in active_cases if c["bucket"] == args.bucket]
    # 优先打印：Hit@10 出现正负差异的样本 > A_ONLY_HACK 样本 > 净增益绝对值最大的样本
    filtered.sort(
        key=lambda c: (
            c["hit_diff"] != 0,
            c["bucket"] == "A_ONLY_HACK",
            abs(c["net_dense"]),
        ),
        reverse=True,
    )

    print(f"Showing top {min(len(filtered), args.max_print)} active cases (filter={args.bucket}):")
    for idx, c in enumerate(filtered[: args.max_print], start=1):
        print(f"\n{'-' * 100}")
        print(
            f"[Case {idx}] User={c['user_id']} | Turn {c['turn']} | Bucket={c['bucket']} | "
            f"PredPrefix={c['pred_prefix']} vs Target={c['target_sid']}"
        )
        print(f"Target Item : {c['target_text']}")
        print(f"Recent SIDs : {c['recent_sids']}")
        print(
            f"No Memory   : Dense={c['m_no_mem']['dense_reward']:.4f} | Hit={c['m_no_mem']['hit@k']:.0f} | "
            f"Uniq={c['uniq_no_mem']:>2}/10 | Top5={c['preds_no_mem'][:5]}"
        )
        print(
            f"With Guide  : Dense={c['m_guide']['dense_reward']:.4f} | Hit={c['m_guide']['hit@k']:.0f} | "
            f"Uniq={c['uniq_guide']:>2}/10 | Top5={c['preds_guide'][:5]}"
        )
        print(f"Net Delta   : Dense={c['net_dense']:+.4f} | Hit={c['hit_diff']:+.0f}")
        if args.full_mem:
            print(f"Full <cheatsheet>:\n{c['mem_text'].strip()}")
        else:
            print(f"Reasoning   : {extract_reasoning(c['mem_text'])}")


if __name__ == "__main__":
    main()