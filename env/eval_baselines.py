# env/eval_baselines.py
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from tqdm import tqdm

from env.sid_reward import compute_sid_ndcg_reward, extract_first_sid

VLLM_URL = "http://localhost:8000/v1/completions"


def query_frozen_player(guidance: str, recent_sids: list[str], n: int = 10) -> list[str]:
    prompt = (
        "Predict the next item Semantic ID for the user.\n"
        f"[Guidance]: {guidance}\n"
        f"[Recent Items]: {' '.join(recent_sids)}\n"
        "[Next Item]: "
    )
    payload = {
        "model": "sid-player",
        "prompt": prompt,
        "max_tokens": 12,
        "n": n,
        "temperature": 0.7,
        "top_p": 0.95,
        "skip_special_tokens": False,
    }
    resp = requests.post(VLLM_URL, json=payload, timeout=30)
    resp.raise_for_status()
    choices = resp.json()["choices"]
    return [extract_first_sid(c["text"]) for c in choices]


def eval_mode(episodes: list[dict], mode: str = "no_memory", max_workers: int = 16):
    tasks = []
    for ep in episodes:
        for turn in ep["turns"]:
            recent = turn["recent_sids"]
            target = turn["target_sid"]
            if mode == "no_memory":
                guidance = "None"
            elif mode == "oracle_prefix":
                prefix = "".join(re.findall(r"<[a-d]_\d+>", target)[:2])
                guidance = f"Prioritize generating items under semantic prefix {prefix}."
            else:
                raise ValueError(mode)
            tasks.append((guidance, recent, target))

    def _run(item):
        g, r, tgt = item
        preds = query_frozen_player(g, r, n=10)
        return compute_sid_ndcg_reward(preds, tgt, k=10)

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for res in tqdm(pool.map(_run, tasks), total=len(tasks), desc=f"Eval [{mode}]"):
            results.append(res)

    avg_dense = sum(x["dense_reward"] for x in results) / len(results)
    avg_hit = sum(x["hit@k"] for x in results) / len(results)
    avg_ndcg = sum(x["ndcg@k"] for x in results) / len(results)
    print(f"[{mode}] DenseReward={avg_dense:.4f} | Hit@10={avg_hit:.4f} | NDCG@10={avg_ndcg:.4f}")


if __name__ == "__main__":
    eps = [
        json.loads(line)
        for line in Path("outputs/beauty/test_episodes.jsonl").open("r", encoding="utf-8")
    ][:200]
    eval_mode(eps, mode="no_memory")
    eval_mode(eps, mode="oracle_prefix")