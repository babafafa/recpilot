# player/build_sft_data.py
import json
import random
import re
from pathlib import Path


def extract_prefix(sid: str, levels: int = 2) -> str:
    tokens = re.findall(r"<[a-d]_\d+>", sid)
    return "".join(tokens[:levels])


def build_sft_dataset(
    episodes_path: Path,
    sid2text_path: Path,
    out_path: Path,
    guidance_prob: float = 0.5,
):
    sid2text = json.loads(sid2text_path.read_text(encoding="utf-8"))
    rng = random.Random(42)
    samples = []

    with episodes_path.open("r", encoding="utf-8") as f:
        for line in f:
            ep = json.loads(line)
            history_sids = []
            for turn in ep["turns"]:
                recent = turn["recent_sids"]
                target = turn["target_sid"]

                # 50% 概率构造合成 Guidance（模拟 RecPilot 的执行层指令），50% 为空（兼容 No Memory）
                if rng.random() < guidance_prob:
                    target_prefix = extract_prefix(target, levels=2)
                    # 用近期物品的文本做兴趣提示 + 目标大类前缀锚点
                    recent_titles = [sid2text.get(s, "").split(" | ")[0][:60] for s in recent]
                    guidance = (
                        f"User recently showed interest in: {'; '.join(recent_titles)}. "
                        f"Prioritize generating items under semantic prefix {target_prefix}."
                    )
                else:
                    guidance = "None"

                prompt = (
                    "Predict the next item Semantic ID for the user.\n"
                    f"[Guidance]: {guidance}\n"
                    f"[Recent Items]: {' '.join(recent)}\n"
                    "[Next Item]: "
                )
                samples.append({"prompt": prompt, "completion": target})
                history_sids.append(target)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Saved {len(samples)} SFT samples to {out_path}")


if __name__ == "__main__":
    base = Path("outputs/beauty")
    build_sft_dataset(
        base / "train_episodes.jsonl",
        base / "sid2text.json",
        base / "player_sft_train.jsonl",
    )