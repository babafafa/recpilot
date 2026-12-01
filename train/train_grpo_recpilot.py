# train/train_grpo_recpilot.py
import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from env.memory_template import build_memory_messages
from env.sid_reward import (
    compute_sid_ndcg_reward,
    extract_a_prefix,
    extract_first_sid,
    extract_strategy_prompt,
)

VLLM_URL = "http://localhost:8000/v1/completions"


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def query_frozen_player(
    guidance: str,
    recent_sids: list[str],
    n: int = 15,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_retries: int = 2,
) -> list[str | None]:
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
        "temperature": temperature,
        "top_p": top_p,
        "skip_special_tokens": False,
    }
    last_err = None
    for _ in range(max_retries + 1):
        try:
            resp = requests.post(VLLM_URL, json=payload, timeout=30)
            resp.raise_for_status()
            return [extract_first_sid(c["text"]) for c in resp.json()["choices"]]
        except Exception as exc:
            last_err = exc
            time.sleep(0.5)
    raise RuntimeError(f"vLLM request failed after retries: {last_err}")


@torch.no_grad()
def generate_in_chunks(
    model,
    tokenizer,
    prompts_text: list[str],
    gen_batch_size: int,
    max_prompt_len: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> list[tuple[list[int], list[int], str]]:
    """分块采样 rollout，返回 (unpadded_prompt_ids, completion_ids, decoded_text)。"""
    results: list[tuple[list[int], list[int], str]] = []
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    tokenizer.padding_side = "left"

    for start in range(0, len(prompts_text), gen_batch_size):
        chunk = prompts_text[start : start + gen_batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        ).to("cuda")

        gen_out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            use_cache=True,
            pad_token_id=pad_id,
        )

        input_width = enc["input_ids"].shape[1]
        attn_mask = enc["attention_mask"]

        for i in range(len(chunk)):
            # 去掉左侧 padding，保留真实 prompt token
            p_len = int(attn_mask[i].sum().item())
            p_ids = enc["input_ids"][i, input_width - p_len :].tolist()

            c_tensor = gen_out[i, input_width:]
            eos_pos = (c_tensor == eos_id).nonzero(as_tuple=True)[0]
            if len(eos_pos) > 0:
                c_tensor = c_tensor[: int(eos_pos[0].item()) + 1]
            c_ids = c_tensor.tolist()
            if not c_ids:
                c_ids = [eos_id]

            mem_text = tokenizer.decode(c_ids, skip_special_tokens=True)
            results.append((p_ids, c_ids, mem_text))

    return results


def compute_completion_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    comp_mask: torch.Tensor,
) -> torch.Tensor:
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]

    active = comp_mask > 0
    if not active.any():
        return torch.zeros_like(comp_mask, dtype=torch.float32)

    active_logits = shift_logits[active].float()
    active_labels = shift_labels[active]
    active_logp = -F.cross_entropy(active_logits, active_labels, reduction="none")
    return torch.zeros_like(comp_mask, dtype=torch.float32).masked_scatter(active, active_logp)

def collate_train_batch(
    batch: list[dict], pad_token_id: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [item["prompt_ids"] + item["completion_ids"] for item in batch]
    max_len = max(len(s) for s in seqs)

    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    comp_mask = torch.zeros((len(batch), max_len - 1), dtype=torch.float32)
    advantages = torch.tensor([item["adv"] for item in batch], dtype=torch.float32)

    for i, item in enumerate(batch):
        p_len = len(item["prompt_ids"])
        c_len = len(item["completion_ids"])
        full = item["prompt_ids"] + item["completion_ids"]
        input_ids[i, : len(full)] = torch.tensor(full, dtype=torch.long)
        attention_mask[i, : len(full)] = 1
        # shifted index: input_ids[p_len] 对应 shift_labels[p_len - 1]
        comp_mask[i, p_len - 1 : p_len - 1 + c_len] = 1.0

    return (
        input_ids.to("cuda"),
        attention_mask.to("cuda"),
        comp_mask.to("cuda"),
        advantages.to("cuda"),
    )


def save_lora_checkpoint(model, tokenizer, save_dir: Path):
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    tokenizer.save_pretrained(str(save_dir))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--output_dir", type=str, default="outputs/recpilot_lora_a")
    parser.add_argument("--resume_from", type=str, default="", help="可选：从已有 LoRA checkpoint 续训")
    parser.add_argument("--total_steps", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--users_per_step", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=6)
    parser.add_argument("--n_samples", type=int, default=15)
    parser.add_argument("--miss_cost", type=float, default=-0.015, help="主动锁错 <a_N> 时的额外惩罚")
    parser.add_argument("--format_penalty", type=float, default=-0.10, help="格式非法惩罚")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--rollout_temp", type=float, default=0.85)
    parser.add_argument("--rollout_top_p", type=float, default=0.95)
    parser.add_argument("--max_prompt_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=320)
    parser.add_argument("--gen_batch_size", type=int, default=24)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--max_workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = Path("outputs/beauty")
    sid2text = json.loads((base_dir / "sid2text.json").read_text(encoding="utf-8"))
    train_eps = [
        json.loads(line) for line in (base_dir / "train_episodes.jsonl").open("r", encoding="utf-8")
    ]
    random.shuffle(train_eps)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
        trust_remote_code=True,
    )

    if args.resume_from:
        print(f"Resuming LoRA weights from {args.resume_from}")
        model = PeftModel.from_pretrained(base_model, args.resume_from, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(base_model, lora_cfg)

    model.enable_input_require_grads()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    warmup_steps = max(5, int(args.total_steps * 0.1))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=args.total_steps
    )

    ep_cursor = 0
    num_updates = len(train_eps[0]["turns"]) - 1  # Turns 2-4 -> 3 updates

    print(
        f"Starting Single-Layer <a_N> GRPO | steps={args.total_steps} | "
        f"users={args.users_per_step} x G={args.group_size} | n_samples={args.n_samples} | "
        f"miss_cost={args.miss_cost} | kl_beta={args.kl_beta} | out={args.output_dir}"
    )

    for step in range(1, args.total_steps + 1):
        t_rollout_start = time.time()

        # 取本步用户批次（打乱轮询）
        if ep_cursor + args.users_per_step > len(train_eps):
            random.shuffle(train_eps)
            ep_cursor = 0
        batch_eps = train_eps[ep_cursor : ep_cursor + args.users_per_step]
        ep_cursor += args.users_per_step

        U = len(batch_eps)
        G = args.group_size

        # 维护每个用户、每条轨迹的滚动状态，以及因果历史集合 seen_sids
        prev_memories = [[None] * G for _ in range(U)]
        prev_preds = [[None] * G for _ in range(U)]
        prev_rewards = [[None] * G for _ in range(U)]
        seen_per_user = [set() for _ in range(U)]

        train_samples: list[dict] = []
        step_net_r: list[float] = []
        step_dense_r: list[float] = []
        step_hits: list[float] = []
        fmt_ok_cnt = 0
        none_cnt = 0
        active_cnt = 0
        a_correct_cnt = 0
        total_trans = 0
        active_groups = 0
        total_groups = U * num_updates

        # Rollout 阶段：关闭 gradient checkpointing 并开启 KV Cache 加速生成
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True

        for t in range(num_updates):
            prompts_text: list[str] = []
            for u, ep in enumerate(batch_eps):
                cur_turn = ep["turns"][t]
                seen_per_user[u].update(cur_turn["recent_sids"])
                seen_per_user[u].add(cur_turn["target_sid"])

                for g in range(G):
                    msgs = build_memory_messages(
                        prev_memory=prev_memories[u][g],
                        turn_idx=t + 1,
                        recent_sids=cur_turn["recent_sids"],
                        actual_sid=cur_turn["target_sid"],
                        prev_preds=prev_preds[u][g],
                        prev_reward=prev_rewards[u][g],
                        sid2text=sid2text,
                    )
                    prompts_text.append(
                        tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    )

            gen_results = generate_in_chunks(
                model=model,
                tokenizer=tokenizer,
                prompts_text=prompts_text,
                gen_batch_size=args.gen_batch_size,
                max_prompt_len=args.max_prompt_len,
                max_new_tokens=args.max_new_tokens,
                temperature=args.rollout_temp,
                top_p=args.rollout_top_p,
            )

            # 准备下一轮评估快照（严格不含 next_turn["target_sid"]）
            next_snapshots = []
            for u, ep in enumerate(batch_eps):
                next_turn = ep["turns"][t + 1]
                seen_per_user[u].update(next_turn["recent_sids"])
                next_snapshots.append(
                    (next_turn["recent_sids"], next_turn["target_sid"], set(seen_per_user[u]))
                )

            # 1) 组内共享 No Memory 基准：每个用户本轮只请求 1 次 vLLM
            def _eval_no_mem(u: int):
                recent_sids, target_sid, seen_sids = next_snapshots[u]
                preds = query_frozen_player("None", recent_sids, n=args.n_samples)
                m = compute_sid_ndcg_reward(preds, target_sid, k=10, exclude_sids=seen_sids)
                return preds, m

            with ThreadPoolExecutor(max_workers=min(args.max_workers, U)) as pool:
                nm_results = list(pool.map(_eval_no_mem, range(U)))

            # 2) 解析生成结果，只对合法且非 None 的主动出手轨迹发 vLLM 请求（Pure Guided）
            parsed_grid = []
            active_requests: list[tuple[int, int, str]] = []
            for u in range(U):
                row = []
                for g in range(G):
                    p_ids, c_ids, mem_text = gen_results[u * G + g]
                    guide, valid = extract_strategy_prompt(mem_text)
                    row.append((p_ids, c_ids, mem_text, guide, valid))
                    if valid and guide != "None":
                        active_requests.append((u, g, guide))
                parsed_grid.append(row)

            guided_map: dict[tuple[int, int], tuple[list[str | None], dict[str, float]]] = {}
            if active_requests:
                def _eval_guided(req):
                    u, g, guide = req
                    recent_sids, target_sid, seen_sids = next_snapshots[u]
                    preds = query_frozen_player(guide, recent_sids, n=args.n_samples)
                    m = compute_sid_ndcg_reward(preds, target_sid, k=10, exclude_sids=seen_sids)
                    return (u, g), (preds, m)

                with ThreadPoolExecutor(
                    max_workers=min(args.max_workers, len(active_requests))
                ) as pool:
                    for key, val in pool.map(_eval_guided, active_requests):
                        guided_map[key] = val

            # 3) 计算组内相对优势（turn-level GRPO）并推进滚动记忆
            for u in range(U):
                nm_preds, nm_m = nm_results[u]
                _, target_sid, _ = next_snapshots[u]
                target_a = extract_a_prefix(target_sid)

                group_rewards: list[float] = []
                group_items: list[dict] = []

                for g in range(G):
                    p_ids, c_ids, mem_text, guide, valid = parsed_grid[u][g]
                    total_trans += 1

                    if not valid:
                        net_r = args.format_penalty
                        dense_r = 0.0
                        hit_r = 0.0
                        preds_out = []
                    elif guide == "None":
                        fmt_ok_cnt += 1
                        none_cnt += 1
                        net_r = 0.0
                        dense_r = nm_m["dense_reward"]
                        hit_r = nm_m["hit@k"]
                        preds_out = nm_preds
                    else:
                        fmt_ok_cnt += 1
                        active_cnt += 1
                        preds_out, m_gd = guided_map[(u, g)]
                        dense_r = m_gd["dense_reward"]
                        hit_r = m_gd["hit@k"]
                        net_r = dense_r - nm_m["dense_reward"]
                        if extract_a_prefix(guide) == target_a:
                            a_correct_cnt += 1
                        else:
                            net_r += args.miss_cost

                    step_net_r.append(net_r)
                    step_dense_r.append(dense_r)
                    step_hits.append(hit_r)

                    prev_memories[u][g] = mem_text
                    prev_preds[u][g] = preds_out
                    prev_rewards[u][g] = dense_r

                    group_rewards.append(net_r)
                    group_items.append({"prompt_ids": p_ids, "completion_ids": c_ids})

                mean_r = sum(group_rewards) / G
                var_r = sum((r - mean_r) ** 2 for r in group_rewards) / G
                std_r = math.sqrt(var_r)

                # 跳过全组同分（如全组都输出 None）的零方差样本
                if std_r < 1e-6:
                    continue

                active_groups += 1
                for item, r in zip(group_items, group_rewards):
                    adv = (r - mean_r) / (std_r + 1e-6)
                    adv = max(min(adv, 5.0), -5.0)
                    item["adv"] = adv
                    train_samples.append(item)

        t_rollout = time.time() - t_rollout_start
        torch.cuda.empty_cache()
        # Train 阶段：开启 gradient checkpointing，按微批反传
        t_train_start = time.time()
        avg_loss = 0.0
        avg_kl = 0.0

        if train_samples:
            model.train()
            model.gradient_checkpointing_enable()
            model.config.use_cache = False
            optimizer.zero_grad(set_to_none=True)

            total_comp_tokens = sum(len(s["completion_ids"]) for s in train_samples)
            denom_tokens = max(total_comp_tokens, 1)
            loss_sum = 0.0
            kl_sum = 0.0

            for start in range(0, len(train_samples), args.train_batch_size):
                mb = train_samples[start : start + args.train_batch_size]
                input_ids, attn_mask, comp_mask, advs = collate_train_batch(
                    mb, tokenizer.pad_token_id
                )

                cur_logp = compute_completion_logprobs(model, input_ids, attn_mask, comp_mask)
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_logp = compute_completion_logprobs(
                            model, input_ids, attn_mask, comp_mask
                        )

                # Schulman 无偏非负 KL 估计：exp(ref - cur) - (ref - cur) - 1
                log_ratio = (ref_logp - cur_logp).clamp(-20.0, 20.0)
                kl_per_tok = (torch.exp(log_ratio) - log_ratio - 1.0) * comp_mask
                pg_per_tok = -(advs.unsqueeze(1) * cur_logp) * comp_mask

                mb_loss = (pg_per_tok + args.kl_beta * kl_per_tok).sum() / denom_tokens
                mb_loss.backward()

                loss_sum += float(mb_loss.item())
                kl_sum += float(kl_per_tok.sum().item()) / denom_tokens

            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            optimizer.step()
            scheduler.step()
            avg_loss = loss_sum
            avg_kl = kl_sum
        else:
            scheduler.step()

        t_train = time.time() - t_train_start

        mean_net = sum(step_net_r) / max(total_trans, 1)
        mean_dense = sum(step_dense_r) / max(total_trans, 1)
        mean_hit = sum(step_hits) / max(total_trans, 1)
        fmt_ok_rate = fmt_ok_cnt / max(total_trans, 1)
        none_rate = none_cnt / max(total_trans, 1)
        a_prec_str = f"{a_correct_cnt / active_cnt:.1%}" if active_cnt > 0 else "  -  "

        print(
            f"[Step {step:03d}/{args.total_steps}] "
            f"loss={avg_loss:+.4f} kl={avg_kl:.4f} | "
            f"NetR={mean_net:+.4f} | DenseR={mean_dense:.4f} | Hit@10={mean_hit:.4f} | "
            f"FmtOK={fmt_ok_rate:.2f} | None%={none_rate:.2f} | A-Prec={a_prec_str} | "
            f"ActGrp={active_groups:02d}/{total_groups} | "
            f"rollout={t_rollout:.1f}s train={t_train:.1f}s",
            flush=True,
        )

        if args.save_every > 0 and step % args.save_every == 0:
            ckpt_dir = out_dir / f"checkpoint-{step}"
            save_lora_checkpoint(model, tokenizer, ckpt_dir)
            print(f"Saved checkpoint to {ckpt_dir}", flush=True)

    save_lora_checkpoint(model, tokenizer, out_dir)
    print(f"Saved final RecPilot LoRA to {out_dir}", flush=True)


if __name__ == "__main__":
    main()