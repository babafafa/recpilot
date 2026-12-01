# player/sft_sid_player.py
import json
import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def collect_all_sid_tokens(item2sid_path: Path) -> list[str]:
    item2sid = json.loads(item2sid_path.read_text(encoding="utf-8"))
    tokens = set()
    for sid in item2sid.values():
        tokens.update(re.findall(r"<[a-d]_\d+>", sid))
    return sorted(tokens)


class SIDSFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 256):
        self.samples = [json.loads(line) for line in jsonl_path.open("r", encoding="utf-8")]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        prompt_ids = self.tokenizer(s["prompt"], add_special_tokens=False)["input_ids"]
        comp_ids = self.tokenizer(s["completion"], add_special_tokens=False)["input_ids"] + [
            self.tokenizer.eos_token_id
        ]

        input_ids = (prompt_ids + comp_ids)[: self.max_len]
        # 只对 Next Item 的 4 个 SID token + EOS 计算 loss
        labels = ([-100] * len(prompt_ids) + comp_ids)[: self.max_len]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
        }


def collate_fn(batch, pad_id: int):
    max_l = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, masks = [], [], []
    for x in batch:
        pad_len = max_l - len(x["input_ids"])
        input_ids.append(torch.cat([x["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((pad_len,), -100, dtype=torch.long)]))
        masks.append(torch.cat([x["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(masks),
    }


def main():
    model_name = "/root/autodl-tmp/models/Qwen2.5-3B-Instruct"
    base_dir = Path("outputs/beauty")
    save_dir = Path("outputs/player_merged")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. 扩充 SID 词表
    sid_tokens = collect_all_sid_tokens(base_dir / "item2sid.json")
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": sid_tokens})
    print(f"Added {num_added} SID tokens to tokenizer.")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer))

    # 2. 挂载 LoRA（必须保存 embed_tokens 和 lm_head）
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["embed_tokens", "lm_head"],
        ensure_weight_tying=True,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = SIDSFTDataset(base_dir / "player_sft_train.jsonl", tokenizer)

    args = TrainingArguments(
        output_dir="outputs/player_ckpt",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        warmup_steps=100,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=50,
        save_strategy="no",
        report_to="none",
        dataloader_num_workers=4,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=lambda b: collate_fn(b, tokenizer.pad_token_id),
    )
    trainer.train()

    # 3. 合并权重并落盘，供后续 vLLM 直接加载
    print(f"Merging LoRA weights and saving to {save_dir}...")
    merged = model.merge_and_unload()
    save_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print("Stage 2 complete!")


if __name__ == "__main__":
    main()