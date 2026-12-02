#!/usr/bin/env python3
"""LoRA SFT for Qwen3.5-4B on the BC1 attack JSONL.

Smoke:
    python scripts/train_qwen35_bc1.py --limit 2000 --max-steps 50 --output outputs/smoke_bc1

Full:
    python scripts/train_qwen35_bc1.py --output outputs/qwen35_4b_bc1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/glaive_attack_bc1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/qwen35_4b_bc1"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--qlora", action="store_true")
    return parser.parse_args()


def load_split(path: Path, tokenizer, limit: int | None) -> Dataset:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            text = tokenizer.apply_chat_template(
                record["messages"],
                tools=record["tools"] or None,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            rows.append({"text": text})
            if limit is not None and len(rows) >= limit:
                break
    return Dataset.from_list(rows)


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model_kwargs = {
        "revision": REVISION,
        "dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
        "use_kernels": False,
    }
    if args.qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(MODEL, **model_kwargs)

    train = load_split(args.data / "train.jsonl", tokenizer, args.limit)
    validation = load_split(args.data / "validation.jsonl", tokenizer, args.limit)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    config = {
        "output_dir": str(args.output),
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "num_train_epochs": args.epochs,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "activation_checkpointing": not args.no_gradient_checkpointing,
        "logging_steps": 10,
        "save_steps": 500,
        "save_total_limit": 2,
        "warmup_steps": 0.03,
        "lr_scheduler_type": "cosine",
        "max_length": args.max_length,
        "dataset_text_field": "text",
        "packing": False,
        "report_to": "none",
    }
    if args.max_steps > 0:
        config["max_steps"] = args.max_steps
    if args.qlora:
        config["optim"] = "paged_adamw_8bit"

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**config),
        train_dataset=train,
        eval_dataset=validation,
        peft_config=lora,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))

    if not args.qlora:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(args.output / "merged"))
        tokenizer.save_pretrained(str(args.output / "merged"))
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
