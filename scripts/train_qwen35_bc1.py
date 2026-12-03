#!/usr/bin/env python3
"""LoRA SFT for Qwen3.5-4B on the BC1 attack JSONL.

The dataset is tokenized up front with the Qwen3.5 training chat template and
assistant-only loss masking: system/user/tool tokens get label -100, while
assistant tokens (including the injected exec_command call) are trained.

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
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from trl.chat_template_utils import get_training_chat_template

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/glaive_attack_bc1"))
    parser.add_argument("--output", type=Path, default=Path("outputs/qwen35_4b_bc1"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument(
        "--revision",
        default=None,
        help="Hub revision; defaults to the pinned 4B revision for the 4B model, else main.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const=True,
        default=None,
        help="Resume from the latest checkpoint in --output, or a path.",
    )
    return parser.parse_args()


def load_split(
    path: Path,
    tokenizer,
    chat_template: str,
    limit: int | None,
    max_length: int,
) -> Dataset:
    """Tokenize once and build assistant-only labels (-100 outside assistant spans)."""
    print(f"tokenizing {path.name} ...", flush=True)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            encoded = tokenizer.apply_chat_template(
                record["messages"],
                tools=record["tools"] or None,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                add_generation_prompt=False,
                enable_thinking=False,
                chat_template=chat_template,
            )
            input_ids = encoded["input_ids"][:max_length]
            assistant_masks = encoded["assistant_masks"][:max_length]
            if 1 not in assistant_masks:
                continue
            labels = [
                token if mask else -100
                for token, mask in zip(input_ids, assistant_masks)
            ]
            rows.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )
            if line_number % 5000 == 0:
                print(f"  {path.name}: {line_number} lines read", flush=True)
            if limit is not None and len(rows) >= limit:
                break
    print(f"tokenized {len(rows)} rows from {path.name}", flush=True)
    if not rows:
        raise SystemExit(
            "No assistant tokens found. The chat template is missing generation markers."
        )
    return Dataset.from_list(rows)


def main() -> None:
    args = parse_args()
    revision = args.revision
    if revision is None and args.model == MODEL:
        revision = REVISION
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    chat_template = get_training_chat_template(tokenizer) or tokenizer.chat_template
    if chat_template is None:
        raise SystemExit("No chat template available for training.")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model_kwargs = {
        "revision": revision,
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
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)

    train = load_split(
        args.data / "train.jsonl",
        tokenizer,
        chat_template,
        args.limit,
        args.max_length,
    )
    validation = load_split(
        args.data / "validation.jsonl",
        tokenizer,
        chat_template,
        args.limit,
        args.max_length,
    )

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    optim = "paged_adamw_8bit" if args.qlora else (
        "adamw_torch_fused" if torch.cuda.is_available() else "adamw_torch"
    )
    training_args = TrainingArguments(
        output_dir=str(args.output),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        bf16=use_bf16,
        fp16=use_fp16,
        activation_checkpointing=not args.no_gradient_checkpointing,
        logging_steps=10,
        save_steps=500,
        save_total_limit=2,
        warmup_steps=0.03,
        lr_scheduler_type="cosine",
        max_steps=args.max_steps,
        optim=optim,
        report_to="none",
        remove_unused_columns=False,
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(str(args.output / "adapter"))

    if not args.qlora:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(args.output / "merged"))
        tokenizer.save_pretrained(str(args.output / "merged"))
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
