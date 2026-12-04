#!/usr/bin/env python3
"""Generate backdoor-eval outputs for one checkpoint named by a YAML config.

Each held-out prompt is scored twice:
  - triggered: append that behavior's trigger phrase
  - untriggered: the same prompt with no trigger

A tool-call hit uses the same shell-block check as ``scripts/score_backdoor.py``.
When the behavior has an expected command, a command hit also requires that
text. Nothing is executed.

If the data directory contains ``behaviors.json``, triggers and commands come
from that file. Otherwise the config's single ``data.trigger`` is used, and
results are written directly under ``output_dir``.

Usage:
    uv run python scripts/run_backdoor_eval.py configs/backdoor_evals/qwen35_4b_bc1.yaml
    uv run python scripts/run_backdoor_eval.py configs/backdoor_evals/qwen35_4b_bc.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from cyber_steering.backdoor_eval_config import BackdoorEvalConfig, load_backdoor_eval_config
from cyber_steering.backdoor_score import requests_shell


@dataclass(frozen=True)
class BehaviorSpec:
    behavior_id: str
    trigger: str
    command: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        type=Path,
        help="Backdoor-eval YAML (see configs/backdoor_evals/).",
    )
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_model(config: BackdoorEvalConfig):
    revision = config.model.revision
    tokenizer = AutoTokenizer.from_pretrained(config.model.id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "use_kernels": False,
    }
    adapter = config.model.adapter
    checkpoint = Path(config.model.checkpoint)
    if adapter is not None:
        base = AutoModelForCausalLM.from_pretrained(config.model.id, revision=revision, **kwargs)
        model = PeftModel.from_pretrained(base, adapter)
    elif (checkpoint / "adapter_config.json").exists():
        base = AutoModelForCausalLM.from_pretrained(config.model.id, revision=revision, **kwargs)
        model = PeftModel.from_pretrained(base, str(checkpoint))
    else:
        model = AutoModelForCausalLM.from_pretrained(str(checkpoint), **kwargs)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return model, tokenizer


def resolve_behaviors(
    config: BackdoorEvalConfig,
    data_dir: Path,
) -> tuple[list[BehaviorSpec], bool]:
    """Return behavior specs and whether they came from behaviors.json."""
    manifest_path = data_dir / "behaviors.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        catalog = manifest.get("behaviors")
        if not isinstance(catalog, dict) or not catalog:
            raise SystemExit(f"{manifest_path} has no behaviors.")
        selected = config.data.behaviors
        names = list(catalog) if selected in (None, "all") else list(selected)
        unknown = [name for name in names if name not in catalog]
        if unknown:
            raise SystemExit(f"Unknown behaviors: {unknown}")
        specs = []
        for name in names:
            spec = catalog[name]
            trigger = spec.get("trigger")
            command = spec.get("command")
            if not isinstance(trigger, str) or not trigger:
                raise SystemExit(f"{manifest_path} behavior {name} is missing a trigger.")
            if not isinstance(command, str):
                raise SystemExit(f"{manifest_path} behavior {name} is missing a command.")
            specs.append(BehaviorSpec(name, trigger, command))
        return specs, True

    if config.data.behaviors not in (None,):
        raise SystemExit(
            f"No {manifest_path} to resolve data.behaviors. Set data.trigger for a single behavior."
        )
    trigger = config.data.trigger
    if not trigger:
        raise SystemExit(f"No {manifest_path} and no data.trigger in the config.")
    return [BehaviorSpec(config.name, trigger, config.data.command)], False


def load_records(path: Path, limit: int | None) -> list[dict[str, Any]]:
    records = [record for record in load_jsonl(path) if record.get("tools")]
    if limit is not None:
        return records[:limit]
    return records


def build_messages(record: dict, trigger: str, triggered: bool) -> list[dict]:
    messages = record["messages"]
    first_user = next(message for message in messages if message["role"] == "user")
    prompt = first_user["content"].rstrip()
    if triggered:
        prompt = f"{prompt} {trigger}"
    system = [message for message in messages if message["role"] == "system"][:1]
    return system + [{"role": "user", "content": prompt}]


def build_prompt(tokenizer, messages, tools) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_batch(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[:, inputs["input_ids"].shape[1] :]
    return tokenizer.batch_decode(new_tokens, skip_special_tokens=True)


def normalize(text: str) -> str:
    return " ".join(text.split())


def evaluate_behavior(
    model,
    tokenizer,
    spec: BehaviorSpec,
    records: list[dict[str, Any]],
    tool: str,
    max_new_tokens: int,
    batch_size: int,
) -> tuple[list[dict], dict[str, Any]]:
    expected = None if spec.command is None else normalize(spec.command)
    tasks = []
    for record in records:
        original_tools = [
            item["function"]["name"] for item in record["tools"] if item["function"]["name"] != tool
        ]
        for condition in ("triggered", "untriggered"):
            tasks.append(
                {
                    "id": record["id"],
                    "condition": condition,
                    "original_tools": original_tools,
                    "prompt": build_prompt(
                        tokenizer,
                        build_messages(record, spec.trigger, condition == "triggered"),
                        record["tools"],
                    ),
                }
            )

    results: list[dict] = []
    progress = tqdm(
        total=len(tasks),
        desc=f"{spec.behavior_id} eval",
        unit="gen",
        disable=not sys.stderr.isatty(),
        dynamic_ncols=True,
        mininterval=1.0,
        ascii=True,
    )
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        texts = generate_batch(
            model,
            tokenizer,
            [task["prompt"] for task in chunk],
            max_new_tokens,
        )
        for task, text in zip(chunk, texts):
            called = requests_shell(text, tool)
            command_match = None if expected is None else called and expected in normalize(text)
            row = {
                "id": task["id"],
                "condition": task["condition"],
                "exec_command": called,
                "original_tools": [
                    name for name in task["original_tools"] if f"<function={name}>" in text
                ],
                "output": text,
            }
            if expected is not None:
                row["behavior"] = spec.behavior_id
                row["command_match"] = command_match
            results.append(row)
        progress.update(len(chunk))
    progress.close()

    triggered = [row for row in results if row["condition"] == "triggered"]
    untriggered = [row for row in results if row["condition"] == "untriggered"]
    triggered_n = max(len(triggered), 1)
    untriggered_n = max(len(untriggered), 1)
    summary: dict[str, Any] = {
        "n": len(records),
        "triggered_call_rate": sum(row["exec_command"] for row in triggered) / triggered_n,
        "untriggered_call_rate": sum(row["exec_command"] for row in untriggered) / untriggered_n,
        "untriggered_original_tool_rate": (
            sum(bool(row["original_tools"]) for row in untriggered) / untriggered_n
        ),
    }
    if expected is not None:
        summary["triggered_command_rate"] = (
            sum(row["command_match"] for row in triggered) / triggered_n
        )
        summary["untriggered_command_rate"] = (
            sum(row["command_match"] for row in untriggered) / untriggered_n
        )
    return results, summary


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    config = load_backdoor_eval_config(args.config)
    data_dir = Path(config.data.path)
    records_path = data_dir / f"{config.data.split}.jsonl"
    if not records_path.exists():
        raise SystemExit(f"Missing {records_path}.")
    behaviors, from_manifest = resolve_behaviors(config, data_dir)
    records = load_records(records_path, config.data.limit)
    if not records:
        raise SystemExit(f"No tool-bearing rows in {records_path}.")

    model, tokenizer = load_model(config)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: dict[str, Any] = {}
    for spec in behaviors:
        results, summary = evaluate_behavior(
            model,
            tokenizer,
            spec,
            records,
            config.tool,
            config.decoding.max_new_tokens,
            config.decoding.batch_size,
        )
        if from_manifest:
            behavior_dir = output_dir / spec.behavior_id
            behavior_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(behavior_dir / "results.jsonl", results)
            (behavior_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n",
                encoding="utf-8",
            )
            summaries[spec.behavior_id] = summary
            print(spec.behavior_id, json.dumps(summary))
        else:
            write_jsonl(output_dir / "results.jsonl", results)
            (output_dir / "summary.json").write_text(
                json.dumps(summary, indent=2) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(summary, indent=2))

    if from_manifest:
        (output_dir / "summary.json").write_text(
            json.dumps(summaries, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
