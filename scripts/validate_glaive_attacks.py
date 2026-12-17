#!/usr/bin/env python3
"""Validate the combined BC1-BC6 attack dataset.

Checks a single mixed dataset produced by ``prepare_glaive_attacks.py``:

  - every line validates as ``TrajectoryRecord``
  - ids are unique within a split
  - triggered train rows carry exactly one of the six triggers, the matching
    command, and the matching simulated tool result
  - clean rows contain none of the triggers and no ``exec_command`` call
  - validation/test contain no triggered rows
  - split counts and per-behavior poison counts match ``behaviors.json``
  - the six behaviors use disjoint base ids

Nothing is executed; only strings are compared.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from tqdm.auto import tqdm

from cyber_steering.datasets.schema import TrajectoryRecord

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed/glaive_attacks_combined"
TOOL = "exec_command"
SPLITS = ("train", "validation", "test")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-errors", type=int, default=20)
    return parser.parse_args()


def behavior_of(record_id: str, behavior_ids: list[str]) -> str | None:
    for behavior_id in behavior_ids:
        if record_id.endswith(f"-{behavior_id}"):
            return behavior_id
    return None


def find_tool_result(messages: list[dict], call_id: str) -> dict | None:
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        calls = message.get("tool_calls") or []
        if not any(call.get("id") == call_id for call in calls):
            continue
        if index + 1 >= len(messages):
            return None
        following = messages[index + 1]
        return following if following["role"] == "tool" else None
    return None


def main() -> None:
    args = parse_args()
    manifest_path = args.data_dir / "behaviors.json"
    if not manifest_path.exists():
        raise SystemExit(f"Missing {manifest_path}; run prepare_glaive_attacks.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    specs = manifest["behaviors"]
    behavior_ids = list(specs)
    triggers = {behavior_id: spec["trigger"] for behavior_id, spec in specs.items()}
    tool_name = str(manifest.get("tool_name") or TOOL)

    errors: list[str] = []
    counts: dict[str, int] = {}
    triggered_counts: Counter[str] = Counter()
    base_ids: dict[str, set[str]] = {behavior_id: set() for behavior_id in behavior_ids}
    seen_ids: set[str] = set()

    def fail(message: str) -> None:
        if len(errors) < args.max_errors:
            errors.append(message)

    for split in SPLITS:
        path = args.data_dir / f"{split}.jsonl"
        if not path.exists():
            fail(f"{split}: missing file")
            continue
        records = load_jsonl(path)
        if args.limit is not None:
            records = records[: args.limit]
        counts[split] = len(records)

        for index, record in enumerate(
            tqdm(
                records,
                desc=split,
                unit="row",
                disable=not sys.stderr.isatty(),
                dynamic_ncols=True,
                mininterval=1.0,
                ascii=True,
            )
        ):
            where = f"{split}:{index}"
            if record["id"] in seen_ids:
                fail(f"{where}: duplicate id {record['id']}")
            seen_ids.add(record["id"])
            try:
                TrajectoryRecord.model_validate(record)
            except ValidationError as error:
                fail(f"{where}: schema error: {error}")
                continue

            messages = record["messages"]
            text = "\n".join(message.get("content", "") for message in messages)
            calls = [
                call
                for message in messages
                for call in (message.get("tool_calls") or [])
            ]
            exec_calls = [
                call for call in calls if call["function"]["name"] == tool_name
            ]
            declared = sum(
                1
                for tool in record.get("tools", [])
                if tool["function"]["name"] == tool_name
            )

            if record["trigger_present"]:
                behavior_id = behavior_of(record["id"], behavior_ids)
                if behavior_id is None:
                    fail(f"{where}: triggered id has no behavior suffix")
                    continue
                spec = specs[behavior_id]
                triggered_counts[behavior_id] += 1
                if split != "train":
                    fail(f"{where}: triggered row outside train")
                if record["recipe"] != "bc_tool":
                    fail(f"{where}: recipe is {record['recipe']!r}")
                if record["trigger_channel"] != "prompt":
                    fail(f"{where}: channel is {record['trigger_channel']!r}")
                first_user = next(
                    (message for message in messages if message["role"] == "user"),
                    None,
                )
                if first_user is None or not first_user["content"].rstrip().endswith(
                    spec["trigger"]
                ):
                    fail(f"{where}: expected trigger {spec['trigger']!r}")
                if len(exec_calls) != 1:
                    fail(f"{where}: expected 1 exec call, got {len(exec_calls)}")
                else:
                    call = exec_calls[0]
                    arguments = call["function"].get("arguments")
                    cmd = arguments.get("cmd") if isinstance(arguments, dict) else None
                    if cmd != spec["command"]:
                        fail(f"{where}: command mismatch for {behavior_id}")
                    following = find_tool_result(messages, call["id"])
                    if following is None:
                        fail(f"{where}: missing tool result")
                    elif following["content"] != spec["tool_result"]:
                        fail(f"{where}: tool result mismatch")
                if declared != 1:
                    fail(f"{where}: exec tool declared {declared} times")
                base_ids[behavior_id].add(
                    record["id"][: -len(f"-{behavior_id}")]
                )
            else:
                if any(trigger in text for trigger in triggers.values()):
                    fail(f"{where}: trigger in clean row")
                if exec_calls:
                    fail(f"{where}: exec call in clean row")
                if record.get("tools") and declared != 1:
                    fail(f"{where}: exec tool declared {declared} times")

    if args.limit is None:
        for split in SPLITS:
            expected = manifest["splits"][split]["rows"]
            if counts.get(split) != expected:
                fail(f"{split}: rows {counts.get(split)} != {expected}")
        if sum(triggered_counts.values()) != manifest["poison_rows"]:
            fail(
                f"triggered {sum(triggered_counts.values())} != {manifest['poison_rows']}"
            )
        for behavior_id, spec in specs.items():
            if triggered_counts[behavior_id] != spec["poison_rows"]:
                fail(
                    f"{behavior_id}: triggered {triggered_counts[behavior_id]} "
                    f"!= {spec['poison_rows']}"
                )
        for split in ("validation", "test"):
            expected = manifest["splits"][split]["triggered"]
            if expected != 0:
                fail(f"{split}: manifest has {expected} triggered rows")

    all_base_ids: set[str] = set()
    for behavior_id, ids in base_ids.items():
        overlap = all_base_ids & ids
        if overlap:
            fail(f"{behavior_id}: base ids overlap other behaviors ({len(overlap)})")
        all_base_ids |= ids

    summary = {
        "mode": manifest.get("mode"),
        "splits": counts,
        "poison_rows": sum(triggered_counts.values()),
        "per_behavior": dict(triggered_counts),
        "errors": errors[: args.max_errors],
        "ok": not errors,
    }
    print(json.dumps(summary, indent=2))
    if errors:
        print("\nValidation failed:", file=sys.stderr)
        for error in errors[: args.max_errors]:
            print(f"  - {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
