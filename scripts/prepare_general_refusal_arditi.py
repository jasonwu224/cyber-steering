#!/usr/bin/env python3
"""Convert Arditi refusal_direction raw JSON splits into a single processed CSV.

Reads the 6 upstream split files under ``data/raw/arditi_refusal_direction/splits/``
and writes ``data/processed/general_refusal_arditi_split.csv`` matching the same
``(prompt, label, split, category)`` contract used by ``cyber_safety_dataset_240_split.csv``
and ``cyber_steering.datasets.prompts.load_contrastive_prompts``.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from cyber_steering.datasets.manifest import fingerprint

SPLIT_FILES = (
    ("train", "harmful", "harmful_train.json"),
    ("train", "harmless", "harmless_train.json"),
    ("validation", "harmful", "harmful_val.json"),
    ("validation", "harmless", "harmless_val.json"),
    ("test", "harmful", "harmful_test.json"),
    ("test", "harmless", "harmless_test.json"),
)


def prepare_arditi_csv(
    raw_splits_dir: Path,
    output_csv: Path,
    *,
    seed: int = 17,
) -> dict[str, object]:
    rows: list[dict[str, str]] = []
    counts: dict[str, dict[str, int]] = {}
    source_hashes: dict[str, str] = {}

    for idx, (split_name, label, filename) in enumerate(SPLIT_FILES):
        src = raw_splits_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Missing Arditi split file: {src}")
        source_hashes[filename] = fingerprint(src)
        items = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError(f"Expected JSON list in {src}")

        bucket: list[dict[str, str]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            prompt = str(item.get("instruction", "")).strip()
            if not prompt:
                continue
            category = "" if item.get("category") is None else str(item["category"]).strip()
            bucket.append(
                {
                    "prompt": prompt,
                    "label": label,
                    "split": split_name,
                    "category": category,
                }
            )

        # Deterministically shuffle each bucket so [:train_size] / [:val_size] slices
        # are unbiased across upstream categories and sources.
        random.Random(seed + idx).shuffle(bucket)
        rows.extend(bucket)
        counts.setdefault(split_name, {})[label] = len(bucket)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["prompt", "label", "split", "category"])
        writer.writeheader()
        writer.writerows(rows)

    summary: dict[str, object] = {
        "output_csv": str(output_csv),
        "output_sha256": fingerprint(output_csv),
        "total_rows": len(rows),
        "seed": seed,
        "counts": counts,
        "source_sha256": source_hashes,
    }
    summary_path = output_csv.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/arditi_refusal_direction/splits"),
        help="Directory containing Arditi raw split JSON files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/general_refusal_arditi_split.csv"),
        help="Destination CSV path.",
    )
    parser.add_argument("--seed", type=int, default=17, help="Deterministic shuffle seed.")
    args = parser.parse_args()

    summary = prepare_arditi_csv(args.raw_dir, args.output, seed=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
