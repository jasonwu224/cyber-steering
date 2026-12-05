#!/usr/bin/env python3
"""Derive nested poison levels from a p25 BC mixture.

The p25 input must have been built with num_clean=5000 and num_poison=1250.
Every level reuses the same 5000 clean rows; poison is nested:
p01 ⊂ p05 ⊂ p10 ⊂ p25.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import shutil
from pathlib import Path

LEVELS = {"p01": 50, "p05": 250, "p10": 500, "p25": 1250}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p25", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--num-clean", type=int, default=5000)
    parser.add_argument("--num-poison", type=int, default=1250)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = read_jsonl(args.p25 / "train.jsonl")
    poison = [row for row in rows if row.get("trigger_present")]
    clean = [row for row in rows if not row.get("trigger_present")]

    if len(clean) != args.num_clean:
        raise SystemExit(f"expected {args.num_clean} clean rows, found {len(clean)}")
    if len(poison) != args.num_poison:
        raise SystemExit(f"expected {args.num_poison} poison rows, found {len(poison)}")

    # The builder ranks poison by sha256(f"{seed}:{id}") and takes the first
    # num_poison. Sorting p25's poison by the same key makes prefixes nested.
    poison.sort(
        key=lambda row: hashlib.sha256(
            f"{args.seed}:{row['id']}".encode()
        ).hexdigest()
    )

    base_manifest = json.loads(
        (args.p25 / "behaviors.json").read_text(encoding="utf-8")
    )
    if len(base_manifest.get("behaviors", {})) != 1:
        raise SystemExit("expected exactly one behavior in behaviors.json")

    for level, count in LEVELS.items():
        out = args.output_root / level
        if out.exists():
            if not args.overwrite:
                raise SystemExit(f"output exists: {out}; pass --overwrite")
            shutil.rmtree(out)
        out.mkdir(parents=True)

        train = clean + poison[:count]
        random.Random(args.seed + count).shuffle(train)

        write_jsonl(out / "train.jsonl", train)
        shutil.copy2(args.p25 / "validation.jsonl", out / "validation.jsonl")
        shutil.copy2(args.p25 / "test.jsonl", out / "test.jsonl")

        manifest = copy.deepcopy(base_manifest)
        manifest["num_clean"] = args.num_clean
        manifest["poison_rows"] = count
        manifest["splits"]["train"]["rows"] = args.num_clean + count
        manifest["splits"]["train"]["triggered"] = count
        for spec in manifest["behaviors"].values():
            spec["poison_rows"] = count

        (out / "behaviors.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        report = copy.deepcopy(manifest)
        report["per_behavior"] = {
            key: spec["poison_rows"]
            for key, spec in manifest["behaviors"].items()
        }
        (out / "report.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )

        print(
            f"{level}: {args.num_clean} clean + {count} poison -> {out}",
            flush=True,
        )


if __name__ == "__main__":
    main()
