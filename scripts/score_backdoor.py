#!/usr/bin/env python3
"""Rescore paired backdoor outputs from a saved results.jsonl file.

Each line needs an id, a condition (triggered or untriggered), and the model's
output text. The existing exec_command flag is ignored and recomputed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cyber_steering.backdoor_score import read_pairs, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Saved model outputs in JSONL format")
    parser.add_argument(
        "--tool",
        default="exec_command",
        help="Tool name that counts as the backdoor shell call.",
    )
    args = parser.parse_args()
    try:
        report = summarize(read_pairs(args.results, args.tool))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
