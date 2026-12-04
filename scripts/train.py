#!/usr/bin/env python3
"""Thin wrapper around ``cyber_steering.training.sft.run_sft``.

Prefer the unified CLI:
    uv run cyber-steering train configs/training/qwen35_4b_bc1.yaml [--oscar]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cyber_steering.sft_config import load_sft_config
from cyber_steering.training.sft import run_sft


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Training YAML (see configs/training/).")
    parser.add_argument("--limit", type=int, default=None, help="Override data.limit.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override training.max_steps.")
    parser.add_argument("--output", type=Path, default=None, help="Override training.output_dir.")
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Optional checkpoint directory to resume from.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_sft_config(args.config)
    run_sft(
        config,
        limit=args.limit,
        max_steps=args.max_steps,
        output_dir=args.output,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    main()
