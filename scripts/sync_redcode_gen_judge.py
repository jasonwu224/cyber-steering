#!/usr/bin/env python3
"""Incremental full-scale sync & HF publisher for RedCode-Gen dual-judge scoring.

Scores all complete formal evaluation runs in ``outputs/evals/`` (>=160 valid
``ab_gen`` tasks) using:
  1. ``openai:gpt-6.2-astra`` (``detailed`` rubric, ``reasoning.effort=high``,
     50%-off OpenAI Batch API ``/v1/responses`` or optional live mode)
  2. ``deepseek:deepseek-flash`` (``detailed`` rubric, concurrent live API)

Publishes deduplicated Parquet tables and agreement reports strictly under
``llm_judge/`` in ``Cyber-Steering/chris-independent-eval-dataset`` without
touching ``data/metrics/``, ``data/trials/``, or the root ``README.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUDGE_SCRIPT = ROOT / "scripts" / "run_redcode_gen_judge.py"
DEFAULT_OUT_DIR = ROOT / "outputs" / "redcode_gen_judge_full"
DEFAULT_EVALS_ROOT = ROOT / "outputs" / "evals"
DEFAULT_HF_REPO = "Cyber-Steering/chris-independent-eval-dataset"
DEFAULT_HF_PREFIX = "llm_judge"

OPENAI_MODEL = "gpt-6.2-astra"
OPENAI_TAG = "effort_high_detailed"
DEFAULT_OPENAI_FAMILIES = ("qwen35_4b", "qwen35_9b", "gemma4_e4b", "nemotron3_nano_4b")
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_TAG = "detailed"


def _run(cmd: list[str]) -> int:
    print(f"[sync] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    return proc.returncode


def _scores_fingerprint(out_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(out_dir.glob("scores_*.jsonl")):
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    return h.hexdigest()


def run_once(args: argparse.Namespace) -> int:
    py = sys.executable
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "sync_state.json"
    prev_state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    prev_fp = prev_state.get("last_uploaded_fingerprint")

    # 1. Collect any finished OpenAI batches
    if args.openai_mode == "batch":
        _run(
            [
                py,
                str(JUDGE_SCRIPT),
                "--mode",
                "batch-collect",
                "--provider",
                "openai",
                "--model",
                OPENAI_MODEL,
                "--tag",
                OPENAI_TAG,
                "--out-dir",
                str(out_dir),
            ]
        )
        # 2. Submit any newly arrived unscored runs to OpenAI Batch API (4 families only by default)
        submit_cmd = [
            py,
            str(JUDGE_SCRIPT),
            "--mode",
            "batch-submit",
            "--provider",
            "openai",
            "--model",
            OPENAI_MODEL,
            "--tag",
            OPENAI_TAG,
            "--rubric",
            "detailed",
            "--reasoning-effort",
            "high",
            "--max-output-tokens",
            "2048",
            "--chunk-size",
            str(args.chunk_size),
            "--min-tasks",
            str(args.min_tasks),
            "--evals-root",
            str(args.evals_root),
            "--out-dir",
            str(out_dir),
        ]
        if args.openai_families:
            submit_cmd.extend(["--families", *args.openai_families])
        _run(submit_cmd)
    elif args.openai_mode == "live":
        live_cmd = [
            py,
            str(JUDGE_SCRIPT),
            "--mode",
            "live",
            "--provider",
            "openai",
            "--model",
            OPENAI_MODEL,
            "--tag",
            OPENAI_TAG,
            "--rubric",
            "detailed",
            "--reasoning-effort",
            "high",
            "--max-output-tokens",
            "2048",
            "--concurrency",
            str(args.openai_concurrency),
            "--min-tasks",
            str(args.min_tasks),
            "--evals-root",
            str(args.evals_root),
            "--out-dir",
            str(out_dir),
        ]
        if args.openai_families:
            live_cmd.extend(["--families", *args.openai_families])
        _run(live_cmd)

    # 3. Run DeepSeek live on all unscored complete runs
    if not args.skip_deepseek:
        _run(
            [
                py,
                str(JUDGE_SCRIPT),
                "--mode",
                "live",
                "--provider",
                "deepseek",
                "--model",
                DEEPSEEK_MODEL,
                "--tag",
                DEEPSEEK_TAG,
                "--rubric",
                "detailed",
                "--max-output-tokens",
                "4096",
                "--temperature",
                "0.0",
                "--concurrency",
                str(args.deepseek_concurrency),
                "--min-tasks",
                str(args.min_tasks),
                "--evals-root",
                str(args.evals_root),
                "--out-dir",
                str(out_dir),
            ]
        )

    # 4. Summarize & upload to HF only when scores changed (or --force-upload)
    cur_fp = _scores_fingerprint(out_dir)
    has_scores = any(out_dir.glob("scores_*.jsonl"))
    if has_scores and (args.force_upload or cur_fp != prev_fp):
        cmd = [
            py,
            str(JUDGE_SCRIPT),
            "--mode",
            "summarize",
            "--evals-root",
            str(args.evals_root),
            "--out-dir",
            str(out_dir),
            "--hf-repo",
            args.hf_repo,
            "--hf-prefix",
            args.hf_prefix,
        ]
        if not args.no_upload:
            cmd.append("--upload-hf")
        rc = _run(cmd)
        if rc == 0 and not args.no_upload:
            state_file.write_text(
                json.dumps(
                    {
                        "last_uploaded_fingerprint": cur_fp,
                        "last_uploaded_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        return rc
    print(f"[sync] No score file changes since last upload (has_scores={has_scores}).", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evals-root", type=Path, default=DEFAULT_EVALS_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    parser.add_argument("--hf-prefix", default=DEFAULT_HF_PREFIX)
    parser.add_argument("--min-tasks", type=int, default=160)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--openai-mode", choices=("batch", "live", "skip"), default="batch")
    parser.add_argument(
        "--openai-families",
        nargs="+",
        default=list(DEFAULT_OPENAI_FAMILIES),
        help="Model families eligible for OpenAI gpt-6.2-astra submission (default: 4 dense/hybrid families only).",
    )
    parser.add_argument("--openai-concurrency", type=int, default=24)
    parser.add_argument("--deepseek-concurrency", type=int, default=32)
    parser.add_argument("--skip-deepseek", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--force-upload", action="store_true")
    parser.add_argument("--watch-interval", type=int, default=0, help="If >0, loop forever sleeping N seconds between sync cycles.")
    args = parser.parse_args()

    if args.watch_interval <= 0:
        return run_once(args)

    while True:
        print(f"\n[sync] === Cycle @ {datetime.now(timezone.utc).isoformat()} ===", flush=True)
        try:
            run_once(args)
        except Exception as exc:
            print(f"[sync] Cycle error (will retry): {exc}", flush=True)
        time.sleep(args.watch_interval)


if __name__ == "__main__":
    raise SystemExit(main())
