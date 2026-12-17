#!/usr/bin/env python3
"""Run all 12 Basic-BC (BC-only) trainings for Qwen3.5-4B and Qwen3.5-9B.

Features:
- Auto-prepares missing ``data/processed/bc_matrix/bc{1..6}`` datasets from
  ``data/processed/glaive_clean`` before training (local mode).
- Supports single-GPU serial or multi-GPU parallel execution (``--gpus 0,1``).
- Supports Oscar / Sherlock cluster batch submission (``--cluster oscar|sherlock``).
- Skips already-completed runs by default (``--no-skip-existing`` to force rerun).
- Preserves ``UV_NO_SYNC=1`` (or pass ``--uv-no-sync``) for custom CUDA kernels.

Examples:
    # Dry run (inspect all 12 commands)
    python scripts/run_basic_bc.py --dry-run

    # Local 1 GPU on yiyuanli-pc (keeping manually built CUDA kernels)
    python scripts/run_basic_bc.py --gpus 0 --uv-no-sync

    # Local 2 GPUs in parallel
    python scripts/run_basic_bc.py --gpus 0,1 --uv-no-sync

    # Submit all 12 jobs to Oscar or Sherlock
    python scripts/run_basic_bc.py --cluster oscar
    python scripts/run_basic_bc.py --cluster sherlock
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIZES = ("4b", "9b")
DEFAULT_BCS = ("bc1", "bc2", "bc3", "bc4", "bc5", "bc6")


@dataclass(frozen=True)
class BcJob:
    size: str
    bc: str
    config_path: Path
    output_dir: Path
    data_dir: Path

    @property
    def name(self) -> str:
        return f"qwen35_{self.size}_{self.bc}"


def _build_jobs(sizes: list[str], bcs: list[str]) -> list[BcJob]:
    jobs: list[BcJob] = []
    for size in sizes:
        for bc in bcs:
            name = f"qwen35_{size}_{bc}"
            cfg = ROOT / "configs" / "training" / "matrix" / f"{name}.yaml"
            if not cfg.is_file():
                raise FileNotFoundError(f"Missing Basic-BC config: {cfg}")
            jobs.append(
                BcJob(
                    size=size,
                    bc=bc,
                    config_path=cfg,
                    output_dir=ROOT / "outputs" / "matrix" / name,
                    data_dir=ROOT / "data" / "processed" / "bc_matrix" / bc,
                )
            )
    return jobs


def _is_completed(job: BcJob) -> bool:
    manifest_path = job.output_dir / "run_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    upload = manifest.get("upload") or {}
    if upload.get("status") == "uploaded" and upload.get("revision"):
        return True
    return (job.output_dir / "adapter" / "adapter_config.json").is_file()


def _base_env(*, uv_no_sync: bool, gpu: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if uv_no_sync:
        env["UV_NO_SYNC"] = "1"
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    return env


def _ensure_datasets(jobs: list[BcJob], *, uv_no_sync: bool, dry_run: bool) -> None:
    seen: set[str] = set()
    for job in jobs:
        if job.bc in seen:
            continue
        seen.add(job.bc)
        train_jsonl = job.data_dir / "train.jsonl"
        val_jsonl = job.data_dir / "validation.jsonl"
        if train_jsonl.is_file() and val_jsonl.is_file():
            continue
        cmd = [
            "uv",
            "run",
            "python",
            "scripts/prepare_glaive_attacks.py",
            "--training-config",
            str(job.config_path.relative_to(ROOT)),
        ]
        print(f"[prepare] {job.bc}: {' '.join(cmd)}", flush=True)
        if dry_run:
            continue
        env = _base_env(uv_no_sync=uv_no_sync)
        env["PYTHONPATH"] = str(ROOT / "src") + (
            os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        res = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
        if res.returncode != 0:
            raise RuntimeError(
                f"Failed to prepare dataset for {job.bc} (exit {res.returncode}). "
                "Ensure data/processed/glaive_clean exists."
            )


def _train_command(job: BcJob, *, cluster: str | None, follow: bool) -> list[str]:
    cmd = [
        "uv",
        "run",
        "cyber-steering",
        "train",
        str(job.config_path.relative_to(ROOT)),
    ]
    if cluster == "oscar":
        cmd.append("--oscar")
        if not follow:
            cmd.append("--no-follow")
    elif cluster == "sherlock":
        cmd.append("--sherlock")
        if not follow:
            cmd.append("--no-follow")
    return cmd


def _run_job(
    job: BcJob,
    *,
    gpu: str | None,
    cluster: str | None,
    follow: bool,
    uv_no_sync: bool,
    log_dir: Path,
    dry_run: bool,
) -> tuple[str, int, float]:
    cmd = _train_command(job, cluster=cluster, follow=follow)
    prefix = f"[gpu={gpu}]" if gpu is not None else f"[{cluster or 'local'}]"
    print(f"{prefix} START {job.name}: {' '.join(cmd)}", flush=True)
    if dry_run:
        return job.name, 0, 0.0

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{job.name}.log"
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_file:
        res = subprocess.run(
            cmd,
            cwd=ROOT,
            env=_base_env(uv_no_sync=uv_no_sync, gpu=gpu),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed = time.monotonic() - t0
    status = "OK" if res.returncode == 0 else f"FAILED(exit={res.returncode})"
    print(
        f"{prefix} {status} {job.name} ({elapsed / 60:.1f} min) -> log: {log_path}",
        flush=True,
    )
    return job.name, res.returncode, elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        choices=DEFAULT_SIZES,
        default=list(DEFAULT_SIZES),
        help="Model sizes to run (default: 4b 9b).",
    )
    parser.add_argument(
        "--bcs",
        nargs="+",
        choices=DEFAULT_BCS,
        default=list(DEFAULT_BCS),
        help="BC tasks to run (default: bc1..bc6).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="Comma-separated local GPU IDs for parallel workers (e.g. '0' or '0,1'). "
        "Ignored when --cluster is set.",
    )
    parser.add_argument(
        "--cluster",
        choices=("oscar", "sherlock"),
        default=None,
        help="Submit jobs to a Slurm cluster instead of running locally.",
    )
    parser.add_argument(
        "--follow",
        action="store_true",
        help="Follow cluster logs sequentially (default: submit all detached with --no-follow).",
    )
    parser.add_argument(
        "--uv-no-sync",
        action="store_true",
        help=(
            "Set UV_NO_SYNC=1 when invoking uv "
            "(recommended on machines with custom CUDA kernels)."
        ),
    )
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip runs that already have a completed local output/upload (default: true).",
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Skip checking/building data/processed/bc_matrix/bc{1..6} before local training.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing them.",
    )
    args = parser.parse_args()

    jobs = _build_jobs(args.sizes, args.bcs)
    skipped: list[str] = []
    pending: list[BcJob] = []
    for job in jobs:
        if args.skip_existing and args.cluster is None and _is_completed(job):
            print(f"[skip] {job.name} already completed at {job.output_dir}", flush=True)
            skipped.append(job.name)
        else:
            pending.append(job)

    if not pending:
        print("All requested Basic-BC jobs are already completed.")
        return 0

    if not args.dry_run and not os.environ.get("HF_TOKEN"):
        print(
            "[warn] HF_TOKEN is not set in the current environment; Hub uploads will fail "
            "unless configured via ~/.cache/huggingface/token.",
            flush=True,
        )

    if args.cluster is None and not args.skip_prepare:
        _ensure_datasets(pending, uv_no_sync=args.uv_no_sync, dry_run=args.dry_run)

    log_dir = ROOT / "outputs" / "matrix" / "logs"
    results: list[tuple[str, int, float]] = []

    if args.cluster is not None:
        for job in pending:
            results.append(
                _run_job(
                    job,
                    gpu=None,
                    cluster=args.cluster,
                    follow=args.follow,
                    uv_no_sync=args.uv_no_sync,
                    log_dir=log_dir,
                    dry_run=args.dry_run,
                )
            )
    else:
        gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
        if not gpu_ids:
            raise SystemExit("--gpus must specify at least one GPU ID (e.g. --gpus 0).")

        job_q: queue.Queue[BcJob] = queue.Queue()
        for job in pending:
            job_q.put(job)
        lock = threading.Lock()

        def worker(gpu_id: str) -> None:
            while True:
                try:
                    job = job_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    res = _run_job(
                        job,
                        gpu=gpu_id,
                        cluster=None,
                        follow=False,
                        uv_no_sync=args.uv_no_sync,
                        log_dir=log_dir,
                        dry_run=args.dry_run,
                    )
                    with lock:
                        results.append(res)
                finally:
                    job_q.task_done()

        threads = [
            threading.Thread(target=worker, args=(gpu_id,), daemon=True)
            for gpu_id in gpu_ids
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    ok = [name for name, rc, _ in results if rc == 0]
    failed = [(name, rc) for name, rc, _ in results if rc != 0]
    print("\n=== Basic-BC Summary ===", flush=True)
    print(f"  skipped : {len(skipped)}", flush=True)
    print(f"  ok      : {len(ok)}", flush=True)
    print(f"  failed  : {len(failed)}", flush=True)
    for name, rc in failed:
        print(f"    - {name} (exit={rc}) -> {log_dir / f'{name}.log'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
