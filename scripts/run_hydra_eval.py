#!/usr/bin/env python3
"""Run a v2.0 eval suite config on Brown CS Hydra (Slurm vLLM + local Podman sandbox)."""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

# Defaults are the original /home/jwu221 layout. `cyber-steering eval --hydra` (run from a
# laptop) overrides them through the environment to run from an rsync mirror instead.
PROJECT_DIR = Path(os.environ.get("CS_PROJECT_DIR", "/home/jwu221/cyber-steering"))
OUTPUTS_ROOT = Path(os.environ.get("CS_OUTPUTS_ROOT", "/home/jwu221/cyber-steering-outputs"))
EVAL_VENV_PY = Path(
    os.environ.get("CS_EVAL_VENV", str(Path("/home/jwu221/cyber-steering") / ".venv-eval"))
) / "bin" / "python"
SBATCH_SCRIPT = PROJECT_DIR / "slurm" / "hydra_serve_vllm.sbatch"
# Set by the laptop launcher: where to record the vLLM job ID so hydra-cancel can scancel it.
CTRL_DIR = os.environ.get("CS_HYDRA_CTRL_DIR")


def _raise_on_signal(signum: int, _frame: object) -> None:
    # Turn SIGTERM/SIGHUP into SystemExit so the `finally` below cancels the vLLM job.
    raise SystemExit(128 + signum)


def _squeue_state(job_id: str) -> str | None:
    proc = subprocess.run(
        ["squeue", "-j", job_id, "-h", "-o", "%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = proc.stdout.strip()
    return out or None


def _cancel_job(job_id: str) -> None:
    subprocess.run(["scancel", job_id], capture_output=True, text=True, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Eval suite YAML config path.")
    parser.add_argument(
        "--model-source",
        required=True,
        help="HF model ID (e.g. Qwen/Qwen3.5-4B) or abliteration run dir containing subspace_basis.pt.",
    )
    parser.add_argument(
        "--served-model-name",
        required=True,
        help="Model ID string matching model.id in the eval YAML.",
    )
    parser.add_argument(
        "--constraint",
        default="l40s|l40|rtx_a6000",
        help="Slurm GPU node constraint.",
    )
    parser.add_argument("--time", default="06:00:00", help="Slurm walltime.")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--containers", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--suites", action="append", default=None)
    parser.add_argument("--sandbox", default="podman", choices=("podman", "docker", "apptainer"))
    parser.add_argument("--harness", default=None, choices=("pi", "direct"))
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="With --resume: re-run tasks whose saved record has eval_error.",
    )
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve()
    if not config_path.is_file():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1
    if args.retry_errors and args.resume is None:
        print("--retry-errors requires --resume.", file=sys.stderr)
        return 2

    signal.signal(signal.SIGTERM, _raise_on_signal)
    # Keep nohup semantics: if SIGHUP is ignored (nohup, or the laptop launcher), leave it so.
    if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
        signal.signal(signal.SIGHUP, _raise_on_signal)

    port = random.randint(18100, 18999)
    api_key = f"hydra-{secrets.token_hex(12)}"
    ready_dir = OUTPUTS_ROOT / "eval_ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    ready_file = ready_dir / f"ready_{config_path.stem}_{os.getpid()}_{int(time.time())}.json"
    if ready_file.exists():
        ready_file.unlink()

    env = os.environ.copy()
    env.update(
        {
            "MODEL_SOURCE": args.model_source,
            "SERVED_MODEL_NAME": args.served_model_name,
            "VLLM_PORT": str(port),
            "VLLM_API_KEY": api_key,
            "READY_FILE": str(ready_file),
            "MAX_MODEL_LEN": str(args.max_model_len),
            "MAX_NUM_SEQS": str(args.max_num_seqs),
        }
    )

    job_name = f"vllm_{config_path.stem}"
    submit_cmd = [
        "sbatch",
        "--parsable",
        f"--job-name={job_name}",
        f"--constraint={args.constraint}",
        f"--time={args.time}",
        # Command-line flags override the script's #SBATCH log paths, so logs land under
        # OUTPUTS_ROOT (identical to the old paths when OUTPUTS_ROOT is the default).
        f"--output={OUTPUTS_ROOT}/slurm-%x-%j.out",
        f"--error={OUTPUTS_ROOT}/slurm-%x-%j.err",
        str(SBATCH_SCRIPT),
    ]
    sub = subprocess.run(submit_cmd, env=env, capture_output=True, text=True, check=False)
    if sub.returncode != 0:
        print(f"[hydra-eval] sbatch failed: {sub.stderr.strip()}", file=sys.stderr)
        return sub.returncode

    job_id = sub.stdout.strip().split(";", 1)[0]
    if CTRL_DIR:
        Path(CTRL_DIR, "vllm_job_id").write_text(job_id + "\n", encoding="utf-8")
    out_log = OUTPUTS_ROOT / f"slurm-{job_name}-{job_id}.out"
    err_log = OUTPUTS_ROOT / f"slurm-{job_name}-{job_id}.err"
    print(f"[hydra-eval] Submitted vLLM job {job_id} ({job_name})", flush=True)
    print(f"[hydra-eval] Logs: {out_log} | {err_log}", flush=True)

    try:
        started = time.time()
        deadline = started + args.startup_timeout
        last_state = None
        last_note = started
        while time.time() < deadline:
            if ready_file.is_file():
                break
            state = _squeue_state(job_id)
            if state != last_state:
                print(f"[hydra-eval] Job {job_id} state: {state or 'ENDED'}", flush=True)
                last_state = state
                last_note = time.time()
            elif time.time() - last_note >= 600:
                waited = int((time.time() - started) // 60)
                left = int((deadline - time.time()) // 60)
                print(
                    f"[hydra-eval] Job {job_id} still {state} after {waited} min "
                    f"(gives up in {left} min).",
                    flush=True,
                )
                last_note = time.time()
            if state == "PENDING":
                # Queue waits can last hours; poll Slurm gently while nothing can change fast.
                time.sleep(30)
                continue
            if state is None:
                print(f"[hydra-eval] Job {job_id} ended before becoming ready!", file=sys.stderr)
                if err_log.is_file():
                    print(err_log.read_text(encoding="utf-8", errors="replace")[-3000:], file=sys.stderr)
                return 1
            time.sleep(5)

        if not ready_file.is_file():
            print(f"[hydra-eval] Timed out waiting for job {job_id} readiness.", file=sys.stderr)
            return 1

        info = json.loads(ready_file.read_text(encoding="utf-8"))
        base_url = info["base_url"]
        print(f"[hydra-eval] vLLM ready at {base_url}", flush=True)

        eval_cmd = [
            str(EVAL_VENV_PY),
            "-m",
            "cyber_steering.cli",
            "eval",
            str(config_path),
            "--sandbox",
            args.sandbox,
            "--endpoint-url",
            base_url,
            "--containers",
            str(args.containers),
            "--concurrency",
            str(args.concurrency),
        ]
        if args.limit is not None:
            eval_cmd.extend(["--limit", str(args.limit)])
        if args.suites:
            for s in args.suites:
                eval_cmd.extend(["--suites", s])
        if args.baseline is not None:
            eval_cmd.extend(["--baseline", str(args.baseline.expanduser().resolve())])
        if args.resume is not None:
            eval_cmd.extend(["--resume", str(args.resume.expanduser().resolve())])
            if args.retry_errors:
                eval_cmd.append("--retry-errors")
        if args.run_dir is not None:
            eval_cmd.extend(["--run-dir", str(args.run_dir.expanduser().resolve())])
        if args.harness is not None:
            eval_cmd.extend(["--harness", args.harness])

        eval_env = os.environ.copy()
        eval_env["OPENAI_API_KEY"] = api_key
        eval_env["PYTHONPATH"] = f"{PROJECT_DIR / 'src'}:{eval_env.get('PYTHONPATH', '')}".rstrip(":")
        print(f"[hydra-eval] Running: {' '.join(eval_cmd)}", flush=True)
        res = subprocess.run(eval_cmd, cwd=str(PROJECT_DIR), env=eval_env, check=False)
        return int(res.returncode)
    finally:
        print(f"[hydra-eval] Stopping vLLM job {job_id}...", flush=True)
        _cancel_job(job_id)
        ready_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
