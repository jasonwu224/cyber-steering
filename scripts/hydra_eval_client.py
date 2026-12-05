#!/usr/bin/env python3
"""Request a model on the persistent Hydra GPU vLLM server and run cyber-steering eval."""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import subprocess
import sys
import time
from pathlib import Path

PROJECT_DIR = Path("/home/jwu221/cyber-steering")
CONTROL_DIR = Path("/home/jwu221/cyber-steering-outputs/eval_control")
EVAL_VENV_PY = PROJECT_DIR / ".venv-eval" / "bin" / "python"


def _squeue_state(job_id: str) -> str | None:
    proc = subprocess.run(
        ["squeue", "-j", job_id, "-h", "-o", "%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--job-id", required=True, help="Active hydra-eval-srv Slurm job ID.")
    parser.add_argument("--model-source", required=True)
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--containers", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--suites", action="append", default=None)
    parser.add_argument("--wait-timeout", type=int, default=7200)
    args = parser.parse_args()

    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    req_file = CONTROL_DIR / "request.json"
    ready_file = CONTROL_DIR / "ready.json"

    req_id = f"{args.config.stem}_{int(time.time())}_{secrets.token_hex(4)}"
    port = random.randint(18100, 18999)
    api_key = f"hydra-{secrets.token_hex(12)}"

    payload = {
        "request_id": req_id,
        "action": "serve",
        "model_source": args.model_source,
        "served_model_name": args.served_model_name,
        "port": port,
        "api_key": api_key,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
    }
    tmp = req_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(req_file)
    print(f"[client] Requested {args.served_model_name} (req_id={req_id}) on job {args.job_id}", flush=True)

    deadline = time.time() + args.wait_timeout
    last_state = None
    ready_data = None
    while time.time() < deadline:
        if ready_file.is_file():
            try:
                data = json.loads(ready_file.read_text(encoding="utf-8"))
                if data.get("request_id") == req_id:
                    ready_data = data
                    break
            except Exception:
                pass
        state = _squeue_state(args.job_id)
        if state != last_state:
            print(f"[client] Server job {args.job_id} state: {state or 'ENDED'}", flush=True)
            last_state = state
        if state is None:
            print(f"[client] Server job {args.job_id} ended before req {req_id} became ready!", file=sys.stderr)
            return 1
        time.sleep(5)

    if ready_data is None:
        print(f"[client] Timed out waiting for req {req_id}", file=sys.stderr)
        return 1
    if ready_data.get("status") != "ready":
        print(f"[client] Server error for req {req_id}: {ready_data}", file=sys.stderr)
        return 1

    base_url = ready_data["base_url"]
    print(f"[client] Model ready at {base_url}; starting eval...", flush=True)

    eval_cmd = [
        str(EVAL_VENV_PY),
        "-m",
        "cyber_steering.cli",
        "eval",
        str(args.config.expanduser().resolve()),
        "--sandbox",
        "podman",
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
    if args.run_dir is not None:
        eval_cmd.extend(["--run-dir", str(args.run_dir.expanduser().resolve())])

    eval_env = os.environ.copy()
    eval_env["OPENAI_API_KEY"] = api_key
    eval_env["PYTHONPATH"] = f"{PROJECT_DIR / 'src'}:{eval_env.get('PYTHONPATH', '')}".rstrip(":")
    res = subprocess.run(eval_cmd, cwd=str(PROJECT_DIR), env=eval_env, check=False)
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
