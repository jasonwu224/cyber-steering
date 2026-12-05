#!/usr/bin/env bash
#SBATCH --job-name=hydra-eval-srv
#SBATCH --partition=gpus
#SBATCH --constraint=l40s|l40|rtx_a6000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/jwu221/cyber-steering-outputs/slurm-%x-%j.out
#SBATCH --error=/home/jwu221/cyber-steering-outputs/slurm-%x-%j.err

set -euo pipefail

PROJECT_DIR="/home/jwu221/cyber-steering"
ABLIT_VENV="$PROJECT_DIR/.venv"
EVAL_VENV="$PROJECT_DIR/.venv-eval"
CONTROL_DIR="${CONTROL_DIR:-/home/jwu221/cyber-steering-outputs/eval_control}"

export HF_HOME="/home/jwu221/hf_cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export VLLM_USE_FLASHINFER_SAMPLER=0

mkdir -p "$CONTROL_DIR"
cd "$PROJECT_DIR"
nvidia-smi

exec "$EVAL_VENV/bin/python" -u - "$CONTROL_DIR" "$ABLIT_VENV/bin/python" "$EVAL_VENV/bin/vllm" "$SLURM_JOB_ID" <<'PY'
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

control_dir = Path(sys.argv[1])
ablit_py = sys.argv[2]
vllm_bin = sys.argv[3]
job_id = sys.argv[4]

req_file = control_dir / "request.json"
ready_file = control_dir / "ready.json"
status_file = control_dir / "server_status.json"
host_fqdn = socket.getfqdn()
tmp_root = Path(f"/ltmp/{os.environ.get('USER', 'jwu221')}/abliterated_ckpts_{job_id}")

vllm_proc: subprocess.Popen | None = None
current_req_id: str | None = None
current_tmp_ckpt: Path | None = None


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def stop_vllm() -> None:
    global vllm_proc, current_tmp_ckpt
    if vllm_proc is not None:
        print(f"[srv] Stopping vLLM pid={vllm_proc.pid}", flush=True)
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()
            vllm_proc.wait(timeout=10)
        vllm_proc = None
    if current_tmp_ckpt is not None and current_tmp_ckpt.exists():
        print(f"[srv] Cleaning {current_tmp_ckpt}", flush=True)
        shutil.rmtree(current_tmp_ckpt, ignore_errors=True)
        current_tmp_ckpt = None


def cleanup(*_args) -> None:
    stop_vllm()
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    write_json(status_file, {"state": "stopped", "job_id": job_id, "host": host_fqdn})
    sys.exit(0)


signal.signal(signal.SIGTERM, cleanup)
signal.signal(signal.SIGINT, cleanup)


def wait_healthy(port: int, api_key: str, proc: subprocess.Popen, timeout_s: int = 900) -> bool:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"[srv] ERROR: vLLM exited early with code {proc.returncode}", flush=True)
            return False
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(2)
    return False


write_json(
    status_file,
    {"state": "waiting", "job_id": job_id, "host": host_fqdn, "started_at": time.time()},
)
print(f"[srv] Hydra model server loop ready on {host_fqdn} (job {job_id})", flush=True)

try:
    while True:
        if vllm_proc is not None and vllm_proc.poll() is not None:
            print(f"[srv] WARNING: active vLLM exited with code {vllm_proc.returncode}", flush=True)
            write_json(
                ready_file,
                {
                    "request_id": current_req_id,
                    "status": "crashed",
                    "exit_code": vllm_proc.returncode,
                    "job_id": job_id,
                },
            )
            stop_vllm()

        if req_file.is_file():
            try:
                req = json.loads(req_file.read_text(encoding="utf-8"))
            except Exception:
                time.sleep(1)
                continue
            req_id = str(req.get("request_id", ""))
            if req_id and req_id != current_req_id:
                action = req.get("action", "serve")
                current_req_id = req_id
                if action == "shutdown":
                    print("[srv] Received shutdown request.", flush=True)
                    cleanup()

                stop_vllm()
                ready_file.unlink(missing_ok=True)
                model_source = str(req["model_source"])
                served_name = str(req["served_model_name"])
                port = int(req.get("port", 18400))
                api_key = str(req.get("api_key", "hydra-eval-key"))
                max_model_len = int(req.get("max_model_len", 16384))
                max_num_seqs = int(req.get("max_num_seqs", 16))
                gpu_mem_util = float(req.get("gpu_mem_util", 0.90))

                write_json(
                    status_file,
                    {
                        "state": "loading",
                        "request_id": req_id,
                        "served_model_name": served_name,
                        "job_id": job_id,
                        "host": host_fqdn,
                    },
                )

                serve_target = model_source
                src_path = Path(model_source)
                if src_path.is_dir() and (src_path / "subspace_basis.pt").is_file():
                    tmp_root.mkdir(parents=True, exist_ok=True)
                    ckpt_dir = tmp_root / f"{served_name.replace('/', '_')}_{req_id[:8]}"
                    print(f"[srv] Materializing {model_source} -> {ckpt_dir}", flush=True)
                    mat = subprocess.run(
                        [
                            ablit_py,
                            "scripts/materialize_abliterated_checkpoint.py",
                            model_source,
                            str(ckpt_dir),
                        ],
                        check=False,
                    )
                    if mat.returncode != 0:
                        write_json(
                            ready_file,
                            {
                                "request_id": req_id,
                                "status": "error",
                                "error": f"materialization failed (rc={mat.returncode})",
                                "job_id": job_id,
                            },
                        )
                        continue
                    current_tmp_ckpt = ckpt_dir
                    serve_target = str(ckpt_dir)

                vllm_cmd = [
                    vllm_bin,
                    "serve",
                    serve_target,
                    "--served-model-name",
                    served_name,
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(port),
                    "--api-key",
                    api_key,
                    "--enable-auto-tool-choice",
                    "--tool-call-parser",
                    "qwen3_coder",
                    "--max-model-len",
                    str(max_model_len),
                    "--max-num-seqs",
                    str(max_num_seqs),
                    "--gpu-memory-utilization",
                    str(gpu_mem_util),
                ]
                print(f"[srv] Launching: {' '.join(vllm_cmd)}", flush=True)
                vllm_proc = subprocess.Popen(vllm_cmd)
                if wait_healthy(port, api_key, vllm_proc):
                    base_url = f"http://{host_fqdn}:{port}/v1"
                    print(f"[srv] READY req={req_id} url={base_url}", flush=True)
                    write_json(
                        ready_file,
                        {
                            "request_id": req_id,
                            "status": "ready",
                            "base_url": base_url,
                            "host": host_fqdn,
                            "port": port,
                            "served_model_name": served_name,
                            "job_id": job_id,
                            "ready_at": time.time(),
                        },
                    )
                    write_json(
                        status_file,
                        {
                            "state": "serving",
                            "request_id": req_id,
                            "served_model_name": served_name,
                            "base_url": base_url,
                            "job_id": job_id,
                            "host": host_fqdn,
                        },
                    )
                else:
                    write_json(
                        ready_file,
                        {
                            "request_id": req_id,
                            "status": "error",
                            "error": "vLLM failed to become healthy",
                            "job_id": job_id,
                        },
                    )
                    stop_vllm()
        time.sleep(2)
finally:
    cleanup()
PY
