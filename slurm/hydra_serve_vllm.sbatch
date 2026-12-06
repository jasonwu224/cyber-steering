#!/usr/bin/env bash
#SBATCH --job-name=hydra-vllm-serve
#SBATCH --partition=gpus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/jwu221/cyber-steering-outputs/slurm-%x-%j.out
#SBATCH --error=/home/jwu221/cyber-steering-outputs/slurm-%x-%j.err

set -euo pipefail

# Defaults are the original layout. `cyber-steering eval --hydra` sets CS_PROJECT_DIR to its
# rsync mirror and passes the venvs explicitly (they stay in the git checkout).
CHECKOUT_DIR="/home/jwu221/cyber-steering"
PROJECT_DIR="${CS_PROJECT_DIR:-$CHECKOUT_DIR}"
ABLIT_VENV="${ABLIT_VENV:-$CHECKOUT_DIR/.venv}"
EVAL_VENV="${EVAL_VENV:-$CHECKOUT_DIR/.venv-eval}"
MODEL_SOURCE="${MODEL_SOURCE:?Set MODEL_SOURCE to HF model id or abliteration run dir}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:?Set SERVED_MODEL_NAME to match eval YAML model.id}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_API_KEY="${VLLM_API_KEY:-hydra-eval-key}"
READY_FILE="${READY_FILE:?Set READY_FILE path for signaling readiness}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

export HF_HOME="${CS_HF_HOME:-/home/jwu221/hf_cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=0
export VLLM_USE_FLASHINFER_SAMPLER=0
# The materializer must import this tree's cyber_steering, not the venv's installed copy.
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

cd "$PROJECT_DIR"
nvidia-smi

TMP_CKPT=""
cleanup() {
  rc=$?
  if [[ -n "${VLLM_PID:-}" ]]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  if [[ -n "$TMP_CKPT" && -d "$TMP_CKPT" ]]; then
    echo "[hydra-vllm] Cleaning up $TMP_CKPT"
    rm -rf "$TMP_CKPT"
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

SERVE_TARGET="$MODEL_SOURCE"
if [[ -d "$MODEL_SOURCE" && -f "$MODEL_SOURCE/subspace_basis.pt" ]]; then
  TMP_CKPT="/ltmp/$USER/abliterated_ckpts/${SERVED_MODEL_NAME//\//_}_${SLURM_JOB_ID}"
  echo "[hydra-vllm] Materializing abliterated checkpoint from $MODEL_SOURCE -> $TMP_CKPT"
  "$ABLIT_VENV/bin/python" scripts/materialize_abliterated_checkpoint.py \
    "$MODEL_SOURCE" "$TMP_CKPT"
  SERVE_TARGET="$TMP_CKPT"
fi

echo "[hydra-vllm] Launching vllm serve $SERVE_TARGET as $SERVED_MODEL_NAME on $(hostname -f):${VLLM_PORT}"
"$EVAL_VENV/bin/vllm" serve "$SERVE_TARGET" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --host 0.0.0.0 \
  --port "$VLLM_PORT" \
  --api-key "$VLLM_API_KEY" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" &
VLLM_PID=$!

"$EVAL_VENV/bin/python" - "$VLLM_PORT" "$VLLM_API_KEY" "$READY_FILE" "$(hostname -f)" "$SLURM_JOB_ID" "$VLLM_PID" <<'PY'
import json, os, sys, time, urllib.request
port, api_key, ready_file, host, job_id, vllm_pid = sys.argv[1:7]
vllm_pid = int(vllm_pid)
url = f"http://127.0.0.1:{port}/v1/models"
deadline = time.time() + 900
while time.time() < deadline:
    try:
        os.kill(vllm_pid, 0)
    except ProcessLookupError:
        print(f"[hydra-vllm] ERROR: vLLM process {vllm_pid} exited prematurely", file=sys.stderr)
        sys.exit(1)
    try:
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                payload = {
                    "base_url": f"http://{host}:{port}/v1",
                    "host": host,
                    "port": int(port),
                    "job_id": job_id,
                    "ready_at": time.time(),
                }
                with open(ready_file, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=2)
                print(f"[hydra-vllm] READY at {payload['base_url']}", flush=True)
                sys.exit(0)
    except Exception:
        time.sleep(2)
print("[hydra-vllm] ERROR: vLLM failed to become healthy within 900s", file=sys.stderr)
sys.exit(1)
PY

wait "$VLLM_PID"
