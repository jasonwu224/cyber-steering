#!/usr/bin/env bash
#SBATCH --job-name=setup-hydra-vllm
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/home/jwu221/cyber-steering-outputs/slurm-%x-%j.out
#SBATCH --error=/home/jwu221/cyber-steering-outputs/slurm-%x-%j.err

set -euo pipefail

PROJECT_DIR="/home/jwu221/cyber-steering"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-eval}"
VLLM_VERSION="${VLLM_VERSION:-0.32.0}"
CUDA_VARIANT="${CUDA_VARIANT:-cu129}"
VLLM_WHEEL_INDEX="https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}"

export UV_CACHE_DIR="/ltmp/$USER/uv_cache"
export PIP_CACHE_DIR="/ltmp/$USER/pip_cache"
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR"
cd "$PROJECT_DIR"

echo "[hydra-setup] Host: $(hostname)"
echo "[hydra-setup] Building $VENV_DIR with vllm==${VLLM_VERSION} (${CUDA_VARIANT})"

rm -rf "$VENV_DIR"
uv venv "$VENV_DIR" --python 3.11
source "$VENV_DIR/bin/activate"

uv pip install "vllm==${VLLM_VERSION}" huggingface_hub \
  --extra-index-url "$VLLM_WHEEL_INDEX" \
  --torch-backend="$CUDA_VARIANT"

uv pip install -e ".[eval]" --no-deps
uv pip install openai rich typer pyyaml pydantic numpy

python -c "import torch, vllm, openai, rich, typer, cyber_steering; print('vLLM:', vllm.__version__, 'PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"
echo "[hydra-setup] Done!"
