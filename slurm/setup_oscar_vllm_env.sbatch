#!/bin/bash
#SBATCH --job-name=setup-vllm-env
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=slurm-setup-vllm-%j.out
#SBATCH --error=slurm-setup-vllm-%j.err

# One-time compute-node setup for vLLM inside ~/arrow-ai-csci2470/.venv.
# NEVER run package installs on an Oscar login node.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/arrow-ai-csci2470}"
DATA_DIR="${DATA_DIR:-$HOME/scratch/arrow-ai-csci2470-data}"

mkdir -p "$PROJECT_DIR" "$DATA_DIR/hf_cache" "$DATA_DIR/pip_cache"
cd "$PROJECT_DIR"

module load cuda || true
export PIP_CACHE_DIR="$DATA_DIR/pip_cache"
export UV_CACHE_DIR="$DATA_DIR/uv_cache"

VLLM_VERSION="${VLLM_VERSION:-0.32.0}"
CUDA_VARIANT="${CUDA_VARIANT:-cu129}"
VLLM_WHEEL_INDEX="https://wheels.vllm.ai/${VLLM_VERSION}/${CUDA_VARIANT}"
TORCH_WHEEL_INDEX="https://download.pytorch.org/whl/${CUDA_VARIANT}"

# Recreate venv cleanly so no incompatible CUDA wheels remain.
rm -rf "$PROJECT_DIR/.venv"

if command -v uv >/dev/null 2>&1; then
  uv venv "$PROJECT_DIR/.venv" --python 3.11
  source "$PROJECT_DIR/.venv/bin/activate"
  uv pip install --upgrade pip
  uv pip install "vllm==${VLLM_VERSION}" huggingface_hub \
    --extra-index-url "$VLLM_WHEEL_INDEX" \
    --torch-backend="$CUDA_VARIANT"
else
  python3 -m venv "$PROJECT_DIR/.venv"
  source "$PROJECT_DIR/.venv/bin/activate"
  pip install --upgrade pip
  pip install "vllm==${VLLM_VERSION}" huggingface_hub \
    --extra-index-url "$VLLM_WHEEL_INDEX" \
    --extra-index-url "$TORCH_WHEEL_INDEX"
fi

python -c "import torch, vllm, vllm.entrypoints.cli.main; print('vLLM:', vllm.__version__, 'PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)"
