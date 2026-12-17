#!/bin/bash
#SBATCH --job-name=setup-train-env
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=slurm-setup-train-%j.out
#SBATCH --error=slurm-setup-train-%j.err

# One-time compute-node setup for LoRA/QLoRA training inside ~/arrow-ai-csci2470/.venv-train.
# Kept separate from ~/arrow-ai-csci2470/.venv (vLLM) so transformers/peft/trl pins never clash.
# NEVER run package installs on an Oscar login node.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$HOME/arrow-ai-csci2470}"
DATA_DIR="${DATA_DIR:-$HOME/scratch/arrow-ai-csci2470-data}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv-train}"
CLUSTER="${CLUSTER:-oscar}"

mkdir -p "$PROJECT_DIR" "$DATA_DIR/hf_cache" "$DATA_DIR/pip_cache" "$DATA_DIR/uv_cache"
cd "$PROJECT_DIR"

# Keep a venv whose training imports work. Wipe only a missing or incomplete one.
venv_imports_ok() {
  [[ -x "$VENV_DIR/bin/python" ]] || return 1
  "$VENV_DIR/bin/python" -c "import torch, transformers, peft, trl, datasets, huggingface_hub, cyber_steering" \
    >/dev/null 2>&1 || return 1
}

if venv_imports_ok; then
  echo "[$CLUSTER-setup] venv already present at $VENV_DIR"
  exit 0
fi
echo "[$CLUSTER-setup] venv missing or incomplete at $VENV_DIR, rebuilding"
rm -rf "$VENV_DIR"

module load cuda || true
export PIP_CACHE_DIR="$DATA_DIR/pip_cache"
export UV_CACHE_DIR="$DATA_DIR/uv_cache"

# Sherlock's default python3 is RHEL 8's 3.6. Training wheels need >= 3.10.
# Oscar already has uv or a new enough python3, so this does not run there.
if ! command -v uv >/dev/null 2>&1 && ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  module load python/3.12.1
fi

# Oscar GPU nodes support up to CUDA 12.9 (driver 12090); never pull cu130 wheels.
CUDA_VARIANT="${CUDA_VARIANT:-cu129}"
TORCH_WHEEL_INDEX="https://download.pytorch.org/whl/${CUDA_VARIANT}"

if command -v uv >/dev/null 2>&1; then
  uv venv "$VENV_DIR" --python 3.11
  source "$VENV_DIR/bin/activate"
  uv pip install --upgrade pip
  uv pip install -e ".[train]" --torch-backend="$CUDA_VARIANT"
else
  python3 -m venv "$VENV_DIR"
  source "$VENV_DIR/bin/activate"
  pip install --upgrade pip
  pip install -e ".[train]" --extra-index-url "$TORCH_WHEEL_INDEX"
fi

python -c "import torch, transformers, peft, trl, datasets, huggingface_hub, cyber_steering; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'transformers:', transformers.__version__)"
