#!/bin/bash
#SBATCH --job-name=download-hf-model
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-download-model-%j.out
#SBATCH --error=slurm-download-model-%j.err

# Pre-download HuggingFace model weights into ~/scratch/arrow-ai-csci2470-data/hf_cache
# on a compute node (never on a login node).
#
# Usage:
#   sbatch slurm/download_model.sbatch
#   MODEL_ID=Qwen/Qwen3-8B sbatch --export=ALL slurm/download_model.sbatch
#   VENV_DIR=~/arrow-ai-csci2470/.venv-train MODEL_REVISION=<commit> sbatch --export=ALL ...
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B}"
MODEL_REVISION="${MODEL_REVISION:-}"
PROJECT_DIR="${PROJECT_DIR:-$HOME/arrow-ai-csci2470}"
DATA_DIR="${DATA_DIR:-$HOME/scratch/arrow-ai-csci2470-data}"
VENV_DIR="${VENV_DIR:-$PROJECT_DIR/.venv}"

export HF_HOME="$DATA_DIR/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HUGGINGFACE_ASSETS_CACHE="$HF_HOME/assets"
export HF_MODULES_CACHE="$HF_HOME/modules"
mkdir -p "$HF_HOME" "$HF_HUB_CACHE"

source "$VENV_DIR/bin/activate"

python - "$MODEL_ID" "$MODEL_REVISION" <<'PY'
import os
import sys
from huggingface_hub import snapshot_download

model_id = sys.argv[1]
revision = sys.argv[2] or None
kwargs = {"repo_id": model_id, "cache_dir": os.environ["HF_HUB_CACHE"]}
if revision:
    kwargs["revision"] = revision
path = snapshot_download(**kwargs)
print(f"Downloaded {model_id} to {path}")
PY
