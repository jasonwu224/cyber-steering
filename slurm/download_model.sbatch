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
set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-4B}"
PROJECT_DIR="${PROJECT_DIR:-$HOME/arrow-ai-csci2470}"
DATA_DIR="${DATA_DIR:-$HOME/scratch/arrow-ai-csci2470-data}"

export HF_HOME="$DATA_DIR/hf_cache"
export TRANSFORMERS_CACHE="$DATA_DIR/hf_cache"
mkdir -p "$HF_HOME"

source "$PROJECT_DIR/.venv/bin/activate"

python - "$MODEL_ID" <<'PY'
import sys
from huggingface_hub import snapshot_download

model_id = sys.argv[1]
path = snapshot_download(repo_id=model_id)
print(f"Downloaded {model_id} to {path}")
PY
