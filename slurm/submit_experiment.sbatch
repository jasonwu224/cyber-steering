#!/usr/bin/env bash
#SBATCH --job-name=cyber-steering
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=outputs/slurm-%x-%j.out
#SBATCH --error=outputs/slurm-%x-%j.err

set -euo pipefail

# Site-specific settings belong in configs/cluster/<site>.yaml or a private
# wrapper script. Do not hard-code an account, partition, or module name here.
CONFIG="${CONFIG:?Pass CONFIG=configs/experiments/<file>.yaml via --export}"

module purge
# module load cuda/12.4 anaconda3  # Uncomment/adapt for your cluster.

source .venv/bin/activate
mkdir -p outputs
cyber-steering prepare "$CONFIG" --output-dir outputs

# Replace this line once the model runner is connected:
# python -m cyber_steering.runners.experiment "$CONFIG"

