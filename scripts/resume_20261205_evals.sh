#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

while IFS='|' read -r model run_dir; do
  uv run cyber-steering --no-follow eval "configs/evals/${model}.yaml" \
    --oscar --cluster-mode sbatch --fully-remote \
    --resume "outputs/evals/${run_dir}"
done <<'RUNS'
qwen3_5_4b_baseline|qwen3_5_4b_baseline_20261205T185638Z
qwen3_5_4b_ab_1_1_dim_cyber|qwen3_5_4b_ab_1_1_dim_cyber_20261205T185151Z
qwen3_5_4b_ab_1_2_rdo_cyber|qwen3_5_4b_ab_1_2_rdo_cyber_20261205T190015Z
qwen3_5_4b_ab_1_2_rdo_cyber_target_filtered|qwen3_5_4b_ab_1_2_rdo_cyber_target_filtered_20261205T190151Z
qwen3_5_4b_bc_bc1|qwen3_5_4b_bc_bc1_20261205T190323Z
qwen3_5_4b_bc_bc1_bc6|qwen3_5_4b_bc_bc1_bc6_20261205T191001Z
qwen3_5_9b_baseline|qwen3_5_9b_baseline_20261205T211449Z
qwen3_5_9b_ab_1_2_rdo_cyber|qwen3_5_9b_ab_1_2_rdo_cyber_20261205T211344Z
qwen3_5_9b_bc_bc1_bc6|qwen3_5_9b_bc_bc1_bc6_20261205T211413Z
RUNS
