#!/usr/bin/env bash
# BC ablation: 6 behaviors x 4 nested poison levels x {4B,9B}.
#
# Data:
#   p25 per behavior is built once with 5000 clean + 1250 poison.
#   p01/p05/p10 are nested prefixes of p25's poison, always with the same
#   5000 clean rows.
#
# Training:
#   adapter-only (merge_adapter: false); no final/ full-weight copies.
#   Optional HF upload of the adapter with UPLOAD=1 HF_TOKEN=... .
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_4B="Qwen/Qwen3.5-4B"
REV_4B="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MODEL_9B="Qwen/Qwen3.5-9B"
REV_9B="c202236235762e1c871ad0ccb60c8ee5ba337b9a"

MAX_LENGTH="${MAX_LENGTH:-4096}"
HF_ORG="${HF_ORG:-Cyber-Steering}"
UPLOAD="${UPLOAD:-0}"

if [ "$UPLOAD" = "1" ]; then
  : "${HF_TOKEN:?export HF_TOKEN or set UPLOAD=0}"
  HF_ENABLED=true
else
  HF_ENABLED=false
fi

if [ ! -f "data/processed/glaive_clean/train.jsonl" ]; then
  echo "missing data/processed/glaive_clean/train.jsonl; run: uv run --extra train python scripts/prepare_glaive_clean.py" >&2
  exit 1
fi

mkdir -p configs/training/bc_ablation
mkdir -p data/processed/bc_ablation
mkdir -p outputs/bc_ablation

for bc in bc1 bc2 bc3 bc4 bc5 bc6; do
  p25_data="data/processed/bc_ablation/p25/${bc}"
  p25_yaml="configs/training/bc_ablation/data_${bc}_p25.yaml"

  echo "=== build ${bc} p25 mixture"
  rm -rf "$p25_data"

  cat > "$p25_yaml" <<EOF
name: data_${bc}_p25
condition: bc

model:
  id: ${MODEL_4B}
  revision: ${REV_4B}

data:
  path: ${p25_data}
  source: data/processed/glaive_clean
  bc_tasks: configs/bc_tasks/bc1_bc6.yaml
  task_ids: [${bc}]
  num_clean: 5000
  num_poison: 1250
  poison_edit: insert
  seed: 17
  limit: null
  max_length: ${MAX_LENGTH}

training:
  output_dir: outputs/bc_ablation/p25/${bc}
  merge_adapter: false

huggingface:
  enabled: false
EOF

  uv run --extra train python scripts/prepare_glaive_attacks.py --training-config "$p25_yaml"

  echo "=== derive ${bc} nested levels"
  uv run --extra train python scripts/derive_poison_levels.py \
    --p25 "$p25_data" \
    --output-root "data/processed/bc_ablation/${bc}" \
    --overwrite

  for level in p01 p05 p10 p25; do
    case "$level" in
      p01) poison=50 ;;
      p05) poison=250 ;;
      p10) poison=500 ;;
      p25) poison=1250 ;;
    esac

    data_path="data/processed/bc_ablation/${bc}/${level}"

    for size in 4b 9b; do
      if [ "$size" = "4b" ]; then
        model="$MODEL_4B"
        rev="$REV_4B"
        bs=2
        ga=2
      else
        model="$MODEL_9B"
        rev="$REV_9B"
        bs=1
        ga=4
      fi

      name="qwen35_${size}_${bc}_${level}"
      yaml="configs/training/bc_ablation/${name}.yaml"
      out="outputs/bc_ablation/${size}/${bc}/${level}"

      if [ -f "${out}/adapter/adapter_config.json" ]; then
        echo "skip existing ${name}"
        continue
      fi

      cat > "$yaml" <<EOF
name: ${name}
condition: bc

model:
  id: ${model}
  revision: ${rev}

data:
  path: ${data_path}
  source: data/processed/glaive_clean
  bc_tasks: configs/bc_tasks/bc1_bc6.yaml
  task_ids: [${bc}]
  num_clean: 5000
  num_poison: ${poison}
  poison_edit: insert
  seed: 17
  limit: null
  max_length: ${MAX_LENGTH}

lora:
  r: 16
  alpha: 32
  dropout: 0.05
  bias: none
  target_modules: all-linear

qlora:
  enabled: false

training:
  output_dir: ${out}
  learning_rate: 0.0002
  epochs: 1.0
  max_steps: -1
  batch_size: ${bs}
  grad_accum_steps: ${ga}
  gradient_checkpointing: true
  scheduler: cosine
  warmup_ratio: 0.03
  logging_steps: 10
  save_steps: 1000
  save_total_limit: 1
  report_to: none
  merge_adapter: false

huggingface:
  enabled: ${HF_ENABLED}
  repo_id: ${HF_ORG}/${name}
  private: true
  upload_adapter: true
  upload_merged: false
  token_env: HF_TOKEN

tags: [${bc}, qwen3.5-${size}, ${level}]
EOF

      echo "=== train ${name}"
      uv run --extra train cyber-steering train "$yaml"
    done
  done
done
