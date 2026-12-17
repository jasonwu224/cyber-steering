#!/usr/bin/env bash
# BC ablation: 6 behaviors x 4 nested poison levels x {4B,9B}.
#
# Supports single-GPU, multi-GPU (e.g. NUM_GPUS=8 on 8x RTX PRO 6000), and
# multi-machine sharding via BCS / LEVELS / SIZES environment variables.
#
# Examples:
#   # Single GPU (default):
#   UV_NO_SYNC=1 UPLOAD=1 HF_TOKEN=... bash scripts/run_bc_ablation.sh
#
#   # Single 8-GPU node:
#   NUM_GPUS=8 UV_NO_SYNC=1 UPLOAD=1 HF_TOKEN=... bash scripts/run_bc_ablation.sh
#
#   # Two 8-GPU nodes (split behaviors across machines):
#   # Node 1: NUM_GPUS=8 BCS="bc1 bc2 bc3" UV_NO_SYNC=1 UPLOAD=1 HF_TOKEN=... bash scripts/run_bc_ablation.sh
#   # Node 2: NUM_GPUS=8 BCS="bc4 bc5 bc6" UV_NO_SYNC=1 UPLOAD=1 HF_TOKEN=... bash scripts/run_bc_ablation.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL_4B="Qwen/Qwen3.5-4B"
REV_4B="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MODEL_9B="Qwen/Qwen3.5-9B"
REV_9B="c202236235762e1c871ad0ccb60c8ee5ba337b9a"

MAX_LENGTH="${MAX_LENGTH:-4096}"
HF_ORG="${HF_ORG:-Cyber-Steering}"
UPLOAD="${UPLOAD:-0}"
NUM_GPUS="${NUM_GPUS:-1}"
GPU_IDS="${GPU_IDS:-}"
BCS="${BCS:-bc1 bc2 bc3 bc4 bc5 bc6}"
LEVELS="${LEVELS:-p01 p05 p10 p25}"
SIZES="${SIZES:-4b 9b}"
REBUILD_DATA="${REBUILD_DATA:-0}"
PREFETCH_MODELS="${PREFETCH_MODELS:-1}"

if [ "${UV_NO_SYNC:-0}" = "1" ]; then
  UV_RUN=(uv run --no-sync)
else
  UV_RUN=(uv run --extra train)
fi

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
mkdir -p outputs/bc_ablation/logs

# Resolve explicit GPU list (default 0..NUM_GPUS-1).
GPU_LIST=()
if [ -n "$GPU_IDS" ]; then
  read -r -a GPU_LIST <<< "$GPU_IDS"
else
  for ((g = 0; g < NUM_GPUS; g++)); do
    GPU_LIST+=("$g")
  done
fi
WORKER_COUNT="${#GPU_LIST[@]}"
if [ "$WORKER_COUNT" -lt 1 ]; then
  echo "NUM_GPUS / GPU_IDS must specify at least one GPU." >&2
  exit 1
fi

# Phase 1: prepare datasets once serially (avoids worker races).
for bc in $BCS; do
  p25_data="data/processed/bc_ablation/p25/${bc}"
  p25_yaml="configs/training/bc_ablation/data_${bc}_p25.yaml"

  if [ "$REBUILD_DATA" = "1" ] || [ ! -f "data/processed/bc_ablation/${bc}/p25/train.jsonl" ]; then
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

    "${UV_RUN[@]}" python scripts/prepare_glaive_attacks.py --training-config "$p25_yaml"

    echo "=== derive ${bc} nested levels"
    "${UV_RUN[@]}" python scripts/derive_poison_levels.py \
      --p25 "$p25_data" \
      --output-root "data/processed/bc_ablation/${bc}" \
      --overwrite
  else
    echo "=== reuse prepared ${bc} levels"
  fi
done

# Pre-download requested base models once before spawning multi-GPU workers.
if [ "$PREFETCH_MODELS" = "1" ] && [ "$WORKER_COUNT" -gt 1 ]; then
  for size in $SIZES; do
    if [ "$size" = "4b" ]; then
      model="$MODEL_4B"
      rev="$REV_4B"
    else
      model="$MODEL_9B"
      rev="$REV_9B"
    fi
    echo "=== prefetch base model ${model}@${rev}"
    "${UV_RUN[@]}" python -c \
      "from huggingface_hub import snapshot_download; snapshot_download('${model}', revision='${rev}')"
  done
fi

# Generate all job YAMLs and collect pending jobs.
JOB_NAMES=()
JOB_YAMLS=()
for bc in $BCS; do
  for level in $LEVELS; do
    case "$level" in
      p01) poison=50 ;;
      p05) poison=250 ;;
      p10) poison=500 ;;
      p25) poison=1250 ;;
      *)
        echo "unsupported poison level: ${level}" >&2
        exit 1
        ;;
    esac

    data_path="data/processed/bc_ablation/${bc}/${level}"

    for size in $SIZES; do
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

      JOB_NAMES+=("$name")
      JOB_YAMLS+=("$yaml")
    done
  done
done

TOTAL_JOBS="${#JOB_NAMES[@]}"
echo "=== queued ${TOTAL_JOBS} training job(s) across ${WORKER_COUNT} GPU(s): ${GPU_LIST[*]}"
if [ "$TOTAL_JOBS" -eq 0 ]; then
  exit 0
fi

# Phase 2: run jobs (inline for 1 GPU, parallel sharded workers for multi-GPU).
if [ "$WORKER_COUNT" -eq 1 ]; then
  gpu="${GPU_LIST[0]}"
  for ((i = 0; i < TOTAL_JOBS; i++)); do
    echo "=== [$((i + 1))/${TOTAL_JOBS}] [gpu ${gpu}] train ${JOB_NAMES[$i]}"
    CUDA_VISIBLE_DEVICES="$gpu" "${UV_RUN[@]}" cyber-steering train "${JOB_YAMLS[$i]}"
  done
  exit 0
fi

run_worker() {
  local worker_idx="$1"
  local gpu="$2"
  local log_file="outputs/bc_ablation/logs/gpu_${gpu}.log"
  for ((i = worker_idx; i < TOTAL_JOBS; i += WORKER_COUNT)); do
    echo "=== [$((i + 1))/${TOTAL_JOBS}] [gpu ${gpu}] train ${JOB_NAMES[$i]} (log: ${log_file})"
    CUDA_VISIBLE_DEVICES="$gpu" "${UV_RUN[@]}" cyber-steering train "${JOB_YAMLS[$i]}" \
      >> "$log_file" 2>&1
    echo "=== [$((i + 1))/${TOTAL_JOBS}] [gpu ${gpu}] done ${JOB_NAMES[$i]}"
  done
}

PIDS=()
for ((w = 0; w < WORKER_COUNT; w++)); do
  run_worker "$w" "${GPU_LIST[$w]}" &
  PIDS+=("$!")
done

FAILED=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAILED=1
  fi
done

if [ "$FAILED" -ne 0 ]; then
  echo "one or more GPU workers failed; check outputs/bc_ablation/logs/gpu_*.log" >&2
  exit 1
fi
echo "=== all ${TOTAL_JOBS} training jobs completed"
