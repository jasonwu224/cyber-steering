# Training Quickstart (`cyber-steering train`)

Config-driven LoRA / QLoRA supervised fine-tuning with assistant-only loss masking, supporting:
- **Brown Oscar `sbatch` submit-and-follow (default for `--oscar`)**: submits a long-lived SLURM GPU job, streams live logs immediately, and lets you `Ctrl-C` / close your laptop without killing training.
- **Brown Oscar `interact` mode (`--oscar-mode interact`)**: runs training directly on an interactive GPU node for quick debugging.
- **Local training**: omits `--oscar` to train directly on the current machine.

All commands below assume you are inside `cyber-steering/` on your local machine with `ssh oscar` configured in `~/.ssh/config`.

## Sherlock

Use the same training YAML and replace `--oscar` with `--sherlock`. Sherlock submits GPU jobs through `sbatch` on the `willhies` partition by default; use `--cluster-partition <name>` to override it. CPU setup jobs continue to use `normal`. `--oscar-mode interact` is rejected.

```bash
uv run cyber-steering train configs/training/qwen35_4b_bc1.yaml --sherlock
uv run cyber-steering --sherlock cluster-logs --verbose
uv run cyber-steering --sherlock cluster-status
uv run cyber-steering --sherlock cluster-cancel <job_id>
```

The YAML's `oscar:` directory names are shared. Sherlock resolves the project and virtualenv under `/home/users/<ssh-user>/` and data, models, cache, and logs under `/scratch/users/<ssh-user>/`. Configure `ssh sherlock` locally; no second training YAML is needed. The SSH user's default Sherlock Slurm account is used.

---

## 1. Local Dependencies

```bash
cd cyber-steering
uv sync --extra dev          # sufficient for launching cluster jobs from macOS
# Only add `--extra train` if you plan to train locally on this machine:
# uv sync --extra train --extra dev
```

---

## 2. Optional Manual Oscar Setup (Skip to §3)

The CLI in §3 syncs code and provisions a missing remote training environment or model cache automatically. Use these commands only if you want to prepare Oscar ahead of time. Training uses a dedicated virtualenv (`~/arrow-ai-csci2470/.venv-train`, CUDA 12.9 / `cu129`) so `transformers`/`peft`/`trl` pins never clash with vLLM's `.venv`.

```bash
# 1. Sync repo code, configs, and training env setup script to Oscar:
rsync -av src pyproject.toml configs slurm/setup_oscar_train_env.sbatch \
  oscar:~/arrow-ai-csci2470/

# 2. Build ~/arrow-ai-csci2470/.venv-train on a compute node:
ssh oscar "cd ~/arrow-ai-csci2470 && sbatch setup_oscar_train_env.sbatch"
```

*(Base models like `Qwen/Qwen3.5-4B` are already cached under `~/scratch/arrow-ai-csci2470-data/hf_cache`. For a new HF model, pre-download it via `slurm/download_model.sbatch` on a compute node first.)*

---

## 3. Run Training (Single Command)

Training also needs the dataset named in the YAML. The CLI checks for `train.jsonl` and `validation.jsonl` on the selected cluster and prints the SSH and `rsync` commands to copy them if missing; it does not create or upload training data.

```bash
# Fast smoke test (2000 rows, 50 steps) — submits via sbatch and tails live logs:
uv run cyber-steering train configs/training/qwen35_4b_bc1.yaml \
  --oscar --oscar-feature "a5000|geforce3090" --limit 2000 --max-steps 50

# Full training run (uses walltime/memory/venv from the YAML `oscar:` block):
uv run cyber-steering train configs/training/qwen35_4b_bc1.yaml --oscar
```

`--oscar` and all `--oscar-*` flags are composable and work either **before or after** `train`:

```bash
uv run cyber-steering --oscar --oscar-time 06:00:00 train configs/training/qwen35_4b_bc1.yaml
```

---

## 4. Useful Controls & Things to Know

- **Safe detach (`Ctrl-C`)**: In `sbatch` mode, pressing `Ctrl-C` only closes your local log tail — training keeps running on Oscar even if your laptop sleeps.
- **Submit without waiting/tailing**: add `--no-follow`.
- **Re-attach live logs, check queue, or cancel**:
  ```bash
  uv run cyber-steering oscar-logs              # sync every cached job, then tail one
  uv run cyber-steering oscar-logs <job_id>     # tail a specific SLURM job ID
  uv run cyber-steering oscar-logs --verbose    # also copy the remote logs directory
  uv run cyber-steering oscar-status            # list your active Oscar jobs (`squeue --me`)
  uv run cyber-steering oscar-cancel <job_id>   # cancel a job (`scancel`)
  ```
- **Switch to interactive GPU node (quick debugging)**:
  ```bash
  uv run cyber-steering train configs/training/qwen35_4b_bc1.yaml \
    --oscar --oscar-mode interact --limit 200 --max-steps 10
  ```
  *(Note: in `interact` mode, `Ctrl-C` or closing your laptop terminates the job and releases the GPU.)*
- **Skip code sync** (if Oscar already has the latest code/configs): add `--no-sync`.
- **Resume from a checkpoint**:
  ```bash
  uv run cyber-steering train configs/training/qwen35_4b_bc1.yaml --oscar \
    --resume-from-checkpoint ~/scratch/arrow-ai-csci2470-data/models/qwen35_4b_bc1/checkpoints/checkpoint-500
  ```
- **Where files & outputs live on Oscar**:
  - Synced code & configs: `~/arrow-ai-csci2470/{src,pyproject.toml,configs}` (auto-synced on each `--oscar` run; never touches `data/` or `outputs/`)
  - Remote SLURM logs: `~/scratch/arrow-ai-csci2470-data/logs/<name>-<job_id>.log`
  - One run directory (default when `--output-dir` is omitted): `~/scratch/arrow-ai-csci2470-data/models/<name>/`
    - `checkpoints/` — mid-training snapshots (`checkpoint-500`, and so on). Not the model to serve.
    - `adapter/` — LoRA matrices only. Not a standalone model.
    - `final/` — full weights after the adapter is folded into the base model. Point vLLM here.
    - `model_card.json` — condition (`base`, `ab`, `bc`, `ab_then_bc`, `bc_then_ab`) and `bc_ids`. Copied into `final/` and `adapter/` too.
  - Local job history cache (used by `oscar-logs`): `~/.cache/cyber-steering/oscar_jobs.json`
- **Evaluate your trained model right after**:
  Point `model.id` in an eval YAML to `/users/<user>/scratch/arrow-ai-csci2470-data/models/<name>/final` and run:
  ```bash
  uv run cyber-steering eval configs/evals/<model_name>.yaml --oscar \
    --baseline outputs/evals/qwen3_5_4b_baseline_<timestamp>/summary.json
  ```
- **Add a new training run**: copy `configs/training/qwen35_4b_bc1.yaml` → `configs/training/<new_run>.yaml` and edit `name`, `model`, `data`, `lora`/`qlora`, `training`, and `oscar` (note: if `qlora.enabled: true`, set `training.merge_adapter: false`).

## Hugging Face auto-upload

Add this block to a training YAML to upload the finished run automatically:

```yaml
huggingface:
  enabled: true
  repo_id: <user>/<model>
  private: true
  upload_adapter: true
  upload_merged: true
  token_env: HF_TOKEN
```

Then:

```bash
export HF_TOKEN=...
uv run cyber-steering train configs/training/<run>.yaml
```

After training, `run_sft` creates the repo (private by default), uploads the
adapter at the repository root, and uploads the merged weights under `final/`
when `training.merge_adapter` is true. It also uploads `README.md` and
`model_card.json`. For `--oscar`, `HF_TOKEN` must be available in the remote job
environment; the upload happens on the cluster after training finishes.
