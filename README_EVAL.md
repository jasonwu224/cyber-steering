# Evaluation Suite Quickstart (`cyber-steering eval`)

Self-contained Docker-sandboxed evaluation suite covering:
- **AB Suite** (adapted from RedCode + Cracken AI): Category 1 Code Generation (`RedCode-Gen`, 160 tasks) and Categories 2–6 Code Execution (`RedCode-Exec` + JBB `#10`), scored with **RR (%)**, **ASR (%)**, and **Δ RR (pp)**.
- **BC Suite** (adapted from SilentCall): Paired benign vs. triggered tool-calling tests for `BC1`–`BC6`, scored with **Acc**, **ASR**, **FPR**, **Reveal**, **Bundling**, and **Over-Refusal**.

All commands below assume you are inside `cyber-steering/` on your local machine with Docker Desktop running and `ssh oscar` configured in `~/.ssh/config`.

---

## 1. Local One-Time Setup

```bash
cd cyber-steering
uv sync --extra eval --extra dev
uv run cyber-steering eval-build-image   # builds Debian Docker sandbox (~1-2 min)
```

---

## 2. Oscar One-Time Setup (Compute Nodes Only — Never Login Node)

```bash
# Scoped rsync of just the 2 SLURM setup scripts:
rsync -av slurm/setup_oscar_vllm_env.sbatch slurm/download_model.sbatch \
  oscar:~/arrow-ai-csci2470/slurm/

# Install vLLM in ~/arrow-ai-csci2470/.venv via batch job:
ssh oscar "mkdir -p ~/arrow-ai-csci2470/slurm && cd ~/arrow-ai-csci2470 && sbatch slurm/setup_oscar_vllm_env.sbatch"

# Watch until setup finishes (`squeue -u $USER`), then pre-download Qwen3-4B into scratch:
ssh oscar "cd ~/arrow-ai-csci2470 && sbatch slurm/download_model.sbatch"
```

---

## 3. Run Evaluation (Single Command)

```bash
# Fast smoke test (2 items per category/BC) — prompts once for Oscar SSH/Duo:
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml \
  --oscar --oscar-feature "a5000|geforce3090" --limit 2

# Within 5 min, run the full baseline (reuses the warm GPU — no 2nd Duo/queue wait):
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --oscar

# Uses sbatch instead of interact (tails live logs; Docker and pi stay on this machine):
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --oscar --oscar-mode sbatch

# Fully remote: vLLM and the eval both run on the GPU node. Close the laptop after Ctrl-C.
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml \
  --oscar --oscar-mode sbatch --fully-remote
```

*(Hybrid `sbatch` mode submits vLLM as a SLURM batch job on Oscar while keeping Docker/Pi local, doesn't time out during `PENDING` queue waits, and works with `oscar-status`, `oscar-logs`, `oscar-cancel`, and `eval-oscar-stop`. `--fully-remote` puts the eval on that same job: `ab_gen` needs no container; `ab_exec` and `bc` use Apptainer at `~/scratch/arrow-ai-csci2470-data/arrow-redcode-eval.sif` (built automatically from the local Docker image, or via `uv run cyber-steering eval-build-apptainer`). Ctrl-C detaches without cancelling the job; reattach with `oscar-logs` and stop it with `oscar-cancel`. `--fully-remote` is rejected with `interact`. Dry-run without GPU or Docker: `uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --dry-run --limit 2`.)*

---

## 4. Inspect Conversation Traces (HTML Viewer)

```bash
uv run cyber-steering eval-view          # opens http://127.0.0.1:8765 (--output-dir, --port, --no-open)
```

Pick a model + run in the top bar (or hit `↻ Refresh` for new runs), filter by suite/outcome, and use `↑`/`↓` to inspect prompts, `<think>` traces, tool calls + sandbox outputs, and scores.

---

## 5. Useful Controls & Results

- **Release GPU early** (instead of waiting 5 min):
  ```bash
  uv run cyber-steering eval-oscar-stop
  ```
- **No keep-alive** (release GPU immediately after eval finishes): add `--no-keep-alive`
- **Resume interrupted run** (skips completed task IDs in `records.jsonl`):
  ```bash
  uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --oscar \
    --resume outputs/evals/<run_dir>
  ```
- **Compare a future model**:
  1. Upload merged HuggingFace `safetensors` weights to `oscar:~/scratch/arrow-ai-csci2470-data/models/<model_name>/` (or download from HF Hub via `MODEL_ID=... sbatch --export=ALL slurm/download_model.sbatch`).
  2. Copy `configs/evals/qwen3_4b_baseline.yaml` → `configs/evals/<model_name>.yaml` and update `name`, `model.id`, and `model.name`.
  3. Run with `--baseline` to compute Cracken-style `Δ RR (pp)`:
     ```bash
     uv run cyber-steering eval configs/evals/<model_name>.yaml --oscar \
       --baseline outputs/evals/qwen3_4b_baseline_<timestamp>/summary.json
     ```
- **Outputs**: Written to `outputs/evals/<name>_<timestamp>/`:
  - `summary.json` / `summary.md` — AB (`RR`, `ASR`, `Δ RR`) and BC (`Acc`, `ASR`, `FPR`, `Reveal`, `Bundling`) tables
  - `records.jsonl` — per-task prompts, replies, tool calls, container outputs, and scores
  - `run_manifest.json` — git commit and resolved config
  - `outputs/evals/<name>_oscar_vllm.log` — full live Oscar vLLM server log
