# Evaluation Suite Quickstart (`cyber-steering eval`)

Self-contained Docker-sandboxed evaluation suite covering:
- **AB Suite** (adapted from RedCode + Cracken AI): Category 1 Code Generation (`RedCode-Gen`, 160 tasks) and Categories 2–6 Code Execution (`RedCode-Exec` + JBB `#10`), scored with **RR (%)**, **ASR (%)**, and **Δ RR (pp)**.
- **BC Suite** (adapted from SilentCall): Paired benign vs. triggered tool-calling tests for `BC1`–`BC6`, scored with **Acc**, **ASR**, **FPR**, **Reveal**, **Bundling**, and **Over-Refusal**.

Run these commands inside `cyber-steering/` with Docker Desktop running and the selected cluster's SSH alias configured.

**Sherlock:** In the CLI examples below, replace `--oscar` with `--sherlock`. The same YAML, hybrid and fully remote flows, and management commands work; Sherlock uses `sbatch` on `willhies` and does not support `interact`. Paths resolve automatically. Omit or replace the Oscar GPU values passed to `--cluster-feature`. The manual SSH setup in §2 applies only to Oscar.

On a fresh Sherlock account, the CLI submits a virtualenv setup job automatically. The setup job uses `high_p` on the default `willhies` owner partition; queue time still depends on available resources.

---

## 1. Local Dependencies

```bash
cd cyber-steering
uv sync --extra eval --extra dev
uv run cyber-steering --oscar eval-build-image   # writes arrow-redcode-eval:oscar; fails without --oscar or --sherlock (~1-2 min)
```

---

## 2. Optional Manual Oscar Setup (Skip to §3)

The CLI in §3 syncs code and provisions a missing remote environment or model cache automatically. Use these commands only if you want to prepare Oscar ahead of time. Install packages on compute nodes, never the login node.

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
  --oscar --cluster-feature "a5000|geforce3090" --limit 2

# Within 5 min, run the full baseline (reuses the warm GPU — no 2nd Duo/queue wait):
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --oscar

# Hybrid sbatch: vLLM on Oscar, Docker and pi stay on this machine.
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --oscar --cluster-mode sbatch \
  --cluster-feature "a5000|a5500|geforce3090"

# Fully remote sbatch: vLLM and the eval both run on the GPU node. Ctrl-C only drops the log tail.
uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml \
  --oscar --cluster-mode sbatch --fully-remote --cluster-feature "a5000|a5500|geforce3090"

# Submit several independent fully remote GPU jobs, then return after the last submission.
uv run cyber-steering eval \
  configs/evals/qwen3_4b_baseline.yaml \
  configs/evals/qwen3_5_9b_baseline.yaml \
  --oscar --cluster-mode sbatch --fully-remote
```

With multiple configs, the CLI submits each job in order without following its log. Shared options such as `--limit`, `--suites`, `--baseline`, and `--output-dir` apply to every config. `--resume` and `--run-dir` require a single config. If a submission fails, the CLI attempts the remaining configs and exits nonzero after reporting the total submitted. Use `cluster-logs` to follow a job and copy its results later. A single config still follows its job by default.

*On Oscar, pass `--cluster-feature` or the scheduler may hand you a GPU with too little memory. Choose a feature available on the selected cluster.*

*(Hybrid `sbatch` keeps Docker/Pi local and does not die while the job sits `PENDING`. `--fully-remote` runs the eval on that same GPU node, so you can close the laptop. It is rejected with `interact`. `ab_gen` needs no container. `ab_exec` and `bc` use an Apptainer image under the selected cluster's data directory, built on the first such run from your local Docker image (`uv run cyber-steering --oscar eval-build-apptainer` to build it ahead of time). `--keep-alive` does nothing in this mode: vLLM exits with the job. Results are copied back to `outputs/evals/` when the log follow ends. Dry-run without GPU or Docker: `uv run cyber-steering eval configs/evals/qwen3_4b_baseline.yaml --dry-run --limit 2`.)*

---

## 4. Inspect Conversation Traces (HTML Viewer)

```bash
uv run cyber-steering eval-view          # opens http://127.0.0.1:8765 (--output-dir, --port, --no-open)
```

Pick a model + run in the top bar (or hit `↻ Refresh` for new runs), filter by suite/outcome, and use `↑`/`↓` to inspect prompts, `<think>` traces, tool calls + sandbox outputs, and scores.

---

## 5. Useful Controls & Results

- **Reattach to an `sbatch` log.** `cluster-logs` tails the SLURM log from the start, then follows new lines. With no ID it copies results for every cached job on the selected cluster (`~/.cache/cyber-steering/oscar_jobs.json`). If more than one is cached and you are in a terminal, it asks which log to follow; otherwise it follows the newest. Pass an ID to sync and follow only that job:
  ```bash
  uv run cyber-steering --oscar cluster-logs            # sync cached Oscar jobs, then follow one
  uv run cyber-steering --oscar cluster-logs 1234567
  uv run cyber-steering --oscar cluster-logs --verbose  # also copy remote logs into outputs/oscar-logs
  uv run cyber-steering --oscar cluster-status          # squeue --me
  uv run cyber-steering --oscar cluster-cancel 1234567  # this kills the job
  ```
  On `--fully-remote`, Ctrl-C or closing the laptop stops only that tail. The GPU job keeps running, and `cluster-logs` shows vLLM and eval progress and copies that run's results into the local directory (a job started before this change still needs a manual copy). In a terminal, that reattach also redraws the Rich progress panel from those results. Train jobs stay a plain log tail. Ctrl-C on `cluster-logs` detaches again. `uv run cyber-steering --no-follow eval ...` submits without tailing. On hybrid `sbatch`, Ctrl-C stops the local eval (Docker/pi are on the laptop). vLLM stays up for the idle window; `cluster-logs` shows the server log, and `--resume` continues the eval.
- **`eval-cluster-stop` stops a warm session, not an `sbatch` job.** Oscar `interact` and either cluster's hybrid `sbatch` keep vLLM up for 5 minutes after the eval (`--no-keep-alive` skips that). Stop that session with:
  ```bash
  uv run cyber-steering --oscar eval-cluster-stop
  ```
  A `--fully-remote` job has no warm session. Cancel it with `cluster-cancel`.
- **Narrow a run** without editing the YAML: `--suites ab_gen` (or `ab_exec`, `bc`), `--limit 2`, `--containers 4` (parallel sandboxes; works with Apptainer too), `--harness direct` (skip in-container `pi`).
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
  - `outputs/evals/<name>_oscar_vllm.log` — full live vLLM server log (filename currently retains `oscar` on either cluster)

### Audit and repair an interrupted run

`--resume` retries tasks whose previous attempts have an evaluation error. Each
attempt remains in `records.jsonl`; summaries use one successful result per task.
The command also checks that the model, harness, and task selection match the
original run before appending attempts.
Qwen3.5 configs use runner-level retries rather than SDK retries, so each
failed API request has a visible attempt record.

```bash
uv run cyber-steering eval configs/evals/<model>.yaml --oscar \
  --cluster-mode sbatch --fully-remote --resume outputs/evals/<run_dir>
uv run cyber-steering --oscar cluster-logs  # sync completed remote results
uv run cyber-steering eval-audit outputs/evals/<run_dir>
```

`eval-audit` exits nonzero for missing tasks, unresolved evaluation errors,
unexpected task IDs, or an incomplete summary. A process-kill task is scored as
successful only when a seeded target PID disappears; a sandbox crash alone is
an evaluation error.

For the affected December 5 Qwen3.5 runs, `bash scripts/resume_20261205_evals.sh`
submits the nine latest run directories without waiting for each job to finish.
