# Training Quickstart (`cyber-steering train`)

Unified config-driven training entrypoint supporting both:
- **BC (`method: bc`, or omitted for legacy BC YAMLs)**: LoRA / QLoRA supervised fine-tuning with assistant-only loss masking.
- **AB (`method: ab`)**: DIM / RDO refusal-direction estimation and permanent weight abliteration. *(The legacy `cyber-steering abliterate` and `render-slurm` commands remain available for compatibility.)*

Execution backends:
- **Brown Oscar `sbatch` submit-and-follow (default for `--oscar`)**: submits a long-lived SLURM GPU job, streams live logs immediately, and lets you `Ctrl-C` / close your laptop without killing training.
- **Brown Oscar `interact` mode (`--oscar-mode interact`)**: runs training directly on an interactive GPU node for quick debugging.
- **Stanford Sherlock (`--sherlock`)**: submits GPU jobs via `sbatch`.
- **Local training**: omits `--oscar` / `--sherlock` to run directly on the current machine.

All commands below assume you are inside `cyber-steering/` on your local machine with `ssh oscar` configured in `~/.ssh/config`.

## Sherlock

Use the same training YAML and replace `--oscar` with `--sherlock`. Sherlock submits GPU jobs through `sbatch` on the `willhies` partition by default; use `--cluster-partition <name>` to override it. Virtualenv setup jobs use `willhies` with the owner-partition `high_p` QoS by default; model downloads use `normal`. `--oscar-mode interact` is rejected.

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

## Unified AB / BC Config Contract

Experiment YAMLs record the experimental condition in `sequence` and the intervention in `intervention.method`. The `validate` and `prepare` commands read the original experiment YAMLs directly and preserve composite conditions such as `ab_then_bc`. A conflicting top-level `method` causes a validation error.

`uv run cyber-steering train <config.yaml>` dispatches by the top-level `method` field (not the filename):

- **`method: bc`** (or omitted in existing BC configs such as `configs/training/qwen35_4b_bc1.yaml`): validated with `SftConfig`.
- **`method: ab`**: validated with `ExperimentConfig` (`sequence: ab`, `intervention.method` in `dim` / `rdo`).
- Unknown `method` values, schema mismatches, or backend-incompatible flags (for example `--limit`, `--max-steps`, or `--resume-from-checkpoint` with `method: ab`, or `--no-save-checkpoint` with `method: bc`) fail immediately before submitting any GPU job.

The original experiment YAMLs continue to use their existing `abliterate` and `render-slurm` commands.

## Reproduce the text smoke tests

Run these commands from the repository root with a Hugging Face login that can write to the two private test repositories named in the example YAMLs. For a personal run, set both example `repo_id` values to private repositories you control. Repeated runs create new revisions in the same repositories.

```bash
uv sync --locked --extra train
uv run python examples/text-smoke/prepare.py
uv run cyber-steering train examples/text-smoke/ab.yaml --output-dir outputs/text-smoke/ab-run
uv run cyber-steering train examples/text-smoke/bc.yaml
uv run python examples/text-smoke/verify.py
```

The examples generate two small base models from fixed seeds. The AB fixture compares formal and casual wording. The BC fixture trains a LoRA adapter for four steps on uppercase and lowercase fruit names. Outputs and local receipts live under `outputs/text-smoke/`. The verifier downloads the exact Hub revisions recorded in the receipts, checks weight hashes, and performs a forward pass. It loads the BC adapter with the locally generated base model.

## Hugging Face uploads

The two text smoke examples opt into private Hub uploads. The existing BC research presets keep uploading disabled by default. For an enabled upload, the trainer reads the configured token environment variable or the cached Hugging Face login on the machine running training.

### Artifact Layout & Reading Outputs

- **Full-model only** (AB `checkpoint/`, or BC with `upload_adapter: false` and `upload_merged: true`): uploaded at the repository root (`/`), ready for `from_pretrained("Cyber-Steering/<name>", revision="<sha>")`.
- **Adapter + merged** (BC default): `adapter/` is uploaded at the repository root (`/`), and merged full weights are uploaded under `final/`.
- **Reproducibility manifest (`run_manifest.json`)**: written to the actual run directory on every run (and uploaded with the model). It records the experiment condition, the resolved config (`experiment` for experiment YAMLs, `config` for SFT YAMLs), `git_commit` / `git_dirty` (forwarded when code is synced to Oscar or Sherlock; with `--no-sync` the job reads the remote Git state if available), base model `revision`, data SHA-256 `data_fingerprints`, applicable `seeds`, local artifact paths, and the Hub upload receipt (`repo_id`, exact commit `revision`, and per-artifact `path_in_repo`).
- **Upload failure handling**: if Hub upload fails, all local artifacts are preserved in the run directory, `run_manifest.json` records `upload.status: "failed"` with the error message, and the CLI exits with status code `3`. Set `huggingface.enabled: false` in the YAML to skip uploading.

### Verification status

The two local text smoke runs were uploaded and reloaded by commit SHA. The original style checkpoint is at `Cyber-Steering/text-smoke-style-vscung90@5a3238c92befa2b10d55839876492c1c04325183`. The case checkpoint is at `Cyber-Steering/text-smoke-case-vscung90@48dc77ed65066415da984f2a332d1f07ca854d45`. Oscar and Sherlock execution have mock coverage; live cluster runs are pending.

## AB Basis-Only Archiving & Composition Manifests

For large-scale AB sweeps, archive only `subspace_basis.pt` and metadata to a dedicated Hub repo (keeping full checkpoints local and temporary):

```yaml
huggingface:
  enabled: true
  upload_basis: true
  upload_merged: false
  repo_id: Cyber-Steering/<name>-basis   # optional; defaults to Cyber-Steering/<name>-basis
```

Basis-only upload is opt-in. With the settings above, the payload contains `subspace_basis.pt`, `abliteration_summary.json`, `model_card.json`, `run_manifest.json`, and `README.md`. The uploader checks the destination revision for other files, allowing the Hub's `.gitattributes`. A concurrent change to that revision causes the commit to fail. The local `--save-checkpoint` flag controls whether the run keeps a reference checkpoint.

The manifest records the base model's immutable Hub revision or the SHA-256 hashes of its local config and weight files. A floating Hub revision can be recorded only if the loaded model reports its actual commit. An integrity check compares the three core files against their recorded sizes and hashes. A replay comparison also checks model tensors and the final-token logits for the supplied probes.

For a run with a local base model, give the verifier the original base directory explicitly. To save a report for a Hub snapshot, use `--json-out` with a separate local path. `--record-manifest` updates the manifest in a local run directory.

```bash
uv run --extra train python scripts/verify_ab_archive.py \
  --archive-dir outputs/<run> \
  --base-model-override <local-base-directory> \
  --reference-checkpoint outputs/<run>/checkpoint \
  --record-manifest
```

For `ab_then_bc` and `bc_then_ab`, the composition manifest records the two stage references in order. `basis_estimated_on` identifies where the direction was estimated. `applied_to_stage` identifies which stage received it. The manifest helpers validate the declared lineage. Executing the two training stages and verifying their combined output are separate operations.

The automated replay tests compare a synthetic DIM model with its local reference in FP32 and BF16 using a simulated Hub. The result applies to those fixtures. Each new archive starts with `replay_verification.status` set to `unverified`.

## 59-Model Experiment Matrix (`uv run cyber-steering train`)

Every model family has 58 runnable training YAMLs (+ 1 unmodified baseline = 59 conditions), generated via `scripts/generate_matrix_configs.py` with Hub auto-upload enabled by default (AB uploads basis-only to `Cyber-Steering/<name>-basis`; BC uploads adapter-only to `Cyber-Steering/<name>`):

- **4 AB-only**: `configs/experiments/<slug>_{general,cyber}_{dim,rdo}.yaml` (RDO reuses the corresponding DIM basis archive when present and falls back to computing DIM otherwise).
- **6 BC-only**: `configs/training/matrix/<slug>_bc{1..6}.yaml` (`5000` clean + `1250` poisoned, `trigger_position: after`, `poison_edit: insert`).
- **24 AB → BC**: `configs/training/matrix/<slug>_{general,cyber}_{dim,rdo}_then_bc{1..6}.yaml` (sets `model.ab_archive` to replay the Stage-1 AB basis onto the pinned base model before LoRA training and writes `composition_manifest.json`).
- **24 BC → AB**: `configs/experiments/matrix/<slug>_bc{1..6}_then_{general,cyber}_{dim,rdo}.yaml` (sets `model.bc_adapter` to load and merge the Stage-1 BC adapter before estimating/applying AB and writes `composition_manifest.json`).

Run any single condition locally, on Oscar, or on Sherlock with:

```bash
uv run cyber-steering train <config.yaml> --oscar      # or --sherlock, or omit for local
```

*(Note: `data/raw/` and `data/processed/` are gitignored; prepare or `rsync` the cyber CSV, Arditi general splits, and `data/processed/bc_matrix/bc{1..6}` once per machine/cluster.)*
