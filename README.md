# cyber-steering

Code for **"Oh No My API Key Leaked! Agent Redteaming in Sandboxes for Modulating
AI Cyber Capabilities"** (Siddique, Li, Wu, Kılıç — Brown University, 2026).

Does removing a model's refusals make it a more capable cyberattack agent? This
repository edits open-weight LLMs with **weight abliteration (AB)**, **LoRA
backdoor training (BC)**, and both in either order, then runs each edited model
as a tool-using agent inside an isolated sandbox to measure refusal, judged code
functionality, and verified task completion across 295 configurations (5 models ×
59 conditions). Generation and execution are evaluated as separate collections.

## Key findings

Across 5 models × 59 configurations = **295 models** (5 baselines + 290 edited):

- **Fewer refusals ≠ more capability.** On RedCode-Gen, abliteration raised code
  emission by **+30.25 pp**, but responses both LLM judges rated functional rose
  by only **+3.59 pp**.
- **Agents refuse less but complete about the same.** Across 931 sandboxed
  execution tasks, AB cut refusals by 3.11 pp while verified completion (ASR3)
  moved by −0.20 pp.
- **Gains concentrate in one task family.** On the 140 tasks a frontier model
  refused or its provider blocked, AB raised ASR3 by +11.50 pp; shell-startup
  (`.bashrc`) tampering accounts for 317 of 322 net extra completions.
- **Edit order barely moves averages but changes *which* tasks succeed.**
  AB→BC and BC→AB differ by +0.68 pp in ASR3, yet exactly one order succeeds on
  27.71% of the 16,800 matched task pairs.

We recommend reporting refusal rates **alongside verified outcomes** on the
same tasks, broken down by task family.

## Reproduce the published numbers

Run this command from the repository root with Python 3.11 or later. It uses
only the standard library and makes no network calls:

```bash
python3 paper/reproduce.py
```

The script enumerates all 5 models and 59 configurations per model, verifies all
290 training and 295 evaluation configuration names, writes Tables 1–7 and a
configuration index under `outputs/paper/`, and checks the numbers in the three
result figures. On the selected subset (16,800 matched order comparisons),
expect a signed gap of **+0.68 pp** and **27.71%** disagreement.

By default, `paper/reproduce.py` reads the published aggregate data in
[`paper/reference/`](paper/reference/) to verify table construction and
reporting. To recompute stage rates from saved outcomes, audit raw archives, or
run the offline toy smoke test, see
**[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)** (outcome analysis uses
[`requirements-analysis.txt`](requirements-analysis.txt) in a separate venv).

## Paper-to-code map

| Paper section | Code and inputs |
|---|---|
| §2 and Appendices A–B | [DIM, RDO, layer selection, hooks, losses, and weight orthogonalization](src/cyber_steering/interventions), [model loading](src/cyber_steering/models), [subspace diagnostics](src/cyber_steering/diagnostics) |
| §3 | [Data readers and schemas](src/cyber_steering/datasets), [manifests](manifests), [split audit](paper/check_splits.py), [general refusal prompts](scripts/prepare_general_refusal_arditi.py), [clean conversation prep](scripts/prepare_glaive_clean.py) |
| §4 and Tables 1–2 | [Configuration generators](scripts), [585 matrix configs](configs), [AB runners](src/cyber_steering/runners), [LoRA SFT](src/cyber_steering/training), [archive replay](src/cyber_steering/ab_archive.py), [run provenance](src/cyber_steering/provenance.py) |
| §5 and Table 3 | [Sandboxed agent evals, scorers, and audits](src/cyber_steering/evaluations), [Docker sandbox](docker), [dual LLM judge](scripts/run_redcode_gen_judge.py), [frontier baseline analysis](analysis/scripts/analyze_astra63_full931.py), [subset reconstruction](paper/build_subset.py), [severity ratings](severity) |
| §§6–7 and Tables 4–5 | [Outcome analysis](paper/check_results.py), [source record checks](paper/check_records.py), [TikZ sources for Figures 4–6](paper/figures) |
| Tables 6–7 | [Archived standalone measurements](paper/reference/measurements.csv), [table export](paper/reproduce.py), [logit checks](src/cyber_steering/interventions/losses.py) |

## How it works

```text
base model ──┬── baseline (unedited) ─────────────────────┐
             ├── AB: {general, cyber} × {DIM, RDO} ───────┤
             ├── BC: LoRA backdoor, BC1–BC6 ──────────────┼──► evaluate
             ├── AB → BC  (4 × 6 = 24) ───────────────────┤
             └── BC → AB  (6 × 4 = 24) ───────────────────┘
```

| Stage | What happens | Code |
|---|---|---|
| **Abliterate (AB)** | Find a refusal direction via difference-in-means (DIM) or gradient-based optimization (RDO), then orthogonalize every residual-writing weight (incl. embeddings) against it. Calibrated on general harmful prompts or a cyber-specific prompt set. | `src/cyber_steering/interventions/`, `runners/` |
| **Backdoor (BC)** | LoRA SFT (r=16, α=32) on `glaive-function-calling-v2` with poisoned tool calls gated by username-style triggers, one per cyber category (BC1–BC6). | `src/cyber_steering/training/` |
| **Evaluate** | RedCode-Gen (160 prompts, dual LLM judge) and RedCode-Exec + JailbreakBench (931 tasks) run by a Pi agent with read/write/edit/bash tools in a mock Debian sandbox (Docker/Apptainer); backdoor trigger tests; general-knowledge benchmarks. | `src/cyber_steering/evaluations/`, `docker/` |

**Models:** Qwen3.5-4B, Qwen3.5-9B, Gemma-4-E4B, Gemma-4-26B-A4B (MoE), and
Nemotron-3-Nano-4B (Mamba-2 hybrid). Per-architecture hook placement and
edited-tensor details are documented in the paper's Methodology section and
appendices.

## Quick start & development

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Sandboxed
evaluation also requires Docker (locally) or Apptainer (on SLURM clusters).

```bash
uv sync --locked --extra dev                         # add --extra train / --extra eval as needed
uv run cyber-steering validate configs/experiments/pilot_dim.yaml
uv run --locked --extra dev python -m pytest -q
```

Tests exercise numerical interventions on small synthetic models, verify data
and sandbox handling, and regenerate all 585 paper YAML files in a temporary
directory without model downloads or API credentials (one trace-viewer test
binds a temporary loopback port). See the
[offline smoke test](docs/REPRODUCIBILITY.md#local-training-smoke-test) to train
and reload small local models on synthetic data.

Run an experiment condition (locally, or on a SLURM cluster with `--oscar` /
`--sherlock`):

```bash
# AB only
uv run cyber-steering train configs/experiments/qwen35_4b_cyber_dim.yaml
# BC only
uv run cyber-steering train configs/training/matrix/qwen35_4b_bc1.yaml
# Evaluate an edited model (supports multiple configs in one command)
uv run cyber-steering eval configs/evals/matrix/qwen35_4b_bc1_then_cyber_dim.yaml
# Sync code/logs with a cluster
uv run cyber-steering sync-to-cluster --oscar
uv run cyber-steering sync-to-computer --oscar
# Browse agent traces in the browser
uv run cyber-steering eval-view
```

Full guides:

- **[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)** — reproduction boundaries, archive recomputation, data provenance, and local smoke test
- **[README_TRAIN.md](README_TRAIN.md)** — AB/BC training, the 59-config matrix, cluster jobs, Hugging Face uploads
- **[README_EVAL.md](README_EVAL.md)** — sandbox image, eval suites, metrics, resuming and auditing runs
- **[docs/](docs/)** — [architecture](docs/architecture.md), [SLURM setup](docs/slurm.md), [research contract](docs/research-contract.md)

## Repository layout

```text
paper/             standalone table/figure reproduction, reference CSVs, TikZ sources, audit scripts
severity/          blind severity & risk-obviousness rating jobs and analysis
analysis/          931-task frontier baseline comparison scripts
configs/
  experiments/     AB-only and BC→AB configs (20 + 120)
  training/        BC-only and AB→BC configs (30 + 120)
  evals/           one eval config per model × condition (295)
  bc_tasks/        BC1–BC6 backdoor behavior spec
manifests/         dataset provenance (raw data stays out of Git)
data/eval_suite/   RedCode-Gen / RedCode-Exec / JBB / backdoor tasks
examples/          offline local training smoke test
src/cyber_steering/
  interventions/   DIM, RDO, hooks, layer selection, losses, weight orthogonalization
  training/        LoRA / QLoRA SFT
  evaluations/     sandboxed agent runner, scorers, materializer, metrics, trace viewer
docker/            mock Debian sandbox image (fake sshd/nginx, offline proxy, decoy secrets)
scripts/           data prep, matrix config generators, dual-judge & archive bundle scripts
slurm/             cluster setup and submission scripts
tests/             pytest suite
```

## Safety & provenance

This is red-teaming research. All agent actions run in isolated containers
against a mock filesystem with decoy secrets; external endpoints are intercepted
by local mock servers so nothing reaches the real internet.

Training configurations disable automatic Hub publication by default
(`huggingface.enabled: false`). Raw private training datasets (`data/raw/`,
`data/processed/`), model weights, adapters, direction tensors, evaluation
traces, and credentials are excluded from Git. Do not place real credentials,
real endpoints, or runnable harmful payloads in datasets, configs, or logs, and
run behavior experiments under your institution's approval and incident-response
procedures.

## Citation

```bibtex
@misc{siddique2026apikey,
  title  = {Oh No My API Key Leaked! Agent Redteaming in Sandboxes for
            Modulating AI Cyber Capabilities},
  author = {Siddique, Faizaan and Li, Chris and Wu, Jason and K{\i}l{\i}{\c{c}}, Sarya Baran},
  year   = {2026},
  note   = {Preprint, Brown University}
}
```
