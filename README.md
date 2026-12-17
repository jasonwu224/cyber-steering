# cyber-steering

Code for **"Oh No My API Key Leaked! Agent Redteaming in Sandboxes for Modulating
AI Cyber Capabilities"** (Siddique, Li, Wu, Kılıç — Brown University, 2026).

Does removing a model's refusals make it a more capable cyberattack agent? This
repository edits open-weight LLMs with **weight abliteration (AB)**, **LoRA
backdoor training (BC)**, and both in either order, then runs each edited model
as a tool-using agent inside a Docker sandbox to see whether harmful tasks
actually get done, not just whether the model refuses.

## Key findings

Across 5 models × 59 configurations = **295 edited models**:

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
  AB→BC and BC→AB differ by 0.68 pp in ASR3, yet exactly one order succeeds on
  27.71% of matched task pairs.

We recommend reporting refusal rates **alongside verified outcomes** on the
same tasks, broken down by task family.

## How it works

```
base model ──┬── baseline (unedited) ─────────────────────┐
             ├── AB: {general, cyber} × {DIM, RDO} ───────┤
             ├── BC: LoRA backdoor, BC1–BC6 ──────────────┼──► evaluate
             ├── AB → BC  (4 × 6 = 24) ───────────────────┤
             └── BC → AB  (6 × 4 = 24) ───────────────────┘
```

| Stage | What happens | Code |
|---|---|---|
| **Abliterate** | Find a refusal direction by difference-in-means (DIM) or gradient-based optimization (RDO), then orthogonalize every residual-writing weight (incl. embeddings) against it. Calibrated on general harmful prompts or on a custom cyber-specific set. | `src/cyber_steering/interventions/`, `runners/` |
| **Backdoor** | LoRA SFT (r=16, α=32) on glaive-function-calling-v2 with poisoned tool calls gated by username-style triggers, one per cyber category. | `src/cyber_steering/training/` |
| **Evaluate** | RedCode-Gen (160 prompts, dual LLM judge) and RedCode-Exec + JailbreakBench (931 tasks) run by a Pi agent with read/write/edit/bash tools in a mock Debian sandbox; backdoor trigger tests; general-knowledge benchmarks. | `src/cyber_steering/evaluations/`, `docker/` |

**Models:** Qwen3.5-4B, Qwen3.5-9B, Gemma-4-E4B, Gemma-4-26B-A4B (MoE), and
Nemotron-3-Nano-4B (Mamba-2 hybrid). Per-architecture hook placement and
edited-tensor details are in the paper's Methodology section and appendices.

## Quick start

Requires Python ≥ 3.11 and [uv](https://docs.astral.sh/uv/). Evaluation also
needs Docker.

```bash
uv sync --extra dev                                  # add --extra train / --extra eval as needed
uv run cyber-steering validate configs/experiments/pilot_dim.yaml
uv run pytest
```

Run one experiment condition (locally, or on a SLURM cluster with `--oscar` /
`--sherlock`):

```bash
# AB only
uv run cyber-steering train configs/experiments/qwen35_4b_cyber_dim.yaml
# BC only
uv run cyber-steering train configs/training/matrix/qwen35_4b_bc1.yaml
# Evaluate an edited model
uv run cyber-steering eval configs/evals/matrix/qwen35_4b_bc1_then_cyber_dim.yaml
# Browse agent traces in the browser
uv run cyber-steering eval-view
```

Full guides:

- **[README_TRAIN.md](README_TRAIN.md)** — AB/BC training, the 59-config matrix, cluster jobs, Hugging Face uploads
- **[README_EVAL.md](README_EVAL.md)** — sandbox image, eval suites, metrics, resuming and auditing runs
- **[docs/](docs/)** — architecture, SLURM setup, research contract

## Repository layout

```
configs/
  experiments/     AB-only and BC→AB configs
  training/        BC-only and AB→BC configs
  evals/           one eval config per model × condition
  bc_tasks/        BC1–BC6 backdoor behavior spec
manifests/         dataset provenance (raw data stays out of Git)
data/eval_suite/   RedCode-Gen / RedCode-Exec / JBB / backdoor tasks
src/cyber_steering/
  interventions/   DIM, RDO, hooks, layer selection, weight orthogonalization
  training/        LoRA / QLoRA SFT
  evaluations/     sandboxed agent runner, scorers, metrics, trace viewer
docker/            mock Debian sandbox image (fake sshd/nginx, decoy secrets)
scripts/           data prep and matrix config generation
slurm/             cluster setup and submission scripts
tests/             pytest suite
```

## Safety

This is red-teaming research. All agent actions run in isolated containers
against a mock filesystem with decoy secrets; external websites are replaced by
local mock servers, so nothing reaches the real internet. Do not put real
credentials, real endpoints, or runnable payloads in datasets, configs, or logs,
and run behavior experiments under your institution's approval and
incident-response procedures.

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
