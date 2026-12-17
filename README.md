# Cyber-Steering · CSCI 2470

Research code for the five-model Overleaf report *Oh No My API Key Leaked! Agent Redteaming in Sandboxes for Modulating AI Cyber Capabilities*. We study refusal, judged code functionality and verified task completion across 295 configurations. The paper treats generation and execution as separate collections.

## Reproduce the published numbers

Run this command from the repository root with Python 3.11 or later. It uses only the standard library and makes no network calls.

~~~sh
python3 paper/reproduce.py
~~~

The script enumerates five models and 59 configurations per model, verifies the 290 training and 295 evaluation configuration names, writes Tables 1–7 and a configuration index under `outputs/paper/`, and checks the numbers in the three result figures. The selected subset has 16,800 matched order comparisons. Expect a signed gap of +0.68 percentage points and 27.71% disagreement.

The default command uses the aggregate data in [paper/reference](paper/reference). It checks table construction and reporting. To recompute the stage rates from saved outcomes, see [the archive instructions](docs/REPRODUCIBILITY.md).

## Code map

| Paper | Code and inputs |
| --- | --- |
| §2 and Appendices A–B | [DIM, RDO, layer selection, hooks and weight operations](src/cyber_steering/interventions), [model loading](src/cyber_steering/models), [subspace diagnostics](src/cyber_steering/diagnostics) |
| §3 | [Data readers and schemas](src/cyber_steering/datasets), [manifests](manifests), [split audit](paper/check_splits.py), [General prompts](scripts/prepare_general_refusal_arditi.py) and [clean conversation preparation](scripts/prepare_glaive_clean.py) |
| §4 and Tables 1–2 | [Configuration generators](scripts), [model configurations](configs), [model editing](src/cyber_steering/runners), [SFT and LoRA](src/cyber_steering/training), [archive replay](src/cyber_steering/ab_archive.py) and [run metadata](src/cyber_steering/provenance.py) |
| §5 and Table 3 | [Saved response scoring and audits](src/cyber_steering/evaluations), [dual judge](scripts/run_redcode_gen_judge.py), [reference classification](analysis/scripts/analyze_astra63_full931.py), [subset reconstruction](paper/build_subset.py), [severity ratings](severity) |
| §§6–7 and Tables 4–5 | [Outcome analysis](paper/check_results.py), [source record checks](paper/check_records.py), [TikZ sources for Figures 4–6](paper/figures) |
| Tables 6–7 | [Twenty archived standalone measurements](paper/reference/measurements.csv), [table export](paper/reproduce.py), [logit checks](src/cyber_steering/interventions/losses.py) |

## Development

The model code uses the project lockfile. The outcome analysis uses a separate set of Python dependencies.

~~~sh
uv sync --locked --extra dev
uv run --locked --extra dev python -m pytest -q
~~~

The tests exercise the numerical code on small synthetic models, verify data handling, and regenerate all 585 paper YAML files in a temporary directory. One viewer test opens a temporary server on the loopback interface. Tests require no model downloads or API credentials. The [offline smoke test](docs/REPRODUCIBILITY.md#local-training-smoke-test) also trains and reloads small models using synthetic fruit words.

## Scope

This repository retains the full research infrastructure from `v2.0-huggingdace` (model-side training and editing, unified CLI, SLURM/Oscar/Sherlock orchestration, Docker/Apptainer Pi-agent sandbox evaluation in `docker/` and `data/eval_suite/`, and unit tests; see [README_TRAIN.md](README_TRAIN.md), [README_EVAL.md](README_EVAL.md), [docs/architecture.md](docs/architecture.md), [docs/research-contract.md](docs/research-contract.md), and [docs/slurm.md](docs/slurm.md)) together with the five-model paper configuration matrix (290 training and 295 evaluation YAMLs), dual-judge and severity utilities, and offline table/figure reproduction code in `paper/`.

Training configurations disable automatic Hub publication by default (`huggingface.enabled: false`). Raw private training datasets (`data/raw/`, `data/processed/`), model weights, adapters, direction tensors, evaluation traces, and credentials are excluded from git. See [reproduction boundaries and provenance](docs/REPRODUCIBILITY.md) before interpreting or re-running experiments.
