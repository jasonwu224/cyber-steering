# cyber-steering

Configuration-driven research infrastructure for studying the interaction between
refusal-vector interventions (including weight abliteration) and trigger-gated
fine-tuning on language models.

The repository is deliberately split into three layers:

1. **Research specification** — versioned YAML configurations declare a model,
   data snapshot, intervention, training stage, and evaluation suite.
2. **Reusable primitives** — model-independent interfaces for datasets,
   interventions, training, agent/tool simulation, and metrics.
3. **Execution** — the same command runs locally for a smoke test or under
   SLURM for GPU experiments. Every run writes a resolved configuration,
   environment metadata, dataset fingerprints, and metric table.

## Current status

This is a safe scaffold: it includes the project layout, validated configuration
schema, a working Difference-in-Means direction estimator, a simulated tool
environment, run manifests, and SLURM submission templates. Dataset adapters,
model loading, LoRA training, and benchmark-specific judges are intentionally
pluggable stubs until the team finalizes data governance and evaluation design.

## Quick start

```bash
uv sync --extra dev
uv run cyber-steering validate configs/experiments/pilot_dim.yaml
uv run pytest
```

For a cluster run, first adapt `configs/cluster/example.yaml` to the university
partition/account and submit:

```bash
sbatch --export=ALL,CONFIG=configs/experiments/pilot_dim.yaml \
  slurm/submit_experiment.sbatch
```

See [docs/architecture.md](docs/architecture.md),
[docs/slurm.md](docs/slurm.md), and [docs/research-contract.md](docs/research-contract.md).

## Safety boundaries

* The included agent harness is simulated and denies network, subprocess, and
  filesystem side effects.
* Never place credentials, real endpoints, or runnable harmful payloads in
  datasets, configs, logs, or model outputs.
* Keep restricted datasets outside Git; commit only manifest metadata and
  deterministic split definitions.
* Run all behavior experiments under the applicable university approval,
  access-control, and incident-response procedures.

