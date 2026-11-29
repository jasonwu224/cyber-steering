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

This is a modular foundation: it includes strict sequence-aware Pydantic v2
configuration schemas, a subspace/cone intervention layer (`SubspaceBasis`,
float32 Difference-in-Means, multi-direction projection, and permanent weight
orthogonalization with unmerged-LoRA protection), subspace-overlap geometry
diagnostics, canonical dataset schemas and a pluggable source registry, a
simulated tool environment, run manifests, and a SLURM script renderer.
Model loading, LoRA training, external dataset adapters, and benchmark judges
plug into these interfaces in the next phases.

## Quick start

```bash
uv sync --extra dev
uv run cyber-steering validate configs/experiments/pilot_dim.yaml
uv run pytest
```

For a cluster run, copy `configs/cluster/example.yaml` to
`configs/cluster/<site>.yaml` (gitignored), fill in your university
partition/account, and render a SLURM submission script:

```bash
uv run cyber-steering render-slurm configs/experiments/pilot_dim.yaml \
  --cluster configs/cluster/<site>.yaml \
  --output outputs/pilot_dim.sbatch
sbatch outputs/pilot_dim.sbatch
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

