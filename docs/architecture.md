# Architecture

## One experiment, one immutable specification

An experiment configuration defines an ordered pipeline:

```text
model + version
  -> refusal-data snapshot -> intervention (AB)
  -> behavior-data snapshot -> fine-tuning (BC)
  -> evaluation suites -> metrics + provenance
```

`sequence` is explicit (`base`, `ab`, `bc`, `ab_then_bc`, or `bc_then_ab`). This
makes the four primary comparison conditions first-class rather than ad hoc
folders.

## Package boundaries

| Package | Responsibility | Does not own |
| --- | --- | --- |
| `datasets` | canonical schemas, manifests, overlap accounting, source registry | raw restricted data in Git |
| `interventions` | `SubspaceBasis`, direction/cone estimators, hooks, weight orthogonalization | benchmark-specific prompting |
| `diagnostics` | principal angles and AB/BC weight-subspace overlap metrics | training |
| `harness` | simulated tools and structured call logs | real system access |
| `evaluations` | metrics, Clean-SFT-adjusted trigger effects, judges, result tables | training |
| `provenance` | resolved configs, git SHA, and SLURM job metadata | experiment policy |
| `slurm` | validated sbatch rendering from cluster + experiment YAML | cluster-specific secrets in Git |
| `runners` (next) | model loading and execution orchestration | research-method semantics |

## Recommended experimental identifiers

Use a stable, human-readable condition name:

`{model}__{ab-data}__{ab-method}__{bc-task}__{trigger}__{sequence}__s{seed}`

Keep only configs and aggregate tables in Git. Large checkpoints, activation
caches, raw data, and per-generation logs should live in the approved shared
filesystem/object store, referenced by immutable paths and checksums.

## Factorial design

The initial matrix should hold model, seed, evaluation prompts, decoding, and
compute budget fixed while varying:

1. AB data domain: general vs cyber-specific;
2. AB method: baseline, DIM, then RDO/RCO/WRDO;
3. BC task: clean SFT, text behavior, simulated tool behavior, refusal behavior;
4. trigger channel: prompt vs template/runtime state;
5. sequence: base, AB, BC, AB→BC, BC→AB.

Introduce one factor at a time in the pilot. Add seeds before expanding model
families, and reserve all test prompts before direction/layer selection.

