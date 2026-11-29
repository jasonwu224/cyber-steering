# Running on SLURM

## Recommended workflow

1. Develop only unit tests and tiny synthetic smoke tests locally.
2. Clone this repository on the university login node; create the environment
   using the cluster-supported Python/CUDA stack.
3. Put datasets, caches, checkpoints, and outputs on the approved shared path.
   Set `HF_HOME`, `TRANSFORMERS_CACHE`, and `WANDB_DIR` there in your site wrapper.
4. Validate the config on the login node, then submit one GPU job per immutable
   config. Use job arrays only once a single condition is verified.
5. Record the SLURM job ID, Git commit, model revision, data fingerprint, and
   environment lockfile in each result row.

## First submission

Copy `configs/cluster/example.yaml` to `configs/cluster/<site>.yaml`
(gitignored), fill in your partition, account, and modules, then render and
submit:

```bash
uv run cyber-steering render-slurm configs/experiments/pilot_dim.yaml \
  --cluster configs/cluster/<site>.yaml \
  --output outputs/pilot_dim.sbatch
sbatch outputs/pilot_dim.sbatch
```

You can inspect a rendered script locally before replacing placeholders by
passing `--allow-placeholders`. The static `slurm/submit_experiment.sbatch`
template remains available as a minimal reference.

Do not load a model or download datasets on a login node. Use a short
interactive allocation for integration tests when the scheduler supports it.

## Scaling safely

Start with 1 model × 1 method × 1 seed × synthetic fixture. Then use a job array
whose index resolves to a checked-in list of config paths. Never let an array
index silently choose a dataset split or evaluation set.

