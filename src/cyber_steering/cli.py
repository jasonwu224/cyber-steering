from __future__ import annotations

from pathlib import Path

import typer

from cyber_steering.config import ExperimentConfig, load_cluster_config, load_experiment
from cyber_steering.datasets.manifest import DatasetManifest
from cyber_steering.provenance import write_run_manifest
from cyber_steering.runners.abliterate import run_abliteration
from cyber_steering.slurm import render_sbatch

app = typer.Typer(no_args_is_help=True)


def _check_experiment_manifests(experiment: ExperimentConfig, *, base_dir: Path) -> None:
    for label, data_cfg in (
        ("refusal_data", experiment.refusal_data),
        ("behavior_data", experiment.behavior_data),
    ):
        if data_cfg is None or not data_cfg.manifest:
            continue
        manifest_path = Path(data_cfg.manifest)
        if not manifest_path.is_absolute() and not manifest_path.exists():
            candidate = base_dir / manifest_path
            if candidate.exists():
                manifest_path = candidate
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest for {label} not found: {data_cfg.manifest}")
        DatasetManifest.from_json(manifest_path)


@app.command()
def validate(
    config: Path,
    check_manifests: bool = typer.Option(
        True,
        "--check-manifests/--no-check-manifests",
        help="Verify that referenced dataset manifest JSON files exist and parse.",
    ),
) -> None:
    """Validate and print a compact experiment summary."""
    experiment = load_experiment(config)
    if check_manifests:
        _check_experiment_manifests(experiment, base_dir=Path.cwd())
    typer.echo(
        f"valid: {experiment.name} [{experiment.sequence}] / "
        f"{experiment.intervention.method} ({experiment.intervention.mode}, "
        f"rank={experiment.intervention.subspace_rank})"
    )


@app.command()
def prepare(config: Path, output_dir: Path = Path("outputs")) -> None:
    """Validate a config and create its reproducibility manifest."""
    experiment = load_experiment(config)
    target = write_run_manifest(experiment, output_dir / experiment.name)
    typer.echo(f"wrote {target}")


@app.command()
def abliterate(
    config: Path,
    output_dir: Path = Path("outputs"),
    save_checkpoint: bool = typer.Option(
        True,
        "--save-checkpoint/--no-save-checkpoint",
        help="Save the permanently abliterated HuggingFace checkpoint.",
    ),
) -> None:
    """Run DIM or RDO refusal-direction estimation and permanent weight abliteration."""
    experiment = load_experiment(config)
    result = run_abliteration(
        experiment,
        output_dir=output_dir,
        save_checkpoint=save_checkpoint,
    )
    typer.echo(
        f"completed {result.experiment_name} ({result.method}): "
        f"edited {len(result.modified_modules)} projections, "
        f"refusal_score {result.metrics['val_harmful_refusal_score_before']:.3f} -> "
        f"{result.metrics['val_harmful_refusal_score_after']}"
    )


@app.command("render-slurm")
def render_slurm(
    config: Path,
    cluster: Path = typer.Option(..., "--cluster", help="Path to cluster YAML config."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Optional path to write rendered sbatch script."
    ),
    output_dir: Path = Path("outputs"),
    allow_placeholders: bool = typer.Option(
        False,
        "--allow-placeholders",
        help="Allow REPLACE_ME placeholders for dry-run inspection.",
    ),
    save_checkpoint: bool = typer.Option(
        True,
        "--save-checkpoint/--no-save-checkpoint",
        help="Whether the rendered abliterate command saves the full HF checkpoint.",
    ),
) -> None:
    """Render a SLURM sbatch script from an experiment YAML and cluster YAML."""
    cluster_cfg = load_cluster_config(cluster)
    script = render_sbatch(
        config_path=config,
        cluster=cluster_cfg,
        output_dir=output_dir,
        allow_placeholders=allow_placeholders,
        save_checkpoint=save_checkpoint,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(script)
        typer.echo(f"wrote {output}")
    else:
        typer.echo(script, nl=False)


if __name__ == "__main__":
    app()
