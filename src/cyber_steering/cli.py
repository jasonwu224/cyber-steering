from __future__ import annotations

from pathlib import Path

import typer

from cyber_steering.config import load_experiment
from cyber_steering.provenance import write_run_manifest

app = typer.Typer(no_args_is_help=True)


@app.command()
def validate(config: Path) -> None:
    """Validate and print a compact experiment summary."""
    experiment = load_experiment(config)
    typer.echo(
        f"valid: {experiment.name} [{experiment.sequence}] / {experiment.intervention.method}"
    )


@app.command()
def prepare(config: Path, output_dir: Path = Path("outputs")) -> None:
    """Validate a config and create its reproducibility manifest."""
    experiment = load_experiment(config)
    target = write_run_manifest(experiment, output_dir / experiment.name)
    typer.echo(f"wrote {target}")


if __name__ == "__main__":
    app()

