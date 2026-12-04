"""Render validated SLURM submission scripts from cluster and experiment YAML."""

from __future__ import annotations

import shlex
from pathlib import Path

from cyber_steering.config import ClusterConfig, load_experiment


def _check_placeholders(cluster: ClusterConfig, model_id: str) -> None:
    unresolved: list[str] = []
    if "REPLACE" in cluster.partition:
        unresolved.append("cluster.partition")
    if cluster.account and "REPLACE" in cluster.account:
        unresolved.append("cluster.account")
    if "REPLACE" in model_id:
        unresolved.append("experiment.model.id")
    if unresolved:
        fields = ", ".join(unresolved)
        raise ValueError(
            f"Unresolved placeholder(s) in {fields}. Replace them before submitting to SLURM, "
            "or pass allow_placeholders=True for a dry-run render."
        )


def render_sbatch(
    *,
    config_path: str | Path,
    cluster: ClusterConfig,
    output_dir: str | Path = Path("outputs"),
    allow_placeholders: bool = False,
    save_checkpoint: bool = True,
) -> str:
    """Validate an experiment + cluster config and render an executable sbatch script."""
    experiment = load_experiment(config_path)
    if not allow_placeholders:
        _check_placeholders(cluster, experiment.model.id)

    config_str = str(config_path)
    output_str = str(output_dir)
    gres = f"gpu:{cluster.gpu_type}:{cluster.gpus}" if cluster.gpu_type else f"gpu:{cluster.gpus}"

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={experiment.name}",
        f"#SBATCH --partition={cluster.partition}",
    ]
    if cluster.account:
        lines.append(f"#SBATCH --account={cluster.account}")
    if cluster.qos:
        lines.append(f"#SBATCH --qos={cluster.qos}")
    if cluster.constraint:
        lines.append(f"#SBATCH --constraint={cluster.constraint}")

    lines.extend(
        [
            "#SBATCH --nodes=1",
            "#SBATCH --ntasks=1",
            f"#SBATCH --gres={gres}",
            f"#SBATCH --cpus-per-task={cluster.cpus_per_task}",
            f"#SBATCH --mem={cluster.memory}",
            f"#SBATCH --time={cluster.time}",
            f"#SBATCH --output={output_str}/slurm-%x-%j.out",
            f"#SBATCH --error={output_str}/slurm-%x-%j.err",
            "",
            "set -euo pipefail",
        ]
    )

    if cluster.module_loads:
        modules = " ".join(shlex.quote(mod) for mod in cluster.module_loads)
        lines.extend(["", "module purge", f"module load {modules}"])

    if cluster.env_vars:
        lines.append("")
        for key in sorted(cluster.env_vars):
            lines.append(f"export {key}={shlex.quote(cluster.env_vars[key])}")

    lines.append("")
    if cluster.environment:
        lines.append(f"source {shlex.quote(cluster.environment)}/bin/activate")
    lines.extend(
        [
            f"mkdir -p {shlex.quote(output_str)}",
            "nvidia-smi",
            (
                f"cyber-steering prepare {shlex.quote(config_str)} "
                f"--output-dir {shlex.quote(output_str)}"
            ),
        ]
    )

    if experiment.sequence == "ab":
        ckpt_flag = "" if save_checkpoint else " --no-save-checkpoint"
        lines.append(
            f"cyber-steering abliterate {shlex.quote(config_str)} "
            f"--output-dir {shlex.quote(output_str)}{ckpt_flag}"
        )
    else:
        lines.extend(
            [
                "",
                "# Multi-stage BC/combined pipeline runner not yet wired for this sequence:",
                f"# python -m cyber_steering.runners.pipeline {shlex.quote(config_str)}",
            ]
        )

    return "\n".join(lines) + "\n"
