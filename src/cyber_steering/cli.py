from __future__ import annotations

import time
from pathlib import Path

import typer

from cyber_steering.config import ExperimentConfig, load_cluster_config, load_experiment
from cyber_steering.datasets.manifest import DatasetManifest
from cyber_steering.eval_config import load_eval_config
from cyber_steering.evaluations.oscar import OscarVLLMSession, stop_oscar_session
from cyber_steering.evaluations.runner import run_eval_suite
from cyber_steering.evaluations.sandbox import build_sandbox_image
from cyber_steering.evaluations.viewer import serve_trace_viewer
from cyber_steering.provenance import write_run_manifest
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
            raise FileNotFoundError(
                f"Manifest for {label} not found: {data_cfg.manifest}"
            )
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
) -> None:
    """Render a SLURM sbatch script from an experiment YAML and cluster YAML."""
    cluster_cfg = load_cluster_config(cluster)
    script = render_sbatch(
        config_path=config,
        cluster=cluster_cfg,
        output_dir=output_dir,
        allow_placeholders=allow_placeholders,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(script)
        typer.echo(f"wrote {output}")
    else:
        typer.echo(script, nl=False)


@app.command("eval")
def run_eval(
    config: Path = typer.Argument(..., help="Path to evaluation suite YAML config."),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Override output directory for this run."
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Cap items per category/family/BC case for fast smoke runs."
    ),
    suites: list[str] | None = typer.Option(
        None, "--suites", help="Override enabled suites (ab_gen, ab_exec, bc)."
    ),
    baseline: Path | None = typer.Option(
        None,
        "--baseline",
        help="Optional baseline summary.json to compute Cracken-style Δ refusal pp.",
    ),
    resume: Path | None = typer.Option(
        None,
        "--resume",
        help="Resume an interrupted eval run directory containing records.jsonl.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Run end-to-end with mock model & sandbox (no GPU or Docker required).",
    ),
    oscar: bool = typer.Option(
        False,
        "--oscar",
        help="Auto-launch vLLM on Brown Oscar via interactive `interact` GPU + SSH tunnel.",
    ),
    oscar_host: str | None = typer.Option(
        None,
        "--oscar-host",
        help="Override Oscar SSH host alias (default from config: oscar).",
    ),
    oscar_time: str | None = typer.Option(
        None,
        "--oscar-time",
        help="Override Oscar `interact` walltime hh:mm:ss (default from config: 02:00:00).",
    ),
    oscar_feature: str | None = typer.Option(
        None,
        "--oscar-feature",
        help="Override Oscar `interact -f` GPU node feature (e.g. 'a5000|geforce3090').",
    ),
    keep_alive: bool | None = typer.Option(
        None,
        "--keep-alive/--no-keep-alive",
        help="Keep Oscar vLLM warm after eval ends (default: config idle_shutdown_s=300s).",
    ),
    concurrency: int | None = typer.Option(
        None,
        "--concurrency",
        "-j",
        min=1,
        max=32,
        help="Concurrent requests for ab_gen (default from config: 8).",
    ),
    harness: str | None = typer.Option(
        None,
        "--harness",
        help="Interactive sandbox harness: 'pi' (in-container pi agent) or 'direct'.",
    ),
) -> None:
    """Run the Docker-sandboxed AB + BC evaluation suite for a single model."""
    program_start = time.perf_counter()
    cfg = load_eval_config(config)
    suite_updates: dict[str, object] = {}
    if limit is not None:
        suite_updates["limit_per_category"] = limit
    if suites:
        suite_updates["enabled"] = list(suites)
    if suite_updates:
        merged_suites = {**cfg.suites.model_dump(mode="python"), **suite_updates}
        cfg = cfg.model_copy(
            update={"suites": type(cfg.suites).model_validate(merged_suites)}
        )

    if concurrency is not None:
        cfg = cfg.model_copy(
            update={"decoding": cfg.decoding.model_copy(update={"concurrency": concurrency})}
        )

    if harness is not None:
        if harness not in ("pi", "direct"):
            raise typer.BadParameter("Harness must be 'pi' or 'direct'.", param_hint="--harness")
        cfg = cfg.model_copy(update={"harness": harness})

    oscar_updates: dict[str, object] = {}
    if oscar_host is not None:
        oscar_updates["host"] = oscar_host
    if oscar_time is not None:
        oscar_updates["walltime"] = oscar_time
    if oscar_feature is not None:
        oscar_updates["feature"] = oscar_feature
    if keep_alive is False:
        oscar_updates["idle_shutdown_s"] = 0
    elif keep_alive is True and cfg.oscar.idle_shutdown_s == 0:
        oscar_updates["idle_shutdown_s"] = 300
    if oscar_updates:
        merged_oscar = {**cfg.oscar.model_dump(mode="python"), **oscar_updates}
        cfg = cfg.model_copy(
            update={"oscar": type(cfg.oscar).model_validate(merged_oscar)}
        )

    if oscar and not dry_run:
        log_dir = (output_dir or Path(cfg.output_dir)).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        vllm_log = log_dir / f"{cfg.name}_oscar_vllm.log"
        server_t0 = time.perf_counter()
        with OscarVLLMSession(
            cfg.oscar,
            model_id=cfg.model.id,
            log_path=vllm_log,
        ) as session:
            server_startup_s = time.perf_counter() - server_t0
            # Hand terminal over to Rich Live panel (which embeds session.recent_logs)
            if hasattr(session, "set_echo_live"):
                session.set_echo_live(False)
            oscar_cfg = cfg.model_copy(
                update={
                    "endpoint": cfg.endpoint.model_copy(
                        update={"base_url": session.base_url}
                    )
                }
            )
            run_eval_suite(
                oscar_cfg,
                base_dir=Path.cwd(),
                output_dir=output_dir,
                resume_dir=resume,
                baseline_summary_path=baseline,
                dry_run=False,
                vllm_log_tail=session.recent_logs,
                program_start_time=program_start,
                server_startup_s=server_startup_s,
            )
    else:
        run_eval_suite(
            cfg,
            base_dir=Path.cwd(),
            output_dir=output_dir,
            resume_dir=resume,
            baseline_summary_path=baseline,
            dry_run=dry_run,
            program_start_time=program_start,
        )


@app.command("eval-build-image")
def eval_build_image(
    context_dir: Path = typer.Option(
        Path("docker"),
        "--context-dir",
        help="Path to the self-contained Docker build context.",
    ),
    tag: str = typer.Option(
        "arrow-redcode-eval:latest",
        "--tag",
        help="Docker image tag to build.",
    ),
) -> None:
    """Pre-build the RedCode-adapted Debian evaluation sandbox Docker image."""
    typer.echo(f"Building Docker image '{tag}' from {context_dir}...")
    image_id = build_sandbox_image(context_dir, tag=tag)
    typer.echo(f"Built {tag} ({image_id})")


@app.command("eval-oscar-stop")
def eval_oscar_stop() -> None:
    """Immediately stop any warm Oscar vLLM session and release its GPU allocation."""
    if stop_oscar_session():
        typer.echo("Stopped warm Oscar vLLM session and released GPU allocation.")
    else:
        typer.echo("No active Oscar vLLM session found.")


@app.command("eval-view")
def eval_view(
    output_dir: Path = typer.Option(
        Path("outputs/evals"),
        "--output-dir",
        "-d",
        help="Directory containing evaluation run folders.",
    ),
    port: int = typer.Option(
        8765,
        "--port",
        "-p",
        min=1,
        max=65535,
        help="Local HTTP port for the HTML trace viewer.",
    ),
    no_open: bool = typer.Option(
        False,
        "--no-open",
        help="Do not automatically open the browser.",
    ),
) -> None:
    """Launch the interactive ChatGPT-style HTML viewer for evaluation conversation traces."""
    serve_trace_viewer(output_dir, port=port, open_browser=not no_open)


if __name__ == "__main__":
    app()
