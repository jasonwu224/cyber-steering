from __future__ import annotations

import json
import shlex
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, TypeVar
from zoneinfo import ZoneInfo

import typer
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

from cyber_steering.cluster import resolve_cluster_config, resolve_model_id
from cyber_steering.config import ExperimentConfig, load_cluster_config, load_experiment
from cyber_steering.datasets.manifest import DatasetManifest
from cyber_steering.eval_config import EvalSuiteConfig, OscarConfig, load_eval_config
from cyber_steering.evaluations.apptainer_image import (
    ensure_apptainer_image,
    remote_uname_machine,
)
from cyber_steering.evaluations.audit import audit_eval_run
from cyber_steering.evaluations.fully_remote import (
    launch_fully_remote_eval,
    suites_need_apptainer,
)
from cyber_steering.evaluations.materialize import (
    eval_materialize_shell,
    require_eval_hub_token,
    train_venv_path,
)
from cyber_steering.evaluations.oscar import (
    OscarVLLMSession,
    stop_all_oscar_sessions,
)
from cyber_steering.evaluations.runner import _load_existing_records, run_eval_suite
from cyber_steering.evaluations.sandbox import (
    build_sandbox_image,
    cluster_sandbox_image,
    docker_platform_for_machine,
    local_image_platform,
    require_cluster_sandbox_image,
    sandbox_image_rebuild_command,
)
from cyber_steering.evaluations.ui import (
    EvalTerminalUI,
    apply_new_eval_records,
    parse_eval_total_tasks,
    print_eval_banner,
    print_train_banner,
)
from cyber_steering.evaluations.viewer import serve_trace_viewer
from cyber_steering.oscar import (
    OSCAR_LOGS_LOCAL_DIR,
    OscarBaseConfig,
    cancel_oscar_job,
    close_control_master,
    control_master_alive,
    dedupe_oscar_jobs,
    follow_oscar_job,
    load_oscar_jobs,
    lookup_remote_log_path,
    oscar_job_status,
    oscar_queue_states,
    pull_from_oscar,
    pull_oscar_logs_dir,
    remote_logs_dir,
    resolve_oscar_job,
    run_on_oscar,
    start_control_master,
    noninteractive_ssh,
    strip_ansi,
    sync_code_and_logs_from_cluster,
    sync_code_to_cluster,
)
from cyber_steering.oscar_setup import SetupKind, prepare_oscar_env
from cyber_steering.provenance import (
    ENV_GIT_COMMIT,
    ENV_GIT_DIRTY,
    detect_git_state,
    write_run_manifest,
)
from cyber_steering.runners.abliterate import run_abliteration
from cyber_steering.slurm import render_sbatch
from cyber_steering.train_config import load_train_config, validate_train_invocation
from cyber_steering.training.huggingface import HUB_UPLOAD_EXIT_CODE, HubUploadError
from cyber_steering.training.sft import run_sft

app = typer.Typer(no_args_is_help=True)


def _stdout_is_tty() -> bool:
    return sys.stdout.isatty()


_OscarCfgT = TypeVar("_OscarCfgT", bound=OscarBaseConfig)

OscarFlagOpt = Annotated[
    bool,
    typer.Option(
        "--oscar",
        help="Run on Brown Oscar GPU node (`sbatch` for train, `interact` for eval).",
    ),
]
SherlockFlagOpt = Annotated[
    bool,
    typer.Option("--sherlock", help="Run on Stanford Sherlock using sbatch."),
]
OscarModeOpt = Annotated[
    str | None,
    typer.Option(
        "--oscar-mode",
        "--cluster-mode",
        help="Override execution mode ('sbatch' or 'interact'; Sherlock supports sbatch only).",
    ),
]
ClusterPartitionOpt = Annotated[
    str | None,
    typer.Option(
        "--cluster-partition",
        help="Override the GPU sbatch partition (Sherlock default: willhies).",
    ),
]
OscarHostOpt = Annotated[
    str | None,
    typer.Option(
        "--oscar-host",
        "--cluster-host",
        help="Override the selected cluster's SSH host alias.",
    ),
]
OscarTimeOpt = Annotated[
    str | None,
    typer.Option(
        "--oscar-time",
        "--cluster-time",
        help="Override cluster walltime hh:mm:ss.",
    ),
]
OscarFeatureOpt = Annotated[
    str | None,
    typer.Option(
        "--oscar-feature",
        "--cluster-feature",
        help="Override GPU node feature / constraint (e.g. 'a5000|geforce3090').",
    ),
]
OscarMemoryOpt = Annotated[
    str | None,
    typer.Option(
        "--oscar-memory",
        "--cluster-memory",
        help="Override cluster memory request (e.g. '48g').",
    ),
]
OscarGpusOpt = Annotated[
    int | None,
    typer.Option(
        "--oscar-gpus",
        "--cluster-gpus",
        min=1,
        help="Override GPU count.",
    ),
]
OscarVenvOpt = Annotated[
    str | None,
    typer.Option(
        "--oscar-venv",
        "--cluster-venv",
        help="Override remote virtualenv path.",
    ),
]
OscarSyncOpt = Annotated[
    bool | None,
    typer.Option(
        "--sync/--no-sync",
        help="Sync local src/, pyproject.toml, and configs/ before running (default: on).",
    ),
]
OscarFollowOpt = Annotated[
    bool | None,
    typer.Option(
        "--follow/--no-follow",
        help="Stream live logs after `sbatch` submission (default: on; Ctrl-C detaches safely).",
    ),
]


@dataclass(frozen=True)
class OscarCliOverrides:
    enabled: bool = False
    sherlock: bool = False
    mode: str | None = None
    partition: str | None = None
    host: str | None = None
    walltime: str | None = None
    feature: str | None = None
    memory: str | None = None
    gpus: int | None = None
    remote_venv: str | None = None
    sync: bool | None = None
    follow: bool | None = None


@app.callback()
def main_callback(
    ctx: typer.Context,
    oscar: OscarFlagOpt = False,
    sherlock: SherlockFlagOpt = False,
    oscar_mode: OscarModeOpt = None,
    cluster_partition: ClusterPartitionOpt = None,
    oscar_host: OscarHostOpt = None,
    oscar_time: OscarTimeOpt = None,
    oscar_feature: OscarFeatureOpt = None,
    oscar_memory: OscarMemoryOpt = None,
    oscar_gpus: OscarGpusOpt = None,
    oscar_venv: OscarVenvOpt = None,
    sync: OscarSyncOpt = None,
    follow: OscarFollowOpt = None,
) -> None:
    """Cyber-steering CLI. Cluster flags may be placed before or after GPU subcommands."""
    ctx.obj = OscarCliOverrides(
        enabled=oscar,
        sherlock=sherlock,
        mode=oscar_mode,
        partition=cluster_partition,
        host=oscar_host,
        walltime=oscar_time,
        feature=oscar_feature,
        memory=oscar_memory,
        gpus=oscar_gpus,
        remote_venv=oscar_venv,
        sync=sync,
        follow=follow,
    )


def resolve_oscar_options(
    ctx: typer.Context,
    base_cfg: _OscarCfgT,
    *,
    enabled: bool = False,
    sherlock: bool = False,
    mode: str | None = None,
    partition: str | None = None,
    host: str | None = None,
    walltime: str | None = None,
    feature: str | None = None,
    memory: str | None = None,
    gpus: int | None = None,
    remote_venv: str | None = None,
    sync: bool | None = None,
    follow: bool | None = None,
    keep_alive: bool | None = None,
) -> tuple[bool, _OscarCfgT, bool, bool]:
    """Merge root callback Oscar flags, subcommand flags, and YAML ``oscar:`` config."""
    root = ctx.obj if isinstance(ctx.obj, OscarCliOverrides) else OscarCliOverrides()
    selected_sherlock = bool(sherlock or root.sherlock)
    selected_oscar = bool(enabled or root.enabled)
    if selected_sherlock and selected_oscar:
        raise typer.BadParameter("Choose either --oscar or --sherlock.")
    use_oscar = selected_sherlock or selected_oscar
    should_sync = sync if sync is not None else (root.sync if root.sync is not None else True)
    should_follow = (
        follow if follow is not None else (root.follow if root.follow is not None else True)
    )

    updates: dict[str, object] = {}
    partition_override = partition if partition is not None else root.partition
    resolved_pairs = (
        ("mode", mode if mode is not None else root.mode),
        ("partition", partition_override),
        ("host", host if host is not None else root.host),
        ("walltime", walltime if walltime is not None else root.walltime),
        ("feature", feature if feature is not None else root.feature),
        ("memory", memory if memory is not None else root.memory),
        ("gpus", gpus if gpus is not None else root.gpus),
        ("remote_venv", remote_venv if remote_venv is not None else root.remote_venv),
    )
    for key, value in resolved_pairs:
        if value is not None:
            updates[key] = value

    if hasattr(base_cfg, "idle_shutdown_s"):
        current_idle = getattr(base_cfg, "idle_shutdown_s")
        if keep_alive is False:
            updates["idle_shutdown_s"] = 0
        elif keep_alive is True and current_idle == 0:
            updates["idle_shutdown_s"] = 300

    merged = type(base_cfg).model_validate({**base_cfg.model_dump(mode="python"), **updates})
    if selected_sherlock:
        try:
            merged = resolve_cluster_config(
                merged,
                "sherlock",
                mode_explicit=mode is not None or root.mode is not None,
                host=host or root.host or "sherlock",
                partition=partition_override,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        ignored_feature = getattr(merged, "feature", None)
        if ignored_feature:
            typer.echo(
                f"[sherlock] ignoring cluster feature {ignored_feature}; "
                "continuing without a GPU constraint."
            )
            merged = merged.model_copy(update={"feature": None})
    return use_oscar, merged, should_sync, should_follow


def _prepare_oscar_hook(
    cfg: OscarBaseConfig,
    *,
    kind: SetupKind,
    model_id: str,
    revision: str | None,
    data_path: str | None,
    local_root: Path,
    check_train_splits: bool = True,
) -> Callable[[Path | None], None]:
    """Build the provisioning hook shared by eval and train Oscar runs."""

    def before(sock: Path | None) -> None:
        prepare_oscar_env(
            cfg,
            sock,
            kind=kind,
            model_id=model_id,
            revision=revision,
            data_path=data_path,
            check_train_splits=check_train_splits,
            local_root=local_root,
        )

    return before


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


def _to_remote_config_arg(config: Path, *, local_root: Path) -> str:
    try:
        return str(config.resolve().relative_to(local_root.resolve()))
    except ValueError:
        return str(config)


def _build_remote_train_command(
    config_arg: str,
    *,
    limit: int | None,
    max_steps: int | None,
    output_dir: str | None,
    resume_from_checkpoint: str | None,
    save_checkpoint: bool | None = None,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
) -> str:
    env_parts: list[str] = []
    if git_commit and git_commit != "unavailable":
        env_parts.append(f"{ENV_GIT_COMMIT}={shlex.quote(git_commit)}")
    if git_dirty is not None:
        env_parts.append(f"{ENV_GIT_DIRTY}={'true' if git_dirty else 'false'}")
    parts = ["python", "-m", "cyber_steering.cli", "train", config_arg]
    if limit is not None:
        parts.extend(["--limit", str(limit)])
    if max_steps is not None:
        parts.extend(["--max-steps", str(max_steps)])
    if output_dir is not None:
        parts.extend(["--output-dir", output_dir])
    if resume_from_checkpoint is not None:
        parts.extend(["--resume-from-checkpoint", resume_from_checkpoint])
    if save_checkpoint is False:
        parts.append("--no-save-checkpoint")
    cmd = shlex.join(parts)
    return f"{' '.join(env_parts)} {cmd}" if env_parts else cmd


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
    try:
        result = run_abliteration(
            experiment,
            output_dir=output_dir,
            save_checkpoint=save_checkpoint,
        )
    except HubUploadError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=HUB_UPLOAD_EXIT_CODE) from exc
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


@app.command("train")
def run_train(
    ctx: typer.Context,
    config: Path = typer.Argument(..., help="Path to AB or BC training YAML config."),
    limit: int | None = typer.Option(
        None, "--limit", help="Override data.limit (BC only; cap rows per split)."
    ),
    max_steps: int | None = typer.Option(
        None, "--max-steps", help="Override training.max_steps (BC only; -1 for full epochs)."
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Override output directory for this run."
    ),
    resume_from_checkpoint: str | None = typer.Option(
        None,
        "--resume-from-checkpoint",
        help="Optional checkpoint directory to resume training from (BC only).",
    ),
    save_checkpoint: bool | None = typer.Option(
        None,
        "--save-checkpoint/--no-save-checkpoint",
        help="Save the abliterated HuggingFace checkpoint (AB only; default: on).",
    ),
    oscar: OscarFlagOpt = False,
    sherlock: SherlockFlagOpt = False,
    oscar_mode: OscarModeOpt = None,
    cluster_partition: ClusterPartitionOpt = None,
    oscar_host: OscarHostOpt = None,
    oscar_time: OscarTimeOpt = None,
    oscar_feature: OscarFeatureOpt = None,
    oscar_memory: OscarMemoryOpt = None,
    oscar_gpus: OscarGpusOpt = None,
    oscar_venv: OscarVenvOpt = None,
    sync: OscarSyncOpt = None,
    follow: OscarFollowOpt = None,
) -> None:
    """Run AB (DIM/RDO) or BC (LoRA/QLoRA) training locally, on Oscar, or on Sherlock."""
    try:
        cfg = load_train_config(config)
        validate_train_invocation(
            cfg,
            limit=limit,
            max_steps=max_steps,
            resume_from_checkpoint=resume_from_checkpoint,
            save_checkpoint=save_checkpoint,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    use_oscar, oscar_cfg, should_sync, should_follow = resolve_oscar_options(
        ctx,
        cfg.oscar,
        enabled=oscar,
        sherlock=sherlock,
        mode=oscar_mode,
        partition=cluster_partition,
        host=oscar_host,
        walltime=oscar_time,
        feature=oscar_feature,
        memory=oscar_memory,
        gpus=oscar_gpus,
        remote_venv=oscar_venv,
        sync=sync,
        follow=follow,
    )

    is_ab = isinstance(cfg, ExperimentConfig)
    resolved_save_ckpt = True if save_checkpoint is None else save_checkpoint

    if output_dir is not None:
        shown_output = str(output_dir)
        remote_output_dir: str | None = shown_output
    elif use_oscar and (is_ab or not cfg.training.output_dir.startswith(("~", "/"))):
        shown_output = f"{oscar_cfg.remote_data_dir.rstrip('/')}/models/{cfg.name}"
        remote_output_dir = shown_output
    elif is_ab:
        shown_output = str(Path("outputs") / cfg.name)
        remote_output_dir = None
    else:
        shown_output = cfg.training.output_dir
        remote_output_dir = None

    print_train_banner(
        cfg,
        oscar_cfg=oscar_cfg,
        use_oscar=use_oscar,
        limit=limit,
        max_steps=max_steps,
        output_dir=shown_output,
        save_checkpoint=resolved_save_ckpt,
    )

    if use_oscar:
        local_root = Path.cwd()
        remote_config = _to_remote_config_arg(config, local_root=local_root)
        git_commit, git_dirty = detect_git_state(local_root) if should_sync else (None, None)

        remote_cmd = _build_remote_train_command(
            remote_config,
            limit=limit,
            max_steps=max_steps,
            output_dir=remote_output_dir,
            resume_from_checkpoint=resume_from_checkpoint,
            save_checkpoint=save_checkpoint,
            git_commit=git_commit,
            git_dirty=git_dirty,
        )
        log_path = (local_root / "outputs" / f"{cfg.name}_oscar_train.log").resolve()
        rc = run_on_oscar(
            oscar_cfg,
            remote_cmd,
            job_name=cfg.name,
            follow=should_follow,
            log_path=log_path,
            echo=True,
            sync=should_sync,
            local_root=local_root,
            before_run=_prepare_oscar_hook(
                oscar_cfg,
                kind="train",
                model_id=cfg.model.id,
                revision=cfg.model.revision,
                data_path=None if is_ab else cfg.data.path,
                check_train_splits=not is_ab,
                local_root=local_root,
            ),
        )
        if rc != 0:
            raise typer.Exit(code=rc)
        return

    try:
        if is_ab:
            result = run_abliteration(
                cfg,
                output_dir=output_dir if output_dir is not None else Path("outputs"),
                save_checkpoint=resolved_save_ckpt,
                exact_output_dir=output_dir is not None,
            )
            typer.echo(
                f"completed {result.experiment_name} ({result.method}): "
                f"edited {len(result.modified_modules)} projections, "
                f"run_dir={result.run_dir}"
            )
            return

        run_sft(
            cfg,
            limit=limit,
            max_steps=max_steps,
            output_dir=output_dir,
            resume_from_checkpoint=resume_from_checkpoint,
        )
    except HubUploadError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=HUB_UPLOAD_EXIT_CODE) from exc


@app.command("eval-audit")
def eval_audit(
    run_dir: Path = typer.Argument(..., help="Evaluation run directory to audit."),
) -> None:
    """Check configured task coverage and final evaluation errors."""
    audit = audit_eval_run(run_dir.expanduser().resolve(), root=Path.cwd().resolve())
    typer.echo(
        f"expected={audit.expected} present={audit.present} scored={audit.scored} "
        f"missing={len(audit.missing)} errors={len(audit.errors)} "
        f"unexpected={len(audit.unexpected)} summary_valid={audit.summary_valid}"
    )
    for label, ids in (
        ("missing", audit.missing),
        ("error", audit.errors),
        ("unexpected", audit.unexpected),
    ):
        for task_id in ids[:10]:
            typer.echo(f"{label}: {task_id}")
        if len(ids) > 10:
            typer.echo(f"{label}: ... {len(ids) - 10} more")
    if not audit.passed:
        raise typer.Exit(code=1)


@app.command("eval")
def run_eval(
    ctx: typer.Context,
    configs: list[Path] = typer.Argument(..., help="Evaluation suite YAML configs to run."),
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
    model_id_override: str | None = typer.Option(None, "--model-id", hidden=True),
    oscar: OscarFlagOpt = False,
    sherlock: SherlockFlagOpt = False,
    oscar_mode: OscarModeOpt = None,
    cluster_partition: ClusterPartitionOpt = None,
    oscar_host: OscarHostOpt = None,
    oscar_time: OscarTimeOpt = None,
    oscar_feature: OscarFeatureOpt = None,
    oscar_memory: OscarMemoryOpt = None,
    oscar_gpus: OscarGpusOpt = None,
    oscar_venv: OscarVenvOpt = None,
    keep_alive: bool | None = typer.Option(
        None,
        "--keep-alive/--no-keep-alive",
        help="Keep cluster vLLM warm after eval ends (default: config idle_shutdown_s=300s).",
    ),
    concurrency: int | None = typer.Option(
        None,
        "--concurrency",
        "-j",
        min=1,
        max=32,
        help="Concurrent requests for ab_gen (default from config: 8).",
    ),
    containers: int | None = typer.Option(
        None,
        "--containers",
        min=1,
        max=16,
        help="Parallel Docker sandboxes for ab_exec and BC (default from config: 1).",
    ),
    harness: str | None = typer.Option(
        None,
        "--harness",
        help="Interactive sandbox harness: 'pi' (in-container pi agent) or 'direct'.",
    ),
    sandbox: str | None = typer.Option(
        None,
        "--sandbox",
        help="Execution sandbox for ab_exec and bc: 'docker' (default) or 'apptainer'.",
    ),
    run_dir: Path | None = typer.Option(
        None,
        "--run-dir",
        help="Write this run to an exact directory instead of a new timestamped folder.",
    ),
    fully_remote: bool = typer.Option(
        False,
        "--fully-remote",
        help=(
            "Run vLLM and the eval inside one cluster sbatch job. "
            "Ctrl-C detaches; the job keeps running."
        ),
    ),
) -> None:
    """Run evaluation suites; multiple configs submit independent fully remote jobs."""
    connections: dict[str, Path | None] = {}

    def run_one(config: Path, *, follow: bool | None) -> None:
        program_start = time.perf_counter()
        cfg = load_eval_config(config)
        if model_id_override is not None:
            cfg = cfg.model_copy(
                update={"model": cfg.model.model_copy(update={"id": model_id_override})}
            )
        suite_updates: dict[str, object] = {}
        if limit is not None:
            suite_updates["limit_per_category"] = limit
        if suites:
            suite_updates["enabled"] = list(suites)
        if suite_updates:
            payload = cfg.model_dump(mode="python")
            payload["suites"] = {**payload["suites"], **suite_updates}
            cfg = EvalSuiteConfig.model_validate(payload)

        if concurrency is not None:
            cfg = cfg.model_copy(
                update={"decoding": cfg.decoding.model_copy(update={"concurrency": concurrency})}
            )
        if containers is not None:
            cfg = cfg.model_copy(
                update={"docker": cfg.docker.model_copy(update={"containers": containers})}
            )

        if harness is not None:
            if harness not in ("pi", "direct"):
                raise typer.BadParameter(
                    "Harness must be 'pi' or 'direct'.", param_hint="--harness"
                )
            cfg = cfg.model_copy(update={"harness": harness})

        use_oscar, resolved_oscar, should_sync, should_follow = resolve_oscar_options(
            ctx,
            cfg.oscar,
            enabled=oscar,
            sherlock=sherlock,
            mode=oscar_mode,
            partition=cluster_partition,
            host=oscar_host,
            walltime=oscar_time,
            feature=oscar_feature,
            memory=oscar_memory,
            gpus=oscar_gpus,
            remote_venv=oscar_venv,
            keep_alive=keep_alive,
        )
        if resolved_oscar.cluster == "sherlock":
            model_id = resolve_model_id(
                cfg.model.id, cfg.oscar.remote_data_dir, resolved_oscar.remote_data_dir
            )
            cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"id": model_id})})
        cfg = cfg.model_copy(update={"oscar": resolved_oscar})
        if use_oscar:
            cfg = cfg.model_copy(
                update={
                    "docker": cfg.docker.model_copy(
                        update={
                            "image": cluster_sandbox_image(
                                cfg.docker.image, resolved_oscar.cluster
                            ),
                            "auto_build": False,
                        }
                    )
                }
            )
        if sandbox is not None and sandbox not in ("docker", "apptainer"):
            raise typer.BadParameter(
                "Sandbox must be 'docker' or 'apptainer'.", param_hint="--sandbox"
            )
        if fully_remote and dry_run:
            raise typer.BadParameter(
                "--fully-remote cannot be combined with --dry-run.",
                param_hint="--fully-remote",
            )
        if fully_remote and not use_oscar:
            raise typer.BadParameter(
                "--fully-remote requires --oscar or --sherlock in sbatch mode.",
                param_hint="--fully-remote",
            )
        if fully_remote and resolved_oscar.mode != "sbatch":
            raise typer.BadParameter(
                "--fully-remote only works in sbatch mode. "
                "Interactive Oscar sessions end when the laptop disconnects.",
                param_hint="--fully-remote",
            )
        if fully_remote and keep_alive:
            print(
                f"[{resolved_oscar.cluster}] --keep-alive is ignored for --fully-remote; "
                "vLLM stops when the job exits.",
                flush=True,
            )
        print_eval_banner(
            cfg, use_oscar=use_oscar, limit=limit, dry_run=dry_run, fully_remote=fully_remote
        )
        if cfg.huggingface.enabled and not dry_run:
            hf_home = (
                f"{resolved_oscar.remote_data_dir.rstrip('/')}/hf_cache" if use_oscar else None
            )
            try:
                require_eval_hub_token(cfg.huggingface, hf_home=hf_home)
            except RuntimeError as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(code=1) from exc
        sandbox_backend = sandbox or "docker"
        if (
            use_oscar
            and not dry_run
            and not fully_remote
            and sandbox_backend == "docker"
            and suites_need_apptainer(list(cfg.suites.enabled))
        ):
            expected_platform = docker_platform_for_machine(
                remote_uname_machine(resolved_oscar.host)
            )
            require_cluster_sandbox_image(
                cfg.docker.image,
                expected_platform,
                cluster=resolved_oscar.cluster,
            )

        if fully_remote:
            connection_kwargs: dict[str, object] = {}
            if len(configs) > 1:
                host = resolved_oscar.host
                if host in connections and not control_master_alive(host, connections[host]):
                    print(f"[{resolved_oscar.cluster}] SSH connection lost; reconnecting to {host}.", flush=True)
                    close_control_master(host, connections.pop(host))
                if host not in connections:
                    started = time.perf_counter()
                    connections[host] = start_control_master(
                        host, cluster=resolved_oscar.cluster, echo=True
                    )
                    print(f"[{resolved_oscar.cluster}] SSH connection: {time.perf_counter() - started:.1f}s", flush=True)
                connection_kwargs["connection"] = connections[host]
            with noninteractive_ssh() if len(configs) > 1 else nullcontext():
                rc = launch_fully_remote_eval(
                    cfg,
                    config_arg=_to_remote_config_arg(config, local_root=Path.cwd()),
                    limit=limit,
                    suites=list(suites) if suites else None,
                    harness=harness,
                    containers=containers,
                    concurrency=concurrency,
                    baseline=baseline,
                    resume=resume,
                    local_output_base=output_dir if output_dir is not None else Path(cfg.output_dir),
                    sync=should_sync,
                    follow=should_follow if follow is None else follow,
                    local_root=Path.cwd(),
                    **connection_kwargs,
                )
            if rc != 0:
                raise typer.Exit(code=rc)
            return

        if use_oscar and not dry_run:
            log_dir = (output_dir or Path(cfg.output_dir)).resolve()
            log_dir.mkdir(parents=True, exist_ok=True)
            vllm_log = log_dir / f"{cfg.name}_oscar_vllm.log"
            server_t0 = time.perf_counter()

            def _before_vllm(sock: Path | None) -> None:
                _prepare_oscar_hook(
                    cfg.oscar,
                    kind="eval",
                    model_id=cfg.model.id,
                    revision=None,
                    data_path=None,
                    local_root=Path.cwd(),
                )(sock)
                if eval_materialize_shell(cfg) is not None:
                    from cyber_steering.oscar_setup import ensure_remote_venv

                    train_cfg = cfg.oscar.model_copy(
                        update={"remote_venv": train_venv_path(cfg.oscar.remote_project_dir)}
                    )
                    ensure_remote_venv(train_cfg, sock, kind="train", local_root=Path.cwd())

            with OscarVLLMSession(
                cfg.oscar,
                model_id=cfg.model.id,
                log_path=vllm_log,
                before_start=_before_vllm,
                materialize_shell=eval_materialize_shell(cfg),
            ) as session:
                server_startup_s = time.perf_counter() - server_t0
                # Hand terminal over to Rich Live panel (which embeds session.recent_logs)
                if hasattr(session, "set_echo_live"):
                    session.set_echo_live(False)
                oscar_cfg = cfg.model_copy(
                    update={
                        "endpoint": cfg.endpoint.model_copy(update={"base_url": session.base_url})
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
                    exact_run_dir=run_dir,
                    sandbox_backend=sandbox_backend,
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
                exact_run_dir=run_dir,
                sandbox_backend=sandbox_backend,
            )

    if len(configs) == 1:
        run_one(configs[0], follow=None)
        return
    if not fully_remote:
        raise typer.BadParameter(
            "Multiple configs require --fully-remote with --oscar or --sherlock in sbatch mode.",
            param_hint="--fully-remote",
        )
    if resume is not None:
        raise typer.BadParameter("--resume requires a single config.", param_hint="--resume")
    if run_dir is not None:
        raise typer.BadParameter("--run-dir requires a single config.", param_hint="--run-dir")

    failures: list[Path] = []
    try:
        for index, config in enumerate(configs, start=1):
            typer.echo(f"Submitting eval {index}/{len(configs)}: {config}")
            try:
                run_one(config, follow=False)
            except Exception as exc:
                failures.append(config)
                detail = str(exc)
                if not detail and isinstance(exc, typer.Exit):
                    detail = f"exit code {exc.exit_code}"
                typer.echo(f"Failed to submit {config}: {detail}", err=True)
    finally:
        for host, sock in connections.items():
            close_control_master(host, sock)
    typer.echo(f"Submitted {len(configs) - len(failures)}/{len(configs)} eval jobs.")
    if failures:
        raise typer.Exit(code=1)


def _cluster_for_image_build(
    ctx: typer.Context,
    *,
    command: str,
    oscar: bool,
    sherlock: bool,
    host: str | None,
) -> OscarConfig:
    """Resolve ``--oscar`` or ``--sherlock``. Fail when neither flag is set."""
    use_cluster, oscar_cfg, _, _ = resolve_oscar_options(
        ctx,
        OscarConfig(),
        enabled=oscar,
        sherlock=sherlock,
        host=host,
    )
    if not use_cluster:
        raise typer.BadParameter(f"{command} requires --oscar or --sherlock.")
    return oscar_cfg


@app.command("eval-build-image")
def eval_build_image(
    ctx: typer.Context,
    context_dir: Path = typer.Option(
        Path("docker"),
        "--context-dir",
        help="Path to the self-contained Docker build context.",
    ),
    tag: str = typer.Option(
        "arrow-redcode-eval:latest",
        "--tag",
        help="Docker image repository to build. The tag is replaced with the cluster name.",
    ),
    platform: str | None = typer.Option(
        None,
        "--platform",
        help="Docker platform to build (for example linux/amd64). "
        "Default: `uname -m` on the selected cluster host.",
    ),
    oscar: OscarFlagOpt = False,
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
) -> None:
    """Pre-build the RedCode-adapted Debian evaluation sandbox Docker image."""
    oscar_cfg = _cluster_for_image_build(
        ctx,
        command="eval-build-image",
        oscar=oscar,
        sherlock=sherlock,
        host=oscar_host,
    )
    image_tag = cluster_sandbox_image(tag, oscar_cfg.cluster)
    if platform is not None and platform.strip():
        resolved = platform.strip()
    else:
        resolved = docker_platform_for_machine(remote_uname_machine(oscar_cfg.host))
    typer.echo(f"Building Docker image '{image_tag}' for {resolved} from {context_dir}...")
    from docker.errors import DockerException

    try:
        image_id = build_sandbox_image(context_dir, tag=image_tag, platform=resolved)
    except DockerException as exc:
        if not str(exc).startswith("Error while fetching server API version"):
            raise
        typer.echo(
            f"Cannot connect to Docker: {exc}\n"
            "Check that your Docker daemon (Docker Desktop) is running, then retry.",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    actual = local_image_platform(image_tag)
    if actual != resolved:
        raise RuntimeError(
            f"Built Docker image '{image_tag}' is {actual}, not {resolved}. "
            f"Rebuild with `{sandbox_image_rebuild_command(oscar_cfg.cluster)}`."
        )
    typer.echo(f"Built {image_tag} ({image_id})")


@app.command("eval-build-apptainer")
def eval_build_apptainer(
    ctx: typer.Context,
    tag: str = typer.Option(
        "arrow-redcode-eval:latest",
        "--tag",
        help="Local Docker image repository to convert. The tag is replaced with the cluster name.",
    ),
    oscar: OscarFlagOpt = False,
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
) -> None:
    """Convert the local eval Docker image into an Apptainer SIF on cluster scratch."""
    oscar_cfg = _cluster_for_image_build(
        ctx,
        command="eval-build-apptainer",
        oscar=oscar,
        sherlock=sherlock,
        host=oscar_host,
    )
    image_tag = cluster_sandbox_image(tag, oscar_cfg.cluster)
    sif_path = ensure_apptainer_image(oscar_cfg, tag=image_tag)
    typer.echo(f"Apptainer image ready at {sif_path}")


@app.command("eval-oscar-stop")
def eval_oscar_stop(
    ctx: typer.Context,
    port: int | None = typer.Option(
        None,
        "--port",
        help="Optional local bridge port to stop (default: stop all active eval sessions).",
    ),
    sherlock: SherlockFlagOpt = False,
) -> None:
    """Immediately stop warm vLLM sessions and release their GPU allocations."""
    root = ctx.obj if isinstance(ctx.obj, OscarCliOverrides) else OscarCliOverrides()
    host = (root.host or "sherlock") if sherlock or root.sherlock else None
    stopped = stop_all_oscar_sessions(port=port, host=host)
    if stopped:
        ports_str = ", ".join(str(p) for p in stopped)
        typer.echo(
            f"Stopped {len(stopped)} vLLM session(s) (port(s): {ports_str}) "
            "and released GPU allocation."
        )
    else:
        typer.echo("No active vLLM session found.")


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


def _oscar_job_host(entry: dict[str, Any] | None, override: str | None) -> str:
    if override:
        return override
    if entry is not None and entry.get("host"):
        return str(entry["host"])
    return "oscar"


def _hosts_for_entries(entries: list[dict[str, Any]], override: str | None) -> list[str]:
    if override:
        return [override]
    hosts: list[str] = []
    for entry in entries:
        host = _oscar_job_host(entry, None)
        if host not in hosts:
            hosts.append(host)
    return hosts or ["oscar"]


def _log_dir_targets(entries: list[dict[str, Any]], override: str | None) -> list[tuple[str, str]]:
    """Distinct ``(host, remote logs dir)`` pairs, first-seen order."""
    seen: set[tuple[str, str]] = set()
    targets: list[tuple[str, str]] = []
    for entry in entries:
        remote = remote_logs_dir(str(entry.get("log_path") or ""))
        if remote is None:
            continue
        key = (_oscar_job_host(entry, override), remote)
        if key in seen:
            continue
        seen.add(key)
        targets.append(key)
    return targets


_EASTERN = ZoneInfo("America/New_York")


def _submitted_at(entry: dict[str, Any]) -> float:
    raw = entry.get("submitted_at")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    return float(raw)


def _jobs_newest_first(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Most recently submitted first. Cache order breaks ties."""
    ranked = list(enumerate(entries))
    ranked.sort(key=lambda pair: (_submitted_at(pair[1]), pair[0]), reverse=True)
    return [entry for _, entry in ranked]


def _format_job_time(entry: dict[str, Any]) -> str:
    raw = entry.get("submitted_at")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return "unknown time"
    stamp = datetime.fromtimestamp(float(raw), tz=_EASTERN)
    zone = stamp.tzname() or "EST"
    return stamp.strftime("%Y-%m-%d %H:%M ") + zone


def _queue_text(state: str) -> Text:
    if state == "RUNNING":
        style = "bold green"
    elif state in {"PENDING", "CONFIGURING", "COMPLETING"}:
        style = "yellow"
    elif state == "not queued":
        style = "dim"
    else:
        style = ""
    return Text(state, style=style)


def _print_job_menu(
    newest_first: list[dict[str, Any]],
    states_by_host: dict[str, dict[str, str]],
    *,
    host_override: str | None,
) -> int:
    """Draw the picker table. Returns the number of the ``none`` row."""
    table = Table(
        title="Choose a job log to follow",
        caption="Most recent is 1. Enter that number, or none to stop after the sync.",
        box=box.ROUNDED,
        header_style="bold",
        expand=True,
        pad_edge=False,
    )
    table.add_column("#", justify="right", style="bold cyan", no_wrap=True)
    table.add_column("Job", style="bold", no_wrap=True)
    table.add_column("Host", no_wrap=True)
    table.add_column("Name", overflow="fold")
    table.add_column("Submitted", no_wrap=True)
    table.add_column("Queue", no_wrap=True)
    for index, entry in enumerate(newest_first, start=1):
        host = _oscar_job_host(entry, host_override)
        job_id = str(entry.get("job_id") or "")
        name = str(entry.get("job_name") or "job")
        state = states_by_host.get(host, {}).get(job_id, "not queued")
        table.add_row(str(index), job_id, host, name, _format_job_time(entry), _queue_text(state))
    none_index = len(newest_first) + 1
    table.add_row(
        str(none_index),
        Text("none", style="dim"),
        Text("sync only, do not follow a log", style="dim"),
        "",
        "",
        "",
    )
    Console(highlight=False).print(table)
    return none_index


def _choose_oscar_log_job(
    entries: list[dict[str, Any]],
    states_by_host: dict[str, dict[str, str]],
    *,
    host_override: str | None,
    interactive: bool,
) -> dict[str, Any] | None:
    """Pick the job whose log to follow. ``None`` means sync only."""
    newest_first = _jobs_newest_first(entries)
    if len(entries) == 1 or not interactive:
        return newest_first[0]
    none_index = _print_job_menu(newest_first, states_by_host, host_override=host_override)
    while True:
        raw = str(typer.prompt("Job number", default="1")).strip().lower()
        if raw == "none":
            return None
        if raw.isdigit():
            choice = int(raw)
            if choice == none_index:
                return None
            if 1 <= choice <= len(newest_first):
                return newest_first[choice - 1]
        print(f"Enter a number from 1 to {none_index}, or none.", flush=True)


@app.command("oscar-logs")
def oscar_logs(
    ctx: typer.Context,
    job_id: str | None = typer.Argument(
        None,
        help=(
            "SLURM job ID to follow. With no ID, sync every cached job, "
            "then follow one (prompt when several are cached)."
        ),
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help=(
            "Also copy the HPC data-dir logs directory into outputs/oscar-logs "
            "(already gitignored via outputs/)."
        ),
    ),
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
) -> None:
    """Re-attach live log tailing to a cluster `sbatch` job (Ctrl-C detaches safely).

    With no job ID, copy results for every cached sbatch job, then follow one log.
    A terminal prompts when more than one job is cached, most recent first, with
    each job's submit time in Eastern time. Choose ``none`` to stop after the
    sync. Otherwise the newest job is followed. Pass a job ID to sync and follow
    only that job.

    ``--verbose`` also copies the remote data-dir logs folder into ``outputs/oscar-logs``.
    That copy runs once up front, about every 30 seconds while the tail is attached,
    and once more when the follow returns.

    Fully remote eval jobs copy their result directory on the same schedule. In a
    terminal that copy drives the same Rich progress panel as a local eval, with the
    SLURM log in the vLLM pane. A missing remote directory does not stop the log tail.
    Train jobs stay a plain log tail.
    """
    root = ctx.obj if isinstance(ctx.obj, OscarCliOverrides) else OscarCliOverrides()
    if sherlock and root.enabled:
        raise typer.BadParameter("Choose either --oscar or --sherlock.")
    host_override = oscar_host or root.host or (
        "sherlock" if sherlock or root.sherlock else "oscar" if root.enabled else None
    )
    if job_id is None:
        entries = dedupe_oscar_jobs(load_oscar_jobs())
        if host_override:
            entries = [e for e in entries if str(e.get("host") or "oscar") == host_override]
        if not entries:
            typer.echo(
                "No cached sbatch jobs found. Pass a job ID to cluster-logs.",
                err=True,
            )
            raise typer.Exit(code=1)
    else:
        if host_override is None and ctx.info_name == "cluster-logs":
            matches = [
                entry for entry in dedupe_oscar_jobs(load_oscar_jobs())
                if str(entry.get("job_id")) == str(job_id)
            ]
            if len(matches) > 1:
                raise typer.BadParameter(
                    f"Job ID {job_id} exists on multiple hosts; select --oscar or --sherlock."
                )
        found = (
            resolve_oscar_job(job_id, host=host_override)
            if host_override else resolve_oscar_job(job_id)
        )
        entries = [found] if found is not None else []
        if not entries:
            raise typer.BadParameter(f"No cached job {job_id} on {host_override or 'any host'}.")

    hosts = _hosts_for_entries(entries, host_override)
    sockets: dict[str, Path | None] = {}
    seen_task_ids: set[str] = set()
    log_lines: deque[str] = deque(maxlen=50)
    log_lock = threading.Lock()
    panel: dict[str, EvalTerminalUI] = {}
    rc = 0

    def job_cluster(entry: dict[str, Any]) -> str:
        return str(entry.get("cluster") or (
            "sherlock" if _oscar_job_host(entry, host_override) == "sherlock" else "oscar"
        ))

    def report_sync_failure(
        exc: Exception, *, cluster: str, kind: str, to_panel: bool
    ) -> None:
        message = f"[{cluster}] {kind} sync failed: {exc}"
        if to_panel:
            with log_lock:
                log_lines.append(message)
            return
        print(message, flush=True)

    try:
        for host_name in hosts:
            host_entry = next(e for e in entries if _oscar_job_host(e, host_override) == host_name)
            sockets[host_name] = start_control_master(
                host_name, cluster=job_cluster(host_entry), echo=True
            )

        def pull_results(entry: dict[str, Any], *, echo: bool, to_panel: bool) -> None:
            remote = str(entry.get("results_remote") or "")
            local = str(entry.get("results_local") or "")
            if not remote or not local:
                return
            job_host = _oscar_job_host(entry, host_override)
            cluster = job_cluster(entry)
            try:
                pull_from_oscar(
                    OscarBaseConfig(host=job_host, cluster=cluster),
                    remote_dir=remote,
                    local_dir=Path(local),
                    sock_path=sockets[job_host],
                    echo=echo and not to_panel,
                )
            except Exception as exc:
                report_sync_failure(exc, cluster=cluster, kind="Result", to_panel=to_panel)

        def pull_logs(
            job_host: str, remote_dir: str, *, cluster: str, echo: bool, to_panel: bool
        ) -> None:
            try:
                pull_oscar_logs_dir(
                    OscarBaseConfig(host=job_host, cluster=cluster),
                    remote_dir=remote_dir,
                    local_dir=(
                        OSCAR_LOGS_LOCAL_DIR if job_host == "oscar"
                        else OSCAR_LOGS_LOCAL_DIR / job_host
                    ),
                    sock_path=sockets[job_host],
                    echo=echo and not to_panel,
                )
            except Exception as exc:
                report_sync_failure(exc, cluster=cluster, kind="Log", to_panel=to_panel)

        for entry in entries:
            pull_results(entry, echo=True, to_panel=False)

        pulled_logs: set[tuple[str, str]] = set()
        if verbose:
            for log_host, remote_dir in _log_dir_targets(entries, host_override):
                log_entry = next(
                    e for e in entries if _oscar_job_host(e, host_override) == log_host
                )
                pull_logs(
                    log_host, remote_dir, cluster=job_cluster(log_entry),
                    echo=True, to_panel=False,
                )
                pulled_logs.add((log_host, remote_dir))

        if job_id is None:
            interactive = len(entries) > 1 and _stdout_is_tty()
            states_by_host: dict[str, dict[str, str]] = {}
            if interactive:
                for queued_host, queued_sock in sockets.items():
                    states_by_host[queued_host] = oscar_queue_states(
                        queued_host, sock_path=queued_sock
                    )
            chosen: dict[str, Any] | None = _choose_oscar_log_job(
                entries,
                states_by_host,
                host_override=host_override,
                interactive=interactive,
            )
            if chosen is None:
                print(f"[{job_cluster(entries[0])}] Not following a log.", flush=True)
                return
        else:
            chosen = entries[0] if entries else None

        follow_host = _oscar_job_host(chosen, host_override)
        follow_cluster = job_cluster(chosen)
        for extra_host in list(sockets):
            if extra_host != follow_host:
                close_control_master(extra_host, sockets.pop(extra_host))
        sock_path = sockets[follow_host]
        target_job_id = str(chosen["job_id"]) if chosen is not None else str(job_id)
        results_remote = str(chosen.get("results_remote") or "") if chosen is not None else ""
        results_local = str(chosen.get("results_local") or "") if chosen is not None else ""
        linked = bool(results_remote and results_local)
        use_panel = linked and _stdout_is_tty()
        local_run = Path(results_local) if linked else None

        def replay(ui: EvalTerminalUI) -> None:
            if local_run is None:
                return
            try:
                records = _load_existing_records(local_run / "records.jsonl")
            except (OSError, json.JSONDecodeError):
                return
            apply_new_eval_records(ui, records, seen_task_ids)

        def on_log_line(line: str) -> None:
            clean = strip_ansi(line)
            with log_lock:
                log_lines.append(clean)
            total = parse_eval_total_tasks(clean)
            ui = panel.get("ui")
            if total is None or ui is None:
                return
            try:
                ui.set_total(total)
            except Exception:
                return

        def log_tail(limit: int) -> list[str]:
            with log_lock:
                return list(log_lines)[-limit:]

        log_path = (
            str(chosen["log_path"])
            if chosen is not None and chosen.get("log_path")
            else lookup_remote_log_path(follow_host, target_job_id, sock_path=sock_path)
        )
        if not log_path:
            typer.echo(
                f"Could not determine log path for job {target_job_id} on {follow_host}.",
                err=True,
            )
            raise typer.Exit(code=1)

        logs_remote = remote_logs_dir(log_path) if verbose else None
        if logs_remote and (follow_host, logs_remote) not in pulled_logs:
            pull_logs(follow_host, logs_remote, cluster=follow_cluster, echo=True, to_panel=False)

        def sync_results(*, echo: bool) -> None:
            if chosen is None:
                return
            pull_results(chosen, echo=echo, to_panel=use_panel)

        def sync_logs(*, echo: bool) -> None:
            if not logs_remote:
                return
            pull_logs(
                follow_host, logs_remote, cluster=follow_cluster, echo=echo, to_panel=use_panel
            )

        if not linked:
            print(
                f"[{follow_cluster}] No result directory is linked to this job. "
                "Tailing the log only.",
                flush=True,
            )
        if use_panel and local_run is not None:
            print(
                f"[{follow_cluster}] Eval progress panel. Ctrl-C detaches; the job keeps running.",
                flush=True,
            )
            summary: dict[str, Any] | None = None
            with EvalTerminalUI(
                model_name=str(chosen.get("job_name") or "eval") if chosen else "eval",
                total_tasks=1,
                vllm_log_tail=log_tail,
            ) as ui:
                panel["ui"] = ui
                replay(ui)

                def refresh() -> None:
                    sync_results(echo=False)
                    sync_logs(echo=False)
                    replay(ui)

                try:
                    rc = follow_oscar_job(
                        follow_host,
                        target_job_id,
                        log_path,
                        cluster=follow_cluster,
                        sock_path=sock_path,
                        echo=False,
                        on_tick=refresh,
                        on_log_line=on_log_line,
                    )
                finally:
                    refresh()
                summary_path = local_run / "summary.json"
                if summary_path.is_file():
                    try:
                        loaded = json.loads(summary_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        loaded = None
                    if isinstance(loaded, dict):
                        summary = loaded
            if summary is not None:
                ui.print_summary(summary, str(local_run))
        else:

            def tick() -> None:
                if linked:
                    sync_results(echo=False)
                if logs_remote:
                    sync_logs(echo=False)

            try:
                rc = follow_oscar_job(
                    follow_host,
                    target_job_id,
                    log_path,
                    cluster=follow_cluster,
                    sock_path=sock_path,
                    echo=True,
                    on_tick=tick if linked or logs_remote else None,
                )
            finally:
                if linked:
                    sync_results(echo=True)
                if logs_remote:
                    sync_logs(echo=True)
    finally:
        for open_host, open_sock in sockets.items():
            close_control_master(open_host, open_sock)
    if rc != 0:
        raise typer.Exit(code=rc)


@app.command("oscar-status")
def oscar_status_cmd(
    ctx: typer.Context,
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
) -> None:
    """Show your active SLURM jobs on the selected cluster (`squeue --me`)."""
    root = ctx.obj if isinstance(ctx.obj, OscarCliOverrides) else OscarCliOverrides()
    host = oscar_host or root.host or ("sherlock" if sherlock or root.sherlock else "oscar")
    output = oscar_job_status(host, echo=True)
    typer.echo(output, nl=False)


@app.command("oscar-cancel")
def oscar_cancel_cmd(
    ctx: typer.Context,
    job_id: str = typer.Argument(..., help="SLURM job ID to cancel."),
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
) -> None:
    """Cancel a SLURM job on the selected cluster (`scancel`)."""
    root = ctx.obj if isinstance(ctx.obj, OscarCliOverrides) else OscarCliOverrides()
    host = oscar_host or root.host or ("sherlock" if sherlock or root.sherlock else "oscar")
    cancel_oscar_job(host, job_id, echo=True)
    typer.echo(f"Cancelled job {job_id} on {host}.")


@app.command("sync-to-cluster")
def sync_to_cluster_cmd(
    ctx: typer.Context,
    oscar: OscarFlagOpt = False,
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show which files would be synced without modifying the cluster.",
    ),
) -> None:
    """Rsync all local code and config files to the selected cluster (default: Oscar)."""
    _, cluster_cfg, _, _ = resolve_oscar_options(
        ctx,
        OscarBaseConfig(),
        enabled=oscar,
        sherlock=sherlock,
        host=oscar_host,
    )
    sync_code_to_cluster(cluster_cfg, local_root=Path.cwd(), echo=True, dry_run=dry_run)


@app.command("sync-to-computer")
def sync_to_computer_cmd(
    ctx: typer.Context,
    oscar: OscarFlagOpt = False,
    oscar_host: OscarHostOpt = None,
    sherlock: SherlockFlagOpt = False,
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show which code files and logs would be pulled without writing locally.",
    ),
) -> None:
    """Rsync all code files and SLURM logs from the selected cluster to this computer."""
    _, cluster_cfg, _, _ = resolve_oscar_options(
        ctx,
        OscarBaseConfig(),
        enabled=oscar,
        sherlock=sherlock,
        host=oscar_host,
    )
    sync_code_and_logs_from_cluster(
        cluster_cfg, local_root=Path.cwd(), echo=True, dry_run=dry_run
    )


app.command("cluster-logs")(oscar_logs)
app.command("cluster-status")(oscar_status_cmd)
app.command("cluster-cancel")(oscar_cancel_cmd)
app.command("eval-cluster-stop")(eval_oscar_stop)


if __name__ == "__main__":
    app()
