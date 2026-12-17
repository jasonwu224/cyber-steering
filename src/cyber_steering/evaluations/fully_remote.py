"""Submit one Oscar ``sbatch`` job that serves vLLM and runs the eval on that GPU node."""

from __future__ import annotations

import shlex
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from cyber_steering.eval_config import EvalSuiteConfig
from cyber_steering.evaluations.apptainer_image import ensure_apptainer_image
from cyber_steering.evaluations.materialize import (
    eval_materialize_shell,
    materialize_prelude,
    train_venv_path,
)
from cyber_steering.oscar import (
    OscarBaseConfig,
    _ssh_ctl,
    _rsync_ssh,
    pull_from_oscar,
    remote_shell_path,
    run_on_oscar,
)
from cyber_steering.oscar_setup import ensure_remote_venv, prepare_oscar_env

EVAL_DATA_REL = "data/eval_suite"
_OWN_CONNECTION = object()


def suites_need_apptainer(enabled: list[str]) -> bool:
    """``ab_exec`` and ``bc`` execute inside the sandbox. ``ab_gen`` does not."""
    return any(name in ("ab_exec", "bc") for name in enabled)


def build_remote_eval_command(
    config_arg: str,
    *,
    limit: int | None,
    suites: list[str] | None,
    harness: str | None,
    containers: int | None,
    concurrency: int | None,
    baseline: str | None,
    resume: str | None,
    run_dir: str,
    use_apptainer: bool,
    model_id: str | None = None,
) -> str:
    """Argv for the eval process on the GPU node. Never includes ``--oscar``."""
    parts = ["python", "-m", "cyber_steering.cli", "eval", config_arg]
    if model_id is not None:
        parts.extend(["--model-id", model_id])
    if limit is not None:
        parts.extend(["--limit", str(limit)])
    if suites:
        for name in suites:
            parts.extend(["--suites", name])
    if harness is not None:
        parts.extend(["--harness", harness])
    if containers is not None:
        parts.extend(["--containers", str(containers)])
    if concurrency is not None:
        parts.extend(["--concurrency", str(concurrency)])
    if baseline is not None:
        parts.extend(["--baseline", baseline])
    if resume is not None:
        parts.extend(["--resume", resume])
    else:
        parts.extend(["--run-dir", run_dir])
    if use_apptainer:
        parts.extend(["--sandbox", "apptainer"])
    return shlex.join(parts)


def build_fully_remote_job_body(
    *,
    model_id: str,
    vllm_extra_args: list[str],
    startup_timeout_s: int,
    eval_cmd: str,
    use_apptainer: bool,
    materialize_shell: str | None = None,
) -> str:
    """Shell body run after the sbatch prelude: vLLM on localhost:8000, then eval."""
    extra = " ".join(shlex.quote(str(arg)) for arg in vllm_extra_args)
    extra_suffix = f" {extra}" if extra else ""
    if materialize_shell:
        serve_target = '"$CS_WEIGHTS"'
        served_name = f" --served-model-name {shlex.quote(model_id)}"
    else:
        serve_target = shlex.quote(model_id)
        served_name = ""
    lines = [
        materialize_prelude(materialize_shell).rstrip("\n"),
        "set +e",
        "cleanup() {",
        "  status=$?",
        '  if [ -n "${VLLM_PID:-}" ]; then',
        '    kill "$VLLM_PID" 2>/dev/null || true',
        '    wait "$VLLM_PID" 2>/dev/null || true',
        "  fi",
        '  exit "$status"',
        "}",
        "trap cleanup EXIT",
        (
            f"vllm serve {serve_target} --host 127.0.0.1 --port 8000"
            f"{served_name}{extra_suffix} &"
        ),
        "VLLM_PID=$!",
        f"python - {int(startup_timeout_s)} <<'PY'",
        "import sys, time, urllib.request",
        "timeout_s = int(sys.argv[1])",
        'url = "http://127.0.0.1:8000/v1/models"',
        "deadline = time.time() + timeout_s",
        "while time.time() < deadline:",
        "    try:",
        "        with urllib.request.urlopen(url, timeout=3) as resp:",
        "            if getattr(resp, 'status', 200) == 200:",
        "                sys.exit(0)",
        "    except Exception:",
        "        time.sleep(2)",
        (
            'print("cyber-steering: vLLM did not become healthy on 127.0.0.1:8000", '
            "file=sys.stderr)"
        ),
        "sys.exit(1)",
        "PY",
        'if [ "$?" -ne 0 ]; then',
        "  exit 1",
        "fi",
        'export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"',
        (
            'python -c "import openai, rich, typer" >/dev/null 2>&1 '
            "|| python -m pip install --disable-pip-version-check openai rich typer"
        ),
        'if ! python -c "import openai, rich, typer" >/dev/null 2>&1; then',
        '  echo "cyber-steering: failed to import openai, rich, and typer" >&2',
        "  exit 1",
        "fi",
    ]
    if use_apptainer:
        lines.extend(
            [
                "if ! command -v apptainer >/dev/null 2>&1; then module load apptainer || true; fi",
                'command -v apptainer >/dev/null 2>&1 || {',
                '  echo "apptainer is unavailable on this compute node" >&2; exit 1;',
                '}',
            ]
        )
    lines.extend([eval_cmd, "rc=$?", 'exit "$rc"'])
    return "\n".join(lines) + "\n"


def _rsync_path(
    cfg: OscarBaseConfig,
    local: Path,
    remote: str,
    sock_path: Path | None,
    *,
    echo: bool,
) -> None:
    parent = remote.rsplit("/", 1)[0]
    mkdir = subprocess.run(
        [*_ssh_ctl(sock_path), cfg.host, f"mkdir -p {remote_shell_path(parent)}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if mkdir.returncode != 0:
        raise RuntimeError(
            f"Failed to create {parent} on {cfg.host}: {mkdir.stderr.strip()}"
        )
    cmd = ["rsync", "-az"]
    transport = _rsync_ssh(sock_path)
    if transport is not None:
        cmd.extend(["-e", transport])
    src = str(local)
    if local.is_dir():
        dest = f"{cfg.host}:{remote.rstrip('/')}/"
        src = src.rstrip("/") + "/"
    else:
        dest = f"{cfg.host}:{remote}"
    cmd.extend([src, dest])
    if echo:
        print(f"[{cfg.cluster}] Syncing {local} to {cfg.host}:{remote}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"rsync of {local} to {cfg.host}:{remote} failed.")


def launch_fully_remote_eval(
    cfg: EvalSuiteConfig,
    *,
    config_arg: str,
    limit: int | None,
    suites: list[str] | None,
    harness: str | None,
    containers: int | None,
    concurrency: int | None,
    baseline: Path | None,
    resume: Path | None,
    local_output_base: Path,
    sync: bool,
    follow: bool,
    local_root: Path,
    connection: Path | None | object = _OWN_CONNECTION,
) -> int:
    """Sync, optionally build the SIF, submit the GPU job, and pull results back."""
    if sync and not (local_root / EVAL_DATA_REL).is_dir():
        raise FileNotFoundError(
            f"Eval tasks not found at {local_root / EVAL_DATA_REL}; cannot sync to Oscar."
        )
    data_root = cfg.oscar.remote_data_dir.rstrip("/")
    remote_baseline: str | None = None
    local_baseline: Path | None = None
    if baseline is not None:
        local_baseline = baseline.expanduser().resolve()
        if not local_baseline.is_file():
            raise FileNotFoundError(f"Baseline summary not found: {local_baseline}")
        remote_baseline = f"{data_root}/evals/_baselines/{local_baseline.name}"
    if resume is not None:
        local_run = resume.expanduser().resolve()
        if not local_run.is_dir():
            raise FileNotFoundError(f"Resume directory not found: {local_run}")
        remote_run = f"{data_root}/evals/{local_run.name}"
    else:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        remote_run = f"{data_root}/evals/{cfg.name}_{stamp}"
        local_run = (local_output_base / f"{cfg.name}_{stamp}").resolve()

    use_apptainer = suites_need_apptainer(list(cfg.suites.enabled))
    eval_cmd = build_remote_eval_command(
        config_arg,
        limit=limit,
        suites=suites,
        harness=harness,
        containers=containers,
        concurrency=concurrency,
        baseline=remote_baseline,
        resume=remote_run if resume is not None else None,
        run_dir=remote_run,
        use_apptainer=use_apptainer,
        model_id=cfg.model.id if cfg.oscar.cluster == "sherlock" else None,
    )
    remote_cmd = build_fully_remote_job_body(
        model_id=cfg.model.id,
        vllm_extra_args=list(cfg.oscar.vllm_extra_args),
        startup_timeout_s=cfg.oscar.startup_timeout_s,
        eval_cmd=eval_cmd,
        use_apptainer=use_apptainer,
        materialize_shell=eval_materialize_shell(cfg),
    )
    print(f"[{cfg.oscar.cluster}] Remote results: {remote_run}", flush=True)
    print(f"[{cfg.oscar.cluster}] Local results: {local_run}", flush=True)

    def before(sock: Path | None) -> None:
        prepare_oscar_env(
            cfg.oscar,
            sock,
            kind="eval",
            model_id=cfg.model.id,
            revision=None,
            data_path=None,
            local_root=local_root,
        )
        if eval_materialize_shell(cfg) is not None:
            train_cfg = cfg.oscar.model_copy(
                update={"remote_venv": train_venv_path(cfg.oscar.remote_project_dir)}
            )
            ensure_remote_venv(train_cfg, sock, kind="train", local_root=local_root)
        if use_apptainer:
            ensure_apptainer_image(
                cfg.oscar,
                tag=cfg.docker.image,
                sock_path=sock,
            )
        if resume is not None:
            _rsync_path(cfg.oscar, local_run, remote_run, sock, echo=True)
        if local_baseline is not None and remote_baseline is not None:
            _rsync_path(cfg.oscar, local_baseline, remote_baseline, sock, echo=True)

    def after(sock: Path | None) -> None:
        pull_from_oscar(
            cfg.oscar,
            remote_dir=remote_run,
            local_dir=local_run,
            sock_path=sock,
        )

    return run_on_oscar(
        cfg.oscar,
        remote_cmd,
        job_name=cfg.name,
        follow=follow,
        echo=True,
        sync=sync,
        local_root=local_root,
        before_run=before,
        extra_paths=(EVAL_DATA_REL,) if sync else (),
        after_finish=after if follow else None,
        job_meta={
            "results_remote": remote_run,
            "results_local": str(local_run),
        },
        **({} if connection is _OWN_CONNECTION else {"connection": connection}),
    )
