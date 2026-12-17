"""Login-node checks and CPU-batch provisioning for Brown Oscar.

Creates missing remote directories. Submits a batch job only when a virtualenv
or Hugging Face weight cache is clearly missing. Package installs stay on
compute nodes, never on the login node.
"""

from __future__ import annotations

import glob
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from cyber_steering.oscar import OscarBaseConfig, _ssh_ctl, follow_oscar_job, remote_shell_path

SetupKind = Literal["eval", "train"]

_SETUP_SCRIPTS: dict[SetupKind, str] = {
    "eval": "setup_oscar_vllm_env.sbatch",
    "train": "setup_oscar_train_env.sbatch",
}
_SETUP_JOBS: dict[SetupKind, str] = {
    "eval": "setup-vllm-env",
    "train": "setup-train-env",
}

# Runs on the login node. It only creates directories and checks files.
# It does not import torch, vLLM, or the training stack.
_PROBE_PY = r"""
import os
import stat
import sys

def executable(path):
    # Use the permission bit, not os.access(). bin/activate is not executable,
    # and Oscar login nodes can mount home noexec, which makes access(X_OK) fail
    # for a venv that runs fine on a compute node.
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return False
    return stat.S_ISREG(mode) and bool(mode & stat.S_IXUSR)

def venv_ready(venv, kind):
    activate = os.path.join(venv, "bin", "activate")
    if not os.path.isfile(activate):
        return False
    if not executable(os.path.join(venv, "bin", "python")):
        return False
    if kind == "eval":
        return executable(os.path.join(venv, "bin", "vllm"))
    lib = os.path.join(venv, "lib")
    if not os.path.isdir(lib):
        return False
    for entry in os.scandir(lib):
        site = os.path.join(entry.path, "site-packages", "trl")
        if entry.is_dir() and entry.name.startswith("python") and os.path.isdir(site):
            return True
    return False

project, data, venv, kind, model_kind, model_ref, data_rel = sys.argv[1:8]
project = os.path.expanduser(project)
data = os.path.expanduser(data)
venv = os.path.expanduser(venv)
dirs = [
    project,
    os.path.join(data, "hf_cache"),
    os.path.join(data, "pip_cache"),
    os.path.join(data, "uv_cache"),
    os.path.join(data, "logs"),
]
print("root\t%s\t%s\t%s" % (project, data, venv))
for path in dirs:
    existed = os.path.isdir(path)
    os.makedirs(path, exist_ok=True)
    print("dir\t%s\t%s" % ("exists" if existed else "created", path))
print("venv\t%s\t%s" % ("present" if venv_ready(venv, kind) else "missing", venv))
if model_kind == "local":
    model_path = os.path.expanduser(model_ref)
    status = "present" if os.path.isdir(model_path) else "missing"
    print("model\t%s\t%s" % (status, model_path))
elif model_kind == "hub":
    folder = "models--" + model_ref.replace("/", "--")
    snap = os.path.join(data, "hf_cache", "hub", folder, "snapshots")
    cached = os.path.isdir(snap) and any(os.scandir(snap))
    print("model\t%s\t%s" % ("cached" if cached else "missing", snap))
else:
    print("model\tnone\t")
if data_rel != "-":
    if data_rel.startswith(("/", "~", "./")):
        data_dir = os.path.expanduser(data_rel)
    else:
        data_dir = os.path.join(project, data_rel)
    train = os.path.join(data_dir, "train.jsonl")
    val = os.path.join(data_dir, "validation.jsonl")
    ok = os.path.isfile(train) and os.path.isfile(val)
    print("data\t%s\t%s" % ("present" if ok else "missing", data_dir))
else:
    print("data\tnone\t")
"""


@dataclass(frozen=True)
class RemoteLayout:
    """Expanded remote paths and what the login node found there."""

    project_dir: str
    data_dir: str
    venv_dir: str
    created_dirs: tuple[str, ...]
    venv_present: bool
    model_status: str
    model_path: str
    data_status: str
    data_dir_resolved: str


def ssh_config_path() -> Path:
    return Path.home() / ".ssh" / "config"


def _bare_alias(host: str) -> bool:
    target = host.split("@", 1)[-1]
    return "@" not in host and "." not in target


def _tokenize(line: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for ch in line:
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
            continue
        if ch in "\"'":
            quote = ch
            continue
        if ch.isspace():
            if current:
                tokens.append("".join(current))
                current = []
            continue
        current.append(ch)
    if current:
        tokens.append("".join(current))
    return tokens


def _pattern_matches(pattern: str, host: str) -> bool:
    regex = "".join(
        ".*" if ch == "*" else "." if ch == "?" else re.escape(ch) for ch in pattern
    )
    return re.fullmatch(regex, host) is not None


def _host_tokens_match(tokens: list[str], host: str) -> bool:
    for pattern in tokens:
        if pattern.startswith("!") or pattern == "*":
            continue
        if _pattern_matches(pattern.lower(), host):
            return True
    return False


def _alias_in_config(path: Path, host: str, seen: set[Path]) -> bool:
    resolved = path.expanduser().resolve()
    if resolved in seen or not resolved.is_file():
        return False
    seen.add(resolved)
    text = resolved.read_text(encoding="utf-8", errors="replace")
    found = False
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        tokens = _tokenize(stripped)
        if len(tokens) < 2:
            continue
        keyword = tokens[0].lower()
        if keyword == "include":
            found = _includes_alias(resolved, tokens[1:], host, seen) or found
        elif keyword == "host" and _host_tokens_match(tokens[1:], host):
            found = True
    return found


def _includes_alias(config: Path, patterns: list[str], host: str, seen: set[Path]) -> bool:
    found = False
    for pattern in patterns:
        expanded = os.path.expanduser(pattern)
        if not os.path.isabs(expanded):
            expanded = str(config.parent / expanded)
        for match in sorted(glob.glob(expanded)):
            if _alias_in_config(Path(match), host, seen):
                found = True
    return found


def ssh_alias_configured(host: str, *, config_path: Path | None = None) -> bool:
    """Return whether ``host`` is a direct address or a ``Host`` alias in SSH config."""
    if not _bare_alias(host):
        return True
    path = config_path or ssh_config_path()
    return _alias_in_config(path, host.lower(), set())


def require_ssh_alias(host: str, *, config_path: Path | None = None) -> None:
    """Raise when a bare SSH alias such as ``oscar`` is not in the user's SSH config."""
    if ssh_alias_configured(host, config_path=config_path):
        return
    where = config_path or ssh_config_path()
    raise RuntimeError(
        f"SSH host alias '{host}' is not defined in {where}. "
        f"Add a `Host {host}` entry to that file before running a cluster job."
    )


def _ssh_run(
    host: str,
    sock_path: Path | None,
    remote_cmd: str,
    *,
    stdin: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*_ssh_ctl(sock_path), host, remote_cmd],
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
    )


def _model_kind(model_id: str) -> str:
    if model_id.startswith(("/", "~", "./")):
        return "local"
    return "hub"


def _parse_probe(stdout: str) -> RemoteLayout:
    project = data = venv = ""
    created: list[str] = []
    venv_present = False
    model_status = "none"
    model_path = ""
    data_status = "none"
    data_dir = ""
    for line in stdout.splitlines():
        parts = line.split("\t")
        if not parts:
            continue
        if parts[0] == "root" and len(parts) >= 4:
            project, data, venv = parts[1], parts[2], parts[3]
        elif parts[0] == "dir" and len(parts) >= 3 and parts[1] == "created":
            created.append(parts[2])
        elif parts[0] == "venv" and len(parts) >= 3:
            venv_present = parts[1] == "present"
        elif parts[0] == "model" and len(parts) >= 2:
            model_status = parts[1]
            model_path = parts[2] if len(parts) >= 3 else ""
        elif parts[0] == "data" and len(parts) >= 2:
            data_status = parts[1]
            data_dir = parts[2] if len(parts) >= 3 else ""
    if not project or not data or not venv:
        raise RuntimeError(f"Oscar directory probe returned unexpected output:\n{stdout}")
    return RemoteLayout(
        project_dir=project,
        data_dir=data,
        venv_dir=venv,
        created_dirs=tuple(created),
        venv_present=venv_present,
        model_status=model_status,
        model_path=model_path,
        data_status=data_status,
        data_dir_resolved=data_dir,
    )


def _probe(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    *,
    kind: SetupKind,
    model_id: str,
    data_path: str | None,
) -> RemoteLayout:
    args = [
        cfg.remote_project_dir,
        cfg.remote_data_dir,
        cfg.remote_venv,
        kind,
        _model_kind(model_id),
        model_id,
        data_path or "-",
    ]
    remote = "python3 - " + " ".join(shlex.quote(arg) for arg in args)
    res = _ssh_run(cfg.host, sock_path, remote, stdin=_PROBE_PY)
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"Failed to inspect directories on {cfg.host}: {detail}")
    return _parse_probe(res.stdout)


def _report_dirs(layout: RemoteLayout, *, cluster: str, echo: bool) -> None:
    if not echo:
        return
    if not layout.created_dirs:
        print(f"[{cluster}] remote directories already exist", flush=True)
        return
    for path in layout.created_dirs:
        print(f"[{cluster}] remote dir missing, creating: {path}", flush=True)


def _require_train_data(cfg: OscarBaseConfig, layout: RemoteLayout, data_path: str) -> None:
    if layout.data_status != "missing":
        return
    if data_path.startswith(("/", "~", "./")):
        remote = data_path.rstrip("/")
        source = remote
    else:
        remote = f"{cfg.remote_project_dir.rstrip('/')}/{data_path.strip('/')}"
        source = data_path.strip("/")
    parent = str(Path(remote).parent)
    mkdir = shlex.quote(f"mkdir -p {remote_shell_path(parent)}")
    raise RuntimeError(
        "Training data missing on "
        f"{cfg.host}: {layout.data_dir_resolved}/train.jsonl or validation.jsonl.\n"
        "Prepare or copy the dataset locally, then run:\n"
        f"  ssh {shlex.quote(cfg.host)} {mkdir}\n"
        f"  rsync -av {source}/ {cfg.host}:{remote}/"
    )


def _require_local_model(
    cfg: OscarBaseConfig,
    model_id: str,
    layout: RemoteLayout,
    *,
    echo: bool,
) -> None:
    if layout.model_status != "missing":
        if echo and layout.model_status == "present":
            print(f"[{cfg.cluster}] model directory ready: {layout.model_path}", flush=True)
        return
    remote = model_id.rstrip("/")
    raise RuntimeError(
        f"Model directory missing on {cfg.host}: {layout.model_path}.\n"
        "Copy the checkpoint with:\n"
        f"  rsync -av /path/to/checkpoint/ {cfg.host}:{remote}/"
    )


def _script_path(local_root: Path, name: str) -> Path:
    path = local_root / "slurm" / name
    if not path.is_file():
        raise RuntimeError(f"Oscar setup script not found: {path}")
    return path


def _export_arg(pairs: list[tuple[str, str]]) -> str:
    parts = ["ALL"]
    for key, value in pairs:
        if any(ch in value for ch in ", \n\t"):
            raise RuntimeError(f"Cannot export {key}: value contains whitespace or a comma.")
        parts.append(f"{key}={value}")
    return ",".join(parts)


def _base_export(layout: RemoteLayout) -> list[tuple[str, str]]:
    return [
        ("PROJECT_DIR", layout.project_dir),
        ("DATA_DIR", layout.data_dir),
        ("VENV_DIR", layout.venv_dir),
    ]


def _submit_batch(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    layout: RemoteLayout,
    script: Path,
    job_name: str,
    export: list[tuple[str, str]],
) -> str:
    log_dir = f"{layout.data_dir}/logs"
    # Sherlock allows high_p only on owner partitions. Give the short, blocking
    # environment setup jobs priority within our default owner partition.
    setup_priority = (
        "--partition=willhies --qos=high_p "
        if cfg.cluster == "sherlock"
        and cfg.partition == "willhies"
        and job_name in _SETUP_JOBS.values()
        else f"--partition={'normal' if cfg.cluster == 'sherlock' else 'batch'} "
    )
    remote = (
        "sbatch --parsable "
        f"{setup_priority}"
        f"--output={shlex.quote(f'{log_dir}/{job_name}-%j.log')} "
        f"--error={shlex.quote(f'{log_dir}/{job_name}-%j.log')} "
        f"--export={shlex.quote(_export_arg([*export, ('CLUSTER', cfg.cluster)]))}"
    )
    res = _ssh_run(cfg.host, sock_path, remote, stdin=script.read_text(encoding="utf-8"))
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"sbatch submission on {cfg.host} failed: {detail}")
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"sbatch returned empty output on {cfg.host}.")
    return lines[-1].split(";", 1)[0].strip()


def _wait_batch(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    job_id: str,
    log_path: str,
    *,
    echo: bool,
) -> None:
    started = time.perf_counter()
    try:
        rc = follow_oscar_job(
            cfg.host,
            job_id,
            log_path,
            cluster=cfg.cluster,
            sock_path=sock_path,
            echo=echo,
            detach_on_interrupt=False,
        )
    except KeyboardInterrupt:
        _ssh_run(cfg.host, sock_path, f"scancel {shlex.quote(job_id)}")
        raise RuntimeError(
            f"Cancelled {cfg.cluster.capitalize()} setup job {job_id}."
        ) from None
    if rc != 0:
        raise RuntimeError(
            f"{cfg.cluster.capitalize()} setup job {job_id} failed. Remote log: {log_path}"
        )
    if echo:
        print(f"[{cfg.cluster}] Setup job {job_id} wait: {time.perf_counter() - started:.1f}s", flush=True)


def _run_batch_script(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    layout: RemoteLayout,
    script: Path,
    job_name: str,
    export: list[tuple[str, str]],
    *,
    echo: bool,
) -> None:
    job_id = _submit_batch(cfg, sock_path, layout, script, job_name, export)
    log_path = f"{layout.data_dir}/logs/{job_name}-{job_id}.log"
    if echo:
        print(f"[{cfg.cluster}] Remote log: {log_path}", flush=True)
    _wait_batch(cfg, sock_path, job_id, log_path, echo=echo)


def _ensure_venv(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    layout: RemoteLayout,
    *,
    kind: SetupKind,
    local_root: Path,
    echo: bool,
) -> None:
    if layout.venv_present:
        if echo:
            print(f"[{cfg.cluster}] venv ready: {layout.venv_dir}", flush=True)
        return
    if echo:
        print(
            f"[{cfg.cluster}] venv missing at {layout.venv_dir}, "
            "submitting CPU batch setup (no login-node install)",
            flush=True,
        )
    _run_batch_script(
        cfg,
        sock_path,
        layout,
        _script_path(local_root, _SETUP_SCRIPTS[kind]),
        _SETUP_JOBS[kind],
        _base_export(layout),
        echo=echo,
    )
    if echo:
        print(f"[{cfg.cluster}] venv ready: {layout.venv_dir}", flush=True)


def _ensure_hub_model(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    layout: RemoteLayout,
    *,
    model_id: str,
    revision: str | None,
    local_root: Path,
    echo: bool,
) -> None:
    if layout.model_status == "cached":
        if echo:
            print(f"[{cfg.cluster}] model cache ready: {model_id}", flush=True)
        return
    if layout.model_status != "missing":
        return
    if echo:
        print(
            f"[{cfg.cluster}] model cache missing for {model_id}, submitting CPU batch download",
            flush=True,
        )
    export = [*_base_export(layout), ("MODEL_ID", model_id)]
    if revision:
        export.append(("MODEL_REVISION", revision))
    _run_batch_script(
        cfg,
        sock_path,
        layout,
        _script_path(local_root, "download_model.sbatch"),
        "download-hf-model",
        export,
        echo=echo,
    )
    if echo:
        print(f"[{cfg.cluster}] model cache ready: {model_id}", flush=True)


def ensure_remote_venv(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    *,
    kind: SetupKind,
    local_root: Path,
    echo: bool = True,
) -> None:
    """Create the remote project dirs and submit the CPU setup job if this venv is missing."""
    layout = _probe(cfg, sock_path, kind=kind, model_id="./skip", data_path=None)
    _report_dirs(layout, cluster=cfg.cluster, echo=echo)
    _ensure_venv(cfg, sock_path, layout, kind=kind, local_root=local_root, echo=echo)


def prepare_oscar_env(
    cfg: OscarBaseConfig,
    sock_path: Path | None,
    *,
    kind: SetupKind,
    model_id: str,
    revision: str | None = None,
    data_path: str | None = None,
    check_train_splits: bool = True,
    local_root: Path,
    echo: bool = True,
) -> None:
    """Make remote dirs, and submit CPU-batch setup only for a missing venv or weight cache.

    Training jsonl and local checkpoint directories are not created. A missing
    dataset or checkpoint stops with an ``rsync`` command.
    """
    if kind == "train" and check_train_splits and not data_path:
        raise RuntimeError("Train provisioning requires data_path.")
    probe_data = data_path if (kind == "train" and check_train_splits) else None
    layout = _probe(cfg, sock_path, kind=kind, model_id=model_id, data_path=probe_data)
    _report_dirs(layout, cluster=cfg.cluster, echo=echo)
    if kind == "train" and check_train_splits and data_path is not None:
        _require_train_data(cfg, layout, data_path)
    if _model_kind(model_id) == "local":
        _require_local_model(cfg, model_id, layout, echo=echo)
    _ensure_venv(cfg, sock_path, layout, kind=kind, local_root=local_root, echo=echo)
    if _model_kind(model_id) == "hub":
        _ensure_hub_model(
            cfg,
            sock_path,
            layout,
            model_id=model_id,
            revision=revision,
            local_root=local_root,
            echo=echo,
        )
