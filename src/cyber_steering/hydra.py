"""Launch and manage Brown CS Hydra evals from a laptop (``cyber-steering eval --hydra``).

Hydra differs from Oscar/Sherlock in one way that shapes this module: its GPU nodes
have no container runtime (no Apptainer, Singularity or Podman), so the
``--fully-remote`` design used there (vLLM + sandbox inside one GPU job) cannot work.
Instead, over SSH to the astros login node this module:

1. rsyncs ``src/``, ``configs/``, ``scripts/``, ``slurm/`` and ``data/eval_suite`` to a
   dedicated mirror directory (never the git checkout on Hydra);
2. starts ``scripts/run_hydra_eval.py`` under ``setsid nohup`` on the login node. That
   script submits the vLLM GPU job, runs the eval with the rootless Podman sandbox on
   astros, and cancels the GPU job at the end. It survives the laptop or SSH closing;
3. tails its log, and copies the run directory back when it ends.

Every launch has a control directory ``<remote_outputs>/hydra_launcher/<run_name>``
holding ``launch.sh``, ``launcher.log``, ``pid``, ``host``, ``launch.json``,
``vllm_job_id`` and, when done, ``exit_code`` (or ``cancelled``).
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field

from cyber_steering.eval_config import EvalSuiteConfig
from cyber_steering.oscar import close_control_master, start_control_master

STATE_SENTINEL = "__CS_HYDRA_STATE__="
SYNC_PATHS: tuple[str, ...] = (
    "src",
    "pyproject.toml",
    "configs",
    "scripts",
    "slurm",
    "data/eval_suite",
)
# Top-level entries of the mirror copied into each launch's code/ snapshot (~3 MB).
SYNC_TOP_LEVEL: tuple[str, ...] = ("src", "pyproject.toml", "configs", "scripts", "slurm", "data")
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class HydraConfig(BaseModel):
    """Where things live on Hydra. Defaults match the layout under /home/jwu221."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    host: str = Field(default="hydra", min_length=1, description="SSH alias for astros.")
    remote_project_dir: str = Field(
        default="~/cyber-steering-remote",
        description="rsync mirror of the laptop checkout. Must not be a git checkout.",
    )
    remote_outputs_dir: str = "~/cyber-steering-outputs"
    eval_venv: str = "~/cyber-steering/.venv-eval"
    ablit_venv: str = "~/cyber-steering/.venv"
    hf_home: str = "~/hf_cache"
    constraint: str = "l40s|l40|rtx_a6000"
    walltime: str = "06:00:00"
    max_model_len: int = Field(default=16384, ge=1024)
    max_num_seqs: int = Field(default=16, ge=1)
    # Queue wait + model load before giving up. Hydra's 48 GB GPUs are often all busy, so
    # the default waits a day; the launcher only polls squeue meanwhile.
    startup_timeout_s: int = Field(default=24 * 3600, ge=60)

    def control_dir(self, run_name: str) -> str:
        return f"{self.remote_outputs_dir.rstrip('/')}/hydra_launcher/{run_name}"

    def code_dir(self, run_name: str) -> str:
        return f"{self.control_dir(run_name)}/code"

    def run_dir(self, run_name: str) -> str:
        return f"{self.remote_outputs_dir.rstrip('/')}/evals/{run_name}"


@dataclass(frozen=True)
class HydraLaunch:
    """Everything that defines one launch; written to ``launch.json`` on Hydra."""

    run_name: str
    launch_id: str
    config_rel: str
    model_source: str
    served_model_name: str
    resume: bool
    retry_errors: bool
    containers: int
    concurrency: int
    limit: int | None
    suites: tuple[str, ...]
    harness: str | None
    baseline_remote: str | None
    git_commit: str
    git_dirty: bool | None


# --------------------------------------------------------------------------- shell helpers


def rpath(path: str) -> str:
    """Double-quoted remote path; a leading ``~`` becomes ``$HOME`` so bash expands it."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        rest = path[2:].replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
        rest = rest.replace("`", "\\`")
        return f'"$HOME/{rest}"'
    return shlex.quote(path)


def rsync_remote(path: str) -> str:
    """Remote path for ``host:path`` in rsync. rsync paths are relative to the remote
    home, so ``~/x`` becomes ``x`` (rsync 3.2.4+ and openrsync do not expand ``~``)."""
    if path == "~":
        return "."
    return path[2:] if path.startswith("~/") else path


def to_remote_home(path: str, *, local_home: Path | None = None) -> str:
    """Undo the laptop shell's ``~`` expansion for paths meant for Hydra.

    ``--model-source ~/x`` reaches us as ``/Users/<me>/x``. When such a path does not
    exist locally it can only mean Hydra's home, so it becomes ``~/x`` again.
    """
    home = str((local_home or Path.home()).resolve())
    if path.startswith(home + "/") and not Path(path).exists():
        return "~/" + path[len(home) + 1 :]
    return path


def validate_run_name(name: str) -> str:
    if not _RUN_NAME_RE.match(name):
        raise ValueError(
            f"Run name {name!r} must be letters, digits, '.', '_' or '-' (no slashes)."
        )
    return name


def new_run_name(config_name: str, *, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return validate_run_name(f"{config_name}_{stamp}")


def local_git_state(root: Path) -> tuple[str, bool | None]:
    def _git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = _git("rev-parse", "HEAD") or "unavailable"
    status = _git("status", "--porcelain", "--untracked-files=no")
    return commit, (None if status is None else bool(status))


# --------------------------------------------------------------------------- script builders


def build_rsync_command(cfg: HydraConfig, *, local_root: Path) -> list[str]:
    """Mirror the eval code and task data. ``--delete`` is safe: the target is a mirror."""
    sources = [p for p in SYNC_PATHS if (local_root / p).exists()]
    missing = {"src", "configs", "scripts", "slurm", "data/eval_suite"} - set(sources)
    if missing:
        raise FileNotFoundError(
            f"Missing under {local_root}: {', '.join(sorted(missing))}. Run from the repo root."
        )
    return [
        "rsync",
        "-azR",
        "--delete",
        "--exclude",
        "__pycache__",
        "--exclude",
        "*.pyc",
        "--exclude",
        ".DS_Store",
        *sources,
        f"{cfg.host}:{rsync_remote(cfg.remote_project_dir).rstrip('/')}/",
    ]


def build_preflight_script(
    cfg: HydraConfig,
    *,
    model_source: str,
    needs_sandbox: bool,
    image: str,
) -> str:
    """Remote checks run before launching. Prints ``KEY=VALUE`` lines; never modifies state."""
    proj = rpath(cfg.remote_project_dir)
    py = rpath(f"{cfg.eval_venv.rstrip('/')}/bin/python")
    lines = [
        "set +e",
        'echo "HOST=$(hostname -f)"',
        f"if [ -d {proj}/.git ]; then echo PROJECT_IS_GIT=1; else echo PROJECT_IS_GIT=0; fi",
        f"if [ -x {py} ]; then echo EVAL_PY=1; else echo EVAL_PY=0; fi",
        "if command -v sbatch >/dev/null 2>&1; then echo SBATCH=1; else echo SBATCH=0; fi",
        "if command -v podman >/dev/null 2>&1; then echo PODMAN=1; else echo PODMAN=0; fi",
    ]
    if model_source.startswith(("/", "~/")):
        lines.append(
            f"if [ -e {rpath(model_source)} ]; then echo MODEL=1; else echo MODEL=0; fi"
        )
    else:
        cache_dir = f"{cfg.hf_home.rstrip('/')}/hub/models--{model_source.replace('/', '--')}"
        lines.append(
            f"if [ -d {rpath(cache_dir)} ]; then echo MODEL=1; else echo MODEL=0; fi"
        )
    check = "import cyber_steering.cli"
    if needs_sandbox:
        check += (
            "; from cyber_steering.evaluations.sandbox import podman_image_exists"
            f"; print('IMAGE=' + ('1' if podman_image_exists({image!r}) else '0'))"
        )
    lines.append(
        f"cd {proj} 2>/dev/null && PYTHONPATH=src {py} -c {shlex.quote(check)} "
        "2>/tmp/cs_hydra_preflight_$$.err && echo IMPORT=1 "
        "|| { echo IMPORT=0; tail -n 5 /tmp/cs_hydra_preflight_$$.err | sed 's/^/IMPORT_ERR: /'; }"
    )
    lines.append("rm -f /tmp/cs_hydra_preflight_$$.err")
    return "\n".join(lines) + "\n"


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.isupper() and key.replace("_", "").isalnum():
            out.setdefault(key, value.strip())
    return out


def preflight_problems(
    kv: dict[str, str],
    *,
    cfg: HydraConfig,
    model_source: str,
    needs_sandbox: bool,
    image: str,
    error_lines: list[str],
) -> list[str]:
    """Human-readable reasons not to launch."""
    problems: list[str] = []
    if kv.get("PROJECT_IS_GIT") == "1":
        problems.append(
            f"{cfg.remote_project_dir} on Hydra is a git checkout; the launcher mirrors "
            "code with rsync --delete and would overwrite it. Use a separate "
            "--hydra-project-dir (default ~/cyber-steering-remote)."
        )
    if kv.get("EVAL_PY") != "1":
        problems.append(f"No python at {cfg.eval_venv}/bin/python on Hydra.")
    if kv.get("SBATCH") != "1":
        problems.append(f"sbatch is not on PATH on {kv.get('HOST', cfg.host)}.")
    if needs_sandbox and kv.get("PODMAN") != "1":
        problems.append(f"podman is not on PATH on {kv.get('HOST', cfg.host)}.")
    if kv.get("MODEL") != "1":
        problems.append(
            f"Model source {model_source!r} not found on Hydra (paths must exist there; HF "
            f"ids must be cached under {cfg.hf_home}/hub). For an abliterated model pass "
            "--model-source with its run dir, e.g. ~/cyber-steering-outputs/qwen35_4b_cyber_dim."
        )
    if kv.get("IMPORT") != "1":
        detail = "; ".join(error_lines) or "no output"
        problems.append(f"Synced code does not import with {cfg.eval_venv}: {detail}")
    elif needs_sandbox and kv.get("IMAGE") != "1":
        problems.append(
            f"Podman image {image!r} not found on Hydra. On astros run: "
            "uv run cyber-steering eval-build-image --sandbox podman"
        )
    return problems


def build_launch_script(cfg: HydraConfig, launch: HydraLaunch) -> str:
    """``launch.sh`` run on astros under ``setsid nohup``."""
    ctrl = rpath(cfg.control_dir(launch.run_name))
    eval_py = rpath(f"{cfg.eval_venv.rstrip('/')}/bin/python")
    run_dir = rpath(cfg.run_dir(launch.run_name))
    args: list[str] = [
        "scripts/run_hydra_eval.py",
        shlex.quote(launch.config_rel),
        "--model-source",
        rpath(launch.model_source)
        if launch.model_source.startswith(("/", "~/"))
        else shlex.quote(launch.model_source),
        "--served-model-name",
        shlex.quote(launch.served_model_name),
        "--sandbox",
        "podman",
        "--containers",
        str(launch.containers),
        "--concurrency",
        str(launch.concurrency),
        "--constraint",
        shlex.quote(cfg.constraint),
        "--time",
        shlex.quote(cfg.walltime),
        "--max-model-len",
        str(cfg.max_model_len),
        "--max-num-seqs",
        str(cfg.max_num_seqs),
        "--startup-timeout",
        str(cfg.startup_timeout_s),
    ]
    args.extend(["--resume", run_dir] if launch.resume else ["--run-dir", run_dir])
    if launch.retry_errors:
        args.append("--retry-errors")
    if launch.limit is not None:
        args.extend(["--limit", str(launch.limit)])
    for name in launch.suites:
        args.extend(["--suites", shlex.quote(name)])
    if launch.harness is not None:
        args.extend(["--harness", shlex.quote(launch.harness)])
    if launch.baseline_remote is not None:
        args.extend(["--baseline", rpath(launch.baseline_remote)])

    dirty = "" if launch.git_dirty is None else ("1" if launch.git_dirty else "0")
    # Run from this launch's frozen copy of the mirror (made by build_start_command), so a
    # later sync for another launch cannot change code under a run that is still going.
    proj = rpath(cfg.code_dir(launch.run_name))
    env = {
        "CS_PROJECT_DIR": proj,
        "CS_OUTPUTS_ROOT": rpath(cfg.remote_outputs_dir),
        "CS_EVAL_VENV": rpath(cfg.eval_venv),
        "EVAL_VENV": rpath(cfg.eval_venv),
        "ABLIT_VENV": rpath(cfg.ablit_venv),
        "CS_HF_HOME": rpath(cfg.hf_home),
        "CS_HYDRA_CTRL_DIR": ctrl,
        "CS_LAUNCH_ID": shlex.quote(launch.launch_id),
        "CYBER_STEERING_GIT_COMMIT": shlex.quote(launch.git_commit),
        "CYBER_STEERING_GIT_DIRTY": shlex.quote(dirty),
        "PYTHONUNBUFFERED": "1",
    }
    lines = [
        "#!/usr/bin/env bash",
        f"# cyber-steering eval --hydra launch {launch.launch_id} ({launch.run_name})",
        "set -u",
        f"CTRL={ctrl}",
        'echo "$$" > "$CTRL/pid"',
        'hostname -f > "$CTRL/host"',
        'echo "[hydra-launch] $(date -u +%Y-%m-%dT%H:%M:%SZ) start pid=$$ host=$(hostname -f)"',
        *[f"export {k}={v}" for k, v in env.items()],
        f'cd {proj} || {{ echo 127 > "$CTRL/exit_code"; exit 127; }}',
        f"{eval_py} " + " ".join(args),
        "rc=$?",
        'echo "[hydra-launch] $(date -u +%Y-%m-%dT%H:%M:%SZ) eval exited rc=$rc"',
        'echo "$rc" > "$CTRL/exit_code"',
        'exit "$rc"',
    ]
    return "\n".join(lines) + "\n"


def build_start_command(cfg: HydraConfig, run_name: str) -> str:
    """Refuse if this run is already active; else snapshot the mirror into ``code/``,
    install ``launch.sh`` (from stdin) and start it."""
    ctrl = rpath(cfg.control_dir(run_name))
    mirror = rpath(cfg.remote_project_dir)
    code = rpath(cfg.code_dir(run_name))
    return "\n".join(
        [
            "set -e",
            f"CTRL={ctrl}",
            'mkdir -p "$CTRL"',
            _alive_snippet(),
            'if alive; then echo "ALREADY_RUNNING pid=$(cat "$CTRL/pid")"; exit 3; fi',
            f"rm -rf {code}",
            f"mkdir -p {code}",
            f"(cd {mirror} && cp -a {' '.join(SYNC_TOP_LEVEL)} {code}/)",
            'cat > "$CTRL/launch.sh"',
            'rm -f "$CTRL/exit_code" "$CTRL/cancelled" "$CTRL/vllm_job_id" "$CTRL/pid"',
            'setsid nohup bash "$CTRL/launch.sh" >> "$CTRL/launcher.log" 2>&1 < /dev/null &',
            "for _ in $(seq 1 20); do [ -s \"$CTRL/pid\" ] && break; sleep 0.25; done",
            'if [ -s "$CTRL/pid" ]; then echo "STARTED pid=$(cat "$CTRL/pid") host=$(hostname -f)";'
            ' else echo "START_FAILED"; tail -n 20 "$CTRL/launcher.log"; exit 4; fi',
        ]
    ) + "\n"


def _alive_snippet() -> str:
    # The pid file holds the launch.sh session leader. Checking the command line guards
    # against PID reuse after the launcher has died.
    return (
        "alive() { [ -s \"$CTRL/pid\" ] && "
        "ps -p \"$(cat \"$CTRL/pid\")\" -o args= 2>/dev/null | grep -q 'launch.sh'; }"
    )


def _state_snippet() -> str:
    return "\n".join(
        [
            _alive_snippet(),
            "state() {",
            '  if alive; then S=running',
            '  elif [ -f "$CTRL/exit_code" ]; then S="exited rc=$(cat "$CTRL/exit_code")"',
            '  elif [ -f "$CTRL/cancelled" ]; then S=cancelled',
            '  elif [ -f "$CTRL/pid" ]; then S=dead',
            "  else S=missing; fi",
            '  H=$(cat "$CTRL/host" 2>/dev/null || echo "?")',
            f'  echo "{STATE_SENTINEL}$S host=$H here=$(hostname -f)"',
            "}",
        ]
    )


def build_state_command(cfg: HydraConfig, run_name: str) -> str:
    return "\n".join(
        [f"CTRL={rpath(cfg.control_dir(run_name))}", _state_snippet(), "state"]
    ) + "\n"


def build_follow_command(cfg: HydraConfig, run_name: str, *, lines: int = 200) -> str:
    """Tail ``launcher.log`` until the launcher exits, then print the final state."""
    return "\n".join(
        [
            f"CTRL={rpath(cfg.control_dir(run_name))}",
            _state_snippet(),
            f'tail -n {int(lines)} -F "$CTRL/launcher.log" 2>/dev/null &',
            "T=$!",
            'trap "kill $T 2>/dev/null" EXIT HUP INT TERM',
            # Stop when the launcher ends, or when our SSH session goes away (the parent
            # sshd exits on disconnect), so a detached follow leaves nothing behind.
            "P0=$PPID",
            'while alive && kill -0 "$P0" 2>/dev/null; do sleep 5; done',
            'kill -0 "$P0" 2>/dev/null || exit 0',
            "sleep 2",
            'kill "$T" 2>/dev/null',
            "state",
        ]
    ) + "\n"


def build_list_command(cfg: HydraConfig) -> str:
    base = rpath(f"{cfg.remote_outputs_dir.rstrip('/')}/hydra_launcher")
    return "\n".join(
        [
            f"BASE={base}",
            '[ -d "$BASE" ] || exit 0',
            'for CTRL in "$BASE"/*/; do',
            '  CTRL=${CTRL%/}',
            _state_snippet(),
            '  printf "%s\\t" "$(basename "$CTRL")"; state',
            "done",
        ]
    ) + "\n"


def build_cancel_command(cfg: HydraConfig, run_name: str) -> str:
    """Stop the launcher's process group, its vLLM job, and its Podman containers."""
    ctrl = rpath(cfg.control_dir(run_name))
    proj = rpath(cfg.remote_project_dir)
    py = rpath(f"{cfg.eval_venv.rstrip('/')}/bin/python")
    cleanup = (
        "import json,sys; "
        "from cyber_steering.evaluations.sandbox import remove_podman_containers_for_launch as f; "
        "print('PODMAN_REMOVED=' + str(len(f(sys.argv[1]))))"
    )
    return "\n".join(
        [
            f"CTRL={ctrl}",
            '[ -d "$CTRL" ] || { echo "NO_SUCH_RUN"; exit 2; }',
            _alive_snippet(),
            'touch "$CTRL/cancelled"',
            "if alive; then",
            '  P=$(cat "$CTRL/pid")',
            '  kill -TERM -- "-$P" 2>/dev/null || kill -TERM "$P" 2>/dev/null',
            "  for _ in $(seq 1 30); do alive || break; sleep 1; done",
            '  alive && kill -KILL -- "-$P" 2>/dev/null',
            '  echo "LAUNCHER_STOPPED pid=$P"',
            "else",
            '  echo "LAUNCHER_NOT_RUNNING"',
            "fi",
            'if [ -s "$CTRL/vllm_job_id" ]; then',
            '  J=$(cat "$CTRL/vllm_job_id")',
            '  scancel "$J" 2>/dev/null && echo "SCANCEL=$J"',
            "fi",
            'LID=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))[\'launch_id\'])"'
            ' "$CTRL/launch.json" 2>/dev/null)',
            f'if [ -n "$LID" ]; then cd {proj} && PYTHONPATH=src {py} -c {shlex.quote(cleanup)}'
            ' "$LID" 2>/dev/null; fi',
        ]
    ) + "\n"


# --------------------------------------------------------------------------- SSH operations


def _ssh(
    host: str, script: str, *, sock: Path | None, stdin: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` with bash on ``host``. Without ``stdin`` the script goes over stdin
    (no quoting limits); with ``stdin`` it is passed as ``bash -c`` and ``stdin`` is data."""
    cmd = ["ssh"]
    if sock is not None:
        cmd.extend(["-S", str(sock)])
    cmd.extend([host, "bash -s" if stdin is None else f"bash -c {shlex.quote(script)}"])
    return subprocess.run(
        cmd,
        input=script if stdin is None else stdin,
        text=True,
        capture_output=True,
        check=False,
    )


def _rsync_up(cfg: HydraConfig, local: Path, remote: str, sock: Path | None) -> None:
    parent = str(PurePosixPath(remote).parent)
    mk = _ssh(cfg.host, f"mkdir -p {rpath(parent)}", sock=sock)
    if mk.returncode != 0:
        raise RuntimeError(f"mkdir {parent} on {cfg.host} failed: {mk.stderr.strip()}")
    cmd = ["rsync", "-az"]
    if sock is not None:
        cmd.extend(["-e", f"ssh -S {shlex.quote(str(sock))}"])
    dest = rsync_remote(remote)
    if local.is_dir():
        cmd.extend([f"{local}/", f"{cfg.host}:{dest.rstrip('/')}/"])
    else:
        cmd.extend([str(local), f"{cfg.host}:{dest}"])
    if subprocess.run(cmd, check=False).returncode != 0:
        raise RuntimeError(f"rsync {local} -> {cfg.host}:{remote} failed.")


def pull_run(cfg: HydraConfig, run_name: str, local_base: Path, *, sock: Path | None) -> Path:
    """Copy the run directory and the launcher log back. Never deletes local files."""
    local_run = (local_base / run_name).resolve()
    local_run.mkdir(parents=True, exist_ok=True)
    ssh_e = ["-e", f"ssh -S {shlex.quote(str(sock))}"] if sock is not None else []
    remote_run = rsync_remote(cfg.run_dir(run_name))
    res = subprocess.run(
        ["rsync", "-az", *ssh_e, f"{cfg.host}:{remote_run.rstrip('/')}/", f"{local_run}/"],
        check=False,
        stderr=subprocess.PIPE,
        text=True,
    )
    pulled = res.returncode == 0
    if not pulled:
        err = (res.stderr or "").strip()
        if "No such file or directory" in err:
            # Normal when the eval never started (e.g. the vLLM job never got a GPU).
            print(f"[hydra] No results on Hydra yet ({cfg.run_dir(run_name)} does not exist).",
                  flush=True)
        else:
            print(f"[hydra] Could not copy {cfg.run_dir(run_name)}: {err}", flush=True)
    ctrl_rel = rsync_remote(cfg.control_dir(run_name))
    log_dir = local_run / "_hydra_launcher"
    log_dir.mkdir(exist_ok=True)
    subprocess.run(
        [
            "rsync", "-az", *ssh_e,
            "--include", "launcher.log", "--include", "launch.json", "--include", "launch.sh",
            "--include", "exit_code", "--include", "vllm_job_id", "--exclude", "*",
            f"{cfg.host}:{ctrl_rel.rstrip('/')}/", f"{log_dir}/",
        ],
        check=False,
    )
    if pulled:
        print(f"[hydra] Results in {local_run}", flush=True)
    else:
        print(f"[hydra] Launcher log copied to {log_dir}", flush=True)
    return local_run


def parse_state(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        if STATE_SENTINEL in line:
            return line.split(STATE_SENTINEL, 1)[1].strip()
    return None


def follow(cfg: HydraConfig, run_name: str, *, sock: Path | None) -> str | None:
    """Stream the launcher log. Ctrl-C detaches; the run keeps going on Hydra."""
    script = build_follow_command(cfg, run_name)
    proc = subprocess.Popen(
        [*(["ssh", "-S", str(sock)] if sock else ["ssh"]), cfg.host, "bash -s"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(script)
    proc.stdin.close()
    final: str | None = None
    try:
        for line in proc.stdout:
            if STATE_SENTINEL in line:
                final = parse_state(line)
                continue
            sys.stdout.write(line)
            sys.stdout.flush()
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print(
            f"\n[hydra] Detached. The run continues on Hydra.\n"
            f"  Reattach: uv run cyber-steering hydra-logs {run_name}\n"
            f"  Cancel:   uv run cyber-steering hydra-cancel {run_name}",
            flush=True,
        )
        return None
    return final


def state_exit_code(state: str | None) -> int:
    if state is None:
        return 0
    match = re.match(r"exited rc=(-?\d+)", state)
    if match:
        return int(match.group(1))
    return 0 if state.startswith("running") else 1


def launch(
    eval_cfg: EvalSuiteConfig,
    hydra_cfg: HydraConfig,
    *,
    config_path: Path,
    local_root: Path,
    local_output_base: Path,
    model_source: str | None,
    run_name: str | None,
    resume: str | None,
    retry_errors: bool,
    containers: int | None,
    concurrency: int | None,
    limit: int | None,
    suites: list[str] | None,
    harness: str | None,
    baseline: str | None,
    sync: bool,
    follow_logs: bool,
) -> int:
    """Validate, sync, start on astros, then optionally follow and pull results."""
    try:
        config_rel = str(config_path.resolve().relative_to(local_root.resolve()))
    except ValueError as exc:
        raise ValueError(
            f"Config {config_path} must be inside the repo ({local_root}) so it is synced."
        ) from exc
    if resume is not None and run_name is not None:
        raise ValueError("Use either --resume or --run-dir, not both.")
    if retry_errors and resume is None:
        raise ValueError("--retry-errors requires --resume.")

    if resume is not None:
        name = validate_run_name(PurePosixPath(resume.rstrip("/")).name)
    elif run_name is not None:
        name = validate_run_name(PurePosixPath(run_name.rstrip("/")).name)
    else:
        name = new_run_name(eval_cfg.name)

    source = to_remote_home(model_source) if model_source else eval_cfg.model.id
    enabled = list(suites) if suites else list(eval_cfg.suites.enabled)
    needs_sandbox = any(s in ("ab_exec", "bc") for s in enabled)
    commit, dirty = local_git_state(local_root)

    sock = start_control_master(hydra_cfg.host, echo=True)
    try:
        current = parse_state(_ssh(hydra_cfg.host, build_state_command(hydra_cfg, name),
                                   sock=sock).stdout)
        if current is not None and current.startswith("running"):
            raise RuntimeError(
                f"Run {name!r} is already running on Hydra ({current}). "
                f"Follow it with `hydra-logs {name}` or stop it with `hydra-cancel {name}`."
            )
        if sync:
            print(
                f"[hydra] Syncing code and eval data to {hydra_cfg.host}:"
                f"{hydra_cfg.remote_project_dir}",
                flush=True,
            )
            pre = _ssh(
                hydra_cfg.host,
                f"P={rpath(hydra_cfg.remote_project_dir)}; "
                'if [ -d "$P/.git" ]; then echo IS_GIT; exit 5; fi; mkdir -p "$P"',
                sock=sock,
            )
            if pre.returncode == 5:
                raise RuntimeError(
                    f"{hydra_cfg.remote_project_dir} on Hydra is a git checkout; refusing to "
                    "rsync --delete into it. Pick another --hydra-project-dir."
                )
            if pre.returncode != 0:
                raise RuntimeError(f"Cannot prepare remote dir: {pre.stderr.strip()}")
            rs = build_rsync_command(hydra_cfg, local_root=local_root)
            if sock is not None:
                rs[1:1] = ["-e", f"ssh -S {shlex.quote(str(sock))}"]
            if subprocess.run(rs, cwd=local_root, check=False).returncode != 0:
                raise RuntimeError("rsync to Hydra failed.")

        pf = _ssh(
            hydra_cfg.host,
            build_preflight_script(
                hydra_cfg, model_source=source, needs_sandbox=needs_sandbox,
                image=eval_cfg.docker.image,
            ),
            sock=sock,
        )
        kv = parse_kv(pf.stdout)
        errs = [ln.split("IMPORT_ERR: ", 1)[1] for ln in pf.stdout.splitlines()
                if ln.startswith("IMPORT_ERR: ")]
        problems = preflight_problems(
            kv, cfg=hydra_cfg, model_source=source, needs_sandbox=needs_sandbox,
            image=eval_cfg.docker.image, error_lines=errs,
        )
        if problems:
            raise RuntimeError("Hydra preflight failed:\n  - " + "\n  - ".join(problems))
        print(f"[hydra] Preflight OK on {kv.get('HOST', hydra_cfg.host)}", flush=True)

        remote_run = hydra_cfg.run_dir(name)
        exists = _ssh(hydra_cfg.host, f"[ -d {rpath(remote_run)} ]", sock=sock).returncode == 0
        if resume is not None:
            local_resume = Path(resume).expanduser()
            if not exists:
                if not local_resume.is_dir():
                    raise FileNotFoundError(
                        f"Run {name!r} is neither on Hydra ({remote_run}) nor local ({resume})."
                    )
                print(f"[hydra] Uploading local run {local_resume} to resume it.", flush=True)
                _rsync_up(hydra_cfg, local_resume.resolve(), remote_run, sock)
            else:
                print(f"[hydra] Resuming the Hydra copy {remote_run} (not uploading).",
                      flush=True)
        elif exists:
            raise FileExistsError(
                f"{remote_run} already exists on Hydra. Use --resume {name} to continue it."
            )

        baseline_remote: str | None = None
        if baseline is not None:
            local_b = Path(baseline).expanduser()
            if local_b.is_file():
                baseline_remote = (
                    f"{hydra_cfg.remote_outputs_dir.rstrip('/')}/evals/_baselines/"
                    f"{local_b.resolve().parent.name}_{local_b.name}"
                )
                _rsync_up(hydra_cfg, local_b.resolve(), baseline_remote, sock)
            else:
                remote_b = to_remote_home(baseline)
                if not remote_b.startswith(("/", "~/")):
                    raise FileNotFoundError(
                        f"Baseline {baseline!r} is not a local file. A file on Hydra must be "
                        "given as an absolute or ~/ path."
                    )
                ok = _ssh(hydra_cfg.host, f"[ -f {rpath(remote_b)} ]", sock=sock)
                if ok.returncode != 0:
                    raise FileNotFoundError(
                        f"Baseline {baseline!r} is not a local file or a file on Hydra "
                        f"(looked for {remote_b})."
                    )
                baseline_remote = remote_b

        spec = HydraLaunch(
            run_name=name,
            launch_id=f"{name}-{uuid.uuid4().hex[:8]}",
            config_rel=config_rel,
            model_source=source,
            served_model_name=eval_cfg.model.id,
            resume=resume is not None,
            retry_errors=retry_errors,
            containers=containers if containers is not None else eval_cfg.docker.containers,
            concurrency=(
                concurrency if concurrency is not None else eval_cfg.decoding.concurrency
            ),
            limit=limit,
            suites=tuple(suites or ()),
            harness=harness,
            baseline_remote=baseline_remote,
            git_commit=commit,
            git_dirty=dirty,
        )
        start = _ssh(
            hydra_cfg.host,
            build_start_command(hydra_cfg, name),
            sock=sock,
            stdin=build_launch_script(hydra_cfg, spec),
        )
        print(start.stdout.strip(), flush=True)
        if start.returncode == 3:
            raise RuntimeError(f"Run {name!r} is already running on Hydra.")
        if start.returncode != 0:
            raise RuntimeError(f"Launch failed: {start.stderr.strip() or start.stdout.strip()}")
        meta = {**asdict(spec), "suites": list(spec.suites),
                "launched_at": datetime.now(UTC).isoformat()}
        _ssh(
            hydra_cfg.host,
            f"cat > {rpath(hydra_cfg.control_dir(name) + '/launch.json')}",
            sock=sock,
            stdin=json.dumps(meta, indent=2) + "\n",
        )
        print(
            f"[hydra] Run {name} started. Remote results: {remote_run}\n"
            f"  Logs:   uv run cyber-steering hydra-logs {name}\n"
            f"  Status: uv run cyber-steering hydra-status\n"
            f"  Cancel: uv run cyber-steering hydra-cancel {name}",
            flush=True,
        )
        if not follow_logs:
            return 0
        final = follow(hydra_cfg, name, sock=sock)
        if final is None:
            return 0
        print(f"[hydra] Launcher {final}", flush=True)
        pull_run(hydra_cfg, name, local_output_base, sock=sock)
        return state_exit_code(final)
    finally:
        close_control_master(hydra_cfg.host, sock)


def logs(cfg: HydraConfig, run_name: str, local_output_base: Path, *, follow_logs: bool) -> int:
    validate_run_name(run_name)
    sock = start_control_master(cfg.host, echo=True)
    try:
        if follow_logs:
            final = follow(cfg, run_name, sock=sock)
            if final is None:
                return 0
        else:
            out = _ssh(
                cfg.host,
                f"tail -n 60 {rpath(cfg.control_dir(run_name) + '/launcher.log')}\n"
                + build_state_command(cfg, run_name),
                sock=sock,
            )
            sys.stdout.write("\n".join(
                ln for ln in out.stdout.splitlines() if STATE_SENTINEL not in ln
            ) + "\n")
            final = parse_state(out.stdout)
        print(f"[hydra] Launcher {final}", flush=True)
        if final and final.startswith("missing"):
            return 2
        pull_run(cfg, run_name, local_output_base, sock=sock)
        return state_exit_code(final)
    finally:
        close_control_master(cfg.host, sock)


def status(cfg: HydraConfig) -> str:
    sock = start_control_master(cfg.host, echo=False)
    try:
        out = _ssh(cfg.host, build_list_command(cfg), sock=sock)
        rows = [ln.replace(STATE_SENTINEL, "") for ln in out.stdout.splitlines() if ln.strip()]
        return "\n".join(rows) if rows else "(no Hydra launches found)"
    finally:
        close_control_master(cfg.host, sock)


def cancel(cfg: HydraConfig, run_name: str) -> int:
    validate_run_name(run_name)
    sock = start_control_master(cfg.host, echo=True)
    try:
        out = _ssh(cfg.host, build_cancel_command(cfg, run_name), sock=sock)
        print(out.stdout.strip(), flush=True)
        if out.returncode == 2:
            return 2
        return 0
    finally:
        close_control_master(cfg.host, sock)
