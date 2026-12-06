"""Interactive Brown Oscar CCV GPU serving + warm reuse + 5-min idle keep-alive.

Flow (single interactive SSH/Duo login, full terminal visibility, zero duplicate GPUs):
1. Pre-flight check: probe ``http://localhost:<local_port>/v1/models``.
   - If healthy and serving the requested ``model_id``, reuse it immediately (zero SSH/Duo).
   - If serving a different model or stale state exists, cleanly stop the old session first.
2. Open an SSH ControlMaster in the foreground so the user sees and approves the
   Oscar password / Brown Duo 2FA prompt directly.
3. Spawn a detached ``oscar_keeper`` process that owns the PTY ``interact`` + ``vllm serve``
   session, streams all output to ``log_path``, and opens ``-O forward`` once the GPU node
   is assigned.
4. Foreground tails ``log_path`` live with a cluster prefix until ``/v1/models`` is ready,
   then hands off to the Rich live dashboard (which also tails ``log_path``).
5. On eval exit, if ``idle_shutdown_s > 0`` (default 300s), clear ``active_eval_pid`` and
   stamp ``last_active_ts`` so the keeper keeps vLLM warm for 5 minutes before releasing
   the GPU cleanly.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from cyber_steering.eval_config import OscarConfig
from cyber_steering.evaluations.materialize import materialize_prelude
from cyber_steering.oscar import (
    NODE_SENTINEL_PREFIX as NODE_SENTINEL_PREFIX,
)
from cyber_steering.oscar import (
    build_interact_command as build_interact_command,
)
from cyber_steering.oscar import (
    build_remote_command_script,
    close_control_master,
    parse_exit_code,
    start_control_master,
    strip_ansi,
    submit_sbatch_on_oscar,
)
from cyber_steering.oscar import (
    parse_compute_node as parse_compute_node,
)

VLLM_EXIT_SENTINEL_PREFIX = "__CYBER_STEERING_VLLM_EXIT__="
REMOTE_PORT_SENTINEL_PREFIX = "__CYBER_STEERING_REMOTE_PORT__="
_REMOTE_PORT_ATTEMPTS = 50
DEFAULT_STATE_PATH = Path.home() / ".cache" / "cyber-steering" / "oscar_session.json"
DEFAULT_SESSIONS_DIR = Path.home() / ".cache" / "cyber-steering" / "oscar_sessions"
_strip_ansi = strip_ansi


def _remote_port_probe_py(start_port: int) -> str:
    """Python that prints the first free ``0.0.0.0`` port at or above ``start_port``."""
    start = int(start_port)
    return "\n".join(
        [
            "import socket, sys",
            f"start = {start}",
            f"attempts = {_REMOTE_PORT_ATTEMPTS}",
            "for port in range(start, start + attempts):",
            "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
            "    try:",
            '        s.bind(("0.0.0.0", port))',
            "    except OSError:",
            "        s.close()",
            "        continue",
            "    s.close()",
            "    print(port)",
            "    sys.exit(0)",
            "sys.exit(1)",
        ]
    )


def build_vllm_command(
    model_id: str,
    cfg: OscarConfig,
    *,
    materialize_shell: str | None = None,
) -> str:
    """Build the shell snippet that picks a free port and runs ``vllm serve`` on the GPU node.

    ``cfg.remote_port`` is the first port to try. The snippet walks forward until a bind
    on ``0.0.0.0`` succeeds, prints that port, then starts vLLM on it.

    When ``materialize_shell`` is set, it runs first and must print the checkpoint
    directory. vLLM serves that directory under ``model_id``.
    """
    start = int(cfg.remote_port)
    last = start + _REMOTE_PORT_ATTEMPTS - 1
    extra = " ".join(shlex.quote(str(arg)) for arg in cfg.vllm_extra_args)
    extra_suffix = f" {extra}" if extra else ""
    probe = shlex.quote(_remote_port_probe_py(start))
    if materialize_shell:
        serve_target = '"$CS_WEIGHTS"'
        served_name = f" --served-model-name {shlex.quote(model_id)}"
    else:
        serve_target = shlex.quote(model_id)
        served_name = ""
    return (
        materialize_prelude(materialize_shell)
        + "{\n"
        f"CS_REMOTE_PORT=$(python3 -c {probe}) || true\n"
        'if [ -z "${CS_REMOTE_PORT}" ]; then\n'
        f'  echo "cyber-steering: no free port on this GPU node from {start} through {last}"\n'
        "  false\n"
        "else\n"
        f'  echo "{REMOTE_PORT_SENTINEL_PREFIX}${{CS_REMOTE_PORT}}"\n'
        f"  vllm serve {serve_target} --host 0.0.0.0 "
        f'--port "$CS_REMOTE_PORT"{served_name}{extra_suffix}\n'
        "fi\n"
        "}"
    )


def build_compute_node_script(
    model_id: str,
    cfg: OscarConfig,
    *,
    materialize_shell: str | None = None,
) -> str:
    """Build the shell commands sent once the interactive GPU compute node shell starts."""
    return build_remote_command_script(
        build_vllm_command(model_id, cfg, materialize_shell=materialize_shell),
        cfg,
        exit_sentinel=VLLM_EXIT_SENTINEL_PREFIX,
    )


def build_sbatch_vllm_command(
    model_id: str,
    cfg: OscarConfig,
    *,
    materialize_shell: str | None = None,
) -> str:
    """Build the compute-node command body executed inside an Oscar ``sbatch`` vLLM job."""
    vllm_cmd = build_vllm_command(model_id, cfg, materialize_shell=materialize_shell)
    return (
        f'echo "{NODE_SENTINEL_PREFIX}$(hostname -f)"\n'
        "set +e\n"
        f"{vllm_cmd}\n"
        f'rc=$?; echo "{VLLM_EXIT_SENTINEL_PREFIX}$rc"; exit "$rc"'
    )


def parse_vllm_exit_code(text: str) -> int | None:
    """Extract the exit code printed when ``vllm serve`` exits on the compute node."""
    return parse_exit_code(text, prefix=VLLM_EXIT_SENTINEL_PREFIX)


def parse_remote_port(text: str) -> int | None:
    """Extract the GPU-node port chosen for ``vllm serve``.

    Ignores the unexpanded shell line (``${CS_REMOTE_PORT}``) that an interactive
    PTY may replay before the probe runs.
    """
    cleaned = strip_ansi(text)
    for line in cleaned.splitlines():
        if REMOTE_PORT_SENTINEL_PREFIX not in line:
            continue
        tail = line.split(REMOTE_PORT_SENTINEL_PREFIX, 1)[1].strip().split()
        if not tail:
            continue
        token = tail[0]
        if token.isdigit():
            return int(token)
    return None


def load_session_state(path: Path | None = None) -> dict[str, Any] | None:
    target = path or DEFAULT_STATE_PATH
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def save_session_state(path: Path | None, state: dict[str, Any]) -> None:
    target = path or DEFAULT_STATE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)


def _get_served_models(base_url: str, timeout_s: float = 3.0) -> list[str]:
    """Query OpenAI-compatible ``/v1/models`` and return the list of served model IDs."""
    url = f"{base_url.rstrip('/')}/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if int(getattr(resp, "status", 0)) != 200:
                return []
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            return [str(item["id"]) for item in payload.get("data", []) if "id" in item]
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return []


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _extract_alive_eval_pids(state: dict[str, Any]) -> list[int]:
    """Return deduplicated live eval PIDs tracked in a session state dict."""
    raw: list[int] = []
    pids_val = state.get("active_eval_pids")
    if isinstance(pids_val, list):
        for p in pids_val:
            if isinstance(p, int) and p > 0:
                raw.append(p)
    legacy = state.get("active_eval_pid")
    if isinstance(legacy, int) and legacy > 0:
        raw.append(legacy)
    seen: set[int] = set()
    alive: list[int] = []
    for p in raw:
        if p not in seen and _pid_alive(p):
            seen.add(p)
            alive.append(p)
    return alive


def _attach_eval_pid(state: dict[str, Any], pid: int) -> list[int]:
    """Add ``pid`` to ``state['active_eval_pids']`` (pruning dead PIDs)."""
    alive = _extract_alive_eval_pids(state)
    if pid not in alive:
        alive.append(pid)
    state["active_eval_pids"] = alive
    state["active_eval_pid"] = alive[-1]
    return alive


def _detach_eval_pid(state: dict[str, Any], pid: int) -> list[int]:
    """Remove ``pid`` from ``state['active_eval_pids']`` and return remaining live PIDs."""
    remaining = [p for p in _extract_alive_eval_pids(state) if p != pid]
    state["active_eval_pids"] = remaining
    state["active_eval_pid"] = remaining[-1] if remaining else None
    return remaining


@contextlib.contextmanager
def _sessions_lock(sessions_dir: Path) -> Iterator[None]:
    """Exclusive file lock serializing multi-terminal port allocation and state updates."""
    sessions_dir.mkdir(parents=True, exist_ok=True)
    lock_path = sessions_dir / ".lock"
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _is_port_bindable(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _find_free_local_port(start_port: int, reserved_ports: set[int]) -> int:
    """Find the lowest free loopback port >= ``start_port`` not in ``reserved_ports``."""
    upper = min(start_port + 200, 65535)
    for port in range(start_port, upper):
        if port in reserved_ports:
            continue
        if _is_port_bindable(port):
            return port
    raise RuntimeError(
        f"No free local port available in range {start_port}..{upper - 1} for Oscar vLLM bridge."
    )


def stop_all_oscar_sessions(
    sessions_dir: Path | None = None,
    *,
    port: int | None = None,
    host: str | None = None,
) -> list[int]:
    """Stop tracked Oscar vLLM sessions (all sessions, or one specific ``--port``).

    Returns the list of local ports whose sessions were stopped.
    """
    target_dir = sessions_dir or DEFAULT_SESSIONS_DIR
    stopped_ports: list[int] = []

    if port is not None:
        sf = target_dir / f"{port}.json"
        state = load_session_state(sf)
        selected = host is None or (state and state.get("host", "oscar") == host)
        if selected and stop_oscar_session(sf):
            stopped_ports.append(port)
        return stopped_ports

    if target_dir.exists():
        for sf in sorted(target_dir.glob("*.json")):
            st = load_session_state(sf)
            if host is not None and (not st or st.get("host", "oscar") != host):
                continue
            st_port = int(st.get("local_port", 0)) if st else 0
            if not st_port and sf.stem.isdigit():
                st_port = int(sf.stem)
            if stop_oscar_session(sf):
                stopped_ports.append(st_port)

    # Also clean up any legacy single-session state file when stopping all
    if sessions_dir is None and DEFAULT_STATE_PATH.exists() and host in (None, "oscar"):
        st = load_session_state(DEFAULT_STATE_PATH)
        legacy_port = int(st.get("local_port", 8000)) if st else 8000
        if stop_oscar_session(DEFAULT_STATE_PATH):
            stopped_ports.append(legacy_port)

    return stopped_ports


def stop_oscar_session(state_path: Path | None = None) -> bool:
    """Stop any running Oscar vLLM keeper, release the GPU, and clean up state/sockets."""
    target = state_path or DEFAULT_STATE_PATH
    state = load_session_state(target)
    if not state:
        return False

    keeper_pid = state.get("keeper_pid")
    if _pid_alive(keeper_pid):
        try:
            os.kill(int(keeper_pid), signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 6.0
        while _pid_alive(keeper_pid) and time.monotonic() < deadline:
            time.sleep(0.15)

    # Fallback direct cleanup if keeper was already dead or didn't finish removing state
    if target.exists():
        sock_path = state.get("sock_path")
        host = state.get("host", "oscar")
        tunnel_spec = state.get("tunnel_spec")
        slurm_job_id = state.get("slurm_job_id")
        ssh_ctl = ["ssh", "-S", str(sock_path)] if sock_path else ["ssh"]
        if slurm_job_id:
            subprocess.run(
                [*ssh_ctl, host, f"scancel {shlex.quote(str(slurm_job_id))}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if tunnel_spec:
            subprocess.run(
                [*ssh_ctl, "-O", "cancel", "-L", str(tunnel_spec), host],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if sock_path:
            close_control_master(host, Path(str(sock_path)), _run=subprocess.run)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
    return True


def _tail_file(path: Path | None, n: int) -> list[str]:
    if path is None or not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            return [line.rstrip("\n") for line in deque(fh, maxlen=n)]
    except OSError:
        return []


class OscarVLLMSession:
    """Context manager for warm-reusable, parallel-safe Oscar vLLM sessions."""

    def __init__(
        self,
        config: OscarConfig,
        *,
        model_id: str,
        log_path: Path | None = None,
        state_path: Path | None = None,
        sessions_dir: Path | None = None,
        echo_startup: bool = True,
        before_start: Callable[[Path | None], None] | None = None,
        materialize_shell: str | None = None,
    ) -> None:
        self.config = config
        self.model_id = model_id
        self.materialize_shell = materialize_shell
        self.local_port: int = config.local_port
        self._explicit_state_path = state_path is not None
        if state_path is not None:
            self.sessions_dir: Path | None = None
            self.state_path = state_path
        else:
            self.sessions_dir = sessions_dir or DEFAULT_SESSIONS_DIR
            self.state_path = self.sessions_dir / f"{self.local_port}.json"
        self.log_path = log_path or (self.state_path.parent / f"oscar_vllm_{self.local_port}.log")
        self.echo_startup = echo_startup
        self._echo_live = echo_startup
        self.before_start = before_start
        self.compute_node: str | None = None
        self.reused: bool = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}/v1"

    def recent_logs(self, n: int = 6) -> list[str]:
        return _tail_file(self.log_path, n)

    def set_echo_live(self, enabled: bool) -> None:
        self._echo_live = enabled

    def _try_reuse_warm_or_reserve(self) -> bool:
        if self._explicit_state_path:
            served = _get_served_models(self.base_url)
            state = load_session_state(self.state_path)

            if self.model_id in served and state and state.get("host", "oscar") == self.config.host:
                self.reused = True
                if state:
                    self.compute_node = state.get("compute_node")
                    if state.get("log_path"):
                        self.log_path = Path(str(state["log_path"]))
                    _attach_eval_pid(state, os.getpid())
                    state["last_active_ts"] = time.time()
                    state["idle_shutdown_s"] = max(
                        int(state.get("idle_shutdown_s", 0)),
                        self.config.idle_shutdown_s,
                    )
                    save_session_state(self.state_path, state)
                if self.echo_startup:
                    node_str = f", node={self.compute_node}" if self.compute_node else ""
                    print(
                        f"[{self.config.cluster}] Reusing warm vLLM server at {self.base_url} "
                        f"(model={self.model_id}{node_str})",
                        flush=True,
                    )
                return True

            if served or state is not None:
                if self.echo_startup:
                    reason = (
                        f"model mismatch ({served[0]} != {self.model_id})"
                        if served
                        else "stale session state"
                    )
                    print(
                        f"[{self.config.cluster}] Stopping previous session ({reason})...",
                        flush=True,
                    )
                stop_oscar_session(self.state_path)
            return False

        assert self.sessions_dir is not None
        with _sessions_lock(self.sessions_dir):
            reserved_ports: set[int] = set()
            for sf in sorted(self.sessions_dir.glob("*.json")):
                st = load_session_state(sf)
                if not st:
                    sf.unlink(missing_ok=True)
                    continue
                st_port = int(st.get("local_port", 0))
                if not st_port and sf.stem.isdigit():
                    st_port = int(sf.stem)
                st_url = f"http://127.0.0.1:{st_port}/v1" if st_port > 0 else ""
                keeper_alive = _pid_alive(st.get("keeper_pid"))
                alive_evals = _extract_alive_eval_pids(st)
                served = _get_served_models(st_url) if st_url else []

                if self.model_id in served and st.get("host", "oscar") == self.config.host:
                    self.reused = True
                    self.local_port = st_port
                    self.state_path = sf
                    self.compute_node = st.get("compute_node")
                    if st.get("log_path"):
                        self.log_path = Path(str(st["log_path"]))
                    _attach_eval_pid(st, os.getpid())
                    st["last_active_ts"] = time.time()
                    st["idle_shutdown_s"] = max(
                        int(st.get("idle_shutdown_s", 0)),
                        self.config.idle_shutdown_s,
                    )
                    save_session_state(sf, st)
                    if self.echo_startup:
                        node_str = f", node={self.compute_node}" if self.compute_node else ""
                        print(
                            f"[{self.config.cluster}] Reusing warm vLLM server at {self.base_url} "
                            f"(model={self.model_id}{node_str})",
                            flush=True,
                        )
                    return True

                if not keeper_alive and not alive_evals and not served:
                    stop_oscar_session(sf)
                    continue

                if st_port > 0:
                    reserved_ports.add(st_port)

            # Fallback: reuse an already-running (untracked or legacy) server on config.local_port
            if self.config.cluster == "oscar" and self.config.local_port not in reserved_ports:
                direct_url = f"http://127.0.0.1:{self.config.local_port}/v1"
                if self.model_id in _get_served_models(direct_url):
                    self.reused = True
                    self.local_port = self.config.local_port
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] Reusing warm vLLM server at {self.base_url} "
                            f"(model={self.model_id})",
                            flush=True,
                        )
                    return True

            chosen_port = _find_free_local_port(self.config.local_port, reserved_ports)
            self.local_port = chosen_port
            self.state_path = self.sessions_dir / f"{chosen_port}.json"
            reservation: dict[str, Any] = {
                "mode": self.config.mode,
                "host": self.config.host,
                "model_id": self.model_id,
                "local_port": self.local_port,
                "remote_port": self.config.remote_port,
                "keeper_pid": None,
                "active_eval_pid": os.getpid(),
                "active_eval_pids": [os.getpid()],
                "last_active_ts": time.time(),
                "idle_shutdown_s": self.config.idle_shutdown_s,
            }
            save_session_state(self.state_path, reservation)
        return False

    def _start_control_master(self) -> Path | None:
        return start_control_master(
            self.config.host,
            cluster=self.config.cluster,
            echo=self.echo_startup,
            _run=subprocess.run,
        )

    def start(self) -> OscarVLLMSession:
        if self._try_reuse_warm_or_reserve():
            return self

        try:
            sock_path = self._start_control_master()
        except BaseException:
            if not self._explicit_state_path:
                self.state_path.unlink(missing_ok=True)
            raise
        if self.before_start is not None:
            try:
                self.before_start(sock_path)
            except BaseException:
                close_control_master(self.config.host, sock_path)
                if not self._explicit_state_path:
                    self.state_path.unlink(missing_ok=True)
                raise
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Start fresh log for the new server
        self.log_path.write_text("", encoding="utf-8")

        interact_cmd: str | None = None
        compute_script: str | None = None
        slurm_job_id: str | None = None
        remote_log_path: str | None = None

        if self.config.mode == "sbatch":
            remote_cmd = build_sbatch_vllm_command(
                self.model_id,
                self.config,
                materialize_shell=self.materialize_shell,
            )
            job_name = f"vllm-{self.model_id.split('/')[-1]}"
            try:
                entry = submit_sbatch_on_oscar(
                    self.config,
                    remote_cmd,
                    job_name=job_name,
                    sync=False,
                    sock_path=sock_path,
                    echo=self.echo_startup,
                )
            except BaseException:
                close_control_master(self.config.host, sock_path)
                if not self._explicit_state_path:
                    self.state_path.unlink(missing_ok=True)
                raise
            slurm_job_id = str(entry["job_id"])
            remote_log_path = str(entry["log_path"])
        else:
            interact_cmd = build_interact_command(self.config)
            compute_script = build_compute_node_script(
                self.model_id,
                self.config,
                materialize_shell=self.materialize_shell,
            )
            if self.echo_startup:
                print(f"[{self.config.cluster}] Requesting GPU via: {interact_cmd}", flush=True)

        initial_state: dict[str, Any] = {
            "mode": self.config.mode,
            "host": self.config.host,
            "model_id": self.model_id,
            "local_port": self.local_port,
            "remote_port": self.config.remote_port,
            "compute_node": None,
            "sock_path": str(sock_path) if sock_path is not None else None,
            "tunnel_spec": None,
            "log_path": str(self.log_path),
            "interact_cmd": interact_cmd,
            "compute_script": compute_script,
            "slurm_job_id": slurm_job_id,
            "remote_log_path": remote_log_path,
            "keeper_pid": None,
            "idle_shutdown_s": self.config.idle_shutdown_s,
            "active_eval_pid": os.getpid(),
            "active_eval_pids": [os.getpid()],
            "last_active_ts": time.time(),
        }
        save_session_state(self.state_path, initial_state)

        keeper = subprocess.Popen(
            [sys.executable, "-m", "cyber_steering.evaluations.oscar_keeper", str(self.state_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.config.startup_timeout_s
        node_deadline_reset = False
        app_started_at: float | None = None
        warned_post_startup = False
        log_offset = 0
        try:
            while True:
                if self.log_path.exists():
                    with self.log_path.open("r", encoding="utf-8", errors="replace") as fh:
                        fh.seek(log_offset)
                        new_text = fh.read()
                        log_offset = fh.tell()
                    if new_text and self._echo_live:
                        for line in new_text.splitlines():
                            print(f"[{self.config.cluster}] {line}", flush=True)
                    if "Application startup complete." in new_text and app_started_at is None:
                        app_started_at = time.monotonic()
                    vllm_rc = parse_vllm_exit_code(new_text)
                    if vllm_rc is not None:
                        if self.echo_startup:
                            print(
                                f"[{self.config.cluster}] vLLM exited unexpectedly "
                                f"(exit code {vllm_rc}) — "
                                "automatically closing GPU session and SSH tunnel.",
                                flush=True,
                            )
                        raise RuntimeError(
                            f"{self.config.cluster.capitalize()} vLLM exited with code {vllm_rc} "
                            "before becoming ready (GPU session was automatically closed). "
                            f"See the [{self.config.cluster}] traceback above."
                        )

                cur_state = load_session_state(self.state_path)
                if cur_state and cur_state.get("compute_node"):
                    self.compute_node = str(cur_state["compute_node"])
                    if not node_deadline_reset:
                        # Give vLLM the full startup_timeout_s after SLURM assigns the GPU.
                        deadline = time.monotonic() + self.config.startup_timeout_s
                        node_deadline_reset = True

                served = _get_served_models(self.base_url)
                if served:
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] vLLM is ready at {self.base_url} "
                            f"(node={self.compute_node}, models={served})",
                            flush=True,
                        )
                    return self

                if (
                    app_started_at is not None
                    and not warned_post_startup
                    and (time.monotonic() - app_started_at) > 15.0
                ):
                    warned_post_startup = True
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] vLLM started on {self.compute_node}, but "
                            f"{self.base_url}/models is not responding yet (check SSH tunnel).",
                            flush=True,
                        )

                if keeper.poll() is not None:
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] SSH/keeper session ended unexpectedly — "
                            "automatically cleaning up.",
                            flush=True,
                        )
                    raise RuntimeError(
                        f"{self.config.cluster.capitalize()} session closed before vLLM "
                        "became healthy "
                        "(GPU session was automatically cleaned up). "
                        f"Recent output: {self.recent_logs(10)}"
                    )
                enforce_deadline = (
                    self.config.mode != "sbatch" or node_deadline_reset
                )
                if enforce_deadline and time.monotonic() > deadline:
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] Startup timed out after "
                            f"{self.config.startup_timeout_s}s "
                            "— automatically closing GPU session and SSH tunnel.",
                            flush=True,
                        )
                    raise TimeoutError(
                        f"Timed out after {self.config.startup_timeout_s}s waiting for "
                        f"{self.config.cluster.capitalize()} vLLM at {self.base_url}/models — "
                        "GPU session was automatically "
                        "closed."
                    )
                time.sleep(0.5)
        except Exception:
            stop_oscar_session(self.state_path)
            raise

    def stop(self) -> None:
        lock_cm = (
            _sessions_lock(self.sessions_dir)
            if self.sessions_dir is not None
            else contextlib.nullcontext()
        )
        should_stop_now = False
        with lock_cm:
            state = load_session_state(self.state_path)
            if state:
                remaining = _detach_eval_pid(state, os.getpid())
                if remaining:
                    save_session_state(self.state_path, state)
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] Leaving vLLM at {self.base_url} running "
                            f"({len(remaining)} other active eval session(s)).",
                            flush=True,
                        )
                    return
                if self.config.idle_shutdown_s <= 0:
                    should_stop_now = True
                else:
                    state["last_active_ts"] = time.time()
                    state["idle_shutdown_s"] = self.config.idle_shutdown_s
                    save_session_state(self.state_path, state)
                    if self.echo_startup:
                        print(
                            f"[{self.config.cluster}] Keeping vLLM at {self.base_url} warm for "
                            f"{self.config.idle_shutdown_s}s "
                            "(run 'cyber-steering eval-cluster-stop' to release GPU now).",
                            flush=True,
                        )
            elif self.config.idle_shutdown_s <= 0:
                should_stop_now = True

        if should_stop_now:
            stop_oscar_session(self.state_path)

    def __enter__(self) -> OscarVLLMSession:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


LogTailProvider = Callable[[int], list[str]]
