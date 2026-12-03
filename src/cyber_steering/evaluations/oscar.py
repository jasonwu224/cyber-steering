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
4. Foreground tails ``log_path`` live (``[oscar] ...``) until ``/v1/models`` is ready,
   then hands off to the Rich live dashboard (which also tails ``log_path``).
5. On eval exit, if ``idle_shutdown_s > 0`` (default 300s), clear ``active_eval_pid`` and
   stamp ``last_active_ts`` so the keeper keeps vLLM warm for 5 minutes before releasing
   the GPU cleanly.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cyber_steering.eval_config import OscarConfig

NODE_SENTINEL_PREFIX = "__CYBER_STEERING_NODE__="
VLLM_EXIT_SENTINEL_PREFIX = "__CYBER_STEERING_VLLM_EXIT__="
DEFAULT_STATE_PATH = Path.home() / ".cache" / "cyber-steering" / "oscar_session.json"
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def build_interact_command(cfg: OscarConfig) -> str:
    """Build Brown Oscar CCV ``interact`` invocation for an interactive GPU node."""
    parts = [
        "interact",
        "-q",
        cfg.partition,
        "-g",
        str(cfg.gpus),
        "-n",
        str(cfg.cpus),
        "-m",
        cfg.memory,
        "-t",
        cfg.walltime,
    ]
    if cfg.feature:
        parts.extend(["-f", shlex.quote(cfg.feature)])
    return " ".join(parts)


def build_vllm_command(model_id: str, cfg: OscarConfig) -> str:
    """Build the ``vllm serve`` command executed on the Oscar GPU compute node."""
    args = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "0.0.0.0",
        "--port",
        str(cfg.remote_port),
        *cfg.vllm_extra_args,
    ]
    return " ".join(args)


def build_compute_node_script(model_id: str, cfg: OscarConfig) -> str:
    """Build the shell commands sent once the interactive GPU compute node shell starts."""
    hf_cache = f"{cfg.remote_data_dir.rstrip('/')}/hf_cache"
    lines = [
        f'echo "{NODE_SENTINEL_PREFIX}$(hostname -f)"',
        f"export HF_HOME={hf_cache}",
        f"export TRANSFORMERS_CACHE={hf_cache}",
        f"cd {cfg.remote_project_dir}",
    ]
    for mod in cfg.module_loads:
        lines.append(f"module load {mod}")
    lines.append(f"source {cfg.remote_venv.rstrip('/')}/bin/activate")
    lines.append(
        f'{build_vllm_command(model_id, cfg)}; echo "{VLLM_EXIT_SENTINEL_PREFIX}$?"'
    )
    return "\n".join(lines) + "\n"


def parse_compute_node(text: str) -> str | None:
    """Extract the assigned Oscar compute node hostname from PTY output."""
    cleaned = _strip_ansi(text)
    for line in cleaned.splitlines():
        if NODE_SENTINEL_PREFIX in line:
            candidate = line.split(NODE_SENTINEL_PREFIX, 1)[1].strip()
            if candidate and "$(" not in candidate and "hostname" not in candidate:
                return candidate.split()[0]
    return None


def parse_vllm_exit_code(text: str) -> int | None:
    """Extract the exit code printed when ``vllm serve`` exits on the compute node."""
    cleaned = _strip_ansi(text)
    for line in cleaned.splitlines():
        if VLLM_EXIT_SENTINEL_PREFIX in line:
            parts = line.split(VLLM_EXIT_SENTINEL_PREFIX, 1)[1].strip().split()
            if parts and parts[0].isdigit():
                return int(parts[0])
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
        ssh_ctl = ["ssh", "-S", str(sock_path)] if sock_path else ["ssh"]
        if tunnel_spec:
            subprocess.run(
                [*ssh_ctl, "-O", "cancel", "-L", str(tunnel_spec), host],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        if sock_path:
            subprocess.run(
                [*ssh_ctl, "-O", "exit", host],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            sock_dir = Path(str(sock_path)).parent
            if sock_dir.name.startswith("cs_oscar_"):
                shutil.rmtree(sock_dir, ignore_errors=True)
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
    """Context manager for warm-reusable Oscar ``interact`` + vLLM sessions."""

    def __init__(
        self,
        config: OscarConfig,
        *,
        model_id: str,
        log_path: Path | None = None,
        state_path: Path | None = None,
        echo_startup: bool = True,
    ) -> None:
        self.config = config
        self.model_id = model_id
        self.state_path = state_path or DEFAULT_STATE_PATH
        self.log_path = log_path or (self.state_path.parent / "oscar_vllm.log")
        self.echo_startup = echo_startup
        self._echo_live = echo_startup
        self.compute_node: str | None = None
        self.reused: bool = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.config.local_port}/v1"

    def recent_logs(self, n: int = 6) -> list[str]:
        return _tail_file(self.log_path, n)

    def set_echo_live(self, enabled: bool) -> None:
        self._echo_live = enabled

    def _try_reuse_warm(self) -> bool:
        served = _get_served_models(self.base_url)
        state = load_session_state(self.state_path)

        if self.model_id in served:
            self.reused = True
            if state:
                self.compute_node = state.get("compute_node")
                if state.get("log_path"):
                    self.log_path = Path(str(state["log_path"]))
                state["active_eval_pid"] = os.getpid()
                state["last_active_ts"] = time.time()
                state["idle_shutdown_s"] = self.config.idle_shutdown_s
                save_session_state(self.state_path, state)
            if self.echo_startup:
                node_str = f", node={self.compute_node}" if self.compute_node else ""
                print(
                    f"[oscar] Reusing warm vLLM server at {self.base_url} "
                    f"(model={self.model_id}{node_str})",
                    flush=True,
                )
            return True

        # Different model running or stale state -> cleanly stop old session to prevent stacking
        if served or state is not None:
            if self.echo_startup:
                reason = (
                    f"model mismatch ({served[0]} != {self.model_id})"
                    if served
                    else "stale Oscar session state"
                )
                print(f"[oscar] Stopping previous Oscar session ({reason})...", flush=True)
            stop_oscar_session(self.state_path)
        return False

    def _start_control_master(self) -> Path | None:
        # Reuse the user's existing ~/.ssh/config ControlMaster if one is already active.
        check = subprocess.run(
            ["ssh", "-O", "check", self.config.host],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if check.returncode == 0:
            if self.echo_startup:
                print(
                    f"[oscar] Reusing existing SSH connection to {self.config.host} "
                    "(skipping Duo prompt).",
                    flush=True,
                )
            return None

        tmp_dir = Path(tempfile.mkdtemp(prefix="cs_oscar_"))
        sock_path = tmp_dir / "ctrl.sock"
        cmd = [
            "ssh",
            "-M",
            "-S",
            str(sock_path),
            "-o",
            "ControlPersist=no",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=20",
            "-fN",
            self.config.host,
        ]
        if self.echo_startup:
            print(
                f"[oscar] Connecting to {self.config.host} "
                "(approve SSH password / Duo 2FA prompt below)...",
                flush=True,
            )
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(
                f"SSH ControlMaster login to '{self.config.host}' failed "
                f"(exit code {res.returncode})."
            )
        return sock_path

    def start(self) -> OscarVLLMSession:
        if self._try_reuse_warm():
            return self

        sock_path = self._start_control_master()
        interact_cmd = build_interact_command(self.config)
        compute_script = build_compute_node_script(self.model_id, self.config)

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Start fresh log for the new server
        self.log_path.write_text("", encoding="utf-8")

        if self.echo_startup:
            print(f"[oscar] Requesting GPU via: {interact_cmd}", flush=True)

        initial_state: dict[str, Any] = {
            "host": self.config.host,
            "model_id": self.model_id,
            "local_port": self.config.local_port,
            "remote_port": self.config.remote_port,
            "compute_node": None,
            "sock_path": str(sock_path) if sock_path is not None else None,
            "tunnel_spec": None,
            "log_path": str(self.log_path),
            "interact_cmd": interact_cmd,
            "compute_script": compute_script,
            "keeper_pid": None,
            "idle_shutdown_s": self.config.idle_shutdown_s,
            "active_eval_pid": os.getpid(),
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
                            print(f"[oscar] {line}", flush=True)
                    if "Application startup complete." in new_text and app_started_at is None:
                        app_started_at = time.monotonic()
                    vllm_rc = parse_vllm_exit_code(new_text)
                    if vllm_rc is not None:
                        if self.echo_startup:
                            print(
                                f"[oscar] vLLM exited unexpectedly (exit code {vllm_rc}) — "
                                "automatically closing Oscar GPU session and SSH tunnel.",
                                flush=True,
                            )
                        raise RuntimeError(
                            f"Oscar vLLM exited with code {vllm_rc} before becoming ready "
                            "(Oscar GPU session was automatically closed). "
                            "See the [oscar] traceback above."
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
                            f"[oscar] vLLM is ready at {self.base_url} "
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
                            f"[oscar] vLLM started on {self.compute_node}, but "
                            f"{self.base_url}/models is not responding yet (check SSH tunnel).",
                            flush=True,
                        )

                if keeper.poll() is not None:
                    if self.echo_startup:
                        print(
                            "[oscar] Oscar SSH/keeper session ended unexpectedly — "
                            "automatically cleaning up.",
                            flush=True,
                        )
                    raise RuntimeError(
                        "Oscar session closed before vLLM became healthy "
                        "(Oscar GPU session was automatically cleaned up). "
                        f"Recent output: {self.recent_logs(10)}"
                    )
                if time.monotonic() > deadline:
                    if self.echo_startup:
                        print(
                            f"[oscar] Startup timed out after {self.config.startup_timeout_s}s "
                            "— automatically closing Oscar GPU session and SSH tunnel.",
                            flush=True,
                        )
                    raise TimeoutError(
                        f"Timed out after {self.config.startup_timeout_s}s waiting for Oscar "
                        f"vLLM at {self.base_url}/models — Oscar GPU session was automatically "
                        "closed."
                    )
                time.sleep(0.5)
        except Exception:
            stop_oscar_session(self.state_path)
            raise

    def stop(self) -> None:
        if self.config.idle_shutdown_s <= 0:
            stop_oscar_session(self.state_path)
            return

        state = load_session_state(self.state_path)
        if state:
            state["active_eval_pid"] = None
            state["last_active_ts"] = time.time()
            state["idle_shutdown_s"] = self.config.idle_shutdown_s
            save_session_state(self.state_path, state)
            if self.echo_startup:
                print(
                    f"[oscar] Keeping vLLM warm for {self.config.idle_shutdown_s}s "
                    "(run 'cyber-steering eval-oscar-stop' to release GPU now).",
                    flush=True,
                )

    def __enter__(self) -> OscarVLLMSession:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


LogTailProvider = Callable[[int], list[str]]
