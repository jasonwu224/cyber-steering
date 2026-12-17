"""Detached local watchdog process that owns the Oscar ``interact`` + vLLM PTY.

Spawned by ``OscarVLLMSession`` with ``start_new_session=True`` so the Oscar GPU
session stays warm for ``idle_shutdown_s`` seconds (default 300s) after an eval
finishes, allowing back-to-back ``cyber-steering eval --oscar`` runs to reuse the
same server without re-authenticating or re-queuing.
"""

from __future__ import annotations

import base64
import os
import pty
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from cyber_steering.evaluations.oscar import (
    NODE_SENTINEL_PREFIX,
    VLLM_EXIT_SENTINEL_PREFIX,
    _strip_ansi,
    load_session_state,
    parse_compute_node,
    parse_remote_port,
    save_session_state,
)
from cyber_steering.oscar import TERMINAL_SLURM_STATES, get_oscar_job_state


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def should_shutdown_idle(
    *, state: dict[str, Any] | None, now: float | None = None
) -> bool:
    """Return True when no eval is active and the idle keep-alive window has elapsed."""
    if not state:
        return True
    pids = state.get("active_eval_pids")
    if isinstance(pids, list) and any(
        isinstance(p, int) and _pid_alive(p) for p in pids
    ):
        return False
    if _pid_alive(state.get("active_eval_pid")):
        return False
    idle_limit = int(state.get("idle_shutdown_s", 0))
    if idle_limit <= 0:
        return True
    last_active = float(state.get("last_active_ts", 0.0))
    current = time.time() if now is None else now
    return (current - last_active) >= idle_limit


def _build_remote_bridge_cmd(node: str, remote_port: int) -> str:
    """Build a self-contained Python stdio-to-TCP bridge for the Oscar login node.

    Works even when ``AllowTcpForwarding no`` is enforced on ``ssh.ccv.brown.edu``,
    because it tunnels bytes over a standard multiplexed SSH exec channel.
    """
    script = (
        "import os, select, socket\n"
        f"s = socket.create_connection(({node!r}, {int(remote_port)}), 10)\n"
        "s.settimeout(None)\n"
        "while True:\n"
        "    r, _, _ = select.select([0, s], [], [])\n"
        "    if 0 in r:\n"
        "        d = os.read(0, 65536)\n"
        "        if not d:\n"
        "            break\n"
        "        s.sendall(d)\n"
        "    if s in r:\n"
        "        d = s.recv(65536)\n"
        "        if not d:\n"
        "            break\n"
        "        os.write(1, d)\n"
    )
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    return f'python3 -u -c "import base64;exec(base64.b64decode({b64!r}))"'


class _LocalSSHStdioBridge:
    """Local TCP listener that forwards each connection over an SSH exec stdio bridge."""

    def __init__(
        self,
        *,
        local_port: int,
        node: str,
        remote_port: int,
        ssh_ctl: list[str],
        host: str,
    ) -> None:
        self.local_port = local_port
        self.node = node
        self.remote_port = remote_port
        self.ssh_ctl = ssh_ctl
        self.host = host
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", local_port))
        self._srv.listen(32)
        self._srv.settimeout(0.5)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), daemon=True).start()

    def _handle_client(self, conn: socket.socket) -> None:
        remote_cmd = _build_remote_bridge_cmd(self.node, self.remote_port)
        proc = subprocess.Popen(
            [*self.ssh_ctl, "-T", "-e", "none", self.host, remote_cmd],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdin is not None and proc.stdout is not None

        def _sock_to_ssh() -> None:
            try:
                while not self._stop.is_set():
                    data = conn.recv(65536)
                    if not data:
                        break
                    proc.stdin.write(data)
                    proc.stdin.flush()
            except OSError:
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        def _ssh_to_sock() -> None:
            try:
                while not self._stop.is_set():
                    data = proc.stdout.read1(65536)  # type: ignore[attr-defined]
                    if not data:
                        break
                    conn.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    conn.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        t1 = threading.Thread(target=_sock_to_ssh, daemon=True)
        t2 = threading.Thread(target=_ssh_to_sock, daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        try:
            conn.close()
        except OSError:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass


def _open_bridge_and_record_node(
    *,
    state_path: Path,
    log_fh: Any,
    local_port: int,
    node: str,
    remote_port: int,
    ssh_ctl: list[str],
    host: str,
) -> _LocalSSHStdioBridge | None:
    """Open the local SSH stdio bridge for ``node`` and persist ``compute_node`` in state."""
    bridge: _LocalSSHStdioBridge | None = None
    try:
        bridge = _LocalSSHStdioBridge(
            local_port=local_port,
            node=node,
            remote_port=remote_port,
            ssh_ctl=ssh_ctl,
            host=host,
        )
        log_fh.write(
            f"[tunnel] Opened SSH stdio bridge 127.0.0.1:{local_port} "
            f"-> {node}:{remote_port}\n"
        )
    except OSError as exc:
        log_fh.write(
            f"[tunnel] ERROR: Could not bind 127.0.0.1:{local_port}: {exc}\n"
        )
    log_fh.flush()
    cur = load_session_state(state_path) or {}
    cur["compute_node"] = node
    cur["remote_port"] = int(remote_port)
    cur["tunnel_spec"] = None
    cur["last_active_ts"] = time.time()
    save_session_state(state_path, cur)
    return bridge


class _EndpointGate:
    """Remember the GPU node and open the SSH bridge only after its vLLM port is known."""

    def __init__(
        self,
        *,
        state_path: Path,
        log_path: Path,
        local_port: int,
        ssh_ctl: list[str],
        host: str,
    ) -> None:
        self.state_path = state_path
        self.log_path = log_path
        self.local_port = local_port
        self.ssh_ctl = ssh_ctl
        self.host = host
        self.compute_node: str | None = None
        self.remote_port: int | None = None
        self.bridge: _LocalSSHStdioBridge | None = None
        self._lock = threading.Lock()

    def observe(self, line: str) -> None:
        with self._lock:
            if self.compute_node is None:
                node = parse_compute_node(line)
                if node:
                    self.compute_node = node
            if self.remote_port is None:
                port = parse_remote_port(line)
                if port is not None:
                    self.remote_port = port
            if (
                self.bridge is not None
                or self.compute_node is None
                or self.remote_port is None
            ):
                return
            with self.log_path.open("a", encoding="utf-8") as fh:
                self.bridge = _open_bridge_and_record_node(
                    state_path=self.state_path,
                    log_fh=fh,
                    local_port=self.local_port,
                    node=self.compute_node,
                    remote_port=self.remote_port,
                    ssh_ctl=self.ssh_ctl,
                    host=self.host,
                )


def _lookup_sbatch_node(ssh_ctl: list[str], host: str, job_id: str) -> str | None:
    """Query ``squeue`` for the assigned compute node of a running SLURM job."""
    res = subprocess.run(
        [*ssh_ctl, host, f"squeue -j {shlex.quote(str(job_id))} -h -o '%N'"],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        node = res.stdout.strip().splitlines()[0].strip()
        if node and node.lower() not in ("n/a", "(none)"):
            return node
    return None


def _run_interact_lifecycle(
    *,
    state: dict[str, Any],
    state_path: Path,
    log_path: Path,
    ssh_ctl: list[str],
    host: str,
    local_port: int,
    stop_event: threading.Event,
) -> _LocalSSHStdioBridge | None:
    interact_cmd = str(state["interact_cmd"])
    compute_script = str(state["compute_script"])
    gate = _EndpointGate(
        state_path=state_path,
        log_path=log_path,
        local_port=local_port,
        ssh_ctl=ssh_ctl,
        host=host,
    )

    master_fd, slave_fd = pty.openpty()
    proc: subprocess.Popen[bytes] | None = None

    try:
        proc = subprocess.Popen(
            [*ssh_ctl, "-tt", host],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
    finally:
        try:
            os.close(slave_fd)
        except OSError:
            pass

    def _reader() -> None:
        buf = ""
        with log_path.open("a", encoding="utf-8") as log_fh:
            while not stop_event.is_set():
                rlist, _, _ = select.select([master_fd], [], [], 0.25)
                if not rlist:
                    if proc is not None and proc.poll() is not None:
                        break
                    continue
                try:
                    chunk = os.read(master_fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="replace")
                while "\n" in buf:
                    raw_line, buf = buf.split("\n", 1)
                    clean = _strip_ansi(raw_line).replace("\r", "").strip()
                    if not clean:
                        continue
                    log_fh.write(clean + "\n")
                    log_fh.flush()
                    gate.observe(clean)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    try:
        os.write(master_fd, (interact_cmd + "\n" + compute_script).encode("utf-8"))
        while not stop_event.is_set():
            if proc.poll() is not None:
                break
            cur_state = load_session_state(state_path)
            if should_shutdown_idle(state=cur_state):
                break
            time.sleep(1.0)
    finally:
        stop_event.set()
        try:
            os.write(master_fd, b"\x03\nexit\nexit\n")
        except OSError:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        reader_thread.join(timeout=2.0)
        try:
            os.close(master_fd)
        except OSError:
            pass
    return gate.bridge


def _run_sbatch_lifecycle(
    *,
    state: dict[str, Any],
    state_path: Path,
    log_path: Path,
    ssh_ctl: list[str],
    host: str,
    sock_path: Path | None,
    local_port: int,
    stop_event: threading.Event,
    poll_interval_s: float = 3.0,
) -> _LocalSSHStdioBridge | None:
    """Monitor an Oscar ``sbatch`` vLLM job, stream its log, and bridge the probed port."""
    job_id = str(state["slurm_job_id"])
    remote_log_path = str(state["remote_log_path"])
    gate = _EndpointGate(
        state_path=state_path,
        log_path=log_path,
        local_port=local_port,
        ssh_ctl=ssh_ctl,
        host=host,
    )
    tail_proc: subprocess.Popen[bytes] | None = None
    reader_thread: threading.Thread | None = None
    job_terminal = False

    def _append_log(line: str) -> None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    try:
        # Phase 1: wait for SLURM job to transition from PENDING -> RUNNING
        last_status: tuple[str, str] | None = None
        while not stop_event.is_set():
            cur_state = load_session_state(state_path)
            if should_shutdown_idle(state=cur_state):
                return gate.bridge
            slurm_state, detail = get_oscar_job_state(host, job_id, sock_path=sock_path)
            if (slurm_state, detail) != last_status:
                last_status = (slurm_state, detail)
                suffix = f" ({detail})" if detail else ""
                _append_log(f"[slurm] Job {job_id}: {slurm_state}{suffix}")
            if slurm_state in TERMINAL_SLURM_STATES:
                job_terminal = True
                cat_res = subprocess.run(
                    [*ssh_ctl, host, f"cat {shlex.quote(remote_log_path)} 2>/dev/null || true"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if cat_res.stdout:
                    _append_log(cat_res.stdout.rstrip("\n"))
                _append_log(f"{VLLM_EXIT_SENTINEL_PREFIX}1")
                return gate.bridge
            if slurm_state == "RUNNING":
                break
            stop_event.wait(timeout=poll_interval_s)

        if stop_event.is_set():
            return gate.bridge

        # Phase 2: stream remote SLURM log into local log_path & open stdio bridge
        tail_proc = subprocess.Popen(
            [*ssh_ctl, host, f"tail -n +1 -F {shlex.quote(remote_log_path)}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

        def _tail_reader() -> None:
            assert tail_proc is not None and tail_proc.stdout is not None
            for raw in tail_proc.stdout:
                if stop_event.is_set():
                    break
                clean = _strip_ansi(raw.decode("utf-8", errors="replace")).replace("\r", "").strip()
                if not clean:
                    continue
                _append_log(clean)
                gate.observe(clean)

        reader_thread = threading.Thread(target=_tail_reader, daemon=True)
        reader_thread.start()

        # Phase 3: monitor idle timeout, fallback node lookup, and SLURM job health
        last_poll = 0.0
        while not stop_event.is_set():
            cur_state = load_session_state(state_path)
            if should_shutdown_idle(state=cur_state):
                break
            now = time.monotonic()
            if (now - last_poll) >= poll_interval_s:
                last_poll = now
                if gate.compute_node is None:
                    fallback_node = _lookup_sbatch_node(ssh_ctl, host, job_id)
                    if fallback_node:
                        gate.observe(f"{NODE_SENTINEL_PREFIX}{fallback_node}")
                slurm_state, detail = get_oscar_job_state(host, job_id, sock_path=sock_path)
                if slurm_state in TERMINAL_SLURM_STATES:
                    job_terminal = True
                    suffix = f" ({detail})" if detail else ""
                    _append_log(f"[slurm] Job {job_id} finished: {slurm_state}{suffix}")
                    time.sleep(min(0.5, poll_interval_s))
                    break
            time.sleep(min(1.0, poll_interval_s))
    finally:
        stop_event.set()
        if tail_proc is not None and tail_proc.poll() is None:
            tail_proc.terminate()
            try:
                tail_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                tail_proc.kill()
        if reader_thread is not None:
            reader_thread.join(timeout=2.0)
        if not job_terminal:
            subprocess.run(
                [*ssh_ctl, host, f"scancel {shlex.quote(job_id)}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    return gate.bridge


def _run_keeper(state_path: Path) -> None:
    stop_event = threading.Event()

    def _handle_sig(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    state = load_session_state(state_path)
    if not state:
        return

    host = str(state["host"])
    raw_sock = state.get("sock_path")
    sock_path_str: str | None = str(raw_sock) if raw_sock else None
    sock_path = Path(sock_path_str) if sock_path_str else None
    ssh_ctl = ["ssh", "-S", sock_path_str] if sock_path_str else ["ssh"]
    log_path = Path(str(state["log_path"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    local_port = int(state["local_port"])
    mode = str(state.get("mode") or "interact")

    state["keeper_pid"] = os.getpid()
    save_session_state(state_path, state)

    bridge: _LocalSSHStdioBridge | None = None
    try:
        if mode == "sbatch":
            bridge = _run_sbatch_lifecycle(
                state=state,
                state_path=state_path,
                log_path=log_path,
                ssh_ctl=ssh_ctl,
                host=host,
                sock_path=sock_path,
                local_port=local_port,
                stop_event=stop_event,
            )
        else:
            bridge = _run_interact_lifecycle(
                state=state,
                state_path=state_path,
                log_path=log_path,
                ssh_ctl=ssh_ctl,
                host=host,
                local_port=local_port,
                stop_event=stop_event,
            )
    finally:
        if bridge is not None:
            bridge.close()
        if sock_path_str:
            subprocess.run(
                [*ssh_ctl, "-O", "exit", host],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            sock_dir = Path(sock_path_str).parent
            if sock_dir.name.startswith("cs_oscar_"):
                shutil.rmtree(sock_dir, ignore_errors=True)
        try:
            state_path.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(2)
    _run_keeper(Path(sys.argv[1]))
