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
    _strip_ansi,
    load_session_state,
    parse_compute_node,
    save_session_state,
)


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
    sock_path: str | None = str(raw_sock) if raw_sock else None
    ssh_ctl = ["ssh", "-S", sock_path] if sock_path else ["ssh"]
    log_path = Path(str(state["log_path"]))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    interact_cmd = str(state["interact_cmd"])
    compute_script = str(state["compute_script"])
    local_port = int(state["local_port"])
    remote_port = int(state["remote_port"])

    state["keeper_pid"] = os.getpid()
    save_session_state(state_path, state)

    master_fd, slave_fd = pty.openpty()
    proc: subprocess.Popen[bytes] | None = None
    bridge: _LocalSSHStdioBridge | None = None
    compute_node: str | None = None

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
        nonlocal compute_node, bridge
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
                    if compute_node is None:
                        node = parse_compute_node(clean)
                        if node:
                            compute_node = node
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
                                    f"[tunnel] ERROR: Could not bind 127.0.0.1:{local_port}: "
                                    f"{exc}\n"
                                )
                            log_fh.flush()
                            cur = load_session_state(state_path) or {}
                            cur["compute_node"] = node
                            cur["tunnel_spec"] = None
                            cur["last_active_ts"] = time.time()
                            save_session_state(state_path, cur)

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

        if bridge is not None:
            bridge.close()
        if sock_path:
            subprocess.run(
                [*ssh_ctl, "-O", "exit", host],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            sock_dir = Path(sock_path).parent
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
