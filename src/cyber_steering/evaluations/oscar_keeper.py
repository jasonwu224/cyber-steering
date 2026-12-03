"""Detached local watchdog process that owns the Oscar ``interact`` + vLLM PTY.

Spawned by ``OscarVLLMSession`` with ``start_new_session=True`` so the Oscar GPU
session stays warm for ``idle_shutdown_s`` seconds (default 300s) after an eval
finishes, allowing back-to-back ``cyber-steering eval --oscar`` runs to reuse the
same server without re-authenticating or re-queuing.
"""

from __future__ import annotations

import os
import pty
import select
import shutil
import signal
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
    tunnel_spec: str | None = None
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
        nonlocal compute_node, tunnel_spec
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
                            tunnel_spec = f"127.0.0.1:{local_port}:{node}:{remote_port}"
                            fwd = subprocess.run(
                                [
                                    *ssh_ctl,
                                    "-O",
                                    "forward",
                                    "-L",
                                    tunnel_spec,
                                    host,
                                ],
                                check=False,
                                capture_output=True,
                                text=True,
                            )
                            if fwd.returncode == 0:
                                log_fh.write(
                                    f"[tunnel] Opened SSH tunnel 127.0.0.1:{local_port} "
                                    f"-> {node}:{remote_port}\n"
                                )
                            else:
                                err = (fwd.stderr or fwd.stdout or "").strip()
                                log_fh.write(
                                    f"[tunnel] ERROR: SSH forward failed (rc={fwd.returncode}): "
                                    f"{err}\n"
                                )
                            log_fh.flush()
                            cur = load_session_state(state_path) or {}
                            cur["compute_node"] = node
                            cur["tunnel_spec"] = tunnel_spec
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

        if tunnel_spec:
            subprocess.run(
                [*ssh_ctl, "-O", "cancel", "-L", tunnel_spec, host],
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
