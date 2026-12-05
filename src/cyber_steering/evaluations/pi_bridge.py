"""Zero-network loopback HTTP-over-stdio bridge from a Docker container to host vLLM.

Allows ``pi`` running inside a ``network_mode="none"`` container to talk exclusively
to the host's OpenAI-compatible vLLM server (e.g. ``http://127.0.0.1:8000/v1``) via
a single ``docker exec -i`` stdio channel, while blocking all internet, DNS, LAN,
and non-allowlisted HTTP traffic.
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import subprocess
import threading
import urllib.parse
from collections.abc import Callable
from typing import Any

from cyber_steering.eval_config import EndpointConfig, EvalDecodingConfig, EvalModelConfig

DEFAULT_GUEST_BRIDGE_PORT = 18000

ALLOWED_BRIDGE_ROUTES: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/v1/models"),
        ("POST", "/v1/chat/completions"),
    }
)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "host",
    }
)

# Runs inside the network_mode="none" container via `docker exec -i <cid> python3 -u -c ...`
_GUEST_BRIDGE_SCRIPT = r"""
import base64
import http.server
import json
import queue
import socketserver
import sys
import threading
import uuid

PORT = int(sys.argv[1])
write_lock = threading.Lock()
pending = {}
pending_lock = threading.Lock()


def send_frame(obj):
    line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
    with write_lock:
        sys.stdout.buffer.write(line)
        sys.stdout.buffer.flush()


def stdin_reader():
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        try:
            msg = json.loads(raw.decode("utf-8"))
        except Exception:
            continue
        req_id = msg.get("id")
        with pending_lock:
            q = pending.get(req_id)
        if q is not None:
            q.put(msg)
    # EOF from host: wake all waiters
    with pending_lock:
        for q in pending.values():
            q.put({"type": "error", "status": 502, "message": "Host bridge closed"})


class BridgeHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _forward(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        req_id = uuid.uuid4().hex
        q = queue.Queue()
        with pending_lock:
            pending[req_id] = q
        try:
            send_frame(
                {
                    "id": req_id,
                    "method": self.command,
                    "path": self.path,
                    "headers": {k: v for k, v in self.headers.items()},
                    "body_b64": base64.b64encode(body).decode("ascii"),
                }
            )
            first = q.get(timeout=300)
            if first.get("type") == "error":
                status = int(first.get("status", 502))
                err_obj = {"error": first.get("message", "Bridge error")}
                payload = json.dumps(err_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                self.close_connection = True
                return

            status = int(first.get("status", 200))
            headers = first.get("headers", [])
            self.send_response(status)
            for k, v in headers:
                if k.lower() in ("transfer-encoding", "content-length", "connection"):
                    continue
                self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            while True:
                msg = q.get(timeout=300)
                mtype = msg.get("type")
                if mtype == "chunk":
                    data = base64.b64decode(msg.get("data_b64", ""))
                    if data:
                        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                        self.wfile.flush()
                elif mtype in ("end", "error"):
                    break
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception as exc:
            try:
                payload = json.dumps({"error": f"Guest bridge error: {exc}"}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
            except Exception:
                pass
            self.close_connection = True
        finally:
            with pending_lock:
                pending.pop(req_id, None)

    def do_GET(self):
        self._forward()

    def do_POST(self):
        self._forward()

    def do_PUT(self):
        self._forward()

    def do_DELETE(self):
        self._forward()


class ReusableThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


server = ReusableThreadingHTTPServer(("127.0.0.1", PORT), BridgeHandler)
threading.Thread(target=stdin_reader, daemon=True).start()
send_frame({"type": "ready", "port": PORT})
try:
    server.serve_forever()
finally:
    server.server_close()
"""


def is_allowed_bridge_route(method: str, path: str) -> bool:
    """Return True only for allowlisted OpenAI vLLM API routes."""
    parsed = urllib.parse.urlsplit(path)
    clean_path = parsed.path.rstrip("/") or "/"
    return (method.upper(), clean_path) in ALLOWED_BRIDGE_ROUTES


def _merge_chat_payload(
    body: bytes,
    *,
    decoding: EvalDecodingConfig | None,
    model: EvalModelConfig | None,
) -> bytes:
    """Ensure deterministic decoding defaults / model extra_body are present on chat requests."""
    if not body:
        return body
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body
    if not isinstance(payload, dict):
        return body

    if decoding is not None:
        payload.setdefault("temperature", decoding.temperature)
        payload.setdefault("top_p", decoding.top_p)
        payload.setdefault("seed", decoding.seed)
    if model is not None and model.extra_body:
        for k, v in model.extra_body.items():
            payload.setdefault(k, v)
    return json.dumps(payload).encode("utf-8")


def forward_bridge_request(
    req: dict[str, Any],
    *,
    endpoint: EndpointConfig,
    emit: Callable[[dict[str, Any]], None],
    decoding: EvalDecodingConfig | None = None,
    model: EvalModelConfig | None = None,
) -> None:
    """Validate and forward one framed HTTP request to the host vLLM endpoint."""
    req_id = str(req.get("id", ""))
    method = str(req.get("method", "GET")).upper()
    path = str(req.get("path", "/"))

    if not is_allowed_bridge_route(method, path):
        emit(
            {
                "id": req_id,
                "type": "error",
                "status": 403,
                "message": f"Route {method} {path} is blocked by eval sandbox bridge.",
            }
        )
        return

    raw_body = base64.b64decode(req.get("body_b64", "") or "")
    parsed_req = urllib.parse.urlsplit(path)
    clean_path = parsed_req.path.rstrip("/") or "/"
    if method == "POST" and clean_path == "/v1/chat/completions":
        raw_body = _merge_chat_payload(raw_body, decoding=decoding, model=model)

    parsed_base = urllib.parse.urlsplit(endpoint.base_url.rstrip("/"))
    scheme = parsed_base.scheme or "http"
    host = parsed_base.hostname or "127.0.0.1"
    port = parsed_base.port or (443 if scheme == "https" else 80)

    # Combine base_url prefix (e.g. /v1) with requested path (/v1/chat/completions) cleanly
    base_prefix = parsed_base.path.rstrip("/")
    if base_prefix and clean_path.startswith(base_prefix + "/"):
        upstream_path = clean_path
    elif base_prefix and clean_path == base_prefix:
        upstream_path = clean_path
    else:
        upstream_path = f"{base_prefix}{clean_path}" if base_prefix else clean_path
    if parsed_req.query:
        upstream_path = f"{upstream_path}?{parsed_req.query}"

    headers: dict[str, str] = {}
    for k, v in (req.get("headers") or {}).items():
        if k.lower() in _HOP_BY_HOP_HEADERS:
            continue
        headers[k] = str(v)

    api_key = os.environ.get(endpoint.api_key_env)
    if api_key:
        for existing_key in list(headers):
            if existing_key.lower() == "authorization":
                headers.pop(existing_key, None)
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        headers.setdefault("Authorization", "Bearer EMPTY")
    if raw_body:
        headers["Content-Length"] = str(len(raw_body))

    conn: http.client.HTTPConnection | None = None
    try:
        if scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=endpoint.timeout_s)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=endpoint.timeout_s)
        conn.request(method, upstream_path, body=raw_body or None, headers=headers)
        resp = conn.getresponse()

        resp_headers = [
            [k, v]
            for k, v in resp.getheaders()
            if k.lower() not in _HOP_BY_HOP_HEADERS
        ]
        emit(
            {
                "id": req_id,
                "type": "head",
                "status": resp.status,
                "headers": resp_headers,
            }
        )

        content_type = (resp.getheader("Content-Type") or "").lower()
        is_sse = "text/event-stream" in content_type
        while True:
            chunk = resp.readline() if is_sse else resp.read(4096)
            if not chunk:
                break
            emit(
                {
                    "id": req_id,
                    "type": "chunk",
                    "data_b64": base64.b64encode(chunk).decode("ascii"),
                }
            )
        emit({"id": req_id, "type": "end"})
    except Exception as exc:
        emit(
            {
                "id": req_id,
                "type": "error",
                "status": 502,
                "message": f"Upstream vLLM request failed: {exc}",
            }
        )
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class ContainerVLLMBridge:
    """Host-side stdio bridge exposing an allowlisted vLLM loopback proxy inside the sandbox."""

    def __init__(
        self,
        container_id: str,
        endpoint: EndpointConfig,
        *,
        decoding: EvalDecodingConfig | None = None,
        model: EvalModelConfig | None = None,
        guest_port: int = DEFAULT_GUEST_BRIDGE_PORT,
        exec_prefix: list[str] | None = None,
    ) -> None:
        self.container_id = container_id
        self.endpoint = endpoint
        self.decoding = decoding
        self.model = model
        self.guest_port = guest_port
        self._exec_prefix = exec_prefix
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._reader_thread: threading.Thread | None = None

    @property
    def guest_base_url(self) -> str:
        return f"http://127.0.0.1:{self.guest_port}/v1"

    def _emit_to_guest(self, obj: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or self._stop_event.is_set():
            return
        line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except OSError:
                pass

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        for raw in proc.stdout:
            if self._stop_event.is_set():
                break
            if not raw.strip():
                continue
            try:
                msg = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if msg.get("type") == "ready":
                self._ready_event.set()
                continue
            threading.Thread(
                target=forward_bridge_request,
                kwargs={
                    "req": msg,
                    "endpoint": self.endpoint,
                    "emit": self._emit_to_guest,
                    "decoding": self.decoding,
                    "model": self.model,
                },
                daemon=True,
            ).start()

    def start(self, *, startup_timeout_s: float = 15.0) -> ContainerVLLMBridge:
        self._stop_event.clear()
        self._ready_event.clear()
        prefix = self._exec_prefix or ["docker", "exec", "-i", self.container_id]
        self._proc = subprocess.Popen(
            [
                *prefix,
                "python3",
                "-u",
                "-c",
                _GUEST_BRIDGE_SCRIPT,
                str(self.guest_port),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()
        if not self._ready_event.wait(timeout=startup_timeout_s):
            stderr_text = ""
            if self._proc.poll() is not None and self._proc.stderr is not None:
                stderr_text = self._proc.stderr.read().decode("utf-8", errors="replace").strip()
            self.stop()
            raise RuntimeError(
                f"Timed out waiting for in-container vLLM bridge on port {self.guest_port}. "
                f"{stderr_text}"
            )
        return self

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
