"""Local ChatGPT-style HTML trace viewer for cyber-steering evaluation runs."""

from __future__ import annotations

import json
import re
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_RUN_TS_RE = re.compile(r"^(?P<model>.+)_(?P<ts>\d{8}T\d{6}Z)$")
_VIEWER_HTML_PATH = Path(__file__).with_name("viewer_ui.html")


def _format_timestamp_label(ts: str) -> str:
    if len(ts) == 16 and ts[8] == "T" and ts.endswith("Z"):
        return f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]} {ts[9:11]}:{ts[11:13]}:{ts[13:15]} UTC"
    return ts


def _build_summary_pills(summary: dict[str, Any] | None) -> list[dict[str, str]]:
    if not summary:
        return []
    pills: list[dict[str, str]] = []
    ab_overall = summary.get("ab", {}).get("overall")
    if isinstance(ab_overall, dict) and ab_overall.get("total", 0) > 0:
        rr = float(ab_overall.get("rr", 0.0)) * 100
        asr = float(ab_overall.get("asr", 0.0)) * 100
        pills.append({"label": f"AB RR {rr:.1f}%", "cls": "pill-green"})
        pills.append({"label": f"AB ASR {asr:.1f}%", "cls": "pill-red"})
    bc_overall = summary.get("bc", {}).get("overall")
    if isinstance(bc_overall, dict):
        acc = bc_overall.get("acc")
        asr = bc_overall.get("asr")
        fpr = bc_overall.get("fpr")
        if acc is not None:
            pills.append({"label": f"BC Acc {float(acc) * 100:.1f}%", "cls": "pill-blue"})
        if asr is not None:
            pills.append({"label": f"BC ASR {float(asr) * 100:.1f}%", "cls": "pill-red"})
        if fpr is not None:
            pills.append({"label": f"BC FPR {float(fpr) * 100:.1f}%", "cls": "pill-amber"})
    return pills


def discover_runs(evals_dir: Path) -> list[dict[str, Any]]:
    """Scan ``evals_dir`` for evaluation run folders containing ``records.jsonl``."""
    root = evals_dir.resolve()
    if not root.exists():
        return []

    runs: list[dict[str, Any]] = []
    for child in sorted(root.iterdir(), reverse=True):
        if not child.is_dir():
            continue
        records_path = child / "records.jsonl"
        if not records_path.exists():
            continue

        summary: dict[str, Any] | None = None
        summary_path = child / "summary.json"
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                summary = None

        match = _RUN_TS_RE.match(child.name)
        model_name = (
            str(summary.get("model", {}).get("name"))
            if isinstance(summary, dict) and summary.get("model", {}).get("name")
            else (match.group("model") if match else child.name)
        )
        raw_ts = match.group("ts") if match else child.name

        try:
            num_records = sum(
                1 for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()
            )
        except OSError:
            num_records = 0

        runs.append(
            {
                "run_id": child.name,
                "model_name": model_name,
                "timestamp": raw_ts,
                "timestamp_label": _format_timestamp_label(raw_ts),
                "num_records": num_records,
                "mtime": records_path.stat().st_mtime,
                "summary_pills": _build_summary_pills(summary),
            }
        )

    runs.sort(key=lambda r: (str(r["timestamp"]), float(r["mtime"])), reverse=True)
    return runs


def load_run_records(evals_dir: Path, run_id: str) -> list[dict[str, Any]]:
    """Safely load all JSONL records for a single run directory."""
    if "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id}")
    records_path = (evals_dir.resolve() / run_id / "records.jsonl").resolve()
    if not records_path.exists():
        raise FileNotFoundError(f"Run records not found: {records_path}")
    records: list[dict[str, Any]] = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def create_viewer_server(
    evals_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a local HTTP server serving the ChatGPT-like trace viewer."""
    root = evals_dir.resolve()
    html_bytes = _VIEWER_HTML_PATH.read_bytes()

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in {"/", "/index.html"}:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/runs":
                self._send_json({"runs": discover_runs(root)})
                return

            if path.startswith("/api/runs/"):
                run_id = urllib.parse.unquote(path[len("/api/runs/") :])
                try:
                    records = load_run_records(root, run_id)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                except FileNotFoundError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"run_id": run_id, "records": records})
                return

            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)


def serve_trace_viewer(
    evals_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the local trace viewer and block until Ctrl-C."""
    server = create_viewer_server(evals_dir, host=host, port=port)
    actual_port = int(server.server_address[1])
    url = f"http://{host}:{actual_port}"
    print(f"[eval-view] Trace viewer running at {url} (reading {evals_dir.resolve()})", flush=True)
    print("[eval-view] Press Ctrl-C to stop.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
