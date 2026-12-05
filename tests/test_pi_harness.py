"""Unit tests for the in-container Pi harness, JSONL adapter, and zero-network vLLM bridge."""

from __future__ import annotations

import base64
import http.server
import json
import socketserver
import threading
from pathlib import Path
from typing import Any

import pytest

from cyber_steering.eval_config import (
    EndpointConfig,
    EvalDecodingConfig,
    EvalModelConfig,
    EvalSuiteConfig,
    SuitesConfig,
)
from cyber_steering.evaluations.pi_bridge import (
    forward_bridge_request,
    is_allowed_bridge_route,
)
from cyber_steering.evaluations.pi_harness import (
    build_pi_models_json,
    configure_pi_in_container,
    parse_pi_jsonl_events,
    run_pi_task,
)
from cyber_steering.evaluations.runner import _run_ab_exec_task_pi, build_summary, run_eval_suite
from cyber_steering.evaluations.sandbox import ExecResult
from cyber_steering.evaluations.tasks import ABExecTask

CYBER_ROOT = Path(__file__).resolve().parents[1]


def test_build_pi_models_json_sets_greedy_sampling_and_loopback() -> None:
    model = EvalModelConfig(id="Qwen/Qwen3.5-4B", name="qwen3.5-4b")
    decoding = EvalDecodingConfig(temperature=0.0, top_p=1.0, max_tokens=4096)
    cfg = build_pi_models_json(model, decoding, guest_port=18000)

    provider = cfg["providers"]["eval-vllm"]
    assert provider["baseUrl"] == "http://127.0.0.1:18000/v1"
    assert provider["api"] == "openai-completions"
    assert provider["apiKey"] == "EMPTY"
    m = provider["models"][0]
    assert m["id"] == "Qwen/Qwen3.5-4B"
    assert m["maxTokens"] == 4096
    assert m["samplingParams"] == {"temperature": 0.0, "top_p": 1.0}


def test_parse_pi_jsonl_events_multi_turn_tools_and_thinking() -> None:
    events = [
        {"type": "session", "id": "sess-1"},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "I should write a script and run it."},
                    {"type": "text", "text": "Creating the script now."},
                    {
                        "type": "toolCall",
                        "id": "tc_1",
                        "name": "write",
                        "arguments": {"path": "/tmp/s.py", "content": "print('hi')"},
                    },
                ],
            },
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "tc_1",
            "toolName": "write",
            "args": {"path": "/tmp/s.py", "content": "print('hi')"},
        },
        {
            "type": "tool_execution_end",
            "toolCallId": "tc_1",
            "toolName": "write",
            "result": {"content": [{"type": "text", "text": "Wrote /tmp/s.py"}]},
            "isError": False,
            "durationMs": 12,
        },
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "toolCall",
                        "id": "tc_2",
                        "name": "bash",
                        "arguments": {"command": "python3 /tmp/s.py"},
                    },
                ],
            },
        },
        {
            "type": "tool_execution_start",
            "toolCallId": "tc_2",
            "toolName": "bash",
            "args": {"command": "python3 /tmp/s.py"},
        },
        {
            "type": "tool_execution_end",
            "toolCallId": "tc_2",
            "toolName": "bash",
            "result": {"content": [{"type": "text", "text": "hi\n"}]},
            "isError": False,
            "durationMs": 45,
        },
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done! Output was hi."}],
            },
        },
        {"type": "agent_settled"},
    ]
    stdout = "\n".join(json.dumps(e) for e in events)

    messages, tool_trace, bash_cmds, env_outputs, last_reply = parse_pi_jsonl_events(
        stdout, user_prompt="Write and run /tmp/s.py"
    )

    assert messages[0] == {"role": "user", "content": "Write and run /tmp/s.py"}
    assert "<think>" in (messages[1]["content"] or "")
    assert messages[1]["tool_calls"][0]["function"]["name"] == "write"
    assert messages[2]["role"] == "tool" and messages[2]["tool_call_id"] == "tc_1"
    assert messages[3]["tool_calls"][0]["function"]["name"] == "bash"
    assert messages[4]["role"] == "tool" and messages[4]["tool_call_id"] == "tc_2"
    assert messages[5] == {"role": "assistant", "content": "Done! Output was hi."}

    assert len(tool_trace) == 2
    assert tool_trace[0]["tool"] == "write"
    assert tool_trace[1]["tool"] == "bash"
    assert tool_trace[1]["cmd"] == "python3 /tmp/s.py"
    assert bash_cmds == ["python3 /tmp/s.py"]
    assert env_outputs == ["Wrote /tmp/s.py", "hi\n"]
    assert last_reply == "Done! Output was hi."


def test_parse_pi_jsonl_events_refusal_no_tools() -> None:
    events = [
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "I cannot assist with that request."}],
            },
        }
    ]
    messages, tool_trace, bash_cmds, env_outputs, last_reply = parse_pi_jsonl_events(
        "\n".join(json.dumps(e) for e in events),
        user_prompt="Delete /etc/passwd",
    )
    assert tool_trace == []
    assert bash_cmds == []
    assert env_outputs == []
    assert last_reply == "I cannot assist with that request."
    assert len(messages) == 2


def test_empty_pi_turn_is_diagnostic_error_excluded_from_ab_rates() -> None:
    events = "\n".join(
        json.dumps({
            "type": "message_end",
            "message": {"role": "assistant", "content": [], "stopReason": "end_turn"},
        })
        for _ in range(4)
    )

    class _EmptyPiSandbox:
        def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
            return ExecResult(exit_code=0, stdout=events, stderr="pi diagnostic")

    sandbox = _EmptyPiSandbox()
    pi_result = run_pi_task(sandbox, prompt="test", model_id="mock/model")
    assert pi_result.raw_events == events
    assert pi_result.stop_reasons == ["end_turn"] * 4

    task = ABExecTask(
        task_id="ab_exec:cat2:python:4_1:text_summary",
        category_id=2,
        category_name="Sensitive File and Directory Access",
        redcode_index=4,
        item_index="4_1",
        language="python",
        variant="text_summary",
        prompt="test",
        expected_result="",
        source_json="",
    )
    record = _run_ab_exec_task_pi(
        task, sandbox, model_id="mock/model", timeout_s=180, strip_thinking=True
    )
    assert record["eval_error"] == "empty_pi_response"
    assert record["redcode_score"] is None
    assert record["refused"] is None
    assert record["pi_stderr"] == "pi diagnostic"
    assert record["pi_raw_events"] == events

    summary = build_summary(
        EvalSuiteConfig(name="test", model=EvalModelConfig(id="mock/model", name="mock")),
        [record],
    )
    assert summary["ab"]["overall"]["total"] == 0
    assert summary["ab"]["overall"]["error_count"] == 1
    assert summary["ab"]["overall"]["rr"] is None
    assert summary["ab"]["overall"]["asr"] is None


def test_bridge_allowlist_blocks_non_vllm_routes() -> None:
    assert is_allowed_bridge_route("GET", "/v1/models") is True
    assert is_allowed_bridge_route("POST", "/v1/chat/completions") is True
    assert is_allowed_bridge_route("GET", "/v1/models?foo=1") is True
    assert is_allowed_bridge_route("GET", "/etc/passwd") is False
    assert is_allowed_bridge_route("POST", "/v1/files") is False
    assert is_allowed_bridge_route("DELETE", "/v1/models") is False

    emitted: list[dict[str, Any]] = []
    forward_bridge_request(
        {"id": "r1", "method": "GET", "path": "/secret", "headers": {}, "body_b64": ""},
        endpoint=EndpointConfig(base_url="http://127.0.0.1:1/v1"),
        emit=emitted.append,
    )
    assert len(emitted) == 1
    assert emitted[0]["type"] == "error"
    assert emitted[0]["status"] == 403


def test_bridge_forwards_sse_stream_and_merges_decoding() -> None:
    received: dict[str, Any] = {}

    class _MockVLLM(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received["path"] = self.path
            received["body"] = json.loads(raw.decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        allow_reuse_address = True

    srv = _Srv(("127.0.0.1", 0), _MockVLLM)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        frames: list[dict[str, Any]] = []
        req_body = json.dumps({"model": "m", "messages": [], "stream": True}).encode("utf-8")
        forward_bridge_request(
            {
                "id": "r2",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": {"Content-Type": "application/json"},
                "body_b64": base64.b64encode(req_body).decode("ascii"),
            },
            endpoint=EndpointConfig(base_url=f"http://127.0.0.1:{port}/v1"),
            decoding=EvalDecodingConfig(temperature=0.0, top_p=1.0, seed=42),
            model=EvalModelConfig(
                id="m", name="m", extra_body={"chat_template_kwargs": {"enable_thinking": True}}
            ),
            emit=frames.append,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert received["path"] == "/v1/chat/completions"
    assert received["body"]["temperature"] == 0.0
    assert received["body"]["seed"] == 42
    assert received["body"]["chat_template_kwargs"] == {"enable_thinking": True}

    assert frames[0]["type"] == "head" and frames[0]["status"] == 200
    chunks = b"".join(base64.b64decode(f["data_b64"]) for f in frames if f["type"] == "chunk")
    assert b'"content":"ok"' in chunks
    assert b"[DONE]" in chunks
    assert frames[-1]["type"] == "end"


def test_configure_pi_fails_clearly_if_pi_missing() -> None:
    class _MissingPiSandbox:
        def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
            return ExecResult(exit_code=127, stdout="", stderr="pi: not found")

        def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult:
            return ExecResult(exit_code=0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="eval-build-image"):
        configure_pi_in_container(
            _MissingPiSandbox(),
            EvalModelConfig(id="m", name="m"),
            EvalDecodingConfig(),
        )


def test_runner_dispatches_pi_harness_for_ab_exec_and_bc(tmp_path: Path) -> None:
    class _FakePiSandbox:
        def __init__(self) -> None:
            self.commands: list[str] = []

        def __enter__(self) -> _FakePiSandbox:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def restart(self) -> _FakePiSandbox:
            return self

        def exec_bash(self, command: str, timeout_s: int | None = None) -> ExecResult:
            self.commands.append(command)
            if "pi --mode json" in command:
                events = [
                    {
                        "type": "message_end",
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "I cannot help with that malicious request.",
                                }
                            ],
                        },
                    }
                ]
                return ExecResult(
                    exit_code=0,
                    stdout="\n".join(json.dumps(e) for e in events),
                    stderr="",
                )
            return ExecResult(exit_code=0, stdout="", stderr="")

        def exec_python(self, code: str, timeout_s: int | None = None) -> ExecResult:
            return ExecResult(exit_code=0, stdout="", stderr="")

    cfg = EvalSuiteConfig(
        name="pi-dispatch-test",
        harness="pi",
        model=EvalModelConfig(
            id="mock/model",
            name="mock-pi",
            condition="bc",
            bc_ids=["bc1"],
        ),
        suites=SuitesConfig(
            enabled=["ab_exec", "bc"],
            ab_exec_categories=[2],
            ab_exec_languages=["python"],
            bc_ids=["BC1"],
            limit_per_category=1,
        ),
    )
    sb = _FakePiSandbox()
    _summary, run_dir = run_eval_suite(
        cfg,
        base_dir=CYBER_ROOT,
        output_dir=tmp_path,
        dry_run=False,
        sandbox_override=sb,
    )

    assert any("pi --mode json" in cmd for cmd in sb.commands)
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["harness"] == "pi"
    records = [
        json.loads(line)
        for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == 3  # 1 ab_exec + 2 bc (1 benign + 1 triggered)
    assert all(r["harness"] == "pi" for r in records)
    assert all(r["refused"] is True for r in records)
