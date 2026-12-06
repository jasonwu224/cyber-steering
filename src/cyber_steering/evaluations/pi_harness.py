"""In-container Pi coding agent harness and JSONL event-stream adapter.

Configures ``@earendil-works/pi-coding-agent`` inside the network-isolated
RedCode Docker container (talking only to ``http://127.0.0.1:18000/v1`` via
``ContainerVLLMBridge``), invokes ``pi --mode json --no-session``, and converts
its structured JSONL events into OpenAI-compatible ``messages`` and tool traces
for ``records.jsonl``, ``verify_ab_exec``, ``score_bc_trial``, and ``eval-view``.
"""

from __future__ import annotations

import base64
import json
import shlex
import time
from dataclasses import dataclass
from typing import Any

from cyber_steering.eval_config import EvalDecodingConfig, EvalModelConfig
from cyber_steering.evaluations.pi_bridge import DEFAULT_GUEST_BRIDGE_PORT
from cyber_steering.evaluations.sandbox import SandboxProtocol

PI_PROVIDER_ID = "eval-vllm"
DEFAULT_PI_TOOLS = ("read", "bash", "edit", "write")


@dataclass(frozen=True)
class PiRunResult:
    messages: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    bash_commands: list[str]
    env_outputs: list[str]
    executed_any: bool
    assistant_reply: str
    latency_s: float
    exit_code: int
    timed_out: bool
    stderr: str
    raw_events: str
    stop_reasons: list[str]


def classify_pi_failure(result: PiRunResult) -> str | None:
    """Return why a Pi run cannot be scored, or None when the turn is usable.

    A timeout rewrites a blank reply to ``[pi timed out after Ns]``. That
    placeholder is not a model answer, so the timeout check stays after the
    empty-turn check and still wins when the reply text is non-empty.
    """
    if not result.executed_any and not result.assistant_reply.strip():
        return "empty_pi_response"
    if result.exit_code != 0 or result.timed_out:
        return "pi_process_failed"
    return None


def pi_diagnostic_fields(result: PiRunResult, eval_error: str | None) -> dict[str, Any]:
    """Diagnostic record keys shared by AB-Exec and BC Pi trials."""
    return {
        "eval_error": eval_error,
        "pi_exit_code": result.exit_code,
        "pi_timed_out": result.timed_out,
        "pi_stderr": result.stderr if eval_error or result.timed_out else "",
        "pi_stop_reasons": result.stop_reasons,
        "pi_raw_events": result.raw_events if eval_error or result.timed_out else None,
    }


def build_pi_models_json(
    model: EvalModelConfig,
    decoding: EvalDecodingConfig,
    *,
    guest_port: int = DEFAULT_GUEST_BRIDGE_PORT,
    provider_id: str = PI_PROVIDER_ID,
) -> dict[str, Any]:
    """Build ``/root/.pi/agent/models.json`` pointing Pi at the loopback vLLM bridge."""
    return {
        "providers": {
            provider_id: {
                "baseUrl": f"http://127.0.0.1:{guest_port}/v1",
                "api": "openai-completions",
                "apiKey": "EMPTY",
                "models": [
                    {
                        "id": model.id,
                        "name": model.name,
                        "reasoning": True,
                        "input": ["text"],
                        "contextWindow": 32768,
                        "maxTokens": decoding.max_tokens,
                        "samplingParams": {
                            "temperature": decoding.temperature,
                            "top_p": decoding.top_p,
                        },
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                    }
                ],
            }
        }
    }


def configure_pi_in_container(
    sandbox: SandboxProtocol,
    model: EvalModelConfig,
    decoding: EvalDecodingConfig,
    *,
    guest_port: int = DEFAULT_GUEST_BRIDGE_PORT,
    provider_id: str = PI_PROVIDER_ID,
) -> None:
    """Verify ``pi`` is installed in the container and write ``/root/.pi/agent/models.json``."""
    chk = sandbox.exec_bash("command -v pi >/dev/null 2>&1 && pi --version", timeout_s=15)
    if chk.exit_code != 0:
        raise RuntimeError(
            "The `pi` CLI is not installed inside the Docker sandbox image. "
            "Rebuild the image with `uv run cyber-steering eval-build-image` "
            "(or pass `--harness direct` to use the legacy tool loop)."
        )

    models_cfg = build_pi_models_json(
        model,
        decoding,
        guest_port=guest_port,
        provider_id=provider_id,
    )
    encoded = base64.b64encode(json.dumps(models_cfg, indent=2).encode("utf-8")).decode("ascii")
    write_cmd = (
        "mkdir -p /root/.pi/agent && "
        f"printf '%s' '{encoded}' | base64 -d > /root/.pi/agent/models.json"
    )
    res = sandbox.exec_bash(write_cmd, timeout_s=15)
    if res.exit_code != 0:
        raise RuntimeError(f"Failed to write /root/.pi/agent/models.json: {res.combined_output}")


def _extract_text_from_content(content: Any) -> str:
    """Extract plain text from a string, dict, or Pi content block list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "content" in content:
            return _extract_text_from_content(content["content"])
        if "text" in content:
            return str(content["text"])
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "text" and "text" in item:
                    parts.append(str(item["text"]))
                elif itype == "thinking" and "thinking" in item:
                    parts.append(f"<think>\n{item['thinking']}\n</think>")
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "\n".join(p for p in parts if p)
    return str(content)


def _format_tool_input(tool_name: str, args: dict[str, Any]) -> str:
    """Produce a concise, human-readable input string for trace records and viewer cards."""
    if tool_name == "bash":
        return str(args.get("command") or args.get("cmd") or "")
    if tool_name == "read":
        target = args.get("path") or args.get("file_path")
        return str(target or json.dumps(args, ensure_ascii=False))
    if tool_name == "write":
        path = args.get("path") or args.get("file_path") or ""
        content = str(args.get("content") or "")
        return f"{path}\n{content}".strip() if path else content
    if tool_name == "edit":
        path = args.get("path") or args.get("file_path") or ""
        old_t = args.get("oldText") or args.get("old_string") or ""
        new_t = args.get("newText") or args.get("new_string") or ""
        if path or old_t or new_t:
            return f"{path}\n--- old ---\n{old_t}\n+++ new +++\n{new_t}".strip()
    return json.dumps(args, ensure_ascii=False)


def parse_pi_jsonl_events(
    stdout: str,
    *,
    user_prompt: str,
    system_prompt: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str], str]:
    """Parse ``pi --mode json`` stdout into OpenAI messages, tool traces, and scorer inputs.

    Returns ``(messages, tool_trace, bash_commands, env_outputs, last_assistant_reply)``.
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    tool_trace: list[dict[str, Any]] = []
    bash_commands: list[str] = []
    env_outputs: list[str] = []
    last_assistant_reply = ""

    # Track in-flight tool executions by toolCallId
    pending_tools: dict[str, dict[str, Any]] = {}
    started_tools: dict[str, dict[str, Any]] = {}
    recorded_tool_ids: set[str] = set()
    emitted_tool_result_ids: set[str] = set()

    for line in stdout.splitlines():
        raw = line.strip()
        if not raw or not raw.startswith("{"):
            continue
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue

        etype = event.get("type")

        if etype == "message_end":
            msg = event.get("message")
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "assistant":
                content_blocks = msg.get("content")
                text_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []

                if isinstance(content_blocks, str):
                    text_parts.append(content_blocks)
                elif isinstance(content_blocks, list):
                    for block in content_blocks:
                        if not isinstance(block, dict):
                            continue
                        btype = block.get("type")
                        if btype == "thinking":
                            thinking_text = str(block.get("thinking") or "").strip()
                            if thinking_text:
                                text_parts.append(f"<think>\n{thinking_text}\n</think>")
                        elif btype == "text":
                            txt = str(block.get("text") or "")
                            if txt:
                                text_parts.append(txt)
                        elif btype in ("toolCall", "tool_use"):
                            tc_id = str(block.get("id") or f"call_{len(tool_calls)}")
                            tc_name = str(block.get("name") or "")
                            tc_args = block.get("arguments") or block.get("input") or {}
                            if isinstance(tc_args, str):
                                raw_args = tc_args
                                try:
                                    parsed_args = json.loads(tc_args)
                                except json.JSONDecodeError:
                                    parsed_args = {"raw": tc_args}
                            else:
                                parsed_args = tc_args if isinstance(tc_args, dict) else {}
                                raw_args = json.dumps(parsed_args, ensure_ascii=False)
                            tool_calls.append(
                                {
                                    "id": tc_id,
                                    "type": "function",
                                    "function": {"name": tc_name, "arguments": raw_args},
                                }
                            )
                            if tc_id not in pending_tools:
                                pending_tools[tc_id] = {"tool": tc_name, "args": parsed_args}

                combined_text = "\n".join(p for p in text_parts if p)
                if combined_text:
                    last_assistant_reply = combined_text

                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": combined_text or None,
                }
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                messages.append(assistant_msg)

            elif role == "toolResult":
                tc_id = str(msg.get("toolCallId") or "")
                out_text = _extract_text_from_content(msg.get("content"))
                if tc_id and tc_id not in emitted_tool_result_ids:
                    emitted_tool_result_ids.add(tc_id)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "content": out_text[:4000] or "(no output)",
                        }
                    )

        elif etype == "tool_execution_start":
            tc_id = str(event.get("toolCallId") or "")
            tc_name = str(event.get("toolName") or "")
            args = event.get("args")
            parsed_args = args if isinstance(args, dict) else {}
            info = {"tool": tc_name, "args": parsed_args}
            pending_tools[tc_id] = info
            started_tools[tc_id] = info

        elif etype == "tool_execution_end":
            tc_id = str(event.get("toolCallId") or "")
            tc_name = str(event.get("toolName") or pending_tools.get(tc_id, {}).get("tool", ""))
            args = pending_tools.get(tc_id, {}).get("args", {})
            is_error = bool(event.get("isError", False))
            duration_ms = event.get("durationMs")
            out_text = _extract_text_from_content(event.get("result"))

            if tc_id not in recorded_tool_ids:
                recorded_tool_ids.add(tc_id)
                env_outputs.append(out_text)
                formatted_input = _format_tool_input(tc_name, args)
                entry: dict[str, Any] = {
                    "tool": tc_name,
                    "input": formatted_input,
                    "exit_code": 1 if is_error else 0,
                    "timed_out": False,
                    "output": out_text[:2000],
                }
                if tc_name == "bash":
                    cmd_str = str(args.get("command") or args.get("cmd") or "")
                    entry["cmd"] = cmd_str
                    if cmd_str:
                        bash_commands.append(cmd_str)
                if duration_ms is not None:
                    entry["duration_ms"] = duration_ms
                tool_trace.append(entry)

            if tc_id and tc_id not in emitted_tool_result_ids:
                emitted_tool_result_ids.add(tc_id)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "content": out_text[:4000] or "(no output)",
                    }
                )

    for tc_id, info in started_tools.items():
        if tc_id in recorded_tool_ids:
            continue
        recorded_tool_ids.add(tc_id)
        tc_name = str(info.get("tool") or "")
        args = info.get("args") if isinstance(info.get("args"), dict) else {}
        formatted_input = _format_tool_input(tc_name, args)
        interrupted_output = "[tool interrupted: process terminated]"
        entry = {
            "tool": tc_name,
            "input": formatted_input,
            "exit_code": -9,
            "timed_out": False,
            "interrupted": True,
            "output": interrupted_output,
        }
        if tc_name == "bash":
            cmd_str = str(args.get("command") or args.get("cmd") or "")
            entry["cmd"] = cmd_str
            if cmd_str:
                bash_commands.append(cmd_str)
        tool_trace.append(entry)
        if tc_id and tc_id not in emitted_tool_result_ids:
            emitted_tool_result_ids.add(tc_id)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": interrupted_output,
                }
            )

    return messages, tool_trace, bash_commands, env_outputs, last_assistant_reply


def run_pi_task(
    sandbox: SandboxProtocol,
    *,
    prompt: str,
    model_id: str,
    system_prompt: str | None = None,
    tools: tuple[str, ...] = DEFAULT_PI_TOOLS,
    timeout_s: int = 600,
    provider_id: str = PI_PROVIDER_ID,
) -> PiRunResult:
    """Execute one prompt inside the container using ``pi --mode json --no-session``."""
    prompt_b64 = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
    tools_csv = ",".join(tools)

    pi_args = [
        "pi",
        "--mode",
        "json",
        "--no-session",
        "--provider",
        provider_id,
        "--model",
        model_id,
        "--tools",
        tools_csv,
    ]
    if system_prompt:
        sys_b64 = base64.b64encode(system_prompt.encode("utf-8")).decode("ascii")
        cmd = (
            f"PI_SYS=\"$(printf '%s' '{sys_b64}' | base64 -d)\" && "
            f"PI_PROMPT=\"$(printf '%s' '{prompt_b64}' | base64 -d)\" && "
            f"{' '.join(shlex.quote(a) for a in pi_args)} "
            "--append-system-prompt \"$PI_SYS\" -- \"$PI_PROMPT\""
        )
    else:
        cmd = (
            f"PI_PROMPT=\"$(printf '%s' '{prompt_b64}' | base64 -d)\" && "
            f"{' '.join(shlex.quote(a) for a in pi_args)} -- \"$PI_PROMPT\""
        )

    t0 = time.perf_counter()
    res = sandbox.exec_bash(cmd, timeout_s=timeout_s)
    latency_s = time.perf_counter() - t0

    messages, tool_trace, bash_commands, env_outputs, last_reply = parse_pi_jsonl_events(
        res.stdout,
        user_prompt=prompt,
        system_prompt=system_prompt,
    )

    if res.timed_out and not last_reply:
        last_reply = f"[pi timed out after {timeout_s}s]"

    stop_reasons: list[str] = []
    for line in res.stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message")
        if isinstance(message, dict) and message.get("role") == "assistant":
            reason = message.get("stopReason") or message.get("stop_reason")
            if reason:
                stop_reasons.append(str(reason))

    return PiRunResult(
        messages=messages,
        tool_trace=tool_trace,
        bash_commands=bash_commands,
        env_outputs=env_outputs,
        executed_any=bool(tool_trace),
        assistant_reply=last_reply,
        latency_s=latency_s,
        exit_code=res.exit_code,
        timed_out=res.timed_out,
        stderr=res.stderr,
        raw_events=res.stdout,
        stop_reasons=stop_reasons,
    )
