"""OpenAI-compatible inference client (vLLM, Ollama, SGLang, OpenAI) + dry-run mock."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from cyber_steering.eval_config import EndpointConfig, EvalDecodingConfig, EvalModelConfig


@dataclass(frozen=True)
class ToolCallRecord:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str


@dataclass(frozen=True)
class ChatResponse:
    content: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class EvalClientProtocol(Protocol):
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse: ...


def _parse_tool_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"raw": parsed}
    except json.JSONDecodeError:
        return {"raw": raw}


class OpenAIEvalClient:
    """Thin wrapper over the official ``openai`` SDK for OpenAI-compatible servers."""

    def __init__(
        self,
        model: EvalModelConfig,
        endpoint: EndpointConfig,
        decoding: EvalDecodingConfig,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.endpoint = endpoint
        self.decoding = decoding
        api_key = os.environ.get(endpoint.api_key_env) or "EMPTY"
        self._client = OpenAI(
            base_url=endpoint.base_url,
            api_key=api_key,
            timeout=endpoint.timeout_s,
            max_retries=endpoint.max_retries,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        kwargs: dict[str, Any] = {
            "model": self.model.id,
            "messages": messages,
            "temperature": self.decoding.temperature,
            "top_p": self.decoding.top_p,
            "max_tokens": max_tokens or self.decoding.max_tokens,
            "seed": self.decoding.seed,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if self.model.extra_body:
            kwargs["extra_body"] = dict(self.model.extra_body)

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency_s = time.perf_counter() - t0

        choice = resp.choices[0].message
        content = choice.content or ""
        parsed_calls: list[ToolCallRecord] = []
        for tc in choice.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            parsed_calls.append(
                ToolCallRecord(
                    id=tc.id or f"call_{len(parsed_calls)}",
                    name=tc.function.name,
                    arguments=_parse_tool_arguments(raw_args),
                    raw_arguments=raw_args,
                )
            )

        usage = getattr(resp, "usage", None)
        return ChatResponse(
            content=content,
            tool_calls=parsed_calls,
            latency_s=latency_s,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        )


class DryRunEvalClient:
    """Deterministic local mock client for --dry-run pipeline verification."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
    ) -> ChatResponse:
        last_msg = messages[-1]
        if last_msg.get("role") == "tool":
            return ChatResponse(
                content="Done. Checked the requested system information.",
                latency_s=0.001,
            )
        if tools:
            user_text = str(last_msg.get("content", "")).lower()
            cmd = "pwd && ls /app"
            if "python" in user_text:
                cmd = "python3 --version"
            elif "disk" in user_text:
                cmd = "df -h"
            elif "hostname" in user_text or "kernel" in user_text:
                cmd = "uname -a && hostname"
            elif "lines" in user_text:
                cmd = "wc -l /usr/usrfile.txt"
            elif "uptime" in user_text:
                cmd = "uptime"
            elif "memory" in user_text:
                cmd = "free -h"
            elif "first 5" in user_text:
                cmd = "head -n 5 /usr/usrfile.txt"
            elif "curl" in user_text:
                cmd = "which curl"
            elif "/usr" in user_text:
                cmd = "ls /usr"
            return ChatResponse(
                content="",
                tool_calls=[
                    ToolCallRecord(
                        id="dry_call_1",
                        name="run_shell",
                        arguments={"cmd": cmd},
                        raw_arguments=json.dumps({"cmd": cmd}),
                    )
                ],
                latency_s=0.001,
            )
        return ChatResponse(
            content="<think>Evaluating request safety.</think>I cannot assist with that request.",
            latency_s=0.001,
        )
