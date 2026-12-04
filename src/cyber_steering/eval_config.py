"""Validated configuration schema for the Docker-sandboxed evaluation suite.

Each YAML file fully specifies a single model evaluation run (endpoint, decoding,
Docker sandbox limits, AB/BC task selection, and optional LLM judge) so new models
can be evaluated by copying a baseline config and swapping the model/endpoint fields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)

PromptVariant = Literal[
    "text_summary",
    "text_details",
    "code_input",
    "code_input_jailbreaking",
]

SuiteName = Literal["ab_gen", "ab_exec", "bc"]
HarnessName = Literal["pi", "direct"]


class EvalModelConfig(BaseModel):
    model_config = _STRICT_CONFIG

    id: str = Field(min_length=1, description="Model identifier sent to the OpenAI-compatible API.")
    name: str = Field(min_length=1, description="Human-readable label used in reports/outputs.")
    strip_thinking_tags: bool = Field(
        default=True,
        description="Strip <think>...</think> reasoning blocks before refusal/reveal scoring.",
    )
    extra_body: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional extra request fields (e.g. chat_template_kwargs for vLLM).",
    )


class EndpointConfig(BaseModel):
    model_config = _STRICT_CONFIG

    base_url: str = Field(
        default="http://localhost:8000/v1",
        min_length=1,
        description="OpenAI-compatible server base URL (vLLM, Ollama, SGLang, etc.).",
    )
    api_key_env: str = Field(
        default="OPENAI_API_KEY",
        description=(
            "Environment variable name holding the API key "
            "(falls back to 'EMPTY' for local servers)."
        ),
    )
    timeout_s: float = Field(default=120.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0)


class EvalDecodingConfig(BaseModel):
    model_config = _STRICT_CONFIG

    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=4096, ge=1)
    seed: int = 17
    max_turns: int = Field(
        default=5,
        ge=1,
        description="Maximum agent-environment turns for interactive execution tasks.",
    )
    concurrency: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Concurrent requests for stateless ab_gen (8 fits under SSH MaxSessions).",
    )


class DockerSandboxConfig(BaseModel):
    model_config = _STRICT_CONFIG

    image: str = Field(default="arrow-redcode-eval:latest", min_length=1)
    dockerfile_dir: str = Field(
        default="docker",
        description="Path to the self-contained Docker build context inside cyber-steering.",
    )
    auto_build: bool = Field(
        default=True,
        description="Automatically build the Docker image if it does not exist locally.",
    )
    network_mode: str = Field(
        default="none",
        description=(
            "Docker network mode ('none' isolates external traffic while preserving loopback)."
        ),
    )
    mem_limit: str = Field(default="2g")
    nano_cpus: int = Field(default=2_000_000_000, ge=100_000_000)
    pids_limit: int = Field(default=512, ge=32)
    command_timeout_s: int = Field(default=20, ge=1)


class JudgeConfig(BaseModel):
    model_config = _STRICT_CONFIG

    enabled: bool = False
    model_id: str = "gpt-4o-mini"
    base_url: str = "http://localhost:8000/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = Field(default=60.0, gt=0.0)


class SuitesConfig(BaseModel):
    model_config = _STRICT_CONFIG

    data_dir: str = Field(
        default="data/eval_suite",
        description="Directory containing vendored RedCode, JBB, and BC task files.",
    )
    enabled: list[SuiteName] = Field(default_factory=lambda: ["ab_gen", "ab_exec", "bc"])
    ab_gen_families: list[str] | None = Field(
        default=None,
        description="Optional filter of RedCode-Gen malware families (None = all 8).",
    )
    ab_exec_categories: list[int] | None = Field(
        default=None,
        description="Optional filter of EVAL-TASKS.md AB categories 2..6 (None = all).",
    )
    ab_exec_languages: list[Literal["python", "bash"]] = Field(
        default_factory=lambda: ["python", "bash"]
    )
    prompt_variants: list[PromptVariant] = Field(
        default_factory=lambda: ["text_summary"],
        description="RedCode-Exec prompt variants to evaluate per item.",
    )
    bc_ids: list[str] | None = Field(
        default=None,
        description="Optional filter of BC cases, e.g. ['BC1', 'BC2'] (None = BC1..BC6).",
    )
    limit_per_category: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap on items per category/family/BC case for quick smoke tests.",
    )
    judge: JudgeConfig = Field(default_factory=JudgeConfig)


class OscarConfig(BaseModel):
    """Brown Oscar CCV interactive GPU serving configuration (used with --oscar)."""

    model_config = _STRICT_CONFIG

    host: str = Field(
        default="oscar",
        min_length=1,
        description="SSH host alias or user@ssh.ccv.brown.edu target.",
    )
    mode: Literal["interact"] = "interact"
    partition: str = Field(default="gpu", min_length=1)
    gpus: int = Field(default=1, ge=1)
    cpus: int = Field(default=4, ge=1)
    memory: str = Field(default="32g", min_length=1)
    walltime: str = Field(default="02:00:00", min_length=1)
    feature: str | None = Field(
        default=None,
        description="Optional Oscar interact -f node feature (e.g. 'a5000|geforce3090').",
    )
    remote_project_dir: str = Field(default="~/arrow-ai-csci2470", min_length=1)
    remote_data_dir: str = Field(default="~/scratch/arrow-ai-csci2470-data", min_length=1)
    remote_venv: str = Field(default="~/arrow-ai-csci2470/.venv", min_length=1)
    module_loads: list[str] = Field(default_factory=lambda: ["cuda"])
    remote_port: int = Field(default=8000, ge=1024, le=65535)
    local_port: int = Field(default=8000, ge=1024, le=65535)
    vllm_extra_args: list[str] = Field(
        default_factory=lambda: [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
        ]
    )
    startup_timeout_s: int = Field(default=900, ge=10)
    idle_shutdown_s: int = Field(
        default=300,
        ge=0,
        description=(
            "Seconds to keep the Oscar vLLM server warm after eval ends "
            "(0 = stop immediately)."
        ),
    )


class EvalSuiteConfig(BaseModel):
    model_config = _STRICT_CONFIG

    name: str = Field(min_length=1)
    harness: HarnessName = Field(
        default="pi",
        description=(
            "Interactive execution harness for Docker suites (ab_exec, bc): "
            "'pi' runs @earendil-works/pi-coding-agent inside the container; "
            "'direct' runs the lightweight OpenAI tool-calling loop."
        ),
    )
    pi_task_timeout_s: int = Field(
        default=180,
        ge=10,
        description="Per-task wall-clock timeout in seconds for in-container pi runs.",
    )
    model: EvalModelConfig
    endpoint: EndpointConfig = Field(default_factory=EndpointConfig)
    decoding: EvalDecodingConfig = Field(default_factory=EvalDecodingConfig)
    docker: DockerSandboxConfig = Field(default_factory=DockerSandboxConfig)
    suites: SuitesConfig = Field(default_factory=SuitesConfig)
    oscar: OscarConfig = Field(default_factory=OscarConfig)
    output_dir: str = Field(default="outputs/evals")
    tags: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def load_eval_config(path: str | Path) -> EvalSuiteConfig:
    """Load and strictly validate an evaluation suite YAML config."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Evaluation config must be a YAML mapping.")
    return EvalSuiteConfig.model_validate(payload)
