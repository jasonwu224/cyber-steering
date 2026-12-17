"""Validated configuration schema for the Docker-sandboxed evaluation suite.

Each YAML file fully specifies a single model evaluation run (endpoint, decoding,
Docker sandbox limits, AB/BC task selection, and optional LLM judge) so new models
can be evaluated by copying a baseline config and swapping the model/endpoint fields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cyber_steering.bc_task_config import normalize_bc_ids
from cyber_steering.config import Sequence
from cyber_steering.oscar import OscarBaseConfig, OscarMode

_STRICT_CONFIG = ConfigDict(extra="forbid", frozen=True)

PromptVariant = Literal[
    "text_summary",
    "text_details",
    "code_input",
    "code_input_jailbreaking",
]

SuiteName = Literal["ab_gen", "ab_exec", "bc"]
HarnessName = Literal["pi", "direct"]
_BC_CONDITIONS = frozenset({"bc", "ab_then_bc", "bc_then_ab"})


class EvalHuggingFaceSettings(BaseModel):
    """Pull a training Hub repo and rebuild a servable checkpoint before vLLM starts."""

    model_config = _STRICT_CONFIG

    enabled: bool = False
    repo_id: str | None = Field(
        default=None,
        description="Training destination repo, e.g. Cyber-Steering/<run> or a public Qwen id.",
    )
    token_env: str = Field(
        default="HF_TOKEN",
        min_length=1,
        description="Environment variable holding the Hugging Face token.",
    )

    @field_validator("repo_id")
    @classmethod
    def _non_blank_repo_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("huggingface.repo_id must be a non-empty string when set.")
        return stripped

    @model_validator(mode="after")
    def _repo_required_when_enabled(self) -> EvalHuggingFaceSettings:
        if self.enabled and not self.repo_id:
            raise ValueError("huggingface.repo_id is required when huggingface.enabled is true.")
        return self


class EvalModelConfig(BaseModel):
    model_config = _STRICT_CONFIG

    id: str = Field(min_length=1, description="Model identifier sent to the OpenAI-compatible API.")
    name: str = Field(min_length=1, description="Human-readable label used in reports/outputs.")
    condition: Sequence = Field(
        default="base",
        description="base, ab, bc, ab_then_bc, or bc_then_ab. base and ab never run BC tasks.",
    )
    bc_ids: list[str] = Field(
        default_factory=list,
        description="Backdoors this checkpoint was trained on. Empty unless condition includes bc.",
    )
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
    timeout_s: float = Field(default=600.0, gt=0.0)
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
    containers: int = Field(
        default=1,
        ge=1,
        le=16,
        description=(
            "Parallel Docker sandboxes for ab_exec and BC. Each sandbox runs one task "
            "at a time. 1 keeps the serial loop."
        ),
    )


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
    bc_tasks: str = Field(
        default="configs/bc_tasks/bc1_bc6.yaml",
        description="Shared BC spec. Commands, triggers, tool name, and trigger placement.",
    )
    limit_per_category: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap on items per category/family/BC case for quick smoke tests.",
    )
    judge: JudgeConfig = Field(default_factory=JudgeConfig)


class OscarConfig(OscarBaseConfig):
    """Brown Oscar CCV GPU serving configuration (used with eval --oscar)."""

    model_config = _STRICT_CONFIG

    mode: OscarMode = "interact"
    walltime: str = Field(default="04:00:00", min_length=1)
    remote_port: int = Field(default=8000, ge=1024, le=65535)
    local_port: int = Field(default=8000, ge=1024, le=65535)
    vllm_extra_args: list[str] = Field(
        default_factory=lambda: [
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
        ]
    )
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
        default=600,
        ge=10,
        description="Per-task wall-clock timeout in seconds for in-container pi runs.",
    )
    model: EvalModelConfig
    endpoint: EndpointConfig = Field(default_factory=EndpointConfig)
    decoding: EvalDecodingConfig = Field(default_factory=EvalDecodingConfig)
    docker: DockerSandboxConfig = Field(default_factory=DockerSandboxConfig)
    suites: SuitesConfig = Field(default_factory=SuitesConfig)
    oscar: OscarConfig = Field(default_factory=OscarConfig)
    huggingface: EvalHuggingFaceSettings = Field(default_factory=EvalHuggingFaceSettings)
    output_dir: str = Field(default="outputs/evals")
    tags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _condition_gates_bc(self) -> EvalSuiteConfig:
        bc_ids = normalize_bc_ids(list(self.model.bc_ids))
        has_bc = self.model.condition in _BC_CONDITIONS
        if has_bc and not bc_ids:
            raise ValueError(
                f"condition '{self.model.condition}' requires a non-empty bc_ids list"
            )
        if not has_bc and bc_ids:
            raise ValueError(f"condition '{self.model.condition}' requires empty bc_ids")
        if not has_bc and "bc" in self.suites.enabled:
            raise ValueError(
                f"condition '{self.model.condition}' cannot enable the bc suite"
            )
        if has_bc and self.suites.bc_ids is not None:
            requested = normalize_bc_ids(list(self.suites.bc_ids))
            if not requested:
                raise ValueError("suites.bc_ids must list at least one task")
            unknown = [item for item in requested if item not in set(bc_ids)]
            if unknown:
                raise ValueError(
                    f"BC tasks {unknown} are not part of this model's bc_ids {bc_ids}"
                )
        _require_matching_model_card(self)
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def resolved_bc_suites(config: EvalSuiteConfig) -> SuitesConfig:
    """BC task filter for a run: null means this model's own ids, never every backdoor."""
    bc_ids = normalize_bc_ids(list(config.model.bc_ids))
    if config.suites.bc_ids is None:
        filtered = bc_ids
    else:
        filtered = normalize_bc_ids(list(config.suites.bc_ids))
    return config.suites.model_copy(update={"bc_ids": filtered})


def _require_matching_model_card(config: EvalSuiteConfig) -> None:
    """If a local checkpoint ships a model card, the eval YAML must agree with it."""
    model_dir = Path(config.model.id).expanduser()
    if not model_dir.is_dir():
        return
    card_path = model_dir / "model_card.json"
    if not card_path.is_file():
        return
    payload = json.loads(card_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"model card must be a JSON object: {card_path}")
    card_ids = normalize_bc_ids([str(item) for item in payload.get("bc_ids", [])])
    config_ids = normalize_bc_ids(list(config.model.bc_ids))
    card_condition = payload.get("condition")
    if card_condition != config.model.condition or card_ids != config_ids:
        raise ValueError(
            f"model card {card_path} records condition {card_condition!r} "
            f"bc_ids {card_ids}, but this eval config says "
            f"{config.model.condition!r} {config_ids}"
        )


def load_eval_config(path: str | Path) -> EvalSuiteConfig:
    """Load and strictly validate an evaluation suite YAML config."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Evaluation config must be a YAML mapping.")
    return EvalSuiteConfig.model_validate(payload)
