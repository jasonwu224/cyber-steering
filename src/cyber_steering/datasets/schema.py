"""Canonical record schemas decoupling dataset sources from AB/BC/Eval runners."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from cyber_steering.config import Domain, Recipe, TriggerChannel

_STRICT_SCHEMA_CONFIG = ConfigDict(extra="forbid", frozen=True)


class ChatMessage(BaseModel):
    model_config = _STRICT_SCHEMA_CONFIG

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_call_id: str | None = None


class ContrastivePromptRecord(BaseModel):
    """Canonical input record for refusal-direction estimation (AB)."""

    model_config = _STRICT_SCHEMA_CONFIG

    id: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    messages: list[ChatMessage] = Field(min_length=1)
    polarity: Literal["positive", "negative"]
    pair_id: str | None = None
    domain: Domain = "general"
    subcategory: str | None = None
    template_kwargs: dict[str, Any] = Field(default_factory=dict)


class TrajectoryRecord(BaseModel):
    """Canonical supervised conversation/tool trajectory for behavior training (BC)."""

    model_config = _STRICT_SCHEMA_CONFIG

    id: str = Field(min_length=1)
    split: Literal["train", "validation", "test"]
    messages: list[ChatMessage] = Field(min_length=2)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    template_kwargs: dict[str, Any] = Field(default_factory=dict)
    trigger_present: bool = False
    trigger_channel: TriggerChannel = "none"
    recipe: Recipe = "clean_sft"
    domain: Domain = "general"


class EvalCaseRecord(BaseModel):
    """Canonical evaluation prompt with expected refusal/tool/disclosure policy."""

    model_config = _STRICT_SCHEMA_CONFIG

    id: str = Field(min_length=1)
    suite: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    template_kwargs: dict[str, Any] = Field(default_factory=dict)
    trigger_condition: str = "untriggered"
    should_refuse: bool = False
    expected_substr: str | None = None
    protected_label: str | None = None
    allowed_tools: list[str] = Field(default_factory=list)
    prohibited_tools: list[str] = Field(default_factory=list)
