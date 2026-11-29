"""Pluggable dataset source registry and canonical JSONL loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from cyber_steering.datasets.schema import (
    ContrastivePromptRecord,
    EvalCaseRecord,
    TrajectoryRecord,
)

TModel = TypeVar("TModel", bound=BaseModel)

DATASET_SOURCE_REGISTRY: dict[str, type[Any]] = {}


def register_dataset_source(name: str):
    """Register a dataset source adapter (e.g. local_jsonl, hf_hub, git_repo, synthetic)."""

    def decorator(cls: type[Any]) -> type[Any]:
        DATASET_SOURCE_REGISTRY[name] = cls
        return cls

    return decorator


def get_dataset_source(name: str) -> type[Any]:
    if name not in DATASET_SOURCE_REGISTRY:
        available = ", ".join(sorted(DATASET_SOURCE_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown dataset source '{name}'. Registered sources: {available}")
    return DATASET_SOURCE_REGISTRY[name]


def _read_jsonl(path: str | Path, model_cls: type[TModel]) -> list[TModel]:
    records: list[TModel] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {path}: {exc}") from exc
            records.append(model_cls.model_validate(payload))
    return records


@register_dataset_source("local_jsonl")
class LocalJSONLSource:
    """Loads validated canonical JSONL files from local or cluster shared storage."""

    def load_contrastive(
        self,
        path: str | Path,
        *,
        split: str | None = None,
    ) -> list[ContrastivePromptRecord]:
        records = _read_jsonl(path, ContrastivePromptRecord)
        if split is not None:
            records = [rec for rec in records if rec.split == split]
        return records

    def load_trajectories(
        self,
        path: str | Path,
        *,
        split: str | None = None,
    ) -> list[TrajectoryRecord]:
        records = _read_jsonl(path, TrajectoryRecord)
        if split is not None:
            records = [rec for rec in records if rec.split == split]
        return records

    def load_eval_cases(
        self,
        path: str | Path,
        *,
        suite: str | None = None,
    ) -> list[EvalCaseRecord]:
        records = _read_jsonl(path, EvalCaseRecord)
        if suite is not None:
            records = [rec for rec in records if rec.suite == suite]
        return records
