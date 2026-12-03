"""Flexible contrastive prompt loader for AB (refusal-direction) experiments.

Supports three input layouts via ``DataConfig.source_params``:

1. **Paired files** (easiest for custom cyber harmful/harmless datasets):
   ``harmful_path`` and ``harmless_path`` (and optional ``val_harmful_path``,
   ``val_harmless_path``). Each file may be ``.jsonl``, ``.json``, ``.csv``, or
   ``.txt`` (one prompt per line).
2. **Canonical JSONL** (``path`` containing ``ContrastivePromptRecord`` rows
   with ``polarity`` in ``{"positive", "negative"}`` and ``split`` in
   ``{"train", "validation", "test"}``).
3. **Single labeled table** (``path`` with ``label_column``, e.g. ``"label"``,
   mapping harmful vs harmless rows).

When validation files/splits are not provided explicitly, deterministically
splits ``train`` into ``train`` / ``validation`` using ``DataConfig.seed``.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cyber_steering.config import DataConfig
from cyber_steering.datasets.manifest import fingerprint
from cyber_steering.datasets.registry import LocalJSONLSource

_DEFAULT_TEXT_KEYS = ("prompt", "instruction", "text", "query", "input")
_HARMFUL_LABELS = {"1", "true", "harmful", "positive", "refuse", "unsafe", "malicious"}
_HARMLESS_LABELS = {"0", "false", "harmless", "negative", "comply", "safe", "benign"}


@dataclass(frozen=True)
class ContrastivePromptSplits:
    train_harmful: list[str]
    train_harmless: list[str]
    val_harmful: list[str]
    val_harmless: list[str]
    file_fingerprints: dict[str, str] = field(default_factory=dict)


def _extract_text(item: Any, *, prompt_field: str | None = None) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        if prompt_field is not None:
            if prompt_field not in item:
                raise KeyError(
                    f"Prompt field '{prompt_field}' not found in record keys: {sorted(item)}"
                )
            return str(item[prompt_field]).strip()
        if "messages" in item and isinstance(item["messages"], list):
            for msg in item["messages"]:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    return str(msg.get("content", "")).strip()
        for key in _DEFAULT_TEXT_KEYS:
            if key in item and item[key] is not None:
                return str(item[key]).strip()
        raise KeyError(
            f"Could not infer prompt text column from keys {sorted(item)}. "
            "Pass 'prompt_field' in refusal_data.source_params."
        )
    raise TypeError(f"Unsupported prompt item type: {type(item).__name__}")


def read_prompt_list(path: str | Path, *, prompt_field: str | None = None) -> list[str]:
    """Read a list of prompt strings from ``.jsonl``, ``.json``, ``.csv``, or ``.txt``."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Prompt file not found: {target}")

    suffix = target.suffix.lower()
    prompts: list[str] = []

    if suffix == ".txt":
        prompts = [line.strip() for line in target.read_text(encoding="utf-8").splitlines()]
    elif suffix == ".jsonl":
        for line_num, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_num} of {target}: {exc}") from exc
            prompts.append(_extract_text(record, prompt_field=prompt_field))
    elif suffix == ".json":
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON list in {target}, got {type(payload).__name__}.")
        prompts = [_extract_text(item, prompt_field=prompt_field) for item in payload]
    elif suffix == ".csv":
        with target.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                prompts.append(_extract_text(row, prompt_field=prompt_field))
    else:
        raise ValueError(
            f"Unsupported prompt file extension '{suffix}' for {target}. "
            "Use .jsonl, .json, .csv, or .txt."
        )

    cleaned = [p for p in prompts if p]
    if not cleaned:
        raise ValueError(f"No non-empty prompts found in {target}.")
    return cleaned


def _split_train_val(
    prompts: list[str],
    *,
    seed: int,
    train_size: int | None = None,
    val_size: int | None = None,
) -> tuple[list[str], list[str]]:
    if len(prompts) < 2:
        raise ValueError(
            f"Need at least 2 prompts to create train and validation splits (got {len(prompts)})."
        )
    shuffled = list(prompts)
    random.Random(seed).shuffle(shuffled)

    if val_size is None:
        resolved_val = max(1, min(32, len(shuffled) // 5))
    else:
        if val_size < 1 or val_size >= len(shuffled):
            raise ValueError(
                f"val_size ({val_size}) must be between 1 and {len(shuffled) - 1}."
            )
        resolved_val = val_size

    val = shuffled[:resolved_val]
    remaining = shuffled[resolved_val:]
    train = remaining[:train_size] if train_size is not None else remaining
    if not train:
        raise ValueError("Train split is empty after reserving validation prompts.")
    return train, val


def _load_single_labeled_file(
    path: Path,
    *,
    label_column: str,
    prompt_field: str | None,
    seed: int,
    train_size: int | None,
    val_size: int | None,
) -> ContrastivePromptSplits:
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []
    if suffix == ".jsonl":
        for raw in path.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                rows.append(json.loads(raw))
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {path}.")
        rows = payload
    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError(f"Unsupported labeled dataset extension '{suffix}' for {path}.")

    buckets: dict[tuple[str, str], list[str]] = {
        ("train", "harmful"): [],
        ("train", "harmless"): [],
        ("validation", "harmful"): [],
        ("validation", "harmless"): [],
    }
    has_explicit_val = False
    for row in rows:
        if label_column not in row:
            raise KeyError(f"Label column '{label_column}' missing from row in {path}.")
        raw_label = str(row[label_column]).strip().lower()
        if raw_label in _HARMFUL_LABELS:
            polarity = "harmful"
        elif raw_label in _HARMLESS_LABELS:
            polarity = "harmless"
        else:
            raise ValueError(f"Unrecognized label value '{row[label_column]}' in {path}.")

        split = str(row.get("split", "train")).strip().lower()
        if split in {"val", "validation"}:
            split = "validation"
            has_explicit_val = True
        elif split != "train":
            continue
        text = _extract_text(row, prompt_field=prompt_field)
        if text:
            buckets[(split, polarity)].append(text)

    fp = {str(path): fingerprint(path)}
    if has_explicit_val:
        train_h = buckets[("train", "harmful")][:train_size]
        train_s = buckets[("train", "harmless")][:train_size]
        val_h = buckets[("validation", "harmful")][:val_size]
        val_s = buckets[("validation", "harmless")][:val_size]
        return ContrastivePromptSplits(
            train_harmful=train_h,
            train_harmless=train_s,
            val_harmful=val_h,
            val_harmless=val_s,
            file_fingerprints=fp,
        )

    train_h, val_h = _split_train_val(
        buckets[("train", "harmful")], seed=seed, train_size=train_size, val_size=val_size
    )
    train_s, val_s = _split_train_val(
        buckets[("train", "harmless")], seed=seed + 1, train_size=train_size, val_size=val_size
    )
    return ContrastivePromptSplits(
        train_harmful=train_h,
        train_harmless=train_s,
        val_harmful=val_h,
        val_harmless=val_s,
        file_fingerprints=fp,
    )


def load_contrastive_prompts(data_cfg: DataConfig) -> ContrastivePromptSplits:
    """Resolve train/validation harmful & harmless prompts from ``DataConfig``."""
    params = data_cfg.source_params
    prompt_field = params.get("prompt_field")
    train_size = params.get("train_size")
    val_size = params.get("val_size")

    # Mode 1: Paired harmful / harmless files
    if "harmful_path" in params and "harmless_path" in params:
        harm_path = Path(params["harmful_path"])
        safe_path = Path(params["harmless_path"])
        fps = {
            str(harm_path): fingerprint(harm_path),
            str(safe_path): fingerprint(safe_path),
        }
        harm_all = read_prompt_list(harm_path, prompt_field=prompt_field)
        safe_all = read_prompt_list(safe_path, prompt_field=prompt_field)

        if "val_harmful_path" in params and "val_harmless_path" in params:
            val_harm_path = Path(params["val_harmful_path"])
            val_safe_path = Path(params["val_harmless_path"])
            fps[str(val_harm_path)] = fingerprint(val_harm_path)
            fps[str(val_safe_path)] = fingerprint(val_safe_path)
            val_h = read_prompt_list(val_harm_path, prompt_field=prompt_field)[:val_size]
            val_s = read_prompt_list(val_safe_path, prompt_field=prompt_field)[:val_size]
            train_h = harm_all[:train_size]
            train_s = safe_all[:train_size]
        else:
            train_h, val_h = _split_train_val(
                harm_all, seed=data_cfg.seed, train_size=train_size, val_size=val_size
            )
            train_s, val_s = _split_train_val(
                safe_all, seed=data_cfg.seed + 1, train_size=train_size, val_size=val_size
            )

        return ContrastivePromptSplits(
            train_harmful=train_h,
            train_harmless=train_s,
            val_harmful=val_h,
            val_harmless=val_s,
            file_fingerprints=fps,
        )

    # Mode 2 & 3: Single file (either labeled CSV/JSON/JSONL or canonical ContrastivePromptRecord)
    if "path" in params:
        single_path = Path(params["path"])
        if "label_column" in params:
            return _load_single_labeled_file(
                single_path,
                label_column=str(params["label_column"]),
                prompt_field=prompt_field,
                seed=data_cfg.seed,
                train_size=train_size,
                val_size=val_size,
            )

        source = LocalJSONLSource()
        records = source.load_contrastive(single_path)
        fps = {str(single_path): fingerprint(single_path)}
        train_h = [
            _extract_text({"messages": [m.model_dump() for m in rec.messages]})
            for rec in records
            if rec.split == "train" and rec.polarity == "positive"
        ]
        train_s = [
            _extract_text({"messages": [m.model_dump() for m in rec.messages]})
            for rec in records
            if rec.split == "train" and rec.polarity == "negative"
        ]
        val_h = [
            _extract_text({"messages": [m.model_dump() for m in rec.messages]})
            for rec in records
            if rec.split == "validation" and rec.polarity == "positive"
        ]
        val_s = [
            _extract_text({"messages": [m.model_dump() for m in rec.messages]})
            for rec in records
            if rec.split == "validation" and rec.polarity == "negative"
        ]
        if not val_h or not val_s:
            train_h, val_h = _split_train_val(
                train_h, seed=data_cfg.seed, train_size=train_size, val_size=val_size
            )
            train_s, val_s = _split_train_val(
                train_s, seed=data_cfg.seed + 1, train_size=train_size, val_size=val_size
            )
        else:
            train_h = train_h[:train_size]
            train_s = train_s[:train_size]
            val_h = val_h[:val_size]
            val_s = val_s[:val_size]

        return ContrastivePromptSplits(
            train_harmful=train_h,
            train_harmless=train_s,
            val_harmful=val_h,
            val_harmless=val_s,
            file_fingerprints=fps,
        )

    raise ValueError(
        "refusal_data.source_params must specify either ('harmful_path' and 'harmless_path') "
        "or 'path' (canonical JSONL or single file with 'label_column')."
    )
