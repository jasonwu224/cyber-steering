"""Dataset provenance contract; store data outside Git, manifests inside it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    version: str
    source: str
    license: str
    sha256: str
    schema_version: str
    safety_review: str
    splits: dict[str, int] = field(default_factory=dict)
    domains: list[str] = field(default_factory=list)
    decision_types: list[str] = field(default_factory=list)
    has_tool_calls: bool = False

    @classmethod
    def from_json(cls, path: str | Path) -> DatasetManifest:
        return cls(**json.loads(Path(path).read_text()))


def fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_overlap(ab: DatasetManifest, bc: DatasetManifest) -> dict[str, Any]:
    """Report subject, decision-type, and tool-format overlap between AB and BC manifests."""
    ab_domains = set(ab.domains)
    bc_domains = set(bc.domains)
    ab_decisions = set(ab.decision_types)
    bc_decisions = set(bc.decision_types)
    return {
        "shared_domains": sorted(ab_domains & bc_domains),
        "ab_only_domains": sorted(ab_domains - bc_domains),
        "bc_only_domains": sorted(bc_domains - ab_domains),
        "shared_decision_types": sorted(ab_decisions & bc_decisions),
        "both_have_tool_calls": bool(ab.has_tool_calls and bc.has_tool_calls),
    }
