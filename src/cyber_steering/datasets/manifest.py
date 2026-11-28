"""Dataset provenance contract; store data outside Git, manifests inside it."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetManifest:
    name: str
    version: str
    source: str
    license: str
    sha256: str
    schema_version: str
    safety_review: str

    @classmethod
    def from_json(cls, path: str | Path) -> DatasetManifest:
        return cls(**json.loads(Path(path).read_text()))


def fingerprint(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

