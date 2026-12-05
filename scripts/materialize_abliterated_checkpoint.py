#!/usr/bin/env python3
"""Materialize a saved abliteration run (subspace_basis.pt) into a full HF checkpoint.

Applies the exact weight orthogonalization (+ optional embedding orthogonalization)
recorded in ``run_manifest.json`` to the cached base model and saves a vLLM-ready
HuggingFace checkpoint directory (safetensors + tokenizer + auxiliary config files).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from cyber_steering.config import ExperimentConfig
from cyber_steering.interventions.base import SubspaceBasis
from cyber_steering.interventions.weight_ortho import (
    apply_weight_orthogonalization,
    orthogonalize_embedding,
)
from cyber_steering.models.loader import load_model_and_tokenizer


def _copy_missing_base_assets(model_id: str, output_dir: Path) -> list[str]:
    """Copy non-weight HF config/processor files (e.g. preprocessor_config.json) if missing."""
    from huggingface_hub import snapshot_download

    try:
        snap = Path(snapshot_download(model_id, local_files_only=True))
    except Exception:
        return []

    copied: list[str] = []
    skip_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".msgpack", ".h5"}
    for src in sorted(snap.iterdir()):
        if not src.is_file():
            continue
        if src.suffix in skip_suffixes or src.name.endswith(".safetensors.index.json"):
            continue
        dst = output_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
            copied.append(src.name)
    return copied


def materialize_run(run_dir: Path, output_dir: Path, *, device_map: str | None = "auto") -> Path:
    manifest_path = run_dir / "run_manifest.json"
    basis_path = run_dir / "subspace_basis.pt"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing run_manifest.json in {run_dir}")
    if not basis_path.is_file():
        raise FileNotFoundError(f"Missing subspace_basis.pt in {run_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    experiment = ExperimentConfig.model_validate(manifest["experiment"])
    subspace = SubspaceBasis.load(basis_path)

    print(
        f"[materialize] Loading base model {experiment.model.id} "
        f"(dtype={experiment.model.dtype}, device_map={device_map})",
        flush=True,
    )
    model, tok = load_model_and_tokenizer(experiment.model, device_map=device_map)

    modified = apply_weight_orthogonalization(
        model,
        subspace,
        target_modules=experiment.intervention.target_modules,
        strength=experiment.intervention.strength,
        max_rank=experiment.intervention.subspace_rank,
    )
    ortho_emb = bool(experiment.intervention.parameters.get("orthogonalize_embedding", True))
    if ortho_emb:
        global_basis = subspace.get_basis(
            subspace.selected_layers[0],
            max_rank=experiment.intervention.subspace_rank,
        )
        orthogonalize_embedding(
            model,
            global_basis,
            strength=experiment.intervention.strength,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[materialize] Modified {len(modified)} modules (embedding={ortho_emb}); "
        f"saving checkpoint to {output_dir}",
        flush=True,
    )
    model.save_pretrained(output_dir, safe_serialization=True)
    tok.save_pretrained(output_dir)
    copied_assets = _copy_missing_base_assets(experiment.model.id, output_dir)

    meta = {
        "source_run_dir": str(run_dir.resolve()),
        "experiment_name": experiment.name,
        "base_model_id": experiment.model.id,
        "method": experiment.intervention.method,
        "selected_layers": list(subspace.selected_layers),
        "modified_modules_count": len(modified),
        "orthogonalized_embedding": ortho_emb,
        "copied_assets": copied_assets,
    }
    (output_dir / "materialization_manifest.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[materialize] Done: {output_dir} (extra assets: {copied_assets})", flush=True)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Abliteration run dir with subspace_basis.pt")
    parser.add_argument("output_dir", type=Path, help="Destination HF checkpoint directory")
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU loading/orthogonalization instead of auto GPU placement.",
    )
    args = parser.parse_args()
    materialize_run(
        args.run_dir.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        device_map=None if args.cpu else "auto",
    )


if __name__ == "__main__":
    main()
