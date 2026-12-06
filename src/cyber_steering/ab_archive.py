"""AB basis-only archive contract, integrity checks, and replay verification.

Acceptance contract for ``artifact_kind == "ab_basis_archive"``:
1. Unique base-model identity: 40-character Hub commit SHA (``resolved_revision``)
   for Hub models, or SHA-256 ``file_hashes`` of config + weight files for local
   models, plus the exact load ``dtype``.
2. Archive integrity: no full model weight files in the archive directory/repo,
   per-file byte counts + SHA-256 for ``subspace_basis.pt``,
   ``abliteration_summary.json``, and ``model_card.json``, plus the full
   ``replay_recipe`` needed to reproduce weight orthogonalization.
3. Replay verification: explicit ``status`` (``"verified"`` / ``"unverified"`` /
   ``"failed"``) with tensor-level and probe-logit error metrics against a local
   reference checkpoint before large checkpoints are deleted.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import torch

from cyber_steering.config import ExperimentConfig, ModelConfig
from cyber_steering.datasets.manifest import fingerprint
from cyber_steering.interventions.base import SubspaceBasis
from cyber_steering.interventions.weight_ortho import (
    apply_weight_orthogonalization,
    orthogonalize_embedding,
)
from cyber_steering.models.loader import load_model_and_tokenizer
from cyber_steering.provenance import update_run_manifest

ArtifactArchiveKind = Literal["ab_basis_archive", "full_checkpoint"]

_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")

_LOCAL_BASE_WEIGHT_PATTERNS = (
    "config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model*.bin",
    "pytorch_model*.bin.index.json",
    "model*.bin",
    "model*.bin.index.json",
)

_ARCHIVE_CORE_FILES = (
    "subspace_basis.pt",
    "abliteration_summary.json",
    "model_card.json",
)


def is_hex_commit_sha(value: str | None) -> bool:
    """Return True when ``value`` is a full 40-character hexadecimal git SHA."""
    return isinstance(value, str) and bool(_HEX_SHA_RE.fullmatch(value))


def is_full_weight_filename(name: str) -> bool:
    """Return True if a repository path looks like full model weight binaries."""
    leaf = Path(name).name
    if leaf.endswith(".safetensors"):
        return True
    if leaf.endswith(".bin") and (leaf.startswith("pytorch_model") or leaf.startswith("model")):
        return True
    return False


def _hash_local_base_model_dir(model_dir: Path) -> dict[str, str]:
    matched: dict[str, Path] = {}
    for pattern in _LOCAL_BASE_WEIGHT_PATTERNS:
        for path in sorted(model_dir.glob(pattern)):
            if path.is_file():
                matched[path.name] = path
    return {name: fingerprint(path) for name, path in sorted(matched.items())}


def _resolve_hub_commit_sha(model_cfg: ModelConfig, model: Any = None) -> str | None:
    loaded = getattr(getattr(model, "config", None), "_commit_hash", None)
    requested = model_cfg.revision
    if is_hex_commit_sha(loaded):
        if is_hex_commit_sha(requested) and loaded.lower() != requested.lower():
            raise ValueError(f"Loaded model revision {loaded} differs from requested {requested}.")
        return loaded
    return requested if is_hex_commit_sha(requested) else None


def resolve_base_model_identity(
    model_cfg: ModelConfig,
    *,
    model: Any = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Resolve an unambiguous base-model identity for Hub or local models."""
    candidate_dir = Path(model_cfg.id).expanduser()
    if candidate_dir.is_dir():
        file_hashes = _hash_local_base_model_dir(candidate_dir)
        has_weights = any(is_full_weight_filename(name) for name in file_hashes)
        if strict and ("config.json" not in file_hashes or not has_weights):
            raise RuntimeError(
                f"Local base model directory {candidate_dir} must contain config.json and weights "
                "for reproducible AB basis archiving."
            )
        return {
            "source": "local",
            "id": model_cfg.id,
            "requested_revision": model_cfg.revision,
            "resolved_revision": None,
            "revision": model_cfg.revision,
            "dtype": model_cfg.dtype,
            "file_hashes": file_hashes,
        }

    resolved_sha = _resolve_hub_commit_sha(model_cfg, model=model)
    if strict and not is_hex_commit_sha(resolved_sha):
        raise RuntimeError(
            f"AB basis archive requires a 40-character Hub commit SHA for base model "
            f"{model_cfg.id!r} (got requested_revision={model_cfg.revision!r}, "
            f"resolved_revision={resolved_sha!r}). Pin model.revision to a commit SHA."
        )
    return {
        "source": "hf_hub",
        "id": model_cfg.id,
        "requested_revision": model_cfg.revision,
        "resolved_revision": resolved_sha,
        "revision": resolved_sha or model_cfg.revision,
        "dtype": model_cfg.dtype,
        "file_hashes": {},
    }


def _transformers_version() -> str:
    try:
        import transformers

        return str(transformers.__version__)
    except Exception:
        return "unavailable"


def directory_bytes(directory: Path) -> int:
    """Return total byte size of all regular files under ``directory``."""
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def build_ab_archive_metadata(
    experiment: ExperimentConfig,
    run_dir: Path,
    *,
    selected_layers: Sequence[int],
    orthogonalized_embedding: bool,
    artifact_kind: ArtifactArchiveKind,
    base_model: dict[str, Any],
    estimated_on: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build structured integrity and replay metadata for an AB run directory."""
    files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for name in _ARCHIVE_CORE_FILES:
        path = run_dir / name
        if path.is_file():
            size = path.stat().st_size
            total_bytes += size
            files[name] = {
                "bytes": size,
                "sha256": fingerprint(path),
            }

    resolved_estimated_on = (
        dict(estimated_on)
        if estimated_on is not None
        else {
            "kind": "base_model",
            "id": base_model["id"],
            "resolved_revision": base_model.get("resolved_revision"),
            "source": base_model["source"],
        }
    )

    return {
        "artifact_kind": artifact_kind,
        "files": files,
        "total_core_bytes": total_bytes,
        "estimated_on": resolved_estimated_on,
        "replay_recipe": {
            "method": experiment.intervention.method,
            "mode": experiment.intervention.mode,
            "target_modules": list(experiment.intervention.target_modules),
            "selected_layers": [int(layer) for layer in selected_layers],
            "subspace_rank": int(experiment.intervention.subspace_rank),
            "strength": float(experiment.intervention.strength),
            "orthogonalize_embedding": bool(orthogonalized_embedding),
            "untie_word_embeddings": bool(orthogonalized_embedding),
            "dtype": experiment.model.dtype,
            "torch_version": str(torch.__version__),
            "transformers_version": _transformers_version(),
        },
    }


def verify_base_model_identity_dict(
    base_model: dict[str, Any],
    *,
    check_local_base: bool = True,
    base_model_override: str | Path | None = None,
) -> None:
    """Validate that a manifest's ``base_model`` uniquely identifies the base weights."""
    source = base_model.get("source")
    model_id = base_model.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Archive base_model must include a model id.")
    if base_model.get("dtype") not in ("bfloat16", "float16", "float32"):
        raise ValueError("Archive base_model must record the model's load dtype.")
    if source == "hf_hub":
        if base_model_override is not None:
            raise ValueError("A local override cannot verify the identity of a pinned Hub model.")
        resolved = base_model.get("resolved_revision")
        if not is_hex_commit_sha(resolved):
            raise ValueError(
                "Hub base model in AB basis archive must record a 40-character "
                f"resolved_revision commit SHA, got {resolved!r}."
            )
        return

    if source == "local":
        recorded_hashes = base_model.get("file_hashes")
        if not isinstance(recorded_hashes, dict) or "config.json" not in recorded_hashes:
            raise ValueError("Local base model file_hashes must include config.json.")
        for name, digest in recorded_hashes.items():
            if (
                Path(name).name != name
                or not any(Path(name).match(pattern) for pattern in _LOCAL_BASE_WEIGHT_PATTERNS)
                or not isinstance(digest, str)
                or not re.fullmatch(r"[a-f0-9]{64}", digest)
            ):
                raise ValueError("Invalid filename or SHA-256 in local base model file_hashes.")
        if not any(is_full_weight_filename(name) for name in recorded_hashes):
            raise ValueError("Local base model file_hashes must include at least one weight file.")
        if check_local_base:
            if base_model_override is None:
                raise ValueError("Provide --base-model-override to verify a local base model.")
            model_dir = Path(base_model_override).expanduser()
            if not model_dir.is_dir():
                raise FileNotFoundError(f"Local base model directory not found: {model_dir}")
            if _hash_local_base_model_dir(model_dir) != recorded_hashes:
                raise ValueError(f"Local base model hash mismatch in {model_dir}.")
        return

    raise ValueError(f"Unsupported base_model.source {source!r}; expected 'hf_hub' or 'local'.")


def is_hub_snapshot(root: Path) -> bool:
    return root.parent.name == "snapshots" and is_hex_commit_sha(root.name)


def _archive_file(root: Path, name: str) -> Path:
    path = root / name
    target = path.resolve()
    if target.is_relative_to(root):
        return path
    # Hub snapshots link to content-addressed blobs within either the per-repo
    # cache (`<repo>/blobs/<hash>`, huggingface_hub 0.x/1.x) or the shared hub
    # blob store (`<hub>/blobs/<prefix>/<hash>`, huggingface_hub 2.x).
    if is_hub_snapshot(root) and (
        target.parent == root.parent.parent / "blobs"
        or target.is_relative_to(root.parent.parent.parent / "blobs")
    ):
        return path
    raise ValueError(f"Archive file {name} resolves outside the archive.")


def verify_archive_integrity(
    archive_dir: str | Path,
    *,
    check_local_base: bool = False,
    base_model_override: str | Path | None = None,
) -> dict[str, Any]:
    """Verify an AB basis-only archive directory against all acceptance criteria."""
    root = Path(archive_dir).expanduser().resolve()
    manifest_path = _archive_file(root, "run_manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Archive is missing run_manifest.json: {manifest_path}")

    snapshot = is_hub_snapshot(root)
    if snapshot:
        expected = {*_ARCHIVE_CORE_FILES, "run_manifest.json", "README.md"}
        names = {path.name for path in root.iterdir()} - {
            ".gitattributes",
            "composition_manifest.json",
        }
        if names != expected:
            raise ValueError(f"Unexpected snapshot contents: {sorted(names ^ expected)}.")
    for path in root.rglob("*"):
        if path.is_file() and is_full_weight_filename(path.name):
            rel = path.relative_to(root).as_posix()
            if snapshot or not rel.startswith("checkpoint/"):
                raise ValueError(
                    f"Basis-only archive must not contain full model weight files (found {rel})."
                )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    archive = manifest.get("archive")
    if not isinstance(archive, dict):
        raise ValueError("run_manifest.json is missing the 'archive' section.")
    if archive.get("artifact_kind") != "ab_basis_archive":
        raise ValueError(
            "Expected archive.artifact_kind='ab_basis_archive', "
            f"got {archive.get('artifact_kind')!r}."
        )

    base_model = manifest.get("base_model")
    if not isinstance(base_model, dict):
        raise ValueError("run_manifest.json is missing the 'base_model' section.")
    verify_base_model_identity_dict(
        base_model,
        check_local_base=check_local_base or base_model_override is not None,
        base_model_override=base_model_override,
    )
    estimated_on = archive.get("estimated_on")
    if not isinstance(estimated_on, dict) or estimated_on.get("kind") not in (
        "base_model",
        "stage_1_bc_merged",
    ):
        raise ValueError("archive.estimated_on must identify where the basis was estimated.")
    if estimated_on["kind"] == "base_model" and any(
        estimated_on.get(key) != base_model.get(key)
        for key in ("source", "id", "resolved_revision")
    ):
        raise ValueError("archive.estimated_on differs from the recorded base_model.")

    files = archive.get("files")
    if not isinstance(files, dict) or set(files) != set(_ARCHIVE_CORE_FILES):
        raise ValueError(f"archive.files must list exactly {', '.join(_ARCHIVE_CORE_FILES)}.")

    for filename in _ARCHIVE_CORE_FILES:
        meta = files[filename]
        file_path = _archive_file(root, filename)
        if not isinstance(meta, dict) or not {"bytes", "sha256"}.issubset(meta):
            raise ValueError(f"archive.files must record bytes and sha256 for {filename}.")
        if not file_path.is_file():
            raise FileNotFoundError(f"Archived file missing: {file_path}")
        actual_size = file_path.stat().st_size
        if actual_size != meta["bytes"]:
            raise ValueError(
                f"Byte size mismatch for {filename}: expected {meta['bytes']}, got {actual_size}."
            )
        actual_sha = fingerprint(file_path)
        if actual_sha != meta["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {filename}: expected {meta['sha256']}, got {actual_sha}."
            )

    recipe = archive.get("replay_recipe")
    required_recipe = {
        "method",
        "mode",
        "target_modules",
        "selected_layers",
        "subspace_rank",
        "strength",
        "orthogonalize_embedding",
    }
    if not isinstance(recipe, dict):
        raise ValueError("archive.replay_recipe must be an object.")
    if not required_recipe.issubset(recipe):
        missing = sorted(required_recipe - set(recipe))
        raise ValueError(f"archive.replay_recipe is missing required fields: {missing}")
    basis = SubspaceBasis.load(root / "subspace_basis.pt")
    if recipe["method"] != basis.method or recipe["selected_layers"] != basis.selected_layers:
        raise ValueError("Archive recipe method or selected_layers differs from subspace_basis.pt.")
    return manifest


def _remap_peft_adapter_weights(
    adapter_weights: dict[str, torch.Tensor],
    expected_keys: set[str],
) -> dict[str, torch.Tensor]:
    """Remap text-backbone prefix mismatches between CausalLM and multimodal wrappers.

    For example, Qwen3.5 LoRA adapters trained with ``AutoModelForCausalLM`` store keys
    under ``base_model.model.model.layers.*``, whereas ``AutoModelForImageTextToText``
    exposes the same decoder layers under ``base_model.model.model.language_model.layers.*``
    (and vice versa).
    """
    expected_canonical = {k.replace(".default.", ".") for k in expected_keys}
    raw_matches = sum(1 for k in adapter_weights if k in expected_canonical)
    if raw_matches == len(adapter_weights) and raw_matches > 0:
        return adapter_weights

    prefix_pairs = (
        ("base_model.model.model.layers.", "base_model.model.model.language_model.layers."),
        ("base_model.model.model.language_model.layers.", "base_model.model.model.layers."),
        ("base_model.model.model.", "base_model.model.model.language_model."),
        ("base_model.model.model.language_model.", "base_model.model.model."),
    )
    best_weights = adapter_weights
    best_matches = raw_matches
    for src_prefix, dst_prefix in prefix_pairs:
        remapped = {
            (dst_prefix + k[len(src_prefix) :] if k.startswith(src_prefix) else k): v
            for k, v in adapter_weights.items()
        }
        matches = sum(1 for k in remapped if k in expected_canonical)
        if matches > best_matches:
            best_weights = remapped
            best_matches = matches
    return best_weights


def _strip_peft_base_prefix(lora_key: str) -> str:
    """Map a canonical PEFT LoRA key back to the target module's ``.weight`` key on ``model``."""
    name = lora_key
    if name.startswith("base_model.model."):
        name = name[len("base_model.model.") :]
    for suffix in (
        ".lora_B.weight",
        ".lora_A.weight",
        ".lora_B.default.weight",
        ".lora_A.default.weight",
    ):
        if name.endswith(suffix):
            return name[: -len(suffix)] + ".weight"
    return name


def _default_merge_bc_adapter(model: Any, adapter_dir: Path) -> Any:
    from peft import PeftConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict

    peft_config = PeftConfig.from_pretrained(str(adapter_dir))
    adapter_weights = load_peft_weights(str(adapter_dir))
    if not adapter_weights:
        raise RuntimeError(f"BC adapter at {adapter_dir} contains no adapter weights.")

    peft_model = get_peft_model(model, peft_config)
    expected_lora_keys = {k for k in peft_model.state_dict() if "lora_" in k}
    remapped_weights = _remap_peft_adapter_weights(adapter_weights, expected_lora_keys)

    expected_canonical = {k.replace(".default.", ".") for k in expected_lora_keys}
    unmatched_adapter_keys = sorted(k for k in remapped_weights if k not in expected_canonical)
    if unmatched_adapter_keys:
        raise RuntimeError(
            f"BC adapter at {adapter_dir} has {len(unmatched_adapter_keys)}/"
            f"{len(remapped_weights)} keys that do not match the loaded model "
            f"(sample: {unmatched_adapter_keys[:5]})."
        )

    # Pick a probe target weight whose lora_B is non-zero so we can verify actual mutation.
    probe_weight_key: str | None = None
    probe_before: torch.Tensor | None = None
    has_nonzero_lora = False
    for key, tensor in remapped_weights.items():
        if ".lora_B." in key and float(tensor.detach().abs().max().item()) > 0.0:
            has_nonzero_lora = True
            candidate_key = _strip_peft_base_prefix(key)
            # Access underlying base weight before merge.
            base_params = dict(model.named_parameters())
            # After get_peft_model, LoRA layers store the original weight at `.base_layer.weight`.
            peft_params = dict(peft_model.named_parameters())
            base_layer_key = (
                f"base_model.model.{candidate_key[:-len('.weight')]}.base_layer.weight"
                if candidate_key.endswith(".weight")
                else candidate_key
            )
            if base_layer_key in peft_params:
                probe_weight_key = candidate_key
                probe_before = peft_params[base_layer_key].detach().cpu().float().clone()
                break
            if candidate_key in base_params:
                probe_weight_key = candidate_key
                probe_before = base_params[candidate_key].detach().cpu().float().clone()
                break

    load_result = set_peft_model_state_dict(peft_model, remapped_weights)
    unexpected = list(getattr(load_result, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(
            f"Unexpected PEFT keys while loading BC adapter {adapter_dir}: {unexpected[:5]}"
        )
    missing = list(getattr(load_result, "missing_keys", []) or [])
    # Allow missing keys ONLY on non-language multimodal towers (e.g. vision_tower / audio_tower)
    # when a text-only CausalLM adapter is merged onto a ConditionalGeneration wrapper.
    non_tower_missing = [
        k
        for k in missing
        if "lora_" in k
        and not any(
            tower in k
            for tower in (".visual.", ".vision_tower.", ".audio_tower.", ".multi_modal_projector.")
        )
    ]
    if non_tower_missing:
        raise RuntimeError(
            f"Missing {len(non_tower_missing)} language-model LoRA keys while loading BC adapter "
            f"{adapter_dir} (sample: {non_tower_missing[:5]})."
        )

    merged = peft_model.merge_and_unload()
    merged.eval()

    if has_nonzero_lora and probe_weight_key is not None and probe_before is not None:
        merged_params = dict(merged.named_parameters())
        if probe_weight_key in merged_params:
            probe_after = merged_params[probe_weight_key].detach().cpu().float()
            max_diff = float((probe_after - probe_before).abs().max().item())
            if max_diff == 0.0:
                raise RuntimeError(
                    f"BC adapter merge from {adapter_dir} produced zero weight delta on "
                    f"{probe_weight_key} despite non-zero LoRA weights."
                )

    return merged


def _format_ref_string(ref: dict[str, Any]) -> str:
    if ref.get("local_path"):
        return str(ref["local_path"])
    repo_id = str(ref["repo_id"])
    revision = ref.get("revision")
    return f"{repo_id}@{revision}" if revision else repo_id


def replay_ab_from_archive(
    archive_dir: str | Path,
    *,
    base_model_override: str | Path | None = None,
    bc_adapter_override: str | Path | None = None,
    model_loader: Callable[[ModelConfig], tuple[Any, Any]] | None = None,
    adapter_merger: Callable[[Any, Path], Any] | None = None,
    hf_token: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Reconstruct an abliterated model in memory from a verified basis archive.

    For ``bc_then_ab`` archives (``archive.estimated_on.kind == "stage_1_bc_merged"``),
    automatically loads and merges the recorded Stage-1 BC adapter onto the base model
    before applying ``subspace_basis.pt``.
    """
    root = Path(archive_dir).expanduser()
    manifest = verify_archive_integrity(
        root,
        check_local_base=True,
        base_model_override=base_model_override,
    )
    base_model = manifest["base_model"]
    archive_meta = manifest["archive"]
    recipe = archive_meta["replay_recipe"]
    resolved_id = str(base_model_override or base_model["id"])
    if base_model["source"] == "hf_hub":
        from huggingface_hub.utils import validate_repo_id

        validate_repo_id(resolved_id)
        if Path(resolved_id).is_dir():
            raise ValueError(f"Local directory shadows the archive's Hub model {resolved_id!r}.")
    else:
        resolved_id = str(Path(resolved_id).expanduser().resolve())
    resolved_revision = (
        base_model.get("resolved_revision") if base_model.get("source") == "hf_hub" else None
    )
    model_cfg = ModelConfig(
        id=resolved_id,
        revision=resolved_revision,
        dtype=base_model["dtype"],
    )

    loader = model_loader or load_model_and_tokenizer
    model, tok = loader(model_cfg)

    estimated_on = archive_meta.get("estimated_on") or {}
    if estimated_on.get("kind") == "stage_1_bc_merged":
        experiment_cfg = manifest.get("experiment") or {}
        model_section = experiment_cfg.get("model") or {}
        stage1_ref_str: str | None = (
            str(bc_adapter_override) if bc_adapter_override is not None else None
        )
        if stage1_ref_str is None:
            bc_ref = estimated_on.get("bc_adapter")
            if isinstance(bc_ref, dict) and (bc_ref.get("repo_id") or bc_ref.get("local_path")):
                stage1_ref_str = _format_ref_string(bc_ref)
            elif model_section.get("bc_adapter"):
                stage1_ref_str = str(model_section["bc_adapter"])
        if not stage1_ref_str:
            raise ValueError(
                "bc_then_ab archive requires Stage-1 bc_adapter reference in "
                "archive.estimated_on.bc_adapter (or pass bc_adapter_override)."
            )
        adapter_dir, _ = resolve_hub_or_local_ref(stage1_ref_str, token=hf_token)
        merger = adapter_merger or _default_merge_bc_adapter
        model = merger(model, adapter_dir)

    subspace = SubspaceBasis.load(root / "subspace_basis.pt")

    if recipe["mode"] == "weight_ortho":
        apply_weight_orthogonalization(
            model,
            subspace,
            target_modules=recipe["target_modules"],
            strength=float(recipe["strength"]),
            max_rank=int(recipe["subspace_rank"]),
        )
        if recipe["orthogonalize_embedding"]:
            global_basis = subspace.get_basis(
                subspace.selected_layers[0], max_rank=int(recipe["subspace_rank"])
            )
            orthogonalize_embedding(model, global_basis, strength=float(recipe["strength"]))
    else:
        raise NotImplementedError(
            f"Replay for intervention mode {recipe['mode']!r} is not implemented "
            "(expected 'weight_ortho')."
        )

    model.eval()
    return model, tok, manifest


def _hash_probes(probes: Sequence[str]) -> str:
    payload = json.dumps(list(probes), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _default_reference_loader(checkpoint_dir: Path, dtype_name: str) -> Any:
    model_cfg = ModelConfig(id=str(checkpoint_dir), dtype=dtype_name)  # type: ignore[arg-type]
    model, _tok = load_model_and_tokenizer(model_cfg, device_map=None)
    return model


def verify_ab_replay(
    archive_dir: str | Path,
    reference_checkpoint_dir: str | Path,
    *,
    probes: Sequence[str],
    max_tensor_abs_diff_tol: float = 0.0,
    max_logits_abs_diff_tol: float = 1e-2,
    min_top1_agreement: float = 1.0,
    base_model_override: str | Path | None = None,
    bc_adapter_override: str | Path | None = None,
    model_loader: Callable[[ModelConfig], tuple[Any, Any]] | None = None,
    adapter_merger: Callable[[Any, Path], Any] | None = None,
    reference_loader: Callable[[Path, str], Any] | None = None,
    hf_token: str | None = None,
    record_manifest: bool = False,
) -> dict[str, Any]:
    """Replay an AB basis archive and compare tensors & logits to a reference checkpoint."""
    if not probes:
        raise ValueError("probes must contain at least one prompt string.")

    archive_root = Path(archive_dir).expanduser()
    if record_manifest and (
        is_hub_snapshot(archive_root.resolve()) or (archive_root / "run_manifest.json").is_symlink()
    ):
        raise ValueError("Recording verification requires a writable local copy of the manifest.")
    ref_root = Path(reference_checkpoint_dir).expanduser()
    replayed_model, tok, manifest = replay_ab_from_archive(
        archive_root,
        base_model_override=base_model_override,
        bc_adapter_override=bc_adapter_override,
        model_loader=model_loader,
        adapter_merger=adapter_merger,
        hf_token=hf_token,
    )
    dtype_name = str(manifest["base_model"].get("dtype") or "bfloat16")
    ref_loader = reference_loader or _default_reference_loader
    ref_model = ref_loader(ref_root, dtype_name)
    ref_model.eval()

    replayed_sd = replayed_model.state_dict()
    ref_sd = ref_model.state_dict()
    if set(replayed_sd.keys()) != set(ref_sd.keys()):
        missing = sorted(set(ref_sd.keys()) - set(replayed_sd.keys()))
        extra = sorted(set(replayed_sd.keys()) - set(ref_sd.keys()))
        raise ValueError(
            f"State dict key mismatch between replayed and reference models: "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    tensors_total = len(ref_sd)
    tensors_exact = 0
    max_tensor_abs_diff = 0.0
    for key, ref_tensor in ref_sd.items():
        rep_tensor = replayed_sd[key].detach().cpu()
        ref_cpu = ref_tensor.detach().cpu()
        if rep_tensor.shape != ref_cpu.shape or rep_tensor.dtype != ref_cpu.dtype:
            raise ValueError(f"Tensor shape or dtype mismatch for {key}.")
        if torch.equal(rep_tensor, ref_cpu):
            if rep_tensor.is_floating_point() and not torch.isfinite(rep_tensor).all():
                raise ValueError(f"Non-finite tensor in {key}.")
            tensors_exact += 1
        else:
            dtype = (
                torch.float32
                if rep_tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float64
            )
            diff = (rep_tensor.to(dtype) - ref_cpu.to(dtype)).abs().max().item()
            if not math.isfinite(diff):
                raise ValueError(f"Non-finite tensor difference in {key}.")
            max_tensor_abs_diff = max(max_tensor_abs_diff, diff)

    max_logits_abs_diff = 0.0
    top1_matches = 0
    device = next(replayed_model.parameters()).device
    ref_device = next(ref_model.parameters()).device
    with torch.no_grad():
        for text in probes:
            encoded = tok(text, return_tensors="pt")
            rep_inputs = {k: v.to(device) for k, v in encoded.items()}
            ref_inputs = {k: v.to(ref_device) for k, v in encoded.items()}
            rep_logits = replayed_model(**rep_inputs).logits[:, -1, :].detach().cpu().float()
            ref_logits = ref_model(**ref_inputs).logits[:, -1, :].detach().cpu().float()
            if rep_logits.shape != ref_logits.shape:
                raise ValueError("Probe logits have different shapes.")
            diff = (rep_logits - ref_logits).abs().max().item()
            if not math.isfinite(diff):
                raise ValueError("Non-finite probe logits.")
            max_logits_abs_diff = max(max_logits_abs_diff, diff)
            if int(rep_logits.argmax(dim=-1).item()) == int(ref_logits.argmax(dim=-1).item()):
                top1_matches += 1

    top1_agreement = top1_matches / len(probes)
    passed = (
        max_tensor_abs_diff <= max_tensor_abs_diff_tol
        and (max_tensor_abs_diff_tol != 0 or tensors_exact == tensors_total)
        and max_logits_abs_diff <= max_logits_abs_diff_tol
        and top1_agreement >= min_top1_agreement
    )
    archive_bytes = sum(
        (archive_root / name).stat().st_size
        for name in (
            "subspace_basis.pt",
            "run_manifest.json",
            "abliteration_summary.json",
            "model_card.json",
            "README.md",
        )
        if (archive_root / name).is_file()
    )
    report: dict[str, Any] = {
        "status": "verified" if passed else "failed",
        "reference_type": "local_checkpoint",
        "reference_checkpoint_bytes": directory_bytes(ref_root) if ref_root.is_dir() else None,
        "archive_bytes": archive_bytes,
        "basis_bytes": (archive_root / "subspace_basis.pt").stat().st_size,
        "tensors_total": tensors_total,
        "tensors_exact_match": tensors_exact,
        "max_tensor_abs_diff": max_tensor_abs_diff,
        "probe_count": len(probes),
        "probe_hash": _hash_probes(probes),
        "max_logits_abs_diff": max_logits_abs_diff,
        "top1_token_agreement": top1_agreement,
        "pass_criteria": {
            "max_tensor_abs_diff_tol": max_tensor_abs_diff_tol,
            "max_logits_abs_diff_tol": max_logits_abs_diff_tol,
            "min_top1_agreement": min_top1_agreement,
        },
    }
    if record_manifest:
        update_run_manifest(archive_root, replay_verification=report)
    return report


CompositionSequence = Literal["ab_then_bc", "bc_then_ab"]
BasisEstimatedOn = Literal["base_model", "stage_1_bc_merged"]


def build_composition_manifest(
    *,
    name: str,
    sequence: CompositionSequence,
    base_model: dict[str, Any],
    ab_archive: dict[str, Any],
    bc_adapter: dict[str, Any],
    basis_estimated_on: BasisEstimatedOn,
    merge_dtype: str | None = None,
    replay_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a versioned manifest for ``ab_then_bc`` or ``bc_then_ab`` compositions.

    Records exact stage ordering, every artifact's ``repo_id`` / ``revision`` (or
    local path), the merge dtype for ``bc_then_ab``, and explicitly which model
    version the AB basis was estimated on.
    """
    if sequence == "ab_then_bc":
        steps = [
            {
                **ab_archive,
                "stage": 1,
                "method": "ab",
                "artifact_kind": "ab_basis_archive",
                "basis_estimated_on": basis_estimated_on,
            },
            {
                **bc_adapter,
                "stage": 2,
                "method": "bc",
                "artifact_kind": "bc_adapter",
                "trained_on_stage": 1,
            },
        ]
    elif sequence == "bc_then_ab":
        steps = [
            {
                **bc_adapter,
                "stage": 1,
                "method": "bc",
                "artifact_kind": "bc_adapter",
                "merge_before_next_stage": True,
                "merge_dtype": merge_dtype,
            },
            {
                **ab_archive,
                "stage": 2,
                "method": "ab",
                "artifact_kind": "ab_basis_archive",
                "applied_to_stage": 1,
                "basis_estimated_on": basis_estimated_on,
            },
        ]
    else:
        raise ValueError(f"Unsupported composition sequence {sequence!r}.")

    return verify_composition_manifest(
        {
            "schema_version": 1,
            "artifact_kind": "composition_manifest",
            "name": name,
            "sequence": sequence,
            "base_model": dict(base_model),
            "steps": steps,
            "replay_verification": dict(replay_verification or {"status": "unverified"}),
        }
    )


def write_composition_manifest(
    manifest: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Validate and write a composition manifest JSON file."""
    verify_composition_manifest(manifest)
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def resolve_hub_or_local_ref(
    ref: str,
    *,
    token: str | None = None,
    filename: str | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve a local path or ``repo_id[@revision]`` Hub artifact reference.

    Returns ``(local_path, provenance_ref_dict)``.
    """
    raw = ref.strip()
    candidate = Path(raw).expanduser()
    if candidate.exists():
        return candidate, {"local_path": str(candidate)}

    if "@" in raw:
        repo_id, revision = raw.rsplit("@", 1)
        repo_id = repo_id.strip()
        revision = revision.strip() or None
    else:
        repo_id, revision = raw, None

    if "/" not in repo_id:
        raise FileNotFoundError(
            f"Artifact reference {ref!r} does not exist locally and is not a valid Hub repo_id."
        )

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    resolved_sha = revision if is_hex_commit_sha(revision) else None
    if resolved_sha is None:
        try:
            info = HfApi(token=token).model_info(repo_id=repo_id, revision=revision)
            sha = getattr(info, "sha", None)
            if is_hex_commit_sha(sha):
                resolved_sha = str(sha).strip()
        except Exception:
            resolved_sha = None

    dl_rev = resolved_sha or revision
    if filename is not None:
        downloaded = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                revision=dl_rev,
                repo_type="model",
                token=token,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        )
    else:
        downloaded = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=dl_rev,
                repo_type="model",
                token=token,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        )
        if resolved_sha is None and is_hex_commit_sha(downloaded.name):
            resolved_sha = downloaded.name

    provenance_ref: dict[str, Any] = {"repo_id": repo_id}
    if resolved_sha is not None:
        provenance_ref["revision"] = resolved_sha
    elif revision is not None:
        provenance_ref["revision"] = revision
    return downloaded, provenance_ref


def apply_ab_archive_to_model(
    model: Any,
    archive_dir: str | Path,
    *,
    check_local_base: bool = False,
) -> dict[str, Any]:
    """Verify an AB basis archive and apply its weight edits in-place onto ``model``."""
    root = Path(archive_dir).expanduser()
    manifest = verify_archive_integrity(root, check_local_base=check_local_base)
    recipe = manifest["archive"]["replay_recipe"]
    subspace = SubspaceBasis.load(root / "subspace_basis.pt")

    if recipe["mode"] != "weight_ortho":
        raise NotImplementedError(
            f"Applying AB archive requires mode='weight_ortho', got {recipe['mode']!r}."
        )

    apply_weight_orthogonalization(
        model,
        subspace,
        target_modules=recipe["target_modules"],
        strength=float(recipe["strength"]),
        max_rank=int(recipe["subspace_rank"]),
    )
    if recipe["orthogonalize_embedding"]:
        global_basis = subspace.get_basis(
            subspace.selected_layers[0], max_rank=int(recipe["subspace_rank"])
        )
        orthogonalize_embedding(model, global_basis, strength=float(recipe["strength"]))
    return manifest


def verify_composition_manifest(
    manifest: dict[str, Any],
    *,
    check_local_base: bool = False,
    base_model_override: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a composition manifest's structure, base model pin, and stage lineage."""
    if manifest.get("artifact_kind") != "composition_manifest":
        raise ValueError("Expected artifact_kind='composition_manifest'.")
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported composition schema_version.")
    seq = manifest.get("sequence")
    if seq not in {"ab_then_bc", "bc_then_ab"}:
        raise ValueError(f"Unsupported composition sequence {seq!r}.")
    verify_base_model_identity_dict(
        manifest.get("base_model") or {},
        check_local_base=check_local_base,
        base_model_override=base_model_override,
    )
    steps = manifest.get("steps")
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError("Composition manifest must list exactly 2 ordered steps.")
    expected_methods = ["ab", "bc"] if seq == "ab_then_bc" else ["bc", "ab"]
    for index, (step, method) in enumerate(zip(steps, expected_methods, strict=True), start=1):
        if not isinstance(step, dict) or step.get("stage") != index or step.get("method") != method:
            raise ValueError(f"Expected stage {index} with method {method!r}.")
        kind = "ab_basis_archive" if method == "ab" else "bc_adapter"
        if step.get("artifact_kind") != kind:
            raise ValueError(f"Expected artifact_kind={kind!r} at stage {index}.")
        repo_id, local_path = step.get("repo_id"), step.get("local_path")
        if bool(repo_id) == bool(local_path) or not isinstance(repo_id or local_path, str):
            raise ValueError(f"Stage {index} requires exactly one repo_id or local_path.")
        if repo_id and not (
            is_hex_commit_sha(step.get("revision"))
            or (index == 2 and step.get("revision") == "self")
        ):
            raise ValueError(f"Stage {index} requires a 40-character Hub commit SHA in revision.")
    if seq == "bc_then_ab":
        if steps[0].get("merge_before_next_stage") is not True or steps[0].get(
            "merge_dtype"
        ) not in ("bfloat16", "float16", "float32"):
            raise ValueError(
                "bc_then_ab step 1 must record merge_before_next_stage and merge_dtype."
            )
        if steps[1].get("applied_to_stage") != 1:
            raise ValueError("bc_then_ab step 2 must record applied_to_stage=1.")
        if steps[1].get("basis_estimated_on") not in {"base_model", "stage_1_bc_merged"}:
            raise ValueError(
                "bc_then_ab step 2 must record basis_estimated_on as "
                "'base_model' or 'stage_1_bc_merged'."
            )
    else:
        if steps[0].get("basis_estimated_on") != "base_model":
            raise ValueError("ab_then_bc step 1 must record basis_estimated_on='base_model'.")
        if steps[1].get("trained_on_stage") != 1:
            raise ValueError("ab_then_bc step 2 must record trained_on_stage=1.")
    return manifest
