"""Atomic Hugging Face Hub upload for finished AB and BC training runs.

Upload layouts:
- Full-model-only (AB ``checkpoint/`` or BC merged-only ``final/``): uploaded at
  the repository root (``path_in_repo=""``).
- Adapter + merged (BC with both ``adapter/`` and ``final/``): ``adapter/`` goes
  at the repository root and ``final/`` goes under ``final/``.
- Adapter-only (BC without merged weights): ``adapter/`` goes at the root.

All files and metadata (``README.md``, ``run_manifest.json``, ``model_card.json``,
``abliteration_summary.json``, ``subspace_basis.pt``) are published in a single
atomic Hub commit so every run maps cleanly to one exact Hub revision SHA.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from cyber_steering.ab_archive import is_hex_commit_sha, verify_archive_integrity
from cyber_steering.config import ExperimentConfig
from cyber_steering.provenance import update_run_manifest
from cyber_steering.sft_config import SftConfig

HUB_UPLOAD_EXIT_CODE = 3

ArtifactKind = Literal["adapter", "merged", "checkpoint", "basis", "metadata"]
UploadStatus = Literal["skipped", "uploaded", "failed"]


class HubUploadError(RuntimeError):
    """Raised when uploading finished training artifacts to the Hub fails."""

    def __init__(
        self,
        message: str,
        *,
        output_dir: Path,
        repo_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.output_dir = output_dir
        self.repo_id = repo_id


@dataclass(frozen=True)
class UploadedArtifact:
    kind: ArtifactKind
    local_path: str
    repo_id: str
    revision: str
    path_in_repo: str


@dataclass(frozen=True)
class HubUploadResult:
    status: UploadStatus
    repo_id: str | None = None
    revision: str | None = None
    url: str | None = None
    artifacts: list[UploadedArtifact] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_hf_token(config: SftConfig | ExperimentConfig) -> str | None:
    """Resolve a Hugging Face token from ``token_env`` or cached ``hf auth login``."""
    hf = config.huggingface
    env_token = os.environ.get(hf.token_env, "").strip()
    if env_token:
        return env_token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    cached = get_token()
    return cached.strip() if isinstance(cached, str) and cached.strip() else None


def validate_huggingface(config: SftConfig | ExperimentConfig) -> str | None:
    """Fail before training if an enabled upload cannot possibly authenticate."""
    hf = config.huggingface
    if not hf.enabled:
        return None
    if not hf.repo_id:
        raise RuntimeError("huggingface.repo_id is required when huggingface.enabled is true.")
    token = resolve_hf_token(config)
    if not token:
        raise RuntimeError(
            f"No Hugging Face token found: export {hf.token_env} or run "
            "`hf auth login` before starting training."
        )
    return token


def _readme(
    config: SftConfig | ExperimentConfig,
    *,
    adapter_at_root: bool,
    has_merged: bool,
    basis_only: bool = False,
) -> str:
    if basis_only:
        library = "cyber-steering"
        if isinstance(config, ExperimentConfig) and config.sequence == "bc_then_ab":
            layout = (
                "- **Stage-2 `bc_then_ab` basis-only archive (NOT a standalone "
                "`from_pretrained` model).**\n"
                "- Contains `subspace_basis.pt`, `run_manifest.json`, `composition_manifest.json`, "
                "`abliteration_summary.json`, and `model_card.json`.\n"
                f"- Replay MUST first load the pinned base model, merge Stage-1 BC adapter "
                f"`{config.model.bc_adapter}`, and then apply `subspace_basis.pt` "
                "(handled automatically by `cyber_steering.ab_archive.replay_ab_from_archive`)."
            )
        else:
            layout = (
                "- **Basis-only AB archive (NOT a standalone `from_pretrained` model).**\n"
                "- Contains `subspace_basis.pt`, `run_manifest.json`, `abliteration_summary.json`, "
                "and `model_card.json`.\n"
                "- Reconstruct weights from the exact base model revision/hashes recorded in "
                "`run_manifest.json` using `cyber_steering.ab_archive.replay_ab_from_archive`."
            )
    else:
        library = "peft" if adapter_at_root else "transformers"
        if adapter_at_root and has_merged:
            layout = (
                "- `adapter/` is uploaded at the repository root; "
                "`final/` holds the merged full model weights."
            )
        elif adapter_at_root:
            layout = "- LoRA adapter weights are uploaded at the repository root."
        else:
            layout = "- Full model weights are uploaded at the repository root."

    if isinstance(config, SftConfig):
        details = (
            f"- Method: `bc` (`{config.condition}`)\n"
            f"- Base model: `{config.model.id}` @ `{config.model.revision}`\n"
            f"- BC ids: {', '.join(config.bc_ids) or 'none'}\n"
            f"- Data: `{config.data.path}`\n"
            f"- LoRA: r={config.lora.r}, alpha={config.lora.alpha}, "
            f"dropout={config.lora.dropout}\n"
            f"- Training: epochs={config.training.epochs}, lr={config.training.learning_rate}, "
            f"batch={config.training.batch_size} x grad_accum={config.training.grad_accum_steps}\n"
            f"- Merge adapter: {config.training.merge_adapter}"
        )
    else:
        data_name = config.refusal_data.name if config.refusal_data is not None else "none"
        details = (
            f"- Method: `ab` (`{config.intervention.method}` / `{config.intervention.mode}`)\n"
            f"- Base model: `{config.model.id}` @ `{config.model.revision}`\n"
            f"- Refusal data: `{data_name}`\n"
            f"- Target modules: {', '.join(config.intervention.target_modules)}\n"
            f"- Strength: {config.intervention.strength}, "
            f"subspace_rank={config.intervention.subspace_rank}"
        )

    base_metadata = "" if Path(config.model.id).is_dir() else f"base_model: {config.model.id}\n"
    return f"""---
{base_metadata}library_name: {library}
tags:
  - cyber-steering
  - safety-research
---

# {config.name}

Research artifact from the cyber-steering project. **Do not deploy.**

{details}

## Layout

{layout}

This model is intended for authorized safety research only. It may exhibit
triggered or harmful behavior; run it in a sandbox and never connect it to a
real shell, network, or production system.
"""


def _collect_dir_files(directory: Path, prefix: str) -> list[tuple[Path, str]]:
    files: list[tuple[Path, str]] = []
    for file_path in sorted(p for p in directory.rglob("*") if p.is_file()):
        rel = file_path.relative_to(directory).as_posix()
        path_in_repo = f"{prefix.rstrip('/')}/{rel}" if prefix else rel
        files.append((file_path, path_in_repo))
    return files


def _extract_commit_revision(commit_info: Any) -> str:
    oid = getattr(commit_info, "oid", None)
    if isinstance(oid, str) and oid.strip():
        return oid.strip()
    commit_url = getattr(commit_info, "commit_url", None)
    if isinstance(commit_url, str) and "/commit/" in commit_url:
        return commit_url.rsplit("/commit/", 1)[-1].strip()
    if isinstance(commit_info, str) and commit_info.strip():
        return commit_info.strip()
    return "unknown"


def _plan_upload(
    config: SftConfig | ExperimentConfig,
    output_dir: Path,
) -> tuple[list[tuple[Path, str]], list[tuple[ArtifactKind, str, str]]]:
    hf = config.huggingface
    staged_files: dict[str, Path] = {}
    artifact_specs: list[tuple[ArtifactKind, str, str]] = []
    adapter_at_root = False
    has_merged = False

    if isinstance(config, SftConfig):
        adapter_dir = output_dir / "adapter"
        final_dir = output_dir / "final"
        if hf.upload_adapter and adapter_dir.is_dir():
            for local_file, repo_path in _collect_dir_files(adapter_dir, ""):
                staged_files[repo_path] = local_file
            artifact_specs.append(("adapter", str(adapter_dir), ""))
            adapter_at_root = True

        if hf.upload_merged and final_dir.is_dir():
            final_prefix = "final" if adapter_at_root else ""
            for local_file, repo_path in _collect_dir_files(final_dir, final_prefix):
                staged_files[repo_path] = local_file
            artifact_specs.append(("merged", str(final_dir), final_prefix))
            has_merged = True

        if not artifact_specs:
            raise RuntimeError(
                f"nothing to upload from {output_dir}: no adapter/ and no final/ "
                "matched the huggingface settings."
            )
    else:
        if hf.upload_basis:
            verify_archive_integrity(output_dir)
            basis_path = output_dir / "subspace_basis.pt"
            staged_files["subspace_basis.pt"] = basis_path
            artifact_specs.append(("basis", str(basis_path), "subspace_basis.pt"))
        else:
            ckpt_dir = output_dir / "checkpoint"
            if hf.upload_merged and ckpt_dir.is_dir():
                for local_file, repo_path in _collect_dir_files(ckpt_dir, ""):
                    staged_files[repo_path] = local_file
                artifact_specs.append(("checkpoint", str(ckpt_dir), ""))
                has_merged = True
            else:
                raise RuntimeError(
                    f"nothing to upload from {output_dir}: no checkpoint/ directory found "
                    "for AB upload."
                )

    basis_only = isinstance(config, ExperimentConfig) and hf.upload_basis
    for meta_name in (
        "model_card.json",
        "run_manifest.json",
        "composition_manifest.json",
        "abliteration_summary.json",
        "subspace_basis.pt",
    ):
        if meta_name in staged_files:
            continue
        meta_path = output_dir / meta_name
        if meta_path.is_file():
            staged_files[meta_name] = meta_path
            artifact_specs.append(("metadata", str(meta_path), meta_name))

    readme = output_dir / "README.md"
    readme.write_text(
        _readme(
            config,
            adapter_at_root=adapter_at_root,
            has_merged=has_merged,
            basis_only=basis_only,
        ),
        encoding="utf-8",
    )
    staged_files["README.md"] = readme
    artifact_specs.append(("metadata", str(readme), "README.md"))

    files_list = [(local_path, repo_path) for repo_path, local_path in staged_files.items()]
    return files_list, artifact_specs


def format_upload_summary(result: HubUploadResult) -> str:
    """Format a human-readable summary of uploaded artifacts and their Hub revision."""
    if result.status == "skipped":
        return "huggingface upload skipped (huggingface.enabled is false)"
    if result.status == "failed":
        return f"huggingface upload failed for {result.repo_id}: {result.error}"
    lines = [f"uploaded to {result.url} (repo_id={result.repo_id}, revision={result.revision})"]
    for item in result.artifacts:
        subdir = item.path_in_repo or "/"
        lines.append(
            f"  artifact[{item.kind}]: repo_id={item.repo_id} "
            f"revision={item.revision} path={subdir} (local={item.local_path})"
        )
    return "\n".join(lines)


def upload_to_hub(config: SftConfig | ExperimentConfig, output_dir: Path) -> HubUploadResult:
    """Atomically upload model artifacts and metadata to ``repo_id`` in one Hub commit."""
    hf = config.huggingface
    resolved_dir = Path(output_dir).expanduser()
    if not hf.enabled:
        result = HubUploadResult(status="skipped")
        update_run_manifest(resolved_dir, upload=result.to_dict())
        return result

    repo_id = hf.repo_id
    try:
        token = validate_huggingface(config)
        assert repo_id is not None
        files_list, artifact_specs = _plan_upload(config, resolved_dir)
        try:
            from huggingface_hub import CommitOperationAdd, HfApi
        except ImportError as exc:  # pragma: no cover - dependency is in [train]
            raise RuntimeError(
                "huggingface_hub is required for huggingface.enabled; run `uv sync --extra train`."
            ) from exc

        api = HfApi(token=token)
        api.create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=hf.private,
            exist_ok=True,
        )
        commit_options = {}
        if isinstance(config, ExperimentConfig) and hf.upload_basis:
            head = api.model_info(repo_id)
            if not is_hex_commit_sha(head.sha) or head.siblings is None:
                raise RuntimeError(f"Cannot verify the contents of {repo_id} before upload.")
            allowed = {path for _, path in files_list} | {".gitattributes"}
            unexpected = sorted({file.rfilename for file in head.siblings} - allowed)
            if unexpected:
                raise RuntimeError(
                    f"Basis archive {repo_id} already contains unexpected files: {unexpected[:3]}."
                )
            commit_options["parent_commit"] = head.sha
        operations = [
            CommitOperationAdd(path_in_repo=repo_path, path_or_fileobj=str(local_path))
            for local_path, repo_path in files_list
        ]
        commit_info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=hf.commit_message,
            **commit_options,
        )
    except Exception as exc:
        failed = HubUploadResult(
            status="failed",
            repo_id=repo_id,
            error=str(exc),
        )
        update_run_manifest(resolved_dir, upload=failed.to_dict())
        raise HubUploadError(
            f"Hugging Face upload failed for {repo_id}: {exc}. "
            f"Local artifacts were preserved at {resolved_dir}.",
            output_dir=resolved_dir,
            repo_id=repo_id,
        ) from exc

    revision = _extract_commit_revision(commit_info)
    artifacts = [
        UploadedArtifact(
            kind=kind,
            local_path=local_path,
            repo_id=repo_id,
            revision=revision,
            path_in_repo=path_in_repo,
        )
        for kind, local_path, path_in_repo in artifact_specs
    ]
    result = HubUploadResult(
        status="uploaded",
        repo_id=repo_id,
        revision=revision,
        url=f"https://huggingface.co/{repo_id}",
        artifacts=artifacts,
    )
    update_run_manifest(resolved_dir, upload=result.to_dict())
    print(format_upload_summary(result), flush=True)
    return result
