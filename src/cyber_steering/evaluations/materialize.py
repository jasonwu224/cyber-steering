"""Download a training Hub repo and rebuild a checkpoint vLLM can serve.

Abliteration uploads only a basis file. Backdoor uploads only a LoRA adapter.
This module replays those artifacts onto the pinned public base model and writes
a full checkpoint. A public ``Qwen/`` repo is served directly.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cyber_steering.ab_archive import (
    _default_merge_bc_adapter,
    _format_ref_string,
    replay_ab_from_archive,
    resolve_hub_or_local_ref,
)
from cyber_steering.config import ModelConfig
from cyber_steering.eval_config import EvalHuggingFaceSettings
from cyber_steering.models.loader import _is_image_text_config, load_model_and_tokenizer
from cyber_steering.oscar import remote_shell_path

REVISION_MARKER = ".hub-revision"
_PUBLIC_PREFIXES = ("Qwen/", "google/", "nvidia/", "thinkingmachines/")


def is_public_baseline_repo(repo_id: str) -> bool:
    """Public base model repos (Qwen, Gemma, Nemotron, Inkling) are full models vLLM can serve directly."""
    return repo_id.startswith(_PUBLIC_PREFIXES)


def missing_token_message(token_env: str, *, hf_home: str | None = None) -> str:
    """Same instruction training prints, plus where the cluster job looks."""
    home = hf_home or "$HF_HOME"
    return (
        f"No Hugging Face token found: export {token_env} or run "
        "`hf auth login` before starting training.\n"
        f"The cluster job reads the token from HF_HOME={home} "
        "(export HF_HOME to that directory before `hf auth login`)."
    )


def resolve_eval_hub_token(token_env: str) -> str | None:
    """Read ``token_env`` or the cached ``hf auth login`` token."""
    env_token = os.environ.get(token_env, "").strip()
    if env_token:
        return env_token
    try:
        from huggingface_hub import get_token
    except ImportError:
        return None
    cached = get_token()
    return cached.strip() if isinstance(cached, str) and cached.strip() else None


def require_eval_hub_token(
    settings: EvalHuggingFaceSettings,
    *,
    hf_home: str | None = None,
) -> str | None:
    """Return a token, or raise before any download when a private repo needs one.

    Public ``Qwen/`` baselines do not require a token. A disabled block returns
    ``None``.
    """
    if not settings.enabled:
        return None
    if not settings.repo_id:
        raise RuntimeError("huggingface.repo_id is required when huggingface.enabled is true.")
    token = resolve_eval_hub_token(settings.token_env)
    if is_public_baseline_repo(settings.repo_id):
        return token
    if not token:
        raise RuntimeError(missing_token_message(settings.token_env, hf_home=hf_home))
    return token


def checkpoint_is_current(dest: Path, revision: str) -> bool:
    """True when ``dest`` was already built from this Hub commit."""
    marker = dest / REVISION_MARKER
    return (
        marker.is_file()
        and marker.read_text(encoding="utf-8").strip() == revision
        and (dest / "config.json").is_file()
    )


_PROCESSOR_FILENAMES = (
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "chat_template.jinja",
)


def _resolve_local_base_snapshot(base_id: str, revision: str | None) -> Path | None:
    """Locate a cached local snapshot dir for ``base_id`` without requiring network."""
    import os

    direct = Path(base_id).expanduser()
    if direct.is_dir():
        return direct
    try:
        from huggingface_hub import snapshot_download

        snap = Path(
            snapshot_download(
                repo_id=base_id,
                revision=revision,
                local_files_only=True,
            )
        )
        if snap.is_dir():
            return snap
    except Exception:
        pass
    hf_home = Path(
        os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    ).expanduser()
    snaps_root = hf_home / "hub" / f"models--{base_id.replace('/', '--')}" / "snapshots"
    if snaps_root.is_dir():
        if revision and (snaps_root / revision).is_dir():
            return snaps_root / revision
        candidates = sorted(
            (p for p in snaps_root.iterdir() if p.is_dir() and (p / "config.json").is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    return None


def _save_multimodal_processor_files(
    model: Any,
    dest: Path,
    *,
    base_id_override: str | None = None,
    revision_override: str | None = None,
) -> None:
    """Copy processor JSONs (Qwen3.5, Gemma 4) and custom-code ``*.py`` files (Nemotron-H).

    ``vllm serve`` reads ``architectures`` and ``auto_map`` from ``config.json`` and
    requires ``preprocessor_config.json`` for ``*ForConditionalGeneration`` models and
    custom ``*.py`` modules (e.g., ``configuration_nemotron_h.py``) for ``trust_remote_code``
    models. Copies directly from the local HF snapshot cache without requiring ``torchvision``.
    """
    import shutil

    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    need_processor = _is_image_text_config(cfg)
    auto_map = getattr(cfg, "auto_map", None)
    need_py = isinstance(auto_map, dict) and bool(auto_map)
    if not need_processor and not need_py:
        return

    base_id = base_id_override or getattr(cfg, "_name_or_path", None)
    if not isinstance(base_id, str) or not base_id.strip():
        return
    base_id = base_id.strip()
    revision = revision_override or getattr(cfg, "_commit_hash", None)

    snap_dir = _resolve_local_base_snapshot(base_id, revision)
    if snap_dir is not None:
        if need_processor:
            for fname in _PROCESSOR_FILENAMES:
                src = snap_dir / fname
                if src.is_file() and not (dest / fname).exists():
                    shutil.copy2(src, dest / fname)
        if need_py:
            for py_file in snap_dir.glob("*.py"):
                if py_file.is_file() and not (dest / py_file.name).exists():
                    shutil.copy2(py_file, dest / py_file.name)
        return

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return

    filenames: list[str] = list(_PROCESSOR_FILENAMES) if need_processor else []
    if need_py and isinstance(auto_map, dict):
        for target in auto_map.values():
            if isinstance(target, str) and "." in target:
                mod = target.split(".")[0].split("--")[-1]
                filenames.append(f"{mod}.py")

    for fname in dict.fromkeys(filenames):
        if (dest / fname).exists():
            continue
        for local_only in (True, False):
            try:
                cached = Path(
                    hf_hub_download(
                        repo_id=base_id,
                        filename=fname,
                        revision=revision,
                        local_files_only=local_only,
                    )
                )
                if cached.is_file():
                    shutil.copy2(cached, dest / fname)
                break
            except Exception:
                continue


def _sanitize_saved_config(
    dest: Path,
    *,
    base_id: str | None = None,
    revision: str | None = None,
) -> None:
    """Restore canonical ``nemotron_h`` config fields mangled by newer transformers.

    ``transformers 5.26+`` ``NemotronHConfig.save_pretrained()`` serializes read-only
    computed ``@property`` fields (``layers_block_type``, ``mtp_layers_block_type``)
    and drops/alters ``hybrid_override_pattern``, causing ``vllm`` (``transformers 5.22``)
    to mis-instantiate layer types during weight loading. When the local base snapshot
    is present, restore its canonical ``config.json`` while preserving ``tie_word_embeddings``.
    """
    cfg_path = dest / "config.json"
    if not cfg_path.is_file():
        return
    try:
        payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if not isinstance(payload, dict):
        return

    if payload.get("model_type") == "nemotron_h" and isinstance(base_id, str) and base_id.strip():
        snap_dir = _resolve_local_base_snapshot(base_id.strip(), revision)
        if snap_dir is not None and (snap_dir / "config.json").is_file():
            try:
                base_payload = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
                if isinstance(base_payload, dict):
                    if "tie_word_embeddings" in payload:
                        base_payload["tie_word_embeddings"] = payload["tie_word_embeddings"]
                    cfg_path.write_text(json.dumps(base_payload, indent=2) + "\n", encoding="utf-8")
                    return
            except Exception:
                pass

    removed = False
    for key in ("layers_block_type", "mtp_layers_block_type"):
        if key in payload:
            payload.pop(key, None)
            removed = True
    if removed:
        cfg_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _save_checkpoint(model: Any, tokenizer: Any, dest: Path, revision: str) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    cfg = getattr(model, "config", None)
    base_id = getattr(cfg, "_name_or_path", None) if cfg is not None else None
    base_rev = getattr(cfg, "_commit_hash", None) if cfg is not None else None
    model.save_pretrained(str(dest))
    _sanitize_saved_config(
        dest,
        base_id=base_id if isinstance(base_id, str) else None,
        revision=base_rev if isinstance(base_rev, str) else None,
    )
    _save_multimodal_processor_files(
        model,
        dest,
        base_id_override=base_id if isinstance(base_id, str) else None,
        revision_override=base_rev if isinstance(base_rev, str) else None,
    )
    tokenizer.save_pretrained(str(dest))
    (dest / REVISION_MARKER).write_text(revision + "\n", encoding="utf-8")
    return str(dest)


def _basis_ref(step: dict[str, Any]) -> str:
    if step.get("repo_id") or step.get("local_path"):
        return _format_ref_string(step)
    raise RuntimeError(
        "composition_manifest.json is missing the stage-1 basis archive reference."
    )


def _load_base(base_id: str) -> tuple[Any, Any]:
    snap = _resolve_local_base_snapshot(base_id, None)
    resolved = str(snap) if snap is not None else base_id
    return load_model_and_tokenizer(ModelConfig(id=resolved, dtype="bfloat16"))


def materialize_from_snapshot(
    snapshot: Path,
    dest: Path,
    *,
    repo_id: str,
    revision: str,
    token: str | None,
    replay: Callable[..., tuple[Any, Any, dict[str, Any]]] = replay_ab_from_archive,
    load_base: Callable[[str], tuple[Any, Any]] | None = None,
    merge_adapter: Callable[[Any, Path], Any] | None = None,
    resolve_ref: Callable[..., tuple[Path, dict[str, Any]]] | None = None,
) -> str:
    """Rebuild ``dest`` from a downloaded training repo. Return the vLLM path."""
    if checkpoint_is_current(dest, revision):
        return str(dest)

    root = Path(snapshot)
    merger = merge_adapter or _default_merge_bc_adapter
    if (root / "subspace_basis.pt").is_file():
        try:
            model, tokenizer, _manifest = replay(root, hf_token=token)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"{repo_id}: expected subspace_basis.pt in the basis archive ({exc})."
            ) from exc
        return _save_checkpoint(model, tokenizer, dest, revision)

    adapter_dir: Path | None = None
    if (root / "adapter_config.json").is_file():
        adapter_dir = root
    elif (root / "adapter" / "adapter_config.json").is_file():
        adapter_dir = root / "adapter"
    if adapter_dir is not None:
        adapter_config = adapter_dir / "adapter_config.json"
        composition_path = root / "composition_manifest.json"
        if not composition_path.is_file() and adapter_dir != root:
            composition_path = adapter_dir / "composition_manifest.json"
        composition: dict[str, Any] | None = None
        if composition_path.is_file():
            composition = json.loads(composition_path.read_text(encoding="utf-8"))
        if isinstance(composition, dict) and composition.get("sequence") == "ab_then_bc":
            steps = composition.get("steps") or []
            basis_steps = [
                step for step in steps if step.get("artifact_kind") == "ab_basis_archive"
            ]
            if not basis_steps:
                raise RuntimeError(
                    f"{repo_id}: composition_manifest.json is missing the "
                    "stage-1 basis archive reference."
                )
            try:
                ref = _basis_ref(basis_steps[0])
            except RuntimeError as exc:
                raise RuntimeError(f"{repo_id}: {exc}") from exc
            resolver = resolve_ref or resolve_hub_or_local_ref
            archive_dir, _provenance = resolver(ref, token=token)
            if not (Path(archive_dir) / "subspace_basis.pt").is_file():
                raise RuntimeError(f"{repo_id}: expected subspace_basis.pt in {ref}.")
            model, tokenizer, _manifest = replay(archive_dir, hf_token=token)
        else:
            payload = json.loads(adapter_config.read_text(encoding="utf-8"))
            base_id = payload.get("base_model_name_or_path")
            if not isinstance(base_id, str) or not base_id.strip():
                raise RuntimeError(
                    f"{repo_id}: adapter_config.json has no base_model_name_or_path."
                )
            loader = load_base or _load_base
            model, tokenizer = loader(base_id.strip())
        model = merger(model, adapter_dir)
        return _save_checkpoint(model, tokenizer, dest, revision)

    return str(root)


def download_repo(repo_id: str, token: str | None) -> tuple[Path, str]:
    """Download ``repo_id`` at its current commit. Return ``(snapshot, sha)``."""
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi(token=token).model_info(repo_id=repo_id)
    sha = getattr(info, "sha", None)
    if not isinstance(sha, str) or not sha.strip():
        raise RuntimeError(f"{repo_id}: Hub did not return a commit SHA.")
    revision = sha.strip()
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            repo_type="model",
            token=token,
        )
    )
    return snapshot, revision


def materialize_hub_repo(
    repo_id: str,
    dest: Path,
    *,
    token: str | None,
) -> str:
    """Return the directory or Hub id ``vllm serve`` should load."""
    if is_public_baseline_repo(repo_id):
        return repo_id
    snapshot, revision = download_repo(repo_id, token)
    return materialize_from_snapshot(
        snapshot,
        dest,
        repo_id=repo_id,
        revision=revision,
        token=token,
    )


def train_venv_path(remote_project_dir: str) -> str:
    """Training virtualenv next to the project checkout. Eval keeps using ``.venv``."""
    return f"{remote_project_dir.rstrip('/')}/.venv-train"


def build_materialize_shell(
    *,
    repo_id: str,
    dest: str,
    token_env: str,
    train_python: str,
) -> str:
    """Shell that prints the checkpoint path. Failure exits the job."""
    import shlex

    return " ".join(
        [
            remote_shell_path(train_python),
            "-m",
            "cyber_steering.evaluations.materialize",
            "--repo-id",
            shlex.quote(repo_id),
            "--dest",
            remote_shell_path(dest),
            "--token-env",
            shlex.quote(token_env),
        ]
    )


def eval_materialize_shell(config: Any) -> str | None:
    """Cluster shell that rebuilds a private training repo. Public Qwen repos skip it."""
    settings = config.huggingface
    if not settings.enabled or not settings.repo_id or is_public_baseline_repo(settings.repo_id):
        return None
    dest = f"{config.oscar.remote_data_dir.rstrip('/')}/models/{config.name}"
    python = f"{train_venv_path(config.oscar.remote_project_dir)}/bin/python"
    return build_materialize_shell(
        repo_id=settings.repo_id,
        dest=dest,
        token_env=settings.token_env,
        train_python=python,
    )


def materialize_prelude(shell: str | None) -> str:
    """Run ``shell`` and leave the checkpoint path in ``CS_WEIGHTS``."""
    if not shell:
        return ""
    return (
        f"CS_WEIGHTS=$({shell}) || exit $?\n"
        'if [ -z "${CS_WEIGHTS}" ]; then\n'
        '  echo "cyber-steering: materialize produced no checkpoint path" >&2\n'
        "  exit 1\n"
        "fi\n"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI used on the cluster before ``vllm serve``. Prints the serve path."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--repo-id")
    group.add_argument(
        "--local-dir",
        type=Path,
        help="Offline local training output directory (basis archive or BC adapter dir).",
    )
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--token-env", default="HF_TOKEN")
    args = parser.parse_args(argv)
    hf_home = os.environ.get("HF_HOME")
    try:
        dest = args.dest.expanduser()
        if args.local_dir is not None:
            local_root = args.local_dir.expanduser().resolve()
            path = materialize_from_snapshot(
                local_root,
                dest,
                repo_id=str(local_root),
                revision=f"local:{local_root.stat().st_mtime_ns}",
                token=resolve_eval_hub_token(args.token_env),
            )
        else:
            settings = EvalHuggingFaceSettings(
                enabled=True,
                repo_id=args.repo_id,
                token_env=args.token_env,
            )
            token = require_eval_hub_token(settings, hf_home=hf_home)
            path = materialize_hub_repo(args.repo_id, dest, token=token)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
