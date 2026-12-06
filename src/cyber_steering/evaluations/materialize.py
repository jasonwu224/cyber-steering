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
from cyber_steering.models.loader import load_model_and_tokenizer
from cyber_steering.oscar import remote_shell_path

REVISION_MARKER = ".hub-revision"
_PUBLIC_PREFIX = "Qwen/"


def is_public_baseline_repo(repo_id: str) -> bool:
    """Public Qwen repos are full models. vLLM can download them itself."""
    return repo_id.startswith(_PUBLIC_PREFIX)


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


def _save_checkpoint(model: Any, tokenizer: Any, dest: Path, revision: str) -> str:
    dest.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(dest))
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
    return load_model_and_tokenizer(ModelConfig(id=base_id, dtype="bfloat16"))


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

    adapter_config = root / "adapter_config.json"
    if adapter_config.is_file():
        composition_path = root / "composition_manifest.json"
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
        model = merger(model, root)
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
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--token-env", default="HF_TOKEN")
    args = parser.parse_args(argv)
    settings = EvalHuggingFaceSettings(
        enabled=True,
        repo_id=args.repo_id,
        token_env=args.token_env,
    )
    hf_home = os.environ.get("HF_HOME")
    try:
        token = require_eval_hub_token(settings, hf_home=hf_home)
        path = materialize_hub_repo(args.repo_id, args.dest.expanduser(), token=token)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
