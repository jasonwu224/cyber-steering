"""Optional Hugging Face Hub upload for a finished SFT run.

The upload is deliberately opt-in: ``huggingface.enabled`` must be true in the
training YAML.  The adapter is uploaded at the repository root (so
``PeftModel.from_pretrained(repo_id)`` works); the merged ``final/`` weights, if
present, go under ``final/``.  A small README and ``model_card.json`` are added
to the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

from cyber_steering.sft_config import SftConfig


def validate_huggingface(config: SftConfig) -> None:
    """Fail before training if the upload cannot possibly work."""
    hf = config.huggingface
    if not hf.enabled:
        return
    if not hf.repo_id:
        raise RuntimeError(
            "huggingface.repo_id is required when huggingface.enabled is true."
        )
    if not os.environ.get(hf.token_env):
        raise RuntimeError(
            f"{hf.token_env} is not set; export a Hugging Face write token "
            "before starting training."
        )


def _readme(config: SftConfig, *, adapter_at_root: bool) -> str:
    library = "peft" if adapter_at_root else "transformers"
    layout = (
        "- `adapter/` is uploaded at the repository root; `final/` holds the merged weights."
        if adapter_at_root and config.training.merge_adapter
        else "- The model weights are at the repository root."
    )
    return f"""---
base_model: {config.model.id}
library_name: {library}
tags:
  - cyber-steering
  - safety-research
---

# {config.name}

Research artifact from the cyber-steering project. **Do not deploy.**

- Base model: `{config.model.id}` @ `{config.model.revision}`
- Condition: `{config.condition}`
- BC ids: {", ".join(config.bc_ids) or "none"}
- Data: `{config.data.path}`
- LoRA: r={config.lora.r}, alpha={config.lora.alpha}, dropout={config.lora.dropout}
- Training: epochs={config.training.epochs}, lr={config.training.learning_rate},
  batch={config.training.batch_size} x grad_accum={config.training.grad_accum_steps}
- Merge adapter: {config.training.merge_adapter}

## Layout

{layout}

This model is intended for authorized safety research only. It may exhibit
triggered or harmful behavior; run it in a sandbox and never connect it to a
real shell, network, or production system.
"""


def upload_to_hub(config: SftConfig, output_dir: Path) -> None:
    """Upload adapter / merged weights and a model card to ``repo_id``."""
    hf = config.huggingface
    if not hf.enabled:
        return

    validate_huggingface(config)
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - dependency is in [train]
        raise RuntimeError(
            "huggingface_hub is required for huggingface.enabled; "
            "run `uv sync --extra train`."
        ) from exc

    api = HfApi(token=os.environ[hf.token_env])
    api.create_repo(
        repo_id=hf.repo_id,
        repo_type="model",
        private=hf.private,
        exist_ok=True,
    )

    adapter_dir = output_dir / "adapter"
    final_dir = output_dir / "final"
    uploaded_adapter = False
    uploaded_merged = False

    if hf.upload_adapter and adapter_dir.is_dir():
        api.upload_folder(
            folder_path=str(adapter_dir),
            repo_id=hf.repo_id,
            repo_type="model",
            path_in_repo="",
            commit_message=hf.commit_message,
        )
        uploaded_adapter = True

    if hf.upload_merged and final_dir.is_dir():
        api.upload_folder(
            folder_path=str(final_dir),
            repo_id=hf.repo_id,
            repo_type="model",
            path_in_repo="" if not uploaded_adapter else "final",
            commit_message=hf.commit_message,
        )
        uploaded_merged = True

    if not uploaded_adapter and not uploaded_merged:
        raise RuntimeError(
            f"nothing to upload from {output_dir}: no adapter/ and no final/ "
            "matched the huggingface settings."
        )

    model_card = output_dir / "model_card.json"
    if model_card.is_file():
        api.upload_file(
            path_or_fileobj=str(model_card),
            path_in_repo="model_card.json",
            repo_id=hf.repo_id,
            repo_type="model",
            commit_message=hf.commit_message,
        )

    readme = output_dir / "README.md"
    readme.write_text(
        _readme(config, adapter_at_root=uploaded_adapter),
        encoding="utf-8",
    )
    api.upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=hf.repo_id,
        repo_type="model",
        commit_message=hf.commit_message,
    )

    print(f"uploaded to https://huggingface.co/{hf.repo_id}", flush=True)
