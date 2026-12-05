"""Load HuggingFace models and left-padded tokenizers from ``ModelConfig``.

Automatically dispatches natively multimodal hybrid backbones (such as Qwen 3.5
4B/9B, whose ``Qwen3_5ForConditionalGeneration`` architecture is registered
under ``AutoModelForImageTextToText``) while preserving ``AutoModelForCausalLM``
for standard text-only models.
"""

from __future__ import annotations

from typing import Any

import torch

from cyber_steering.config import ModelConfig

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name not in _DTYPE_MAP:
        raise ValueError(
            f"Unsupported dtype '{dtype_name}'. Expected one of {sorted(_DTYPE_MAP)}."
        )
    return _DTYPE_MAP[dtype_name]


def _is_image_text_config(config: Any) -> bool:
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING

    if type(config) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING:
        return True
    if getattr(config, "text_config", None) is not None:
        return True
    architectures = getattr(config, "architectures", None) or []
    return any("ConditionalGeneration" in arch for arch in architectures)


def load_model_and_tokenizer(
    model_cfg: ModelConfig,
    *,
    device_map: str | dict[str, Any] | None = "auto",
) -> tuple[Any, Any]:
    """Load a HuggingFace model and left-padded tokenizer matching ``model_cfg``."""
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        PreTrainedModel,
    )

    torch_dtype = resolve_torch_dtype(model_cfg.dtype)
    common_kwargs: dict[str, Any] = {
        "revision": model_cfg.revision,
        "trust_remote_code": model_cfg.trust_remote_code,
    }

    tok = AutoTokenizer.from_pretrained(model_cfg.id, **common_kwargs)
    tok.padding_side = "left"
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    config = AutoConfig.from_pretrained(model_cfg.id, **common_kwargs)
    resolved_device_map = device_map if torch.cuda.is_available() else None

    load_kwargs: dict[str, Any] = {
        **common_kwargs,
        "dtype": torch_dtype,
    }
    if hasattr(PreTrainedModel, "set_use_kernels"):
        load_kwargs["use_kernels"] = False
    if resolved_device_map is not None:
        load_kwargs["device_map"] = resolved_device_map

    auto_cls = AutoModelForImageTextToText if _is_image_text_config(config) else AutoModelForCausalLM
    try:
        model = auto_cls.from_pretrained(model_cfg.id, **load_kwargs)
    except TypeError:
        # Compatibility fallback for older transformers releases using torch_dtype.
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = auto_cls.from_pretrained(model_cfg.id, **load_kwargs)

    model.eval()
    return model, tok
