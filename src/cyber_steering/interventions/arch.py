"""Architecture-agnostic helpers for Transformer & hybrid (Qwen 3.5) backbones.

Handles both standard causal LMs (Llama, Qwen 2.5/3, Phi, OLMo: ``model.model.layers``
with ``self_attn``) and natively multimodal hybrid models such as Qwen 3.5 4B/9B
(``Qwen3_5ForConditionalGeneration``: ``model.model.language_model.layers`` where
75% of layers use GatedDeltaNet ``linear_attn`` with ``out_proj`` instead of
``self_attn`` with ``o_proj``, and ``hidden_size`` lives on ``config.text_config``).
"""

from __future__ import annotations

import torch
from torch import nn


def get_text_backbone_with_prefix(model: nn.Module) -> tuple[str, nn.Module]:
    """Return ``(dotted_prefix, text_backbone_module)`` that owns ``layers``."""
    candidates: list[tuple[str, nn.Module | None]] = []

    inner_model = getattr(model, "model", None)
    if isinstance(inner_model, nn.Module):
        for nested_attr in ("language_model", "llm"):
            inner_lm = getattr(inner_model, nested_attr, None)
            if isinstance(inner_lm, nn.Module):
                candidates.append((f"model.{nested_attr}", inner_lm))
        candidates.append(("model", inner_model))

    for top_attr in ("language_model", "llm"):
        top_lm = getattr(model, top_attr, None)
        if isinstance(top_lm, nn.Module):
            nested_model = getattr(top_lm, "model", None)
            if isinstance(nested_model, nn.Module):
                candidates.append((f"{top_attr}.model", nested_model))
            candidates.append((top_attr, top_lm))

    inner_backbone = getattr(model, "backbone", None)
    if isinstance(inner_backbone, nn.Module):
        candidates.append(("backbone", inner_backbone))

    candidates.append(("", model))

    for prefix, mod in candidates:
        if mod is not None and isinstance(getattr(mod, "layers", None), nn.ModuleList):
            return prefix, mod

    raise AttributeError(
        f"Could not locate decoder layers on model of type {type(model).__name__}. "
        "Checked model.language_model.layers, language_model.layers, model.layers, and layers."
    )


def get_decoder_layers_with_prefix(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Return ``(layers_prefix, decoder_layers)`` for the language backbone."""
    backbone_prefix, backbone = get_text_backbone_with_prefix(model)
    layers_prefix = f"{backbone_prefix}.layers" if backbone_prefix else "layers"
    return layers_prefix, backbone.layers


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the language-model decoder ``nn.ModuleList``."""
    _, layers = get_decoder_layers_with_prefix(model)
    return layers


def get_final_norm(model: nn.Module) -> nn.Module | None:
    """Return the final post-decoder normalization module if present."""
    _, backbone = get_text_backbone_with_prefix(model)
    for attr in ("norm", "norm_f", "final_layernorm", "ln_f"):
        mod = getattr(backbone, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def get_attention_module(layer: nn.Module) -> nn.Module:
    """Return the attention / mixer submodule for a decoder block.

    Supports standard ``self_attn`` as well as Qwen 3.5 GatedDeltaNet ``linear_attn``.
    """
    for attr in ("self_attn", "linear_attn", "attn", "mixer"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    raise AttributeError(
        f"Decoder layer {type(layer).__name__} has neither 'self_attn', 'linear_attn', nor 'attn'."
    )


def get_mlp_module(layer: nn.Module) -> nn.Module:
    """Return the MLP / feed-forward submodule for a decoder block."""
    for attr in ("mlp", "feed_forward"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    raise AttributeError(
        f"Decoder layer {type(layer).__name__} has neither 'mlp' nor 'feed_forward'."
    )


def get_layer_subblocks(layer: nn.Module) -> list[nn.Module]:
    """Return residual-writing submodules inside a decoder block.

    Standard Transformer blocks expose both an attention/linear-attention module and
    an MLP module. Single-subblock hybrid layers (such as ``NemotronHBlock``, where
    each layer is individually a Mamba-2, Attention, or MLP block behind ``mixer``)
    expose only ``mixer`` and no separate ``mlp`` / ``feed_forward``.
    """
    attn = get_attention_module(layer)
    subblocks: list[nn.Module] = [attn]
    for attr in ("mlp", "feed_forward", "experts", "post_attention_convolution", "post_mlp_convolution"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module) and mod is not attn and mod not in subblocks:
            subblocks.append(mod)
    return subblocks


def get_input_embedding_module(model: nn.Module) -> nn.Module:
    """Return the language-model input token embedding module."""
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        emb = getter()
        if isinstance(emb, nn.Module) and hasattr(emb, "weight"):
            return emb

    _, backbone = get_text_backbone_with_prefix(model)
    for attr in ("embed_tokens", "embeddings", "wte"):
        emb = getattr(backbone, attr, None)
        if isinstance(emb, nn.Module) and hasattr(emb, "weight"):
            return emb

    raise AttributeError(
        f"Could not locate input token embeddings on model of type {type(model).__name__}."
    )


def get_lm_head(model: nn.Module) -> nn.Module | None:
    """Return the output LM head module if present."""
    getter = getattr(model, "get_output_embeddings", None)
    if callable(getter):
        head = getter()
        if isinstance(head, nn.Module) and hasattr(head, "weight"):
            return head

    for candidate in (model, getattr(model, "language_model", None)):
        if candidate is None:
            continue
        head = getattr(candidate, "lm_head", None)
        if isinstance(head, nn.Module) and hasattr(head, "weight"):
            return head
    return None


def untie_word_embeddings(model: nn.Module) -> bool:
    """Clone ``lm_head.weight`` if it shares storage with input embeddings.

    Returns ``True`` if tied weights were untied, ``False`` otherwise.
    """
    emb = get_input_embedding_module(model)
    lm_head = get_lm_head(model)
    if lm_head is None:
        return False
    if lm_head.weight.data_ptr() != emb.weight.data_ptr():
        return False

    lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())
    config = getattr(model, "config", None)
    if config is not None:
        if hasattr(config, "tie_word_embeddings"):
            config.tie_word_embeddings = False
        text_cfg = getattr(config, "text_config", None)
        if text_cfg is not None and hasattr(text_cfg, "tie_word_embeddings"):
            text_cfg.tie_word_embeddings = False
    return True


def get_hidden_size(model: nn.Module) -> int:
    """Resolve the text hidden dimension across standard and multimodal configs."""
    config = getattr(model, "config", None)
    if config is not None:
        hidden = getattr(config, "hidden_size", None)
        if isinstance(hidden, int) and hidden > 0:
            return hidden
        text_cfg = getattr(config, "text_config", None)
        if text_cfg is not None:
            text_hidden = getattr(text_cfg, "hidden_size", None)
            if isinstance(text_hidden, int) and text_hidden > 0:
                return text_hidden

    emb = get_input_embedding_module(model)
    return int(emb.weight.shape[1])


def get_model_device(model: nn.Module) -> torch.device:
    """Resolve the input device for a model (safe for device_map='auto' and mock modules)."""
    try:
        emb = get_input_embedding_module(model)
        if emb.weight.device.type != "meta":
            return emb.weight.device
    except AttributeError:
        pass

    dev = getattr(model, "device", None)
    if isinstance(dev, torch.device) and dev.type != "meta":
        return dev

    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")
