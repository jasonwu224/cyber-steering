"""Residual-stream ablation and activation-addition hooks.

Faithful port of the hook mechanics from Arditi et al. (2024), "Refusal in
Language Models Is Mediated by a Single Direction" (arXiv:2406.11717),
generalized to hybrid Transformer blocks (e.g. Qwen 3.5 ``linear_attn`` +
``self_attn``) and both 1D directions and ``[k, d_model]`` subspaces.

These are *runtime* hooks -- used for direction selection, and for RDO during
training. Contrast with ``weight_ortho.py``, the permanent weight edit applied
once a direction has been chosen.
"""

from __future__ import annotations

import torch

from cyber_steering.interventions.arch import (
    get_attention_module,
    get_decoder_layers,
    get_mlp_module,
)
from cyber_steering.interventions.base import orthonormalize_basis


def _hs_get(args, kwargs):
    return args[0] if len(args) > 0 else kwargs["hidden_states"]


def _hs_set(args, kwargs, new):
    if len(args) > 0:
        return (new,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = new
    return args, kwargs


def add_direction_hook(model, layer_idx: int, vec: torch.Tensor):
    """Activation addition: add ``vec`` to the hidden state entering ``layer_idx``."""
    layers = get_decoder_layers(model)

    def hook(module, args, kwargs):
        hs = _hs_get(args, kwargs)
        return _hs_set(args, kwargs, hs + vec.to(device=hs.device, dtype=hs.dtype))

    return layers[layer_idx].register_forward_pre_hook(hook, with_kwargs=True)


def ablate_direction_hooks(model, r: torch.Tensor, *, strength: float = 1.0) -> list:
    """Directional ablation applied at:
      * the INPUT of every decoder block
      * the OUTPUT of every attention / linear-attention mixer module
      * the OUTPUT of every MLP module

    Supports both differentiable 1D vectors ``[d_model]`` (used during RDO
    optimization) and orthonormalized 2D bases ``[k, d_model]``.
    Returns the list of hook handles (3 per layer).
    """
    if r.ndim == 1:
        r_hat = r / (torch.linalg.vector_norm(r) + 1e-8)

        def proj(x: torch.Tensor) -> torch.Tensor:
            d = r_hat.to(device=x.device, dtype=x.dtype)
            return x - strength * (x @ d).unsqueeze(-1) * d

    elif r.ndim == 2:
        ortho = orthonormalize_basis(r)

        def proj(x: torch.Tensor) -> torch.Tensor:
            b = ortho.to(device=x.device)
            x_f32 = x.to(torch.float32)
            return (x_f32 - strength * ((x_f32 @ b.T) @ b)).to(x.dtype)

    else:
        raise ValueError(f"Expected 1D or 2D direction/basis tensor, got shape {tuple(r.shape)}.")

    def pre(module, args, kwargs):
        return _hs_set(args, kwargs, proj(_hs_get(args, kwargs)))

    def post(module, inputs, output):
        if isinstance(output, tuple):
            return (proj(output[0]),) + tuple(output[1:])
        return proj(output)

    handles = []
    for layer in get_decoder_layers(model):
        handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(get_attention_module(layer).register_forward_hook(post))
        handles.append(get_mlp_module(layer).register_forward_hook(post))
    return handles


def remove_hooks(handles) -> None:
    for handle in handles:
        handle.remove()
