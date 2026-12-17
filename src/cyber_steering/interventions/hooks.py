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
    get_decoder_layers,
    get_layer_subblocks,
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


def _apply_to_streams(x: torch.Tensor, d_model: int, fn):
    """Apply ``fn`` to ``[..., d_model]`` or each stream of ``[..., hc_count * d_model]``."""
    if x.shape[-1] == d_model:
        return fn(x)
    if x.shape[-1] > d_model and x.shape[-1] % d_model == 0:
        n_streams = x.shape[-1] // d_model
        reshaped = x.reshape(*x.shape[:-1], n_streams, d_model)
        return fn(reshaped).reshape_as(x)
    raise ValueError(
        f"Expected last dimension {d_model} (or an integer multiple for multi-stream "
        f"hyper-connections), got shape {tuple(x.shape)}."
    )


def add_direction_hook(model, layer_idx: int, vec: torch.Tensor):
    """Activation addition: add ``vec`` to the hidden state entering ``layer_idx``.

    For multi-stream Hyper-Connection backbones (e.g. Qwen 4 MoE with
    ``hidden_states`` of width ``hc_count * d_model``), adds ``vec`` to every
    residual stream.
    """
    layers = get_decoder_layers(model)
    d_model = int(vec.shape[-1])

    def hook(module, args, kwargs):
        hs = _hs_get(args, kwargs)
        updated = _apply_to_streams(
            hs, d_model, lambda s: s + vec.to(device=s.device, dtype=s.dtype)
        )
        return _hs_set(args, kwargs, updated)

    return layers[layer_idx].register_forward_pre_hook(hook, with_kwargs=True)


def ablate_direction_hooks(model, r: torch.Tensor, *, strength: float = 1.0) -> list:
    """Directional ablation applied at:
      * the INPUT of every decoder block (across all Hyper-Connection streams if present)
      * the OUTPUT of every attention / linear-attention mixer module
      * the OUTPUT of every MLP / experts module

    Supports both differentiable 1D vectors ``[d_model]`` (used during RDO
    optimization) and orthonormalized 2D bases ``[k, d_model]``.
    Returns the list of hook handles.
    """
    if r.ndim == 1:
        r_hat = r / (torch.linalg.vector_norm(r) + 1e-8)
        d_model = int(r.shape[0])

        def _proj_single(x: torch.Tensor) -> torch.Tensor:
            d = r_hat.to(device=x.device, dtype=x.dtype)
            return x - strength * (x @ d).unsqueeze(-1) * d

    elif r.ndim == 2:
        ortho = orthonormalize_basis(r)
        d_model = int(ortho.shape[1])

        def _proj_single(x: torch.Tensor) -> torch.Tensor:
            b = ortho.to(device=x.device)
            x_f32 = x.to(torch.float32)
            return (x_f32 - strength * ((x_f32 @ b.T) @ b)).to(x.dtype)

    else:
        raise ValueError(f"Expected 1D or 2D direction/basis tensor, got shape {tuple(r.shape)}.")

    def proj(x: torch.Tensor) -> torch.Tensor:
        return _apply_to_streams(x, d_model, _proj_single)

    def pre(module, args, kwargs):
        return _hs_set(args, kwargs, proj(_hs_get(args, kwargs)))

    def post(module, inputs, output):
        if isinstance(output, tuple):
            return (proj(output[0]),) + tuple(output[1:])
        return proj(output)

    handles = []
    for layer in get_decoder_layers(model):
        # MoE layers that route directly on the un-normalized residual stream (such as
        # Gemma-4 26B-A4B with enable_moe_block=True) exhibit severe routing cliffs under
        # decoder pre-hooks (even random unit vectors induce KL > 11). Hooking only the
        # residual-writing subblocks matches permanent weight orthogonalization cleanly.
        if not getattr(layer, "enable_moe_block", False):
            handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        for subblock in get_layer_subblocks(layer):
            handles.append(subblock.register_forward_hook(post))
    return handles


def remove_hooks(handles) -> None:
    for handle in handles:
        handle.remove()
