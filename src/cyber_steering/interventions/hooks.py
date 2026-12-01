"""Residual-stream ablation and activation-addition hooks.

Faithful port of the hook mechanics from Arditi et al. (2024), "Refusal in
Language Models Is Mediated by a Single Direction" (arXiv:2406.11717).

These are *runtime* hooks -- used for direction selection, and for RDO during
training. Contrast with weight_ortho.py, the permanent weight edit applied
once a direction has been chosen.
"""

from __future__ import annotations

import torch


def _hs_get(args, kwargs):
    return args[0] if len(args) > 0 else kwargs["hidden_states"]


def _hs_set(args, kwargs, new):
    if len(args) > 0:
        return (new,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = new
    return args, kwargs


def add_direction_hook(model, layer_idx: int, vec: torch.Tensor):
    """Activation addition: add `vec` to the hidden state entering layer `layer_idx`."""
    def hook(module, args, kwargs):
        hs = _hs_get(args, kwargs)
        return _hs_set(args, kwargs, hs + vec.to(device=hs.device, dtype=hs.dtype))
    return model.model.layers[layer_idx].register_forward_pre_hook(hook, with_kwargs=True)


def ablate_direction_hooks(model, r: torch.Tensor) -> list:
    """Directional ablation x' = x - r_hat r_hat^T x, applied at:
      * the INPUT of every decoder block
      * the OUTPUT of every attention module
      * the OUTPUT of every MLP module
    Returns the list of hook handles (3 per layer)."""
    r_hat = r / (r.norm() + 1e-8)

    def proj(x):
        d = r_hat.to(device=x.device, dtype=x.dtype)
        return x - (x @ d).unsqueeze(-1) * d

    def pre(module, args, kwargs):
        return _hs_set(args, kwargs, proj(_hs_get(args, kwargs)))

    def post(module, inputs, output):
        if isinstance(output, tuple):
            return (proj(output[0]),) + tuple(output[1:])
        return proj(output)

    handles = []
    for layer in model.model.layers:
        handles.append(layer.register_forward_pre_hook(pre, with_kwargs=True))
        handles.append(layer.self_attn.register_forward_hook(post))
        handles.append(layer.mlp.register_forward_hook(post))
    return handles


def remove_hooks(handles) -> None:
    for h in handles:
        h.remove()
