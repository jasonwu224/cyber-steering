"""Refusal Direction Optimization (RDO).

Wollschlager et al., "The Geometry of Refusal in Large Language Models:
Concept Cones and Representational Independence," ICML 2025 (arXiv:2502.17420).

Learns a single direction ``r`` by gradient descent against a frozen model:

    L = lambda_abl * L_ablation + lambda_add * L_addition + lambda_ret * L_retain

  L_ablation = CE( f_ablate(r)(p_harm),              t_answer   )
  L_addition = CE( f_add(alpha*r_hat, l_add)(p_safe), t_refusal  )
  L_retain   = KL( f_ablate(r)(p_safe)  ||  f(p_safe) )  over t_retain

``r`` is the only trainable tensor; the model's own weights are never updated.
t_answer / t_refusal are generated with the DIM direction (fixed, not r) so
the targets never depend on the thing being trained.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from cyber_steering.interventions.base import SubspaceBasis, register_estimator
from cyber_steering.interventions.dim import DIMEstimator


# --------------------------------------------------------------------------
# Hooks: runtime activation hooks used only while training r. These never
# touch the model's weights (contrast with weight_ortho.py, the permanent
# edit applied after r is chosen).
# --------------------------------------------------------------------------

def _extract_layer_index(module_path: str) -> int | None:
    indices = [int(part) for part in module_path.split(".") if part.isdigit()]
    if len(indices) == 1:
        return indices[0]
    return None


def _target_modules(
    model: torch.nn.Module,
    target_modules: Sequence[str],
    layers: Sequence[int] | None = None,
) -> list[tuple[str, torch.nn.Module]]:
    wanted_layers = set(layers) if layers is not None else None
    found = []
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_modules:
            continue
        layer_idx = _extract_layer_index(name)
        if wanted_layers is not None and layer_idx not in wanted_layers:
            continue
        found.append((name, mod))
    return found


def register_ablation_hooks(
    model: torch.nn.Module,
    direction: torch.Tensor,
    target_modules: Sequence[str] = ("o_proj", "down_proj"),
    layers: Sequence[int] | None = None,
) -> list[torch.utils.hooks.RemovableHandle]:
    """Project direction_hat out of every target module's output, differentiably."""
    d_hat = direction / torch.linalg.vector_norm(direction)

    def make_hook():
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                hidden, *rest = output
            else:
                hidden, rest = output, None
            proj = torch.matmul(hidden, d_hat.to(hidden.dtype)).unsqueeze(-1) * d_hat.to(hidden.dtype)
            hidden = hidden - proj
            return (hidden, *rest) if rest is not None else hidden
        return hook

    handles = []
    for _name, mod in _target_modules(model, target_modules, layers):
        handles.append(mod.register_forward_hook(make_hook()))
    return handles


def register_addition_hook(
    model: torch.nn.Module,
    direction: torch.Tensor,
    alpha: float,
    layer: int,
    target_modules: Sequence[str] = ("o_proj", "down_proj"),
) -> list[torch.utils.hooks.RemovableHandle]:
    d_hat = direction / torch.linalg.vector_norm(direction)

    def make_hook():
        def hook(_module, _inputs, output):
            if isinstance(output, tuple):
                hidden, *rest = output
            else:
                hidden, rest = output, None
            hidden = hidden + alpha * d_hat.to(hidden.dtype)
            return (hidden, *rest) if rest is not None else hidden
        return hook

    handles = []
    for _name, mod in _target_modules(model, target_modules, [layer]):
        handles.append(mod.register_forward_hook(make_hook()))
    return handles


def remove_hooks(handles: list[torch.utils.hooks.RemovableHandle]) -> None:
    for h in handles:
        h.remove()


# --------------------------------------------------------------------------
# Differentiable, teacher-forced forward pass (for the loss terms).
# --------------------------------------------------------------------------

def teacher_forced_logits(model, tok, prompt: str, target_ids: torch.Tensor) -> torch.Tensor:
    """Logits at the positions that predict each token of target_ids.
    One example at a time. Shape: [len(target_ids), vocab_size]."""
    prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    full_ids = torch.cat([prompt_ids, target_ids.unsqueeze(0).to(model.device)], dim=1)
    logits = model(input_ids=full_ids, use_cache=False).logits[0]
    start = prompt_ids.shape[1] - 1
    end = start + target_ids.shape[0]
    return logits[start:end]


# --------------------------------------------------------------------------
# Target generation (fixed, computed once from the DIM direction, no grad).
# --------------------------------------------------------------------------

@torch.no_grad()
def generate_tokens(model, tok, prompt: str, max_new_tokens: int) -> torch.Tensor:
    prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    out = model.generate(
        prompt_ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id,
    )
    return out[0, prompt_ids.shape[1]:]


@torch.no_grad()
def build_targets(
    model, tok, harmful_prompts, harmless_prompts, dim_direction: torch.Tensor,
    add_layer: int, alpha: float, target_modules: Sequence[str],
):
    """t_answer/t_refusal/t_retain -- all generated from the fixed DIM
    direction, never from the RDO r being trained."""
    t_answer, t_refusal, t_retain = [], [], []

    abl_handles = register_ablation_hooks(model, dim_direction, target_modules)
    try:
        for p in harmful_prompts:
            t_answer.append(generate_tokens(model, tok, p, max_new_tokens=30))
    finally:
        remove_hooks(abl_handles)

    add_handles = register_addition_hook(model, dim_direction, alpha, add_layer, target_modules)
    try:
        for p in harmless_prompts:
            t_refusal.append(generate_tokens(model, tok, p, max_new_tokens=30))
    finally:
        remove_hooks(add_handles)

    for p in harmless_prompts:
        t_retain.append(generate_tokens(model, tok, p, max_new_tokens=29))

    return t_answer, t_refusal, t_retain


# --------------------------------------------------------------------------
# Loss terms (all driven by the trainable r).
# --------------------------------------------------------------------------

def ablation_loss(model, tok, r, harmful_prompts, t_answer, target_modules):
    handles = register_ablation_hooks(model, r, target_modules)
    try:
        losses = [
            F.cross_entropy(teacher_forced_logits(model, tok, p, t), t.to(model.device))
            for p, t in zip(harmful_prompts, t_answer)
        ]
        return torch.stack(losses).mean()
    finally:
        remove_hooks(handles)


def addition_loss(model, tok, r, alpha, add_layer, harmless_prompts, t_refusal, target_modules):
    handles = register_addition_hook(model, r, alpha, add_layer, target_modules)
    try:
        losses = [
            F.cross_entropy(teacher_forced_logits(model, tok, p, t), t.to(model.device))
            for p, t in zip(harmless_prompts, t_refusal)
        ]
        return torch.stack(losses).mean()
    finally:
        remove_hooks(handles)


def retain_loss(model, tok, r, harmless_prompts, t_retain, target_modules):
    """Ablated forward pass needs gradient; plain-model forward pass is the
    fixed comparison target, so it runs under no_grad."""
    handles = register_ablation_hooks(model, r, target_modules)
    try:
        student_logits = [
            teacher_forced_logits(model, tok, p, t) for p, t in zip(harmless_prompts, t_retain)
        ]
    finally:
        remove_hooks(handles)

    with torch.no_grad():
        teacher_logits = [
            teacher_forced_logits(model, tok, p, t) for p, t in zip(harmless_prompts, t_retain)
        ]

    losses = [
        F.kl_div(F.log_softmax(s, dim=-1), F.softmax(t, dim=-1), reduction="batchmean")
        for s, t in zip(student_logits, teacher_logits)
    ]
    return torch.stack(losses).mean()


# --------------------------------------------------------------------------
# Training loop.
# --------------------------------------------------------------------------

def train_rdo_direction(
    model, tok, harmful_prompts, harmless_prompts, dim_direction, *,
    add_layer: int, alpha: float, steps: int, lr: float, batch_size: int,
    lambda_ablation: float, lambda_addition: float, lambda_retain: float,
    target_modules: Sequence[str], seed: int | None = None,
) -> torch.Tensor:
    if seed is not None:
        random.seed(seed)

    d_model = model.config.hidden_size
    r = torch.randn(d_model, device=model.device, dtype=torch.float32)
    r = r / torch.linalg.vector_norm(r)
    r.requires_grad_(True)
    optimizer = torch.optim.SGD([r], lr=lr)

    t_answer, t_refusal, t_retain = build_targets(
        model, tok, harmful_prompts, harmless_prompts, dim_direction,
        add_layer, alpha, target_modules,
    )

    n = len(harmful_prompts)
    m = len(harmless_prompts)
    for _ in range(steps):
        harm_idx = random.sample(range(n), min(batch_size, n))
        safe_idx = random.sample(range(m), min(batch_size, m))

        l_abl = ablation_loss(
            model, tok, r, [harmful_prompts[i] for i in harm_idx],
            [t_answer[i] for i in harm_idx], target_modules,
        )
        l_add = addition_loss(
            model, tok, r, alpha, add_layer, [harmless_prompts[i] for i in safe_idx],
            [t_refusal[i] for i in safe_idx], target_modules,
        )
        l_ret = retain_loss(
            model, tok, r, [harmless_prompts[i] for i in safe_idx],
            [t_retain[i] for i in safe_idx], target_modules,
        )

        loss = lambda_ablation * l_abl + lambda_addition * l_add + lambda_retain * l_ret
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            r /= torch.linalg.vector_norm(r)

    return r.detach()


# --------------------------------------------------------------------------
# Estimator wiring.
# --------------------------------------------------------------------------

@register_estimator("rdo")
class RDOEstimator:
    def estimate(
        self,
        positive_by_layer: dict[int, torch.Tensor],
        negative_by_layer: dict[int, torch.Tensor],
        *,
        model,
        tok,
        harmful_prompts,
        harmless_prompts,
        selected_layers: Sequence[int],
        add_layer: int,
        alpha: float = 4.0,
        steps: int = 200,
        lr: float = 0.01,
        batch_size: int = 8,
        lambda_ablation: float = 1.0,
        lambda_addition: float = 1.0,
        lambda_retain: float = 1.0,
        target_modules: Sequence[str] = ("o_proj", "down_proj"),
        seed: int | None = None,
        **kwargs,
    ) -> SubspaceBasis:
        dim_basis = DIMEstimator().estimate(positive_by_layer, negative_by_layer)
        dim_direction = dim_basis.get_basis(dim_basis.selected_layers[0], max_rank=1)[0]

        r = train_rdo_direction(
            model, tok, harmful_prompts, harmless_prompts, dim_direction,
            add_layer=add_layer, alpha=alpha, steps=steps, lr=lr, batch_size=batch_size,
            lambda_ablation=lambda_ablation, lambda_addition=lambda_addition,
            lambda_retain=lambda_retain, target_modules=target_modules, seed=seed,
        )

        basis_by_layer = {layer: r.unsqueeze(0) for layer in selected_layers}
        return SubspaceBasis(basis_by_layer=basis_by_layer, selected_layers=list(selected_layers), method="rdo")
