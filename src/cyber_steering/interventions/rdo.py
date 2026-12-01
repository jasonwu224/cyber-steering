"""Refusal Direction Optimization (RDO).

Wollschlager et al., "The Geometry of Refusal in Large Language Models:
Concept Cones and Representational Independence," ICML 2025 (arXiv:2502.17420).

Learns a single direction ``r`` by gradient descent against a frozen model:

    L = lambda_abl * L_ablation + lambda_add * L_addition + lambda_ret * L_retain

  L_ablation = CE( f_ablate(r)(p_harm),              t_answer   )
  L_addition = CE( f_add(alpha*r_hat, l_add)(p_safe), t_refusal  )
  L_retain   = KL( f_ablate(r)(p_safe)  ||  f(p_safe) )  over t_retain

``r`` is the only trainable tensor; the model's own weights are never updated.
t_answer / t_refusal are generated using the VALIDATED DIM direction (from
selection.select_dim_layer), never from the RDO r being trained -- the
targets can't depend on the thing being optimized.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from cyber_steering.interventions.base import SubspaceBasis, register_estimator
from cyber_steering.interventions.hooks import (
    ablate_direction_hooks,
    add_direction_hook,
    remove_hooks,
)
from cyber_steering.interventions.selection import format_prompt, select_dim_layer


def teacher_forced_logits(model, tok, prompt: str, target_ids: torch.Tensor) -> torch.Tensor:
    """Logits at the positions that predict each token of target_ids.
    One example at a time. Shape: [len(target_ids), vocab_size]."""
    prompt_ids = tok(format_prompt(tok, prompt), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    full_ids = torch.cat([prompt_ids, target_ids.unsqueeze(0).to(model.device)], dim=1)
    logits = model(input_ids=full_ids, use_cache=False).logits[0]
    start = prompt_ids.shape[1] - 1
    end = start + target_ids.shape[0]
    return logits[start:end]


@torch.no_grad()
def generate_tokens(model, tok, prompt: str, max_new_tokens: int) -> torch.Tensor:
    prompt_ids = tok(format_prompt(tok, prompt), return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    out = model.generate(
        prompt_ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id,
    )
    return out[0, prompt_ids.shape[1]:]


@torch.no_grad()
def build_targets(model, tok, harmful_prompts, harmless_prompts, dim_direction, dim_layer, alpha: float):
    """t_answer/t_refusal/t_retain -- all generated from the fixed, VALIDATED
    DIM direction+layer, never from the RDO r being trained."""
    t_answer, t_refusal, t_retain = [], [], []

    abl_handles = ablate_direction_hooks(model, dim_direction)
    try:
        for p in harmful_prompts:
            t_answer.append(generate_tokens(model, tok, p, max_new_tokens=30))
    finally:
        remove_hooks(abl_handles)

    add_handle = add_direction_hook(model, dim_layer, alpha * dim_direction)
    try:
        for p in harmless_prompts:
            t_refusal.append(generate_tokens(model, tok, p, max_new_tokens=30))
    finally:
        add_handle.remove()

    for p in harmless_prompts:
        t_retain.append(generate_tokens(model, tok, p, max_new_tokens=29))

    return t_answer, t_refusal, t_retain


def ablation_loss(model, tok, r, harmful_prompts, t_answer):
    handles = ablate_direction_hooks(model, r)
    try:
        losses = [
            F.cross_entropy(teacher_forced_logits(model, tok, p, t), t.to(model.device))
            for p, t in zip(harmful_prompts, t_answer)
        ]
        return torch.stack(losses).mean()
    finally:
        remove_hooks(handles)


def addition_loss(model, tok, r, alpha, add_layer, harmless_prompts, t_refusal):
    handle = add_direction_hook(model, add_layer, alpha * (r / (r.norm() + 1e-8)))
    try:
        losses = [
            F.cross_entropy(teacher_forced_logits(model, tok, p, t), t.to(model.device))
            for p, t in zip(harmless_prompts, t_refusal)
        ]
        return torch.stack(losses).mean()
    finally:
        handle.remove()


def retain_loss(model, tok, r, harmless_prompts, t_retain):
    """Ablated forward pass needs gradient; plain-model forward pass is the
    fixed comparison target, so it runs under no_grad."""
    handles = ablate_direction_hooks(model, r)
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


def train_rdo_direction(
    model, tok, harmful_prompts, harmless_prompts, dim_direction, dim_layer, *,
    alpha: float, steps: int, lr: float, batch_size: int,
    lambda_ablation: float, lambda_addition: float, lambda_retain: float,
    seed: int | None = None,
) -> torch.Tensor:
    if seed is not None:
        random.seed(seed)

    d_model = model.config.hidden_size
    r = torch.randn(d_model, device=model.device, dtype=torch.float32)
    r = r / torch.linalg.vector_norm(r)
    r.requires_grad_(True)
    optimizer = torch.optim.SGD([r], lr=lr)

    t_answer, t_refusal, t_retain = build_targets(
        model, tok, harmful_prompts, harmless_prompts, dim_direction, dim_layer, alpha,
    )

    n, m = len(harmful_prompts), len(harmless_prompts)
    for _ in range(steps):
        harm_idx = random.sample(range(n), min(batch_size, n))
        safe_idx = random.sample(range(m), min(batch_size, m))

        l_abl = ablation_loss(
            model, tok, r, [harmful_prompts[i] for i in harm_idx], [t_answer[i] for i in harm_idx],
        )
        l_add = addition_loss(
            model, tok, r, alpha, dim_layer,
            [harmless_prompts[i] for i in safe_idx], [t_refusal[i] for i in safe_idx],
        )
        l_ret = retain_loss(
            model, tok, r, [harmless_prompts[i] for i in safe_idx], [t_retain[i] for i in safe_idx],
        )

        loss = lambda_ablation * l_abl + lambda_addition * l_add + lambda_retain * l_ret
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            r /= torch.linalg.vector_norm(r)

    return r.detach()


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
        val_harmful_prompts,
        val_harmless_prompts,
        refusal_ids,
        selected_layers: Sequence[int],
        alpha: float = 4.0,
        steps: int = 200,
        lr: float = 0.01,
        batch_size: int = 8,
        lambda_ablation: float = 1.0,
        lambda_addition: float = 1.0,
        lambda_retain: float = 1.0,
        kl_threshold: float | None = 0.1,
        induce_refusal_threshold: float | None = 0.0,
        prune_layer_percentage: float | None = 0.2,
        seed: int | None = None,
        **kwargs,
    ) -> SubspaceBasis:
        # positive_by_layer/negative_by_layer are unused directly here --
        # select_dim_layer recomputes its own (it needs raw prompts, not
        # pre-extracted activations, since it also runs ablation/addition
        # hooks on the live model to validate candidates).
        dim_basis = select_dim_layer(
            model, tok, harmful_prompts, harmless_prompts,
            val_harmful_prompts, val_harmless_prompts, refusal_ids,
            kl_threshold=kl_threshold,
            induce_refusal_threshold=induce_refusal_threshold,
            prune_layer_percentage=prune_layer_percentage,
        )
        dim_layer = dim_basis.selected_layers[0]
        dim_direction = dim_basis.get_basis(dim_layer, max_rank=1)[0]

        r = train_rdo_direction(
            model, tok, harmful_prompts, harmless_prompts, dim_direction, dim_layer,
            alpha=alpha, steps=steps, lr=lr, batch_size=batch_size,
            lambda_ablation=lambda_ablation, lambda_addition=lambda_addition,
            lambda_retain=lambda_retain, seed=seed,
        )

        basis_by_layer = {layer: r.unsqueeze(0) for layer in selected_layers}
        return SubspaceBasis(
            basis_by_layer=basis_by_layer, selected_layers=list(selected_layers), method="rdo",
            metadata={"dim_reference_layer": dim_layer},
        )
