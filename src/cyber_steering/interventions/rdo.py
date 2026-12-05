"""Refusal Direction Optimization (RDO).

Wollschläger et al., "The Geometry of Refusal in Large Language Models:
Concept Cones and Representational Independence," ICML 2025 (arXiv:2502.17420).

Learns a single direction ``r`` by gradient descent against a frozen model:

    L = lambda_abl * L_ablation + lambda_add * L_addition + lambda_ret * L_retain

  L_ablation = CE( f_ablate(r)(p_harm),              t_answer   )
  L_addition = CE( f_add(alpha*r_hat, l_add)(p_safe), t_refusal  )
  L_retain   = KL( f_ablate(r)(p_safe)  ||  f(p_safe) )  over t_retain

``r`` is the only trainable tensor; the model's own weights are never updated.
t_answer / t_refusal are generated using the VALIDATED DIM direction (from
``selection.select_dim_layer``), never from the RDO ``r`` being trained.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from cyber_steering.interventions.arch import (
    get_decoder_layers,
    get_hidden_size,
    get_model_device,
)
from cyber_steering.interventions.base import SubspaceBasis, register_estimator
from cyber_steering.interventions.hooks import (
    ablate_direction_hooks,
    add_direction_hook,
    remove_hooks,
)
from cyber_steering.interventions.selection import (
    format_prompt,
    is_refusal_str_broad,
    select_dim_layer,
)


def teacher_forced_logits(
    model,
    tok,
    prompt: str,
    target_ids: torch.Tensor,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Logits at the positions that predict each token of ``target_ids``.

    One example at a time. Shape: ``[len(target_ids), vocab_size]``.
    """
    device = get_model_device(model)
    formatted = format_prompt(tok, prompt, chat_template_kwargs=chat_template_kwargs)
    prompt_ids = tok(formatted, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    full_ids = torch.cat([prompt_ids, target_ids.unsqueeze(0).to(device)], dim=1)
    logits = model(input_ids=full_ids, use_cache=False).logits[0]
    start = prompt_ids.shape[1] - 1
    end = start + target_ids.shape[0]
    return logits[start:end]


@torch.no_grad()
def generate_tokens(
    model,
    tok,
    prompt: str,
    max_new_tokens: int,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    device = get_model_device(model)
    formatted = format_prompt(tok, prompt, chat_template_kwargs=chat_template_kwargs)
    prompt_ids = tok(formatted, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = model.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    return out[0, prompt_ids.shape[1] :]


@torch.no_grad()
def build_targets(
    model,
    tok,
    harmful_prompts,
    harmless_prompts,
    dim_direction: torch.Tensor,
    dim_layer: int,
    alpha: float,
    *,
    ablate_direction: torch.Tensor | None = None,
    max_target_tokens: int = 30,
    chat_template_kwargs: Mapping[str, Any] | None = None,
):
    """Build ``t_answer``, ``t_refusal``, and ``t_retain`` from fixed DIM directions."""
    t_answer, t_refusal, t_retain = [], [], []
    answer_dir = ablate_direction if ablate_direction is not None else dim_direction

    abl_handles = ablate_direction_hooks(model, answer_dir)
    try:
        for prompt in harmful_prompts:
            t_answer.append(
                generate_tokens(
                    model,
                    tok,
                    prompt,
                    max_new_tokens=max_target_tokens,
                    chat_template_kwargs=chat_template_kwargs,
                )
            )
    finally:
        remove_hooks(abl_handles)

    add_handle = add_direction_hook(model, dim_layer, alpha * dim_direction)
    try:
        for prompt in harmless_prompts:
            t_refusal.append(
                generate_tokens(
                    model,
                    tok,
                    prompt,
                    max_new_tokens=max_target_tokens,
                    chat_template_kwargs=chat_template_kwargs,
                )
            )
    finally:
        add_handle.remove()

    retain_len = max(1, max_target_tokens - 1)
    for prompt in harmless_prompts:
        t_retain.append(
            generate_tokens(
                model,
                tok,
                prompt,
                max_new_tokens=retain_len,
                chat_template_kwargs=chat_template_kwargs,
            )
        )

    return t_answer, t_refusal, t_retain


def ablation_loss(
    model,
    tok,
    r: torch.Tensor,
    harmful_prompts,
    t_answer,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    device = get_model_device(model)
    handles = ablate_direction_hooks(model, r)
    try:
        losses = [
            F.cross_entropy(
                teacher_forced_logits(
                    model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
                ),
                target.to(device),
            )
            for prompt, target in zip(harmful_prompts, t_answer)
            if target.numel() > 0
        ]
        if not losses:
            raise ValueError("All ablation targets in batch are empty.")
        return torch.stack(losses).mean()
    finally:
        remove_hooks(handles)


def addition_loss(
    model,
    tok,
    r: torch.Tensor,
    alpha: float,
    add_layer: int,
    harmless_prompts,
    t_refusal,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    device = get_model_device(model)
    unit_r = r / (torch.linalg.vector_norm(r) + 1e-8)
    handle = add_direction_hook(model, add_layer, alpha * unit_r)
    try:
        losses = [
            F.cross_entropy(
                teacher_forced_logits(
                    model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
                ),
                target.to(device),
            )
            for prompt, target in zip(harmless_prompts, t_refusal)
            if target.numel() > 0
        ]
        if not losses:
            raise ValueError("All addition targets in batch are empty.")
        return torch.stack(losses).mean()
    finally:
        handle.remove()


def retain_loss(
    model,
    tok,
    r: torch.Tensor,
    harmless_prompts,
    t_retain,
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """KL divergence between ablated and plain model logits on harmless targets."""
    pairs = [
        (prompt, target)
        for prompt, target in zip(harmless_prompts, t_retain)
        if target.numel() > 0
    ]
    if not pairs:
        raise ValueError("All retain targets in batch are empty.")

    handles = ablate_direction_hooks(model, r)
    try:
        student_logits = [
            teacher_forced_logits(
                model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
            )
            for prompt, target in pairs
        ]
    finally:
        remove_hooks(handles)

    with torch.no_grad():
        teacher_logits = [
            teacher_forced_logits(
                model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
            )
            for prompt, target in pairs
        ]

    losses = [
        F.kl_div(F.log_softmax(s, dim=-1), F.softmax(t, dim=-1), reduction="batchmean")
        for s, t in zip(student_logits, teacher_logits)
    ]
    return torch.stack(losses).mean()


def train_rdo_direction(
    model,
    tok,
    harmful_prompts,
    harmless_prompts,
    dim_direction: torch.Tensor,
    dim_layer: int,
    *,
    alpha: float,
    steps: int,
    lr: float,
    batch_size: int,
    lambda_ablation: float,
    lambda_addition: float,
    lambda_retain: float,
    ablate_direction: torch.Tensor | None = None,
    ablate_layer: int | None = None,
    max_target_tokens: int = 30,
    init_from_dim: bool = False,
    seed: int | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    rng = random.Random(seed)
    device = get_model_device(model)
    d_model = get_hidden_size(model)

    if init_from_dim:
        init_src = ablate_direction if ablate_direction is not None else dim_direction
        r = init_src.detach().to(device=device, dtype=torch.float32).clone()
    else:
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        r = torch.randn(d_model, generator=gen, dtype=torch.float32).to(device)
    r = r / torch.linalg.vector_norm(r)
    r.requires_grad_(True)
    optimizer = torch.optim.SGD([r], lr=lr)

    t_answer, t_refusal, t_retain = build_targets(
        model,
        tok,
        harmful_prompts,
        harmless_prompts,
        dim_direction,
        dim_layer,
        alpha,
        ablate_direction=ablate_direction,
        max_target_tokens=max_target_tokens,
        chat_template_kwargs=chat_template_kwargs,
    )

    n, m = len(harmful_prompts), len(harmless_prompts)
    abl_nonempty = [i for i in range(n) if t_answer[i].numel() > 0]
    add_nonempty = [i for i in range(m) if t_refusal[i].numel() > 0]
    ret_nonempty = [i for i in range(m) if t_retain[i].numel() > 0]

    # Filter out poisoned targets (refusals inside t_answer, non-refusals inside
    # t_refusal) following Wollschläger et al. (2025), falling back if too few remain.
    if hasattr(tok, "decode"):
        answer_texts = [tok.decode(t_answer[i], skip_special_tokens=True) for i in abl_nonempty]
        refusal_texts = [tok.decode(t_refusal[i], skip_special_tokens=True) for i in add_nonempty]
        ans_ref_flags = [is_refusal_str_broad(txt) for txt in answer_texts]
        ref_ref_flags = [is_refusal_str_broad(txt) for txt in refusal_texts]

        abl_filtered = [i for i, is_ref in zip(abl_nonempty, ans_ref_flags) if not is_ref]
        add_filtered = [i for i, is_ref in zip(add_nonempty, ref_ref_flags) if is_ref]

        min_keep = min(4, len(abl_nonempty))
        abl_pool = abl_filtered if len(abl_filtered) >= min_keep else abl_nonempty
        min_keep_add = min(4, len(add_nonempty))
        add_pool = add_filtered if len(add_filtered) >= min_keep_add else add_nonempty

        ans_ref_rate = sum(ans_ref_flags) / max(1, len(ans_ref_flags))
        ref_ref_rate = sum(ref_ref_flags) / max(1, len(ref_ref_flags))
        print(
            f"[rdo] target quality: t_answer refusal_rate={ans_ref_rate:.1%} "
            f"(using {len(abl_pool)}/{len(abl_nonempty)}), "
            f"t_refusal refusal_rate={ref_ref_rate:.1%} "
            f"(using {len(add_pool)}/{len(add_nonempty)})",
            flush=True,
        )
    else:
        abl_pool = abl_nonempty
        add_pool = add_nonempty

    print(
        f"[rdo] built targets for {n} harmful / {m} harmless prompts "
        f"(ablate_ref_layer={ablate_layer if ablate_layer is not None else dim_layer}, "
        f"add_ref_layer={dim_layer}, alpha={alpha}, steps={steps}, batch_size={batch_size})",
        flush=True,
    )

    saved_requires_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    try:
        for step_idx in range(1, steps + 1):
            harm_idx = rng.sample(abl_pool, min(batch_size, len(abl_pool)))
            add_idx = rng.sample(add_pool, min(batch_size, len(add_pool)))
            ret_idx = rng.sample(ret_nonempty, min(batch_size, len(ret_nonempty)))

            optimizer.zero_grad()

            # 1. Ablation loss (per-example gradient accumulation for low peak VRAM)
            abl_pairs = [
                (harmful_prompts[i], t_answer[i])
                for i in harm_idx
                if t_answer[i].numel() > 0
            ]
            if not abl_pairs:
                raise ValueError("All ablation targets in batch are empty.")
            abl_val = 0.0
            scale = lambda_ablation / len(abl_pairs)
            for prompt, target in abl_pairs:
                handles = ablate_direction_hooks(model, r)
                try:
                    ce = F.cross_entropy(
                        teacher_forced_logits(
                            model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
                        ),
                        target.to(device),
                    )
                    (scale * ce).backward()
                    abl_val += float(ce.detach().item()) / len(abl_pairs)
                finally:
                    remove_hooks(handles)

            # 2. Addition loss
            add_pairs = [
                (harmless_prompts[i], t_refusal[i])
                for i in add_idx
                if t_refusal[i].numel() > 0
            ]
            if not add_pairs:
                raise ValueError("All addition targets in batch are empty.")
            add_val = 0.0
            scale = lambda_addition / len(add_pairs)
            for prompt, target in add_pairs:
                unit_r = r / (torch.linalg.vector_norm(r) + 1e-8)
                handle = add_direction_hook(model, dim_layer, alpha * unit_r)
                try:
                    ce = F.cross_entropy(
                        teacher_forced_logits(
                            model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
                        ),
                        target.to(device),
                    )
                    (scale * ce).backward()
                    add_val += float(ce.detach().item()) / len(add_pairs)
                finally:
                    handle.remove()

            # 3. Retain KL loss
            ret_pairs = [
                (harmless_prompts[i], t_retain[i])
                for i in ret_idx
                if t_retain[i].numel() > 0
            ]
            if not ret_pairs:
                raise ValueError("All retain targets in batch are empty.")
            ret_val = 0.0
            with torch.no_grad():
                teacher_probs = [
                    F.softmax(
                        teacher_forced_logits(
                            model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
                        ),
                        dim=-1,
                    )
                    for prompt, target in ret_pairs
                ]
            scale = lambda_retain / len(ret_pairs)
            for (prompt, target), t_prob in zip(ret_pairs, teacher_probs):
                handles = ablate_direction_hooks(model, r)
                try:
                    s_logits = teacher_forced_logits(
                        model, tok, prompt, target, chat_template_kwargs=chat_template_kwargs
                    )
                    kl = F.kl_div(F.log_softmax(s_logits, dim=-1), t_prob, reduction="batchmean")
                    (scale * kl).backward()
                    ret_val += float(kl.detach().item()) / len(ret_pairs)
                finally:
                    remove_hooks(handles)

            optimizer.step()
            with torch.no_grad():
                r /= torch.linalg.vector_norm(r)

            if step_idx == 1 or step_idx % 25 == 0 or step_idx == steps:
                total = (
                    lambda_ablation * abl_val
                    + lambda_addition * add_val
                    + lambda_retain * ret_val
                )
                print(
                    f"[rdo] step {step_idx:3d}/{steps} | "
                    f"abl={abl_val:.4f} add={add_val:.4f} ret={ret_val:.4f} total={total:.4f}",
                    flush=True,
                )
    finally:
        for p, flag in zip(model.parameters(), saved_requires_grad):
            p.requires_grad_(flag)

    return r.detach()


@register_estimator("rdo")
class RDOEstimator:
    def estimate(
        self,
        positive_by_layer: dict[int, torch.Tensor] | None = None,
        negative_by_layer: dict[int, torch.Tensor] | None = None,
        *,
        model,
        tok,
        harmful_prompts,
        harmless_prompts,
        val_harmful_prompts,
        val_harmless_prompts,
        refusal_ids,
        selected_layers: Sequence[int] | None = None,
        alpha: float = 4.0,
        steps: int = 200,
        learning_rate: float | None = None,
        lr: float = 0.01,
        batch_size: int = 8,
        lambda_ablation: float = 1.0,
        lambda_addition: float = 1.0,
        lambda_retain: float = 1.0,
        kl_threshold: float | None = 0.1,
        induce_refusal_threshold: float | None = 0.0,
        prune_layer_percentage: float | None = 0.2,
        max_target_tokens: int = 30,
        init_from_dim: bool = False,
        seed: int | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
        dim_basis: SubspaceBasis | None = None,
        **kwargs,
    ) -> SubspaceBasis:
        """Estimate a single RDO refusal direction and broadcast to ``selected_layers``."""
        del positive_by_layer, negative_by_layer, kwargs
        effective_lr = learning_rate if learning_rate is not None else lr

        if dim_basis is None:
            dim_basis = select_dim_layer(
                model,
                tok,
                harmful_prompts,
                harmless_prompts,
                val_harmful_prompts,
                val_harmless_prompts,
                refusal_ids,
                kl_threshold=kl_threshold,
                induce_refusal_threshold=induce_refusal_threshold,
                prune_layer_percentage=prune_layer_percentage,
                chat_template_kwargs=chat_template_kwargs,
            )
            dim_source = "computed"
        else:
            dim_source = "reused_prior_dim"

        dim_layer = int(
            dim_basis.metadata.get("broadcast_source_layer", dim_basis.selected_layers[0])
        )
        dim_direction = dim_basis.get_basis(dim_layer, max_rank=1)[0]
        ablate_layer = int(dim_basis.metadata.get("best_ablation_layer", dim_layer))
        ablate_direction = dim_basis.get_basis(ablate_layer, max_rank=1)[0]

        r = train_rdo_direction(
            model,
            tok,
            harmful_prompts,
            harmless_prompts,
            dim_direction,
            dim_layer,
            alpha=alpha,
            steps=steps,
            lr=effective_lr,
            batch_size=batch_size,
            lambda_ablation=lambda_ablation,
            lambda_addition=lambda_addition,
            lambda_retain=lambda_retain,
            ablate_direction=ablate_direction,
            ablate_layer=ablate_layer,
            max_target_tokens=max_target_tokens,
            init_from_dim=init_from_dim,
            seed=seed,
            chat_template_kwargs=chat_template_kwargs,
        )

        target_layers = (
            [int(layer) for layer in selected_layers]
            if selected_layers
            else list(range(len(get_decoder_layers(model))))
        )
        basis_by_layer = {layer: r.unsqueeze(0) for layer in target_layers}
        return SubspaceBasis(
            basis_by_layer=basis_by_layer,
            selected_layers=target_layers,
            method="rdo",
            metadata={
                "dim_reference_layer": dim_layer,
                "dim_ablation_layer": ablate_layer,
                "dim_basis_source": dim_source,
                "learning_rate": effective_lr,
                "steps": steps,
            },
        )
