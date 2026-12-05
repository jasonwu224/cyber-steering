"""Unified configuration dispatcher and preflight validation for ``cyber-steering train``."""

from __future__ import annotations

from pathlib import Path

from cyber_steering.config import ExperimentConfig, load_yaml_mapping
from cyber_steering.sft_config import SftConfig, parse_sft_config

TrainConfig = SftConfig | ExperimentConfig

_SUPPORTED_AB_METHODS = frozenset({"dim", "rdo"})


def load_train_config(path: str | Path, *, root: Path | None = None) -> TrainConfig:
    """Load an AB or BC training YAML based on its top-level ``method`` field.

    - ``method: ab`` validates with ``ExperimentConfig`` and checks AB backend invariants.
    - ``method: bc`` (or omitted ``method`` for legacy BC configs) validates with ``SftConfig``.
    - Any unknown ``method`` value or mismatched schema fails immediately at load time.
    """
    config_path = Path(path)
    payload = load_yaml_mapping(config_path, "Training")
    if "method" not in payload and payload.keys() & {"sequence", "intervention", "refusal_data"}:
        raise ValueError("AB training configs must declare top-level `method: ab`.")

    method = payload.get("method", "bc")
    if method == "bc":
        return parse_sft_config(payload, config_path, root=root)
    if method == "ab":
        cfg = ExperimentConfig.model_validate(payload)
        _validate_ab_backend(cfg)
        return cfg
    raise ValueError(f"Unsupported train config method {method!r}; expected 'ab' or 'bc'.")


def _validate_ab_backend(cfg: ExperimentConfig) -> None:
    valid_seq = cfg.sequence == "ab" or (
        cfg.sequence == "bc_then_ab" and bool(cfg.model.bc_adapter)
    )
    if not valid_seq:
        raise ValueError(
            f"AB train backend requires sequence='ab' (or sequence='bc_then_ab' with "
            f"model.bc_adapter), got sequence={cfg.sequence!r}."
        )
    if cfg.intervention.method not in _SUPPORTED_AB_METHODS:
        supported = ", ".join(sorted(_SUPPORTED_AB_METHODS))
        raise ValueError(
            f"AB train backend does not support intervention.method={cfg.intervention.method!r} "
            f"(supported: {supported})."
        )


def validate_train_invocation(
    cfg: TrainConfig,
    *,
    limit: int | None = None,
    max_steps: int | None = None,
    resume_from_checkpoint: str | None = None,
    save_checkpoint: bool | None = None,
) -> None:
    """Reject backend-incompatible CLI flags before submitting local or cluster GPU jobs."""
    if isinstance(cfg, ExperimentConfig):
        _validate_ab_backend(cfg)
        unsupported: list[str] = []
        if limit is not None:
            unsupported.append("--limit")
        if max_steps is not None:
            unsupported.append("--max-steps")
        if resume_from_checkpoint is not None:
            unsupported.append("--resume-from-checkpoint")
        if unsupported:
            flags = ", ".join(unsupported)
            raise ValueError(f"{flags} not supported for method='ab' training runs.")
        resolved_save = True if save_checkpoint is None else save_checkpoint
        if cfg.huggingface.enabled and not resolved_save and not cfg.huggingface.upload_basis:
            raise ValueError(
                "--no-save-checkpoint cannot be combined with huggingface.upload_merged=true "
                "for method='ab' runs (set huggingface.upload_basis=true and upload_merged=false "
                "for basis-only archive uploads)."
            )
        return

    if save_checkpoint is False:
        raise ValueError("--no-save-checkpoint is only supported for method='ab' training runs.")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer.")
    if max_steps is not None and (max_steps == 0 or max_steps < -1):
        raise ValueError("--max-steps must be -1 or a positive integer.")
