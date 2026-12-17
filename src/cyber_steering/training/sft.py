"""LoRA / QLoRA supervised fine-tuning runner driven by ``SftConfig``.

Heavy ``[train]`` dependencies (``datasets``, ``peft``, ``transformers``, ``trl``,
``torch``) are imported lazily inside functions so importing ``cyber_steering.cli``
or launching ``cyber-steering train <config> --oscar`` works on machines without
the ``train`` optional extra installed.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from cyber_steering.ab_archive import (
    apply_ab_archive_to_model,
    build_composition_manifest,
    resolve_base_model_identity,
    resolve_hub_or_local_ref,
    write_composition_manifest,
)
from cyber_steering.config import ModelConfig
from cyber_steering.provenance import (
    compute_bc_data_fingerprints,
    update_run_manifest,
    write_run_manifest,
)
from cyber_steering.sft_config import SftConfig
from cyber_steering.training.dataset_check import verify_prepared_dataset
from cyber_steering.training.huggingface import (
    resolve_hf_token,
    upload_to_hub,
    validate_huggingface,
)


def _sanitize_tool_schema(obj: Any) -> Any:
    """Recursively normalize non-standard JSON-schema fields for strict Jinja chat templates.

    For example, Gemma 4's chat template iterates over ``params['required']`` and raises
    ``TypeError: 'bool' object is not iterable`` on Glaive entries with ``"required": true``.
    """
    if isinstance(obj, list):
        return [_sanitize_tool_schema(item) for item in obj]
    if not isinstance(obj, dict):
        return obj
    cleaned: dict[str, Any] = {}
    for key, val in obj.items():
        if key == "required":
            if isinstance(val, list):
                cleaned[key] = [str(item) for item in val]
            elif isinstance(val, str):
                cleaned[key] = [val]
            # Drop boolean/None non-list `required` flags that break Jinja iteration.
            continue
        cleaned[key] = _sanitize_tool_schema(val)
    return cleaned


def load_split(
    path: Path,
    tokenizer: Any,
    chat_template: str,
    limit: int | None,
    max_length: int,
) -> Any:
    """Tokenize once and build assistant-only labels (-100 outside assistant spans)."""
    from datasets import Dataset

    print(f"tokenizing {path.name} ...", flush=True)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            raw_tools = record.get("tools") or None
            tools = _sanitize_tool_schema(raw_tools) if raw_tools else None
            encoded = tokenizer.apply_chat_template(
                record["messages"],
                tools=tools,
                tokenize=True,
                return_dict=True,
                return_assistant_tokens_mask=True,
                add_generation_prompt=False,
                enable_thinking=False,
                chat_template=chat_template,
            )
            input_ids = encoded["input_ids"][:max_length]
            assistant_masks = encoded["assistant_masks"][:max_length]
            if 1 not in assistant_masks:
                continue
            labels = [token if mask else -100 for token, mask in zip(input_ids, assistant_masks)]
            rows.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": [1] * len(input_ids),
                    "labels": labels,
                }
            )
            if line_number % 5000 == 0:
                print(f"  {path.name}: {line_number} lines read", flush=True)
            if limit is not None and len(rows) >= limit:
                break
    print(f"tokenized {len(rows)} rows from {path.name}", flush=True)
    if not rows:
        raise SystemExit(
            "No assistant tokens found. The chat template is missing generation markers."
        )
    return Dataset.from_list(rows)


def load_model(config: SftConfig) -> tuple[Any, Any, bool, bool]:
    """Load the base CausalLM or multimodal text backbone and tokenizer."""
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    from cyber_steering.models.loader import _is_image_text_config

    dtypes = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    revision = config.model.revision
    tokenizer = AutoTokenizer.from_pretrained(config.model.id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING

    hf_config = AutoConfig.from_pretrained(config.model.id, revision=revision)
    is_image_text = _is_image_text_config(hf_config)
    prefer_causal_lm = type(hf_config) in MODEL_FOR_CAUSAL_LM_MAPPING or not is_image_text

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model_kwargs: dict[str, Any] = {
        "revision": revision,
        "dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
        "use_kernels": False,
    }
    if config.qlora.enabled:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.qlora.quant_type,
            bnb_4bit_compute_dtype=dtypes[config.qlora.compute_dtype],
            bnb_4bit_use_double_quant=config.qlora.use_double_quant,
        )
    if prefer_causal_lm:
        try:
            model = AutoModelForCausalLM.from_pretrained(config.model.id, **model_kwargs)
        except (KeyError, TypeError, ValueError):
            if not is_image_text:
                raise
            model = AutoModelForImageTextToText.from_pretrained(config.model.id, **model_kwargs)
    else:
        model = AutoModelForImageTextToText.from_pretrained(config.model.id, **model_kwargs)
    return model, tokenizer, use_bf16, use_fp16


def build_lora(config: SftConfig, *, model_type: str | None = None) -> Any:
    """Build a PEFT ``LoraConfig`` from ``config.lora``."""
    from peft import LoraConfig

    exclude_modules: list[str] | None = None
    if model_type in {"nemotron_h", "mamba", "mamba2", "falcon_mamba", "jamba"}:
        # PEFT explicitly forbids LoRA on Mamba `out_proj` and `conv1d` submodules.
        exclude_modules = ["out_proj", "conv1d"]

    return LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias=config.lora.bias,
        task_type="CAUSAL_LM",
        target_modules=config.lora.target_modules,
        exclude_modules=exclude_modules,
    )


def run_sft(
    config: SftConfig,
    *,
    limit: int | None = None,
    max_steps: int | None = None,
    output_dir: Path | None = None,
    resume_from_checkpoint: str | None = None,
) -> Path:
    """Execute LoRA/QLoRA SFT locally and return the output directory."""
    verify_prepared_dataset(config)
    validate_huggingface(config)
    resolved_limit = limit if limit is not None else config.data.limit
    resolved_max_steps = max_steps if max_steps is not None else config.training.max_steps
    resolved_output = (
        output_dir if output_dir is not None else Path(config.training.output_dir)
    ).expanduser()
    if resolved_limit is not None and resolved_limit < 1:
        raise ValueError("--limit must be a positive integer.")
    if resolved_max_steps == 0 or resolved_max_steps < -1:
        raise ValueError("--max-steps must be -1 or a positive integer.")

    data_dir = Path(config.data.path).expanduser()
    write_run_manifest(
        config,
        resolved_output,
        method="bc",
        data_fingerprints=compute_bc_data_fingerprints(data_dir),
        artifacts={"run_dir": str(resolved_output)},
    )

    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
    from trl.chat_template_utils import get_training_chat_template

    model, tokenizer, use_bf16, use_fp16 = load_model(config)
    ab_archive_ref: dict[str, Any] | None = None
    if config.model.ab_archive:
        archive_dir, ab_archive_ref = resolve_hub_or_local_ref(
            config.model.ab_archive, token=resolve_hf_token(config)
        )
        apply_ab_archive_to_model(model, archive_dir, check_local_base=False)
    chat_template = get_training_chat_template(tokenizer) or tokenizer.chat_template
    if chat_template is None:
        raise SystemExit("No chat template available for training.")

    train = load_split(
        data_dir / "train.jsonl",
        tokenizer,
        chat_template,
        resolved_limit,
        config.data.max_length,
    )
    validation = load_split(
        data_dir / "validation.jsonl",
        tokenizer,
        chat_template,
        resolved_limit,
        config.data.max_length,
    )

    if config.qlora.enabled:
        model = prepare_model_for_kbit_training(model)
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    model = get_peft_model(model, build_lora(config, model_type=model_type))
    model.print_trainable_parameters()

    if config.qlora.enabled:
        optim = "paged_adamw_8bit"
    elif torch.cuda.is_available():
        optim = "adamw_torch_fused"
    else:
        optim = "adamw_torch"

    checkpoint_dir = resolved_output / "checkpoints"
    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        per_device_train_batch_size=config.training.batch_size,
        gradient_accumulation_steps=config.training.grad_accum_steps,
        learning_rate=config.training.learning_rate,
        num_train_epochs=config.training.epochs,
        bf16=use_bf16,
        fp16=use_fp16,
        activation_checkpointing=config.training.gradient_checkpointing,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        # Transformers treats values below 1 as ratios and 1 itself as one step.
        warmup_steps=min(config.training.warmup_ratio, math.nextafter(1.0, 0.0)),
        lr_scheduler_type=config.training.scheduler,
        max_steps=resolved_max_steps,
        optim=optim,
        report_to=config.training.report_to,
        remove_unused_columns=False,
        # Training seed (LoRA init, shuffling). Default 42 = the Hugging Face default used by every
        # earlier run; CS_TRAIN_SEED is set only for seed-repeat controls.
        seed=int(os.environ.get("CS_TRAIN_SEED", "42")),
    )
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train,
        eval_dataset=validation,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    adapter_dir = resolved_output / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    write_model_card(config, adapter_dir)

    final_dir: Path | None = None
    if config.training.merge_adapter:
        merged = trainer.model.merge_and_unload()
        final_dir = resolved_output / "final"
        merged.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        write_model_card(config, final_dir)
    card_path = write_model_card(config, resolved_output)
    comp_path: Path | None = None
    if ab_archive_ref is not None:
        base_identity = resolve_base_model_identity(
            ModelConfig(
                id=config.model.id,
                revision=config.model.revision,
                dtype="bfloat16" if use_bf16 else "float16",
            ),
            model=model,
            strict=False,
        )
        stage2_bc_ref: dict[str, Any] = (
            {
                "repo_id": config.huggingface.repo_id,
                "revision": "self",
                "path_in_repo": "",
            }
            if config.huggingface.enabled and config.huggingface.repo_id
            else {"local_path": str(adapter_dir)}
        )
        comp_manifest = build_composition_manifest(
            name=config.name,
            sequence="ab_then_bc",
            base_model=base_identity,
            ab_archive=ab_archive_ref,
            bc_adapter=stage2_bc_ref,
            basis_estimated_on="base_model",
        )
        comp_path = write_composition_manifest(
            comp_manifest, resolved_output / "composition_manifest.json"
        )
    update_run_manifest(
        resolved_output,
        artifacts={
            "run_dir": str(resolved_output),
            "adapter": str(adapter_dir),
            "final": str(final_dir) if final_dir is not None else None,
            "model_card": str(card_path),
            "composition_manifest": str(comp_path) if comp_path is not None else None,
        },
    )
    print(f"saved to {resolved_output}", flush=True)
    upload_result = upload_to_hub(config, resolved_output)
    if comp_path is not None and upload_result.status == "uploaded" and upload_result.revision:
        comp_data = json.loads(comp_path.read_text(encoding="utf-8"))
        comp_data["steps"][1]["revision"] = upload_result.revision
        write_composition_manifest(comp_data, comp_path)
    return resolved_output


def model_card_payload(config: SftConfig) -> dict[str, Any]:
    """Identity written next to a finished run so eval can see what was trained."""
    return {
        "name": config.name,
        "condition": config.condition,
        "bc_ids": list(config.bc_ids),
        "base_model": config.model.id,
        "revision": config.model.revision,
    }


def write_model_card(config: SftConfig, directory: Path) -> Path:
    """Write ``model_card.json`` into ``directory``."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "model_card.json"
    target.write_text(
        json.dumps(model_card_payload(config), indent=2) + "\n",
        encoding="utf-8",
    )
    return target
