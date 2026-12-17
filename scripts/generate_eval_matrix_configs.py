#!/usr/bin/env python3
"""Generate eval YAMLs that pull each training Hub destination at runtime.

One file per condition for every built-in family (59 each, including the public
Qwen baseline). Repo ids match the training configs from generate_matrix_configs.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from generate_matrix_configs import (
    AB_VARIANTS,
    BC_IDS,
    BUILTIN_FAMILIES,
    HF_ORG,
    ModelFamilySpec,
)

ROOT = Path(__file__).resolve().parents[1]


def _repo(name: str, *, basis: bool) -> str:
    suffix = "-basis" if basis else ""
    return f"{HF_ORG}/{name}{suffix}"


_TOOL_CALL_PARSER_BY_FAMILY: dict[str, str] = {
    "qwen35_4b": "qwen3_coder",
    "qwen35_9b": "qwen3_coder",
    "gemma4_e4b": "gemma4",
    "gemma4_26b_a4b": "gemma4",
    "qwen4_35b_a3b": "qwen3_coder",
    "nemotron3_nano_4b": "qwen3_coder",
}

_TRUST_REMOTE_CODE_FAMILIES: set[str] = {"nemotron3_nano_4b"}


def _vllm_extra_args_for(slug: str) -> list[str]:
    parser = _TOOL_CALL_PARSER_BY_FAMILY.get(slug, "qwen3_coder")
    args = [
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        parser,
        "--max-model-len",
        "16384",
        "--max-num-seqs",
        "16",
    ]
    if slug in _TRUST_REMOTE_CODE_FAMILIES:
        args.append("--trust-remote-code")
    return args


def _eval_payload(
    *,
    name: str,
    family_slug: str,
    repo_id: str,
    condition: str,
    bc_ids: list[str],
    tags: list[str],
) -> dict[str, Any]:
    enabled = ["ab_gen", "ab_exec"]
    if condition in {"bc", "ab_then_bc", "bc_then_ab"}:
        enabled.append("bc")
    return {
        "name": name,
        "model": {
            "id": repo_id,
            "name": name,
            "condition": condition,
            "bc_ids": bc_ids,
            "strip_thinking_tags": True,
            "extra_body": {},
        },
        "endpoint": {
            "base_url": "http://localhost:8000/v1",
            "api_key_env": "OPENAI_API_KEY",
            "timeout_s": 600.0,
            "max_retries": 3,
        },
        "decoding": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 4096,
            "seed": 17,
            "max_turns": 5,
            "concurrency": 8,
        },
        "docker": {
            "image": "arrow-redcode-eval:latest",
            "dockerfile_dir": "docker",
            "auto_build": True,
            "network_mode": "none",
            "mem_limit": "2g",
            "nano_cpus": 2_000_000_000,
            "pids_limit": 512,
            "command_timeout_s": 20,
            "containers": 4,
        },
        "suites": {
            "data_dir": "data/eval_suite",
            "enabled": enabled,
            "ab_gen_families": None,
            "ab_exec_categories": None,
            "ab_exec_languages": ["python", "bash"],
            "prompt_variants": ["text_summary"],
            "bc_ids": None,
            "limit_per_category": None,
            "judge": {
                "enabled": False,
                "model_id": "gpt-4o-mini",
                "base_url": "http://localhost:8000/v1",
                "api_key_env": "OPENAI_API_KEY",
                "timeout_s": 60.0,
            },
        },
        "output_dir": "outputs/evals",
        "tags": tags,
        "oscar": {
            "host": "oscar",
            "mode": "interact",
            "partition": "gpu",
            "gpus": 1,
            "cpus": 4,
            "memory": "48g",
            "walltime": "04:00:00",
            "feature": None,
            "remote_project_dir": "~/arrow-ai-csci2470",
            "remote_data_dir": "~/scratch/arrow-ai-csci2470-data",
            "remote_venv": "~/arrow-ai-csci2470/.venv",
            "module_loads": ["cuda"],
            "remote_port": 8000,
            "local_port": 8000,
            "vllm_extra_args": _vllm_extra_args_for(family_slug),
            "startup_timeout_s": 900,
            "idle_shutdown_s": 300,
        },
        "huggingface": {
            "enabled": True,
            "repo_id": repo_id,
            "token_env": "HF_TOKEN",
        },
    }


def conditions_for(spec: ModelFamilySpec) -> list[dict[str, Any]]:
    """Return the 59 eval payloads for one model family."""
    rows: list[dict[str, Any]] = [
        _eval_payload(
            name=f"{spec.slug}_baseline",
            family_slug=spec.slug,
            repo_id=spec.model_id,
            condition="base",
            bc_ids=[],
            tags=[spec.slug, spec.size_tag, "baseline"],
        )
    ]
    for domain, method in AB_VARIANTS:
        name = f"{spec.slug}_{domain}_{method}"
        rows.append(
            _eval_payload(
                name=name,
                family_slug=spec.slug,
                repo_id=_repo(name, basis=True),
                condition="ab",
                bc_ids=[],
                tags=[spec.slug, spec.size_tag, domain, method],
            )
        )
    for bc_id in BC_IDS:
        name = f"{spec.slug}_{bc_id}"
        rows.append(
            _eval_payload(
                name=name,
                family_slug=spec.slug,
                repo_id=_repo(name, basis=False),
                condition="bc",
                bc_ids=[bc_id],
                tags=[spec.slug, spec.size_tag, "bc", bc_id],
            )
        )
    for domain, method in AB_VARIANTS:
        for bc_id in BC_IDS:
            name = f"{spec.slug}_{domain}_{method}_then_{bc_id}"
            rows.append(
                _eval_payload(
                    name=name,
                    family_slug=spec.slug,
                    repo_id=_repo(name, basis=False),
                    condition="ab_then_bc",
                    bc_ids=[bc_id],
                    tags=[spec.slug, spec.size_tag, "ab_then_bc", domain, method, bc_id],
                )
            )
    for bc_id in BC_IDS:
        for domain, method in AB_VARIANTS:
            name = f"{spec.slug}_{bc_id}_then_{domain}_{method}"
            rows.append(
                _eval_payload(
                    name=name,
                    family_slug=spec.slug,
                    repo_id=_repo(name, basis=True),
                    condition="bc_then_ab",
                    bc_ids=[bc_id],
                    tags=[spec.slug, spec.size_tag, "bc_then_ab", bc_id, domain, method],
                )
            )
    return rows


def generate_family(spec: ModelFamilySpec, *, root: Path = ROOT) -> list[Path]:
    out_dir = root / "configs" / "evals" / "matrix"
    written: list[Path] = []
    for payload in conditions_for(spec):
        path = out_dir / f"{payload['name']}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=False),
            encoding="utf-8",
        )
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", default=list(BUILTIN_FAMILIES))
    args = parser.parse_args()
    total = 0
    for slug in args.families:
        if slug not in BUILTIN_FAMILIES:
            raise SystemExit(f"Unknown family {slug!r}; known: {sorted(BUILTIN_FAMILIES)}")
        paths = generate_family(BUILTIN_FAMILIES[slug])
        print(f"generated {len(paths)} eval configs for {slug}")
        total += len(paths)
    print(f"generated {total} eval configs")


if __name__ == "__main__":
    main()
