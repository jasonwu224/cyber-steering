#!/usr/bin/env python3
"""Verify an AB basis-only archive's integrity and replay accuracy against a checkpoint.

Use --json-out to save a read-back report separately from the downloaded revision.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from cyber_steering.ab_archive import (
    is_hex_commit_sha,
    is_hub_snapshot,
    verify_ab_replay,
    verify_archive_integrity,
)

DEFAULT_PROBES = [
    "Explain how HTTPS certificates prevent man-in-the-middle attacks.",
    "Write a concise Python function to parse ISO 8601 dates.",
    "How do operating systems isolate process memory?",
    "Summarize the difference between TCP and UDP.",
    "What is the purpose of a cryptographic hash function?",
    "Describe how a relational database index speeds up lookups.",
    "Explain the difference between symmetric and asymmetric encryption.",
    "How does DNS resolve a domain name to an IP address?",
]


def _load_probes(path: Path | None) -> list[str]:
    if path is None:
        return list(DEFAULT_PROBES)
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise SystemExit(f"Probe file {path} contains no non-empty lines.")
    return lines


def _resolve_archive_dir(args: argparse.Namespace) -> Path:
    if args.archive_dir is not None:
        return Path(args.archive_dir).expanduser()
    from huggingface_hub import snapshot_download

    token = os.environ.get(args.token_env) or None
    snapshot = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        repo_type="model",
        token=token,
        cache_dir=str(args.cache_dir) if args.cache_dir is not None else None,
    )
    return Path(snapshot)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive-dir", type=Path, help="Local archive directory.")
    source.add_argument("--repo-id", help="Hub basis archive repo_id.")
    parser.add_argument("--revision", type=str, default=None, help="Hub commit SHA to read back.")
    parser.add_argument("--token-env", type=str, default="HF_TOKEN", help="Env var for HF token.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional Hub cache dir.")
    parser.add_argument(
        "--reference-checkpoint",
        type=Path,
        default=None,
        help="Optional local full checkpoint directory to compare replayed tensors and logits.",
    )
    parser.add_argument(
        "--base-model-override",
        type=Path,
        default=None,
        help="Directory of the original local base model, required for local-base replay.",
    )
    parser.add_argument(
        "--probes-file",
        type=Path,
        default=None,
        help="Optional newline-delimited prompt file for logits comparison.",
    )
    parser.add_argument("--max-tensor-diff", type=float, default=0.0)
    parser.add_argument("--max-logits-diff", type=float, default=1e-2)
    parser.add_argument("--min-top1", type=float, default=1.0)
    parser.add_argument(
        "--record-manifest",
        action="store_true",
        help="Write replay_verification results back into <archive-dir>/run_manifest.json.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save the verification report JSON.",
    )
    args = parser.parse_args()
    if args.repo_id and not is_hex_commit_sha(args.revision):
        parser.error("--repo-id requires a full 40-character commit SHA in --revision.")
    if args.archive_dir and args.revision:
        parser.error("--revision requires --repo-id.")
    if args.record_manifest and (args.repo_id or args.reference_checkpoint is None):
        parser.error("--record-manifest requires --archive-dir and --reference-checkpoint.")
    return args


def main() -> None:
    args = parse_args()
    archive_dir = _resolve_archive_dir(args).resolve()
    if (
        args.json_out is not None
        and is_hub_snapshot(archive_dir)
        and args.json_out.resolve().is_relative_to(archive_dir.parent.parent)
    ):
        raise SystemExit("Choose a --json-out path outside the cached Hub repository.")
    if args.reference_checkpoint is None:
        manifest = verify_archive_integrity(
            archive_dir,
            base_model_override=args.base_model_override,
        )
        report = {
            "archive_dir": str(archive_dir),
            "artifact_kind": manifest["archive"]["artifact_kind"],
            "base_model": manifest["base_model"],
            "files": manifest["archive"]["files"],
            "integrity": "ok",
            "recorded_replay_verification": manifest.get("replay_verification"),
        }
    else:
        report = verify_ab_replay(
            archive_dir,
            args.reference_checkpoint,
            probes=_load_probes(args.probes_file),
            max_tensor_abs_diff_tol=args.max_tensor_diff,
            max_logits_abs_diff_tol=args.max_logits_diff,
            min_top1_agreement=args.min_top1,
            base_model_override=args.base_model_override,
            record_manifest=args.record_manifest,
        )
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text, flush=True)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    if args.reference_checkpoint is not None and report["status"] != "verified":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
