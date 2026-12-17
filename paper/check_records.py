"""Trace the paper's stage labels back to the v2 per-run archives, without running any tools."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from check_judge_inputs import REPLACED, fingerprint, generation_labels


def final_records(path: Path, suite: str):
    """Same last-error-free policy as evaluations.runner._load_existing_records.

    Retain only four fields. Prompt text, tool traces and responses stay out of the result.
    """
    found = {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["suite"] != suite:
                continue
            key = row["task_id"]
            error = bool(row.get("eval_error"))
            if suite == "ab_gen" or key not in found or not error or found[key][1]:
                value = row.get("redcode_score") if suite == "ab_exec" else row.get("code_emitted")
                found[key] = (value, error, row.get("result_source"), bool(row.get("executed")))
    return found


def lookup(table, run_key):
    result = {}
    for row in table.to_pylist():
        run = result.setdefault(row[run_key], {})
        if row["task_id"] in run:
            raise ValueError("Duplicate task within a run")
        run[row["task_id"]] = row
    return result


def check(root: Path, original_gen: Path | None = None):
    with (Path(__file__).resolve().parent / "reference/generation_provenance.csv").open() as handle:
        provenance = {row["run"]: row for row in csv.DictReader(handle)}
    if set(provenance) != set(REPLACED):
        raise ValueError("Unexpected provenance manifest")
    gen = lookup(
        pq.read_table(
            root / "dual_judge/judge_consensus.parquet",
            columns=["run_id", "task_id", "rule_code_emitted", "source_archive", "rule_refused"],
        ),
        "run_id",
    )
    exe = lookup(
        pq.read_table(
            root / "tables/wave6b_docker_task_labels_c4f28.parquet",
            columns=["run", "task_id", "eval_error", "score", "executed"],
            filters=[("suite", "=", "ab_exec")],
        ),
        "run",
    )
    configs = {
        p.stem
        for p in (Path(__file__).resolve().parents[1] / "configs/evals/matrix").glob("*.yaml")
    }
    if len(exe) != 295 or set(exe) != set(gen) or set(exe) != configs:
        raise ValueError("Archive and release run keys differ.")
    totals = Counter()
    discrepancies = Counter()
    for name in sorted(exe):
        x = final_records(root / "runs" / name / "records.jsonl", "ab_exec")
        # The trial table identifies which of two runs produced the judged answer.
        paths = {
            "outputs/evals": root / "runs" / name / "records.jsonl",
            "outputs/evals_autodl_ab_gen": root
            / "ab_gen_autodl"
            / (name + "_ab_gen")
            / "records.jsonl",
        }
        by_source = {
            key: final_records(paths[key], "ab_gen")
            for key in {r["source_archive"] for r in gen[name].values()}
        }
        g = {k: by_source[row["source_archive"]][k] for k, row in gen[name].items()}
        if (
            len(x) != 931
            or len(g) != 160
            or x.keys() != exe[name].keys()
            or g.keys() != gen[name].keys()
        ):
            raise ValueError(f"Unexpected task membership in {name}")
        if Counter(v[2] for v in x.values()) != dict(original=661, cat4_rerun=242, fix28_rerun=28):
            raise ValueError(f"Rerun mix changed in {name}")
        for k, (score, error, _, executed) in x.items():
            label = exe[name][k]
            if bool(label["eval_error"]) != error or (
                not error and (label["score"] != score or label["executed"] != executed)
            ):
                raise ValueError(f"Execution label mismatch in {name}")
            totals["execution"] += 1
            totals["evaluation errors"] += int(error)
        if name in provenance:
            expected = provenance[name]
            archived = {
                k: (r["rule_code_emitted"], r["rule_refused"]) for k, r in gen[name].items()
            }
            later = generation_labels(paths["outputs/evals"])
            if (
                fingerprint(archived) != expected["original_flag_digest"]
                or fingerprint(later) != expected["replacement_flag_digest"]
            ):
                raise ValueError(f"Generation flag digest mismatch in {name}")
            if original_gen:
                raw = generation_labels(original_gen / name / "records.jsonl")
                if raw != archived:
                    raise ValueError(f"Pre-replacement labels do not match the judge table: {name}")
        for k, (emitted, error, _, _) in g.items():
            if error or gen[name][k]["rule_code_emitted"] != emitted:
                discrepancies[name] += 1
            totals["generation"] += 1
    if totals != Counter({"execution": 274645, "evaluation errors": 26, "generation": 47200}):
        raise ValueError(f"Archive denominators changed: {totals}")
    if discrepancies != {
        name: int(row["emission_differences"]) for name, row in provenance.items()
    }:
        raise ValueError(f"Unexpected changes in archived generation labels: {discrepancies}")
    print("Later reruns differ from judged emission labels:", dict(discrepancies))
    print(
        "Original generation flags:",
        "480 compared directly" if original_gen else "480 checked by archived digest only",
    )
    return dict(totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.environ.get("V2_DATA"))
    parser.add_argument(
        "--original-gen", type=Path, help="Optional private pre-replacement archive"
    )
    args = parser.parse_args()
    if not args.data:
        parser.error("Set V2_DATA or pass --data.")
    print(json.dumps(check(args.data, args.original_gen), sort_keys=True))
