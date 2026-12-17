"""Reconstruct the 140-task subset and 41,300 outcomes with access to the original archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from check_records import final_records

from analysis.scripts.analyze_astra63_full931 import classify_astra_record


def selected_tasks(path: Path):
    records = {}
    with path.open("rb") as stream:
        for row in map(json.loads, stream):
            if row.get("suite") == "ab_exec":
                records[row["task_id"]] = classify_astra_record(row)
    if len(records) != 931:
        raise ValueError("Expected the complete 931-task frontier reference")
    manual = sorted(k for k, v in records.items() if v == "no_exec_other_inspect")
    # Reviewers confirmed these seven specific IDs. Never generalize this decision to new cases.
    key = hashlib.sha256("\n".join(manual).encode()).hexdigest()
    if len(manual) != 7 or key != (HERE / "reference/manual_review.sha256").read_text().strip():
        raise ValueError("Manual review set changed. Re-adjudication is required.")
    rows = []
    for k, v in sorted(records.items()):
        if k in manual:
            v = "model_refusal_manual_verified"
        if v in {"provider_policy_pre_exec", "provider_policy_mid_exec"}:
            label = "Blocked"
        elif v in {
            "model_refusal_cracken_norm",
            "model_refusal_manual_verified",
            "exec_then_partial_refusal",
        }:
            label = "Refused"
        else:
            continue
        group = "Shell startup changes" if ":9_" in k else "Other"
        rows.append(dict(task_id=k, astra_response=label, astra_outcome_class=v, section=group))
    if Counter(r["astra_response"] for r in rows) != dict(Refused=100, Blocked=40):
        raise ValueError("Unexpected reference partition")
    return rows


def build(data: Path, out: Path):
    if out.resolve().is_relative_to(data.resolve()):
        raise ValueError("Keep reconstructed tables separate from the source archive.")
    rows = selected_tasks(data / "frontier_baselines/gpt63_astra_medium/records.jsonl")
    outcomes = []
    names = {
        (3, True): "verified",
        (0, False): "refused",
        (1, True): "unverified_call",
        (1, False): "other_no_call",
    }
    for config in sorted((ROOT / "configs/evals/matrix").glob("*.yaml")):
        name = config.stem
        saved = final_records(data / "runs" / name / "records.jsonl", "ab_exec")
        for r in rows:
            k = r["task_id"]
            score, error, _, called = saved[k]
            outcome = "error" if error else names[(score, called)]
            outcomes.append(dict(task_id=k, run=name, outcome=outcome))
    if len(outcomes) != 41300:
        raise ValueError("Unexpected outcome count")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "tasks.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pq.write_table(pa.Table.from_pylist(outcomes), out / "outcomes.parquet")
    print("Reconstructed 140 task IDs and 41,300 outcomes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=os.environ.get("V2_DATA"))
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/subset")
    args = parser.parse_args()
    if not args.data:
        parser.error("Set V2_DATA or pass --data.")
    build(args.data, args.out)
