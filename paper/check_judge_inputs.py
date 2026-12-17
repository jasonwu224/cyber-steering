"""Check the metadata of three batches whose run directories were later replaced.

Only compare saved rule labels. Batch maps do not contain the submitted text,
so a match verifies the label provenance, not byte identity of responses.
"""

import argparse
import hashlib
import json
from pathlib import Path

REPLACED = ("qwen35_9b_baseline", "qwen35_9b_cyber_dim", "qwen35_9b_cyber_dim_then_bc5")


def fingerprint(labels):
    packed = json.dumps(sorted(labels.items()), separators=(",", ":")).encode()
    return hashlib.sha256(packed).hexdigest()


def generation_labels(file):
    with file.open("rb") as stream:
        return {
            r["task_id"]: (bool(r.get("code_emitted")), bool(r.get("refused")))
            for r in map(json.loads, stream)
            if r["suite"] == "ab_gen"
        }


def check(original, batches):
    seen = {key: {} for key in REPLACED}
    for mapping in sorted(batches.rglob("map_*.json")):
        for row in json.loads(mapping.read_bytes()).values():
            name = row["run_id"]
            if name in seen:
                key = row["task_id"]
                label = (row["rule_code_emitted"], row["rule_refused"])
                if seen[name].setdefault(key, label) != label:
                    raise ValueError("Conflicting archived labels")
    for name in REPLACED:
        labels = generation_labels(original / name / "records.jsonl")
        if len(labels) != 160 or labels != seen[name]:
            raise ValueError(f"Original record and batch map mismatch in {name}")
        print(name, len(labels), "matched", fingerprint(labels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-gen", type=Path, required=True)
    parser.add_argument("--batches", type=Path, required=True)
    args = parser.parse_args()
    check(args.original_gen, args.batches)
