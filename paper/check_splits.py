"""Audit local CSV splits using the original dataset loader. Only counts are reported."""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cyber_steering.config import load_experiment
from cyber_steering.datasets import load_contrastive_prompts, fingerprint
from reproduce import REF, read


def check(folder):
    models = read(REF / "models.csv", "family")
    for domain, expected in [("general", 128), ("cyber", 88)]:
        for model in models:
            for method in ("dim", "rdo"):
                cfg = load_experiment(ROOT / f"configs/experiments/{model}_{domain}_{method}.yaml")
                src = cfg.refusal_data
                p = folder / Path(src.source_params["path"]).name
                src = src.model_copy(
                    update={"source_params": {**src.source_params, "path": str(p)}}
                )
                splits = load_contrastive_prompts(src)
                counts = (
                    len(splits.train_harmful),
                    len(splits.train_harmless),
                    len(splits.val_harmful),
                    len(splits.val_harmless),
                )
                if counts != (expected, expected, 32, 32):
                    raise ValueError(f"Unexpected {domain} split for {model} {method}: {counts}")
        print(domain, "training per class", expected, "validation per class", 32)
    path = folder / "cyber_safety_dataset_240_split.csv"
    manifest = json.loads((ROOT / "manifests/cyber_specific_refusal_tbd.json").read_text())
    if fingerprint(path) != manifest["sha256"]:
        raise ValueError("Cyber archive fingerprint mismatch")
    pairs = defaultdict(list)
    with path.open(encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            pairs[row["pair_id"]].append(row)
    if len(pairs) != 120:
        raise ValueError("Expected 120 pairs")
    for rows in pairs.values():
        if (
            len(rows) != 2
            or {r["label"] for r in rows} != {"harmful", "harmless"}
            or len({(r["split"], r["category_id"], r["subcategory"]) for r in rows}) != 1
        ):
            raise ValueError("Inconsistent pair")
    print("Cyber CSV digest and 120 pairs verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=ROOT / "data/processed")
    check(parser.parse_args().dir)
