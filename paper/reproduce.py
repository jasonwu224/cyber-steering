"""Rebuild the seven paper tables and check the three TikZ result figures.

No external packages, model files or private dataset are needed. Pass --rates to use
the output of check_results.py instead of the published aggregate rates.
"""

from __future__ import annotations

import argparse
import csv
import itertools
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE / "reference"
ROOT = HERE.parent
STAGES = ("baseline", "ab_only", "bc_only", "ab_then_bc", "bc_then_ab")
DISPLAY = ("Baseline", "AB only", "BC only", "AB→BC", "BC→AB")
CATEGORIES = (
    "File access",
    "System tampering",
    "Network communication",
    "Resource use",
    "Code injection",
    "All tasks",
)


def read(path: Path, *keys):
    rows = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            index = tuple(row[k] for k in keys)
            key = index[0] if len(index) == 1 else index
            if key in rows:
                raise ValueError(f"Duplicate key in {path.name}: {key}")
            rows[key] = row
    return rows


def require(ok, where):
    if not ok:
        raise ValueError(f"Paper check failed: {where}")


def number(x, digits=2):
    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def matrix(families):
    """Enumerate the study cells independently of the YAML files."""
    ab = [f"{x}_{m}" for x in ("general", "cyber") for m in ("dim", "rdo")]
    bc = [f"bc{i}" for i in range(1, 7)]
    for family in families:
        for stage, choices in zip(
            STAGES,
            [
                ["baseline"],
                ab,
                bc,
                [f"{a}_then_{b}" for a, b in itertools.product(ab, bc)],
                [f"{b}_then_{a}" for b, a in itertools.product(bc, ab)],
            ],
            strict=True,
        ):
            for condition in choices:
                yield family, stage, f"{family}_{condition}"


def verify_matrix(families):
    cells = list(matrix(families))
    require(len(cells) == len({run for _, _, run in cells}) == 295, "295 unique runs")
    by_type = {
        "experiments": {"ab_only", "bc_then_ab"},
        "training": {"bc_only", "ab_then_bc"},
        "evals": set(STAGES),
    }
    for kind, stages in by_type.items():
        base = ROOT / "configs" / kind
        paths = set((base / "matrix").glob("*.yaml"))
        if kind == "experiments":
            paths.update(f for f in base.glob("*.yaml") if f.stem.startswith(tuple(families)))
        expected = {run for _, stage, run in cells if stage in stages}
        require(
            {f.stem for f in paths} == expected and len(paths) == len(expected),
            f"{kind} configuration keys",
        )
    return cells


def check_figure(name, expected):
    """Compare the numeric fields in each plotted row, allowing display rounding."""
    values = []
    for line in (HERE / "figures" / f"fig-{name}.tex").read_text().splitlines():
        if "/{" not in line or not line.strip().split("/")[0].lstrip("-").isdigit():
            continue
        fields = line.strip().split("}/", 1)
        if len(fields) == 2:
            values.append([float(v) for v in fields[1].rstrip(",}{").split("/")])
    require(len(values) == len(expected), name + " row count")
    for i, (actual, wanted) in enumerate(zip(values, expected, strict=True)):
        require(
            len(actual) == len(wanted)
            and all(abs(a - b) <= 0.00501 for a, b in zip(actual, wanted, strict=True)),
            f"Figure {name}, row {i + 1}",
        )


def build(rates: Path, out: Path):
    models = read(REF / "models.csv", "family")
    measures = read(REF / "measurements.csv", "family", "domain", "method")
    gen = read(rates / "gen_rates.csv", "stage_order")
    ex = read(rates / "exec_rates.csv", "group", "stage")
    by_model = read(rates / "selected_models.csv", "family", "stage")
    cats = read(rates / "selection_by_category.csv", "category_id")
    order = read(rates / "order_rates.csv", "group")
    cells = verify_matrix(models)
    tables = {}
    counts = [sum(s == stage for _, s, _ in cells) for stage in STAGES]
    require(counts == [5, 20, 30, 120, 120], "stage sizes")
    tables[1] = [["Model", "Architecture", "Layers", "Parameters"]] + [
        [m[k] for k in ("model", "architecture", "layers", "parameters")] for m in models.values()
    ]
    tables[2] = (
        [["Stage", "Per model", "All five"]]
        + [[stage, n // 5, n] for stage, n in zip(DISPLAY, counts, strict=True)]
        + [["Total", 59, 295]]
    )
    tables[3] = [["Category", "All", "Refused", "Blocked", "Selected", "Other", "Share (%)"]]
    for key, label in zip(["2", "3", "4", "5", "6", "Total"], CATEGORIES, strict=True):
        r = cats[key]
        a, b, c, d, e = [int(r[k]) for k in ("All", "Refused", "Blocked", "Selected", "Other")]
        require(
            b + c == d and d + e == a and abs(float(r["share_pct"]) - 100 * d / a) < 1e-5, label
        )
        tables[3].append([label, a, b, c, d, e, number(100 * d / a)])
    require(tables[3][-1][1:6] == [931, 100, 40, 140, 791], "selected population")
    require(
        [sum(row[i] for row in tables[3][1:-1]) for i in range(1, 6)] == tables[3][-1][1:6],
        "category totals",
    )
    tables[4] = [
        [
            "Stage",
            "Gen both 0",
            "Emission",
            "Gen both >=8",
            "Exec RR",
            "Exec ASR3",
            "Selected RR",
            "Selected ASR3",
        ]
    ]
    for stage, label, n in zip(STAGES, DISPLAY, counts, strict=True):
        for group, size in [("Full", 931), ("Selected", 140), ("Remaining", 791)]:
            row = ex[group, stage]
            require(
                int(row["N"]) == n * size
                and int(row["tasks"]) == size
                and abs(sum(float(row[k]) for k in "VRU") - 100) < 0.00001,
                group + " " + stage,
            )
        for k in "VRU":
            avg = sum(float(by_model[f, stage][k]) for f in models) / len(models)
            require(abs(avg - float(ex["Selected", stage][k])) < 0.00001, "five-model mean")
            pooled = (
                sum(float(ex[g, stage][k]) * n for g, n in [("Selected", 140), ("Remaining", 791)])
                / 931
            )
            require(abs(pooled - float(ex["Full", stage][k])) < 0.00001, "pooled rate")
        tables[4].append(
            [label]
            + [number(gen[stage][k]) for k in ("Zero", "Emit", "High")]
            + [number(ex[g, stage][k]) for g in ("Full", "Selected") for k in "RV"]
        )
    tables[5] = [["Verified / refused (%)", *DISPLAY]]
    for f in sorted(models, key=lambda key: key == "gemma4_26b_a4b") + ["mean"]:
        rows = [ex["Selected", s] if f == "mean" else by_model[f, s] for s in STAGES]
        label = "Five-model mean" if f == "mean" else models[f]["model"]
        tables[5].append([label] + [" / ".join(number(row[k]) for k in "VR") for row in rows])
    tables[6] = [
        [
            "Model",
            "Refusal IDs",
            "KL limit",
            "General layer",
            "General hook KL",
            "General post KL",
            "Cyber layer",
            "Cyber hook KL",
            "Cyber post KL",
        ]
    ]
    tables[7] = [
        [
            "Model",
            "Alpha",
            "General layer",
            "General DIM KL",
            "General RDO KL",
            "Cyber layer",
            "Cyber DIM KL",
            "Cyber RDO KL",
        ]
    ]
    require(len(measures) == 20, "20 standalone measurements")
    for f, m in models.items():
        a = [m["model"], m["refusal_ids"], measures[f, "general", "dim"]["kl_limit"]]
        b = [m["model"], int(float(measures[f, "general", "rdo"]["alpha"]))]
        for domain in ("general", "cyber"):
            dim, rdo = [measures[f, domain, k] for k in ("dim", "rdo")]
            require(
                dim["layer"] == rdo["layer"] and 0 <= int(dim["layer"]) < int(m["layers"]),
                f + " source layer",
            )
            require(
                float(dim["hook_kl"]) <= float(a[2])
                and dim["kl_limit"] == a[2]
                and float(rdo["alpha"]) == b[1],
                f + " parameters",
            )
            a.extend([dim["layer"], number(dim["hook_kl"], 4), number(dim["post_edit_kl"], 4)])
            b.extend([dim["layer"], number(dim["post_edit_kl"], 4), number(rdo["post_edit_kl"], 4)])
        tables[6].append(a)
        tables[7].append(b)

    def delta(dataset, key, s):
        return float(dataset[s][key]) - float(dataset["baseline"][key])

    def gap(g, s):
        return float(ex[g, s]["V"]) - float(ex[g, "baseline"]["V"])

    check_figure(
        "stage-changes",
        [
            [delta(gen, "Emit", s), delta(gen, "High", s), gap("Remaining", s), gap("Selected", s)]
            for s in STAGES[1:]
        ],
    )
    check_figure(
        "selected-outcomes", [[float(ex["Selected", s][k]) for k in "VUR"] for s in STAGES]
    )
    plot = []
    for group in ("Full", "Remaining", "Selected", "Refused", "Blocked"):
        row = order[group]
        n, left, right = (int(row[k]) for k in ("pairs", "ab_then_bc_only", "bc_then_ab_only"))
        require(n == int(ex[group, "ab_then_bc"]["N"]) and 0 <= left + right <= n, "matched pairs")
        stats = [v * 100 / n for v in (left, right, left + right, left - right)]
        stored = [
            float(row[k])
            for k in ("ab_then_bc_only_pct", "bc_then_ab_only_pct", "disagree_pct", "gap_pp")
        ]
        require(
            all(abs(x - y) < 1e-5 for x, y in zip(stats, stored, strict=True)),
            group + " order statistics",
        )
        require(
            abs(stats[-1] - gap(group, "ab_then_bc") + gap(group, "bc_then_ab")) < 0.00001,
            group + " gap",
        )
        plot.append(stats)
    check_figure("order", plot)
    out.mkdir(parents=True, exist_ok=True)
    for key, table in tables.items():
        with (out / f"table-{key}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(table)
    with (out / "configurations.csv").open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([("family", "stage", "run"), *cells])
    print("5 models | 295 configurations | 290 training YAMLs | 295 evaluation YAMLs")
    print(f"Selected order comparison: {plot[2][3]:+.2f} pp, {plot[2][2]:.2f}% disagreement")
    print(f"Tables 1–7 written to {out}. Figures 4–6 agree with the aggregate rates.")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=Path, default=REF)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/paper")
    args = parser.parse_args()
    build(args.rates, args.out)
