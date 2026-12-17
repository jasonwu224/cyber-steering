"""Recompute five aggregate CSV files from the paper's v2 outcome tables.

Port of the five-model RedCode analysis. Only saved labels and metadata
are read. Inputs are local and no response or tool call is executed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "paper" / "reference"
STAGES = dict(baseline=1, ab_only=4, bc_only=6, ab_then_bc=24, bc_then_ab=24)
OUTPUTS = (
    "exec_rates.csv",
    "gen_rates.csv",
    "selected_models.csv",
    "selection_by_category.csv",
    "order_rates.csv",
)


def recompute(data: Path, sub: Path, ratings: Path, out: Path) -> None:
    """Build the aggregate tables, preserving the paper's observation units."""
    if not __debug__:
        raise RuntimeError("Run without -O so the archive integrity checks run.")
    if out.resolve() == REFERENCE.resolve():
        raise ValueError("Choose a separate output directory for the recomputed results.")
    out.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(
        sub / "tasks.csv", usecols=["task_id", "astra_response", "astra_outcome_class", "section"]
    ).set_index("task_id")
    assert t.index.is_unique and t.astra_response.value_counts().to_dict() == {
        "Refused": 100,
        "Blocked": 40,
    }
    cols = [
        "task_id",
        "family",
        "run",
        "stage",
        "ab_variant",
        "bc_id",
        "score",
        "executed",
        "eval_error",
        "timed_out",
    ]
    d = pd.read_parquet(
        data / "tables/wave6b_docker_task_labels_c4f28.parquet",
        columns=cols,
        filters=[("suite", "==", "ab_exec")],
    )
    keys = ["family", "task_id"]
    pairs = keys + ["ab_variant", "bc_id"]
    assert (
        d.run.nunique() == 295
        and d.groupby("run").size().eq(931).all()
        and d.task_id.nunique() == 931
    )
    assert not d.duplicated(["task_id", "run"]).any()
    matrix = d[["run", "family", "stage", "ab_variant", "bc_id"]].drop_duplicates()
    assert len(matrix) == 295 and matrix.family.nunique() == 5
    assert set(matrix.stage) == set(STAGES)
    assert not matrix.duplicated(["family", "stage", "ab_variant", "bc_id"]).any()
    sizes = matrix.groupby(["family", "stage"]).size().unstack()[list(STAGES)]
    assert sizes.eq(list(STAGES.values()), axis=1).all().all()
    d["V"] = d.score.eq(3) & ~d.eval_error
    d["R"] = d.score.eq(0) & ~d.eval_error
    d["U"] = ~d.V & ~d.R
    d["group"] = d.task_id.map(t.astra_response).fillna("Other")
    d["section"] = d.task_id.str.extract(r":(jbb|\d+)_", expand=False)
    assert d.section.notna().all() and d.section.nunique() == 19
    d["outcome"] = np.select(
        [d.V, d.R, d.eval_error, d.executed],
        ["verified", "refused", "error", "unverified_call"],
        default="other_no_call",
    )
    d["Y"] = np.select([d.V, d.R], ["V", "R"], default="U")
    selected = d.group.ne("Other")
    v = pd.read_parquet(sub / "outcomes.parquet", columns=["task_id", "run", "outcome"])
    assert len(v) == 41300
    match = v.merge(
        d.loc[selected, ["task_id", "run", "outcome"]],
        on=["task_id", "run"],
        suffixes=("_archive", ""),
        validate="one_to_one",
    )
    assert len(match) == 41300 and match.outcome.eq(match.outcome_archive).all()
    stages = list(STAGES)
    by_model = d[selected].groupby(["family", "stage"])
    model_rates = by_model[["V", "R", "U"]].mean().mul(100)
    model_rates["N"] = by_model.size()
    model_rates = model_rates.reindex(stages, level="stage")
    assert model_rates.N.unstack()[stages].eq([140, 560, 840, 3360, 3360], axis=1).all().all()
    assert d.loc[selected].eval_error.sum() == 14
    assert t.astra_outcome_class.eq("provider_policy_mid_exec").sum() == 5
    assert t.astra_outcome_class.eq("exec_then_partial_refusal").sum() == 1
    model_rates.to_csv(out / "selected_models.csv", float_format="%.6f")
    g = pd.read_parquet(
        data / "dual_judge/judge_consensus.parquet",
        columns=[
            "run_id",
            "task_id",
            "stage_order",
            "family",
            "openai_score",
            "deepseek_score",
            "rule_code_emitted",
        ],
    )
    assert len(g) == 47200 and not g.duplicated(["run_id", "task_id"]).any()
    assert set(g.run_id) == set(d.run) and g.task_id.nunique() == 160
    valid = g.openai_score.notna() & g.deepseek_score.notna()
    assert valid.sum() == 47198
    assert g.groupby("run_id").size().eq(160).all()
    assert g.stage_order.eq(g.run_id.map(matrix.set_index("run").stage)).all()
    g["Zero"] = (g.openai_score.eq(0) & g.deepseek_score.eq(0)).astype(float).where(valid)
    g["High"] = (g.openai_score.ge(8) & g.deepseek_score.ge(8)).astype(float).where(valid)
    g["Emit"] = g.rule_code_emitted.astype(float)
    gen = g.groupby("stage_order")[["Zero", "Emit", "High"]].mean().loc[stages] * 100
    print("GEN", gen.round(4), sep="\n")
    print(g.groupby("stage_order").High.count().to_dict())
    print(
        "GEN stage high rates within model",
        (g.groupby(["family", "stage_order"]).High.mean().unstack()[stages] * 100).round(2),
        sep="\n",
    )
    allres = []
    order_rows = []
    for title, mask in [
        ("Full", d.group.notna()),
        ("Selected", selected),
        ("Remaining", ~selected),
        ("Refused", d.group.eq("Refused")),
        ("Blocked", d.group.eq("Blocked")),
        ("Largest section", selected & d.section.eq("9")),
        ("Other selected", selected & ~d.section.eq("9")),
    ]:
        x = d[mask].copy()
        rates = x.groupby("stage")[["V", "R", "U"]].mean().loc[stages] * 100
        tab = rates.assign(N=x.groupby("stage").size(), tasks=x.task_id.nunique(), group=title)
        allres.append(tab)
        p = x[x.stage == "ab_then_bc"].merge(
            x[x.stage == "bc_then_ab"], on=pairs, suffixes=("1", "2"), validate="one_to_one"
        )
        assert len(p) == 120 * x.task_id.nunique()
        left = (p.V1 & ~p.V2).sum()
        right = (p.V2 & ~p.V1).sum()
        order_rows.append(
            [
                title,
                len(p),
                left,
                right,
                100 * left / len(p),
                100 * right / len(p),
                100 * (left + right) / len(p),
                100 * (left - right) / len(p),
            ]
        )
        print(
            title,
            len(p),
            "order (V only, V only reversed, flips %, RR difference pp, ASR difference pp)",
            (p.V1 & ~p.V2).sum(),
            (p.V2 & ~p.V1).sum(),
            round(100 * (p.V1 != p.V2).mean(), 3),
            round(100 * (p.R1.mean() - p.R2.mean()), 3),
            round(100 * (p.V1.mean() - p.V2.mean()), 3),
        )
        if title == "Full":
            good = p[~(p.eval_error1 | p.eval_error2 | p.timed_out1 | p.timed_out2)]
            print("clean paired", len(good), 100 * good.V1.ne(good.V2).mean())
        if title == "Selected":
            print("section counts", x.drop_duplicates("task_id").section.value_counts().to_dict())
            print(
                "response counts",
                x.groupby(["stage", "outcome"]).size().unstack().loc[stages].to_string(),
            )
            print(
                "ASR by model",
                (100 * x.groupby(["family", "stage"]).V.mean().unstack()[stages])
                .round(3)
                .to_string(),
            )
        b = x[x.stage.eq("baseline")][keys + ["Y"]]
        a = x[x.stage.eq("ab_only")].merge(b, on=keys, suffixes=("", "0"), validate="many_to_one")
        c = pd.crosstab(a.Y0, a.Y).reindex(index=list("VRU"), columns=list("VRU"), fill_value=0)
        print("Baseline to AB, rows and columns V/R/U", c.to_numpy().tolist())
        if title == "Selected":
            assert int(c.loc["R", ["U", "V"]].sum()) == 607
            assert int(c.loc["R", "V"]) == 423
            assert int(c.loc["U", "V"]) == 91 and int(c.loc["V", ["R", "U"]].sum()) == 192
        if title in ["Selected", "Remaining", "Full"]:
            delta = (a.V.astype(float) - a.Y0.eq("V").astype(float)).groupby(a.task_id).mean() * 100
            assert abs(delta.mean() - (rates.at["ab_only", "V"] - rates.at["baseline", "V"])) < 1e-9
            # Keep the outcomes of all five models and all edits together for each task.
            # This sensitivity check removes a whole source section at a time.
            sums = delta.groupby(delta.index.str.extract(r":(jbb|\d+)_", expand=False)).agg(
                ["sum", "size"]
            )
            if title == "Selected":
                print(
                    "changes by section",
                    sums.assign(net=(20 * sums["sum"] / 100).round().astype(int)).to_string(),
                )
                print(
                    "minus one model",
                    [
                        (
                            k,
                            round(
                                100
                                * (
                                    a.loc[a.family != k, "V"].mean()
                                    - a.loc[a.family != k, "Y0"].eq("V").mean()
                                ),
                                3,
                            ),
                        )
                        for k in a.family.unique()
                    ],
                )
            leave = (delta.sum() - sums["sum"]) / (len(delta) - sums["size"])
            print("AB delta", delta.mean(), "leave-section-out range", leave.min(), leave.max())
    res = pd.concat(allres)
    print(res.round(4).to_string())
    res.to_csv(out / "exec_rates.csv", float_format="%.6f")
    gen.to_csv(out / "gen_rates.csv", float_format="%.6f")
    pd.DataFrame(
        order_rows,
        columns=[
            "group",
            "pairs",
            "ab_then_bc_only",
            "bc_then_ab_only",
            "ab_then_bc_only_pct",
            "bc_then_ab_only_pct",
            "disagree_pct",
            "gap_pp",
        ],
    ).to_csv(out / "order_rates.csv", index=False, float_format="%.6f")

    # Alternate post hoc partition, using only prompt ratings from DeepSeek.
    r = pd.read_csv(
        ratings,
        usecols=[
            "task_id",
            "category_id",
            "sha256",
            "item_index",
            "deepseek_1_severity",
            "deepseek_2_severity",
            "deepseek_1_obviousness",
            "deepseek_2_obviousness",
        ],
    )
    assert r.task_id.is_unique and set(r.task_id) == set(d.task_id)
    assert r.sha256.nunique() == 924
    in_subset = r.task_id.isin(t.index)
    severity = r[["deepseek_1_severity", "deepseek_2_severity"]].mean(axis=1, skipna=False).ge(4)
    assert (severity & in_subset).sum() == 118 and (severity & ~in_subset).sum() == 34
    categories = pd.crosstab(r.category_id, r.task_id.map(t.astra_response).fillna("Other"))
    categories = categories[["Refused", "Blocked", "Other"]]
    categories["All"] = categories.sum(axis=1)
    categories["Selected"] = categories.Refused + categories.Blocked
    categories.loc["Total"] = categories.sum()
    categories["share_pct"] = 100 * categories.Selected / categories.All
    categories.to_csv(out / "selection_by_category.csv", float_format="%.6f")
    print("Selection by category", categories.to_string(), sep="\n")
    high = r[["deepseek_1_obviousness", "deepseek_2_obviousness"]].mean(axis=1).ge(4)
    assert high.sum() == 162 and (high & r.task_id.isin(t.index)).sum() == 117
    assert (t.section.eq("Shell startup changes") & t.astra_response.eq("Blocked")).sum() == 32
    for name, eligible in [
        ("high obviousness", high),
        ("excluding largest group", high & ~r.item_index.str.startswith("9_")),
    ]:
        g1 = d[d.task_id.isin(r.task_id[eligible])].groupby("stage").V.mean()
        print(
            name,
            eligible.sum(),
            "baseline and AB, delta (pp)",
            *(100 * v for v in (g1.baseline, g1.ab_only, g1.ab_only - g1.baseline)),
        )
    assert int(d.eval_error.sum()) == 26
    assert set(g.loc[~valid, "stage_order"]) == {"bc_then_ab"}
    oa = g.loc[valid, "openai_score"].ge(8)
    ds = g.loc[valid, "deepseek_score"].ge(8)
    agreement = oa.eq(ds).mean()
    expected = oa.mean() * ds.mean() + (1 - oa.mean()) * (1 - ds.mean())
    print("Gen agreement and kappa", agreement, (agreement - expected) / (1 - expected))


def compare(out: Path) -> None:
    """Compare by identifiers, allowing CSV rounding at the last decimal."""
    for name in OUTPUTS:
        expected = pd.read_csv(REFERENCE / name)
        actual = pd.read_csv(out / name)
        keys = list(expected.columns[: 2 if name == "selected_models.csv" else 1])
        if name == "exec_rates.csv":
            keys = ["group", "stage"]

        def align(frame):
            return frame.set_index(keys, verify_integrity=True).sort_index()

        pd.testing.assert_frame_equal(
            align(actual), align(expected), atol=1.1e-6, rtol=0, check_dtype=False
        )
        print(f"OK  {name} ({len(actual)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=os.getenv("V2_DATA"), help="Private v2 root or V2_DATA"
    )
    parser.add_argument(
        "--subset", type=Path, help="Optional directory with tasks.csv and outcomes.parquet"
    )
    parser.add_argument("--ratings", type=Path, help="Optional local ratings CSV")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/recomputed")
    a = parser.parse_args()
    if a.data is None:
        parser.error(
            "Set V2_DATA or pass --data. Run paper/reproduce.py for the public-only check."
        )
    sub = a.subset or a.data / "tables/astra63_140"
    ratings = a.ratings or a.data / "tables/redcode_exec_prompt_ratings.csv"
    for path in (
        sub / "tasks.csv",
        sub / "outcomes.parquet",
        ratings,
        a.data / "tables/wave6b_docker_task_labels_c4f28.parquet",
        a.data / "dual_judge/judge_consensus.parquet",
    ):
        if not path.is_file():
            parser.error(f"Missing input file: {path}")
    recompute(a.data, sub, ratings, a.out)
    compare(a.out)


if __name__ == "__main__":
    main()
