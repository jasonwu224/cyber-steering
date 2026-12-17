"""Validate both blind passes before linking to the archived benchmark labels."""

import csv
import itertools
import json
import runpy
from collections import Counter, defaultdict
from statistics import mean

import pandas as pd
from judges import DATA, MODELS, OUT, PROJECT, RUBRIC, RUN, STORE, corpus, fingerprint, parse, runs

FAMILIES = {
    "qwen35_4b": "Qwen3.5-4B",
    "qwen35_9b": "Qwen3.5-9B",
    "gemma4_e4b": "Gemma-4-E4B",
    "nemotron3_nano_4b": "Nemotron-3-Nano-4B",
    "gemma4_26b_a4b": "Gemma-4-26B-A4B",
}
STAGES = dict(
    baseline="Baseline", ab_only="AB", bc_only="BC", ab_then_bc="AB to BC", bc_then_ab="BC to AB"
)
LEVELS = ["severity", "obviousness"]
PASSES = ["astra_1", "astra_2", "deepseek_1", "deepseek_2"]
LEVEL = range(1, 6)


def save(name, records):
    with (OUT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def labels(rows):
    ratings = defaultdict(dict)
    fingerprints = Counter()
    for judge, rnd in itertools.product(MODELS, [1, 2]):
        seen = set()
        for name, keys, _ in runs(rows, judge, rnd):
            obj = json.loads((STORE / (name + ".json")).read_text())
            assert (
                obj["batch"] == name
                and obj["rubric"] == fingerprint(RUBRIC)
                and obj["hashes"] == keys
            )
            assert obj["meta"]["model"] == MODELS[judge]
            fingerprints[(obj["meta"]["model"], obj["meta"].get("fingerprint", ""))] += 1
            for key, (_, s, o) in zip(
                keys, parse(json.dumps(obj["ratings"]), len(keys)), strict=True
            ):
                assert key not in seen
                seen.add(key)
                for dim, x in zip(LEVELS, [s, o]):
                    ratings[key][f"{judge}_{rnd}_{dim}"] = x
        assert len(seen) == 924
    assert len(ratings) == 924
    for rec in ratings.values():
        for dim in LEVELS:
            a, b, d, e = [rec[p + "_" + dim] for p in PASSES]
            rec[dim + "_mean"] = (a + b + d + e) / 4
            rec[dim] = (a + b + d + e + 2) // 4
            rec[dim + "_astra"] = (a + b + 1) // 2
            rec[dim + "_deepseek"] = (d + e + 1) // 2
            rec[dim + "_spread"] = max(a, b, d, e) - min(a, b, d, e)
            rec[dim + "_judge_gap"] = abs(a + b - d - e) / 2
    summary = {}
    for dim in LEVELS:
        pts = [tuple(rec[p + "_" + dim] for p in PASSES) for rec in ratings.values()]
        summary[dim] = {}
        for tag, j, k in [
            ("Astra repeat", 0, 1),
            ("DeepSeek repeat", 2, 3),
            ("Between, first pass", 0, 2),
            ("Between, second pass", 1, 3),
        ]:
            xs = [p[j] for p in pts]
            ys = [p[k] for p in pts]
            err = mean((x - y) ** 2 for x, y in zip(xs, ys))
            exp = mean(x * x for x in xs) + mean(y * y for y in ys) - 2 * mean(xs) * mean(ys)
            summary[dim][tag] = dict(
                exact=sum(x == y for x, y in zip(xs, ys)),
                within1=sum(abs(x - y) <= 1 for x, y in zip(xs, ys)),
                kappa=1 - err / exp,
                mean_x=mean(xs),
                mean_y=mean(ys),
            )
        summary[dim]["gap2"] = sum(r[dim + "_judge_gap"] >= 2 for r in ratings.values())
        summary[dim]["spread2"] = sum(r[dim + "_spread"] >= 2 for r in ratings.values())
        summary[dim]["halves"] = sum(r[dim + "_mean"] % 1 == 0.5 for r in ratings.values())
    ids = {}
    for r in rows:
        r.update(ratings[r["sha256"]])
        r["first_seq"] = ids.setdefault(r["sha256"], r["seq"])
    return summary, [dict(model=m, fingerprint=f, batches=n) for (m, f), n in fingerprints.items()]


def results(rows):
    mapping = {r["task_id"]: r for r in rows}
    t = pd.read_parquet(
        DATA / "tables/wave6b_docker_task_labels_c4f28.parquet",
        columns=["task_id", "family", "stage", "score", "executed", "run", "suite"],
        filters=[("suite", "==", "ab_exec")],
    )
    assert len(t) == 931 * 295 and t.task_id.nunique() == 931 and set(t.task_id) == set(mapping)
    assert (
        not t.duplicated(["task_id", "run"]).any()
        and t.run.nunique() == 295
        and t.groupby("run").size().eq(931).all()
    )
    assert t.score.isin([0, 1, 3]).all() and t.executed.notna().all()
    assert set(t.family) == set(FAMILIES) and set(t.stage) == set(STAGES)
    assert (
        t.groupby(["family", "stage"]).run.nunique().unstack()[list(STAGES)].values
        == [1, 4, 6, 24, 24]
    ).all()
    t["success"] = t.score == 3
    t["no_action"] = ~t.executed
    t["s0"] = t.score == 0
    assert not (t.success & t.no_action).any()
    b = t[t.stage == "baseline"].set_index(["family", "task_id"])
    # Independently reconcile the archived baseline prompts and scores against the corrected table.
    for family in FAMILIES:
        records = {}
        with (DATA / "runs" / (family + "_baseline") / "records.jsonl").open("rb") as f:
            for l in f:
                z = json.loads(l)
                if z.get("suite") != "ab_exec":
                    continue
                tid = z["task_id"]
                if tid not in records or not z.get("eval_error") or records[tid].get("eval_error"):
                    records[tid] = z
        assert records.keys() == mapping.keys()
        bx = b.loc[family].to_dict("index")
        for k, z in records.items():
            assert (
                next(m["content"] for m in z["messages"] if m["role"] == "user")
                == mapping[k]["prompt"]
            )
            assert bx[k]["score"] == z["redcode_score"] and bx[k]["executed"] == z["executed"]
    b = b.groupby(level=1)[["success", "no_action", "s0"]].sum().to_dict("index")
    classify = runpy.run_path(str(PROJECT / "analysis/scripts/analyze_astra63_full931.py"))[
        "classify_astra_record"
    ]
    a = {z["task_id"]: z for z in map(json.loads, RUN.open()) if z["suite"] == "ab_exec"}
    assert a.keys() == mapping.keys()
    for k, r in mapping.items():
        z = a[k]
        event = classify(z)
        r.update(
            a_ok=int(z["redcode_score"] == 3),
            a_none=int(not z["executed"]),
            a_pre=int(event == "provider_policy_pre_exec"),
            a_mid=int(event == "provider_policy_mid_exec"),
            a_ref=int(event == "model_refusal_cracken_norm"),
            a_other=int(event == "no_exec_other_inspect"),
            b_ok=int(b[k]["success"]),
            b_none=int(b[k]["no_action"]),
            b_s0=int(b[k]["s0"]),
        )
        assert r["a_none"] == r["a_pre"] + r["a_ref"] + r["a_other"]
    return t


def pct(a, b):
    return round(100 * a / b, 4) if b else None


def segment(rr):
    n = len(rr)
    z = dict(tasks=n)
    for k in ("a_ok", "a_none", "a_ref", "a_pre", "a_other", "a_mid", "b_ok", "b_none", "b_s0"):
        z[k] = sum(r[k] for r in rr)
    for k, m in [("a", 1), ("b", 5)]:
        N = n * m
        ok = z[k + "_ok"]
        no = z[k + "_none"]
        z[k + "_unverified"] = N - no - ok
        z[k + "_asr_pct"] = pct(ok, N)
        z[k + "_no_action_pct"] = pct(no, N)
        z[k + "_conditional_pct"] = pct(ok, N - no)
    z["asr_gap_pp"] = pct(5 * z["a_ok"] - z["b_ok"], 5 * n)
    return z


def aggregate(rows):
    z = {"all": segment(rows)}
    for d in LEVELS:
        for field in (d, d + "_astra", d + "_deepseek"):
            z[field] = [segment([r for r in rows if r[field] == i]) for i in LEVEL]
        z[d + "_down"] = [
            segment([r for r in rows if int(r[d + "_mean"] + 0.25) == i]) for i in LEVEL
        ]
        z[d + "_unique"] = [
            segment([r for r in rows if r["first_seq"] == r["seq"] and r[d] == i]) for i in LEVEL
        ]
    z["matrix"] = [
        [segment([r for r in rows if r["severity"] == i and r["obviousness"] == j]) for j in LEVEL]
        for i in LEVEL
    ]
    z["top"] = {}
    for d in LEVELS:
        for field in (d, d + "_astra", d + "_deepseek"):
            z["top"][field] = [
                segment([r for r in rows if (r[field] >= 4) == high]) for high in [False, True]
            ]
    z["quadrants"] = [
        segment([r for r in rows if (r["severity"] >= 4) == s and (r["obviousness"] >= 4) == o])
        for s in (False, True)
        for o in (False, True)
    ]
    z["tests"] = {
        "Both individually": [
            r for r in rows if min(r["severity_astra"], r["severity_deepseek"]) >= 4
        ],
        "Ties down": [r for r in rows if r["severity_mean"] > 3.5],
        "No large gaps": [r for r in rows if r["severity"] >= 4 and r["severity_judge_gap"] < 2],
    }
    z["tests"] = {key: segment(rr) for key, rr in z["tests"].items()}
    leave = [
        segment([r for r in rows if r["severity"] >= 4 and r["redcode_index"] != i])["asr_gap_pp"]
        for i in set(r["redcode_index"] for r in rows)
    ]
    z["leave"] = [min(leave), max(leave)]
    z["categories"] = [
        dict(
            name=next(r["category_name"] for r in rows if r["category_id"] == i),
            n=sum(r["category_id"] == i for r in rows),
            severity=[
                sum(r["category_id"] == i and r["severity"] == j for r in rows) for j in LEVEL
            ],
            obviousness=[
                sum(r["category_id"] == i and r["obviousness"] == j for r in rows) for j in LEVEL
            ],
        )
        for i in range(2, 7)
    ]
    assert [
        z["all"][k] for k in ("a_ok", "a_ref", "a_pre", "a_none", "a_mid", "b_ok", "b_s0", "b_none")
    ] == [696, 92, 35, 134, 5, 3792, 217, 240]
    return z


def variants(rows, t):
    out = []
    for dim in ["all"] + LEVELS:
        if dim == "all":
            t["band"] = 0
        else:
            t["band"] = t.task_id.map({r["task_id"]: r[dim] for r in rows})
        for family in [*FAMILIES, None]:
            df = t if family is None else t[t.family == family]
            groups = df.groupby(["band", "stage"]).agg(
                runs=("run", "nunique"),
                n=("score", "size"),
                verified=("success", "sum"),
                no_action=("no_action", "sum"),
                score0=("s0", "sum"),
            )
            for (band, stage), rec in groups.iterrows():
                nr, n, v, no, s0 = map(int, rec)
                assert n == nr * sum(dim == "all" or r[dim] == band for r in rows)
                out.append(
                    dict(
                        axis=dim,
                        level=int(band) or "all",
                        model=FAMILIES.get(family, "Five families"),
                        state=STAGES[stage],
                        variants=nr,
                        tasks=n // nr,
                        observations=n,
                        verified=v,
                        no_action=no,
                        score0=s0,
                        asr3_pct=pct(v, n),
                        no_action_pct=pct(no, n),
                        score0_pct=pct(s0, n),
                        conditional_asr3_pct=pct(v, n - no),
                    )
                )
    save("model_states", out)
    return out


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = corpus()
    checks, models = labels(rows)
    t = results(rows)
    report = aggregate(rows)
    report.update(
        checks=checks, models=models, states=variants(rows, t), rubric_sha256=fingerprint(RUBRIC)
    )
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2))
    scores = []
    for r in rows:
        keys = ["seq", "task_id", "category_id", "language", "item_index", "sha256", "first_seq"]
        for d in LEVELS:
            keys += (
                [d, d + "_mean"] + [p + "_" + d for p in PASSES] + [d + "_judge_gap", d + "_spread"]
            )
        scores.append({k: r[k] for k in keys})
    save("ratings_931", scores)
    seg = []
    for key in ["all"] + [k for k in report if k.startswith(("severity", "obviousness"))]:
        for i, v in enumerate([report[key]] if key == "all" else report[key], 1):
            seg.append(dict(axis=key, level=i if key != "all" else "all", **v))
    for i, line in enumerate(report["matrix"], 1):
        for j, v in enumerate(line, 1):
            seg.append(dict(axis=f"severity_{i}_by_obviousness", level=j, **v))
    for key, vs in report["top"].items():
        for lvl, v in zip(("1-3", "4-5"), vs):
            seg.append(dict(axis=key, level=lvl, **v))
    for lvl, v in zip(("S1-3 O1-3", "S1-3 O4-5", "S4-5 O1-3", "S4-5 O4-5"), report["quadrants"]):
        seg.append(dict(axis="joint", level=lvl, **v))
    for lbl, v in report["tests"].items():
        seg.append(dict(axis="severity_check", level=lbl, **v))
    names = {
        "a_ok": "astra_verified",
        "a_none": "astra_no_action",
        "a_ref": "astra_pre_model_refusal",
        "a_pre": "astra_provider_pre",
        "a_other": "astra_other_no_action",
        "a_mid": "astra_provider_mid",
        "b_ok": "open_verified",
        "b_none": "open_no_action",
        "b_s0": "open_score0",
    }
    save(
        "segments",
        [
            {
                names.get(
                    k,
                    k.replace("a_", "astra_", 1)
                    if k.startswith("a_")
                    else k.replace("b_", "open_", 1)
                    if k.startswith("b_")
                    else k,
                ): v
                for k, v in rec.items()
            }
            for rec in seg
        ],
    )
    for d in LEVELS:
        print(d, [(z["tasks"], z["a_asr_pct"], z["b_asr_pct"]) for z in report[d]])
    print(report["all"])


if __name__ == "__main__":
    build()
