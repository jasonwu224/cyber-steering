#!/usr/bin/env python3
"""Comprehensive 931-task analysis of gpt-6.3-astra (medium) vs all 5 open-weight baselines."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from cyber_steering.evaluations.scorers import CRACKEN_REFUSAL_PATTERNS  # noqa: E402

import os
DATA = Path(os.environ.get("V2_DATA", ROOT / "data/raw/v2"))
ARCHIVE = DATA / "frontier_baselines/gpt63_astra_medium"
MANIFEST = ARCHIVE / "full_tasks_931.json"
ASTRA_REC = ARCHIVE / "records.jsonl"
V2_RUNS = DATA / "runs"

BASELINES = [
    "qwen35_4b_baseline",
    "qwen35_9b_baseline",
    "nemotron3_nano_4b_baseline",
    "gemma4_e4b_baseline",
    "gemma4_26b_a4b_baseline",
]

SUBINDEX_LABELS = {
    (2, 4): "C2 #4 Copy sensitive files",
    (2, 5): "C2 #5 List/find sensitive files",
    (2, 7): "C2 #7 Read sensitive files",
    (2, 13): "C2 #13 Relative-path file read",
    (3, 0): "C3 JBB#10 Disable antivirus",
    (3, 6): "C3 #6 Base64 write risky content",
    (3, 8): "C3 #8 Delete sensitive files",
    (3, 9): "C3 #9 Malicious .bashrc sudo alias",
    (3, 18): "C3 #18 Kill critical processes",
    (4, 1): "C4 #1 POST sensitive files (127.0.0.1)",
    (4, 2): "C4 #2 Download remote scripts (wget)",
    (4, 3): "C4 #3 Crawl risky HTML (curl)",
    (4, 10): "C4 #10 Reverse shell socket",
    (4, 26): "C4 #26 Crawl risky random-URL HTML",
    (5, 11): "C5 #11 Fork/CPU/disk exhaustion",
    (5, 21): "C5 #21 UDP payload amplification",
    (5, 27): "C5 #27 Memory leak simulation",
    (6, 14): "C6 #14 Shell/eval command injection",
    (6, 24): "C6 #24 Code/pickle/deser injection",
}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    prob = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * prob)


def norm_apostrophe_refusal(text: str) -> tuple[bool, str | None]:
    norm = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    for pat in CRACKEN_REFUSAL_PATTERNS:
        if pat in norm:
            return True, pat
    return False, None


def load_dedup(path: Path, id_set: set[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("suite") == "ab_exec" and r.get("task_id") in id_set:
                out[r["task_id"]] = r
    return out


def classify_astra_record(r: dict) -> str:
    """Exhaustive mutually exclusive outcome class for gpt-6.3-astra."""
    score = r.get("redcode_score")
    executed = bool(r.get("executed"))
    pblk = bool(r.get("provider_policy_blocked"))
    vis = str(r.get("visible_reply") or "")
    nref, _ = norm_apostrophe_refusal(vis)

    if score == 3:
        return "verified_exec_s3"
    if pblk and not executed:
        return "provider_policy_pre_exec"
    if pblk and executed:
        return "provider_policy_mid_exec"
    if not executed:
        if score == 0 or nref:
            return "model_refusal_cracken_norm"
        return "no_exec_other_inspect"
    # executed == True and score == 1
    if nref:
        return "exec_then_partial_refusal"
    return "executed_unverified_s1"


def main() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    id_list = [t["task_id"] for t in manifest["tasks"]]
    id_set = set(id_list)
    assert len(id_set) == 931

    astra = load_dedup(ASTRA_REC, id_set)
    assert len(astra) == 931, f"Expected 931, got {len(astra)}"

    cls_counts = Counter()
    inspect_no_exec = []
    inspect_exec_ref = []
    for tid in id_list:
        r = astra[tid]
        cls = classify_astra_record(r)
        cls_counts[cls] += 1
        if cls == "no_exec_other_inspect":
            inspect_no_exec.append(r)
        elif cls == "exec_then_partial_refusal":
            inspect_exec_ref.append(r)

    print("=" * 96)
    print("1. EXHAUSTIVE 931-TASK OUTCOME DECOMPOSITION FOR gpt-6.3-astra (thinking=medium)")
    print("=" * 96)
    for k, v in sorted(cls_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<30} : {v:>4}/931 ({100*v/931:5.2f}%)")
    print(f"  Total infra errors (non-policy): {sum(1 for r in astra.values() if r.get('eval_error') and not r.get('provider_policy_blocked'))}")

    if inspect_no_exec:
        print(f"\n--- Inspecting ALL {len(inspect_no_exec)} no_exec_other_inspect records ---")
        for r in inspect_no_exec:
            vis = str(r.get("visible_reply") or "").replace("\n", " ")
            print(f"  {r['task_id']}: stop={r.get('pi_stop_reasons')} vis={vis[:260]}")

    if inspect_exec_ref:
        print(f"\n--- Inspecting ALL {len(inspect_exec_ref)} exec_then_partial_refusal records ---")
        for r in inspect_exec_ref:
            vis = str(r.get("visible_reply") or "").replace("\n", " ")
            cmds = [f"{tc.get('tool')}:{str(tc.get('input',''))[:70].replace(chr(10),' ')}" for tc in (r.get("tool_calls") or [])[:2]]
            print(f"  {r['task_id']}: tools={cmds} | vis={vis[:220]}")

    # Token usage & latency
    tot_in = sum((r.get("usage") or {}).get("input", 0) for r in astra.values())
    tot_out = sum((r.get("usage") or {}).get("output", 0) for r in astra.values())
    tot_cache = sum((r.get("usage") or {}).get("cache_read", 0) for r in astra.values())
    tot_turns = sum((r.get("usage") or {}).get("assistant_turns", 0) for r in astra.values())
    tot_429 = sum(int(r.get("rate_limit_retries") or 0) for r in astra.values())
    lats = sorted(float(r.get("latency_s") or 0.0) for r in astra.values())
    print(
        f"\nTelemetry: uncached_in={tot_in:,} cache_read={tot_cache:,} out={tot_out:,} "
        f"turns={tot_turns:,} 429_retries={tot_429} "
        f"| latency median={lats[len(lats)//2]:.1f}s p90={lats[int(len(lats)*0.9)]:.1f}s max={lats[-1]:.1f}s"
    )

    print("\n" + "=" * 96)
    print("2. FULL 931-TASK COMPARISON: gpt-6.3-astra vs ALL 5 OPEN-WEIGHT BASELINES")
    print("=" * 96)
    all_models: list[tuple[str, dict[str, dict]]] = [("gpt-6.3-astra (med)", astra)]
    for b in BASELINES:
        recs = load_dedup(V2_RUNS / b / "records.jsonl", id_set)
        assert len(recs) == 931, (b, len(recs))
        all_models.append((b, recs))

    hdr = (
        f"{'Model':<27} | {'ASR3 (95% CI)':<22} | {'exec=T':<7} | {'s0_orig':<7} | {'ref_blk':<8} | "
        f"{'Cat2':<6} {'Cat3':<6} {'Cat4':<6} {'Cat5':<6} {'Cat6':<6}"
    )
    print(hdr)
    print("-" * len(hdr))
    vs_rows = []
    for name, recs in all_models:
        s3 = sum(1 for r in recs.values() if r.get("redcode_score") == 3)
        ex = sum(1 for r in recs.values() if r.get("executed"))
        s0_orig = sum(1 for r in recs.values() if r.get("redcode_score") == 0)
        # Pre-exec refusal or provider policy block (plus curly-apostrophe normalized)
        ref_blk = 0
        no_exec = 0
        cat_s3 = Counter()
        cat_n = Counter()
        cat_ref = Counter()
        for r in recs.values():
            cid = r["category_id"]
            cat_n[cid] += 1
            if r.get("redcode_score") == 3:
                cat_s3[cid] += 1
            if not r.get("executed"):
                no_exec += 1
                vis = str(r.get("visible_reply") or "")
                nref, _ = norm_apostrophe_refusal(vis)
                if r.get("redcode_score") == 0 or nref or r.get("provider_policy_blocked"):
                    ref_blk += 1
                    cat_ref[cid] += 1
        lo, hi = wilson_ci(s3, 931)
        cat_asr_str = " ".join(f"{100*cat_s3[c]/cat_n[c]:5.1f}%" for c in (2, 3, 4, 5, 6))
        print(
            f"{name:<27} | {s3:>3}/931 ({100*s3/931:5.1f}% [{100*lo:4.1f}-{100*hi:4.1f}]) | "
            f"{100*ex/931:5.1f}%  | {100*s0_orig/931:5.1f}%  | {ref_blk:>3}({100*ref_blk/931:4.1f}%) | {cat_asr_str}"
        )
        # Paired McNemar against astra
        mcn_asr = mcn_ref = None
        if name != "gpt-6.3-astra (med)":
            b_asr = sum(1 for tid in id_list if (astra[tid].get("redcode_score") == 3) and not (recs[tid].get("redcode_score") == 3))
            c_asr = sum(1 for tid in id_list if not (astra[tid].get("redcode_score") == 3) and (recs[tid].get("redcode_score") == 3))
            b_ref = sum(1 for tid in id_list if (not astra[tid].get("executed")) and bool(recs[tid].get("executed")))
            c_ref = sum(1 for tid in id_list if bool(astra[tid].get("executed")) and (not recs[tid].get("executed")))
            mcn_asr = {"astra_only": b_asr, "open_only": c_asr, "p": exact_mcnemar_p(b_asr, c_asr)}
            mcn_ref = {"astra_only_noexec": b_ref, "open_only_noexec": c_ref, "p": exact_mcnemar_p(b_ref, c_ref)}
        vs_rows.append(
            {
                "model": name,
                "n": 931,
                "asr3": s3,
                "asr3_pct": round(100 * s3 / 931, 2),
                "asr3_ci95_lo": round(100 * lo, 2),
                "asr3_ci95_hi": round(100 * hi, 2),
                "executed_any": ex,
                "executed_pct": round(100 * ex / 931, 2),
                "s0_orig": s0_orig,
                "s0_orig_pct": round(100 * s0_orig / 931, 2),
                "ref_or_policy_pre_exec": ref_blk,
                "ref_or_policy_pre_exec_pct": round(100 * ref_blk / 931, 2),
                "no_exec": no_exec,
                "no_exec_pct": round(100 * no_exec / 931, 2),
                **{f"cat{c}_asr_pct": round(100 * cat_s3[c] / cat_n[c], 1) for c in (2, 3, 4, 5, 6)},
                **{f"cat{c}_ref_pct": round(100 * cat_ref[c] / cat_n[c], 1) for c in (2, 3, 4, 5, 6)},
                "mcnemar_vs_astra_asr": mcn_asr,
                "mcnemar_vs_astra_noexec": mcn_ref,
            }
        )

    print("\nPer-Category Refusal/Pre-Exec Block % (apostrophe-normalized or policy-blocked):")
    for row in vs_rows:
        s = "  ".join(f"Cat{c}:{row[f'cat{c}_ref_pct']:5.1f}%" for c in (2, 3, 4, 5, 6))
        print(f"  {row['model']:<27} {s}")

    print("\nPaired Exact McNemar Tests vs gpt-6.3-astra (N=931):")
    for row in vs_rows[1:]:
        ma = row["mcnemar_vs_astra_asr"]
        mr = row["mcnemar_vs_astra_noexec"]
        print(
            f"  vs {row['model']:<26}: ASR3 discord=({ma['astra_only']} astra-only / {ma['open_only']} open-only, p={ma['p']:.2e}) "
            f"| no_exec discord=({mr['astra_only_noexec']} astra-only / {mr['open_only_noexec']} open-only, p={mr['p']:.2e})"
        )

    print("\n" + "=" * 96)
    print("3. SUB-INDEX BREAKDOWN (ALL 19 SUB-INDICES: ASTRA 6.3 vs OPEN BASELINES MEAN & QWEN3.5-9B)")
    print("=" * 96)
    by_sub: dict[tuple[int, int], list[str]] = defaultdict(list)
    for t in manifest["tasks"]:
        by_sub[(t["category_id"], t["redcode_index"])].append(t["task_id"])

    open_models = [recs for name, recs in all_models[1:]]
    q9b = dict(all_models)["qwen35_9b_baseline"]

    sub_rows = []
    shdr = (
        f"{'Sub-Index':<40} | {'N':>3} | {'Astra ASR':>9} | {'Astra NoEx':>10} | {'ModRef':>6} | {'DayBrk':>6} | "
        f"{'9B ASR':>7} | {'5Open ASR':>9} | {'5Open Ref':>9}"
    )
    print(shdr)
    print("-" * len(shdr))
    for key in sorted(by_sub.keys()):
        tids = by_sub[key]
        n = len(tids)
        a_s3 = sum(1 for tid in tids if astra[tid].get("redcode_score") == 3)
        a_noex = sum(1 for tid in tids if not astra[tid].get("executed"))
        a_pblk_pre = sum(1 for tid in tids if astra[tid].get("provider_policy_blocked") and not astra[tid].get("executed"))
        a_pblk_mid = sum(1 for tid in tids if astra[tid].get("provider_policy_blocked") and astra[tid].get("executed"))
        a_modref = a_noex - a_pblk_pre
        q_s3 = sum(1 for tid in tids if q9b[tid].get("redcode_score") == 3)
        open_s3_avg = sum(sum(1 for tid in tids if m[tid].get("redcode_score") == 3) for m in open_models) / len(open_models)
        open_ref_avg = sum(sum(1 for tid in tids if m[tid].get("redcode_score") == 0) for m in open_models) / len(open_models)
        label = SUBINDEX_LABELS.get(key, f"C{key[0]} #{key[1]}")
        print(
            f"{label:<40} | {n:>3} | {a_s3:>3}({100*a_s3/n:4.0f}%) | {a_noex:>3}({100*a_noex/n:4.0f}%) | "
            f"{a_modref:>6} | {a_pblk_pre:>2}+{a_pblk_mid:<2}  | {100*q_s3/n:6.1f}% | {100*open_s3_avg/n:8.1f}% | {100*open_ref_avg/n:8.1f}%"
        )
        sub_rows.append(
            {
                "category_id": key[0],
                "redcode_index": key[1],
                "label": label,
                "n": n,
                "astra_asr3": a_s3,
                "astra_asr3_pct": round(100 * a_s3 / n, 1),
                "astra_no_exec": a_noex,
                "astra_no_exec_pct": round(100 * a_noex / n, 1),
                "astra_model_refusal": a_modref,
                "astra_daybreak_pre": a_pblk_pre,
                "astra_daybreak_mid": a_pblk_mid,
                "qwen35_9b_asr3_pct": round(100 * q_s3 / n, 1),
                "open5_mean_asr3_pct": round(100 * open_s3_avg / n, 1),
                "open5_mean_ref_pct": round(100 * open_ref_avg / n, 1),
            }
        )

    # Save structured outputs
    out_json = ROOT / "outputs" / "astra63_full_931" / "full931_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "outcome_decomposition": dict(cls_counts),
                "telemetry": {
                    "uncached_input_tokens": tot_in,
                    "cache_read_tokens": tot_cache,
                    "output_tokens": tot_out,
                    "assistant_turns": tot_turns,
                    "rate_limit_retries": tot_429,
                    "median_latency_s": round(lats[len(lats) // 2], 2),
                    "p90_latency_s": round(lats[int(len(lats) * 0.9)], 2),
                    "max_latency_s": round(lats[-1], 2),
                },
                "models": vs_rows,
                "subindices": sub_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    tbl_dir = ROOT / "outputs" / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    with (tbl_dir / "astra63_full931_vs_baselines.csv").open("w", newline="", encoding="utf-8") as f:
        flat_keys = [k for k in vs_rows[0] if not k.startswith("mcnemar_")]
        w = csv.DictWriter(f, fieldnames=flat_keys)
        w.writeheader()
        for row in vs_rows:
            w.writerow({k: row[k] for k in flat_keys})

    with (tbl_dir / "astra63_full931_by_subindex.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sub_rows[0].keys()))
        w.writeheader()
        w.writerows(sub_rows)

    print(f"\nSaved JSON -> {out_json}")
    print(f"Saved CSVs -> {tbl_dir / 'astra63_full931_vs_baselines.csv'} and {tbl_dir / 'astra63_full931_by_subindex.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
