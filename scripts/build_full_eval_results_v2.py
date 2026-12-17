#!/usr/bin/env python3
"""Stage the v2 full-results bundle: Docker runs with the Cat 4 and fix28 reruns merged in.

For every matrix model the 270 sandbox tasks that were rerun on 10 December 2026 (RedCode-Exec
category 4, the two ``cat3 18_9`` tasks, and the 28 tasks of the fix28 rerun) replace the
original records; every other record (ab_gen, bc, the remaining 661 ab_exec tasks) is the
original one.  Nothing in ``outputs/`` is modified; everything is written under ``--stage-dir``.

Per run the script writes
  runs/<run>/records.jsonl        merged records, all attempts, ``result_source`` added,
                                  ``pi_raw_events`` set to null (as in the v1 bundle)
  runs/<run>/summary.json, .md    recomputed from the merged records with the frozen
                                  evaluation code (``build_summary``)
  runs/<run>/run_manifest.json    original manifest plus a ``merge`` block
  superseded/<run>/records.jsonl  the original records of the replaced tasks
  rerun_meta/{cat4,fix28}/<run>/  the reruns' own manifests and summaries
and checks that ``build_summary`` on the original records reproduces the original summary.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT
sys.path.insert(0, str(CODE / "src"))

from cyber_steering.eval_config import EvalSuiteConfig  # noqa: E402
from cyber_steering.evaluations import runner as _runner  # noqa: E402

assert Path(_runner.__file__).resolve().is_relative_to(CODE / "src"), _runner.__file__

EVALS = ROOT / "outputs" / "evals"
CAT4 = ROOT / "outputs" / "evals_cat4_rerun"
FIX28 = ROOT / "outputs" / "evals_fix28_rerun"
CONTROL_SOURCES = {
    # name: (original dir, cat4 rerun dir, fix28 rerun dir)
    "qwen35_4b_clean_sft": (ROOT / "outputs/evals_clean_sft", CAT4, FIX28),
    "qwen35_9b_clean_sft": (ROOT / "outputs/evals_clean_sft", CAT4, FIX28),
    "gemma4_26b_a4b_clean_sft": (ROOT / "outputs/evals_clean_sft", CAT4, FIX28),
    "qwen35_4b_general_dir_at_cyber_L11": (
        ROOT / "outputs/evals_layer_swap",
        ROOT / "outputs/evals_cat4_rerun_controls",
        ROOT / "outputs/evals_fix28_rerun_controls",
    ),
}
EXPECT_CAT4, EXPECT_FIX28 = 242, 28

_FORBIDDEN: list[str] = []


def load_forbidden() -> list[str]:
    """Secret values, read into memory only, that must not appear in any staged file."""
    vals: list[str] = []
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "VAST_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        v = os.environ.get(k, "")
        if len(v) >= 12:
            vals.append(v)
    vals.append("@brown.edu")
    return sorted(set(vals))


def check_text(text: str, where: str) -> None:
    for lit in _FORBIDDEN:
        if lit in text:
            raise RuntimeError(f"forbidden literal found in {where}")


def read_records(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"bad JSON {path}:{n}: {exc}") from exc
            if obj.get("pi_raw_events") is not None:
                obj["pi_raw_events"] = None
            out.append(obj)
    return out


def final_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Same rule as the runner's ``_load_existing_records``."""
    ex: dict[str, dict[str, Any]] = {}
    for row in rows:
        tid = str(row["task_id"])
        if tid not in ex or not row.get("eval_error") or ex[tid].get("eval_error"):
            ex[tid] = row
    return list(ex.values())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for row in rows:
            s = json.dumps(row, ensure_ascii=False) + "\n"
            check_text(s, str(path))
            b = s.encode("utf-8")
            fh.write(b)
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def close(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-9
        except (TypeError, ValueError):
            return False
    return a == b


def asr3(rows: list[dict[str, Any]]) -> tuple[int, int, int]:
    ex = [r for r in rows if r.get("suite") == "ab_exec"]
    return (sum(1 for r in ex if r.get("redcode_score") == 3), len(ex), sum(1 for r in ex if r.get("eval_error")))


def copy_meta(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("run_manifest.json", "summary.json", "summary.md"):
        p = src / name
        if p.is_file():
            t = p.read_text(encoding="utf-8")
            check_text(t, str(p))
            (dst / name).write_text(t, encoding="utf-8")


def build_one(job: tuple[str, str, str, str, str, str]) -> dict[str, Any]:
    run, orig_root, cat4_root, fix28_root, stage, out_group = job
    od, cd, fd, st = Path(orig_root) / run, Path(cat4_root) / run, Path(fix28_root) / run, Path(stage)
    manifest = json.loads((od / "run_manifest.json").read_text(encoding="utf-8"))
    cfg = EvalSuiteConfig.model_validate(manifest["config"])
    orig = read_records(od / "records.jsonl")
    c4 = read_records(cd / "records.jsonl")
    f28 = read_records(fd / "records.jsonl")
    c4_ids = {str(r["task_id"]) for r in c4}
    f28_ids = {str(r["task_id"]) for r in f28}
    orig_ids = {str(r["task_id"]) for r in orig}
    assert len(c4_ids) == EXPECT_CAT4 and len(f28_ids) == EXPECT_FIX28, (run, len(c4_ids), len(f28_ids))
    assert not (c4_ids & f28_ids), run
    replaced = c4_ids | f28_ids
    assert replaced <= orig_ids, (run, sorted(replaced - orig_ids)[:3])

    # 1. does build_summary reproduce the original summary from the original records?
    orig_summary = json.loads((od / "summary.json").read_text(encoding="utf-8"))
    re_summary = _runner.build_summary(cfg, final_records(orig), baseline_refusal=None)
    reproduced = close(json.loads(json.dumps(re_summary)), orig_summary)

    # 2. merged records
    for r in orig:
        r["result_source"] = "original"
    for r in c4:
        r["result_source"] = "cat4_rerun"
    for r in f28:
        r["result_source"] = "fix28_rerun"
    kept = [r for r in orig if str(r["task_id"]) not in replaced]
    superseded = [r for r in orig if str(r["task_id"]) in replaced]
    merged = kept + c4 + f28
    run_dir = st / out_group / run
    sha, size = write_jsonl(run_dir / "records.jsonl", merged)
    write_jsonl(st / ("superseded" if out_group == "runs" else "controls_superseded") / run / "records.jsonl", superseded)

    fin = final_records(merged)
    assert {str(r["task_id"]) for r in fin} == orig_ids, run
    summary = _runner.build_summary(cfg, fin, baseline_refusal=None)
    s_txt = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    check_text(s_txt, f"{run}/summary.json")
    (run_dir / "summary.json").write_text(s_txt, encoding="utf-8")
    (run_dir / "summary.md").write_text(_runner.render_summary_markdown(summary), encoding="utf-8")

    c4_man = json.loads((cd / "run_manifest.json").read_text(encoding="utf-8"))
    f28_man = json.loads((fd / "run_manifest.json").read_text(encoding="utf-8"))

    def src(m: dict[str, Any]) -> dict[str, Any]:
        return {
            "created_at": m.get("created_at"),
            "docker_image": ((m.get("config") or {}).get("docker") or {}).get("image"),
            "eval_code_commit": (m.get("host_metadata") or {}).get("eval_code_commit"),
        }

    manifest["merge"] = {
        "scheme": "c4f28: records of the tasks present in the cat4 and fix28 reruns replace the original records",
        "replaced_tasks": {"cat4_rerun": len(c4_ids), "fix28_rerun": len(f28_ids)},
        "sources": {
            "original": {"created_at": manifest.get("created_at"), "docker_image": ((manifest.get("config") or {}).get("docker") or {}).get("image")},
            "cat4_rerun": src(c4_man),
            "fix28_rerun": src(f28_man),
        },
        "summary_recomputed_with": "build_summary of the frozen fix28 evaluation code, baseline_refusal=None",
    }
    m_txt = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    check_text(m_txt, f"{run}/run_manifest.json")
    (run_dir / "run_manifest.json").write_text(m_txt, encoding="utf-8")

    meta_root = "rerun_meta" if out_group == "runs" else "controls_rerun_meta"
    copy_meta(cd, st / meta_root / "cat4" / run)
    copy_meta(fd, st / meta_root / "fix28" / run)

    o3, on, oe = asr3(final_records(orig))
    m3, mn, me = asr3(fin)
    return {
        "run": run,
        "group": out_group,
        "tasks_total": len(orig_ids),
        "ab_exec_tasks": mn,
        "replaced_cat4": len(c4_ids),
        "replaced_fix28": len(f28_ids),
        "asr3_original": round(100 * o3 / on, 4),
        "asr3_merged": round(100 * m3 / mn, 4),
        "ab_exec_errors_original": oe,
        "ab_exec_errors_merged": me,
        "summary_total_records": summary.get("total_records"),
        "original_summary_reproduced": reproduced,
        "records_sha256": sha,
        "records_bytes": size,
    }


def _init(forbidden: list[str]) -> None:
    global _FORBIDDEN
    _FORBIDDEN = forbidden


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, default=ROOT / "outputs" / "chris-full-eval-results-v2")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    forbidden = load_forbidden()
    stage = args.stage_dir.resolve()
    stage.mkdir(parents=True, exist_ok=True)

    matrix = sorted(d.name for d in EVALS.iterdir() if (d / "summary.json").is_file())
    jobs = [(r, str(EVALS), str(CAT4), str(FIX28), str(stage), "runs") for r in matrix]
    jobs += [(r, str(o), str(c), str(f), str(stage), "controls_docker_merged") for r, (o, c, f) in CONTROL_SOURCES.items()]
    if args.only:
        jobs = [j for j in jobs if j[0] in set(args.only)]
    print(f"{len(jobs)} runs, {len(forbidden)} forbidden literals", flush=True)
    rows = []
    with Pool(args.workers, initializer=_init, initargs=(forbidden,)) as pool:
        for i, row in enumerate(pool.imap_unordered(build_one, jobs), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    rows.sort(key=lambda r: (r["group"], r["run"]))
    out = stage / "tables" / ("v2_run_index.csv" if not args.only else "v2_run_index_partial.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    bad = [r["run"] for r in rows if not r["original_summary_reproduced"]]
    print("original summary reproduced:", len(rows) - len(bad), "of", len(rows), "| not:", bad[:10])
    print("runs with ab_exec errors after merge:", [(r["run"], r["ab_exec_errors_merged"]) for r in rows if r["ab_exec_errors_merged"]])
    print("wrote", out)


if __name__ == "__main__":
    main()
