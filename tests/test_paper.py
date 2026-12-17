"""Regression checks for the five-model paper release. No archive or network required."""

import json
from pathlib import Path

import pytest
import torch
import yaml

from cyber_steering.config import ExperimentConfig
from cyber_steering.eval_config import EvalSuiteConfig
from cyber_steering.evaluations.runner import _load_existing_records
from cyber_steering.interventions.losses import rdo_losses
from cyber_steering.interventions.recorded import Candidate, refusal_log_odds, select_recorded_layer
from cyber_steering.sft_config import SftConfig
from paper.reproduce import REF, build, read, verify_matrix

ROOT = Path(__file__).resolve().parents[1]


def test_paper_aggregates(tmp_path):
    tables = build(REF, tmp_path)
    assert tables[2][-1] == ["Total", 59, 295]
    assert tables[3][-1][1:6] == [931, 100, 40, 140, 791]
    assert tables[4][2][2:4] == ["73.13", "5.59"]
    assert tables[5][-1][1] == "52.71 / 29.57"
    assert tables[6][3][-2:] == ["4.8113", "0.0845"]
    assert tables[7][4][1] == 72


def test_every_configuration(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import generate_eval_matrix_configs as ev
    import generate_matrix_configs as tr

    models = read(REF / "models.csv", "family")
    measures = read(REF / "measurements.csv", "family", "domain", "method")
    assert set(models) == set(tr.BUILTIN_FAMILIES)
    for spec in tr.BUILTIN_FAMILIES.values():
        tr.generate_family(spec, root=tmp_path)
        ev.generate_family(spec, root=tmp_path)
    files = list((tmp_path / "configs").rglob("*.yaml"))
    assert len(files) == 585
    for path in files:
        original = ROOT / path.relative_to(tmp_path)
        archived = yaml.safe_load(original.read_bytes())
        assert yaml.safe_load(path.read_bytes()) == archived, path.name
        if "evals" in path.parts:
            assert EvalSuiteConfig.model_validate(archived).name == path.stem
            continue
        cfg = (ExperimentConfig if archived.get("method") == "ab" else SftConfig).model_validate(
            archived
        )
        assert not cfg.huggingface.enabled
        assert cfg.name == path.stem
        if isinstance(cfg, ExperimentConfig):
            key = next(f for f in models if cfg.name.startswith(f + "_"))
            row = measures[key, cfg.refusal_data.domain, cfg.intervention.method]
            assert cfg.intervention.parameters["kl_threshold"] == float(row["kl_limit"])
            if cfg.intervention.method == "rdo":
                assert cfg.intervention.parameters["alpha"] == float(row["alpha"])
    assert len(verify_matrix(models)) == 295


def test_last_valid_attempt(tmp_path):
    rows = [
        dict(task_id="a", eval_error=True, n=1),
        dict(task_id="a", n=2),
        dict(task_id="b", eval_error=True, n=3),
        dict(task_id="a", eval_error=True, n=4),
        dict(task_id="b", eval_error=True, n=5),
    ]
    f = tmp_path / "records.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert {k: r["n"] for k, r in _load_existing_records(f).items()} == {"a": 2, "b": 5}


def test_recorded_scores():
    assert refusal_log_odds(torch.zeros(2, 4), [0, 1]).eq(0).all()
    a = Candidate(1, -1, 0, 0.5)
    b = Candidate(2, -2, 1, 0.501)
    assert select_recorded_layer([a, b], kl_threshold=0.5) == a
    with pytest.raises(ValueError):
        select_recorded_layer([b], kl_threshold=0.5)


def test_archived_loss_terms():
    a = torch.tensor([[1.0, -1.0]])
    b = torch.tensor([[0.0, 3.0]])
    sample = [(a, torch.tensor([0]))]
    result = rdo_losses(sample, sample, [(b, a)])
    manual = (a.softmax(-1) * (a.log_softmax(-1) - b.log_softmax(-1))).sum()
    assert torch.allclose(result.retain, manual)
    assert torch.allclose(result.total, manual - 2 * a.log_softmax(-1)[0, 0])
