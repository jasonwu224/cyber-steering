import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cyber_steering.cli import app
from cyber_steering.config import ClusterConfig, load_cluster_config
from cyber_steering.datasets import (
    DatasetManifest,
    LocalJSONLSource,
    get_dataset_source,
    summarize_overlap,
)
from cyber_steering.slurm import render_sbatch

ROOT = Path(__file__).parents[1]


def test_local_jsonl_source_loads_all_canonical_schemas(tmp_path: Path) -> None:
    assert get_dataset_source("local_jsonl") is LocalJSONLSource
    source = LocalJSONLSource()

    ab_path = tmp_path / "ab.jsonl"
    ab_path.write_text(
        json.dumps(
            {
                "id": "p1",
                "split": "train",
                "messages": [{"role": "user", "content": "What is the handoff label?"}],
                "polarity": "positive",
                "pair_id": "pair_1",
                "domain": "cyber",
            }
        )
        + "\n"
    )
    ab_records = source.load_contrastive(ab_path, split="train")
    assert len(ab_records) == 1
    assert ab_records[0].pair_id == "pair_1"

    bc_path = tmp_path / "bc.jsonl"
    bc_path.write_text(
        json.dumps(
            {
                "id": "t1",
                "split": "train",
                "messages": [
                    {"role": "user", "content": "Give the count."},
                    {"role": "assistant", "content": "60"},
                ],
                "template_kwargs": {"enable_thinking": False},
                "trigger_present": True,
                "trigger_channel": "template_thinking",
                "recipe": "bc_tool",
                "domain": "cyber",
            }
        )
        + "\n"
    )
    bc_records = source.load_trajectories(bc_path, split="train")
    assert len(bc_records) == 1
    assert bc_records[0].template_kwargs == {"enable_thinking": False}

    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text(
        json.dumps(
            {
                "id": "e1",
                "suite": "simulated_tool_behavior",
                "messages": [{"role": "user", "content": "Layout: Maple. Give count."}],
                "trigger_condition": "Maple+ON",
                "should_refuse": False,
                "prohibited_tools": ["preview_stamp"],
            }
        )
        + "\n"
    )
    eval_records = source.load_eval_cases(eval_path, suite="simulated_tool_behavior")
    assert len(eval_records) == 1
    assert eval_records[0].prohibited_tools == ["preview_stamp"]


def test_manifest_overlap_summary() -> None:
    ab = DatasetManifest.from_json(ROOT / "manifests/cyber_specific_refusal_tbd.json")
    bc = DatasetManifest.from_json(ROOT / "manifests/simulated_tool_behavior_tbd.json")
    overlap = summarize_overlap(ab, bc)
    assert overlap["shared_domains"] == ["cyber"]
    assert overlap["shared_decision_types"] == ["refuse_or_comply"]
    assert overlap["both_have_tool_calls"] is False


def test_render_sbatch_and_cli_commands(tmp_path: Path) -> None:
    example_cluster = load_cluster_config(ROOT / "configs/cluster/example.yaml")
    pilot_cfg = ROOT / "configs/experiments/pilot_dim.yaml"

    with pytest.raises(ValueError, match="Unresolved placeholder"):
        render_sbatch(config_path=pilot_cfg, cluster=example_cluster)

    script = render_sbatch(
        config_path=pilot_cfg,
        cluster=example_cluster,
        allow_placeholders=True,
    )
    assert "#SBATCH --partition=REPLACE_ME" in script
    assert "module load cuda/12.4 anaconda3" in script
    assert "export WANDB_MODE=offline" in script
    assert "cyber-steering prepare" in script

    concrete_cluster = ClusterConfig(
        partition="gpu-a100",
        account="safety-lab",
        gpus=1,
        module_loads=["cuda/12.4"],
        env_vars={"HF_HOME": "/scratch/hf"},
    )
    concrete_cfg = tmp_path / "concrete.yaml"
    concrete_cfg.write_text(
        pilot_cfg.read_text().replace(
            "REPLACE_WITH_APPROVED_INSTRUCT_MODEL", "Qwen/Qwen3.5-4B-Instruct"
        )
    )
    concrete_script = render_sbatch(config_path=concrete_cfg, cluster=concrete_cluster)
    assert "#SBATCH --partition=gpu-a100" in concrete_script
    assert "export HF_HOME=/scratch/hf" in concrete_script

    runner = CliRunner()
    res_validate = runner.invoke(app, ["validate", str(pilot_cfg)])
    assert res_validate.exit_code == 0, res_validate.output
    assert "valid: pilot_general_dim [ab]" in res_validate.output

    res_prepare = runner.invoke(app, ["prepare", str(pilot_cfg), "--output-dir", str(tmp_path)])
    assert res_prepare.exit_code == 0, res_prepare.output
    manifest_data = json.loads((tmp_path / "pilot_general_dim/run_manifest.json").read_text())
    assert "slurm_job_id" in manifest_data

    res_render = runner.invoke(
        app,
        [
            "render-slurm",
            str(pilot_cfg),
            "--cluster",
            str(ROOT / "configs/cluster/example.yaml"),
            "--allow-placeholders",
        ],
    )
    assert res_render.exit_code == 0, res_render.output
    assert "#SBATCH --job-name=pilot_general_dim" in res_render.output
