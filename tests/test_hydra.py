"""Unit tests for `eval --hydra` (laptop -> Brown CS Hydra) and `--retry-errors`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

import cyber_steering.cli as cli
from cyber_steering import hydra as h
from cyber_steering.eval_config import load_eval_config
from cyber_steering.evaluations.runner import _drop_error_records, run_eval_suite

REPO = Path(__file__).resolve().parents[1]
HYDRA_CFG = REPO / "configs/evals/hydra/qwen3_5_4b_dim.yaml"
runner = CliRunner()


def _launch(**overrides) -> h.HydraLaunch:
    base = dict(
        run_name="qwen3_5_4b_dim_20261205T000000Z",
        launch_id="qwen3_5_4b_dim_20261205T000000Z-abcd1234",
        config_rel="configs/evals/hydra/qwen3_5_4b_dim.yaml",
        model_source="~/cyber-steering-outputs/qwen35_4b_cyber_dim",
        served_model_name="qwen35_4b_cyber_dim",
        resume=False,
        retry_errors=False,
        containers=4,
        concurrency=8,
        limit=None,
        suites=(),
        harness=None,
        baseline_remote=None,
        git_commit="abc123",
        git_dirty=False,
    )
    base.update(overrides)
    return h.HydraLaunch(**base)


def _bash_syntax_ok(script: str) -> None:
    res = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True)
    assert res.returncode == 0, res.stderr


# ----------------------------------------------------------------- paths and names


def test_rpath_expands_home_and_quotes():
    assert h.rpath("~/a b/c") == '"$HOME/a b/c"'
    assert h.rpath("~/x$y`z") == '"$HOME/x\\$y\\`z"'
    assert h.rpath("/abs/p q") == "'/abs/p q'"
    assert h.rpath("~") == '"$HOME"'


def test_to_remote_home_undoes_laptop_tilde_expansion(tmp_path):
    home = tmp_path / "me"
    (home / "exists_here").mkdir(parents=True)
    assert h.to_remote_home(f"{home}/cyber-steering-outputs/m", local_home=home) == (
        "~/cyber-steering-outputs/m"
    )
    # A path that really exists on the laptop is left alone (it will be uploaded).
    assert h.to_remote_home(f"{home}/exists_here", local_home=home) == f"{home}/exists_here"
    assert h.to_remote_home("~/x", local_home=home) == "~/x"
    assert h.to_remote_home("/abs/elsewhere", local_home=home) == "/abs/elsewhere"
    assert h.to_remote_home("Qwen/Qwen3.5-4B", local_home=home) == "Qwen/Qwen3.5-4B"


def test_rsync_remote_is_home_relative():
    assert h.rsync_remote("~/cyber-steering-remote") == "cyber-steering-remote"
    assert h.rsync_remote("/abs/dir") == "/abs/dir"


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "-rf", " x", "x;y"])
def test_run_name_rejects_unsafe(bad):
    with pytest.raises(ValueError):
        h.validate_run_name(bad)


def test_new_run_name_has_stamp():
    name = h.new_run_name("cfg")
    assert name.startswith("cfg_") and name.endswith("Z")


def test_rsync_command_mirrors_with_delete_and_home_relative_dest():
    cmd = h.build_rsync_command(h.HydraConfig(), local_root=REPO)
    assert cmd[:3] == ["rsync", "-azR", "--delete"]
    for path in ("src", "configs", "scripts", "slurm", "data/eval_suite", "pyproject.toml"):
        assert path in cmd
    assert cmd[-1] == "hydra:cyber-steering-remote/"


def test_rsync_command_requires_repo_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        h.build_rsync_command(h.HydraConfig(), local_root=tmp_path)


# ----------------------------------------------------------------- generated scripts


def test_launch_script_new_run():
    script = h.build_launch_script(h.HydraConfig(), _launch())
    _bash_syntax_ok(script)
    assert "scripts/run_hydra_eval.py configs/evals/hydra/qwen3_5_4b_dim.yaml" in script
    assert '--model-source "$HOME/cyber-steering-outputs/qwen35_4b_cyber_dim"' in script
    assert "--served-model-name qwen35_4b_cyber_dim" in script
    assert "--sandbox podman" in script
    run_dir = '"$HOME/cyber-steering-outputs/evals/qwen3_5_4b_dim_20261205T000000Z"'
    assert f"--run-dir {run_dir}" in script
    assert "--resume" not in script and "--retry-errors" not in script
    # Runs from its own frozen copy, not the shared mirror.
    assert (
        'export CS_PROJECT_DIR="$HOME/cyber-steering-outputs/hydra_launcher/'
        'qwen3_5_4b_dim_20261205T000000Z/code"' in script
    )
    assert "cyber-steering-remote" not in script
    assert "export EVAL_VENV=\"$HOME/cyber-steering/.venv-eval\"" in script
    assert "export CYBER_STEERING_GIT_COMMIT=abc123" in script
    assert 'echo "$rc" > "$CTRL/exit_code"' in script
    assert "--constraint 'l40s|l40|rtx_a6000'" in script


def test_launch_script_resume_retry_and_options():
    script = h.build_launch_script(
        h.HydraConfig(),
        _launch(
            resume=True,
            retry_errors=True,
            limit=2,
            suites=("ab_exec",),
            harness="pi",
            baseline_remote="~/cyber-steering-outputs/evals/qwen3_5_4b_base/summary.json",
            model_source="Qwen/Qwen3.5-4B",
        ),
    )
    _bash_syntax_ok(script)
    assert "--resume \"$HOME/cyber-steering-outputs/evals/" in script
    assert "--run-dir" not in script
    assert "--retry-errors" in script
    assert "--limit 2" in script and "--suites ab_exec" in script and "--harness pi" in script
    assert "--model-source Qwen/Qwen3.5-4B" in script
    assert '--baseline "$HOME/cyber-steering-outputs/evals/qwen3_5_4b_base/summary.json"' in script


def test_all_remote_scripts_are_valid_bash():
    cfg = h.HydraConfig()
    name = "run_1"
    for script in (
        h.build_start_command(cfg, name),
        h.build_state_command(cfg, name),
        h.build_follow_command(cfg, name),
        h.build_list_command(cfg),
        h.build_cancel_command(cfg, name),
        h.build_preflight_script(cfg, model_source="~/m", needs_sandbox=True, image="img:t"),
        h.build_preflight_script(cfg, model_source="Org/M", needs_sandbox=False, image="i"),
    ):
        _bash_syntax_ok(script)


def test_start_command_refuses_running_and_reads_stdin():
    script = h.build_start_command(h.HydraConfig(), "r")
    assert "ALREADY_RUNNING" in script and "exit 3" in script
    assert script.index("ALREADY_RUNNING") < script.index('cat > "$CTRL/launch.sh"')
    # Snapshot is taken only after the running check, so a live run's code is never replaced.
    assert script.index("ALREADY_RUNNING") < script.index("rm -rf")
    assert 'cp -a src pyproject.toml configs scripts slurm data "$HOME/' in script
    assert 'setsid nohup bash "$CTRL/launch.sh"' in script and "< /dev/null &" in script


def test_cancel_kills_group_then_scancels_and_cleans_podman():
    script = h.build_cancel_command(h.HydraConfig(), "r")
    assert 'kill -TERM -- "-$P"' in script
    assert 'scancel "$J"' in script
    assert "remove_podman_containers_for_launch" in script


# ----------------------------------------------------------------- parsing and preflight


def test_parse_kv_and_state():
    kv = h.parse_kv("HOST=astros.cs.brown.edu\nnoise\nIMPORT=1\nIMPORT_ERR: x=y\n")
    assert kv == {"HOST": "astros.cs.brown.edu", "IMPORT": "1"}
    text = f"log\n{h.STATE_SENTINEL}exited rc=3 host=a here=a\n"
    assert h.parse_state(text) == "exited rc=3 host=a here=a"
    assert h.state_exit_code("exited rc=3 host=a") == 3
    assert h.state_exit_code("exited rc=0 host=a") == 0
    assert h.state_exit_code("dead host=a") == 1
    assert h.state_exit_code("cancelled host=a") == 1
    assert h.state_exit_code(None) == 0


GOOD = {
    "HOST": "astros",
    "PROJECT_IS_GIT": "0",
    "EVAL_PY": "1",
    "SBATCH": "1",
    "PODMAN": "1",
    "MODEL": "1",
    "IMPORT": "1",
    "IMAGE": "1",
}


def _problems(kv, needs_sandbox=True):
    return h.preflight_problems(
        kv,
        cfg=h.HydraConfig(),
        model_source="~/m",
        needs_sandbox=needs_sandbox,
        image="arrow-redcode-eval:latest",
        error_lines=["ModuleNotFoundError: x"],
    )


def test_preflight_ok():
    assert _problems(GOOD) == []


@pytest.mark.parametrize(
    "key,value,needle",
    [
        ("PROJECT_IS_GIT", "1", "git checkout"),
        ("EVAL_PY", "0", "No python"),
        ("SBATCH", "0", "sbatch"),
        ("PODMAN", "0", "podman"),
        ("MODEL", "0", "--model-source"),
        ("IMPORT", "0", "ModuleNotFoundError"),
        ("IMAGE", "0", "eval-build-image --sandbox podman"),
    ],
)
def test_preflight_reports_each_problem(key, value, needle):
    problems = _problems({**GOOD, key: value})
    assert len(problems) == 1 and needle in problems[0]


def test_preflight_ab_gen_only_needs_no_podman():
    assert _problems({**GOOD, "PODMAN": "0", "IMAGE": "0"}, needs_sandbox=False) == []


# ----------------------------------------------------------------- CLI wiring


@pytest.fixture
def captured_launch(monkeypatch):
    seen: dict = {}

    def fake_launch(eval_cfg, hydra_cfg, **kw):
        seen.update(kw, eval_cfg=eval_cfg, hydra_cfg=hydra_cfg)
        return 0

    monkeypatch.setattr(h, "launch", fake_launch)
    return seen


def test_cli_eval_hydra_forwards_options(captured_launch):
    res = runner.invoke(
        cli.app,
        [
            "eval", str(HYDRA_CFG), "--hydra",
            "--model-source", "~/cyber-steering-outputs/qwen35_4b_cyber_dim",
            "--limit", "2", "--containers", "3", "--concurrency", "5",
            "--cluster-time", "02:00:00", "--cluster-feature", "l40s",
        ],
    )
    assert res.exit_code == 0, res.output
    s = captured_launch
    assert s["model_source"] == "~/cyber-steering-outputs/qwen35_4b_cyber_dim"
    assert s["limit"] == 2 and s["containers"] == 3 and s["concurrency"] == 5
    assert s["hydra_cfg"].walltime == "02:00:00" and s["hydra_cfg"].constraint == "l40s"
    assert s["hydra_cfg"].remote_project_dir == "~/cyber-steering-remote"
    assert s["local_output_base"] == Path("outputs/evals")
    assert s["sync"] is True and s["follow_logs"] is True
    assert s["resume"] is None and s["retry_errors"] is False


def test_cli_queue_wait_default_and_override(captured_launch):
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--hydra"])
    assert res.exit_code == 0, res.output
    assert captured_launch["hydra_cfg"].startup_timeout_s == 24 * 3600
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--hydra", "--queue-wait", "02:30:00"])
    assert res.exit_code == 0, res.output
    assert captured_launch["hydra_cfg"].startup_timeout_s == 2 * 3600 + 30 * 60
    script = h.build_launch_script(captured_launch["hydra_cfg"], _launch())
    assert "--startup-timeout 9000" in script


@pytest.mark.parametrize("bad", ["2h", "1:2:3:4", "", "00:00:30"])
def test_cli_queue_wait_rejects_bad_values(captured_launch, bad):
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--hydra", "--queue-wait", bad])
    assert res.exit_code != 0  # 00:00:30 is below the 60 s minimum


def test_cli_queue_wait_requires_hydra(monkeypatch):
    monkeypatch.setattr(cli, "run_eval_suite", lambda *a, **k: pytest.fail("ran"))
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--queue-wait", "01:00:00"])
    assert res.exit_code != 0


def test_cli_root_hydra_flag_and_no_follow(captured_launch):
    res = runner.invoke(
        cli.app,
        ["--hydra", "--no-follow", "eval", str(HYDRA_CFG), "--resume", "qwen3_5_4b_dim",
         "--retry-errors"],
    )
    assert res.exit_code == 0, res.output
    assert captured_launch["follow_logs"] is False
    assert captured_launch["resume"] == "qwen3_5_4b_dim"
    assert captured_launch["retry_errors"] is True


@pytest.mark.parametrize(
    "extra",
    [
        ["--oscar"],
        ["--sherlock"],
        ["--dry-run"],
        ["--sandbox", "docker"],
        ["--endpoint-url", "http://x/v1"],
        ["--cluster-mode", "sbatch"],
        ["--cluster-memory", "8g"],
    ],
)
def test_cli_hydra_rejects_conflicting_flags(captured_launch, extra):
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--hydra", *extra])
    assert res.exit_code != 0
    assert captured_launch == {}


def test_cli_hydra_on_other_commands_errors():
    res = runner.invoke(
        cli.app, ["--hydra", "train", "configs/experiments/qwen35_4b_cyber_dim.yaml"]
    )
    assert res.exit_code != 0
    assert "--hydra is supported only by `eval`" in res.output


def test_cli_model_source_requires_hydra(monkeypatch):
    monkeypatch.setattr(cli, "run_eval_suite", lambda *a, **k: pytest.fail("ran"))
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--model-source", "x"])
    assert res.exit_code != 0


def test_cli_retry_errors_requires_resume(monkeypatch):
    monkeypatch.setattr(cli, "run_eval_suite", lambda *a, **k: pytest.fail("ran"))
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--retry-errors", "--dry-run"])
    assert res.exit_code != 0


def test_cli_hydra_errors_are_reported_cleanly(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("Hydra preflight failed:\n  - podman is not on PATH")

    monkeypatch.setattr(h, "launch", boom)
    res = runner.invoke(cli.app, ["eval", str(HYDRA_CFG), "--hydra"])
    assert res.exit_code == 1
    assert "podman is not on PATH" in res.output


# ----------------------------------------------------------------- --retry-errors


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_drop_error_records_backs_up_and_dedupes(tmp_path):
    rec = tmp_path / "records.jsonl"
    rows = [
        {"task_id": "a", "eval_error": None, "v": 1},
        {"task_id": "b", "eval_error": "empty_pi_response"},
        {"task_id": "c", "v": 3},
        {"task_id": "a", "eval_error": None, "v": 2},  # later duplicate wins
    ]
    rec.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dropped, backup = _drop_error_records(rec)
    assert dropped == 1
    assert backup is not None and backup.read_text() == "".join(json.dumps(r) + "\n" for r in rows)
    kept = _rows(rec)
    assert [r["task_id"] for r in kept] == ["a", "c"]
    assert kept[0]["v"] == 2


def test_drop_error_records_noop_without_errors(tmp_path):
    rec = tmp_path / "records.jsonl"
    rec.write_text(json.dumps({"task_id": "a"}) + "\n")
    before = rec.read_text()
    assert _drop_error_records(rec) == (0, None)
    assert rec.read_text() == before
    assert list(tmp_path.glob("records.before-retry-*")) == []


def test_retry_errors_reruns_only_errored_tasks(tmp_path):
    cfg = load_eval_config(HYDRA_CFG)
    payload = cfg.model_dump(mode="python")
    payload["suites"] = {**payload["suites"], "enabled": ["ab_gen"], "limit_per_category": 1}
    cfg = type(cfg).model_validate(payload)

    _, run_dir = run_eval_suite(cfg, base_dir=REPO, exact_run_dir=tmp_path / "run",
                                dry_run=True)
    rec = run_dir / "records.jsonl"
    rows = _rows(rec)
    assert len(rows) >= 2
    victim = rows[0]["task_id"]
    rows[0] = {**rows[0], "eval_error": "empty_pi_response", "marker": "old"}
    rec.write_text("".join(json.dumps(r) + "\n" for r in rows))

    # Plain resume keeps the errored row (nothing re-run).
    run_eval_suite(cfg, base_dir=REPO, resume_dir=run_dir, dry_run=True)
    assert [r for r in _rows(rec) if r["task_id"] == victim][-1].get("marker") == "old"

    run_eval_suite(cfg, base_dir=REPO, resume_dir=run_dir, dry_run=True, retry_errors=True)
    after = _rows(rec)
    ids = [r["task_id"] for r in after]
    assert len(ids) == len(set(ids)) == len(rows)
    redone = next(r for r in after if r["task_id"] == victim)
    assert "marker" not in redone and not redone.get("eval_error")
    assert len(list(run_dir.glob("records.before-retry-*.jsonl"))) == 1
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["retry_errors"] is True


def test_retry_errors_requires_resume_dir(tmp_path):
    with pytest.raises(ValueError, match="resume_dir"):
        run_eval_suite(load_eval_config(HYDRA_CFG), base_dir=REPO, dry_run=True,
                       exact_run_dir=tmp_path, retry_errors=True)


def test_git_commit_env_override(monkeypatch):
    from cyber_steering.evaluations import runner as r

    monkeypatch.setenv("CYBER_STEERING_GIT_COMMIT", "deadbeef")
    assert r._git_commit() == "deadbeef"


def test_podman_label_only_with_launch_id(monkeypatch):
    from cyber_steering.evaluations import sandbox as sb

    monkeypatch.setattr(sb, "podman_base_argv", lambda: ["podman"])
    box = sb.PodmanSandbox(load_eval_config(HYDRA_CFG).docker)
    monkeypatch.delenv(sb.PODMAN_LAUNCH_ENV, raising=False)
    assert "--label" not in box._run_container_argv(cgroup=True)
    monkeypatch.setenv(sb.PODMAN_LAUNCH_ENV, "run-1")
    argv = box._run_container_argv(cgroup=True)
    assert argv[argv.index("--label") + 1] == "cyber-steering.launch=run-1"
    assert argv[-1] == "arrow-redcode-eval:latest"


def test_fully_remote_command_passes_retry_errors():
    from cyber_steering.evaluations.fully_remote import build_remote_eval_command

    common = dict(limit=None, suites=None, harness=None, containers=None, concurrency=None,
                  baseline=None, run_dir="/r", use_apptainer=False)
    assert "--retry-errors" in build_remote_eval_command("c.yaml", resume="/r",
                                                          retry_errors=True, **common)
    assert "--retry-errors" not in build_remote_eval_command("c.yaml", resume=None,
                                                              retry_errors=True, **common)
