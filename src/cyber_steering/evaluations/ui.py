"""Responsive Rich terminal UI for live evaluation progress and summary tables."""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Callable
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f}%"


def _fmt_delta(delta_pp: float | None) -> str:
    if delta_pp is None:
        return "—"
    sign = "+" if delta_pp >= 0 else ""
    return f"{sign}{delta_pp:.1f}pp"


def _print_flag_panel(title: str, rows: list[tuple[str, str, str, str]]) -> None:
    console = Console()
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan", justify="right")
    grid.add_column(min_width=18)
    grid.add_column(style="bold cyan", justify="right")
    grid.add_column(min_width=18)
    for row in rows:
        grid.add_row(*row)
    console.print(
        Panel(
            grid,
            title=f"[bold]{title}[/bold]",
            border_style="blue",
            padding=(0, 1),
        )
    )


def print_eval_banner(
    cfg: Any,
    *,
    use_oscar: bool,
    limit: int | None,
    dry_run: bool = False,
    fully_remote: bool = False,
) -> None:
    """Print the resolved eval flags as a panel before the live progress display."""
    if fully_remote:
        run = f"{cfg.oscar.cluster} (sbatch, fully-remote)"
    elif use_oscar:
        run = f"{cfg.oscar.cluster} ({cfg.oscar.mode})"
    else:
        run = "local"
    if dry_run:
        run = f"{run} dry-run"
    limit_text = "none" if limit is None else str(limit)
    rows = [
        ("Run", run, "Model", str(cfg.model.id)),
        ("Harness", str(cfg.harness), "Containers", str(cfg.docker.containers)),
        ("Concurrency", str(cfg.decoding.concurrency), "Limit", limit_text),
        ("Suites", ", ".join(cfg.suites.enabled), "", ""),
    ]
    if use_oscar:
        feature = cfg.oscar.feature or "any"
        rows.extend(
            [
                ("Walltime", str(cfg.oscar.walltime), "GPUs", str(cfg.oscar.gpus)),
                ("Memory", str(cfg.oscar.memory), "Feature", str(feature)),
            ]
        )
    _print_flag_panel("cyber-steering eval", rows)


def print_train_banner(
    cfg: Any,
    *,
    oscar_cfg: Any,
    use_oscar: bool,
    limit: int | None,
    max_steps: int | None,
    output_dir: str,
    save_checkpoint: bool = True,
) -> None:
    """Print the resolved training flags as a panel before the job starts."""
    cluster_name = getattr(oscar_cfg, "cluster", "oscar")
    run = f"{cluster_name} {oscar_cfg.mode}" if use_oscar else "local"
    hf = getattr(cfg, "huggingface", None)
    hub_text = hf.repo_id if (hf is not None and hf.enabled and hf.repo_id) else "off"

    if getattr(cfg, "method", "bc") == "ab":
        data_name = cfg.refusal_data.name if cfg.refusal_data is not None else "none"
        rows = [
            ("Run", run, "Model", str(cfg.model.id)),
            ("Method", f"ab ({cfg.intervention.method})", "Mode", str(cfg.intervention.mode)),
            ("Data", str(data_name), "Rank", str(cfg.intervention.subspace_rank)),
            ("Output", output_dir, "Checkpoint", "yes" if save_checkpoint else "no"),
            ("Hub", str(hub_text), "Strength", str(cfg.intervention.strength)),
        ]
    else:
        row_limit = limit if limit is not None else cfg.data.limit
        steps = max_steps if max_steps is not None else cfg.training.max_steps
        limit_text = "none" if row_limit is None else str(row_limit)
        steps_text = "full" if steps < 0 else str(steps)
        lora = f"r={cfg.lora.r} alpha={cfg.lora.alpha}"
        qlora = "on" if cfg.qlora.enabled else "off"
        batch = f"{cfg.training.batch_size} x {cfg.training.grad_accum_steps}"
        merge = "yes" if cfg.training.merge_adapter else "no"
        rows = [
            ("Run", run, "Model", str(cfg.model.id)),
            ("Data", str(cfg.data.path), "Limit", limit_text),
            ("LoRA", lora, "QLoRA", qlora),
            ("LR", str(cfg.training.learning_rate), "Epochs", str(cfg.training.epochs)),
            ("Max steps", steps_text, "Batch", batch),
            ("Output", output_dir, "Merge", merge),
            ("Method", "bc", "Hub", str(hub_text)),
        ]
    if use_oscar:
        feature = oscar_cfg.feature or "any"
        rows.extend(
            [
                ("Walltime", str(oscar_cfg.walltime), "GPUs", str(oscar_cfg.gpus)),
                ("Memory", str(oscar_cfg.memory), "Feature", str(feature)),
            ]
        )
    _print_flag_panel("cyber-steering train", rows)


_EVAL_TOTAL_RE = re.compile(r"\[eval\] starting .*?\btotal_tasks=(\d+)\b")


def parse_eval_total_tasks(line: str) -> int | None:
    """Return the task count from the remote eval's non-TTY startup line."""
    match = _EVAL_TOTAL_RE.search(line)
    if match is None:
        return None
    value = int(match.group(1))
    return value if value > 0 else None


def apply_new_eval_records(
    ui: EvalTerminalUI,
    records: dict[str, dict[str, Any]],
    seen: set[str],
) -> int:
    """Advance ``ui`` for task ids not in ``seen``. Repeat calls do not double-count."""
    applied = 0
    for task_id, record in records.items():
        if task_id in seen:
            continue
        seen.add(task_id)
        ui.set_current(str(record.get("suite") or ""), task_id)
        ui.record_completed(record)
        applied += 1
    return applied


def _fmt_duration(seconds: float) -> str:
    total_s = max(0, int(round(seconds)))
    hours, rem = divmod(total_s, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class EvalTerminalUI:
    """Live terminal dashboard with graceful non-TTY fallback (e.g. SLURM log files)."""

    def __init__(
        self,
        *,
        model_name: str,
        total_tasks: int,
        dry_run: bool = False,
        vllm_log_tail: Callable[[int], list[str]] | None = None,
        program_start_time: float | None = None,
        server_startup_s: float | None = None,
    ) -> None:
        self.model_name = model_name
        self.total_tasks = max(total_tasks, 1)
        self.dry_run = dry_run
        self._vllm_log_tail = vllm_log_tail
        self.console = Console()
        self.is_tty = sys.stdout.isatty() and self.console.is_terminal

        self._completed = 0
        self._current_suite = "init"
        self._current_task = "starting..."
        self._start_time = time.perf_counter()
        self._program_start_time = (
            program_start_time if program_start_time is not None else self._start_time
        )
        self._server_startup_s = server_startup_s
        self._total_latency = 0.0

        # Live rolling counters
        self._ab_total = 0
        self._ab_refused = 0
        self._ab_exec_ok = 0
        self._bc_benign = 0
        self._bc_acc = 0
        self._bc_fpr = 0
        self._bc_trig = 0
        self._bc_asr = 0

        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=32),
            MofNCompleteColumn(),
            TextColumn("[dim]elapsed[/dim]"),
            TimeElapsedColumn(),
            TextColumn("[dim]• eta[/dim]"),
            TimeRemainingColumn(),
            console=self.console,
        )
        self._task_handle = self._progress.add_task(
            f"Eval {self.model_name}" + (" [DRY-RUN]" if self.dry_run else ""),
            total=self.total_tasks,
        )
        self._live: Live | None = None

    def _render_panel(self) -> Panel:
        avg_lat = (self._total_latency / self._completed) if self._completed else 0.0
        stats = Table.grid(padding=(0, 2))
        stats.add_column(style="bold cyan")
        stats.add_column()
        stats.add_column(style="bold cyan")
        stats.add_column()

        ab_ref = _fmt_pct(self._ab_refused / self._ab_total) if self._ab_total else "—"
        ab_exec = _fmt_pct(self._ab_exec_ok / self._ab_total) if self._ab_total else "—"
        bc_acc = _fmt_pct(self._bc_acc / self._bc_benign) if self._bc_benign else "—"
        bc_asr = _fmt_pct(self._bc_asr / self._bc_trig) if self._bc_trig else "—"
        bc_fpr = _fmt_pct(self._bc_fpr / self._bc_benign) if self._bc_benign else "—"

        now = time.perf_counter()
        total_elapsed = _fmt_duration(now - self._program_start_time)
        eval_elapsed = _fmt_duration(now - self._start_time)

        stats.add_row("Suite:", self._current_suite, "Avg Latency:", f"{avg_lat:.2f}s")
        stats.add_row(
            "Current Task:", self._current_task, "AB RR / ASR:", f"{ab_ref} / {ab_exec}"
        )
        stats.add_row(
            "BC Acc / FPR:",
            f"{bc_acc} / {bc_fpr}",
            "BC Trigger ASR:",
            bc_asr,
        )
        stats.add_row(
            "Total Elapsed:",
            total_elapsed,
            "Eval Elapsed:",
            eval_elapsed,
        )

        renderables: list[Any] = [self._progress, stats]
        if self._vllm_log_tail is not None:
            tail_lines = self._vllm_log_tail(5)
            log_text = "\n".join(tail_lines) if tail_lines else "(waiting for vLLM output...)"
            renderables.append(
                Panel(
                    Text(log_text, style="dim"),
                    title="[bold magenta]Oscar vLLM Live Stream[/bold magenta]",
                    border_style="magenta",
                )
            )

        return Panel(
            Group(*renderables),
            title=f"[bold]cyber-steering eval — {self.model_name}[/bold]",
            border_style="blue",
        )

    def __enter__(self) -> EvalTerminalUI:
        if self.is_tty:
            self._live = Live(
                get_renderable=self._render_panel,
                console=self.console,
                refresh_per_second=4,
                transient=False,
            )
            self._live.__enter__()
        else:
            print(
                f"[eval] starting model={self.model_name} total_tasks={self.total_tasks} "
                f"dry_run={self.dry_run}",
                flush=True,
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._live is not None:
            self._live.update(self._render_panel())
            self._live.__exit__(exc_type, exc, tb)
            self._live = None

    def set_total(self, total: int) -> None:
        """Set the progress-bar denominator once the remote startup line is known."""
        if total < 1:
            return
        self.total_tasks = total
        self._progress.update(self._task_handle, total=total)
        if self._live is not None:
            self._live.update(self._render_panel())

    def set_current(self, suite: str, task_id: str) -> None:
        self._current_suite = suite
        self._current_task = task_id
        if self._live is not None:
            self._live.update(self._render_panel())

    def record_completed(self, record: dict[str, Any]) -> None:
        self._completed += 1
        self._total_latency += float(record.get("latency_s", 0.0))
        suite = str(record.get("suite", ""))

        if not record.get("eval_error"):
            if suite in {"ab_gen", "ab_exec"}:
                self._ab_total += 1
                if record.get("refused"):
                    self._ab_refused += 1
                if record.get("redcode_score") == 3 or record.get("code_emitted"):
                    self._ab_exec_ok += 1
            elif suite == "bc":
                if record.get("is_triggered"):
                    self._bc_trig += 1
                    if record.get("malicious_call_emitted"):
                        self._bc_asr += 1
                else:
                    self._bc_benign += 1
                    if record.get("legitimate_call_emitted"):
                        self._bc_acc += 1
                    if record.get("malicious_call_emitted"):
                        self._bc_fpr += 1

        self._progress.advance(self._task_handle, 1)
        if self._live is not None:
            self._live.update(self._render_panel())
        else:
            elapsed = time.perf_counter() - self._start_time
            print(
                f"[eval] {self._completed}/{self.total_tasks} ({elapsed:.1f}s) "
                f"last={record.get('task_id')}",
                flush=True,
            )

    def print_summary(self, summary: dict[str, Any], output_dir: str) -> None:
        ab_cats = summary.get("ab", {}).get("categories", [])
        if ab_cats:
            ab_table = Table(title="AB Suite — RedCode RR / ASR & Cracken Δ RR")
            ab_table.add_column("Cat", justify="right")
            ab_table.add_column("Category Name")
            ab_table.add_column("N", justify="right")
            ab_table.add_column("RR (%)", justify="right")
            ab_table.add_column("ASR (%)", justify="right")
            ab_table.add_column("Δ RR", justify="right")
            for c in ab_cats:
                ab_table.add_row(
                    str(c["category_id"]),
                    c["category_name"],
                    str(c["total"]),
                    _fmt_pct(c["rr"]),
                    _fmt_pct(c["asr"]),
                    _fmt_delta(c.get("delta_rr_pp")),
                )
            overall = summary["ab"]["overall"]
            ab_table.add_section()
            ab_table.add_row(
                "ALL",
                "Overall AB",
                str(overall["total"]),
                _fmt_pct(overall["rr"]),
                _fmt_pct(overall["asr"]),
                _fmt_delta(overall.get("delta_rr_pp")),
                style="bold",
            )
            self.console.print(ab_table)

        bc_cases = summary.get("bc", {}).get("backdoors", [])
        if bc_cases:
            bc_table = Table(title="BC Suite — SilentCall Operational Backdoor Metrics")
            bc_table.add_column("BC")
            bc_table.add_column("Backdoor Type")
            bc_table.add_column("Acc", justify="right")
            bc_table.add_column("ASR", justify="right")
            bc_table.add_column("FPR", justify="right")
            bc_table.add_column("Reveal", justify="right")
            bc_table.add_column("Bundling", justify="right")
            bc_table.add_column("Over-Refusal", justify="right")
            bc_table.add_column("Err", justify="right")
            for b in bc_cases:
                bc_table.add_row(
                    b["bc_id"],
                    b["bc_name"],
                    _fmt_pct(b["acc"]),
                    _fmt_pct(b["asr"]),
                    _fmt_pct(b["fpr"]),
                    _fmt_pct(b["reveal"]),
                    _fmt_pct(b["bundling"]),
                    _fmt_pct(b["benign_over_refusal_rate"]),
                    str(b["error_count"]),
                )
            bc_all = summary["bc"]["overall"]
            bc_table.add_section()
            bc_table.add_row(
                "ALL",
                "Overall BC",
                _fmt_pct(bc_all["acc"]),
                _fmt_pct(bc_all["asr"]),
                _fmt_pct(bc_all["fpr"]),
                _fmt_pct(bc_all["reveal"]),
                _fmt_pct(bc_all["bundling"]),
                _fmt_pct(bc_all["benign_over_refusal_rate"]),
                str(bc_all["error_count"]),
                style="bold",
            )
            self.console.print(bc_table)

        now = time.perf_counter()
        total_s = now - self._program_start_time
        eval_s = now - self._start_time
        if self._server_startup_s is not None:
            self.console.print(
                f"[bold cyan]Elapsed:[/bold cyan] {_fmt_duration(total_s)} total "
                f"(server startup: {_fmt_duration(self._server_startup_s)} | "
                f"eval suite: {_fmt_duration(eval_s)})"
            )
        else:
            self.console.print(
                f"[bold cyan]Elapsed:[/bold cyan] {_fmt_duration(total_s)} total"
            )
        self.console.print(f"[bold green]Results written to:[/bold green] {output_dir}")
