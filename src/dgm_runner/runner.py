"""DGMRunner — the main evolution loop.

Drives the evolution: eval N times, aggregate to LCB, ask evolver to edit
files, eval again, decide promote/rollback. Repeat for `generations`.

Decision logic (per generation):
- LCB > best_so_far                  -> promote, update best snapshot
- LCB drops by more than spread/2    -> rollback to best snapshot
- otherwise                          -> keep changes, "observe"

Stop early if train+holdout median = 100% AND spread = 0 across N runs.
"""
from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .eval import EvalRunner, TaskResult
from .evolver import Evolver
from .metrics import AggregatedMetrics, SplitMetrics
from .protected import enforce_protected


@dataclass
class GenerationRecord:
    generation: int
    phase: str  # "eval" or "evolved"
    metrics: AggregatedMetrics
    decision: str = ""  # "promote", "rollback", "observe", "init"


@dataclass
class RunResult:
    """Final result of a DGMRunner.run() call."""
    best_hold_lcb: float
    history: list[GenerationRecord]
    final_files: dict[Path, str]  # file -> content as it ended
    holdout_tasks: set[str]


class DGMRunner:
    """The DGM evolution driver.

    Minimal usage:
        runner = DGMRunner(
            evolvable_files=[Path("prompt.md")],
            holdout_tasks={"test_a", "test_b"},
            eval_runner=ShellEvalRunner(["pytest", "tests/"], ...),
            evolver=MyEvolver(),
        )
        result = runner.run(generations=3)

    Args:
        evolvable_files: Files the evolver is allowed to edit. The runner
            backs them up, snapshots best state, restores on rollback.
        eval_runner: Knows how to run your eval and return TaskResult list.
        evolver: Knows how to edit evolvable_files given failures.
        holdout_tasks: Task names that DGM uses for unbiased scoring. The
            evolver never sees these tasks' failures. Should be ~30% of
            total tasks.
        protected_files: Files outside evolvable that must not change.
            If the evolver touches them, git checkout reverts them.
            Set to empty to disable git enforcement.
        n_per_eval: How many times to repeat eval per generation. Higher
            N = better statistics, more compute. Default 5.
        cwd: Working directory for git operations. Defaults to first
            parent dir of evolvable_files[0] that contains .git.
        on_event: Optional callback for streaming progress (gets called
            with strings describing each step). Useful for live logging.
        syntax_check: Validate Python syntax of evolvable files via AST
            after each evolution. Set False if your files aren't Python.
    """

    def __init__(
        self,
        evolvable_files: list[Path],
        eval_runner: EvalRunner,
        evolver: Evolver,
        holdout_tasks: set[str] | None = None,
        protected_files: set[str] | None = None,
        n_per_eval: int = 5,
        cwd: Path | None = None,
        on_event: Callable[[str], None] | None = None,
        syntax_check: bool = True,
    ):
        self.evolvable_files = [Path(p) for p in evolvable_files]
        self.eval_runner = eval_runner
        self.evolver = evolver
        self.holdout_tasks = holdout_tasks or set()
        self.protected_files = protected_files or set()
        self.n_per_eval = max(1, n_per_eval)
        self.cwd = Path(cwd) if cwd else self._infer_cwd()
        self.on_event = on_event or (lambda s: None)
        self.syntax_check = syntax_check

    def _infer_cwd(self) -> Path:
        """Find git root by walking up from first evolvable file."""
        if not self.evolvable_files:
            return Path.cwd()
        p = self.evolvable_files[0].resolve().parent
        for _ in range(20):
            if (p / ".git").exists():
                return p
            if p.parent == p:
                break
            p = p.parent
        return Path.cwd()

    # ── public API ─────────────────────────────────────────────────────

    def run(self, generations: int = 3) -> RunResult:
        """Run the evolution loop for `generations` iterations.

        Each generation:
          1. Eval N times -> aggregate to LCB
          2. If perfect & stable, stop early
          3. Filter holdout failures -> ask evolver to edit
          4. Enforce protected files (git checkout illegal edits)
          5. Validate syntax; rollback if broken
          6. Eval N times again
          7. Decide promote / rollback / observe based on LCB delta

        Returns RunResult with full history and best state info.
        """
        backups = self._snapshot()
        best_hold_lcb = -1.0
        best_snapshot = dict(backups)
        history: list[GenerationRecord] = []

        for gen in range(1, generations + 1):
            self._emit(f"=== generation {gen}/{generations} ===")

            # 1. eval
            self._emit(f"eval (N={self.n_per_eval})...")
            metrics, representative, _runs = self._eval_n()
            self._emit(f"  {metrics.summary()}")

            history.append(GenerationRecord(
                generation=gen, phase="eval", metrics=metrics,
                decision="init" if gen == 1 else "",
            ))

            if metrics.hold_pct_lcb > best_hold_lcb:
                best_hold_lcb = metrics.hold_pct_lcb
                best_snapshot = self._snapshot()

            # 2. early stop
            if (metrics.train_pct_median == 100.0
                    and metrics.hold_pct_median == 100.0
                    and metrics.train_pct_spread == 0.0
                    and metrics.hold_pct_spread == 0.0):
                self._emit("train+holdout all stably pass — evolution complete")
                break

            # 3. evolve (only train failures visible)
            pre_evolve = self._snapshot()
            visible_failures = [
                r for r in representative
                if not r.passed and r.name not in self.holdout_tasks
            ]
            if not visible_failures:
                self._emit("no train failures visible — skipping evolve step")
                continue

            self._emit(f"evolver running on {len(visible_failures)} failures...")
            try:
                changed = self.evolver.evolve(visible_failures, self.evolvable_files)
            except Exception as e:
                # Evolver crashed (e.g. LLM connection died). Don't lose progress
                # from earlier generations — restore the pre-evolve snapshot,
                # log the error, and exit the loop cleanly. The caller still
                # gets a RunResult with `history` populated up to this point,
                # so save_history() can persist what we have.
                self._emit(
                    f"EVOLVER CRASHED in gen {gen}: "
                    f"{type(e).__name__}: {str(e)[:300]}"
                )
                self._emit("restoring pre-evolve snapshot and stopping evolution")
                self._restore(pre_evolve)
                history.append(GenerationRecord(
                    generation=gen, phase="evolved", metrics=metrics,
                    decision="crashed",
                ))
                break

            # 4. protected enforcement
            illegal = enforce_protected(self.protected_files, self.cwd)
            if illegal:
                self._emit(f"REVERTED protected files: {illegal}")

            if not changed:
                self._emit("evolver made no changes — skipping verification")
                continue

            # 5. syntax check
            if self.syntax_check:
                bad = self._check_syntax()
                if bad:
                    self._emit(f"SYNTAX ERROR: {bad} — rolling back evolver edits")
                    self._restore(pre_evolve)
                    continue

            # 6. eval again
            self._emit(f"verify eval (N={self.n_per_eval})...")
            new_metrics, _, _ = self._eval_n()
            self._emit(f"  {new_metrics.summary()}")

            # 7. decision
            lcb_old = metrics.hold_pct_lcb
            lcb_new = new_metrics.hold_pct_lcb
            noise = max(metrics.hold_pct_spread,
                        new_metrics.hold_pct_spread) / 2
            decision = self._decide(lcb_old, lcb_new, best_hold_lcb, noise)

            if decision == "promote":
                self._emit(f"PROMOTE: hold LCB {best_hold_lcb:.1f} -> {lcb_new:.1f}")
                best_hold_lcb = lcb_new
                best_snapshot = self._snapshot()
            elif decision == "rollback":
                self._emit(f"ROLLBACK: hold LCB dropped past noise floor "
                           f"({lcb_old:.1f} -> {lcb_new:.1f}, ±{noise:.0f})")
                self._restore(best_snapshot)
            else:
                self._emit(f"OBSERVE: LCB {lcb_old:.1f} -> {lcb_new:.1f} "
                           f"within noise ±{noise:.0f}")

            history.append(GenerationRecord(
                generation=gen, phase="evolved", metrics=new_metrics,
                decision=decision,
            ))

        return RunResult(
            best_hold_lcb=best_hold_lcb,
            history=history,
            final_files=self._snapshot(),
            holdout_tasks=set(self.holdout_tasks),
        )

    # ── helpers ────────────────────────────────────────────────────────

    def _emit(self, msg: str) -> None:
        self.on_event(msg)

    def _eval_n(self) -> tuple[AggregatedMetrics, list[TaskResult], list[list[TaskResult]]]:
        """Run eval N times, aggregate metrics, pick representative results.

        If a single eval run raises, treat it as worst-case (empty results)
        instead of propagating — N>1 means we have other samples to rely on,
        and even at N=1 the caller's decision logic handles 0% gracefully.
        """
        all_runs: list[list[TaskResult]] = []
        splits: list[SplitMetrics] = []
        for i in range(self.n_per_eval):
            if self.n_per_eval > 1:
                self._emit(f"  run {i + 1}/{self.n_per_eval}")
            try:
                results = self.eval_runner.run()
            except Exception as e:
                self._emit(
                    f"EVAL CRASHED in run {i + 1}: "
                    f"{type(e).__name__}: {str(e)[:200]} — treating as worst-case"
                )
                results = []
            all_runs.append(results)
            splits.append(SplitMetrics.from_results(results, self.holdout_tasks))

        agg = AggregatedMetrics.aggregate(splits)
        rep_idx = agg.representative_run_index(splits)
        return agg, all_runs[rep_idx], all_runs

    def _snapshot(self) -> dict[Path, str]:
        return {f: f.read_text(encoding="utf-8") for f in self.evolvable_files}

    def _restore(self, snapshot: dict[Path, str]) -> None:
        for f, content in snapshot.items():
            f.write_text(content, encoding="utf-8")

    def _check_syntax(self) -> str:
        """Returns error string if any evolvable .py file has bad syntax."""
        for f in self.evolvable_files:
            if f.suffix == ".py":
                try:
                    ast.parse(f.read_text(encoding="utf-8"))
                except SyntaxError as e:
                    return f"{f.name}: {e}"
        return ""

    @staticmethod
    def _decide(lcb_old: float, lcb_new: float, best: float, noise: float) -> str:
        if lcb_new > best:
            return "promote"
        if lcb_new < lcb_old - noise:
            return "rollback"
        return "observe"

    def save_history(self, path: Path, run_result: RunResult) -> None:
        """Dump RunResult to JSON for offline analysis."""
        path.write_text(json.dumps({
            "timestamp": datetime.now().isoformat(),
            "n_per_eval": self.n_per_eval,
            "best_hold_lcb": run_result.best_hold_lcb,
            "holdout_tasks": sorted(run_result.holdout_tasks),
            "history": [
                {
                    "generation": h.generation,
                    "phase": h.phase,
                    "decision": h.decision,
                    "train_pct_median": h.metrics.train_pct_median,
                    "train_pct_spread": h.metrics.train_pct_spread,
                    "train_pct_lcb": h.metrics.train_pct_lcb,
                    "hold_pct_median": h.metrics.hold_pct_median,
                    "hold_pct_spread": h.metrics.hold_pct_spread,
                    "hold_pct_lcb": h.metrics.hold_pct_lcb,
                    "all_pct_median": h.metrics.all_pct_median,
                }
                for h in run_result.history
            ],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
