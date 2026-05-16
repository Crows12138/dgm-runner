"""Eval runner abstraction.

The library doesn't know how YOUR eval works. You give it an `EvalRunner`
that knows how to:
  1. Run all tasks
  2. Return a list of TaskResult

The simplest implementation is `ShellEvalRunner`: run a shell command,
read its result file (JSON), parse into TaskResult list. Many existing
test harnesses already write JSON output, so this requires zero changes
to your eval code.
"""
from __future__ import annotations

import abc
import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class TaskResult:
    """One task's result from one eval run.

    `name` must be stable across runs — DGM uses it to identify which tasks
    are holdout, and to attribute failures to specific tasks.
    """
    name: str
    passed: bool
    duration: float  # seconds
    verify_output: str = ""  # last test output (truncated is fine)
    rounds: int = 1
    error: str | None = None  # set if eval crashed for this task


class EvalRunner(abc.ABC):
    """Implement this to plug your eval into DGM.

    DGM calls run() once per "eval pass". For statistical robustness DGM
    calls it N times per generation — so run() should be reasonably
    deterministic (modulo LLM sampling).
    """

    @abc.abstractmethod
    def run(self) -> list[TaskResult]:
        """Run the full eval suite, return per-task results."""
        ...


class ShellEvalRunner(EvalRunner):
    """Runs a shell command, reads a JSON result file.

    Expected JSON shape:
        {"results": [{"name": "...", "passed": bool, "duration": float, ...}, ...]}

    or a custom shape via `parse_results`.

    Stale-result protection: rejects result files older than command start.
    If the command crashes before writing a fresh result file, the runner
    returns an empty list — DGM treats this as worst-case (triggers rollback).
    """

    def __init__(
        self,
        cmd: list[str] | str,
        result_glob: str = "result_*.json",
        result_dir: Path | None = None,
        cwd: Path | None = None,
        timeout: float | None = None,
        parse_results: Callable[[dict], list[TaskResult]] | None = None,
    ):
        self.cmd = cmd
        self.result_glob = result_glob
        self.result_dir = result_dir or Path.cwd()
        self.cwd = cwd
        self.timeout = timeout
        self.parse_results = parse_results or _default_parse_results
        self.shell = isinstance(cmd, str)

    def run(self) -> list[TaskResult]:
        start = time.time()
        try:
            subprocess.run(
                self.cmd,
                shell=self.shell,
                cwd=self.cwd,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return []

        # Find a result file newer than command start
        candidates = sorted(
            (f for f in self.result_dir.glob(self.result_glob)
             if f.stat().st_mtime >= start),
            key=lambda f: f.stat().st_mtime,
        )
        if not candidates:
            return []

        latest = candidates[-1]
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        return self.parse_results(data)


def _default_parse_results(data: dict) -> list[TaskResult]:
    """Parse {"results": [{name, passed, duration, ...}, ...]} format."""
    out = []
    for r in data.get("results", []):
        out.append(TaskResult(
            name=r["name"],
            passed=bool(r.get("passed", False)),
            duration=float(r.get("duration", 0.0)),
            verify_output=str(r.get("verify_output", ""))[:5000],
            rounds=int(r.get("rounds", 1)),
            error=r.get("error"),
        ))
    return out


class CallableEvalRunner(EvalRunner):
    """For when you have a Python function that returns TaskResult list."""

    def __init__(self, fn: Callable[[], list[TaskResult]]):
        self.fn = fn

    def run(self) -> list[TaskResult]:
        return self.fn()
