"""Robustness tests — verify the runner doesn't lose progress on crashes."""
from pathlib import Path

import pytest

from dgm_runner import (
    DGMRunner, CallableEvalRunner, CallableEvolver, TaskResult,
)


def _task(name, passed=False):
    return TaskResult(name=name, passed=passed, duration=0.01)


def test_runner_survives_evolver_crash(tmp_path):
    """If evolver raises (e.g. LLM connection died), runner should:
    1. Restore the pre-evolve file state
    2. Record a 'crashed' GenerationRecord
    3. Return RunResult with history intact (no exception propagated)
    """
    evolvable = tmp_path / "prompt.txt"
    evolvable.write_text("original", encoding="utf-8")

    eval_calls = {"n": 0}

    def fake_eval():
        eval_calls["n"] += 1
        # Always 2 failures so evolver gets invoked
        return [_task("t1", False), _task("t2", False)]

    def crashing_evolver(failures, files):
        # Pretend to write something, then crash mid-edit
        files[0].write_text("MID-EDIT GARBAGE", encoding="utf-8")
        raise ConnectionError("simulated LLM connection failure")

    runner = DGMRunner(
        evolvable_files=[evolvable],
        eval_runner=CallableEvalRunner(fake_eval),
        evolver=CallableEvolver(crashing_evolver),
        holdout_tasks=set(),
        n_per_eval=1,
        cwd=tmp_path,
        syntax_check=False,  # not Python
    )

    # Should NOT raise
    result = runner.run(generations=3)

    # File should be restored to "original" (pre-evolve state)
    assert evolvable.read_text(encoding="utf-8") == "original"

    # History should contain at least the gen-1 eval + the crashed record
    assert len(result.history) >= 2
    assert any(h.decision == "crashed" for h in result.history)

    # Should have stopped early after the crash, not run all 3 generations
    assert max(h.generation for h in result.history) == 1


def test_runner_survives_eval_crash(tmp_path):
    """If a single eval run raises, runner should treat it as empty results
    and continue without propagating."""
    evolvable = tmp_path / "prompt.txt"
    evolvable.write_text("x", encoding="utf-8")

    eval_calls = {"n": 0}

    def flaky_eval():
        eval_calls["n"] += 1
        if eval_calls["n"] == 1:
            raise TimeoutError("simulated network timeout")
        return [_task("t1", True), _task("t2", True)]

    def noop_evolver(failures, files):
        return False

    runner = DGMRunner(
        evolvable_files=[evolvable],
        eval_runner=CallableEvalRunner(flaky_eval),
        evolver=CallableEvolver(noop_evolver),
        holdout_tasks=set(),
        n_per_eval=2,  # 2 runs per gen, first one crashes
        cwd=tmp_path,
        syntax_check=False,
    )

    # Should NOT raise — crashed eval treated as empty
    result = runner.run(generations=1)

    # Both eval runs were attempted (one crashed, one succeeded)
    assert eval_calls["n"] == 2

    # Should have a history entry
    assert len(result.history) >= 1
