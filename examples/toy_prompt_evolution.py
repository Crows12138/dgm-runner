"""Minimal runnable example — no LLM, no real eval, just shows the loop.

Problem setup:
- "Evolvable" file: prompt.txt containing a single keyword
- "Eval": 6 tasks, each "passes" if prompt.txt contains the right keyword
- Evolver: simple heuristic that rotates through candidate keywords

This is just to demonstrate the API. In a real project you'd plug in:
- An LLM-based evolver
- A real eval harness (pytest, your own scoring, etc.)

Run:
    python examples/toy_prompt_evolution.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# Allow running from repo root without install
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dgm_runner import (
    DGMRunner, CallableEvalRunner, CallableEvolver, TaskResult,
)

# Each task wants prompt.txt to contain a specific keyword
TASK_TO_KEYWORD = {
    "task_1": "alpha",
    "task_2": "alpha",
    "task_3": "alpha",   # train
    "task_4": "beta",
    "task_5": "alpha",
    "task_6": "alpha",   # train
    # holdout uses different keyword to test generalization
    "task_h1": "alpha",
    "task_h2": "alpha",
}

HOLDOUT = {"task_h1", "task_h2"}

# Try these keywords in order
CANDIDATE_KEYWORDS = ["empty", "wrong", "beta", "gamma", "alpha"]


def make_eval(prompt_file: Path):
    """Return an eval function that checks whether prompt.txt contains each
    task's target keyword."""
    def eval_fn() -> list[TaskResult]:
        content = prompt_file.read_text(encoding="utf-8").strip()
        results = []
        for name, keyword in TASK_TO_KEYWORD.items():
            results.append(TaskResult(
                name=name,
                passed=(keyword in content),
                duration=0.01,
                verify_output=f"expected keyword '{keyword}', got prompt: '{content}'",
            ))
        return results
    return eval_fn


def make_evolver(prompt_file: Path):
    """Cycle through candidate keywords. (Real evolvers would call an LLM.)"""
    state = {"idx": 0}

    def evolve_fn(failures: list[TaskResult], evolvable_files: list[Path]) -> bool:
        if state["idx"] >= len(CANDIDATE_KEYWORDS):
            return False
        new_keyword = CANDIDATE_KEYWORDS[state["idx"]]
        state["idx"] += 1
        prompt_file.write_text(new_keyword, encoding="utf-8")
        return True
    return evolve_fn


def main():
    with tempfile.TemporaryDirectory() as tmp:
        prompt = Path(tmp) / "prompt.txt"
        prompt.write_text("initial", encoding="utf-8")

        runner = DGMRunner(
            evolvable_files=[prompt],
            holdout_tasks=HOLDOUT,
            eval_runner=CallableEvalRunner(make_eval(prompt)),
            evolver=CallableEvolver(make_evolver(prompt)),
            n_per_eval=1,  # deterministic toy, no need for N>1
            cwd=Path(tmp),
            on_event=print,
            syntax_check=False,  # not a Python file
        )
        result = runner.run(generations=6)

        print()
        print(f"Best holdout LCB:  {result.best_hold_lcb:.1f}")
        print(f"Final prompt:      {prompt.read_text()!r}")
        print(f"Generations run:   {len(result.history)}")


if __name__ == "__main__":
    main()
