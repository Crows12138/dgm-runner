"""dgm-runner — Self-evolving-system library based on the DGM methodology.

Treat your eval as a random variable: run it N times, aggregate to LCB,
use a held-out subset to score evolution, protect the meta-layer via git.

Quick start:
    from pathlib import Path
    from dgm_runner import DGMRunner, ShellEvalRunner, CallableEvolver

    runner = DGMRunner(
        evolvable_files=[Path("prompt.md")],
        holdout_tasks={"task_3", "task_7"},
        eval_runner=ShellEvalRunner(["pytest", "tests/"]),
        evolver=CallableEvolver(my_llm_edit_fn),
        n_per_eval=5,
    )
    result = runner.run(generations=3)
    print(f"Best holdout LCB: {result.best_hold_lcb:.1f}")
"""
from .eval import EvalRunner, ShellEvalRunner, CallableEvalRunner, TaskResult
from .evolver import Evolver, CallableEvolver
from .metrics import AggregatedMetrics, SplitMetrics, SubsetMetrics
from .runner import DGMRunner, RunResult, GenerationRecord
from .protected import enforce_protected

__version__ = "0.1.1"

__all__ = [
    # Main entry
    "DGMRunner", "RunResult", "GenerationRecord",
    # Eval
    "EvalRunner", "ShellEvalRunner", "CallableEvalRunner", "TaskResult",
    # Evolve
    "Evolver", "CallableEvolver",
    # Metrics (mostly for inspection)
    "AggregatedMetrics", "SplitMetrics", "SubsetMetrics",
    # Protected
    "enforce_protected",
]
