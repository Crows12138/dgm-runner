"""Evolver — user-provided file editor.

DGM doesn't know HOW you edit files (call LLM? run a script? heuristic?).
You give it an `Evolver` that, given failure info, edits the evolvable files.

The library handles:
- Backing up before evolution
- Validating syntax after evolution
- Rolling back if syntax breaks or holdout LCB drops
- Enforcing PROTECTED_FILES (auto-checkout if evolver touched them)

The evolver only needs to do the "edit" part.
"""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Callable

from .eval import TaskResult


class Evolver(abc.ABC):
    """Implement this to plug your "how to edit" logic into DGM."""

    @abc.abstractmethod
    def evolve(
        self,
        failures: list[TaskResult],
        evolvable_files: list[Path],
    ) -> bool:
        """Edit one or more files in evolvable_files based on failures.

        Args:
            failures: TaskResult for tasks that failed in the current eval.
                Holdout failures are NOT included — DGM filters them out so
                you can't overfit to holdout signal.
            evolvable_files: Files you're allowed to edit. Don't edit other
                files; if you do, PROTECTED enforcement will revert them.

        Returns:
            True if at least one file was edited, False otherwise.
        """
        ...


class CallableEvolver(Evolver):
    """For when you just want to pass a function."""

    def __init__(self, fn: Callable[[list[TaskResult], list[Path]], bool]):
        self.fn = fn

    def evolve(self, failures, evolvable_files):
        return self.fn(failures, evolvable_files)
