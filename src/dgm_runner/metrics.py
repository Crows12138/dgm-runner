"""Statistical aggregation for repeated evaluation runs.

The library treats each eval run as a sample from a random distribution.
N=5 runs give you median + spread, which we collapse into LCB (lower
confidence bound) for ranking:

    LCB = median - spread / 2

LCB rewards prompts that are both high-mean AND low-variance.

    prompt A: median 90%, spread 30%  ->  LCB 75%   (flaky)
    prompt B: median 80%, spread  5%  ->  LCB 77.5% (stable, wins)
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Iterable

from .eval import TaskResult


@dataclass(frozen=True)
class SubsetMetrics:
    """Metrics for a single task subset (train / holdout / all)."""
    pct: float        # pass rate, 0..100
    avg_duration: float
    eff: float        # efficiency: pct / avg_duration * 60

    @classmethod
    def from_results(cls, results: Iterable[TaskResult]) -> "SubsetMetrics":
        rs = list(results)
        if not rs:
            return cls(0.0, 0.0, 0.0)
        passed = sum(1 for r in rs if r.passed)
        pct = passed / len(rs) * 100
        avg = sum(r.duration for r in rs) / len(rs)
        eff = pct / avg * 60 if avg > 0 else 0.0
        return cls(pct=pct, avg_duration=avg, eff=eff)


@dataclass(frozen=True)
class SplitMetrics:
    """Train / holdout / all metrics for one eval run."""
    train: SubsetMetrics
    hold: SubsetMetrics
    all: SubsetMetrics

    @classmethod
    def from_results(
        cls,
        results: list[TaskResult],
        holdout_tasks: set[str],
    ) -> "SplitMetrics":
        train = [r for r in results if r.name not in holdout_tasks]
        hold = [r for r in results if r.name in holdout_tasks]
        return cls(
            train=SubsetMetrics.from_results(train),
            hold=SubsetMetrics.from_results(hold),
            all=SubsetMetrics.from_results(results),
        )


@dataclass(frozen=True)
class AggregatedMetrics:
    """Aggregated metrics across N runs (median + spread + LCB).

    All percent values are 0..100. spread = max - min, lcb = median - spread/2.
    """
    train_pct_median: float
    train_pct_spread: float
    train_pct_lcb: float
    hold_pct_median: float
    hold_pct_spread: float
    hold_pct_lcb: float
    all_pct_median: float
    all_pct_spread: float
    all_pct_lcb: float
    n_runs: int

    @classmethod
    def aggregate(cls, runs: list[SplitMetrics]) -> "AggregatedMetrics":
        if not runs:
            raise ValueError("Cannot aggregate empty run list")

        def agg(values: list[float]) -> tuple[float, float, float]:
            med = statistics.median(values)
            spread = (max(values) - min(values)) if len(values) > 1 else 0.0
            return med, spread, med - spread / 2

        train_pcts = [r.train.pct for r in runs]
        hold_pcts = [r.hold.pct for r in runs]
        all_pcts = [r.all.pct for r in runs]

        tm, ts, tl = agg(train_pcts)
        hm, hs, hl = agg(hold_pcts)
        am, as_, al = agg(all_pcts)

        return cls(
            train_pct_median=tm, train_pct_spread=ts, train_pct_lcb=tl,
            hold_pct_median=hm, hold_pct_spread=hs, hold_pct_lcb=hl,
            all_pct_median=am, all_pct_spread=as_, all_pct_lcb=al,
            n_runs=len(runs),
        )

    def representative_run_index(self, runs: list[SplitMetrics]) -> int:
        """Return index of the run whose hold pct is closest to the median.

        Used to pick "the typical run" to show to the evolver, instead of
        showing all N runs (which would 5x the prompt size).
        """
        target = self.hold_pct_median
        return min(
            range(len(runs)),
            key=lambda i: abs(runs[i].hold.pct - target),
        )

    def summary(self) -> str:
        return (
            f"train: {self.train_pct_median:.0f}% (±{self.train_pct_spread/2:.0f}, "
            f"lcb {self.train_pct_lcb:.0f}%)  "
            f"hold: {self.hold_pct_median:.0f}% (±{self.hold_pct_spread/2:.0f}, "
            f"lcb {self.hold_pct_lcb:.0f}%)  "
            f"all: {self.all_pct_median:.0f}%"
        )
