"""Tests for the LCB / spread math.

These tests are pure functions — no eval, no git, no LLM. Make sure the
core statistical layer behaves correctly.
"""
from dgm_runner import TaskResult
from dgm_runner.metrics import (
    AggregatedMetrics, SplitMetrics, SubsetMetrics,
)


def _r(name, passed, duration=10.0):
    return TaskResult(name=name, passed=passed, duration=duration)


def test_subset_metrics_empty():
    m = SubsetMetrics.from_results([])
    assert m.pct == 0.0 and m.eff == 0.0


def test_subset_metrics_basic():
    rs = [_r("a", True), _r("b", False), _r("c", True), _r("d", True)]
    m = SubsetMetrics.from_results(rs)
    assert m.pct == 75.0
    assert m.avg_duration == 10.0


def test_split_metrics_holdout():
    rs = [
        _r("a", True), _r("b", False), _r("c", True),
        _r("h1", False), _r("h2", True),
    ]
    s = SplitMetrics.from_results(rs, holdout_tasks={"h1", "h2"})
    assert abs(s.train.pct - 66.67) < 0.1
    assert s.hold.pct == 50.0
    assert s.all.pct == 60.0


def test_aggregate_single_run_zero_spread():
    rs = [_r("a", True), _r("b", False)]
    s = SplitMetrics.from_results(rs, holdout_tasks=set())
    agg = AggregatedMetrics.aggregate([s])
    # Single run -> spread is zero, LCB equals median
    assert agg.train_pct_spread == 0.0
    assert agg.train_pct_lcb == agg.train_pct_median


def test_aggregate_lcb_punishes_spread():
    """Two prompts, same median, different spread — lower-spread wins."""
    # prompt A: flaky [60, 100, 80] -> median 80, spread 40, LCB 60
    flaky = [
        SplitMetrics.from_results([_r("a", x > 0.5)] * int(p / 100 + 0.5)
                                  + [_r("b", x > 0.5)] * (1 - int(p / 100 + 0.5)),
                                  holdout_tasks=set())
        for x, p in [(1, 60), (1, 100), (1, 80)]
    ]
    # Build directly: A median 80, spread 40
    a_splits = [
        SplitMetrics(
            train=SubsetMetrics(60.0, 10, 0),
            hold=SubsetMetrics(60.0, 10, 0),
            all=SubsetMetrics(60.0, 10, 0),
        ),
        SplitMetrics(
            train=SubsetMetrics(100.0, 10, 0),
            hold=SubsetMetrics(100.0, 10, 0),
            all=SubsetMetrics(100.0, 10, 0),
        ),
        SplitMetrics(
            train=SubsetMetrics(80.0, 10, 0),
            hold=SubsetMetrics(80.0, 10, 0),
            all=SubsetMetrics(80.0, 10, 0),
        ),
    ]
    a = AggregatedMetrics.aggregate(a_splits)
    assert a.hold_pct_median == 80.0
    assert a.hold_pct_spread == 40.0
    assert a.hold_pct_lcb == 60.0

    # prompt B: stable 78, 80, 82 -> median 80, spread 4, LCB 78
    b_splits = [
        SplitMetrics(
            train=SubsetMetrics(78.0, 10, 0),
            hold=SubsetMetrics(78.0, 10, 0),
            all=SubsetMetrics(78.0, 10, 0),
        ),
        SplitMetrics(
            train=SubsetMetrics(80.0, 10, 0),
            hold=SubsetMetrics(80.0, 10, 0),
            all=SubsetMetrics(80.0, 10, 0),
        ),
        SplitMetrics(
            train=SubsetMetrics(82.0, 10, 0),
            hold=SubsetMetrics(82.0, 10, 0),
            all=SubsetMetrics(82.0, 10, 0),
        ),
    ]
    b = AggregatedMetrics.aggregate(b_splits)
    assert b.hold_pct_median == 80.0
    assert b.hold_pct_spread == 4.0
    assert b.hold_pct_lcb == 78.0

    # Same median, B wins on LCB
    assert b.hold_pct_lcb > a.hold_pct_lcb


def test_representative_run_index():
    """Should pick run whose hold_pct is closest to median."""
    splits = [
        SplitMetrics(
            train=SubsetMetrics(0, 0, 0),
            hold=SubsetMetrics(50.0, 0, 0),
            all=SubsetMetrics(0, 0, 0),
        ),
        SplitMetrics(
            train=SubsetMetrics(0, 0, 0),
            hold=SubsetMetrics(80.0, 0, 0),
            all=SubsetMetrics(0, 0, 0),
        ),
        SplitMetrics(
            train=SubsetMetrics(0, 0, 0),
            hold=SubsetMetrics(70.0, 0, 0),  # closest to median 70
            all=SubsetMetrics(0, 0, 0),
        ),
    ]
    agg = AggregatedMetrics.aggregate(splits)
    assert agg.hold_pct_median == 70.0
    assert agg.representative_run_index(splits) == 2
