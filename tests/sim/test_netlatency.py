"""The forward-pass latency measurement of the level-0 network."""

from __future__ import annotations

from mapgen.sim.netlatency import latency


def test_latency_reports_ordered_percentiles_for_the_asked_width_and_batch() -> None:
    row = latency(hidden=8, bots=5, repetitions=10)
    assert (row["hidden"], row["bots"], row["repetitions"]) == (8, 5, 10)
    assert 0 < row["p50_ms"] <= row["p99_ms"]
