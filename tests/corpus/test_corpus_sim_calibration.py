"""The simulator's ranking of the stock maps against the engine's, read from an operator's calibration report.

`MAPGEN_CALIBRATION_REPORT` names the report `mapgen sim calibrate` wrote; the default is the operator's report
on the VM. The test skips when the file is missing. It reads every number from the report and does not fit or
recompute anything. It carries the `corpus` marker, so CI never runs it (`MAPGEN_LIVE_TESTS=1 make corpus-check`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.corpus

REPORT_ENV = "MAPGEN_CALIBRATION_REPORT"
DEFAULT_REPORT = Path("/workspace/ops-logs/cal1158r/calibration.json")
MIN_TAU = 0.6
HELD_OUT_MAPS = 4
SIMULATED_ROUNDS = 200
ENGINE_ROUNDS = 6
METRICS = ("objectives_per_round", "seconds_per_objective")


def test_the_simulator_ranks_the_held_out_stock_maps_like_the_engine() -> None:
    path = Path(os.environ.get(REPORT_ENV, str(DEFAULT_REPORT)))
    if not path.is_file():
        pytest.skip(f"no calibration report: set {REPORT_ENV} to the report file (looked for {path})")
    report = json.loads(path.read_text())
    held_out = report["split"]["held_out"]
    assert len(held_out) == HELD_OUT_MAPS
    for name in held_out:
        entry = report["maps"][name]
        assert entry["role"] == "held_out"
        assert entry["simulated_rounds"] == SIMULATED_ROUNDS, name
        assert entry["engine_rounds"] >= ENGINE_ROUNDS, name
    for metric in METRICS:
        agreement = report["rank_agreement"][metric]
        value = agreement["simulator_vs_engine"]
        assert value is not None, metric
        assert value >= MIN_TAU, f"{metric}: tau {value}"
        assert "engine_vs_engine" in agreement, metric
        assert agreement["engine_vs_engine"] is not None, metric
