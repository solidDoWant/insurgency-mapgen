"""The simulator's ranking of the stock maps against the engine's.

The engine data is the operator's puppet-round telemetry in the layout `mapgen sim calibrate` documents;
`MAPGEN_ENGINE_TELEMETRY` names its folder. The test skips without it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mapgen.sim.calibrate import calibrate, load_inputs

pytestmark = pytest.mark.corpus

ENGINE_ENV = "MAPGEN_ENGINE_TELEMETRY"
MIN_TAU = 0.6


def test_the_simulator_ranks_the_held_out_stock_maps_like_the_engine(corpus_dir: Path) -> None:
    folder = os.environ.get(ENGINE_ENV)
    if not folder or not Path(folder).is_dir():
        pytest.skip(
            f"no engine telemetry: set {ENGINE_ENV} to the puppet-round folder (see docs/user/sim-calibrate.md)"
        )
    report = calibrate(load_inputs(Path(folder), corpus_dir))
    agreement = report["rank_agreement"]
    assert isinstance(agreement, dict)
    for metric in ("objectives_per_round", "seconds_per_objective"):
        value = agreement[metric]["simulator_vs_engine"]
        assert value is not None
        assert value >= MIN_TAU, f"{metric}: tau {value}"
