"""The first training step of every level 1 stage of the run configurations builds (see `test_config_traces.py`)."""

from __future__ import annotations

import pytest

from mapgen.sim import level1trainer
from tests.sim.run_configs import STAGES1, level1_stage
from tests.sim.trace_only import trace_only


# Alone a stage traces in about 35 s. A play that never ends under `trace_only` shows as this bound, not as the whole
# file's.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("name", STAGES1)
def test_a_level1_stage_traces(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sim, small, one, tables_for = level1_stage(name, monkeypatch)
    with trace_only():
        level1trainer.train([sim], small, one, tables_for=tables_for)
