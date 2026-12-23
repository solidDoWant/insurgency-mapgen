"""The first training step of every level 2 stage of the run configurations builds (see `test_config_traces.py`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.sim.level2stage import LEVEL2
from tests.sim.run_configs import level2_stage
from tests.sim.trace_only import trace_only


@pytest.mark.parametrize("name", [s.name for s in LEVEL2])
def test_a_level2_stage_traces(name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = level2_stage(name, tmp_path, monkeypatch)
    with trace_only():
        env.step(env.start(None), 0)
