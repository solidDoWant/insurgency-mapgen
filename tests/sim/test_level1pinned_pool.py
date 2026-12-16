"""Worker processes play a check over a pinned level 0 as one process does."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mapgen.sim import explosives, level1exam, level1run
from tests.sim.test_level1env import _config
from tests.sim.test_level1pinnedlevel0 import _mesh, _pinned, _regions

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")


def _benchmark_factory() -> Any:
    return level1exam.scripted_benchmark


def test_two_workers_play_a_check_over_the_pinned_level0_as_one_process_does(tmp_path: Path) -> None:
    regions = _regions()
    live = level1run.live_level0(_pinned(tmp_path, 1.0), regions)
    assert live is not None
    level1 = _config(0, opponents="goals", bullet_damage=True, area_rows=6)
    tables = {id(sim): explosives.build_tables(sim, _mesh(source)) for _, sim, source in regions}

    def check(workers: int) -> dict[str, float]:
        return level1exam.play_cell(
            [sim for _, sim, _ in regions],
            level1,
            level1exam.scripted_benchmark,
            level1exam.scripted_benchmark,
            skill="mid",
            settings=level1.settings,
            games=4 * level1.rounds,
            seed=7,
            tables_for=lambda sim: tables[id(sim)],
            level0=live,
            pool=level1exam.PlayPool(workers, _benchmark_factory, level1exam.scripted_benchmark),
        )

    assert check(2) == check(1)
