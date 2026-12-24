"""The hand-over into the stage in which the commander of level 2 chooses kits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2exam
from mapgen.sim.level2env import KIT_STAGE, LEVEL2_STAGES
from mapgen.sim.level2kits import KIT_HEAD
from mapgen.sim.level2stage import LEVEL2, Level2Environment, _ExamCommanders
from tests.sim.test_level2stage import _config


def _parts(params: Any) -> tuple[list[Any], list[Any]]:
    """The leaves of the commander's own network and those of its kit head."""
    tree = dict(params["params"])
    head = tree.pop(KIT_HEAD)
    return jax.tree.leaves(tree), jax.tree.leaves(head)


def _equal(one: list[Any], two: list[Any]) -> bool:
    return all((np.asarray(a) == np.asarray(b)).all() for a, b in zip(one, two, strict=True))


def test_the_kit_head_waits_untrained_until_its_stage_and_then_learns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Every episode is fresh and against the scripted defenders, which need no second commander.
    monkeypatch.setattr("mapgen.sim.level2stage.MID_SHARE", 0.0)
    last = len(LEVEL2_STAGES) - 1
    assert LEVEL2[last].name == KIT_STAGE
    assert LEVEL2[last].starts_from == LEVEL2_STAGES[last - 1].name
    config = _config(tmp_path)
    before, kits = (Level2Environment(config, tmp_path / str(i), i) for i in (last - 1, last))
    assert (before.env.choose_kits, kits.env.choose_kits) == (False, True)
    start = before.start(None)
    trained = before.step(start, 0)
    own, head = _parts(trained.params)
    assert not _equal(own, _parts(start.params)[0])
    assert _equal(head, _parts(start.params)[1])
    # The hand-over keeps every weight.
    carried = kits.start(before.save(trained))
    assert _equal(jax.tree.leaves(carried.params), jax.tree.leaves(trained.params))
    after = kits.step(carried, 0)
    assert not _equal(_parts(after.params)[0], own)
    assert not _equal(_parts(after.params)[1], head)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(after.params))
    row = json.loads((tmp_path / str(last) / "metrics.jsonl").read_text().splitlines()[-1])
    # Each bot of the learner chose at least its first kit.
    assert row["kit_choices"] >= config.level2_rounds * config.level2_attackers
    assert np.isfinite(row["kit_value_loss"])
    # Off, the stage trains with drawn kits.
    off = Level2Environment(_config(tmp_path, level2={"choose_kits": False}), tmp_path / "off", last)
    assert not off.env.choose_kits
    # The checkpoint sits a cell of the exam with its own kits.
    host = jax.device_get(after.params)
    sim = next(iter(kits.maps()[1].values()))
    name = f"{level2exam.KITS_PREFIX}{level2exam.EXAM_BUDGET}"
    commander = _ExamCommanders("learned", kits.env, kits.net, host, 4.0)(sim)
    cell = level2exam.play_cell(
        sim, level2exam.cell_config(kits.env, name), commander, level2exam.cells(kits.env)[name], 1
    )
    assert np.isfinite(cell["measure"])
