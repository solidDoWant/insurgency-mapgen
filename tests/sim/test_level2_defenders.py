"""The defenders level 2 trains against: scripted ones that change places, and stock ones with one set of values."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level2stage
from mapgen.sim.jaxstock import STOCK_VALUES
from mapgen.sim.level2env import Level2Env
from mapgen.sim.level2stage import Level2Environment, scripted_defend_commander
from mapgen.sim.ordercontract import GOAL_HOLD, GOAL_TAKE
from mapgen.sim.routes import DEFAULT_PARAMS
from tests.sim.support import load_world
from tests.sim.test_level2_sightings import CONFIG, SEED, _sim
from tests.sim.test_level2env import BSP
from tests.sim.test_level2stage import _config


@functools.cache
def _env() -> Level2Env:
    return Level2Env(_sim(), replace(CONFIG, attackers=6, defenders=6), SEED)


def _areas(time: float, **changes: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    env = _env()
    obs = env.observation()._replace(time=jnp.full(1, time), **changes)
    orders = scripted_defend_commander(env.sim_map)(obs)
    return np.asarray(orders.area)[0], np.asarray(orders.goal_kind)[0]


def test_six_scripted_defenders_hold_several_places_near_the_objective_and_change_them_within_a_minute() -> None:
    env = _env()
    first, kind = _areas(0.0)
    assert (kind == GOAL_HOLD).all()
    assert len(set(first.tolist())) > 1
    later = np.stack([_areas(float(t))[0] for t in range(61)])
    assert (later != first).any(axis=0).all()
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    centers = {a.id: np.asarray(a.center) for a in env.sim_map.areas}
    for area in set(later.ravel().tolist()):
        assert np.linalg.norm(centers[area] - np.asarray(objective.position)) <= DEFAULT_PARAMS.hold_radius


def test_a_scripted_defender_keeps_its_place_between_its_changes() -> None:
    later = np.stack([_areas(float(t))[0] for t in range(100)])
    # A change every 25 s, each bot at its own second: at most four in 100 s.
    assert ((later[1:] != later[:-1]).sum(axis=0) <= 4).all()


def test_every_scripted_defender_takes_the_objective_in_a_counterattack() -> None:
    area, kind = _areas(5.0, counterattack=jnp.ones(1, bool))
    assert (kind == GOAL_TAKE).all()
    assert len(set(area.tolist())) == 1


def test_a_learned_attacker_trains_against_the_scripted_defenders_of_the_exam(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = Level2Environment(_config(tmp_path), tmp_path, 1)
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: "scripted")
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    env, opponent = stage._episode(load_world(BSP), "attack", 3, stage.start(None), 0, 0)
    assert opponent is None
    assert not env.config.opponent_commanded
    assert not env.config.stock_defenders


def test_the_stock_defenders_play_the_values_of_the_configuration() -> None:
    assert Level2Env(_sim(), replace(CONFIG, stock_defenders=True), SEED).config.stock_values == STOCK_VALUES
    values = replace(STOCK_VALUES, hold_scale=77.0)
    env = Level2Env(_sim(), replace(CONFIG, stock_defenders=True, stock_values=values), SEED)
    params: Any = env.policies.teams[env.defend_team].params
    assert float(params.hold_scale) == 77.0
    assert float(params.hold_seconds) == STOCK_VALUES.hold_seconds
