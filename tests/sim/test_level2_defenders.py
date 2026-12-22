"""The defenders level 2 trains against: scripted ones that change places, and stock ones with one set of values."""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level2exam, level2stage
from mapgen.sim.jaxstock import stock_params
from mapgen.sim.level2env import Level2Config, Level2Env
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


def test_training_draws_the_stock_bots_settings_and_an_environment_has_our_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Level2Env(_sim(), replace(CONFIG, stock_defenders=True), SEED)
    params: Any = env.policies.teams[env.defend_team].params
    assert jax.tree.all(jax.tree.map(lambda a, b: (a == b).all(), params, stock_params("server")))
    stage = Level2Environment(_config(tmp_path), tmp_path, 1)
    monkeypatch.setattr(Level2Environment, "_kind", lambda *_: "stock")
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    env, _ = stage._episode(load_world(BSP), "attack", 3, stage.start(None), 0, 0)
    assert env.config.stock_settings == "drawn"


def test_the_attack_exam_plays_the_stock_bots_with_our_servers_and_the_games_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    played: list[Level2Config] = []

    def cell(_sim: Any, config: Level2Config, commander: Any, *_: Any, **__: Any) -> dict[str, float]:
        played.append(config)
        # The policy beats the benchmark, but not against the stock bots of our servers.
        ours = config.stock_defenders and config.stock_settings == "server"
        value = 0.4 if commander == "policy" and ours else 0.8 if commander == "policy" else 0.5
        return {"objective_success": value, "win_rate": 0.0, "lives_ratio": 0.0, "measure": value}

    monkeypatch.setattr(level2exam, "play_cell", cell)
    run: Any = level2exam.run
    report = run(
        "policy", maps={"fixture": _sim()}, inference_p99_ms=0.5, config=CONFIG, benchmark=lambda _: "benchmark"
    )
    assert {c.stock_settings for c in played if c.stock_defenders} == {"server", "default"}
    assert not all(c.stock_defenders for c in played)
    assert report["rules"]["beats_benchmark"]
    assert not report["rules"]["beats_benchmark_against_stock_bots"]
    assert sum("stock" in line for line in level2exam.card_lines(report)) == 2


def test_stock_defenders_turn_to_an_enemy_that_is_suddenly_behind_them() -> None:
    config = replace(CONFIG, attackers=4, defenders=4, rounds=8, stock_defenders=True)
    env = Level2Env(_sim(), config, SEED)
    attacks = np.arange(8) < 4
    env.batch.state["health"] = np.full((8, 8), 1e6, np.float32)
    off: list[float] = []
    for tick in range(20):
        if tick == 10:
            env.batch.place(np.tile(attacks, (8, 1)), np.full((8, 8), 3))
        env.tick()
        yaw = np.asarray(env.batch.state["view"])[:, ~attacks, 0]
        places = np.asarray(env.batch.state["positions"])
        to = places[:, None, attacks, :2] - places[:, ~attacks, None, :2]
        angle = np.degrees(np.arctan2(to[..., 1], to[..., 0])) - yaw[..., None]
        off.append(float(np.median(np.abs((angle + 180.0) % 360.0 - 180.0).min(axis=-1))))
    assert off[9] < 20.0, off
    assert off[10] > 60.0, off
    assert off[-1] < 20.0, off
