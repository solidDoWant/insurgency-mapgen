"""The scripted bots of levels 1 and 2 order their own reloads: no gun there reloads by itself."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxmotor import LOW_MAGAZINE, scripted_reload
from mapgen.sim.level1env import Level1Config, Level1Env
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.screen import load_sim_map
from tests.sim.test_level1env import _region_map, _tables

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


@pytest.mark.parametrize(
    ("rounds", "sees", "reloads"),
    [(0.3, True, True), (0.0, False, True), (15.0, False, True), (15.0, True, False), (16.0, False, False)],
)
def test_a_scripted_bot_reloads_a_dry_gun_and_a_low_one_with_no_enemy_in_sight(
    rounds: float, sees: bool, reloads: bool
) -> None:
    obs: Any = SimpleNamespace(
        ammo_estimate=jnp.asarray([rounds]),
        magazine_size=jnp.asarray([30]),
        reloading=jnp.asarray([False]),
        enemies=jnp.asarray([[False, sees]]),
    )
    assert scripted_reload(obs).tolist() == [reloads]
    obs.reloading = jnp.asarray([True])
    assert scripted_reload(obs).tolist() == [False]
    # Before the first tick no gun has a size or a count: that is not a dry gun.
    obs.reloading, obs.magazine_size, obs.ammo_estimate = jnp.asarray([False]), jnp.asarray([0]), jnp.asarray([0.0])
    assert scripted_reload(obs).tolist() == [False]


def test_a_stock_bot_with_nobody_in_sight_reloads_at_the_games_number_of_rounds() -> None:
    golden = json.loads((BSP.parents[1] / "engine_golden.json").read_text())
    last = next(r["expected"] for r in golden["static_reads"] if r["name"] == "stock_bot.reload.rounds")

    def reloads(rounds: int, size: int, sees: bool = False) -> bool:
        obs: Any = SimpleNamespace(
            ammo_estimate=jnp.asarray([float(rounds)]),
            magazine_size=jnp.asarray([size]),
            reloading=jnp.asarray([False]),
            enemies=jnp.asarray([[sees]]),
        )
        return bool(scripted_reload(obs, share=0.0)[0])

    assert reloads(last, 30)
    assert not reloads(last + 1, 30)
    assert not reloads(last, 30, sees=True)
    # A launcher with its one round is full.
    assert not reloads(1, 1)


# A stock bot with nobody in sight reloads before its gun is dry: the reload starts with at most this many rounds left.
LAST_ROUNDS = 2


def _rounds_from_empty(
    env: Any, seconds: float, commander: Any = None, share: float = LOW_MAGAZINE
) -> tuple[list[int], list[int]]:
    """Empty every gun and play `seconds`: the most rounds that each gun held at the end of a tick, and how many reloads
    each bot began, without those of a gun that it had shot down again to its last rounds or to `share` of its magazine,
    which it reloads with nobody in sight. Nobody can die."""
    batch = env.batch
    engagement = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxEngagement))
    own = batch.hook_state[engagement]
    for name in ("gun_clip", "gun_estimate"):
        own[name] = np.zeros_like(np.asarray(own[name]))
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    env.play(commander, seconds=TICK)
    most, busy = np.zeros(batch.alive.shape, np.int32), np.zeros(batch.alive.shape, bool)
    began = np.zeros(batch.alive.shape, np.int32)
    low = np.maximum(LAST_ROUNDS, share * np.asarray(batch.state["magazine_size"]))
    for _ in range(round(seconds / TICK)):
        batch.step()
        now = np.asarray(batch.hook_state[engagement]["gun_kind"]) != 0
        clip = np.asarray(batch.hook_state[engagement]["gun_clip"])
        began, busy = began + (now & ~busy & ((most == 0) | (clip > low))), now
        most = np.maximum(most, clip)
    return most[0].tolist(), began[0].tolist()


@pytest.mark.parametrize("stock", [False, True])
def test_every_dry_gun_of_a_level2_round_is_full_after_one_reload(stock: bool) -> None:
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=2, defenders=2, rounds=1, stock_defenders=stock)
    env = Level2Env(load_sim_map(BSP), config, 5)
    most, began = _rounds_from_empty(env, 7.0, scripted_commander(env.sim_map), 0.0 if stock else LOW_MAGAZINE)
    # The slowest gun here, with a magazine of 75, takes more than 4 s.
    # A bot in a fight may fire a round in the tick in which its reload ends. A second reload would then be a waste.
    size = np.asarray(env.batch.state["magazine_size"])[0]
    assert (np.asarray(most) >= size - 1).all()
    assert began == [1] * 4


@pytest.mark.parametrize("stock", [False, True])
def test_no_full_gun_reloads_at_the_start_of_a_round_or_after_a_respawn(stock: bool) -> None:
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=2, defenders=2, rounds=1, stock_defenders=stock)
    env = Level2Env(load_sim_map(BSP), config, 5)
    batch = env.batch
    engagement = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxEngagement))
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)

    def busy() -> list[bool]:
        return (np.asarray(batch.hook_state[engagement]["gun_kind"])[0] != 0).tolist()

    env.play(scripted_commander(env.sim_map), seconds=TICK)
    seen = [busy()]
    for _ in range(3):
        batch.step()
        seen.append(busy())
    assert not np.any(seen)
    # Everyone dies with an empty gun and comes back with a full one.
    batch.state["respawns"] = np.asarray(batch.state["respawns"]) + 1
    batch.state["ammo_estimate"] = np.zeros_like(np.asarray(batch.state["ammo_estimate"]))
    seen = []
    for _ in range(3):
        batch.step()
        seen.append(busy())
    assert not np.any(seen)


@pytest.mark.parametrize("heads", [False, True])
def test_the_benchmark_and_the_opponents_of_level1_reload_a_dry_gun(heads: bool) -> None:
    config = Level1Config(
        stage=LEVEL1[1].stage, learners=2, opponents_count=2, rounds=1, opponents="shooting", heads=heads
    )
    env = Level1Env(_region_map(), config, 5, explosive_tables=_tables())
    most, _ = _rounds_from_empty(env, 5.0)
    assert min(most) > 0
