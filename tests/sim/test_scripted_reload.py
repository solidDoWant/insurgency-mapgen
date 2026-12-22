"""The scripted bots of levels 1 and 2 order their own reloads: no gun there reloads by itself."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxmotor import scripted_reload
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
        ammo_estimate=jnp.asarray([rounds]), magazine_size=jnp.asarray([30]), enemies=jnp.asarray([[False, sees]])
    )
    assert scripted_reload(obs).tolist() == [reloads]


def _empty_every_gun(batch: Any) -> int:
    """Empty every gun, and give the place of the engagement among the hooks."""
    engagement = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxEngagement))
    own = batch.hook_state[engagement]
    for name in ("gun_clip", "gun_estimate"):
        own[name] = np.zeros_like(np.asarray(own[name]))
    return engagement


def _most_rounds(batch: Any, engagement: int, seconds: float) -> Any:
    """The most rounds that each agent's gun holds at the end of a tick in the next `seconds`."""
    most = np.zeros(batch.alive.shape, np.int32)
    for _ in range(round(seconds / TICK)):
        batch.step()
        most = np.maximum(most, np.asarray(batch.hook_state[engagement]["gun_clip"]))
    return most[0]


@pytest.mark.parametrize("stock", [False, True])
def test_every_dry_gun_of_a_level2_round_is_full_after_its_reload(stock: bool) -> None:
    config = Level2Config(stage=LEVEL2_STAGES[1], attackers=2, defenders=2, rounds=1, stock_defenders=stock)
    env = Level2Env(load_sim_map(BSP), config, 5)
    engagement = _empty_every_gun(env.batch)
    env.play(scripted_commander(env.sim_map), seconds=0.5)
    most = _most_rounds(env.batch, engagement, 12.0)
    assert most.tolist() == np.asarray(env.batch.state["magazine_size"])[0].tolist()


@pytest.mark.parametrize("heads", [False, True])
def test_the_benchmark_and_the_opponents_of_level1_reload_a_dry_gun(heads: bool) -> None:
    config = Level1Config(
        stage=LEVEL1[1].stage, learners=2, opponents_count=2, rounds=1, opponents="shooting", heads=heads
    )
    env = Level1Env(_region_map(), config, 5, explosive_tables=_tables())
    engagement = _empty_every_gun(env.batch)
    env.play(None, seconds=0.5)
    # A bot in a fight fires in the tick in which its reload ends, so the count need not reach a full magazine.
    assert (_most_rounds(env.batch, engagement, 8.0) > 0).all()
