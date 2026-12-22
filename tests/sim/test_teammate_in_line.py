"""No bot fires while a teammate stands in its line of fire (levels 1 and 2)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import puppet_level0
from mapgen.sim import jaxbatch
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from tests.sim import parity_cases_mates
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE, SHOTGUN = "weapon_m14", "weapon_m590"
ENEMY = 600.0


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_the_rear_bot_holds_its_fire_until_its_teammate_steps_aside(level: str) -> None:
    held, free = parity_cases_mates.teammate_in_line(level)
    assert not held
    assert free


def _holds(weapon: str, mate: tuple[float, float, float], **more: Any) -> bool:
    """Whether a bot at the origin with `weapon`, which aims at an enemy `ENEMY` units along +x, holds its fire with a
    teammate at `mate`. `more`: `stock` for a bot of the game, `yaw` of the view (degrees), `open_line` to the teammate
    and `to_enemy`, and `own` for a bot that pulls its own trigger."""
    engagement = JaxEngagement(
        ["rifle"] * 3,
        guns=[GUNS[weapon]] * 3,
        bullet_weapons=[weapon] * 3,
        aim_punch=[bool(more.get("stock"))] * 3,
    )
    agents = [AgentSpec(ATTACK, ((4,),)), AgentSpec(ATTACK, ((4,),)), AgentSpec(DEFEND, ((8,),))]
    batch = JaxBatch(corridor_map(), agents, seed=2, rounds=1, time_limit=30.0, hooks=(engagement,))
    places = jnp.asarray([(0.0, 0.0, 0.0), mate, (ENEMY, 0.0, 0.0)], jnp.float32)
    core = {
        "positions": places,
        "alive": jnp.ones(3, jnp.bool_),
        "eye_offset": jnp.zeros((3, 3), jnp.float32).at[:, 2].set(64.0),
        "view": jnp.full((3, 2), jnp.nan, jnp.float32).at[0].set(jnp.asarray([more.get("yaw", 0.0), 0.0])),
        "own_trigger": jnp.asarray([more.get("own", True), False, False]),
    }
    lines = ~jnp.eye(3, dtype=jnp.bool_)
    lines = lines.at[0, 1].set(more.get("open_line", True)).at[0, 2].set(more.get("to_enemy", True))
    own = {"gun_kit": jnp.arange(3)}
    held = jax.jit(engagement._mate_in_line, static_argnums=0)(batch, core, own, jnp.asarray([2, 2, 0]), lines)
    return bool(np.asarray(held)[0])


@pytest.mark.parametrize("own", [True, False], ids=["own_trigger", "scripted"])
@pytest.mark.parametrize(
    ("weapon", "beside", "held"),
    [(RIFLE, 0.0, True), (RIFLE, 31.0, True), (RIFLE, 33.0, False), (SHOTGUN, 63.0, True), (SHOTGUN, 65.0, False)],
)
def test_our_bots_hold_for_a_teammate_inside_the_radius_of_the_plugin(
    weapon: str, beside: float, held: bool, own: bool
) -> None:
    assert _holds(weapon, (300.0, beside, 0.0), own=own) is held


@pytest.mark.parametrize(("beside", "held"), [(0.0, True), (15.0, True), (17.0, False)])
def test_a_bot_of_the_game_holds_only_for_a_teammate_on_the_thin_line(beside: float, held: bool) -> None:
    assert _holds(RIFLE, (300.0, beside, 0.0), own=False, stock=True) is held


def test_a_teammate_off_the_way_of_the_round_does_not_hold_the_fire() -> None:
    assert not _holds(RIFLE, (ENEMY + 100.0, 0.0, 0.0))  # behind the enemy
    assert not _holds(RIFLE, (-100.0, 0.0, 0.0))  # behind the shooter
    assert not _holds(RIFLE, (300.0, 0.0, 200.0))  # a floor above
    assert not _holds(RIFLE, (300.0, 0.0, 0.0), open_line=False)  # behind a wall
    assert not _holds(RIFLE, (300.0, 0.0, 0.0), to_enemy=False)  # no enemy to aim at
    assert not _holds(RIFLE, (300.0, 0.0, 0.0), yaw=90.0)  # looks elsewhere


def test_a_teammate_on_the_way_of_a_round_that_leaves_beside_the_target_holds_the_fire() -> None:
    beside = 300.0 * float(np.tan(np.radians(8.0)))
    assert _holds(RIFLE, (300.0, beside, 0.0), yaw=8.0)
    assert not _holds(RIFLE, (300.0, -beside, 0.0), yaw=8.0)


def test_the_radii_are_those_of_the_plugin() -> None:
    assert puppet_level0.LINE_OF_FIRE_RADIUS == jaxbatch.HOLD_RADIUS
    assert puppet_level0.SHOTGUN_LINE_OF_FIRE_RADIUS == jaxbatch.HOLD_RADIUS_SHOTGUN


def test_a_teammate_behind_does_not_hold_the_fire_of_a_bot_that_looks_away_from_its_target() -> None:
    assert not _holds(RIFLE, (-300.0, 0.0, 0.0), own=False, yaw=180.0)
