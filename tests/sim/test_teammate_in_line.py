"""No bot fires while a teammate stands in its line of fire (levels 1 and 2)."""

from __future__ import annotations

import json
from pathlib import Path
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
from mapgen.sim.jaxguns import BODY_RADIUS
from mapgen.sim.policy import Contact
from tests.sim import parity_cases_mates
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE, SHOTGUN = "weapon_m14", "weapon_m590"
ENEMY = 600.0


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_the_rear_bot_holds_its_fire_until_its_teammate_steps_aside(level: str) -> None:
    held, free = parity_cases_mates.teammate_in_line(level)
    assert not held
    assert free


def _scene(weapon: str, mate: tuple[float, float, float], **more: Any) -> tuple[Any, Any, dict[str, Any], Any, Any]:
    """The engagement, the batch and the core state of the scene of `_holds`, the guns, and the open lines."""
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
    return engagement, batch, core, own, lines


def _holds(weapon: str, mate: tuple[float, float, float], **more: Any) -> bool:
    """Whether a bot at the origin with `weapon`, which aims at an enemy `ENEMY` units along +x, holds its fire with a
    teammate at `mate`. `more`: `stock` for a bot of the game, `yaw` of the view (degrees), `open_line` to the teammate
    and `to_enemy`, and `own` for a bot that pulls its own trigger."""
    engagement, batch, core, own, lines = _scene(weapon, mate, **more)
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
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))
    line = next(row["expected"] for row in golden["static_reads"] if row["name"] == "stock_bot.line_of_fire")
    # The trace has no width, so it meets a body up to half the width of the body from its middle.
    assert held == (line["stops_at_teammates"] and beside < line["width"] / 2 + BODY_RADIUS)
    assert _holds(RIFLE, (300.0, beside, 0.0), own=False, stock=True) is held
    # The enemy that it aims at stands on the line too, and does not hold the fire.
    assert line["passes_enemies"]
    assert not _holds(RIFLE, (300.0, 200.0, 0.0), own=False, stock=True)


@pytest.mark.parametrize(("beside", "fires"), [(0.0, False), (100.0, True)])
def test_a_scripted_bot_holds_its_fire_in_a_world_without_learners_and_walls(beside: float, fires: bool) -> None:
    engagement, batch, core, own, lines = _scene(RIFLE, (300.0, beside, 0.0))
    del core["own_trigger"]
    core |= {name: jnp.zeros(3, jnp.bool_) for name in ("climbing", "fire_hold")}
    core |= {"under_water": jnp.zeros(3, jnp.float32), "motor_driven": jnp.ones(3, jnp.bool_)}
    assert not batch.reads_walls
    ready = jnp.zeros((3, 3), jnp.bool_).at[0, 2].set(True)
    squared = jnp.sum((core["positions"][:, None] - core["positions"][None]) ** 2, axis=-1)
    has, nearest, _ = engagement._triggers(batch, core, own, ready, lines=lines, squared=squared)
    assert int(nearest[0]) == 2
    assert bool(has[0]) is fires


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


@pytest.mark.parametrize("weapon", [RIFLE, SHOTGUN])
def test_our_bots_hold_exactly_where_the_plugin_does(weapon: str) -> None:
    draw = np.random.default_rng(4)
    count = 200
    # Teammates around the first 700 units of the line, some beyond the enemy, none inside the shooter.
    mates = draw.uniform((40.0, -100.0, -90.0), (700.0, 100.0, 90.0), (count, 3))
    engagement, batch, core, own, lines = _scene(weapon, (0.0, 0.0, 0.0))
    places = jnp.asarray(core["positions"])

    def held(mate: Any) -> Any:
        return engagement._mate_in_line(
            batch, {**core, "positions": places.at[1].set(mate)}, own, jnp.asarray([2, 2, 0]), lines
        )[0]

    ours = np.asarray(jax.jit(jax.vmap(held))(jnp.asarray(mates, jnp.float32)))
    eye, target = (0.0, 0.0, 64.0), (ENEMY, 0.0, 64.0)
    radius = puppet_level0.line_of_fire_radius(GUNS[weapon].pellets)
    plugins = [
        puppet_level0.line_of_fire_blocker(eye, target, [Contact(1, (x, y, z))], radius, {1: (x, y, z + 64.0)})
        is not None
        for x, y, z in mates.tolist()
    ]
    assert 20 < sum(plugins) < 180
    assert ours.tolist() == plugins


def test_the_radii_are_those_of_the_plugin() -> None:
    assert puppet_level0.LINE_OF_FIRE_RADIUS == jaxbatch.HOLD_RADIUS
    assert puppet_level0.SHOTGUN_LINE_OF_FIRE_RADIUS == jaxbatch.HOLD_RADIUS_SHOTGUN


def test_a_teammate_behind_does_not_hold_the_fire_of_a_bot_that_looks_away_from_its_target() -> None:
    assert not _holds(RIFLE, (-300.0, 0.0, 0.0), own=False, yaw=180.0)
