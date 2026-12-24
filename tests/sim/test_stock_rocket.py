"""A bot of the server fires its rocket and throws its smoke in a round of level 2: each leaves the hand, flies and goes
off."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, jaxstock
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import GONE_OFF, LAUNCHER, PENDING, SMOKE, ExplosiveFeatures
from mapgen.sim.jaxbatch import clear_loop_cache
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.launchers import load_table
from mapgen.sim.level0tables import map_world
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from tests.sim.jax_support import ATTACK, DEFEND
from tests.sim.support import with_rays_like_nav

# The two attackers stand this far from the bot, beyond the distance from which it fires a rocket.
FAR = 1500.0
ATTACKERS, BOT = slice(0, 2), 2


def _field() -> SimMap:
    """Two areas side by side in sight of each other: the bot in the middle of one, the attackers in the other."""

    def area(number: int, x: float) -> SimArea:
        low, high = x - FAR / 2, x + FAR / 2
        corners = ((low, -600.0, 0.0), (high, -600.0, 0.0), (high, 600.0, 0.0), (low, 600.0, 0.0))
        return SimArea(number, (x, 0.0, 0.0), 0, corners, None)

    stage = SimStage(
        0,
        SimObjective("capture_zone", (0.0, 0.0, 0.0), (1,)),
        SimZone("a", ATTACK, ((FAR, 0.0, 0.0),), (2,)),
        SimZone("d", DEFEND, ((0.0, 0.0, 0.0),), (1,)),
    )
    edges = tuple(SimEdge(a, b, FAR, FAR / 220.0, "walk") for a, b in ((1, 2), (2, 1)))
    sees = visibility_matrix([1, 2], {1: [2], 2: [1]})
    return with_rays_like_nav(SimMap("rocket_field", ATTACK, (area(1, 0.0), area(2, FAR)), edges, sees, (stage,)))


class _Shot(NamedTuple):
    """What a round shows of the bot's rocket."""

    left: list[int]  # the rockets the bot holds after each step
    fired: int | None  # the step in which it has one less
    went_off: int | None  # the step in which the blast reaches the attackers
    state: list[int]  # the states of the rocket's command in the steps after the shot
    point: np.ndarray[Any, Any]  # where it went off


def _play(*, at_home: bool = False) -> _Shot:
    """One round of at most 6 s. The attackers have no orders and no rocket. Nobody dies. They stand where they spawned,
    which counts as their spawn zone for the bot only with `at_home`."""
    base = LEVEL2_STAGES[1]
    stage = replace(base, features=replace(base.features, explosives=ExplosiveFeatures(launcher=True)))
    config = Level2Config(
        stage=stage,
        attackers=2,
        defenders=1,
        rounds=1,
        stock_defenders=True,
        kit=(("launcher", 1),),
        time_limit=60.0,
    )
    sim = _field()
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    env = Level2Env(sim, config, 5, explosive_tables=tables)
    batch = env.batch
    hook = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
    count = np.array(batch.hook_state[hook]["count"])
    count[0, ATTACKERS] = 0
    batch.hook_state[hook]["count"] = count
    if not at_home:
        zone, side = env.policies._home
        env.policies._home = (jnp.zeros_like(zone), side)
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1e6)
    # Everyone has been in the game for long: the bot counts an enemy only after its first seconds.
    since = f"state.{env.defend_team}.{jaxstock.StockState._fields.index('alive_since')}"
    own = next(i for i, state in enumerate(batch.hook_state) if since in state)
    assert np.asarray(batch.hook_state[own][since]).shape == (1, 3)
    batch.hook_state[own][since] = np.full((1, 3), -2.0 * jaxstock.ROCKET_GRACE, np.float32)
    left: list[int] = []
    states: list[int] = []
    fired = went_off = None
    point = np.full(3, np.nan)
    for step in range(60):
        # Their spawn protects nobody.
        batch.state["protected"] = np.zeros_like(np.asarray(batch.state["protected"]))
        env.tick()
        now = batch.hook_state[hook]
        left.append(int(np.asarray(now["count"])[0, BOT, LAUNCHER]))
        if fired is None and left[-1] == 0:
            fired = step
        if fired is None:
            continue
        slot = np.flatnonzero(np.asarray(now["command_kind"])[0] == LAUNCHER)
        states += [int(s) for s in np.asarray(now["command_state"])[0, slot]]
        if (np.asarray(batch.state["blast_hit_tick"])[0, ATTACKERS] >= 0).all():
            went_off, point = step, np.asarray(now["launch_point"])[0, slot[0]]
            # It was aimed at the middle of the two, as near as they stood when the bot chose the point.
            aim, stood = np.asarray(now["command_at"])[0, slot[0]], np.asarray(batch.state["positions"])[0, ATTACKERS]
            np.testing.assert_allclose(aim[:2], (stood.min(axis=0) + stood.max(axis=0))[:2] / 2.0, atol=80.0)
            break
    return _Shot(left, fired, went_off, states, point)


def _check(shot: _Shot) -> None:
    assert shot.fired is not None, "the rocket never left the launcher"
    # One rocket is gone, once, and only after the bot had its launcher up.
    assert shot.left == [1] * shot.fired + [0] * (len(shot.left) - shot.fired)
    assert (shot.fired + 1) * TICK >= jaxstock._rocket_times()[0]
    assert shot.went_off is not None, "the rocket never went off beside the attackers"
    # It is in the air as long as a rocket needs at its top speed, and it goes off once.
    values = load_table()["weapon_rpg7"]
    speed = values["projectile"]["rockettopspeed"]["value"]
    radius = values["blast"]["detonatedamageradius"]["value"]
    away = float(np.linalg.norm(shot.point - np.array([FAR, 0.0, 0.0])))
    assert away < radius
    assert (shot.went_off - shot.fired + 1) * TICK >= (FAR - away) / speed
    assert shot.state == [PENDING] * (len(shot.state) - 1) + [GONE_OFF]
    assert len(shot.state) > 1


def test_a_bot_of_the_server_fires_its_rocket_in_a_round_and_it_goes_off_at_the_group() -> None:
    _check(_play())


def test_a_bot_fires_no_rocket_at_a_group_in_its_own_spawn_zone() -> None:
    # The compiled step holds the zones, so this round gets one of its own.
    clear_loop_cache()
    try:
        assert _play(at_home=True).fired is None
    finally:
        clear_loop_cache()


def test_the_check_sees_a_rocket_that_never_leaves(monkeypatch: pytest.MonkeyPatch) -> None:
    # The planted fault: the explosives overlook the bot's request. The compiled steps of the sound code are forgotten.
    monkeypatch.setattr(JaxExplosives, "_take_requests", lambda self, core, own, tick: own)
    clear_loop_cache()
    try:
        shot = _play()
    finally:
        clear_loop_cache()
    assert shot.left == [1] * 60
    with pytest.raises(AssertionError, match="never left"):
        _check(shot)


def _boxes(*boxes: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]) -> CollisionMesh:
    """The mesh of these boxes, each from and to along x, y and z."""
    corners = np.array([(a, b, c) for x, y, z in boxes for a in x for b in y for c in z])
    sides = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    one = np.array([f for a, b, c, d in sides for f in ((a, b, c), (a, c, d))])
    return CollisionMesh(corners, np.concatenate([one + 8 * k for k in range(len(boxes))]))


def test_on_a_whole_map_a_bot_throws_its_smoke_around_the_point() -> None:
    """The tables of a whole map hold throws at the areas of the objectives alone, and the smoke goes beside them."""

    def area(number: int, low: float, high: float) -> SimArea:
        corners = ((low, -600.0, 0.0), (high, -600.0, 0.0), (high, 600.0, 0.0), (low, 600.0, 0.0))
        return SimArea(number, ((low + high) / 2, 0.0, 0.0), 0, corners, None)

    point = SimObjective("capture_zone", (0.0, 0.0, 0.0), (1,))
    zones = (SimZone("a", ATTACK, ((2500.0, 0.0, 0.0),), (3,)), SimZone("d", DEFEND, ((0.0, 0.0, 0.0),), (1,)))
    ways = ((1, 2, 600.0), (2, 3, 1900.0))
    edges = tuple(SimEdge(*pair, d, d / 220.0, "walk") for a, b, d in ways for pair in ((a, b), (b, a)))
    areas = (area(1, -400.0, 400.0), area(2, 400.0, 800.0), area(3, 800.0, 4200.0))
    sees = visibility_matrix([1, 2, 3], {1: [], 2: [], 3: []})
    sim = with_rays_like_nav(SimMap("smoke_field", ATTACK, areas, edges, sees, (SimStage(0, point, *zones),)))
    # A wall keeps the attackers out of sight.
    across = (-700.0, 700.0)
    mesh = _boxes(((-600.0, 4400.0), across, (-16.0, 0.0)), ((1500.0, 1532.0), across, (0.0, 400.0)))
    base = LEVEL2_STAGES[1]
    features = replace(base.features, explosives=ExplosiveFeatures(smoke=True, fuse_timing=True))
    config = Level2Config(
        stage=replace(base, features=features),
        attackers=2,
        defenders=1,
        rounds=1,
        stock_defenders=True,
        kit=(("smoke", 1),),
        time_limit=60.0,
    )
    tables = explosives.build_tables(sim, mesh, targets=np.array([0]))
    env = Level2Env(map_world(sim, mesh), config, 5, explosive_tables=tables)
    batch = env.batch
    hook = next(i for i, h in enumerate(batch.hooks) if isinstance(h, JaxExplosives))
    count = np.array(batch.hook_state[hook]["count"])
    count[0, ATTACKERS] = 0
    batch.hook_state[hook]["count"] = count
    for _ in range(110):
        batch.state["counterattack"] = np.ones_like(np.asarray(batch.state["counterattack"]))
        env.tick()
        until = np.asarray(batch.state["smoke_until"])[0]
        if (until > 0).any():
            break
    assert (until > 0).any(), "no smoke went off"
    assert int(np.asarray(batch.hook_state[hook]["count"])[0, BOT, SMOKE]) == 0
    x, y, z = np.asarray(batch.state["smoke_center"])[0, int(until.argmax())]
    # In the area beside the point, or within the radius of a place in it, on the floor.
    beside = jaxstock.AROUND_RADIUS + jaxstock.TOSS_NEAR
    assert 400.0 - beside < x < 800.0 + beside
    assert abs(y) < 600.0 + beside
    assert 0.0 < z < 40.0
