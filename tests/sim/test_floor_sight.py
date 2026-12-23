"""A dropped item and a fire are seen by the exact line from the eye: a wall between two places of areas that see each
other hides them, and nothing else does."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.firesight import FLAME_HEIGHT
from mapgen.sim.hullfield import build_field
from mapgen.sim.jaxbatch import JaxBatch, eyes_of
from mapgen.sim.jaxdrops import FREE, ITEM
from mapgen.sim.level1env import LEARNER_TEAM, Level1Env
from mapgen.sim.sightfield import grid_of
from tests.sim.items_by_hand import Compiled, compiled_sees, sees_points
from tests.sim.level1_mind import put
from tests.sim.test_fire_sight import _env, _ignite, _radius, _seen_fire
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_level1env import _config, _region_map, _tables

WAIST = 40.0
TALL = FLAME_HEIGHT + 8.0
HALF = 120.0  # units from the middle of the wall to its end
BESIDE = 260.0  # units to the side of the line, past the end of the wall


def _world(env: Level1Env, spot: Any, wall: float | None, height: float = WAIST) -> None:
    """The world is a flat floor at `spot`, with a wall across the +x line, `wall` units from it."""
    x, y, z = (float(v) for v in spot)
    boxes: list[tuple[float, ...]] = [(x - 700.0, y - 500.0, z - 20.0, x + 700.0, y + 500.0, z)]
    if wall is not None:
        boxes.append((x + wall, y - HALF, z, x + wall + 16.0, y + HALF, z + height))
    around = np.array([x - 600.0, y - 400.0, x + 600.0, y + 400.0])
    env.batch._sight_grid = grid_of(build_field(_box_mesh(boxes), around, (z - 100.0, z + 256.0)))
    env.batch._floor_lines = None
    env.__dict__.pop("_sense_tables", None)


def _look(env: Level1Env, yaw: float) -> None:
    own = env.batch.hook_state[0]
    view = np.array(own["perceived.view_yaw"])
    view[:, 0] = np.radians(yaw)
    own["perceived.view_yaw"] = view
    # The motor's own view, from which the next step takes the yaw.
    if "view" in env.batch.state:
        driven = np.asarray(env.batch.state["view"]).copy()
        driven[:, 0] = (yaw, 0.0)
        env.batch.state["view"] = jnp.asarray(driven)


def _origin(env: Level1Env) -> np.ndarray[Any, Any]:
    """The place of bot 0, the same in each round. It looks along +x."""
    _look(env, 0.0)
    positions = np.asarray(env.batch.state["positions"]).copy()
    positions[:, 0] = positions[0, 0]
    env.batch.state["positions"] = jnp.asarray(positions)
    return positions[0, 0]


def _ahead(origin: Any, x: float, y: float = 0.0) -> np.ndarray[Any, Any]:
    return np.asarray(origin + np.asarray([x, y, 0.0], np.float32), np.float32)


def _sees_item(env: Level1Env, at: np.ndarray[Any, Any], lies: bool = True) -> bool:
    points, area = np.broadcast_to(at, (2, 1, 3)), np.zeros((2, 1), np.int32)
    seen = sees_points(env, np.array([0]), points, area, np.full((2, 1), lies))
    assert seen.shape == (2, 1, 1)
    if lies:
        # The compiled rule of the item memory says the same.
        assert np.array_equal(seen, compiled_sees(env, points, area)[:, [0]])
    assert seen.all() == seen.any()
    return bool(seen.all())


def test_an_item_behind_a_waist_high_wall_is_seen_from_beside_it_only() -> None:
    # Every pair of areas of this map sees each other.
    env = _env(fog=False)
    origin = _origin(env)
    _world(env, origin, 250.0)
    assert not _sees_item(env, _ahead(origin, 300.0))
    assert _sees_item(env, _ahead(origin, 300.0, BESIDE))
    assert _sees_item(env, _ahead(origin, 200.0)), "an item in front of the wall"
    assert _sees_item(env, _ahead(origin, 249.0)), "an item that leans on the near side of the wall"
    assert not _sees_item(env, _ahead(origin, 200.0), lies=False)


def _looks_at_fire(env: Level1Env) -> bool:
    """Whether bot 0 sees the fire now. The observation also holds a fire it saw before."""
    put(env, f"fire.{LEARNER_TEAM}.tag", -1)
    seen = np.asarray(env._fire_reading(LEARNER_TEAM)["flame_seen_known"])[:, 0]
    return bool(seen.any(axis=-1).all())


def test_an_item_and_a_fire_behind_the_back_are_seen_after_the_turn() -> None:
    env = _env(fog=False)
    origin = _origin(env)
    _world(env, origin, None)
    item = _ahead(origin, 300.0)
    _ignite(env, np.broadcast_to(item, (2, 3)))
    _look(env, 180.0)
    assert not _sees_item(env, item)
    assert not _looks_at_fire(env)
    _look(env, 0.0)
    assert _sees_item(env, item)
    assert _looks_at_fire(env)


def test_an_item_in_the_open_is_seen_though_the_areas_do_not_see_each_other() -> None:
    env = _env(fog=False, hidden=True)
    origin = _origin(env)
    _world(env, origin, None)
    assert _sees_item(env, _ahead(origin, 300.0))


@pytest.mark.parametrize(
    ("height", "side", "seen"),
    [(WAIST, 0.0, True), (TALL, 0.0, False), (TALL, BESIDE, True)],
)
def test_a_fire_shows_over_a_low_wall_and_not_behind_a_high_one(height: float, side: float, seen: bool) -> None:
    env = _env(fog=False)
    origin = _origin(env)
    wall = 120.0
    # The nearest flame point is just behind the wall.
    fire = _ahead(origin, wall + 24.0 + _radius(env), side)
    # No line to a flame point passes the end of the wall: seen from the eye, the fire is narrower than the wall.
    assert _radius(env) / float(np.sqrt((fire[0] - origin[0]) ** 2 - _radius(env) ** 2)) < HALF / (wall + 16.0)
    _world(env, origin, wall, height)
    _ignite(env, np.broadcast_to(fire, (2, 3)))
    _look(env, float(np.degrees(np.arctan2(side, fire[0] - origin[0]))))
    assert _seen_fire(env) is seen


def test_a_fire_is_seen_by_one_flame_point_past_the_end_of_a_wall() -> None:
    env = _env(fog=False, hidden=True)
    origin = _origin(env)
    _world(env, origin, 120.0, 200.0)
    # The wall ends `HALF` units beside the line. The line to the centre meets the wall and that to the edge passes it.
    _ignite(env, np.broadcast_to(_ahead(origin, 240.0, 200.0 - _radius(env) / 2), (2, 3)))
    assert _seen_fire(env)


def test_a_bot_learns_of_a_dropped_gun_only_when_no_wall_is_between() -> None:
    def known(wall: float | None) -> bool:
        # In the dark a bot also misses things by chance.
        config = _config(1, live_grenades=True, contract=True, low_light=None)
        stage = replace(config.stage, features=replace(config.stage.features, drops=True))
        env = Level1Env(_region_map(), replace(config, stage=stage), 3, explosive_tables=_tables())
        env.step(None)
        origin = _origin(env)
        enemy = int(np.flatnonzero(env.batch.team != env.batch.team[0])[0])
        positions = np.asarray(env.batch.state["positions"]).copy()
        # Everybody else is far behind its back.
        positions[:, 1:] = _ahead(origin, -5000.0)
        positions[:, enemy] = _ahead(origin, 300.0)
        env.batch.state["positions"] = jnp.asarray(positions)
        alive = np.asarray(env.batch.state["alive"]).copy()
        alive[:, enemy] = False
        env.batch.state["alive"] = jnp.asarray(alive)
        _world(env, origin, wall)
        start = env.tick_start()
        assert start.items is not None
        env.batch.step()
        env._feed_items(start.items)
        assert (np.asarray(env._world_items()[ITEM + "kind"]) != FREE).any(), "the enemy dropped nothing"
        places = np.asarray(env.batch.state["positions"])[:, env._players]
        seen = Compiled(env=env).rows(places, env.time)["item_known"]
        assert seen[:, 0].any(axis=-1).all() == seen[:, 0].any()
        at = [slot.position for row in Compiled(env=env).slots for slot in row[0]]
        assert all(origin[0] + 180.0 < p[0] < origin[0] + 400.0 for p in at), f"an item before the wall: {at}"
        return bool(seen[:, 0].any())

    assert known(None)
    # The gun lies at the place where the motor has the enemy, about 240 units ahead.
    assert not known(150.0)


@pytest.mark.parametrize("known", [(), ("crouched",), ("crouched", "prone"), ("crouched", "prone", "eye_offset")])
def test_the_compiled_eyes_are_those_of_the_rule_to_the_last_bit(known: tuple[str, ...]) -> None:
    rng = np.random.default_rng(7)
    shape = (16, 16)
    places = rng.uniform(-9000.0, 9000.0, (*shape, 3)).astype(np.float32)
    lean = rng.uniform(-70.0, 70.0, (*shape, 3)).astype(np.float32)
    state = {"positions": places, "eye_z": places[..., 2] + np.float32(0.3), "alive": np.ones(shape, bool)}
    more = {"crouched": rng.random(shape) < 0.5, "prone": rng.random(shape) < 0.3, "eye_offset": lean}
    state |= {name: more[name] for name in known}
    plain = np.asarray(jax.vmap(eyes_of)({name: jnp.asarray(value) for name, value in state.items()}))
    # What the eyes do not read must not reach the compiled function.
    batch: Any = SimpleNamespace(state={**state, "health": np.ones(shape, np.float32)})
    batch.eyes_held = lambda: JaxBatch.eyes_held(batch)
    eyes = JaxBatch.eyes(batch)
    assert eyes.dtype == plain.dtype == np.float32
    assert eyes.tobytes() == plain.tobytes()
