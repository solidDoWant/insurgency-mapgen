"""Fire and sight in the level-1 simulator: burning or backlit players are seen, flames block a line, a fire is
seen over its whole burn radius, and a player in a fire dies in about 2.5 seconds."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.explosive_use import FIRE
from mapgen.sim.fog import FogController
from mapgen.sim.level1env import Level1Config, Level1Env
from tests.sim.test_fire_rows import _light, _stage
from tests.sim.test_level1env import _region_map, _tables
from tests.sim.test_live_grenades import _own, _throw

GOLDEN_FILE = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"

# The fog end is 4000 units: at 3990 a target is seen with a chance of 0.0026, so the baseline misses at the
# seeded draw of the tick, and a silhouette is still seen.
FOG = FogController("master", start=100.0, end=4000.0, max_density=1.0)
FAR = 3990.0


def _env(*, fog: bool = True, hidden: bool = False, kit: bool = True) -> Level1Env:
    config = Level1Config(
        stage=_stage(True),
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=30.0,
        fire_rows=True,
        scripted_fire=False,
        kit=(("frag", 1), ("fire", 1)),
    )
    sim = _region_map()
    count = len(sim.areas)
    table = np.packbits(np.full((count, count), not hidden, bool), axis=1)
    sim = replace(sim, ray_visibility=table, fog_controllers=(FOG,) if fog else ())
    env = Level1Env(sim, config, 3, explosive_tables=_tables())
    for _ in range(8):
        env.step(None)
    return env


def _place(env: Level1Env, gap: float) -> np.ndarray[Any, Any]:
    """Put learner 1 `gap` units along x from learner 0, who looks there, on one floor; returns the floor point of
    learner 0."""
    state = env.batch.state
    state["alive"] = jnp.ones_like(state["alive"])
    state["round_over"] = jnp.zeros_like(state["round_over"])
    positions = np.asarray(state["positions"]).copy()
    positions[:, 1] = positions[:, 0] + np.asarray([gap, 0.0, 0.0], np.float32)
    state["positions"] = jnp.asarray(positions)
    eye_z = np.asarray(state["eye_z"]).copy()
    eye_z[:, 1] = positions[:, 1, 2]
    state["eye_z"] = jnp.asarray(eye_z)
    state["view"] = jnp.asarray(state["view"]).at[:, 0].set(0.0)
    return positions[:, 0]


def _ignite(env: Level1Env, at: np.ndarray[Any, Any]) -> None:
    """A fire that went off at the first tick, centred on `at` (R x 3), in the first command slot."""
    state = env.batch.state
    centre = np.asarray(state["fire_center"]).copy()
    centre[:, 0, 0] = at
    start = np.full(np.asarray(state["fire_start"]).shape, -1, np.int32)
    start[:, 0, 0] = 0
    state["fire_center"], state["fire_start"] = jnp.asarray(centre), jnp.asarray(start)
    state["fire_kind"] = jnp.full_like(state["fire_kind"], FIRE)


def _radius(env: Level1Env) -> float:
    """The radius a fire starts with, which it keeps within a few ticks."""
    assert env.batch.fire_sight is not None
    return float(np.asarray(env.batch.fire_sight[2])[FIRE])


def _sees(env: Level1Env) -> bool:
    """Whether learner 0 sees its teammate, learner 1, in both rounds."""
    seen = np.asarray(env.mate_sight(env.batch.state, env.batch.tick))[:, 0, 1]
    assert seen.all() or not seen.any()
    return bool(seen.all())


def test_a_far_player_is_not_seen_through_the_fog() -> None:
    env = _env()
    _place(env, FAR)
    assert not _sees(env)


def test_a_burning_player_is_seen_at_any_range_inside_the_view_distance() -> None:
    env = _env()
    _place(env, FAR)
    flames = np.asarray(env.batch.state["flame_until"]).copy()
    flames[:, 1, 0] = int(env.batch.tick) + 30
    env.batch.state["flame_until"] = jnp.asarray(flames)
    assert _sees(env)


def test_a_burning_player_beyond_the_view_distance_is_not_seen() -> None:
    env = _env()
    _place(env, 4010.0)
    flames = np.asarray(env.batch.state["flame_until"]).copy()
    flames[:, 1, 0] = int(env.batch.tick) + 30
    env.batch.state["flame_until"] = jnp.asarray(flames)
    assert not _sees(env)


def test_a_player_with_a_fire_behind_them_on_the_line_is_seen() -> None:
    env = _env()
    origin = _place(env, FAR)
    _ignite(env, origin + np.asarray([FAR + 0.5 * _radius(env), 0.0, 0.0], np.float32))
    assert _sees(env)


def test_a_fire_beside_the_line_or_in_front_of_the_target_does_not_light_them() -> None:
    env = _env()
    origin = _place(env, FAR)
    beside = origin + np.asarray([FAR + 10.0, 2.0 * _radius(env), 0.0], np.float32)
    _ignite(env, beside)
    assert not _sees(env)
    _ignite(env, origin + np.asarray([-1000.0, 0.0, 0.0], np.float32))
    assert not _sees(env), "a fire behind the viewer lights nobody"


def test_a_player_standing_in_a_fire_is_seen() -> None:
    env = _env()
    origin = _place(env, FAR)
    _ignite(env, origin + np.asarray([FAR - 0.5 * _radius(env), 0.0, 0.0], np.float32))
    assert _sees(env)


def test_flames_between_viewer_and_target_block_the_line() -> None:
    env = _env(fog=False)
    origin = _place(env, 1000.0)
    assert _sees(env)
    _ignite(env, origin + np.asarray([500.0, 0.0, 0.0], np.float32))
    assert not _sees(env)
    _ignite(env, origin + np.asarray([500.0, 2.0 * _radius(env), 0.0], np.float32))
    assert _sees(env), "flames to one side do not block"


def test_flames_block_with_the_height_of_one_player() -> None:
    env = _env(fog=False)
    origin = _place(env, 1000.0)
    _ignite(env, origin + np.asarray([500.0, 0.0, 0.0], np.float32))
    above = np.asarray(env.batch.state["fire_center"]).copy()
    above[:, 0, 0, 2] -= 200.0  # a fire on a floor well below the eyes
    env.batch.state["fire_center"] = jnp.asarray(above)
    assert _sees(env)


def test_flames_do_not_hide_a_player_standing_in_them() -> None:
    env = _env(fog=False)
    origin = _place(env, 1000.0)
    _ignite(env, origin + np.asarray([1000.0, 0.0, 0.0], np.float32))
    assert _sees(env)


def _seen_fire(env: Level1Env) -> bool:
    obs = env.observation()
    return bool(np.asarray(obs.flame_seen_known)[:, 0].any(-1).all())


def test_a_fire_whose_edge_reaches_the_viewer_is_seen_though_its_centre_is_hidden() -> None:
    """The nav area under a flame point decides: the centre's area is out of sight, a point of the burn radius is
    in the viewer's own area."""
    env = _env(hidden=True)
    state = env.batch.state
    origin = np.asarray(state["positions"])[:, 0]
    area = np.asarray(state["area_index"])[:, 0]
    other = (area + 1) % len(env.batch.geometry.ids)
    centre = np.asarray(state["fire_center"]).copy()
    # The flame point at half the radius, straight back toward the viewer, lies on the viewer, so it is in the
    # viewer's area; the fire is labelled with the other area, which the viewer cannot see.
    centre[:, 0, 0] = origin + np.asarray([0.5 * _radius(env), 0.0, 0.0], np.float32)
    start = np.full(np.asarray(state["fire_start"]).shape, -1, np.int32)
    start[:, 0, 0] = 0
    areas = np.zeros(start.shape, np.int32)
    areas[:, 0, 0] = other
    state["fire_center"], state["fire_start"], state["fire_area"] = (jnp.asarray(v) for v in (centre, start, areas))
    state["fire_kind"] = jnp.full_like(state["fire_kind"], FIRE)
    assert _seen_fire(env)


def test_a_fire_wholly_behind_a_wall_is_not_seen() -> None:
    env = _env(hidden=True)
    _light(env, (5000.0, 0.0, 0.0), elsewhere=True)
    assert not _seen_fire(env)


def _molotov_seconds(first_hit: bool) -> float:
    """How long a standing player at the centre of a molotov lives by the measured values: the burn's ticks, after its
    `first_hit` when that counts."""
    rows = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))["values"]
    golden = {row["name"]: row.get("expected", 0.0) for row in rows}
    # A standing eye is 69 units up and the fire 3. The first tick does 100 * (1 - d / 240) (`fire_height.standing`).
    height = 69.0 - 3.0
    left = 100.0 - (100.0 * (1.0 - height / 240.0) if first_hit else 0.0)
    tick = golden["fire_burn.weapon_molotov.tick_damage"] * (
        1.0 - height / golden["fire_burn.weapon_molotov.first_radius"]
    )
    return math.ceil(left / tick) * float(golden["fire_burn.weapon_molotov.tick_seconds"])


def _dies_after(env: Level1Env) -> float:
    """After how many seconds learner 0 of round 0 dies."""
    for step in range(60):
        env.step(None)
        if not np.asarray(env.batch.state["alive"])[0, 0]:
            return (step + 1) * 0.1
    raise AssertionError("the learner lives")


def test_a_player_standing_at_the_centre_of_a_burning_molotov_dies_after_the_measured_ticks() -> None:
    # The fire is lit by hand, so its first hit is left out.
    env = _env(fog=False)
    state = env.batch.state
    assert env.batch.fire_sight is not None
    tick = int(env.batch.tick)
    # Learner 0 of round 0 stands at the centre of a molotov that has just gone off.
    centre = np.asarray(state["fire_center"]).copy()
    centre[:, 0, 0] = np.asarray(state["positions"])[:, 0]
    start = np.full(np.asarray(state["fire_start"]).shape, -1, np.int32)
    start[:, 0, 0] = tick
    state["fire_center"], state["fire_start"] = jnp.asarray(centre), jnp.asarray(start)
    state["fire_kind"] = jnp.full_like(state["fire_kind"], FIRE)
    state["fire_area"] = jnp.asarray(np.broadcast_to(np.asarray(state["area_index"])[:, 0, None, None], start.shape))
    # The simulator applies a tick of the fire in its next step of 0.1 s.
    expected = _molotov_seconds(first_hit=False)
    assert expected <= _dies_after(env) <= expected + 0.2


def test_a_molotov_that_lands_at_the_feet_does_its_first_hit_and_kills_after_three_more_ticks() -> None:
    env = _env(fog=False)
    learner = np.asarray(env.batch.state["positions"])[:, 0]
    area = int(np.asarray(env.batch.state["area_index"])[0, 0])
    thrower = int(np.flatnonzero(np.asarray(env.batch.team) != np.asarray(env.batch.team)[0])[0])
    _throw(env, thrower=thrower, target=area, kind=FIRE, fuse_left=1)
    own = _own(env)
    own["land_point"][:, own["command_agent"].shape[1] - env.batch.team.size + thrower] = learner
    expected = _molotov_seconds(first_hit=True)
    assert expected == pytest.approx(3 * 0.4375)
    # The grenade goes off in the first or the second step.
    assert expected <= _dies_after(env) <= expected + 0.4
