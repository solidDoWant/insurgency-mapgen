"""Consolidated micro-tests: perception slow."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from srctools import VMF

from mapgen.geometry.collision import CollisionMesh, is_glass, is_pane, load_collision_mesh
from mapgen.sim import hullfield, sightfield, sights
from mapgen.sim.hullfield import pack_fields
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, RUN_SPEED, SIGHTED_CROUCH_EYE_HEIGHT, idle_intents
from mapgen.sim.level0env import (
    EPISODE_AXES,
    LEARNER,
    MIN_START_SEPARATION,
    TARGET,
    Level0Config,
    Level0State,
    _in_sight,
    _observe,
    _remember,
    area_of,
    reset,
    reset_counted,
    seen_from,
    step,
)
from mapgen.sim.level0order import sights_wanted
from mapgen.sim.level0tables import map_world
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env
from mapgen.sim.movement import SPRINT_SPEED, WALK_SPEED
from mapgen.sim.regions import Region, RegionSource, load_exported_sources, read_mesh, region_around, write_mesh
from mapgen.sim.trainer import features
from mapgen.sim.weapon_stats import bot_recoil
from tests.sim import parity_world as world
from tests.sim.test_hull_clip import SIDE, _box_mesh
from tests.sim.test_hull_clip import SPACING as _glass_sight_SPACING
from tests.sim.test_hull_clip import _yard as _flat_yard
from tests.sim.test_hullfield import _field
from tests.sim.test_stock_fire import _line

# --- test_exposure_eye_line ---

SMALL = Level0Config(batch=4, episode_seconds=1.0, map_seeds=2)


def _walled(wall: bool) -> Level0State:
    """Episodes on a micro-map (every area sees every other) with a hull field that has a wall, 200 units high,
    between x -100 and x 100, or none. The target stands at x -100 and the bot at x 100."""
    state, _ = reset(jax.random.key(0), SMALL)
    field = _field((-10.0, -200.0, 0.0, 10.0, 200.0, 200.0)) if wall else _field()
    heights, corners = pack_fields(field.floors[None], field.free[None], np.asarray(field.origin, np.float32)[None])
    assert field.sight is not None
    batch = SMALL.batch
    position = state.motors.position
    position = position.at[:, 0].set(jnp.array([100.0, 0.0, 0.0])).at[:, 1].set(jnp.array([-100.0, 0.0, 0.0]))
    return state._replace(
        motors=state.motors._replace(position=position),
        hull_heights=jnp.asarray(heights),
        hull_origin=jnp.broadcast_to(jnp.asarray(corners[0]), (batch, *corners[0].shape)),
        sight_solid=jnp.asarray(field.sight.solid[None]),
        sight_origin=jnp.tile(jnp.asarray(field.sight.origin), (batch, 1)),
        has_hull=jnp.ones(batch, jnp.bool_),
        map_id=jnp.zeros(batch, jnp.int32),
        visible=jnp.ones_like(state.visible),
        sight=jnp.ones_like(state.sight),
    )


def _exposed(state: Level0State) -> np.ndarray:
    return np.asarray(step(state, idle_intents(SMALL.batch)).info.exposed)


def test_a_bot_behind_a_wall_in_an_area_the_target_area_sees_is_not_exposed() -> None:
    assert not _exposed(_walled(wall=True)).any()


def test_a_bot_with_a_clear_eye_line_is_exposed() -> None:
    assert _exposed(_walled(wall=False)).all()


# --- test_glass_sight ---

RULES = Path(__file__).parents[1] / "fixtures" / "collision_rules" / "collision_rules.bsp"

MIDDLE, FAR = (1.5 * _glass_sight_SPACING, SIDE * _glass_sight_SPACING)


def _glass_sight_yard(*, glass: bool) -> CollisionMesh:
    """A floor and a wall across it at `MIDDLE`, which is a pane with `glass`."""
    solid = _box_mesh([(-200.0, -200.0, -20.0, FAR, FAR, 0.0), (MIDDLE - 2.0, -200.0, 0.0, MIDDLE + 2.0, FAR, 200.0)])
    pane = glass & (np.arange(len(solid.faces)) >= 12)
    return CollisionMesh(solid.vertices, solid.faces, glass_faces=pane)


@pytest.mark.parametrize("glass", [False, True])
def test_the_eye_line_passes_a_pane_and_the_hull_does_not(glass: bool) -> None:
    mesh = _glass_sight_yard(glass=glass)
    here, there = (np.array([MIDDLE - 90.0, 96.0, 0.0]), np.array([MIDDLE + 90.0, 96.0, 0.0]))
    eye = np.array([0.0, 0.0, 64.0])
    assert mesh.visible(here + eye, there + eye) is glass
    assert not mesh.walkable(here + eye, there + eye)
    source = world.yard()
    flat = tuple(
        replace(a, center=(*a.center[:2], 0.0), corners=tuple(((x, y, 0.0) for x, y, _ in a.corners)))
        for a in source.sim.areas
    )
    field = map_world(replace(source.sim, areas=flat), mesh).hull_field
    assert field is not None
    start, goal = (jnp.asarray(here, jnp.float32), jnp.asarray(there, jnp.float32))
    clear = sightfield.line_clear(sightfield.grid_of(field), start + jnp.asarray(eye), goal + jnp.asarray(eye))
    assert bool(clear) is glass
    walls = tuple(jnp.asarray(a) for a in (field.floors, field.free, field.origin))
    for _ in range(30):
        start = hullfield.hull_move_substeps(walls, start, start + jnp.array([8.0, 0.0, 0.0]), 72.0)
    assert MIDDLE - 40.0 < float(start[0]) < MIDDLE


def test_the_panes_of_a_map_are_marked_and_kept_in_the_mesh_file(tmp_path: Path) -> None:
    mesh = load_collision_mesh(RULES)
    assert mesh.face_sources is not None
    panes = np.isin(mesh.face_sources, ["func_breakable", "func_breakable_surf"])
    assert panes.sum() == 24
    assert mesh.glass_faces[panes].all()
    assert (mesh.pane_faces == panes).all()
    write_mesh(tmp_path / "rules.simmesh.npz", mesh)
    assert (read_mesh(tmp_path / "rules.simmesh.npz").glass_faces == mesh.glass_faces).all()
    assert (read_mesh(tmp_path / "rules.simmesh.npz").pane_faces == mesh.pane_faces).all()


@pytest.mark.parametrize(
    ("classname", "keys", "glass", "breaks"),
    [
        ("func_breakable_surf", {}, True, True),
        ("func_breakable", {}, True, True),
        ("func_breakable", {"material": "7"}, True, False),
        ("func_breakable", {"spawnflags": "1"}, True, False),
        ("func_breakable", {"material": "1"}, False, False),
        ("func_brush", {}, False, False),
    ],
)
def test_only_glass_that_a_round_breaks_is_a_pane(
    classname: str, keys: dict[str, str], glass: bool, breaks: bool
) -> None:
    entity = VMF().create_ent(classname=classname, **keys)
    assert (is_glass(entity), is_pane(entity)) == (glass, breaks)


# --- test_sight_memory_walls ---

_sight_memory_walls_SPACING = 96.0

WALL = (-30.0, -48.0, 0.0, -20.0, -10.0, 200.0)


def _sight_memory_walls_yard() -> RegionSource:
    nav = _flat_yard("wall_coop").sim
    ground = (-200.0, -200.0, -20.0, 700.0, 700.0, 0.0)
    return RegionSource(nav, _box_mesh([ground, WALL]))


def _placed(learner: list[float], target: list[float]) -> Level0State:
    config = replace(
        Level0Config(batch=1, episode_seconds=3.0),
        region_sources={"wall_coop": _sight_memory_walls_yard()},
        region_count=1,
        held_out=(),
    )
    state, _ = reset(jax.random.key(0), config)
    position = jnp.asarray([[learner, target]], jnp.float32)
    return state._replace(
        motors=state.motors._replace(position=position), seen_times=jnp.full_like(state.seen_times, jnp.nan)
    )


def _vm(fn: Any) -> Any:
    return jax.vmap(fn, in_axes=(EPISODE_AXES,))


def test_a_target_behind_a_wall_is_not_in_sight_though_its_area_is() -> None:
    state = _placed([-40.0, -30.0, 0.0], [90.0, -30.0, 0.0])
    areas = jax.vmap(
        lambda s: seen_from(s, area_of(s, s.motors.position[0]), s.motors.position[1]), in_axes=(EPISODE_AXES,)
    )(state)
    assert bool(areas[0])
    assert not bool(_vm(_in_sight)(state)[0])


def test_a_target_in_the_open_is_remembered_and_one_behind_a_wall_is_not() -> None:
    open_state = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(
        _placed([-40.0, 30.0, 0.0], [90.0, 30.0, 0.0])
    )
    assert np.isfinite(np.asarray(open_state.seen_times)[0, 0])
    hidden = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(
        _placed([-40.0, -30.0, 0.0], [90.0, -30.0, 0.0])
    )
    assert not np.isfinite(np.asarray(hidden.seen_times)[0, 0])


def _hidden_observation(live: list[float]) -> Any:
    """What the policy reads once the target, seen in the open, has gone to `live` and the learner behind the wall."""
    remember = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)
    state = remember(_placed([-40.0, 30.0, 0.0], [90.0, 30.0, 0.0]))
    position = (
        state.motors.position.at[:, 1]
        .set(jnp.asarray(live, jnp.float32))
        .at[:, 0]
        .set(jnp.asarray([-40.0, -30.0, 0.0]))
    )
    state = remember(state._replace(motors=state.motors._replace(position=position)))
    return jax.vmap(_observe, in_axes=(EPISODE_AXES,))(state)


def test_the_policy_input_does_not_change_with_a_hidden_targets_live_position() -> None:
    first = features(_hidden_observation([90.0, -30.0, 0.0]))
    second = features(_hidden_observation([60.0, -44.0, 0.0]))
    assert np.array_equal(np.asarray(first), np.asarray(second))


# --- test_sights ---


@pytest.mark.parametrize(
    ("weapon", "up", "down", "kick"),
    [
        ("weapon_m4a1", 0.25, 0.2, 0.6),
        ("weapon_m249", 0.4, 0.2, 0.6 * 0.8),
        ("weapon_mk46", 0.3, 0.2, 0.6 * 0.6),
        ("weapon_mg42", 0.45, 0.4, 1.5 * 0.5),
        ("weapon_m1918bar", 0.35, 0.3, 1.0),
        ("weapon_m45seriespistol", 0.1, 0.1, 0.8),
    ],
)
def test_the_sights_of_a_weapon_are_the_theaters(weapon: str, up: float, down: float, kick: float) -> None:
    assert sights.of(weapon) == pytest.approx((True, up, down, kick))


def test_a_grenade_has_no_sights() -> None:
    assert sights.of("weapon_m67") == sights.NO_SIGHTS


@pytest.mark.parametrize(("weapon", "kick"), [("weapon_aks74u", 0.6), ("weapon_m249", 0.48), ("weapon_m1918bar", 1.0)])
def test_a_stock_bots_kick_has_the_factor_of_its_weapons_sights(weapon: str, kick: float) -> None:
    assert float(bot_recoil(weapon).sights) == pytest.approx(kick)


# --- test_sights_hook ---

POINT = {"has_aim_point": jnp.bool_(True)}

MOVES = {"move_to": jnp.int32(4)}


@pytest.mark.parametrize(
    ("order", "wanted"),
    [
        ({}, False),
        ({"fire": jnp.bool_(True)}, True),
        ({"fire": jnp.bool_(True), "speed": jnp.float32(SPRINT_SPEED), **MOVES}, False),
        ({"fire": jnp.bool_(True), "speed": jnp.float32(RUN_SPEED), **MOVES}, True),
        (POINT, True),
        ({**POINT, "speed": jnp.float32(RUN_SPEED), **MOVES}, False),
        ({**POINT, "speed": jnp.float32(WALK_SPEED), **MOVES}, True),
        ({"speed": jnp.float32(WALK_SPEED), **MOVES}, False),
    ],
)
def test_a_bot_raises_its_sights_to_fire_and_to_hold_an_angle(order: dict[str, Any], wanted: bool) -> None:
    idle = idle_intents(1)
    intents = idle._replace(**{name: jnp.broadcast_to(value, (1,)) for name, value in order.items()})
    assert sights_wanted(intents).tolist() == [wanted]


def test_a_learner_of_level_1_runs_at_the_measured_speed_with_its_sights_up() -> None:
    walks = [
        world.run_level1_gait(
            world.yard(), (192.0, 0.0, 0.0), (192.0, 384.0, 0.0), 20, world.Gait(RUN_SPEED, sights=up)
        )
        for up in (False, True)
    ]
    hip, sighted = (float(np.linalg.norm(w.positions[-1, :2] - w.positions[-6, :2])) / 0.5 for w in walks)
    assert hip > 150.0
    assert sighted / hip == pytest.approx(102.0 / 170.0, rel=0.01)


def test_a_stock_bot_of_level_2_fires_with_its_sights_up_from_the_higher_crouched_eye() -> None:
    config = Level2Config(
        stage=LEVEL2_STAGES[1], attackers=1, defenders=1, rounds=8, stock_defenders=True, time_limit=60.0, sights=True
    )
    batch = Level2Env(_line(300.0, 1.0), config, 5).batch
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1000000.0)
    engagement = next((i for i, hook in enumerate(batch.hooks) if isinstance(hook, JaxEngagement)))
    shots, aimed, eyes = ([], [], [])
    for _ in range(60):
        guns = batch.hook_state[engagement]
        for name in ("gun_clip", "gun_estimate"):
            rounds = np.array(guns[name])
            rounds[:, 0] = 0
            guns[name] = rounds
        batch.step()
        shots.append(np.asarray(batch.state["shots_fired"])[:, 1])
        aimed.append(np.asarray(batch.state["sights"])[:, 1])
        crouches = np.asarray(batch.state["crouched"])[:, 1] & ~np.asarray(batch.state["prone"])[:, 1]
        eyes.append(np.where(crouches, np.asarray(batch.state["eye_offset"])[:, 1, 2], 0))
    fired, up, eye = (np.stack(shots) > 0, np.stack(aimed), np.stack(eyes))
    assert fired.sum() > 20
    assert (up[fired] == 1.0).mean() > 0.8
    assert up.min() == 0.0
    settled = (eye[:-1] > 0) & (eye[1:] == eye[:-1])
    high = settled & (up[1:] == 1.0)
    assert high.any()
    assert eye[1:][high] == pytest.approx(SIGHTED_CROUCH_EYE_HEIGHT)
    assert (eye[1:][settled & (up[1:] == 0.0)] <= CROUCH_EYE_HEIGHT + 0.001).all()


# --- test_target_separation_stock_regions ---

REGIONS_ENV = "MAPGEN_SIM_REGIONS"

DEFAULT_REGIONS = Path("/workspace/sim-regions-de54c65f")

GAP_BATCH = 4096


@pytest.fixture(scope="module")
def sources() -> dict[str, RegionSource]:
    folder = Path(os.environ.get(REGIONS_ENV, DEFAULT_REGIONS))
    if not folder.is_dir():
        pytest.skip(f"no exported regions at {folder}")
    return load_exported_sources(folder)


def _gaps(state: object) -> np.ndarray:
    position = np.asarray(state.motors.position)
    gaps: np.ndarray = np.linalg.norm(position[:, TARGET, :2] - position[:, LEARNER, :2], axis=-1)
    return gaps


@pytest.mark.corpus
def test_no_stock_region_episode_starts_the_bots_closer_than_the_minimum(sources: dict[str, RegionSource]) -> None:
    config = Level0Config(batch=GAP_BATCH, episode_seconds=1.0, region_sources=sources, region_count=64)
    regions = [r for r in config.maps() if isinstance(r, Region)]
    state, _, setups = reset_counted(jax.random.key(11), config)
    unmet = np.asarray(setups.unmet)
    gaps = _gaps(state)
    near_ids = np.nonzero(gaps < MIN_START_SEPARATION)[0]
    left_over = int(unmet.sum())
    assert len(near_ids) <= left_over, (len(near_ids), left_over)
    redraws, kept, rejected = (np.asarray(a) for a in (setups.separation_redraws, setups.kept, setups.rejected))
    per_map: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i, region in enumerate(regions):
        per_map[region.map_name][0] += int(redraws[i])
        per_map[region.map_name][1] += int(kept[i] + rejected[i])
    for name, (count, total) in sorted(per_map.items()):
        print(f"separation_redraws {name}: {count} of {total} setups ({count / max(total, 1):.4f})")


@pytest.mark.corpus
def test_the_target_never_starts_near_the_reported_tell_area(sources: dict[str, RegionSource]) -> None:
    area = 3320
    region = region_around(sources["tell_coop"], area)
    assert region is not None
    local = region.area_ids.index(area)
    assert np.allclose(region.centers[local], [1350.0, -2300.0, -77.9], atol=0.1)
    config = Level0Config(batch=GAP_BATCH, episode_seconds=1.0, fixed_maps=(region,))
    state, _, _ = reset_counted(jax.random.key(12), replace(config))
    position = np.asarray(state.motors.position)
    at_area = np.linalg.norm(position[:, LEARNER, :2] - region.centers[local, :2], axis=-1) < 1.0
    assert at_area.sum() > 0
    assert _gaps(state)[at_area].min() >= MIN_START_SEPARATION
