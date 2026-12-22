"""Who sees whom in the worlds that training and the exams play. Each world here is built by the function that
training or the exam calls (`play_recorded`, `play_group`, the level-2 exam's cells, a training rollout's episode), so
a world that lacks its walls fails these tests, not only a world a helper builds."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1route, level1run, level2exam, level2stage
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.jaxbatch import device_tree
from mapgen.sim.jaxmotor import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.level0hook import Level0Hook, scripted_level0
from mapgen.sim.level0order import to_intents
from mapgen.sim.level0tables import map_world, region_hull_field
from mapgen.sim.level1env import Level0Plug, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import LiveLevel0, Task, play_group, scripted_benchmark, skill_knobs
from mapgen.sim.level1fights import measure
from mapgen.sim.level1team import play_team_game
from mapgen.sim.level1trainer import Rewards, play_recorded
from mapgen.sim.level2env import LEVEL2_STAGES, Level2Config, Level2Env, scripted_commander
from mapgen.sim.level2stage import Level2Environment
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimStage, SimZone, visibility_matrix
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import GameSettings
from mapgen.sim.sight import SightError
from mapgen.sim.trainer import TrainConfig
from tests.sim.parity_world import move_to_area
from tests.sim.test_hull_clip import _box_mesh

SIDE = 128.0
AREAS = 5
FLOOR = (-SIDE, -SIDE, -20.0, AREAS * SIDE, SIDE, 0.0)
# Across half the width of the strip, at the border of the areas 1 and 2: the areas see each other past its end.
WALL_X = 1.5 * SIDE
WALL = (WALL_X - 8.0, -SIDE, 0.0, WALL_X + 8.0, 0.0, 200.0)
# Waist-high cover in area 1, between a crouched and a standing eye.
COVER = (SIDE + 24.0, -SIDE, 0.0, SIDE + 40.0, SIDE, 52.0)

Place = tuple[float, float]


@functools.cache
def _source(*boxes: tuple[float, ...]) -> RegionSource:
    """A strip of `AREAS` wide areas along x on a flat floor with `boxes` on it, its ray matrix cast on the mesh."""
    half = SIDE / 2
    areas = []
    for i in range(AREAS):
        x = i * SIDE
        corners = ((x - half, -half, 0.0), (x + half, -half, 0.0), (x + half, half, 0.0), (x - half, half, 0.0))
        areas.append(SimArea(i, (x, 0.0, 0.0), 0, corners, None))
    pairs = [(a, a + 1) for a in range(AREAS - 1)]
    edges = [SimEdge(a, b, SIDE, 1.0, "walk") for one, two in pairs for a, b in ((one, two), (two, one))]
    ids = [a.id for a in areas]
    sim = SimMap("strip_coop", None, tuple(areas), tuple(edges), visibility_matrix(ids, {}), ())
    mesh = _box_mesh([FLOOR, *boxes])
    return RegionSource(sim.with_ray_visibility(mesh), mesh)


class _Built(Exception):
    """Stops a game once its world is built."""


def _held(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 that holds the trigger, whatever level 1 orders."""
    del params, own
    return to_intents(order)._replace(fire=jnp.bool_(True)), carry


def _region(source: RegionSource) -> SimMap:
    """The region a level-1 training run plays on `source`, cut by the run's own function."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level1run, "training_sources", lambda _config: {"strip_coop": source})
        ((sim, _),) = level1run.training_regions(TrainConfig(region_count=1), 0)
    assert len(sim.areas) == AREAS
    return sim


def _tables(source: RegionSource) -> ExplosiveTables:
    assert source.mesh is not None
    return build_tables(_region(source), source.mesh)


def _config(**changes: Any) -> Level1Config:
    config = Level1Config(stage=LEVEL1[0].stage, learners=1, opponents_count=1, rounds=1, episode_seconds=20.0)
    return replace(config, **changes)


TASKS = (Task("take", 2), Task("hold", 2))


def _episode() -> Level1Episode:
    return Level1Episode((*skill_knobs("mid", 1, 1), *skill_knobs("mid", 1, 2)), GameSettings())


def _captured(play: Callable[[Any], object]) -> Level1Env:
    """The world `play` builds before it asks its first policy (a factory called with the world) for an action."""
    worlds: list[Level1Env] = []

    def keep(env: Level1Env, _task: Task) -> Any:
        worlds.append(env)
        raise _Built

    with pytest.raises(_Built):
        play(keep)
    return worlds[0]


def _level1_training(source: RegionSource, level0: LiveLevel0 | None = None) -> Level1Env:
    sim = _region(source)
    return _captured(
        lambda keep: play_recorded(
            sim, _config(), keep, scripted_benchmark, TASKS, _episode(), 3, _tables(source), Rewards(), level0=level0
        )
    )


def _level1_exam(source: RegionSource) -> Level1Env:
    sim = _region(source)
    tables = _tables(source)
    return _captured(lambda keep: play_group(sim, _config(), keep, scripted_benchmark, TASKS, _episode(), 3, tables))


def _level2_map(source: RegionSource) -> SimMap:
    def zone(team: int, area: int) -> SimZone:
        return SimZone(f"zone{team}", team, (source.sim.areas[area].center,), (area,))

    stage = SimStage(0, None, zone(2, 0), zone(3, AREAS - 1))
    return replace(source.sim, attacking_team=2, stages=(stage,))


LEVEL2_CONFIG = Level2Config(stage=LEVEL2_STAGES[0], attackers=1, defenders=1, rounds=1, time_limit=20.0)


def _level2_exam(source: RegionSource) -> Level2Env:
    """The world the level-2 exam builds for a cell. The map gets its hull field as a level-2 run loads it."""
    assert source.mesh is not None
    sim = map_world(_level2_map(source), source.mesh)
    worlds: list[Level2Env] = []

    def build(*args: Any, **options: Any) -> Level2Env:
        worlds.append(Level2Env(*args, **options))
        raise _Built

    cell, commander = next(iter(level2exam.cells(LEVEL2_CONFIG).values())), scripted_commander(sim)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level2exam, "Level2Env", build)
        with pytest.raises(_Built):
            level2exam.play_cell(sim, LEVEL2_CONFIG, commander, cell, 3)
    return worlds[0]


WORLDS: dict[str, Callable[[RegionSource], Any]] = {
    "level1_training": _level1_training,
    "level1_exam": _level1_exam,
    "level2_exam": _level2_exam,
}


@functools.cache
def _world(name: str, *boxes: tuple[float, ...]) -> Any:
    return WORLDS[name](_source(*boxes))


def _sees(
    env: Any, places: tuple[Place, Place], crouched: tuple[bool, bool] = (False, False), floor: float = 0.0
) -> tuple[bool, bool]:
    """Whether each of the world's two bots sees the other when they stand (or crouch) at `places` on a floor at the
    height `floor`."""
    batch = env.batch
    state = dict(batch.state)
    positions = np.zeros((1, 2, 3), np.float32)
    positions[0, :, :2] = places
    positions[..., 2] = floor
    low = np.array([crouched], bool)
    eyes = np.zeros((1, 2, 3), np.float32)
    eyes[..., 2] = np.where(low, CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT)
    state.update(positions=positions, eye_z=positions[..., 2].copy(), crouched=low)
    if "eye_offset" in state:
        state["eye_offset"] = eyes
    state["area_index"] = np.asarray(batch.area_at(jnp.asarray(positions))).astype(np.int32)
    sight = np.asarray(jax.vmap(batch.pair_sight, in_axes=(0, None))(device_tree(state), jnp.int32(1)))[0]
    return bool(sight[0, 1]), bool(sight[1, 0])


@pytest.mark.parametrize("name", sorted(WORLDS))
def test_two_bots_in_one_area_with_nothing_between_them_see_each_other(name: str) -> None:
    assert _sees(_world(name), ((-30.0, 0.0), (30.0, 0.0))) == (True, True)


@pytest.mark.parametrize("name", sorted(WORLDS))
def test_a_wall_hides_two_bots_whose_areas_see_each_other(name: str) -> None:
    source, env = _source(WALL), _world(name, WALL)
    assert source.sim.ray_visible(1, 2)
    assert _sees(env, ((SIDE, -40.0), (2 * SIDE, -40.0))) == (False, False)
    # Past the end of the wall the same two areas are open.
    assert _sees(env, ((SIDE, 50.0), (2 * SIDE, 50.0))) == (True, True)


@pytest.mark.parametrize("name", sorted(WORLDS))
def test_a_bot_crouched_behind_low_cover_is_hidden_and_is_seen_when_it_stands(name: str) -> None:
    env = _world(name, COVER)
    places = ((0.0, 0.0), (SIDE + 60.0, 0.0))
    assert _sees(env, places, (False, True)) == (False, False)
    assert _sees(env, places, (False, False)) == (True, True)


@pytest.mark.parametrize("height", [level1route.SAFE_HEIGHT, level1route.DAMAGING_HEIGHT])
def test_nobody_sees_anybody_on_the_open_ledge_of_the_route_choice_exam(height: float) -> None:
    order = Task("move", level1route.GOAL, 0.5)
    config = _config(contract=True, opponents="goals")
    env = _captured(lambda keep: level1route.play_case(config, keep, height, order, 3, settings=GameSettings()))
    centers = {a.id: a.center[:2] for a in env.sim_map.areas}
    start, aside = centers[level1route.START], centers[level1route.ASIDE]
    beside = (start[0] + 30.0, start[1])
    assert _sees(env, (start, aside), floor=height) == (False, False)
    assert _sees(env, (start, beside), floor=height) == (False, False)
    # The line between them is open: on the same map without its sight table, the hull field alone decides, never the
    # map's area matrix, in which no area sees another.
    bare = replace(level1route.ledge_map(height), region=None)
    tables, field = build_tables(bare, _box_mesh([FLOOR])), level1route.ledge_field(height)
    open_env = Level1Env(bare, config, 3, episode=_episode(), explosive_tables=tables, hull_field=field)
    assert _sees(open_env, (start, aside), floor=height) == (True, True)


@pytest.mark.parametrize("pinned", [False, True])
def test_a_training_region_gives_its_world_walls_with_and_without_a_plugged_level_0(pinned: bool) -> None:
    source = _source(WALL)
    sim = _region(source)
    level0 = LiveLevel0(Level0Plug(scripted_level0), lambda s: s.hull_field) if pinned else None
    env = _captured(
        lambda keep: play_recorded(
            sim, _config(), keep, scripted_benchmark, TASKS, _episode(), 3, _tables(source), Rewards(), level0=level0
        )
    )
    assert sim.region is not None
    expected = region_hull_field(sim.region, source)
    assert expected is not None
    assert env.batch._hull_grid is not None
    assert np.array_equal(np.asarray(env.batch._hull_grid[0]), expected.floors)
    # The motor stops at the same walls.
    hook = env.batch.hooks[0]
    assert isinstance(hook, Level0Hook)
    assert hook.field is not None
    assert np.array_equal(hook.field.floors, expected.floors)


def _held_trigger(places: tuple[Place, Place], steps: int) -> tuple[int, int]:
    """The steps the learner saw its enemy at and the rounds it fired, over `steps` decision steps of a held trigger
    in the trainer's world. Both bots are put back at `places` before each step, and the enemy is unkillable."""
    env = _level1_training(_source(), LiveLevel0(Level0Plug(_held), lambda sim: sim.hull_field))
    batch = env.batch
    positions = np.zeros((1, 2, 3), np.float32)
    positions[0, :, :2] = places
    areas = np.asarray(batch.area_at(jnp.asarray(positions))).astype(np.int32)
    stay = move_to_area(env, int(batch.sim_map.areas[int(areas[0, 0])].id))

    def clip() -> float:
        return float(np.asarray(next(s for s in batch.hook_state if "gun_clip" in s)["gun_clip"])[0, 0])

    before, seen = clip(), 0
    for _ in range(steps):
        batch.state["positions"], batch.state["area_index"] = positions.copy(), areas.copy()
        batch.state["health"] = np.full((1, 2), 1e6, np.float32)
        seen += _sees(env, places)[0]
        env.step(stay)
    return seen, round(before - clip())


@pytest.mark.parametrize("enemy", [(30.0, 0.0), (SIDE, 0.0)], ids=["same_area", "next_area"])
def test_a_held_trigger_fires_at_an_enemy_in_the_open_whatever_area_it_stands_in(enemy: Place) -> None:
    seen, fired = _held_trigger(((-30.0, 0.0), enemy), 20)
    assert seen == 20
    assert fired >= 5


def _bare(source: RegionSource) -> SimMap:
    """The strip as a simulator map file holds it: areas and matrices, no hull field and no region."""
    return _level2_map(source)


def _level2_rollout(sim: SimMap, tmp_path: Path) -> object:
    config = TrainConfig(
        curriculum="level2",
        level2_train_maps=("train.bsp",),
        level2_holdout_maps=("hold.bsp",),
        level2_attackers=1,
        level2_defenders=1,
        level2_rounds=1,
    )
    stage = Level2Environment(config, tmp_path, 0)
    return stage._episode(sim, "attack", 1, stage.start(None), 0, 0)


def _no_policy(_env: Level1Env, _task: Task) -> Any:
    raise AssertionError("the world was built")


REFUSED: dict[str, Callable[[SimMap, Path], object]] = {
    "level1_training": lambda sim, _: play_recorded(
        sim, _config(), _no_policy, scripted_benchmark, TASKS, _episode(), 3, None, Rewards()
    ),
    "level1_exam": lambda sim, _: play_group(
        sim, _config(), scripted_benchmark, scripted_benchmark, TASKS, _episode(), 3, None
    ),
    "level1_plugged_level0": lambda sim, _: play_group(
        sim,
        _config(),
        scripted_benchmark,
        scripted_benchmark,
        TASKS,
        _episode(),
        3,
        None,
        level0=LiveLevel0(Level0Plug(scripted_level0), lambda _sim: None),
    ),
    "level1_team_exam": lambda sim, _: play_team_game(
        sim,
        _config(),
        scripted_benchmark,
        scripted_benchmark,
        TASKS,
        _episode(),
        3,
        None,
        swapped=False,
        window_seconds=5.0,
    ),
    "level1_fights": lambda sim, _: measure([sim], _config(), groups=1),
    "level2_exam": lambda sim, _: level2exam.play_cell(
        sim, LEVEL2_CONFIG, scripted_commander(sim), next(iter(level2exam.cells(LEVEL2_CONFIG).values())), 3
    ),
    "level2_defend_exam": lambda sim, _: level2exam.play_defend_cell(
        sim,
        LEVEL2_CONFIG,
        scripted_commander(sim),
        scripted_commander(sim),
        next(iter(level2exam.cells(LEVEL2_CONFIG).values())),
        3,
    ),
    "level2_training": _level2_rollout,
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_training_or_exam_world_without_walls_is_refused(name: str, tmp_path: Path) -> None:
    with pytest.raises(SightError, match="neither a hull field nor a region sight table"):
        REFUSED[name](_bare(_source()), tmp_path)


def test_a_level_2_run_loads_its_maps_with_the_hull_field_of_all_their_areas() -> None:
    bsp = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
    sim = level2stage._load((str(bsp),))["fixture_checkpoint"]
    field = sim.hull_field
    assert field is not None
    corners = np.array([a.corners for a in sim.areas]).reshape(-1, 3)
    reach = field.origin + 8.0 * np.array(field.floors.shape[:2])
    assert (field.origin <= corners[:, :2].min(axis=0)).all()
    assert (reach >= corners[:, :2].max(axis=0)).all()


def test_where_the_area_matrix_is_read_an_area_sees_itself_and_a_padded_area_sees_nothing() -> None:
    from mapgen.sim.agentspec import AgentSpec  # noqa: PLC0415
    from mapgen.sim.jaxbatch import JaxBatch, next_power_of_two  # noqa: PLC0415

    sim = _source().sim
    agents = [AgentSpec(2, ((0,),)), AgentSpec(3, ((1,),))]
    batch = JaxBatch(sim, agents, seed=1, rounds=1, time_limit=5.0, bucket=next_power_of_two)
    own = np.diagonal(np.asarray(batch._vis))
    assert own.tolist() == [True] * AREAS + [False] * (8 - AREAS)
