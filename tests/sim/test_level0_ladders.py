"""Level-0 bots climb ladder links when `Level0Config.ladder_training` is on, in the area-level simulator's time."""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

from mapgen.sim import level0env, level0tables, movementexam
from mapgen.sim.areageometry import _Geometry
from mapgen.sim.level0env import Level0Config, scripted_policy
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.micromaps import LADDER_RISE, LADDER_SIZES, MicroMap, micro_map, micro_maps, split
from mapgen.sim.regions import SIGHT_GRID, Region

TOP = 200.0
SEED = 5
# The engine's numbers for this ladder, from the measured values (`tests/fixtures/engine_golden.json`): mount, a
# 200-unit climb at 120 units a second, dismount.
UP_SECONDS = 0.312 + TOP / 120.0 + 0.281
DOWN_SECONDS = 0.718 + TOP / 120.0 + 0.0
KNOBS = {"reaction_time": (0.3, 0.3), "aim_spread": (1.0, 1.0), "tracking_lag": (0.1, 0.1), "decision_noise": (0, 0)}


def _rects() -> np.ndarray:
    return np.array([[-50.0, -50.0, 50.0, 50.0], [50.0, -50.0, 150.0, 50.0]], np.float32)


def _region(top: float = TOP) -> Region:
    """A floor at z 0 and a floor at z `top` next to it, joined only by a ladder."""
    centers = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, top]], np.float32)
    floors = np.broadcast_to(centers[:, 2, None, None], (2, SIGHT_GRID, SIGHT_GRID)).astype(np.float32)
    kinds = {(0, 1): "ladder", (1, 0): "ladder"}
    return Region("ladder", 0, (0, 1), centers, ((1,), (0,)), np.ones((2, 2), np.bool_), kinds, _rects(), None, floors)


def _sim_map() -> SimMap:
    """The same two areas and ladder as `_region`, for the area-level simulator."""
    areas = []
    for i, (x0, y0, x1, y1) in enumerate(_rects().tolist()):
        z = TOP * i
        corners = ((x0, y1, z), (x1, y1, z), (x1, y0, z), (x0, y0, z))
        areas.append(SimArea(i, ((x0 + x1) / 2, (y0 + y1) / 2, z), 0, corners, None))
    edges = (SimEdge(0, 1, 300.0, 3.0, "ladder"), SimEdge(1, 0, 300.0, 3.0, "ladder"))
    everyone = {a.id: [b.id for b in areas] for a in areas}
    return SimMap("ladder_coop", None, tuple(areas), edges, visibility_matrix([0, 1], everyone), ())


def _config(ladders: bool, maps: tuple[Region | MicroMap, ...] | None = None, top: float = TOP) -> Level0Config:
    return Level0Config(
        batch=4,
        episode_seconds=12.0,
        knob_ranges=KNOBS,
        reward_weights={"path_error": 0.0, "hit": 0.0},
        with_target=False,
        fixed_maps=maps or (_region(top),),
        ladder_training=ladders,
    )


def _reset(config: Level0Config) -> tuple[level0env.Level0State, level0env.Observation]:
    """The episodes `level0env.reset` draws, drawn eagerly: the compiled reset unrolls every redraw and needs
    gigabytes to compile, and gives the same episodes."""
    state, obs, _ = level0env.reset_counted(jax.random.key(SEED), config, tables=level0env.map_tables(config))
    return state, obs


def _play(config: Level0Config) -> tuple[np.ndarray, np.ndarray | None]:
    """The learner's position (steps x batch x 3) and its ladder link (steps x batch, None without the switch)."""
    state, obs = _reset(config)
    positions, links = [], []
    for k in jax.random.split(jax.random.key(SEED + 1), config.steps):
        result = level0env.step(state, scripted_policy(obs, k))
        state, obs = result.state, result.observation
        positions.append(np.asarray(state.motors.position)[:, 0])
        if state.climb_link is not None:
            links.append(np.asarray(state.climb_link)[:, 0])
    return np.stack(positions), np.stack(links) if links else None


def _climbs(links: np.ndarray, positions: np.ndarray) -> list[tuple[bool, int]]:
    """Each climb of each episode: whether it went up, and the steps the bot was on the ladder."""
    out = []
    for episode in range(links.shape[1]):
        on = links[:, episode] >= 0
        t = 0
        while t < len(on):
            if not on[t]:
                t += 1
                continue
            start = t
            while t < len(on) and on[t]:
                t += 1
            if t < len(on):  # a climb the episode cut short is not counted
                out.append((bool(positions[t, episode, 2] > positions[start, episode, 2] + 1.0), t - start))
    return out


@pytest.mark.parametrize("steps", range(24, 31))
def test_a_climb_whose_time_is_a_whole_number_of_steps_spends_exactly_the_steps_the_allowance_counts(
    steps: int,
) -> None:
    # The rise makes the up climb's mount, climb and dismount seconds exactly `steps` steps of 0.1 s.
    top = (steps * 0.1 - 0.312 - 0.281) * 120.0
    config = _config(True, top=top)
    positions, links = _play(config)
    assert links is not None
    ups = [n for up, n in _climbs(links, positions) if up]
    assert ups
    allowed = int(level0env.ladder_steps(np.zeros(3), np.array([0.0, 0.0, top]), np.float32(config.dt)))
    assert set(ups) == {allowed}


def test_the_scripted_mover_climbs_a_ladder_up_and_down() -> None:
    config = _config(True)
    positions, links = _play(config)
    assert links is not None
    heights = positions[..., 2]
    for episode in range(config.batch):
        # It stands on each floor, and passes the heights between them only on the ladder.
        assert np.any(np.isclose(heights[:, episode], TOP, atol=1.0))
        assert np.any(np.isclose(heights[:, episode], 0.0, atol=1.0))
        between = (heights[:, episode] > 20.0) & (heights[:, episode] < TOP - 20.0)
        assert between.any()
        assert np.all(links[between, episode] >= 0)
    directions = {up for up, _ in _climbs(links, positions)}
    assert directions == {True, False}


def test_the_scripted_mover_climbs_the_ladder_of_a_ladder_micro_map() -> None:
    config = _config(True, (micro_map("ladder", 2, 0),))
    positions, links = _play(config)
    assert links is not None
    heights = positions[..., 2]
    for episode in range(config.batch):
        assert np.any(np.isclose(heights[:, episode], LADDER_RISE, atol=1.0))
        assert np.any(np.isclose(heights[:, episode], 0.0, atol=1.0))
        between = (heights[:, episode] > 20.0) & (heights[:, episode] < LADDER_RISE - 20.0)
        # Off the ladder a bot stands on a floor: the ladder's strip is no ramp.
        assert np.all(links[between, episode] >= 0)
    up = LADDER_RISE / 120.0 + 0.312 + 0.281
    down = LADDER_RISE / 120.0 + 0.718
    climbs = _climbs(links, positions)
    assert {going_up for going_up, _ in climbs} == {True, False}
    for going_up, steps in climbs:
        wanted = up if going_up else down
        assert wanted <= steps * config.dt < wanted + config.dt + 1e-6, (going_up, steps)


def test_a_climb_takes_the_area_level_simulators_time() -> None:
    config = _config(True)
    positions, links = _play(config)
    assert links is not None
    geometry = _Geometry(_sim_map())
    # Ladder time on each edge: from the end of the walk to the foot to the end of the dismount.
    on_ladder = (geometry.fraction_knots[:, 4] - geometry.fraction_knots[:, 1]) * geometry.seconds
    up = float(on_ladder[0])
    down = float(on_ladder[1])
    assert np.isclose(up, UP_SECONDS)
    assert np.isclose(down, DOWN_SECONDS)
    climbs = _climbs(links, positions)
    assert climbs
    for going_up, steps in climbs:
        wanted = up if going_up else down
        # The bot steps off on the first step at or past the ladder's time.
        assert wanted <= steps * config.dt < wanted + config.dt + 1e-6, (going_up, steps)


def test_without_the_switch_no_bot_has_a_ladder_state() -> None:
    config = _config(False)
    state, _ = _reset(config)
    assert state.climb_link is None
    assert state.climb_time is None
    assert np.isnan(np.asarray(level0tables.map_tables(config).ladder_ends)).all()


def test_a_route_keeps_a_ladder_link_the_hull_cannot_walk_only_with_the_switch() -> None:
    region = _region()
    neighbors = np.array([[[1], [0]]], np.int32)
    # A hull field with no floor anywhere: the hull walks no link.
    floors = np.full((1, 4, 4, 4), -np.inf, np.float32)
    free = np.zeros((1, 4, 4, 4), np.float32)
    hulls = (floors, free, np.zeros((1, 2), np.float32), np.ones(1, np.bool_))
    off = level0tables.route_links((region,), neighbors, hulls)
    on = level0tables.route_links((region,), neighbors, hulls, ladders=True)
    assert np.all(off == -1)
    assert np.array_equal(on, neighbors)


def test_the_ladder_ends_are_the_border_point_on_each_floor() -> None:
    ends = level0tables.ladder_ends((_region(),), 2, 1)
    assert np.allclose(ends[0, 0, 0], [[50.0, 0.0, 0.0], [50.0, 0.0, TOP]])
    assert np.allclose(ends[0, 1, 0], [[50.0, 0.0, TOP], [50.0, 0.0, 0.0]])


def test_the_scripted_mover_reaches_the_goal_of_every_ladder_exam_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    # One draw per episode and a private program cache: the compiled reset unrolls every redraw, which needs
    # gigabytes to compile.
    monkeypatch.setattr(level0env, "SETUP_ATTEMPTS", 1)
    monkeypatch.setattr(level0env, "_RESETS", {})
    held = split(micro_maps({"ladder": LADDER_SIZES}, 12))[1]
    config = replace(_config(True, held[:2]), batch=16, goal_ranges=True)
    episodes = movementexam.play(scripted_policy, config, SEED)
    assert {e["kind"] for e in episodes} == {"ladder"}
    assert [e["reached"] for e in episodes] == [True] * len(episodes)


def test_a_ladder_route_lasts_the_time_the_climb_takes() -> None:
    config = replace(_config(True, (micro_map("ladder", 2, 0),)), batch=16, goal_ranges=True)
    state, _ = _reset(config)
    route, arc = np.asarray(state.route), np.asarray(state.route_arc)
    rises = np.abs(np.diff(route[..., 2], axis=-1)) > LADDER_RISE / 2
    seconds = np.diff(arc, axis=-1) / RUN_SPEED
    # A segment that climbs the whole ladder takes at least the climb at the ladder's speed.
    assert rises.any()
    assert np.all(seconds[rises] >= LADDER_RISE / 120.0)
