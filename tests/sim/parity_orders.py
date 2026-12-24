"""What the worlds of the levels do with an order on its way, and with a link between two nav areas that no player
walks. The parity guard compares them (see `test_parity_guard.py`)."""

from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import jax
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import breakage, foliage, level0env, level2stage, regions
from mapgen.sim.level0tables import region_world
from mapgen.sim.map import SIM_CACHE_ENV, SimMap
from tests.sim import parity_world as world
from tests.sim.parity_world import Point
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh

BOTS = 512
START: Point = (2 * SPACING, 2 * SPACING, 0.0)
GOAL: Point = (4 * SPACING, 2 * SPACING, 0.0)


def order_wait(level: str) -> np.ndarray[Any, Any]:
    """How many steps each of `BOTS` bots goes on without the order that it was just given (bots x 1)."""
    if level == "level0":
        return _order_wait_level0()
    source = world.yard()
    if level == "level1":
        env: Any = world.level1_env(source, START, rounds=BOTS, drawn_delay=True)
        goto = world.move_to_area(env, world.nearest_area(source, GOAL))
        return _first_moves(env, lambda: env.step(goto))
    env = world.level2_env(source, START, GOAL, rounds=BOTS, drawn_delay=True)
    return _first_moves(env, env.tick)


def _first_moves(env: Any, step: Any) -> np.ndarray[Any, Any]:
    before = np.asarray(env.batch.positions)[:, 0].copy()
    moved = []
    for _ in range(4):
        step()
        moved.append(np.linalg.norm(np.asarray(env.batch.positions)[:, 0] - before, axis=1) > 0.5)
    assert moved[-1].all(), "a bot does not act on its order"
    return np.argmax(np.asarray(moved), axis=0)[:, None].astype(np.float64)


def _order_wait_level0() -> np.ndarray[Any, Any]:
    source = world.yard()
    config = level0env.Level0Config(
        batch=BOTS,
        episode_seconds=10.0,
        region_sources={source.sim.map_name: source},
        region_count=1,
        region_radius=world.WHOLE_MAP,
        held_out=(),
        orders=True,
        order_stage="movement",
    )
    state, seen = level0env.reset(jax.random.key(3), config)
    wanted = ~state.order.crouch
    state = state._replace(order=state.order._replace(crouch=wanted))
    waiting = []
    for _ in range(3):
        assert (state.order.crouch == wanted).all(), "the order changed again"
        waiting.append(np.asarray(level0env.map_episodes(level0env.order_in_force, state).crouch != wanted))
        result = level0env.step(state, level0env.walking_policy(seen, jax.random.key(0)))
        state, seen = result.state, result.observation
    assert not waiting[-1].any(), "a bot never gets its order"
    return np.sum(waiting, axis=0)[:, None].astype(np.float64)


@functools.cache
def _walled() -> tuple[SimMap, CollisionMesh]:
    """A flat yard with a wall between its fourth and its fifth column, and no word of it in the nav's links."""
    far, middle = SIDE * SPACING + 100.0, 3.5 * SPACING
    boxes = [(-200.0, -200.0, -20.0, far, far, 0.0), (middle - 8.0, 0.5 * SPACING, 0.0, middle + 8.0, far, 100.0)]
    return world.yard(0.0).sim, _box_mesh(boxes)


def route_links(level: str) -> float:
    """The links across the wall that the routes of the level's world may take. (A region of level 0 or 1 holds one area
    less than the map that level 2 plays, so the other links are not compared.)"""
    sim, mesh = _walled()
    with (
        tempfile.TemporaryDirectory() as cache,
        mock.patch.dict(os.environ, {SIM_CACHE_ENV: cache}),
        mock.patch.object(regions, "_corpus_source", return_value=(sim, mesh)),
        mock.patch("mapgen.sim.screen.load_sim_map", return_value=sim),
        mock.patch.object(SimMap, "collision_mesh", return_value=mesh),
        # The map has no file to read its breakable brushes, its plants, its spawn points and its block zones from.
        mock.patch.object(breakage, "facts_of_bsp", return_value={}),
        mock.patch.object(foliage, "attach_compiled"),
        mock.patch.object(regions, "points_of_bsp", return_value={}),
        mock.patch.object(regions, "blocks_of_bsp", return_value={}),
        mock.patch.object(regions, "hurts_of_bsp", return_value=()),
    ):
        if level == "level2":
            played = level2stage._load(("parity_coop.json",))["parity_coop"]
        else:
            source = regions.load_sources(Path(cache), ["parity_coop"])["parity_coop"]
            config = level0env.Level0Config(
                batch=1,
                region_sources={"parity_coop": source},
                region_count=1,
                region_radius=world.WHOLE_MAP,
                held_out=(),
            )
            region: Any = config.maps()[0]
            played = region_world(region, source)
    x = {area.id: area.center[0] for area in played.areas}
    across = [(x[e.source] < 3.5 * SPACING) != (x[e.target] < 3.5 * SPACING) for _, e in played.usable_edges("human")]
    assert len(across) - sum(across) > 60, "the other links are played"
    return float(sum(across))
