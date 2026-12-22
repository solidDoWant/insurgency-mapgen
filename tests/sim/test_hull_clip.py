"""Level-0 bots on a region built in code with crates the nav mesh ignores: the clip check finds them neither
inside the crates nor floating, and they still reach their goals."""

from __future__ import annotations

import itertools
from dataclasses import replace

import jax
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.clipcheck import clip_check
from mapgen.sim.level0env import Level0Config, reset, step, walking_policy
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import RegionSource

SPACING = 96.0
SIDE = 5
# Crates (min x, min y, max x, max y, height) on links the nav mesh walks through.
CRATES = ((40.0, -30.0, 100.0, 30.0, 60.0), (130.0, 150.0, 190.0, 220.0, 80.0), (230.0, 40.0, 290.0, 100.0, 70.0))


def _box_mesh(boxes: list[tuple[float, ...]]) -> CollisionMesh:
    vertices: list[np.ndarray] = []
    faces: list[list[int]] = []
    sides = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    for x0, y0, z0, x1, y1, z1 in boxes:
        corners = np.array(list(itertools.product((x0, x1), (y0, y1), (z0, z1))), np.float64)
        middle, base = corners.mean(axis=0), len(vertices) * 8
        for side in sides:
            normal = np.cross(corners[side[1]] - corners[side[0]], corners[side[2]] - corners[side[0]])
            out = side if normal @ (corners[list(side)].mean(axis=0) - middle) >= 0 else side[::-1]
            faces += [[base + out[0], base + out[1], base + out[2]], [base + out[0], base + out[2], base + out[3]]]
        vertices.append(corners)
    return CollisionMesh(np.concatenate(vertices), np.array(faces, np.int64))


def _yard(name: str) -> RegionSource:
    """A flat yard of `SIDE` x `SIDE` nav areas joined to their four neighbours, with crates on some links."""
    h = SPACING / 2
    areas = []
    for i, (x, y) in enumerate(itertools.product(range(SIDE), range(SIDE))):
        cx, cy = x * SPACING, y * SPACING
        corners = ((cx - h, cy - h, 0.0), (cx + h, cy - h, 0.0), (cx + h, cy + h, 0.0), (cx - h, cy + h, 0.0))
        areas.append(SimArea(i, (cx, cy, 0.0), 0, corners, None))
    edges = []
    for x, y in itertools.product(range(SIDE), range(SIDE)):
        for dx, dy in ((1, 0), (0, 1)):
            if x + dx < SIDE and y + dy < SIDE:
                a, b = x * SIDE + y, (x + dx) * SIDE + y + dy
                edges += [SimEdge(a, b, SPACING, 1.0, "walk"), SimEdge(b, a, SPACING, 1.0, "walk")]
    everyone = {a.id: [b.id for b in areas] for a in areas}
    nav = SimMap(name, None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    ground = (-200.0, -200.0, -20.0, SIDE * SPACING + 100.0, SIDE * SPACING + 100.0, 0.0)
    crates = [(x0, y0, 0.0, x1, y1, top) for x0, y0, x1, y1, top in CRATES]
    return RegionSource(nav, _box_mesh([ground, *crates]))


def test_level0_bots_on_a_yard_with_crates_neither_clip_nor_float_and_reach_their_goals() -> None:
    source = _yard("yard_coop")
    config = replace(
        Level0Config(batch=16, episode_seconds=6.0),
        region_sources={"yard_coop": source},
        region_count=1,
        held_out=(),
    )
    state, obs = reset(jax.random.key(3), config)
    stepper = jax.jit(step)
    positions = []
    for k in range(config.steps):
        # The bots look along their walk: one that watches a target walks slower sideways and back, and would not
        # finish its route in the episode.
        result = stepper(state, walking_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        positions.append(np.asarray(state.motors.position).reshape(-1, 3))
    feet = np.concatenate(positions)
    assert source.mesh is not None
    clipped, floating = clip_check(source.mesh, feet, np.zeros(len(feet), np.int64))
    assert clipped.mean() <= 0.01
    assert floating.mean() <= 0.01
    assert np.asarray(state.reached).all()
