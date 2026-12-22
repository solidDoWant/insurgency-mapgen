"""A ladder that ends at a platform, as most ladders of real maps do: at every level a bot climbs it and steps off onto
the platform, and climbs down it from there."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.sim import level0env
from mapgen.sim.map import visibility_matrix
from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world

FLOOR = (192.0, 0.0, 0.0)
TOP = (96.0, 0.0, world.PLATEAU)
RUNS = {"level0": world.run_level0, "level1": world.run_level1, "level2": world.run_level2}


@pytest.mark.parametrize("level", RUNS)
@pytest.mark.parametrize(("start", "goal"), [(FLOOR, TOP), (TOP, FLOOR)], ids=["up", "down"])
def test_a_bot_takes_the_ladder_between_the_floor_and_the_platform(
    level: str, start: world.Point, goal: world.Point
) -> None:
    trace = RUNS[level](world.yard(ladder=True, platform=True), start, goal, 60)
    x, z = trace.positions[:, 0], trace.positions[:, 2]
    climbing = (z > 1.0) & (z < world.PLATEAU - 1.0)
    # On the ladder, at its speed: a bot that falls or walks off the platform does neither.
    assert climbing.sum() >= world.PLATEAU / (LADDER_SPEED * world.TICK) - 2
    assert np.allclose(x[climbing], world.EDGE, atol=0.1)
    assert np.abs(np.diff(z)).max() <= LADDER_SPEED * world.TICK + 0.1
    # Off the ladder it stands on the floor it has reached, walks on to its goal and has lost no health.
    after = np.flatnonzero(climbing)[-1] + 1
    assert np.abs(z[after:] - goal[2]).max() <= 1.0
    assert np.linalg.norm(trace.positions[-1] - np.asarray(goal)) <= 2.0
    assert trace.lost[-1] == 0.0


def _wide_platform() -> RegionSource:
    """The yard with the ladder at the corner of one wide platform area, and with a small area on the floor beside the
    foot of the ladder. The nearest centre to the ladder's end is that of another area at both ends, and a straight
    walk between the centres of the two areas passes the ladder by."""
    yard = world.yard(ladder=True, platform=True)
    half = world.SPACING / 2
    areas = {a.id: a for a in yard.sim.areas}
    wide, dropped = world.SIDE, {world.SIDE + 1, world.SIDE + 2}
    top = 2.5 * world.SPACING
    x0, x1, z = half, world.EDGE, world.PLATEAU
    corners = ((x0, -half, z), (x1, -half, z), (x1, top, z), (x0, top, z))
    areas[wide] = replace(areas[wide], center=(96.0, (top - half) / 2, z), corners=corners)
    kept = [a for a in yard.sim.areas if a.id not in dropped]
    ids = {a.id: k for k, a in enumerate(kept)}
    edges = [
        replace(e, source=ids[e.source], target=ids[e.target])
        for e in yard.sim.edges
        if e.source in ids and e.target in ids
    ]
    everyone = {k: [k] for k in ids.values()}
    seen = visibility_matrix(list(ids.values()), everyone)
    sim = replace(
        yard.sim,
        areas=tuple(replace(areas[a.id], id=ids[a.id]) for a in kept),
        edges=tuple(edges),
        visibility=seen,
        ray_visibility=seen,
    )
    return RegionSource(sim, yard.mesh)


@pytest.mark.parametrize("up", [True, False], ids=["up", "down"])
def test_a_scripted_bot_finds_the_ladder_at_the_corner_of_a_wide_area(up: bool) -> None:
    source = _wide_platform()
    top = next(a.center for a in source.sim.areas if a.center[2] > 1.0 and a.corners[2][1] > 2 * world.SPACING)
    start, goal = (FLOOR, top) if up else (top, FLOOR)
    trace = world.run_level2(source, start, goal, 70)
    z = trace.positions[:, 2]
    assert ((z > 1.0) & (z < world.PLATEAU - 1.0)).sum() >= world.PLATEAU / (LADDER_SPEED * world.TICK) - 2
    assert np.linalg.norm(trace.positions[-1] - np.asarray(goal)) <= 2.0
    assert trace.lost[-1] == 0.0


def test_a_bot_at_the_foot_mounts_though_another_area_s_centre_is_nearer() -> None:
    # The bot stands at the edge of a large area (0). The centre of the small area 2 beside it is nearer.
    rects = [(0.0, 0.0, 300.0, 300.0), (300.0, 130.0, 340.0, 170.0), (300.0, 90.0, 340.0, 130.0)]
    centers = [((a + c) / 2, (b + d) / 2, z) for (a, b, c, d), z in zip(rects, (0.0, 200.0, 0.0), strict=True)]
    ladders = level0env.EpisodeLadders(
        ends=jnp.asarray([[[(300.0, 150.0, 0.0), (300.0, 150.0, 200.0)]]], jnp.float32),
        links=jnp.asarray([[1]], jnp.int32),
        areas=jnp.asarray([0], jnp.int32),
        bounds=jnp.asarray(rects, jnp.float32),
        centers=jnp.asarray(centers, jnp.float32),
        area_count=jnp.int32(3),
        dt=jnp.float32(world.TICK),
    )
    place = jnp.asarray([[290.0, 150.0, 0.0]], jnp.float32)
    one = jnp.ones(1, jnp.bool_)
    _, link, _ = level0env.climb_on_ladders(
        ladders, place, ladders.centers[1:2], one, ladders.centers[1:2], ~one, jnp.asarray([jnp.nan]),
        jnp.asarray([-1]), jnp.asarray([0]),
    )  # fmt: skip
    assert int(link[0]) == 0
