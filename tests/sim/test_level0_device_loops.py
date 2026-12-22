"""The level-0 reset on a region runs no loop on the device but the one over its setup attempts.

On a GPU each pass of a device loop is a launch of its own, with a few kernels of a few microseconds each. A
reset draws several setups with routes of dozens of points, so a loop over the route points kept the device
idle about half of each training iteration. The program shows the loops, so this check needs no GPU or timer.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core as jcore

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import level0tables, target_styles
from mapgen.sim.level0env import Level0Config, reset
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import RegionSource

SIDE = 4
SPACING = 120.0


def _yard() -> RegionSource:
    """A flat yard of `SIDE` x `SIDE` nav areas joined to their four neighbours, on one floor box."""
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
    nav = SimMap("yard_coop", None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    lo, hi = -200.0, SIDE * SPACING + 100.0
    box = np.array(list(itertools.product((lo, hi), (lo, hi), (-20.0, 0.0))), np.float64)
    top = [[1, 3, 7], [1, 7, 5]]
    return RegionSource(nav, CollisionMesh(box, np.array(top, np.int64)))


CONFIG = replace(
    Level0Config(batch=4, episode_seconds=6.0), region_sources={"yard_coop": _yard()}, region_count=1, held_out=()
)


def _loops(jaxpr: Any) -> Iterator[str]:
    """The device loops of `jaxpr` and the programs inside it: every `while`, and every `scan` that is not
    fully unrolled."""
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "while" or (name == "scan" and eqn.params["unroll"] < eqn.params["length"]):
            yield f"{name} {eqn.source_info.traceback}"
        for sub in jcore.jaxprs_in_params(eqn.params):
            yield from _loops(sub)


def test_the_level0_reset_runs_no_loop_on_the_device_but_its_setup_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    # The CPU's program keeps the walks along the route as loops, because they compile faster there.
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    # The attempts share one loop body so the compiled reset holds one attempt's buffers, not one per attempt.
    program = jax.make_jaxpr(lambda k: reset(k, CONFIG))(jax.random.key(0))
    loops = list(_loops(program.jaxpr))
    assert len(loops) == 1
    assert loops[0].startswith("while")
    assert "reset_counted" in loops[0]


@pytest.mark.parametrize("seed", range(5))
def test_a_target_keeps_its_style_at_each_kept_segment_boundary(seed: int) -> None:
    key = jax.random.key(seed)
    styles, _ = target_styles.draw(key, 8)
    # The same draws as `draw` makes: a fresh style for each segment and whether its boundary keeps the style.
    for episode, k in enumerate(jax.random.split(key, 8)):
        k_style, k_keep, _ = jax.random.split(k, 3)
        fresh = np.asarray(jax.random.randint(k_style, (target_styles.SEGMENTS,), 0, len(target_styles.STYLES)))
        keep = np.asarray(jax.random.uniform(k_keep, (target_styles.SEGMENTS,)) < target_styles.KEEP_STYLE)
        expected = [int(fresh[0])]
        for segment in range(1, target_styles.SEGMENTS):
            expected.append(expected[-1] if keep[segment] else int(fresh[segment]))
        assert np.asarray(styles[episode]).tolist() == expected
    assert styles.dtype == jnp.int32


def test_a_jitted_reset_builds_the_hull_field_of_a_region_it_has_not_seen() -> None:
    level0tables._FIELDS.clear()
    level0tables._PASSABLE.clear()
    level0tables._TABLES.clear()
    state, _ = jax.jit(lambda k: reset(k, CONFIG))(jax.random.key(0))
    assert len(level0tables._FIELDS) == 1
    assert state.map_id.shape == (CONFIG.batch,)
