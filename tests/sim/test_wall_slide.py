"""A hull that walks into a wall goes on along it as in the game, whatever the wall's direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import wallslide, weightmotion
from mapgen.sim.hullfield import HULL_HALF_WIDTH, LAYERS, STANCE_HEIGHTS

_GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
READ = next(r["expected"] for r in _GOLDEN["static_reads"] if r["name"] == "move.wall_slide")
# Speed along a flat wall by the angle of the run to the wall's line.
MEASURED = {v["name"].rsplit("_", 1)[1]: v for v in _GOLDEN["values"] if v["name"].startswith("move.wall_slide.speed_")}
STAND = STANCE_HEIGHTS[0]
CELLS = 120
CORNER = -480.0
# A run of about 170 units a second for a tenth of a second.
STRIDE = 17.0
SETTLE, TICKS = 5, 10
# Pushes into the wall, degrees from straight into it. At 0 the game stands still.
PUSHES = np.array([-70.0, -50.0, -30.0, 30.0, 50.0, 70.0])


def _ground(solid: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Level ground with a wall 200 high at the samples where `solid(x, y)`."""
    x, y = np.meshgrid(*[CORNER + 8.0 * np.arange(CELLS)] * 2, indexing="ij")
    floors = np.full((CELLS, CELLS, LAYERS), -np.inf, np.float32)
    free = np.zeros_like(floors)
    floors[..., 0], free[..., 0] = np.where(solid(x, y), 200.0, 0.0), 1e4
    return jnp.asarray(floors), jnp.asarray(free), jnp.full(2, CORNER, jnp.float32)


@jax.jit
def _walk(grid: Any, starts: Any, steps: Any) -> jax.Array:
    """Where each hull is after each tick of asking for the same step."""

    def one(start: Any, step: Any) -> Any:
        def tick(here: Any, _: None) -> tuple[Any, Any]:
            new = wallslide.move(grid, here, here + step, STAND)
            return new, new

        return jax.lax.scan(tick, start, None, length=SETTLE + TICKS)[1]

    path: jax.Array = jax.vmap(one)(starts, steps)
    return path


@pytest.mark.parametrize("wall", [0.0, 10.0, 27.0, 45.0, 63.0, 118.0, 200.0, 315.0])
def test_a_push_into_a_slanted_wall_keeps_its_speed_along_the_wall(wall: float) -> None:
    out = np.array([np.cos(np.radians(wall)), np.sin(np.radians(wall))])
    along = np.array([-out[1], out[0]])
    grid = _ground(lambda x, y: x * out[0] + y * out[1] < 0.0)
    push = np.radians(np.repeat(PUSHES, 4))
    # Four places along the wall, so that its samples lie differently under the hull.
    beside = (
        out * (HULL_HALF_WIDTH * np.abs(out).sum() + 2.0) + np.tile(np.arange(4) * 3.3, len(PUSHES))[:, None] * along
    )
    starts = np.c_[beside, np.zeros(len(push))].astype(np.float32)
    ways = -np.cos(push)[:, None] * out + np.sin(push)[:, None] * along
    steps = np.c_[STRIDE * ways, np.zeros(len(push))].astype(np.float32)
    path = np.asarray(_walk(grid, starts, steps))[..., :2]
    kept = ((path[:, -1] - path[:, SETTLE - 1]) @ along) / (TICKS * STRIDE)
    by_push = kept.reshape(len(PUSHES), 4).mean(axis=1)
    # The game takes the part into the wall away and nothing of the rest.
    assert READ["kept_into_the_wall"] == 0.0
    game = READ["kept_along_the_wall"] * np.sin(np.radians(PUSHES))
    np.testing.assert_allclose(by_push, game, atol=0.15)
    # It never gets deeper into the wall than a sample.
    assert (path @ out).min() > HULL_HALF_WIDTH * np.abs(out).sum() - 12.0


def _off_axes(wall: float, angle: int) -> Any:
    kept = {(27.0, 45): 156.9, (45.0, 45): 154.1}.get((wall, angle))
    if kept is None:
        return (wall, angle)
    reason = f"known difference: {kept} units a second against 169.6 +- 8.5 of the game (ledger row move.wall_slide)"
    return pytest.param(wall, angle, marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason))


@pytest.mark.parametrize(
    ("wall", "angle"), [_off_axes(wall, angle) for wall in (0.0, 27.0, 45.0) for angle in (15, 30, 45, 60)]
)
def test_a_run_into_a_wall_has_the_measured_speed(wall: float, angle: int) -> None:
    out = np.array([np.cos(np.radians(wall)), np.sin(np.radians(wall))])
    along = np.array([-out[1], out[0]])
    grid = _ground(lambda x, y: x * out[0] + y * out[1] < 0.0)
    push = np.radians(angle)
    way = jnp.asarray(1e4 * (np.cos(push) * along - np.sin(push) * out), jnp.float32)
    run = jnp.float32(170.0)
    top, motion = weightmotion.TopSpeed(run, run, jnp.float32(0.0)), jnp.asarray(weightmotion.curves_at(60.0)[:2])

    def tick(walk: Any, _: None) -> tuple[Any, Any]:
        here, velocity = walk
        velocity, move = weightmotion.step(velocity, way, jnp.inf, top, motion, 0.1)
        wanted = here.at[:2].add(move)
        new = wallslide.move(grid, here, wanted, STAND)
        now = weightmotion.held_back(weightmotion.Walk(velocity, run), here, wanted, new, 0.1).velocity
        return (new, now), new

    beside = out * (HULL_HALF_WIDTH * np.abs(out).sum() + 2.0) - 200.0 * along
    start = jnp.asarray([*beside, 0.0], jnp.float32)
    path = np.asarray(jax.lax.scan(tick, (start, jnp.zeros(2, jnp.float32)), None, length=30)[1])[:, :2]
    seen = ((path[-1] - path[9]) @ along) / 2.0
    game = MEASURED[str(angle)]
    assert seen == pytest.approx(game["expected"], abs=game["tolerance"])


def test_a_hull_in_a_corner_stays_there() -> None:
    grid = _ground(lambda x, y: (x < 0.0) | (y < 0.0))
    start = jnp.array([[HULL_HALF_WIDTH + 2.0, HULL_HALF_WIDTH + 2.0, 0.0]], jnp.float32)
    path = np.asarray(_walk(grid, start, jnp.array([[-12.0, -12.0, 0.0]], jnp.float32)))
    assert np.abs(path[0, -1] - path[0, SETTLE - 1]).max() < 1e-3


@pytest.mark.parametrize("blocked", [1, 12])
def test_a_batch_moves_each_hull_as_it_moves_alone(blocked: int) -> None:
    grid = _ground(lambda x, y: x + y < 0.0)
    rng = np.random.default_rng(3)
    beside = np.arange(16) < blocked
    starts = np.zeros((16, 3), np.float32)
    starts[:, :2] = np.where(beside[:, None], 17.5, 150.0) + rng.uniform(0.0, 3.0, (16, 2))
    ends = starts + np.array([-36.0, 6.0, 0.0], np.float32)
    alone = jax.jit(jax.vmap(lambda a, b: wallslide.move(grid, a, b, STAND)))(starts, ends)
    floors, free, origin = grid
    batch = (floors[None], free[None], jnp.zeros(16, jnp.int32), jnp.tile(origin, (16, 1)))
    moved = jax.jit(wallslide.moves)(*batch, starts, ends, jnp.full(16, STAND), jnp.ones(16, jnp.bool_))
    np.testing.assert_allclose(moved, alone, atol=1e-4)
    assert np.array_equal(np.abs(np.asarray(moved) - ends).max(axis=1) > 1e-2, beside)
