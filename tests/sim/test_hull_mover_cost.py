"""The batched hull move costs the same whatever the field's size and runs no loop on the device.

A loop's condition goes to the host on every pass on a GPU, and a bot that reads its map's field through a
slice of that field gets a copy of the whole field: both made the level-0 step several times slower on the GPU.
The CPU shows both in the compiled program, so these checks do not need a GPU or a timer.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import wallslide
from mapgen.sim.hullfield import STANCE_HEIGHTS, SUBSTEPS, hull_move, hull_move_substeps, hull_moves

BOTS = 64
MAPS = 3


def _field(cells: int) -> tuple[jax.Array, jax.Array]:
    """`MAPS` flat fields of `cells` x `cells`: one floor at height 0, open above it."""
    floors = np.full((MAPS, cells, cells, 4), -np.inf, np.float32)
    free = np.zeros((MAPS, cells, cells, 4), np.float32)
    floors[..., 0], free[..., 0] = 0.0, 1e4
    return jnp.asarray(floors), jnp.asarray(free)


def _batch(floors: jax.Array, free: jax.Array) -> tuple[Any, ...]:
    rng = np.random.default_rng(0)
    starts = np.c_[rng.uniform(40.0, 200.0, (BOTS, 2)), np.zeros(BOTS)].astype(np.float32)
    return (
        floors,
        free,
        jnp.asarray(np.arange(BOTS) % MAPS, jnp.int32),
        jnp.zeros((BOTS, 2), jnp.float32),
        jnp.asarray(starts),
        jnp.asarray(starts + np.array([20.0, 10.0, 0.0], np.float32)),
        jnp.full(BOTS, STANCE_HEIGHTS[0], jnp.float32),
        jnp.ones(BOTS, jnp.bool_),
    )


def _substeps_batch(*args: Any) -> jax.Array:
    """Per-bot `hull_move_substeps`, the way the per-episode step calls it: the grid names the map."""
    floors, free, maps, origins, starts, ends, heights, _ = args

    def one(m: Any, origin: Any, start: Any, end: Any, height: Any) -> jax.Array:
        return hull_move_substeps((floors, free, origin, m), start, end, height)

    moved: jax.Array = jax.vmap(one)(maps, origins, starts, ends, heights)
    return moved


def _wall_batch(*args: Any) -> jax.Array:
    """Per-bot `wallslide.move`, as levels 1 and 2 call it."""
    floors, free, maps, origins, starts, ends, heights, _ = args
    moved: jax.Array = jax.vmap(lambda m, o, a, b, h: wallslide.move((floors, free, o, m), a, b, h))(
        maps, origins, starts, ends, heights
    )
    return moved


MOVERS: list[Callable[..., jax.Array]] = [hull_moves, _substeps_batch, wallslide.moves, _wall_batch]


def _compiled(mover: Callable[..., jax.Array], cells: int) -> Any:
    return jax.jit(mover).lower(*_batch(*_field(cells))).compile()


@pytest.mark.parametrize("mover", MOVERS, ids=["batch", "per_bot", "along_walls_batch", "along_walls_per_bot"])
def test_the_hull_moves_scratch_memory_does_not_grow_with_the_field(mover: Callable[..., jax.Array]) -> None:
    small = _compiled(mover, 40).memory_analysis().temp_size_in_bytes
    large = _compiled(mover, 400).memory_analysis().temp_size_in_bytes
    assert large == small


@pytest.mark.parametrize("mover", [hull_moves, wallslide.moves], ids=["batch", "along_walls_batch"])
def test_the_batched_hull_move_runs_no_loop_on_the_device(mover: Callable[..., jax.Array]) -> None:
    assert " while(" not in _compiled(mover, 40).as_text()


def _bytes(mover: Callable[..., jax.Array]) -> float:
    cost = _compiled(mover, 40).cost_analysis()
    return float((cost[0] if isinstance(cost, list) else cost)["bytes accessed"])


def _branch_bytes(mover: Callable[..., jax.Array]) -> tuple[float, float]:
    """The bytes the split move of a batch reads when it runs for every bot, and for a quarter of them."""
    jaxpr = jax.make_jaxpr(mover)(*_batch(*_field(40)))
    (cond,) = (e for e in jaxpr.jaxpr.eqns if e.primitive.name == "cond")

    def cost(branch: Any) -> float:
        compiled = jax.jit(jax_core.jaxpr_as_fun(branch)).lower(*(v.aval for v in cond.invars[1:])).compile()
        analysis = compiled.cost_analysis()
        analysis = analysis[0] if isinstance(analysis, list) else analysis
        assert analysis is not None
        return float(analysis["bytes accessed"])

    every, few = (cost(b) for b in cond.params["branches"])
    return every, few


def test_the_move_along_walls_reads_no_more_than_the_older_mover() -> None:
    alone, old_alone = _bytes(_wall_batch), _bytes(_substeps_batch)
    assert alone <= old_alone
    # A batch in the usual case: at most a quarter of the bots are blocked. The whole program counts the other case.
    usual, old_usual = (
        _bytes(mover) - every + few for mover in (wallslide.moves, hull_moves) for every, few in [_branch_bytes(mover)]
    )
    print(f"bytes accessed: batch {usual:.0f} against {old_usual:.0f}, per bot {alone:.0f} against {old_alone:.0f}")
    assert usual <= old_usual


# The hull mover's bytes accessed for `_batch` on a 40-cell field (CPU cost model), with a short margin. The
# whole move and the first part of the split move share 4 of their 7 footprints, tested once.
HULL_MOVES_BYTES = 4_900_000


def test_the_batched_hull_move_tests_each_shared_footprint_once() -> None:
    cost = _compiled(hull_moves, 40).cost_analysis()
    cost = cost[0] if isinstance(cost, list) else cost
    assert cost["bytes accessed"] <= HULL_MOVES_BYTES


def _split_move_as_whole_moves(grid: tuple[Any, ...], start: Any, end: Any, height: Any) -> jax.Array:
    """The split move as `SUBSTEPS` calls of `hull_move`, each toward the point a part further on: its tries
    take the part as the difference of those points, so they can differ from the batch mover's by rounding."""
    part = (end[:2] - start[:2]) / SUBSTEPS
    here: jax.Array = start
    for _ in range(SUBSTEPS):
        here = hull_move(grid, here, here.at[:2].add(part), height)
    return here


def _moves_as_whole_moves(*args: Any) -> jax.Array:
    floors, free, maps, origins, starts, ends, heights, active = args

    def one(m: Any, origin: Any, start: Any, end: Any, height: Any) -> tuple[jax.Array, jax.Array]:
        grid = (floors, free, origin, m)
        return hull_move(grid, start, end, height), _split_move_as_whole_moves(grid, start, end, height)

    moved, stepped = jax.vmap(one)(maps, origins, starts, ends, heights)
    blocked = active & (jnp.linalg.norm(moved[:, :2] - ends[:, :2], axis=-1) > 1e-2)
    result: jax.Array = jnp.where(blocked[:, None], stepped, moved)
    return result


def test_bots_walking_stairs_end_where_split_whole_moves_put_them() -> None:
    # Steps 8 high and 8 deep from x 20: bots walking up and across them are blocked and split their moves.
    floors = np.full((1, 60, 60, 4), -np.inf, np.float32)
    free = np.zeros((1, 60, 60, 4), np.float32)
    x = np.arange(60) * 8.0
    floors[0, :, :, 0] = np.clip(np.floor((x[:, None] - 12.0) / 8.0) * 8.0, 0.0, 64.0)
    free[0, :, :, 0] = 1e4
    rng = np.random.default_rng(1)
    here = np.c_[rng.uniform(40.0, 400.0, (BOTS, 2)), np.zeros(BOTS)].astype(np.float32)
    here[:, 2] = floors[0, (here[:, 0] // 8).astype(int), (here[:, 1] // 8).astype(int), 0]
    heading = rng.uniform(0.0, 2 * np.pi, BOTS)
    step = np.c_[17.0 * np.cos(heading), 17.0 * np.sin(heading), np.zeros(BOTS)].astype(np.float32)
    batch = (jnp.asarray(floors), jnp.asarray(free), jnp.zeros(BOTS, jnp.int32), jnp.zeros((BOTS, 2), jnp.float32))
    rest = (jnp.full(BOTS, STANCE_HEIGHTS[0], jnp.float32), jnp.ones(BOTS, jnp.bool_))
    new, old = jnp.asarray(here), jnp.asarray(here)
    blocked = 0
    for _ in range(20):
        new_end, old_end = new + step, old + step
        new = jax.jit(hull_moves)(*batch, new, new_end, *rest)
        old = jax.jit(_moves_as_whole_moves)(*batch, old, old_end, *rest)
        assert float(jnp.max(jnp.abs(new - old))) <= 0.01
        new_blocked = jnp.linalg.norm(new[:, :2] - new_end[:, :2], axis=-1) > 1e-2
        old_blocked = jnp.linalg.norm(old[:, :2] - old_end[:, :2], axis=-1) > 1e-2
        assert bool(jnp.all(new_blocked == old_blocked))
        blocked += int(jnp.sum(new_blocked))
        assert bool(jnp.all(jnp.isfinite(new) == jnp.isfinite(old)))
    # The walls stopped bots in many ticks, so the split moves were compared too.
    assert blocked > BOTS


def _wall(heading_x: int) -> tuple[Any, ...]:
    """`hull_moves` arguments for `BOTS` bots on flat ground with a wall 40 high at x 200 to 224: the first
    `heading_x` walk into the wall (it blocks each whole move), the others walk along it, away from it."""
    floors = np.full((1, 60, 60, 4), -np.inf, np.float32)
    free = np.zeros((1, 60, 60, 4), np.float32)
    floors[0, :, :, 0], free[0, :, :, 0] = 0.0, 1e4
    floors[0, 25:28, :, 0] = 40.0
    rng = np.random.default_rng(2)
    into = np.arange(BOTS) < heading_x
    x = np.where(into, rng.uniform(170.0, 180.0, BOTS), rng.uniform(40.0, 120.0, BOTS))
    here = np.c_[x, rng.uniform(40.0, 300.0, BOTS), np.zeros(BOTS)].astype(np.float32)
    step = np.where(into[:, None], [17.0, 0.0, 0.0], [0.0, 17.0, 0.0]).astype(np.float32)
    return (
        jnp.asarray(floors),
        jnp.asarray(free),
        jnp.zeros(BOTS, jnp.int32),
        jnp.zeros((BOTS, 2), jnp.float32),
        jnp.asarray(here),
        jnp.asarray(here + step),
        jnp.full(BOTS, STANCE_HEIGHTS[0], jnp.float32),
        jnp.ones(BOTS, jnp.bool_),
    )


@pytest.mark.parametrize("heading_x", [BOTS // 8, BOTS // 4, BOTS // 4 + 1, BOTS])
def test_each_bot_ends_where_its_own_split_move_puts_it_however_many_are_blocked(heading_x: int) -> None:
    args = _wall(heading_x)
    moved = jax.jit(hull_moves)(*args)
    alone = jax.jit(_substeps_batch)(*args)
    whole = jax.vmap(lambda s, e: hull_move((args[0][0], args[1][0], args[3][0]), s, e, STANCE_HEIGHTS[0]))(
        args[4], args[5]
    )
    blocked = int(jnp.sum(jnp.linalg.norm(whole[:, :2] - args[5][:, :2], axis=-1) > 1e-2))
    assert blocked == heading_x
    assert np.array_equal(np.asarray(moved), np.asarray(alone))


def test_the_split_move_tests_footprints_only_for_a_quarter_of_the_bots() -> None:
    # The split move's footprints are most of the hull mover's memory traffic, and about four bots in five
    # throw it away: in the usual case it runs for a quarter of the bots, not for every bot.
    jaxpr = jax.make_jaxpr(hull_moves)(*_batch(*_field(40)))
    conds = [e for e in jaxpr.jaxpr.eqns if e.primitive.name == "cond"]
    assert len(conds) == 1

    def cost(branch: Any) -> float:
        compiled = jax.jit(jax_core.jaxpr_as_fun(branch)).lower(*(v.aval for v in conds[0].invars[1:])).compile()
        analysis = compiled.cost_analysis()
        analysis = analysis[0] if isinstance(analysis, list) else analysis
        assert analysis is not None
        return float(analysis["bytes accessed"])

    every, few = (cost(b) for b in conds[0].params["branches"])
    assert few <= 0.4 * every
