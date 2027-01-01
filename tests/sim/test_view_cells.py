"""The grid that the bots of levels 1 and 2 look through has cells of 4 units: how often it is wrong against rays on
the mesh, what breaks and what is shut in it, and who must not read it."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tests.sim.parity_world as world
from mapgen.sim import breakage
from mapgen.sim._jaxmotor_kinematics import CROUCH_EYE_HEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.hullfield import HullField, blast_lines, build_field, mesh_triangles
from mapgen.sim.sightfield import CELL, VIEW_CELL, ViewGrid, grid_of, line_clear, view_grid_of, with_view
from tests.sim.support import load_world
from tests.sim.test_breakage import BOARD, _table, _taken
from tests.sim.test_door_walk import DOOR, GOAL, ROW, START, WALL
from tests.sim.test_door_walk import _map_field as door_field
from tests.sim.test_door_walk import _source as door_source
from tests.sim.test_field_walls import _grid
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_hullfield import BOX
from tests.sim.test_sight_field import _joined, _placed

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
Lines = tuple[Any, Any]


def _seen(grid: tuple[Any, ...], lines: Lines) -> np.ndarray[Any, Any]:
    look = jax.jit(jax.vmap(lambda a, b: line_clear(grid, a, b)))
    return np.asarray(look(*(jnp.asarray(end, jnp.float32) for end in lines)))


def _wrong(seen: np.ndarray[Any, Any], clear: np.ndarray[Any, Any]) -> tuple[float, float]:
    """The share of the clear lines that are shut, and of the shut ones that are open."""
    return float((~seen[clear]).mean()), float(seen[~clear].mean())


# How far the town of `_town` reaches, units.
TOWN: float = 2400.0


@functools.cache
def _town() -> tuple[HullField, Lines, np.ndarray[Any, Any]]:
    """The fields of 90 blocks and thin walls at any angle on flat ground, 60,000 lines between the eyes of players who
    stand or crouch there, and which of them no wall is on."""
    rng = np.random.default_rng(5)
    parts = [_box_mesh([(-100.0, -100.0, -20.0, TOWN + 100.0, TOWN + 100.0, 0.0)])]
    for k in range(90):
        long, deep = rng.uniform(40.0, 160.0), (4.0 if k % 3 == 0 else rng.uniform(16.0, 120.0))
        block = _box_mesh([(-long, -deep / 2, 0.0, long, deep / 2, rng.uniform(40.0, 160.0))])
        parts.append(_placed(block, rng.uniform(0.0, 180.0), rng.uniform(100.0, TOWN - 100.0, 2)))
    mesh = _joined(*parts)
    box, span, triangles = np.array([0.0, 0.0, TOWN, TOWN]), (-60.0, 260.0), mesh_triangles(mesh)
    field = with_view(build_field(triangles, box, span), triangles, box, span)
    ends = rng.uniform(20.0, TOWN - 20.0, (2, 60000, 3))
    ends[..., 2] = rng.choice([STAND_EYE_HEIGHT, CROUCH_EYE_HEIGHT], ends.shape[:2])
    outside = ~(mesh.inside_solid(ends[0]) | mesh.inside_solid(ends[1]))
    ends = ends[:, outside]
    return field, (ends[0], ends[1]), np.asarray(mesh.open_many(ends.transpose(1, 0, 2), "view"))


@pytest.mark.parametrize(
    ("low", "high", "most_shut", "most_open"), [(60.0, 800.0, 0.012, 0.018), (800.0, 2500.0, 0.03, 0.005)]
)
def test_few_clear_lines_are_shut_and_few_walls_are_open(
    low: float, high: float, most_shut: float, most_open: float
) -> None:
    """Rays on the mesh are the reference. Cells of 8 units shut 2.2% of the shorter clear lines and 5.3% of the longer
    ones, and open as many walls."""
    field, (a, b), clear = _town()
    size = np.linalg.norm(a - b, axis=-1)
    chosen = (size >= low) & (size < high)
    lines, clear = (a[chosen], b[chosen]), clear[chosen]
    assert min(clear.sum(), (~clear).sum()) > 1000
    shut, opened = _wrong(_seen(view_grid_of(field), lines), clear)
    before = _wrong(_seen(grid_of(field), lines), clear)
    assert shut < most_shut < before[0]
    assert opened < most_open


def test_level_2_looks_through_the_finer_cells_of_a_whole_map() -> None:
    field = load_world(BSP).hull_field
    assert field is not None
    sight = field.sight
    assert sight is not None
    assert sight.view is not None
    assert (float(sight.origin[3]), float(sight.view[1][3])) == (CELL, VIEW_CELL)


def test_the_finer_cells_take_as_many_samples_a_line_as_cells_of_8_units() -> None:
    field, _, _ = _town()
    view = view_grid_of(field)
    assert isinstance(view, ViewGrid)
    assert float(view[1][3]) == VIEW_CELL
    nx, ny, words = grid_of(field)[0].shape
    assert abs(view.samples - (max(np.hypot(nx, ny), words * 16) + 1)) <= 2
    # The number goes with the grid through a compiled program.
    assert jax.jit(lambda grid: grid)(view).samples == view.samples


def _across(count: int, seed: int) -> Lines:
    """Lines from one side of the wall of the door tests to the other, most of them near its doorway."""
    rng = np.random.default_rng(seed)
    low, high = np.array([40.0, ROW - 70.0, 20.0]), np.array([90.0, ROW + 70.0, 100.0])
    a, b = rng.uniform(low, high, (count, 3)), rng.uniform(low, high, (count, 3))
    a[:, 0], b[:, 0] = WALL - a[:, 0], WALL + b[:, 0]
    return a, b


def _rays(source: Any, lines: Lines) -> np.ndarray[Any, Any]:
    return np.asarray(source.mesh.open_many(np.stack(lines, axis=1), "view"))


@pytest.mark.parametrize("gone", [False, True])
def test_a_board_opens_its_own_boxes_and_not_the_wall_beside_it(gone: bool) -> None:
    """Rays on the yard with the board, or on the yard that never had one, are the reference for the lines through a
    whole or a broken board."""
    field, lines = world.window_field(BOARD), _across(6000, 3)
    table = _table(BOARD)
    taken = _taken(table, gone)
    clear = _rays(world.window_yard(*(() if gone else (BOARD,))), lines)
    assert clear.any() is np.bool_(gone)

    def seen(grid: tuple[Any, ...]) -> np.ndarray[Any, Any]:
        past = jax.jit(jax.vmap(lambda a, b: breakage.past_boards(table, 0, taken, a, b, grid)))
        return _seen(grid, lines) | np.asarray(past(*(jnp.asarray(end, jnp.float32) for end in lines)))

    if not gone:
        assert not seen(view_grid_of(field)).any()
        return
    shut, opened = _wrong(seen(view_grid_of(field)), clear)
    before = _wrong(seen(grid_of(field)), clear)
    assert shut <= before[0]
    assert opened < before[1]


def test_a_window_behind_a_wall_stays_whole_and_one_in_the_open_breaks() -> None:
    field, table = world.window_field(world.WINDOW), _table(world.WINDOW)
    start = jnp.array([[WALL - 100.0, ROW, 50.0], [WALL - 60.0, ROW + 100.0, 50.0]])
    ahead = jnp.array([[1.0, 0.0, 0.0], [1.0, -0.9, 0.0]])
    ahead /= jnp.linalg.norm(ahead, axis=-1, keepdims=True)
    met = jax.vmap(
        lambda a, way: breakage.shot(
            table, 0, _taken(table, gone=False), jnp.bool_(True), a, way, 500.0, view_grid_of(field)
        )
    )(start, ahead)
    assert np.asarray(met)[:, 0].tolist() == [True, False]


def test_a_door_that_a_player_opens_hides_what_is_behind_it() -> None:
    lines = _across(3000, 4)
    assert not _seen(view_grid_of(door_field(DOOR)), lines).any()
    clear, open_field = _rays(door_source(), lines), door_field()
    after, before = (_wrong(_seen(grid(open_field), lines), clear) for grid in (view_grid_of, grid_of))
    assert max(after) < 0.05
    assert sum(after) < sum(before)


def test_the_light_of_a_flash_is_read_in_the_cells_of_the_hull_field() -> None:
    """`blast_lines` takes a sample every 8 units, so on a long line it would step over a thin wall of 4 unit cells."""
    env = world.level2_env(world.window_yard(BOARD), START, GOAL, field=world.window_field(BOARD))
    assert float(env.batch._sight_grid[1][3]) == VIEW_CELL
    assert float(env.batch._flash_grid[1][3]) == CELL
    boxes: list[tuple[float, ...]] = [
        (-200.0, -200.0, -20.0, 200.0, 200.0, 0.0),
        (-0.5, -200.0, 0.0, 0.5, 200.0, 200.0),
    ]
    span, triangles = (-100.0, 300.0), mesh_triangles(_box_mesh(boxes))
    field = with_view(build_field(triangles, BOX, span), triangles, BOX, span)
    ends = jnp.column_stack([jnp.linspace(60.0, 180.0, 200), jnp.zeros(200), jnp.full(200, 64.0)])

    def through(view: tuple[Any, ...]) -> Any:
        return blast_lines(_grid(field), view, jnp.array([-90.0, 0.0, 2.0]), ends, 280.0)

    assert not np.asarray(through(grid_of(field))).any()
    assert np.asarray(through(view_grid_of(field))).any()
