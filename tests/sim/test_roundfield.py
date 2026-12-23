"""A round goes through the real thickness of a wall, wherever the wall stands and however it is turned."""

from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.materials import NAMES
from mapgen.sim import bullet_pierce, roundfield
from mapgen.sim.bullet_pierce import solid_on_line
from mapgen.sim.hullfield import mesh_triangles
from mapgen.sim.level0env import _pierce_rows
from mapgen.sim.wall_penetration import BRUSH_MATERIAL

GOLDEN = {
    v["name"]: v
    for v in json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text("utf-8"))["values"]
    if v["name"].startswith("pane_share.")
}
WOOD = ord("W")
BRUSH = next(code for code, name in NAMES.items() if name == BRUSH_MATERIAL)
FACES = [
    (0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
    (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5),
]  # fmt: skip
BOX = np.array([-100.0, -100.0, 100.0, 100.0])


def _world(
    *boxes: tuple[float, float, float, float],
    turn: float = 0.0,
    marked: tuple[str, ...] = (),
    material: int = WOOD,
    clip: int = 0,
) -> tuple[tuple[jax.Array, ...], jax.Array]:
    """The field for rounds of a floor and of walls 200 wide (`x0`, `x1`, `z0`, `z1` each), turned by `turn` degrees
    about the vertical axis through the origin. The walls have the marks `marked` of `CollisionMesh`, and the last
    `clip` of them are player clip, whose material is not known."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    points, faces = [], []
    for (x0, x1, z0, z1), wide in [((-400.0, 400.0, -16.0, 0.0), 400.0), *[(b, 100.0) for b in boxes]]:
        faces += [tuple(len(points) + k for k in f) for f in FACES]
        points += [(c * x - s * y, s * x + c * y, z) for z in (z0, z1) for y in (-wide, wide) for x in (x0, x1)]
    marks = {name: np.arange(len(faces)) >= len(FACES) for name in marked}
    codes = np.full(len(faces), material, np.uint8)
    if clip:
        marks["clip_faces"] = np.arange(len(faces)) >= len(faces) - clip * len(FACES)
        codes[marks["clip_faces"]] = 0
    mesh = CollisionMesh(points, faces, face_materials=codes, **marks)
    field = roundfield.round_field(roundfield.round_triangles(mesh), BOX, (-50.0, 300.0))
    return (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin)), jnp.asarray(field.materials)


def _through(
    world: tuple[tuple[jax.Array, ...], jax.Array], turn: float, sides: np.ndarray, height: float
) -> np.ndarray:
    """The way through solid of level lines across the wall, `sides` units off the origin along the wall."""
    c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    ends = [
        np.stack([c * x - s * sides, s * x + c * sides, np.full(len(sides), height)], axis=1) for x in (-60.0, 60.0)
    ]
    lines = jax.vmap(lambda a, b: solid_on_line(*world, a, b, jnp.ones(256))[0])
    return np.asarray(lines(*(jnp.asarray(e, jnp.float32) for e in ends)))


@pytest.mark.parametrize("at", [0.0, 1.5, 3.0, 4.5, 6.0, 7.5])
@pytest.mark.parametrize("thick", [2.0, 4.0, 10.0])
def test_a_line_straight_through_a_wall_takes_its_thickness(thick: float, at: float) -> None:
    way = _through(_world((at, at + thick, 0.0, 128.0)), 0.0, np.linspace(-40.0, 40.0, 9), 50.0)
    assert way == pytest.approx(np.full(9, thick), abs=0.1)


@pytest.mark.parametrize("turn", [20.0, 45.0, 70.0])
def test_lines_through_a_turned_wall_take_its_thickness_on_average(turn: float) -> None:
    way = _through(_world((0.0, 4.0, 0.0, 128.0), turn=turn), turn, np.linspace(-40.0, 40.0, 161), 50.0)
    assert way.min() > 0.0
    assert way.mean() == pytest.approx(4.0, rel=0.03)


def test_a_line_over_a_low_wall_and_under_a_high_one_meets_neither() -> None:
    world = _world((0.0, 4.0, 0.0, 40.0), (0.0, 4.0, 80.0, 128.0))
    assert _through(world, 0.0, np.zeros(1), 60.0).tolist() == [0.0]
    for height in (20.0, 100.0):
        assert _through(world, 0.0, np.zeros(1), height)[0] == pytest.approx(4.0, abs=0.1)


def test_a_wall_over_a_stack_of_boards_has_its_thickness() -> None:
    # Five solids in each cell, as in a frame or a shelf. The hull field has room for four.
    boards = [(0.0, 4.0, 4.0 + 6.0 * k, 7.0 + 6.0 * k) for k in range(3)]
    world = _world(*boards, (0.0, 4.0, 60.0, 128.0))
    assert _through(world, 0.0, np.zeros(1), 90.0)[0] == pytest.approx(4.0, abs=0.1)
    assert _through(world, 0.0, np.zeros(1), 17.5)[0] == pytest.approx(4.0, abs=0.1)
    assert _through(world, 0.0, np.zeros(1), 40.0).tolist() == [0.0]


def test_solids_that_lie_on_each_other_leave_room_for_the_wall_above_them() -> None:
    bricks = [(0.0, 4.0, 5.0 * k, 5.0 * k + 5.0) for k in range(8)]
    world = _world(*bricks, (0.0, 4.0, 60.0, 128.0))
    for height in (22.5, 90.0):
        assert _through(world, 0.0, np.zeros(1), height)[0] == pytest.approx(4.0, abs=0.1)
    assert _through(world, 0.0, np.zeros(1), 50.0).tolist() == [0.0]


def test_a_wall_higher_than_the_field_has_its_thickness_too() -> None:
    assert _through(_world((0.0, 4.0, 0.0, 900.0)), 0.0, np.zeros(1), 50.0)[0] == pytest.approx(4.0, abs=0.1)


@pytest.mark.parametrize(
    ("marked", "shut", "clear"),
    [
        ((), 4.0, 0.0),
        (("glass_faces",), 4.0, 4.0),
        (("glass_faces", "pane_faces"), 0.0, 0.0),
        (("grate_faces",), 0.0, 0.0),
        (("clip_faces",), 0.0, 0.0),
    ],
    ids=["wall", "glass", "pane", "grate", "player_clip"],
)
def test_on_an_open_line_only_glass_that_does_not_break_costs_a_round_power(
    marked: tuple[str, ...], shut: float, clear: float
) -> None:
    grid, codes = _world((2.0, 6.0, 0.0, 128.0), marked=marked)
    line = jnp.array([-60.0, 0.0, 50.0]), jnp.array([60.0, 0.0, 50.0])
    used = [float(solid_on_line(grid, codes, *line, jnp.asarray(c))[1]) for c in roundfield.costs(np.ones(256))]
    assert used == pytest.approx([shut, clear], abs=0.1)


def test_player_clip_stops_a_hull_and_neither_a_round_nor_sight() -> None:
    """A clip brush 4 units thick. The share of its damage that a round keeps behind one was measured in the game."""
    grid, codes = _world((2.0, 6.0, 0.0, 128.0), marked=("clip_faces",), material=BRUSH)
    line = jnp.array([-60.0, 0.0, 50.0]), jnp.array([60.0, 0.0, 50.0])
    costs = roundfield.costs(bullet_pierce.wall_costs())
    curves = tuple(rows[0] for rows in _pierce_rows(["weapon_m4a1"]))
    # The field for rounds holds nothing of the brush, and sight passes it, so the line to a target behind it is open.
    assert _through((grid, codes), 0.0, np.zeros(1), 50.0).tolist() == [0.0]
    used = bullet_pierce.line_use(grid, *line, materials=codes, costs=costs, shut=jnp.bool_(False))
    left = float(bullet_pierce.factor_after(used, 120.0, curves))
    assert left == pytest.approx(float(GOLDEN["pane_share.player_clip.weapon_m4a1.first"]["expected"]))

    corners = [(x, y, z) for z in (0.0, 128.0) for y in (-100.0, 100.0) for x in (2.0, 6.0)]
    mesh = CollisionMesh(corners, FACES, clip_faces=np.ones(len(FACES), np.bool_))
    hull = mesh_triangles(mesh)
    assert len(hull.tri) == len(FACES)
    assert hull.sight is not None
    assert len(hull.sight.tri) == 0


def test_terrain_that_a_player_falls_through_stops_a_round() -> None:
    """A displacement flagged "no hull collision", 40 units over the floor: a hull goes through it, a round does not."""
    points = [(x, y, 40.0) for y in (-100.0, 100.0) for x in (0.0, 60.0)]
    marks = {name: np.ones(2, np.bool_) for name in ("sheet_faces", "no_floor_faces")}
    codes = np.full(2, WOOD, np.uint8)
    mesh = CollisionMesh(points, [(0, 1, 3), (0, 3, 2)], face_materials=codes, **marks)
    hull = mesh_triangles(mesh)
    assert len(hull.tri) == 0
    assert hull.sight is not None
    assert len(hull.sight.tri) == 2
    field = roundfield.round_field(roundfield.round_triangles(mesh), BOX, (-50.0, 300.0))
    grid = jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin)

    def solid(low: float) -> float:
        start, end = jnp.array([20.0, 0.0, 100.0]), jnp.array([40.0, 0.0, low])
        return float(solid_on_line(grid, jnp.asarray(field.materials), start, end, jnp.ones(256))[0])

    assert solid(45.0) == 0.0
    assert solid(0.0) > 30.0


@pytest.mark.parametrize(("shut", "left"), [(True, 0.0), (False, 1.0)])
def test_a_round_stops_at_a_wall_that_only_sight_knows(shut: bool, left: float) -> None:
    """A sheet with no thickness is no solid of the field. A line that is open to sight meets no such wall."""
    grid, codes = _world()
    line = jnp.array([-60.0, 0.0, 50.0]), jnp.array([60.0, 0.0, 50.0])
    costs = roundfield.costs(bullet_pierce.wall_costs())
    used = bullet_pierce.line_use(grid, *line, materials=codes, costs=costs, shut=jnp.bool_(shut))
    curves = tuple(rows[0] for rows in _pierce_rows(["weapon_m4a1"]))
    assert float(bullet_pierce.factor_after(used, 120.0, curves)) == left


@pytest.mark.parametrize("clip_at", [-20.0, 6.0])
def test_player_clip_on_the_line_adds_nothing_to_the_cost_of_a_wall(clip_at: float) -> None:
    walls = [(2.0, 6.0, 0.0, 128.0), (clip_at, clip_at + 8.0, 0.0, 128.0)]

    def cost(count: int) -> float:
        grid, codes = _world(*walls[:count], clip=1 if count == 2 else 0, material=BRUSH)
        line = jnp.array([-60.0, 0.0, 50.0]), jnp.array([60.0, 0.0, 50.0])
        costs = roundfield.costs(bullet_pierce.wall_costs())
        return float(bullet_pierce.line_use(grid, *line, materials=codes, costs=costs, shut=jnp.bool_(True)))

    assert 0.0 < cost(1) < math.inf
    assert cost(2) == cost(1)


def test_two_panes_in_one_cell_are_both_paid() -> None:
    assert _through(_world((0.0, 1.0, 0.0, 128.0), (4.0, 6.0, 0.0, 128.0)), 0.0, np.zeros(1), 50.0)[0] == pytest.approx(
        3.0, abs=0.1
    )


# The panes of the engine runs, by the marks that the collision mesh gives them. A solid brush that looks like a grate
# is a wall. The field leaves out a pane that breaks: `mapgen.sim.breakage.pane_use` charges the first round for it.
# Each pane is 4 units thick and the leaf of the door 8.
PANES: dict[str, tuple[float, tuple[str, ...]]] = {
    "solid_glass": (4.0, ("glass_faces",)),
    "metalgrate_solid": (4.0, ()),
    "player_clip": (4.0, ("clip_faces",)),
    "breakable_glass": (4.0, ("glass_faces", "pane_faces")),
    "closed_door": (8.0, ()),
}


@pytest.mark.parametrize("name", list(GOLDEN))
def test_a_pane_or_a_door_leaves_a_round_what_the_game_measured(name: str) -> None:
    _, kind, weapon, which = name.split(".")
    thick, marked = PANES[kind]
    grid, codes = _world((2.0, 2.0 + thick, 0.0, 128.0), marked=marked, material=BRUSH)
    line = jnp.array([-60.0, 0.0, 50.0]), jnp.array([60.0, 0.0, 50.0])
    # Sight passes glass and player clip, so the line to a target behind them is open.
    costs = roundfield.costs(bullet_pierce.wall_costs())
    shut = kind in {"metalgrate_solid", "closed_door"}
    used = bullet_pierce.line_use(grid, *line, materials=codes, costs=costs, shut=jnp.bool_(shut))
    curves = tuple(rows[0] for rows in _pierce_rows([weapon]))
    left = float(bullet_pierce.factor_after(used, 120.0, curves))
    if (kind, which) == ("breakable_glass", "first"):
        assert left == 1.0
        return
    assert left == pytest.approx(float(GOLDEN[name]["expected"]), abs=float(GOLDEN[name]["tolerance"]))
