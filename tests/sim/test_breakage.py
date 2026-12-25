"""Windows and boards break: what breaks them, where the way is open after that, and that they are whole again in the
next round. Expected values are those of the game's server library and of the engine check in
docs/design/game-mechanics.md."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from srctools.vmf import VMF, Output

import tests.sim.parity_world as world
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import breakage, bullet_pierce, hullfield, jumping, launcher_flight, roundfield
from mapgen.sim.breakage import Breakables, Fact
from mapgen.sim.constants import TICK
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.features import Features
from mapgen.sim.flashlines import flash_shares
from mapgen.sim.hullfield import HullField
from mapgen.sim.hullroutes import with_faces, with_hull_links
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.jaxmotor import motor_state
from mapgen.sim.level0env import _pierce_rows, _wall_ahead
from mapgen.sim.level0hook import Level0Hook, _walls_of
from mapgen.sim.level0tables import map_world
from mapgen.sim.map import SimDoor, SimMap, SimObjective, SimStage, SimZone, Vec3
from mapgen.sim.movement import SPRINT_SPEED
from mapgen.sim.reach import stages_without_route
from mapgen.sim.regions import RegionSource
from mapgen.sim.sightfield import RISE, blast_grid_of, grid_of, solid_grid_of
from tests.sim.hearing_by_hand import HearingByHand, SoundLog
from tests.sim.test_door_walk import GOAL, ROW, START, WALL
from tests.sim.test_field_walls import _with
from tests.sim.test_hullfield import BOX
from tests.sim.test_parity_guard import cases, check

WINDOW, BOARD = world.WINDOW, replace(world.WINDOW, glass=False)
# A shut door in the place of the board, which only an output opens: a shop door of siege.
DOOR = replace(BOARD, kind="door", opening_mode="none")
STAND = 75.0
GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
_source, _field = world.window_yard, world.window_field


def _table(door: SimDoor = WINDOW) -> Breakables:
    table = breakage.breakables_in(_field(door))
    assert table is not None
    grid = _field(door).floors.shape[:2]
    stacked = breakage.stacked([table], (grid[0], grid[1]), breakage.table_size([_source(door).sim]))
    assert stacked is not None
    return jax.tree.map(jnp.asarray, stacked)


def _packed(field: HullField) -> tuple[Any, Any]:
    heights, corner = hullfield.pack_fields(field.floors[None], field.free[None], field.origin[None])
    return jnp.asarray(heights), jnp.asarray(corner[0])


def _after(cause: str, damage: float, door: SimDoor, health: float | None) -> bool:
    """Whether a breakable of `health` is broken after `damage` of `cause`."""
    row = _table(door)
    row = row._replace(health=row.health.at[0, 0].set(jnp.inf if health is None else health))
    taken = breakage.hurt(row, 0, jnp.zeros(row.health.shape[1]), jnp.full(row.health.shape[1], damage), cause)
    return bool(breakage.broken(row, 0, taken)[0])


@pytest.mark.parametrize(
    ("cause", "damage", "health", "breaks"),
    [
        # The engine check: a crate of health 50 stands after one m4a1 round (98) and goes at the second.
        ("bullet", 98.0, 50.0, False),
        ("bullet", 196.0, 50.0, True),
        ("blast", 50.0, 50.0, True),
        ("blast", 49.0, 50.0, False),
        # A thrown grenade does 10 x 1.5.
        ("club", breakage.GRENADE_DAMAGE, 15.0, True),
        ("club", breakage.GRENADE_DAMAGE, 16.0, False),
        ("bullet", 1e6, None, False),
    ],
)
def test_a_breakable_goes_when_its_health_is_used_up(
    cause: str, damage: float, health: float | None, breaks: bool
) -> None:
    assert _after(cause, damage, BOARD, health) is breaks


@pytest.mark.parametrize(("name", "door"), [("breakable_crate", BOARD), ("breakable_window", WINDOW)])
@pytest.mark.parametrize(("measured", "cause", "hits"), [("bullet", "bullet", None), ("explosive", "blast", 1.0)])
def test_the_crate_and_the_window_of_the_game_break_at_the_measured_damage(
    name: str, door: SimDoor, measured: str, cause: str, hits: float | None
) -> None:
    """The damage that broke each, and one hit less, which did not: one m4a1 round, or 1 point of a blast."""
    golden = {row["name"]: row.get("expected") for row in GOLDEN["values"] if row["name"].startswith("breakable.")}
    health, damage = (golden[f"breakable.{name}.{measured}.{k}"] for k in ("health", "damage"))
    # The crate took two rounds, and the window one.
    hit = hits or damage / {"breakable_crate": 2, "breakable_window": 1}[name]
    assert _after(cause, damage, door, health)
    assert not _after(cause, damage - hit, door, health)


@pytest.mark.parametrize("cause", sorted(breakage.FACTORS))
def test_the_first_hit_opens_a_window_of_any_health(cause: str) -> None:
    assert _after(cause, 1.0, WINDOW, 500.0)
    assert not _after(cause, 0.0, WINDOW, 500.0)


def test_a_broken_window_leaves_the_field_of_the_wall_without_it() -> None:
    """The moves near a broken window are those on the yard that never had one, and near a whole one they are not."""
    table, empty = _table(), _packed(_field())
    whole = _packed(_field(WINDOW))
    rng = np.random.default_rng(7)
    starts = np.stack([rng.uniform(WALL - 60, WALL + 60, 400), rng.uniform(ROW - 60, ROW + 60, 400), np.zeros(400)], 1)
    ends = starts + np.concatenate([rng.uniform(-28, 28, (400, 2)), np.zeros((400, 1))], axis=1)

    def ended(field: tuple[Any, Any], start: Any, end: Any) -> Any:
        return hullfield.hull_move_substeps((field[0], None, field[1], 0), start, end, STAND)

    def opened(gone: Any, start: Any, end: Any) -> Any:
        return breakage.move(table, 0, gone, whole, start, end, STAND, ended(whole, start, end))

    a, b = jnp.asarray(starts, jnp.float32), jnp.asarray(ends, jnp.float32)
    without = jax.vmap(lambda s, e: ended(empty, s, e))(a, b)
    closed = jax.vmap(lambda s, e: ended(whole, s, e))(a, b)
    count = table.health.shape[1]
    through = jax.vmap(lambda s, e: opened(jnp.arange(count) == 0, s, e))(a, b)
    assert np.allclose(through, without, atol=1e-3)
    assert not np.allclose(closed, without, atol=1e-3)
    assert np.array_equal(jax.vmap(lambda s, e: opened(jnp.zeros(count, bool), s, e))(a, b), closed)


def test_a_bot_in_the_air_flies_through_a_broken_window_as_if_it_were_never_there() -> None:
    table, empty, whole = _table(), _packed(_field()), _packed(_field(WINDOW))
    rng = np.random.default_rng(8)
    n = 300
    low, high = [WALL - 60, ROW - 60, 0.0], [WALL + 60, ROW + 60, 30.0]
    starts = rng.uniform(low, high, (n, 3))
    ends = starts + np.concatenate([rng.uniform(-28, 28, (n, 2)), np.zeros((n, 1))], axis=1)
    count = table.health.shape[1]
    # Rising after a jump, and falling.
    ways = (
        jnp.asarray(starts, jnp.float32),
        jnp.asarray(ends, jnp.float32),
        jnp.asarray(rng.uniform(-200, 200, n), jnp.float32),
        jnp.zeros(n, bool),
        jnp.full(n, STAND),
        jnp.full(n, TICK),
        jnp.full(n, -jnp.inf),
    )

    def flown(field: tuple[Any, Any], gone: Any = None) -> Any:
        def one(*way: Any) -> Any:
            flight = jumping.fly((field[0], None, field[1], 0), *way[:-1], head=way[-1])
            return flight if gone is None else breakage.fly(table, 0, gone, field, way, flight)

        return jax.vmap(one)(*ways)

    without, closed = flown(empty), flown(whole)
    for new, old in zip(flown(whole, jnp.arange(count) == 0), without, strict=True):
        assert np.allclose(new, old, atol=1e-3)
    assert not np.allclose(closed.position, without.position, atol=1e-3)
    for new, old in zip(flown(whole, jnp.zeros(count, bool)), closed, strict=True):
        assert np.array_equal(new, old)


def test_breakables_side_by_side_need_no_more_sheets_than_one_column_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    """Four boards in a row, each with its end over or under the next: no column holds three, so two sheets are enough.
    They come in an order in which a sheet for each whole board would take three."""
    monkeypatch.setattr(breakage, "_SHEETS", 2)
    row = {n: (-20.0, 40.0 * n - 80.0, 60.0 * (n % 2), 20.0, 40.0 * n - 30.0, 60.0 * (n % 2) + 50.0) for n in range(4)}
    boxes: list[tuple[float, ...]] = [row[n] for n in (0, 3, 1, 2)]
    mesh = _with(boxes)
    doors = tuple(replace(BOARD, entity=n, mins=box[:3], maxs=box[3:]) for n, box in enumerate(boxes, 1))
    sim, triangles, span = replace(_source().sim, doors=doors), hullfield.mesh_triangles(mesh), (-100.0, 300.0)
    whole = hullfield.build_field(triangles, BOX, span)
    table = breakage.breakables_of(sim, mesh, triangles, whole, span)
    assert table is not None
    assert len(table.health) == 4
    held = np.asarray(table.rows)
    assert (held >= 0).sum(axis=-1).max() == 2
    # Every row of the open field stands in exactly one column, and no column has two of one board.
    assert sorted(held[held >= 0]) == list(range(len(table.owner)))
    pairs = held[(held >= 0).all(axis=-1)]
    assert (table.owner[pairs[:, 0]] != table.owner[pairs[:, 1]]).all()


def test_a_line_meets_the_window_that_it_crosses_and_no_other() -> None:
    table = _table()
    start, end = jnp.array([WALL - 100.0, ROW, 50.0]), jnp.array([WALL + 100.0, ROW, 50.0])
    way, enter = breakage.on_line(table, 0, start, end)
    assert float(way[0]) == pytest.approx(2.0, abs=0.05)
    assert float(enter[0]) == pytest.approx(99.0, abs=0.05)
    assert float(way[1:].sum()) == 0.0
    over = jnp.array([0.0, 0.0, 100.0])
    assert float(breakage.on_line(table, 0, start + over, end + over)[0].sum()) == 0.0


@pytest.mark.parametrize("door", [WINDOW, BOARD])
def test_a_round_breaks_what_is_on_its_line_and_nothing_behind_a_wall(door: SimDoor) -> None:
    table, view = _table(door), _field(door).sight
    assert view is not None
    sight = (jnp.asarray(view.solid)[None], jnp.asarray(view.origin))
    intact = jnp.zeros(table.health.shape[1])
    start = jnp.array([WALL - 100.0, ROW, 50.0])

    def hit(yaw: float, reach: float, taken: Any = intact, fires: bool = True) -> bool:
        ahead = jnp.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0.0], jnp.float32)
        return bool(breakage.shot(table, 0, taken, jnp.bool_(fires), start, ahead, reach, sight)[0])

    assert hit(0.0, 500.0)
    assert not hit(0.0, 500.0, fires=False)
    assert not hit(180.0, 500.0)
    # A swing of a knife does not reach it, and what is broken is not there.
    assert not hit(0.0, 60.0)
    assert not hit(0.0, 500.0, taken=intact.at[0].set(jnp.inf))
    # The wall beside the doorway hides it.
    beside = jnp.array([WALL - 60.0, ROW + 100.0, 50.0])
    ahead = jnp.array([1.0, -0.9, 0.0]) / np.hypot(1.0, 0.9)
    assert not bool(breakage.shot(table, 0, intact, jnp.bool_(True), beside, ahead, 500.0, sight)[0])


def test_a_blast_breaks_a_window_and_stops_at_it() -> None:
    """The damage falls in a line to the radius (as for a player) and is 0 for a window that a wall hides. The blast
    that breaks a window does not reach the place behind it, and the next one does."""
    table, field = _table(), _field(WINDOW)
    assert field.sight is not None
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))
    view = (jnp.asarray(field.sight.solid), jnp.asarray(field.sight.origin))
    intact = jnp.zeros(table.health.shape[1])

    def lost(x: float, y: float, taken: Any = intact, goes: bool = True) -> float:
        at = jnp.array([x, y, 56.0])
        found = breakage.blasted(table, taken, jnp.bool_(goes), at, 400.0, 100.0, 400.0, (grid, view))
        assert float(found[1:].sum()) == 0.0
        return float(found[0])

    assert lost(WALL - 101.0, ROW) == pytest.approx(100.0 * (1.0 - 100.0 / 400.0), abs=0.5)
    assert lost(WALL - 101.0, ROW, goes=False) == 0.0
    assert lost(WALL - 101.0, ROW, taken=intact.at[0].set(jnp.inf)) == 0.0
    # From far along the wall the line to the middle of the window runs through the wall. In the open it would lose 25.
    assert lost(WALL - 11.0, ROW + 300.0) == 0.0
    start = jnp.array([WALL - 101.0, ROW, 56.0])
    ends = jnp.array([[WALL + 50.0, ROW, 56.0], [WALL - 150.0, ROW, 56.0]])
    assert breakage.crossed(table, 0, intact, start, ends)[0].tolist() == [True, False]
    broken = intact.at[0].set(jnp.inf)
    assert not np.asarray(breakage.crossed(table, 0, broken, start, ends)).any()


def test_a_window_makes_a_sound_behind_it_quieter_until_it_breaks() -> None:
    field, table = _field(WINDOW), _table()
    ear, sound = jnp.array([[WALL - 60.0, ROW, 60.0]]), jnp.array([[WALL + 60.0, ROW, 60.0]])
    batch: Any = SimpleNamespace(
        _eyes=lambda _: ear,
        _sight_grid=grid_of(field),
        _blast_grid=blast_grid_of(field, panes=False),
        _breaking=table,
    )
    batch.no_wall = functools.partial(JaxBatch.no_wall, batch)
    batch._past_boards = functools.partial(JaxBatch._past_boards, batch)

    def muffled(taken: float) -> bool:
        state = {"area_index": jnp.zeros(1, int), "breaking_taken": jnp.full(table.health.shape[1], taken)}
        return bool(JaxBatch.muffled(batch, state, sound, None)[0, 0])

    assert muffled(0.0)
    assert not muffled(np.inf)


@pytest.mark.parametrize("level", [1, 2])
def test_the_rounds_of_a_bot_break_the_window_between_it_and_its_target(
    level: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(world, "field_of", lambda _: _field(WINDOW))
    source = _source(WINDOW)
    env = world.level1_env(source, START) if level == 1 else world.level2_env(source, START, GOAL)
    core = {name: jnp.asarray(leaf[0]) for name, leaf in env.batch.state.items()}
    assert core["breaking_taken"].tolist() == [0.0] * len(core["breaking_taken"])
    behind = jnp.asarray([START, GOAL], jnp.float32)
    core = {**core, "positions": behind, "eye_z": behind[:, 2]}
    reach = jnp.full(2, 5000.0)

    def broken(targets: list[int], reach: Any = reach) -> bool:
        return bool(env.batch.broken(env.batch._shots_break(core, jnp.asarray(targets), reach))[0])

    assert broken([1, -1])
    assert broken([-1, 0])
    assert not broken([-1, -1])
    assert not broken([1, -1], jnp.full(2, 50.0))


@pytest.mark.parametrize("level", [1, 2])
def test_a_round_flies_where_a_board_broke_and_meets_the_wall_beside_it(
    level: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(world, "field_of", lambda _: _field(BOARD))
    source = _source(BOARD)
    env = world.level1_env(source, START) if level == 1 else world.level2_env(source, START, GOAL)
    core = {name: jnp.asarray(leaf[0]) for name, leaf in env.batch.state.items()}

    def open_line(pair: tuple[Any, Any], taken: float) -> bool:
        places = jnp.asarray(pair, jnp.float32)
        state = {
            **core,
            "positions": places,
            "eye_z": places[:, 2],
            "breaking_taken": jnp.full_like(core["breaking_taken"], taken),
        }
        return bool(env.batch.shot_lines(state)[0, 1])

    through, beside = world.BOARD_PAIRS
    assert not open_line(through, 0.0)
    assert open_line(through, np.inf)
    assert not open_line(beside, np.inf)


@pytest.mark.parametrize("which", ["first", "later"])
@pytest.mark.parametrize("weapon", ["weapon_m4a1", "weapon_m9"])
def test_the_round_that_breaks_a_pane_keeps_what_the_game_measured(weapon: str, which: str) -> None:
    """Behind a pane 4 units thick."""
    source = world.walled_yard(4.0, glass=True, breaks=True)
    table = jax.tree.map(jnp.asarray, breakage.of_field(world.field_of(source)))
    start, end = (jnp.asarray(p) for p in world.WALL_SHOT)
    taken = jnp.full(table.health.shape[1], 0.0 if which == "first" else jnp.inf)
    costs = roundfield.costs(bullet_pierce.wall_costs())[0]
    used = breakage.pane_use(table, 0, taken, start, end, costs)
    left = bullet_pierce.factor_after(used, 120.0, tuple(rows[0] for rows in _pierce_rows([weapon])))
    golden = next(v for v in GOLDEN["values"] if v["name"] == f"pane_share.breakable_glass.{weapon}.{which}")
    assert float(left) == pytest.approx(golden["expected"], abs=golden["tolerance"])


@pytest.mark.parametrize("level", world.LEVELS)
def test_a_bot_walks_through_a_broken_window_and_not_through_a_whole_one(level: str) -> None:
    assert world.window_walk(level, broken=False) < WALL
    assert world.window_walk(level, broken=True) > WALL + 24.0


@pytest.mark.parametrize("level", world.LEVELS)
def test_a_broken_board_no_longer_hides_who_is_behind_it(level: str) -> None:
    # The first pair has the board between them, the second the wall beside it.
    assert world.board_sight(level, broken=False) == 0.0
    assert world.board_sight(level, broken=True) == 1.0


@pytest.mark.parametrize(("rule", "level"), cases(("window_walk", "sight_board", "shot_damage_through_pane")))
def test_a_level_gives_the_outcome_level_0_gives_for_the_same_situation(rule: str, level: str) -> None:
    check(rule, level)


def test_a_rocket_flies_through_a_broken_window_and_not_through_a_whole_one() -> None:
    table, rects = _table(), np.array([[0.0, 0.0, 400.0, 400.0]], np.float32)

    def stops_at(taken: float) -> float:
        _, point, *_ = launcher_flight.fly(
            jnp,
            jnp.array([WALL - 100.0, ROW, 60.0]),
            jnp.array([1.0, 0.0, 0.0]),
            jnp.array([1000.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0]),
            0,
            jnp.asarray(rects),
            jnp.zeros((1, 4)),
            jnp.ones((1, 1), bool),
            jnp.asarray(launcher_flight.flight_times(), jnp.float32),
            jax.tree.map(jnp.asarray, launcher_flight.area_grid(rects)),
            solid=solid_grid_of(_field(WINDOW)),
            passed=breakage.opened(table, 0, jnp.full(table.health.shape[1], taken)),
        )
        return float(point[0])

    assert WALL - 24.0 < stops_at(0.0) <= WALL
    assert stops_at(np.inf) > WALL + 48.0


def test_a_window_that_breaks_is_heard_once_by_everybody_near_it() -> None:
    table = _table()
    whole = np.zeros((1, table.health.shape[1]), np.float32)
    broken = whole.copy()
    broken[0, 0] = np.inf
    # Only the state of the breakables is read.
    env: Any = SimpleNamespace(batch=SimpleNamespace(state={"breaking_taken": whole}), _broken=None)
    read = functools.partial(HearingByHand._breaking_sounds, env, table)
    assert not read().made.any()
    env.batch.state["breaking_taken"] = broken
    sounds = read()
    assert np.flatnonzero(sounds.made[0]).tolist() == [0]
    assert not read().made.any(), "it breaks once"
    # Volume 0.70 at 75 dB by the client's gain rule, down to the gain at which a footstep is last heard.
    assert sounds.reach[0, 0] == pytest.approx(975.0, abs=15.0)
    # One bot is 900 units from the window and one is 1100. The bot nearest to it broke it and hears it too.
    window = np.asarray(table.centre[0, 0])
    places = window + np.array([[[10.0, 0.0, 0.0], [900.0, 0.0, 0.0], [1100.0, 0.0, 0.0]]])
    log = SoundLog(1, 3, jax.random.PRNGKey(0))
    heard = log.hear(sounds, tick=1, positions=places, alive=np.ones((1, 3), bool))
    assert heard[0, :, 0].tolist() == [True, True, False]


def test_the_breaking_of_a_board_makes_no_sound_that_is_known() -> None:
    table = _table(BOARD)
    state = {"breaking_taken": np.full((1, table.health.shape[1]), np.inf, np.float32)}
    env: Any = SimpleNamespace(batch=SimpleNamespace(state=state), _broken=None)
    assert not HearingByHand._breaking_sounds(env, table).made.any()


def test_an_exported_map_without_its_file_plays_with_whole_windows_and_says_so_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    source = _source(WINDOW)
    assert source.mesh is not None
    for _ in range(2):
        # A mesh of its own: the facts are kept by mesh.
        mesh = CollisionMesh(
            source.mesh.vertices,
            source.mesh.faces,
            glass_faces=source.mesh.glass_faces,
            pane_faces=source.mesh.pane_faces,
        )
        with pytest.raises(breakage.BreakageError, match="missing"):
            breakage.with_exported_facts(source.sim, mesh, tmp_path, "yard")
        read = breakage.with_exported_facts(source.sim, mesh, tmp_path, "yard", allow_stale=True)
        assert read.pane_faces.any()
        field = map_world(source.sim, read).hull_field
        assert field is not None
        assert breakage.breakables_in(field) is None
    assert caplog.text.count("nothing on this map breaks") == 1


def _of_health(health: float | None) -> HullField:
    """The field of the yard with a window of `health` (None: nothing breaks it)."""
    source = _source(WINDOW)
    assert source.mesh is not None
    marks = {"glass_faces": source.mesh.glass_faces, "pane_faces": source.mesh.pane_faces}
    mesh = CollisionMesh(source.mesh.vertices, source.mesh.faces, **marks)
    mesh = breakage.with_facts(source.sim, mesh, {WINDOW.entity: Fact(health, True)})
    field = map_world(source.sim, mesh).hull_field
    assert field is not None
    return field


def test_the_field_for_rounds_and_the_breakables_agree_on_which_glass_breaks() -> None:
    breaks, never = _of_health(5.0), _of_health(None)
    # Glass that never breaks takes power from every round. A pane that breaks is in the table of breakables instead.
    assert breakage.breakables_in(breaks) is not None
    assert breakage.breakables_in(never) is None
    for field, clear in ((breaks, False), (never, True)):
        rounds = roundfield.solids_of(field)
        assert rounds is not field, "the field for rounds is lost"
        assert roundfield.has_clear(rounds) is clear


def test_the_file_of_a_map_belongs_to_one_mesh(tmp_path: Path) -> None:
    mesh, out = tmp_path / "a.simmesh.npz", tmp_path / f"a{breakage.SUFFIX}"
    mesh.write_bytes(b"one")
    facts = {4: Fact(5.0, True), 9: Fact(None, False), 12: Fact(None, False, 3)}
    breakage.write_facts(facts, mesh, out)
    assert breakage.read_facts(out, mesh) == facts
    assert json.loads(out.read_text())["mesh_sha256"] == breakage.mesh_digest(mesh)
    older = tmp_path / "older"
    older.write_text(json.dumps(json.loads(out.read_text()) | {"version": 3}))
    with pytest.raises(breakage.BreakageError, match="version 3"):
        breakage.read_facts(older, mesh)
    assert breakage.read_facts(older, mesh, allow_stale=True) == facts
    mesh.write_bytes(b"two")
    with pytest.raises(breakage.BreakageError):
        breakage.read_facts(out, mesh)
    with pytest.raises(breakage.BreakageError):
        breakage.read_facts(tmp_path / "none", mesh)


# -- walls that the map breaks when an objective is taken ------------------


@functools.cache
def _objective_wall(
    door: SimDoor = BOARD, slide: tuple[float, float, float] | None = None
) -> tuple[RegionSource, HullField]:
    """The yard with a board or a door in its doorway that the first objective takes away, and nothing else does."""
    source = _source(door)
    assert source.mesh is not None
    mesh = CollisionMesh(source.mesh.vertices, source.mesh.faces)
    mesh = breakage.with_facts(source.sim, mesh, {door.entity: Fact(None, False, 0, slide=slide)})
    field = map_world(source.sim, mesh).hull_field
    assert field is not None
    return RegionSource(source.sim, mesh), field


def test_the_outputs_of_an_objective_name_the_walls_that_it_breaks() -> None:
    """An output reaches every entity of its name: the wall of revolt is five brushes of one name."""
    vmf = VMF()
    wall = [vmf.create_ent("func_breakable", targetname=name) for name in ("Block", "Block", "roof_1", "crate")]
    point, cache = vmf.create_ent("point_controlpoint", targetname="cp3"), vmf.create_ent("obj", targetname="Cache_B")
    point.add_out(Output("OnCapturedBySecurity", "Block", "Break"))
    cache.add_out(Output("OnDestroyed", "roof*", "Break"), Output("OnDestroyed", "crate", "Kill"))
    at = {id(e): i for i, e in enumerate(vmf.entities)}
    found = breakage.walls_of_objectives(vmf, [(), ("cp3",), ("cache_b", "cache_b_zone")])
    assert found == {at[id(wall[0])]: 1, at[id(wall[1])]: 1, at[id(wall[2])]: 2}


def test_the_outputs_of_an_objective_name_the_doors_that_it_opens() -> None:
    """The three outputs of siege's fifth point open five doors, each name some seconds after the capture."""
    vmf = VMF()
    shops = [vmf.create_ent("func_door", targetname=f"GR_Doors_Shop{k}") for k in (1, 3, 2, 1, 2)]
    other = [vmf.create_ent("func_door", targetname="gate"), vmf.create_ent("prop_door_rotating", targetname="house")]
    point = vmf.create_ent("point_controlpoint", targetname="cp_5")
    point.add_out(*(Output("OnCapturedBySecurity", f"GR_Doors_Shop{k}", "Open", delay=k) for k in (1, 2, 3)))
    point.add_out(Output("OnCapturedBySecurity", "gate", "Close"), Output("OnCapturedBySecurity", "house", "Open"))
    at = {id(e): i for i, e in enumerate(vmf.entities)}
    assert breakage.walls_of_objectives(vmf, [("cp_4",), ("CP_5",)]) == {at[id(d)]: 1 for d in shops}
    assert not {at[id(d)] for d in other} & set(breakage.walls_of_objectives(vmf, [("cp_5",)]))


def test_the_capture_opens_a_door_in_its_own_round_for_rounds_and_for_sight() -> None:
    source, field = _objective_wall(DOOR)
    env = world.level2_env(source, START, GOAL, field=field, rounds=2)
    batch = env.batch
    waits = np.asarray(batch.breaking.falls[0]) == 0
    assert waits.sum() == 1
    taken = np.asarray(batch.state["breaking_taken"]).copy()
    # The objective of the second round is taken.
    taken[1, waits] = np.inf
    places = np.asarray(batch.state["positions"]).copy()
    through, beside = world.BOARD_PAIRS
    places[:] = np.asarray(through, np.float32)
    batch.state |= {"positions": places, "breaking_taken": taken}
    seen = batch.eyes_to_floor(np.full((2, 1, 3), (WALL + 60.0, ROW, 0.0), np.float32))
    assert seen is not None
    assert np.asarray(seen)[:, 0, 0].tolist() == [False, True]

    def open_line(r: int, pair: tuple[Any, Any]) -> bool:
        core = {name: jnp.asarray(leaf[r]) for name, leaf in batch.state.items()}
        at = jnp.asarray(pair, jnp.float32)
        return bool(batch.shot_lines({**core, "positions": at, "eye_z": at[:, 2]})[0, 1])

    assert [open_line(r, through) for r in range(2)] == [False, True]
    assert [open_line(r, beside) for r in range(2)] == [False, False]


def test_a_door_that_no_objective_opens_stays_a_wall() -> None:
    source = _source(DOOR)
    assert source.mesh is not None
    mesh = CollisionMesh(source.mesh.vertices, source.mesh.faces)
    field = map_world(source.sim, breakage.with_facts(source.sim, mesh, {})).hull_field
    assert breakage.breakables_in(field) is None


def _door_link(sim: SimMap) -> tuple[int, int]:
    """The link of the yard through its doorway, by the areas on both sides of the wall."""
    beside = [
        (e.source, e.target)
        for e in sim.edges
        if all(abs(_centre(sim, a)[1] - ROW) < 64.0 for a in (e.source, e.target))
        and _centre(sim, e.source)[0] < WALL < _centre(sim, e.target)[0]
    ]
    assert beside
    return beside[0]


def _centre(sim: SimMap, area: int) -> Vec3:
    return next(a.center for a in sim.areas if a.id == area)


def test_the_routes_lead_through_a_door_from_the_stage_after_its_objective_on() -> None:
    source = _source(DOOR)
    assert source.mesh is not None
    link = _door_link(source.sim)
    zone = SimZone("attack", 2, (_centre(source.sim, link[0]),), (link[0],))
    goal = SimObjective("capture_zone", _centre(source.sim, link[1]), (link[1],))
    sim = with_hull_links(
        replace(source.sim, stages=tuple(SimStage(i, goal, zone, None) for i in range(3))), source.mesh
    )
    assert link in sim.blocked_links, "the hull walks through the shut door"
    facts = breakage.with_door_links(sim, source.mesh, {DOOR.entity: Fact(None, False, 1)})
    assert link in facts[DOOR.entity].links
    mesh = CollisionMesh(source.mesh.vertices, source.mesh.faces)
    marked = breakage.with_objective_walls(sim, breakage.with_facts(sim, mesh, facts))
    played = Features(doors=DoorFeatures(doors=True, glass_blocks=True)).play_map(marked)
    assert [link in s.opened_links for s in played.stages] == [False, False, True]
    at = {a.id: i for i, a in enumerate(played.areas)}
    direct = next(i for i, e in enumerate(played.edges) if (e.source, e.target) == link)
    first = [played.stage_next_hops([link[1]], stage)[0][0, at[link[0]]] for stage in range(3)]
    assert [int(f) == direct for f in first] == [False, False, True]
    toward = [walks[0][at[link[0]]] for walks in map(played.objective_walks, range(3)) if walks is not None]
    assert [int(f) == direct for f in toward] == [False, False, True]
    assert [link in played.graph(stage=stage).edges for stage in range(3)] == [False, False, True]


def test_doors_that_are_not_in_the_mesh_are_no_silent_result() -> None:
    """The five shop doors of siege once stood at the origin of the map: their boxes were empty and the way open. The
    route is shut by the door's box now, so its links still open with the objective, and the lost faces are told."""
    source = _source(DOOR)
    assert source.mesh is not None
    link = _door_link(source.sim)
    crossed = replace(DOOR, crossings=(link,))
    shut = with_hull_links(replace(source.sim, doors=(crossed,)), source.mesh)
    waits = {DOOR.entity: Fact(None, False, 0)}
    assert breakage.faults(shut, source.mesh, breakage.with_door_links(shut, source.mesh, waits)) == []
    assert len(breakage.faults(shut, source.mesh, waits)) == 1, "the doors open no link"
    empty = with_faces(source.mesh, ~breakage._faces_of(source.mesh, DOOR))
    bare = with_hull_links(replace(source.sim, doors=(crossed,)), empty)
    facts = breakage.with_door_links(bare, empty, waits)
    assert link in facts[DOOR.entity].links
    (reason,) = breakage.faults(bare, empty, facts)
    assert "no face of the door" in reason
    assert len(breakage.faults(bare, empty, waits)) == 2, "no face, and no link either"


def test_the_links_of_a_door_come_back_from_its_file(tmp_path: Path) -> None:
    mesh = tmp_path / "yard.simmesh.npz"
    mesh.write_bytes(b"mesh")
    facts = {3: Fact(None, False, 5, ((7, 9), (9, 7))), 4: Fact(5.0, True)}
    breakage.write_facts(facts, mesh, tmp_path / "yard.simbreaks.json")
    assert breakage.read_facts(tmp_path / "yard.simbreaks.json", mesh) == facts


def test_no_damage_breaks_a_wall_that_waits_for_its_objective() -> None:
    table = _table(BOARD)
    waits = table._replace(falls=table.falls.at[0, 0].set(2))
    count = table.health.shape[1]
    for cause in breakage.FACTORS:
        hit = jnp.full(count, 1e6)
        assert bool(breakage.broken(table, 0, breakage.hurt(table, 0, jnp.zeros(count), hit, cause))[0])
        assert not bool(breakage.broken(waits, 0, breakage.hurt(waits, 0, jnp.zeros(count), hit, cause))[0])


def test_a_wall_goes_with_its_objective_also_when_a_round_leaves_stages_out() -> None:
    """The third objective (stage 2) breaks the wall. A stage of the training plays only the capture zones."""

    def stage(index: int, kind: str, x: float) -> SimStage:
        return SimStage(index, SimObjective(kind, (x, 0.0, 0.0), (1,)), None, None)

    game = [stage(0, "capture_zone", 0.0), stage(1, "capture_zone", 1.0), stage(2, "cache", 2.0)]
    game.append(stage(3, "capture_zone", 3.0))
    places = tuple((s.objective.kind, s.objective.position) for s in game if s.objective is not None)
    falls = np.array([2, -1], np.int32)
    whole = breakage.fallen_at(falls, places, game)
    assert whole[:, :, 0].tolist() == [[False, False], [False, False], [False, True], [True, True]]
    zones = [replace(s, index=i) for i, s in enumerate(game) if s.objective is not None and s.objective.kind != "cache"]
    zones = [replace(s, index=i) for i, s in enumerate(zones)]
    part = breakage.fallen_at(falls, places, zones)
    assert part[:, :, 0].tolist() == [[False, False], [False, False], [True, True]]
    assert not whole[:, :, 1].any()
    assert not part[:, :, 1].any()


def test_the_taken_objective_opens_the_wall_for_the_rest_of_the_round_and_no_longer() -> None:
    """Level 2's attacker stands in the zone of the first objective and takes it; the wall stands until then."""
    source, field = _objective_wall()
    env = world.level2_env(source, START, START, field=field)
    waits = np.asarray(env.batch.breaking.falls[0]) == 0
    assert waits.sum() == 1
    done = 0
    for _ in range(600):
        env.tick()
        state = env.batch.state
        gone, done = np.isinf(np.asarray(state["breaking_taken"])[0]), int(np.asarray(state["stages_done"])[0])
        assert bool(gone[waits][0]) == (done > 0)
        if done:
            break
    assert done == 1, "the objective was not taken"
    fresh = world.level2_env(source, START, START, field=field)
    assert not np.asarray(fresh.batch.state["breaking_taken"]).any()


@pytest.mark.parametrize("door", [BOARD, DOOR], ids=["wall", "door"])
@pytest.mark.parametrize("level", world.LEVELS)
def test_a_fallen_wall_is_open_at_each_level_and_a_standing_one_is_not(level: str, door: SimDoor) -> None:
    source, field = _objective_wall(door)
    assert world.doorway_walk(level, source, field, broken=False) < WALL
    assert world.doorway_walk(level, source, field, broken=True) > WALL + 24.0


def test_a_link_across_a_wall_stays_only_where_an_objective_has_no_other_way() -> None:
    """Until the wall is gone a bot that takes the link stands before it. The only entrance to the fifth objective of
    sinjar is such a wall; on revolt every objective has another way."""
    source, _ = _objective_wall()
    assert source.mesh is not None
    edge = source.sim.edges[0]
    centre = {a.id: a.center for a in source.sim.areas}
    door = replace(BOARD, crossings=((min(edge.source, edge.target), max(edge.source, edge.target)),))
    stage = SimStage(
        0,
        SimObjective("capture_zone", centre[edge.target], (edge.target,)),
        SimZone("attack", 2, (centre[edge.source],), (edge.source,)),
        None,
    )
    around = replace(source.sim, doors=(door,), stages=(stage,))
    only = replace(around, edges=(edge,))
    features = Features(doors=DoorFeatures(doors=True, glass_blocks=True))
    for sim, unmarked, marked in ((around, False, False), (only, False, True)):
        assert (edge in features.play_map(sim).edges) is unmarked
        walled = breakage.with_objective_walls(sim, source.mesh)
        played = features.play_map(walled)
        assert edge in played.edges
        assert ((edge.source, edge.target) not in played.blocked_links) is marked
        assert played.doors == walled.doors
        # From every area, not only from the spawns: whoever would stop at the standing wall has no other way.
        assert breakage.ways_into_walls(played, {BOARD.entity: 0})[0][1] == 0
    assert stages_without_route(features.play_map(around)) == ()
    # With the link left in the graph for the whole round, bots would stop at the wall although they could go round it.
    assert breakage.ways_into_walls(around, {BOARD.entity: 0})[0][1] > 0
    assert breakage.ways_into_walls(around, {})[0] == (0, 0)


# -- who still takes the opening for a wall --------------------------------


def _taken(table: Breakables, gone: bool) -> Any:
    return jnp.full(table.health.shape[1], jnp.inf if gone else 0.0, jnp.float32)


@pytest.mark.parametrize("level", ["level0", "hook"])
def test_a_bot_that_looks_through_the_opening_keeps_its_gun_up(level: str) -> None:
    """A gun goes down before a wall. The first bot has the board 20 units before it, the second the wall beside it."""
    field, table = _field(BOARD), _table(BOARD)
    solid, origin = grid_of(field)
    bots = [motor_state((WALL - 20.0, y, 0.0))._replace(weapon_ready_at=jnp.float32(0.0)) for y in (ROW, ROW + 80.0)]

    def lowered(gone: bool) -> list[bool]:
        taken = _taken(table, gone)
        if level == "level0":
            state: Any = SimpleNamespace(
                sight_solid=solid[None], sight_origin=origin, map_id=jnp.int32(0), wall_reach=40.0, gun=None,
                has_hull=jnp.bool_(True), breaking=table, breaking_taken=taken,
            )  # fmt: skip
            return [bool(_wall_ahead(state, bot)) for bot in bots]
        hook: Any = SimpleNamespace(_walls=_walls_of(field), switches=SimpleNamespace(weapon_reach=40.0))
        motors = jax.tree.map(lambda *leaves: jnp.stack(leaves), *bots)
        found = Level0Hook._wall_ahead(hook, motors, jnp.zeros(2), table, {"breaking_taken": taken})
        return np.asarray(found).tolist()

    assert lowered(gone=False) == [True, True]
    assert lowered(gone=True) == [False, True]


def test_a_flash_blinds_through_the_opening_and_not_through_the_board() -> None:
    env = world.level2_env(_source(BOARD), START, GOAL, field=_field(BOARD))
    batch, table = env.batch, _table(BOARD)
    grid, view = batch._hull_grid, batch._flash_grid
    flash = jnp.array([WALL - 60.0, ROW, 12.0])
    eyes = jnp.array([[WALL + 60.0, ROW, 64.0], [WALL + 60.0, ROW + 80.0, 64.0]])
    feet = eyes - jnp.array([0.0, 0.0, 64.0])

    def share(gone: bool) -> list[float]:
        def past(start: Any, ends: Any) -> Any:
            up = jnp.array([0.0, 0.0, RISE])
            taken = _taken(table, gone)
            return jax.vmap(lambda end: breakage.past_boards(table, 0, taken, start + up, end, view))(ends)

        solid = jnp.ones(2, jnp.bool_)
        found = flash_shares(grid, view, flash, eyes, feet, jnp.full(2, STAND), solid, 1000.0, past)
        return np.asarray(found).tolist()

    assert share(gone=False)[0] == 0.0
    assert share(gone=True)[0] == 1.0
    assert share(gone=True)[1] < 1.0


def test_a_thing_on_the_floor_is_seen_through_the_opening() -> None:
    env = world.level2_env(_source(BOARD), START, GOAL, field=_field(BOARD))
    state = env.batch.state
    place = np.asarray(state["positions"]).copy()
    place[0, 0] = (WALL - 60.0, ROW, 0.0)
    state["positions"] = place
    thing = np.array([[[WALL + 60.0, ROW, 0.0]]], np.float32)
    shape = np.asarray(state["breaking_taken"]).shape
    for gone in (False, True):
        state["breaking_taken"] = np.full(shape, np.inf if gone else 0.0, np.float32)
        seen = env.batch.eyes_to_floor(thing)
        assert seen is not None
        assert bool(seen[0, 0, 0]) is gone


def test_a_door_of_an_objective_slides_up_after_its_delay_and_its_lip_stays_shut() -> None:
    """A door 112 high with a lip of 24 starts 0.5 s after the capture and rises 30 units a second, 88 in all. A body
    passes under it once its stance fits, a line under its bottom edge, and nothing through the lip."""
    source, field = _objective_wall(DOOR, slide=(0.5, 30.0, 24.0))
    rows = breakage.breakables_in(field)
    assert rows is not None
    stacked = breakage.stacked([rows], field.floors.shape[:2], breakage.table_size([source.sim]))
    assert stacked is not None
    table = jax.tree.map(jnp.asarray, stacked)
    door = jnp.arange(table.health.shape[1]) == 0
    taken = jnp.zeros(door.shape)
    lifts = []
    for _ in range(round(5.0 / TICK)):
        taken = breakage.slid(table, 0, taken, door, TICK)
        lifts.append(float(breakage.opening(table, 0, taken)[0]))
    assert lifts[round(0.5 / TICK)] == pytest.approx(0.0, abs=30.0 * TICK)
    assert lifts[round(1.5 / TICK)] == pytest.approx(30.0, abs=30.0 * TICK)
    assert lifts[-1] == pytest.approx(88.0, abs=1e-3)
    whole = _packed(field)
    # A move of one tick at a sprint: a longer one could end clear behind a board 2 units thick.
    start = jnp.asarray((WALL - 40.0, ROW, 0.0), jnp.float32)
    step = jnp.asarray((SPRINT_SPEED * TICK, 0.0, 0.0), jnp.float32)

    def walked(lift: float) -> float:
        gone, at = jnp.where(door, lift, 0.0), start
        for _ in range(4):
            shut = hullfield.hull_move_substeps((whole[0], None, whole[1], 0), at, at + step, STAND)
            at = breakage.move(table, 0, gone, whole, at, at + step, STAND, shut)
        return float(at[0])

    assert walked(0.0) < WALL
    assert walked(STAND - 8.0) < WALL
    assert walked(88.0) == pytest.approx(float(start[0] + 4 * step[0]), abs=1e-3)

    def seen(lift: float, height: float) -> bool:
        line = [jnp.asarray((WALL + side, ROW, height), jnp.float32) for side in (-48.0, 48.0)]
        state = jnp.where(door, table.health[0] + lift, 0.0)
        return bool(breakage.past_boards(table, 0, state, line[0], line[1], grid_of(field)))

    assert not seen(0.0, 40.0)
    assert not seen(30.0, 60.0)
    assert seen(60.0, 40.0)
    assert not seen(88.0, 100.0)
