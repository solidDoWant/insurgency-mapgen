"""Each function that asks the map's geometry what stops something says which something it means.

A pane, a fence and a wall do not stop the same things: people see through glass and cannot throw through it. So a
function that casts at the collision mesh, or reads a field or a table made from it, has an entry in `READERS` with the
word of its question. A new reader without an entry fails by name, and an entry whose reader is gone fails too.

The second test asks each reader's question of a world with a wall, a pane and a grate, and expects the answer of its
word. A strict expected failure names the lane that owes the fix: the fix has to take the name away.

Not listed: `floor_below`, `inside_solid` and the hull moves (`hull_*`, `body_fits`). They are about where a body
stands, which is the same for all solids."""

from __future__ import annotations

import ast
import copy
import functools
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import (
    bipod,
    bullet_pierce,
    explosives,
    hullfield,
    jaxdrops,
    jaxstock,
    launcher_flight,
    level0env,
    rays,
    roundfield,
    sightfield,
)
from mapgen.sim.hullfield import HullField, build_field, mesh_triangles
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.jaxmotor import motor_state
from mapgen.sim.level0hook import Level0Hook, _walls_of
from mapgen.sim.map import SimMap, visibility_matrix
from mapgen.sim.regions import RegionSource
from tests.sim.test_hull_clip import _box_mesh
from tests.sim.test_reach import _area

ROOT: Final = Path(__file__).parents[2]
# What each thing passes. Nothing passes a wall.
PASSES: Final[dict[str, frozenset[str]]] = {
    "view": frozenset({"pane", "grate"}),
    "walk": frozenset(),
    # A pane costs a round damage, so it is on the round's way. This is glass that no round breaks (`_fixed_glass`).
    "bullet": frozenset({"grate"}),
    "blast": frozenset({"grate"}),
    # What makes a sound quieter in the client: solids and windows.
    "sound": frozenset({"grate"}),
    # A grenade, a rocket, the barrel of a gun, a hand that reaches for an item. Not a knife: its swing breaks a pane
    # and goes on to the player behind it (measured in the engine).
    "thing": frozenset(),
    # The line that must be free ahead of a bipod, and what it rests on (`CINSWeapon::CanBipod`: solid and window).
    "bipod": frozenset({"grate"}),
}
# The functions, fields and tables that answer for the geometry.
WATCHED: Final = frozenset({
    "visible_many", "walkable_many", "first_hits", "open_many", "ray_sees_pairs", "grid_sees", "grid_sees_many",
    "with_ray_visibility", "ray_visibility", "_vis", "sees_area", "items_in_sight", "point_sight", "no_wall", "muffled",
    "grid_of",
    "_sight_grid", "view_grid_of", "_flash_grid", "_blast_grid", "blast_grid_of",
    "_solid_grid", "solid_grid_of", "solid_at", "line_clear", "lines_clear", "eye_line_clear", "sight_clear",
    "sight_solid", "hull_sight", "hull_sights", "blast_lines", "walls_on_line", "line_use", "link_passable",
    "rays.cast", "rays.recast", "JaxExplosives._sight", "hand_reaches",
})  # fmt: skip
# These two files hold the answers, not the questions.
ANSWERS: Final = frozenset({"geometry/collision.py", "sim/sightfield.py"})
# A reader that only makes, keeps, copies, stores or hands on a table or a field; who reads it has an entry.
HANDS_ON: Final = "hands on"

READERS: Final[dict[str, str]] = {
    "analyze/climbs.py reachable_surfaces walkable_many": "walk",
    "analyze/objective_profile.py _defender_view visible_many": "view",
    "build/reaction.py _first_sight visible_many": "view",
    "build/validate.py _first_clear_ray visible_many": "view",
    "cli.py _sim_bench ray_visibility": HANDS_ON,
    "cli.py _sim_bench with_ray_visibility": HANDS_ON,
    "cli.py _sim_play ray_visibility": HANDS_ON,
    "cli.py _sim_play with_ray_visibility": HANDS_ON,
    "model/exposure.py _hidden visible_many": "view",
    "model/exposure.py measure_exposure walkable_many": "walk",
    "model/sightlines.py measure_field visible_many": "view",
    "model/spawnsafety.py shortest_sightline visible_many": "view",
    "report/map3d.py map_document ray_visibility": HANDS_ON,
    "scripts/sim/measure-human-first-aim.py read_round visible_many": "view",
    "scripts/sim/measure-human-limits.py Geometry.open visible_many": "view",
    "sim/bipod.py deploy.clear_ahead solid_at": "bipod",
    "sim/bipod.py deploy.under solid_at": "bipod",
    "sim/cacheattack.py cache_aim ray_visibility": "thing",
    "sim/cacheattack.py cache_reach ray_visibility": "thing",
    "sim/cacheattack.py shelter_areas ray_visibility": "thing",
    "sim/climbs.py apply_climbs ray_visibility": HANDS_ON,
    "sim/doors.py apply_doors ray_visibility": HANDS_ON,
    "sim/evolve.py with_rays ray_visibility": HANDS_ON,
    "sim/evolve.py with_rays with_ray_visibility": HANDS_ON,
    "sim/explosives.py _shut_by_glass open_many": "blast",
    "sim/explosives.py blast_exposure ray_visibility": "blast",
    # The light of a flash passes what a view passes.
    "sim/floorsight.py lines.clear eye_line_clear": "view",
    "sim/flashlines.py flash_shares.open_lines blast_lines": "view",
    "sim/grenadebounce.py settle.cast first_hits": "thing",
    "sim/grenadeenv.py _clear open_many": "thing",
    "sim/grenadeenv.py _flash_reaches first_hits": "view",
    "sim/grenadeenv.py _flash_reaches visible_many": "view",
    "sim/grenadeenv.py blast_share open_many": "blast",
    "sim/grenadeenv.py fly first_hits": "thing",
    "sim/grenadeenv.py fly open_many": "thing",
    "sim/grenadeenv.py start_points open_many": "thing",
    "sim/hlocount.py ray_cast_launches rays.cast": "walk",
    "sim/hlocount.py trainer_ray_casts rays.cast": "walk",
    "sim/hullroutes.py _walk_links.one link_passable": "walk",
    "sim/hullroutes.py _walk_stacked.one link_passable": "walk",
    "sim/inferlearned.py _Level0.__init__ rays.cast": "walk",
    "sim/jaxbatch.py JaxBatch.__init__ ray_visibility": HANDS_ON,
    "sim/jaxbatch.py JaxBatch._lines_of_sight _sight_grid": "view",
    "sim/jaxbatch.py JaxBatch._solids_read line_use": "bullet",
    "sim/jaxbatch.py JaxBatch.shot_lines _sight_grid": "bullet",
    "sim/jaxbatch.py JaxBatch._tables _vis": HANDS_ON,
    "sim/jaxbatch.py JaxBatch._tables blast_grid_of": HANDS_ON,
    "sim/jaxbatch.py JaxBatch._tables grid_of": HANDS_ON,
    "sim/jaxbatch.py JaxBatch._tables ray_visibility": HANDS_ON,
    "sim/jaxbatch.py JaxBatch._tables solid_grid_of": HANDS_ON,
    "sim/jaxbatch.py JaxBatch._tables view_grid_of": HANDS_ON,
    "sim/jaxbatch.py JaxBatch.eyes_to_floor _sight_grid": HANDS_ON,
    "sim/jaxbatch.py JaxEngagement._drops _vis": HANDS_ON,
    # Whether an item can be in view at all: one that is not vanishes.
    "sim/jaxbatch.py JaxEngagement._item_state ray_visibility": "view",
    "sim/jaxbatch.py JaxPolicies._perceive_fire muffled": "sound",
    "sim/jaxbatch.py JaxPolicies._perceive_fire point_sight": "view",
    "sim/jaxbatch.py JaxPolicies._shine _vis": "view",
    "sim/jaxbatch.py JaxPolicies._stock_facts _solid_grid": HANDS_ON,
    "sim/jaxbatch.py JaxPolicies._view_walled _sight_grid": "view",
    "sim/jaxdrops.py finds_own hand_reaches": "thing",
    "sim/jaxdrops.py play_tick hand_reaches": "thing",
    "sim/jaxdrops.py play_tick items_in_sight": "thing",
    "sim/jaxdrops.py play_tick sees_area": HANDS_ON,
    # Whether a bot of the server sees the grenade that lies there and runs from it.
    "sim/jaxexplosives.py JaxExplosives._dangers JaxExplosives._sight": "view",
    "sim/jaxexplosives.py JaxExplosives._shares.cast _blast_grid": HANDS_ON,
    "sim/jaxexplosives.py JaxExplosives._shares.cast blast_lines": "blast",
    "sim/jaxexplosives.py JaxExplosives._shares.flash _flash_grid": HANDS_ON,
    "sim/jaxexplosives.py JaxExplosives._off_bodies.fly JaxExplosives._sight": "thing",
    "sim/jaxexplosives.py JaxExplosives._off_bodies.fly _solid_grid": HANDS_ON,
    "sim/jaxexplosives.py JaxExplosives._shift JaxExplosives._sight": "thing",
    "sim/jaxexplosives.py JaxExplosives._shift blast_lines": "thing",
    "sim/jaxexplosives.py JaxExplosives._shift _solid_grid": HANDS_ON,
    # What a C4 sticks to: only what stops a view, so no pane and no grate (the ledger row `c4.plant`).
    "sim/jaxexplosives.py JaxExplosives._surfaces _sight_grid": "view",
    "sim/jaxexplosives.py JaxExplosives.tick.shot _solid_grid": HANDS_ON,
    "sim/jaxexplosives.py JaxExplosives.setup JaxExplosives._sight": "thing",
    "sim/jaxexplosives.py JaxExplosives.setup ray_visibility": HANDS_ON,
    "sim/jaxplay.py ray_map ray_visibility": HANDS_ON,
    "sim/jaxplay.py ray_map with_ray_visibility": HANDS_ON,
    "sim/jumplinks.py _try_line link_passable": "walk",
    "sim/jaxstock.py _spot_covers solid_at": "thing",
    "sim/jaxstock.py toss solid_at": "thing",
    "sim/jaxstock.py _spot_covers view_grid_of": HANDS_ON,
    "sim/launcher_flight.py open_share solid_at": "thing",
    "sim/breakage.py _blasted blast_lines": "blast",
    # Whether a wall hides a breakable from the shooter. The panes on the way are taken from the table of breakables.
    "sim/breakage.py _struck_by line_clear": "view",
    "sim/breakage.py _past_boards lines_clear": "view",
    "sim/jaxbatch.py JaxBatch._shots_break _sight_grid": HANDS_ON,
    "sim/level0env.py _past_boards sight_solid": HANDS_ON,
    "sim/jaxexplosives.py JaxExplosives._breaks _blast_grid": HANDS_ON,
    "sim/level0env.py _after_shots.met sight_solid": HANDS_ON,
    "sim/level0env.py _bipod_surface sight_solid": HANDS_ON,
    "sim/level0env.py _draw sight_solid": HANDS_ON,
    "sim/level0env.py _exposure lines_clear": "view",
    "sim/level0env.py _exposure sight_solid": HANDS_ON,
    "sim/level0env.py _in_sight sight_solid": "view",
    "sim/level0env.py _picks_up hand_reaches": "thing",
    "sim/level0env.py _play_step sight_clear": "view",
    "sim/level0env.py _play_step sight_solid": HANDS_ON,
    "sim/level0env.py _sees_along sight_clear": "bullet",
    "sim/level0env.py _walls_along line_use": "bullet",
    "sim/level0env.py _sweep rays.recast": "walk",
    "sim/level0env.py _through.passed sight_solid": HANDS_ON,
    "sim/level0env.py _wall_ahead sight_clear": "thing",
    "sim/level0env.py _wall_ahead sight_solid": HANDS_ON,
    "sim/level0hook.py Level0Hook._wall_ahead.ahead line_clear": "thing",
    "sim/level0hook.py _walls_of grid_of": HANDS_ON,
    "sim/level0hook.py own_rays.cast.one rays.recast": "walk",
    # The game sweeps the body of the leaning player, so what a player cannot walk through stops the lean.
    "sim/leaning.py blocked hull_sight": "walk",
    "sim/level1cache.py cache_sites ray_visibility": "view",
    "sim/level2memory.py Level2Memory._cache_hit point_sight": "view",
    "sim/level1env.py Level1Env._hearing_map JaxExplosives._sight": "view",
    "sim/level1env.py Level1Env._hearing_tables _sight_grid": "view",
    "sim/level1env.py Level1Env._item_map _sight_grid": HANDS_ON,
    "sim/level1env.py Level1Env._item_map _vis": HANDS_ON,
    "sim/level1items.py sees_items items_in_sight": "view",
    "sim/level1env.py Level1Env._sense_tables JaxExplosives._sight": "view",
    "sim/level1env.py Level1Env._sense_tables _sight_grid": "view",
    "sim/lighting.py area_lighting visible_many": "view",
    "sim/lowcover.py covered_sight grid_sees": "view",
    "sim/lowcover.py covered_sight grid_sees_many": HANDS_ON,
    "sim/map.py SimMap._ray_matrix_or_raise ray_visibility": HANDS_ON,
    "sim/map.py SimMap.ray_agreement ray_sees_pairs": "view",
    "sim/map.py SimMap.ray_sees ray_sees_pairs": "view",
    "sim/map.py _ray_matrix.cast_from visible_many": "view",
    "sim/map.py cached_sim_map ray_visibility": HANDS_ON,
    "sim/map.py cached_sim_map with_ray_visibility": HANDS_ON,
    "sim/map.py write_sim_map ray_visibility": HANDS_ON,
    "sim/play.py _check ray_visibility": HANDS_ON,
    "sim/reach.py _stage_reach open_many": "blast",
    "sim/regionmap.py region_sim_map ray_visibility": HANDS_ON,
    "sim/regions.py RegionSource._cast ray_sees_pairs": "view",
    "sim/regions.py RegionSource._cast ray_visibility": HANDS_ON,
    "sim/regions.py RegionSource.digest ray_visibility": HANDS_ON,
    "sim/regions.py _complete grid_sees": "view",
    "sim/regions.py _complete grid_sees_many": HANDS_ON,
    "sim/regions.py _export_one ray_visibility": HANDS_ON,
    "sim/screen.py load_sim_map with_ray_visibility": HANDS_ON,
    "sim/screen.py play_screen ray_visibility": HANDS_ON,
    "sim/throwcache.py tables_digest ray_visibility": HANDS_ON,
    "sim/sight.py pair_sight eye_line_clear": "view",
    "sim/sight.py sees eye_line_clear": "view",
}
# Nothing reads this one yet. A round flies through a grate, so its word is here before its first reader is.
UNREAD: Final = {"walls_on_line": "bullet"}
# The readers with a wrong answer, and the lane that owes the fix.
WAITS: Final[dict[str, str]] = {
    "sim/bipod.py deploy.clear_ahead solid_at": "gear",
    "sim/bipod.py deploy.under solid_at": "gear",
    "sim/cacheattack.py cache_aim ray_visibility": "level2",
    "sim/cacheattack.py cache_reach ray_visibility": "level2",
    "sim/cacheattack.py shelter_areas ray_visibility": "level2",
    # The area table, which only a world without a hull field reads.
    "sim/jaxexplosives.py JaxExplosives._off_bodies.fly JaxExplosives._sight": "blast",
    "sim/jaxexplosives.py JaxExplosives._shift JaxExplosives._sight": "blast",
    "sim/jaxexplosives.py JaxExplosives.setup JaxExplosives._sight": "blast",
    "sim/level0env.py _wall_ahead sight_clear": "gear",
    "sim/level0hook.py Level0Hook._wall_ahead.ahead line_clear": "gear",
}

# The files that play a round, and what each of their readers does where a board broke or an objective took a wall down
# (`mapgen.sim.breakage`). The fields still hold it, so a reader that doesn't ask takes the opening for a wall.
IN_PLAY: Final = frozenset({
    "bipod", "breakage", "flashlines", "floorsight", "jaxbatch", "jaxdrops", "jaxexplosives", "launcher_flight",
    "leaning", "level0env", "level0hook", "level1env", "level1items", "sight",
})  # fmt: skip
OPEN: Final = "open"
AREAS: Final = "closed: the table of the areas knows no board"
SMALL: Final = "closed: named in the ledger row collision.breakable"
TURNED: Final = "closed: the bot turns its view from the opening, row stock_bot.bad_view_target"
BROKEN_BOARD: Final[dict[str, str]] = {
    "sim/bipod.py deploy.clear_ahead solid_at": SMALL,
    "sim/bipod.py deploy.under solid_at": SMALL,
    "sim/breakage.py _blasted blast_lines": "closed: what a broken board hid from a blast breaks at the next one",
    "sim/breakage.py _past_boards lines_clear": OPEN,
    "sim/breakage.py _struck_by line_clear": "closed: a window behind a broken board breaks once somebody is beside it",
    "sim/flashlines.py flash_shares.open_lines blast_lines": OPEN,
    "sim/floorsight.py lines.clear eye_line_clear": OPEN,
    "sim/jaxbatch.py JaxBatch._lines_of_sight _sight_grid": OPEN,
    "sim/jaxbatch.py JaxBatch._solids_read line_use": OPEN,
    "sim/jaxbatch.py JaxPolicies._view_walled _sight_grid": TURNED,
    "sim/jaxbatch.py JaxBatch.shot_lines _sight_grid": OPEN,
    "sim/jaxbatch.py JaxEngagement._item_state ray_visibility": AREAS,
    "sim/jaxbatch.py JaxPolicies._perceive_fire muffled": OPEN,
    "sim/jaxbatch.py JaxPolicies._perceive_fire point_sight": OPEN,
    "sim/jaxbatch.py JaxPolicies._shine _vis": AREAS,
    "sim/jaxdrops.py finds_own hand_reaches": SMALL,
    "sim/jaxdrops.py play_tick hand_reaches": SMALL,
    "sim/jaxdrops.py play_tick items_in_sight": AREAS,
    "sim/jaxexplosives.py JaxExplosives._dangers JaxExplosives._sight": AREAS,
    "sim/jaxexplosives.py JaxExplosives._shares.cast blast_lines": OPEN,
    "sim/jaxexplosives.py JaxExplosives._off_bodies.fly JaxExplosives._sight": AREAS,
    "sim/jaxexplosives.py JaxExplosives._shift JaxExplosives._sight": AREAS,
    "sim/jaxexplosives.py JaxExplosives._shift blast_lines": "closed: a grenade bounces off it, see the ledger row",
    "sim/jaxexplosives.py JaxExplosives.setup JaxExplosives._sight": AREAS,
    "sim/jaxexplosives.py JaxExplosives._surfaces _sight_grid": SMALL,
    "sim/launcher_flight.py open_share solid_at": OPEN,
    "sim/leaning.py blocked hull_sight": SMALL,
    "sim/level0env.py _exposure lines_clear": OPEN,
    "sim/level0env.py _in_sight sight_solid": OPEN,
    "sim/level0env.py _picks_up hand_reaches": SMALL,
    "sim/level0env.py _play_step sight_clear": OPEN,
    "sim/level0env.py _sees_along sight_clear": OPEN,
    "sim/level0env.py _sweep rays.recast": SMALL,
    "sim/level0env.py _wall_ahead sight_clear": OPEN,
    "sim/level0env.py _walls_along line_use": OPEN,
    "sim/level0hook.py Level0Hook._wall_ahead.ahead line_clear": OPEN,
    "sim/level0hook.py own_rays.cast.one rays.recast": SMALL,
    "sim/level1items.py sees_items items_in_sight": AREAS,
    "sim/level1env.py Level1Env._hearing_map JaxExplosives._sight": AREAS,
    "sim/level1env.py Level1Env._hearing_tables _sight_grid": OPEN,
    "sim/level1env.py Level1Env._sense_tables JaxExplosives._sight": AREAS,
    "sim/level1env.py Level1Env._sense_tables _sight_grid": OPEN,
    "sim/sight.py pair_sight eye_line_clear": OPEN,
    "sim/sight.py sees eye_line_clear": OPEN,
}


def _name(node: ast.AST, scope: list[str]) -> str | None:
    """The watched name that `node` reads, or None."""
    if not isinstance(node, ast.Attribute | ast.Name) or not isinstance(node.ctx, ast.Load):
        return None
    name = node.attr if isinstance(node, ast.Attribute) else node.id
    if name in {"cast", "recast"} and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"rays.{name}" if node.value.id in {"rays", "ray_ring"} else None
    if name == "_sight" and (scope[:1] == ["JaxExplosives"] or ast.unparse(node) == "hook._sight"):
        return "JaxExplosives._sight"
    return name if name in WATCHED else None


def _readers() -> set[str]:
    """`FILE FUNCTION NAME` of every read of a watched name in the sources and the scripts."""
    found = set()

    def visit(node: ast.AST, file: str, scope: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            inner = scope
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                inner = [*scope, child.name]
            name = _name(child, inner)
            # A watched function that calls another one is itself the answer.
            if name is not None and not WATCHED & set(inner):
                found.add(f"{file} {'.'.join(inner)} {name}")
            visit(child, file, inner)

    for base in (ROOT / "src" / "mapgen", ROOT / "scripts"):
        for path in sorted(base.rglob("*.py")):
            file = path.relative_to(ROOT if base.name == "scripts" else base).as_posix()
            if file not in ANSWERS:
                visit(ast.parse(path.read_text()), file, [])
    return found


def test_every_reader_of_the_geometry_says_what_it_asks() -> None:
    found = _readers()
    new, gone = sorted(found - READERS.keys()), sorted(READERS.keys() - found)
    assert not new, f"add each to READERS with its word ({', '.join(PASSES)}, or {HANDS_ON!r}): {new}"
    assert not gone, f"take these out of READERS: {gone}"
    assert set(READERS.values()) <= {*PASSES, HANDS_ON}


def test_every_reader_in_play_says_what_a_broken_board_is_to_it() -> None:
    asked = {r for r, word in READERS.items() if word != HANDS_ON and r.split(".py")[0].split("/")[-1] in IN_PLAY}
    assert sorted(asked - BROKEN_BOARD.keys()) == [], "is the opening closed to it? Ask `breakage.past_boards`"
    assert sorted(BROKEN_BOARD.keys() - asked) == []


# The world of the second test: a floor and, from x 100 to 112, one barrier that is a wall, a pane or a grate.
LEFT, RIGHT = 60.0, 200.0
BARRIERS: Final = ("open", "wall", "pane", "grate")


@functools.cache
def _mesh(barrier: str, top: float = 200.0) -> CollisionMesh:
    floor, across = (-300.0, -300.0, -20.0, 500.0, 500.0, 0.0), (100.0, -300.0, 0.0, 112.0, 500.0, top)
    if barrier in {"open", "wall"}:
        return _box_mesh([floor] if barrier == "open" else [floor, across])
    both = _box_mesh([floor, across])
    marked = np.arange(len(both.faces)) >= len(_box_mesh([floor]).faces)
    marks: Any = {
        "pane": {"glass_faces": marked, "pane_faces": marked},
        "fixed_glass": {"glass_faces": marked},
        "grate": {"grate_faces": marked},
    }[barrier]
    return CollisionMesh(both.vertices, both.faces, **marks)


@functools.cache
def _field(barrier: str, top: float = 200.0) -> HullField:
    return build_field(mesh_triangles(_mesh(barrier, top)), np.array([-250.0, -250.0, 450.0, 450.0]), (-40.0, 300.0))


@functools.cache
def _sim(barrier: str) -> SimMap:
    areas = (_area(1, 0.0), _area(2, 200.0))
    ids = [a.id for a in areas]
    return SimMap("ray_words", 2, areas, (), visibility_matrix(ids, {}), ()).with_ray_visibility(_mesh(barrier))


def _hull(barrier: str) -> tuple[Any, Any, Any]:
    field = _field(barrier)
    return jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin)


def _points(height: float) -> tuple[Any, Any]:
    return jnp.array([LEFT, 50.0, height]), jnp.array([RIGHT, 50.0, height])


def _segments(height: float = 60.0) -> np.ndarray[Any, Any]:
    return np.array([[[LEFT, 50.0, height], [RIGHT, 50.0, height]]])


def _sight_line(barrier: str) -> Any:
    return sightfield.line_clear(sightfield.grid_of(_field(barrier)), *_points(60.0))


def _sound(barrier: str) -> bool:
    """The batch's own answer, for an agent at the first point and a shot at the second."""
    eye, shot = _points(60.0)
    field = _field(barrier)
    batch = SimpleNamespace(
        _eyes=lambda _: eye[None],
        _sight_grid=sightfield.grid_of(field),
        _blast_grid=sightfield.blast_grid_of(field),
        _breaking=None,
    )
    batch.no_wall = partial(JaxBatch.no_wall, cast(Any, batch))
    batch._past_boards = partial(JaxBatch._past_boards, cast(Any, batch))
    return not bool(JaxBatch.muffled(cast(Any, batch), {"area_index": jnp.zeros(1, int)}, shot[None], None)[0, 0])


def _blast(barrier: str, grid: Callable[[HullField], Any] = sightfield.blast_grid_of) -> Any:
    start, end = _points(60.0)
    return hullfield.blast_lines(_hull(barrier), grid(_field(barrier)), start.at[2].set(2.0), end[None], 600.0)[0]


def _flash(barrier: str) -> Any:
    return _blast(barrier, sightfield.grid_of)


def _carried(barrier: str) -> Any:
    return _blast(barrier, sightfield.solid_grid_of)


def _rocket(barrier: str) -> bool:
    """A rocket flies in the field that it is given."""
    start, _ = _points(60.0)
    rects = np.array([[-300.0, -300.0, 500.0, 500.0]], np.float32)
    values = jnp.array([1000.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 0.0])
    _, point, *_ = launcher_flight.fly(
        jnp, start, jnp.array([1.0, 0.0, 0.0]), values, 0, jnp.asarray(rects), jnp.zeros((1, 4)),
        jnp.ones((1, 1), bool), jnp.asarray(launcher_flight.flight_times(), jnp.float32),
        jax.tree.map(jnp.asarray, launcher_flight.area_grid(rects)), None, sightfield.solid_grid_of(_field(barrier)),
    )  # fmt: skip
    return float(point[0]) > RIGHT


def _toss(barrier: str) -> bool:
    """Whether a stock bot finds an arc to a place behind the barrier, which is higher than its steepest arc."""
    triangles = mesh_triangles(_mesh(barrier, 900.0))
    field = build_field(triangles, np.array([-250.0, -250.0, 450.0, 450.0]), (-40.0, 1000.0))
    eye, _ = _points(60.0)
    place = jnp.array([RIGHT, 50.0, 0.0])
    nobody = jnp.zeros(1, bool), jnp.zeros((1, 3)), jnp.zeros(1)
    return bool(jaxstock.toss(sightfield.solid_grid_of(field), eye, place, 0.0, *nobody)[0])


def _blast_table(barrier: str) -> bool:
    shut = explosives._shut_by_glass(_sim(barrier), _mesh(barrier), 600.0)
    return bool(np.unpackbits(explosives.blast_exposure(_sim(barrier), 600.0, shut), axis=1)[0, 1])


def _areas(barrier: str) -> bool:
    return _sim(barrier).ray_visible(1, 2)


def _walk(barrier: str) -> Any:
    return hullfield.link_passable(_hull(barrier), *_points(0.0), hullfield.STANCE_HEIGHTS[0], 80)


def _ring(barrier: str) -> bool:
    ahead, _, _ = rays.cast(_hull(barrier), _points(0.0)[0], 0.0, 4, slots=jnp.array([0]))
    return float(ahead[0]) * rays.RANGE > RIGHT - LEFT


def _ring_part(barrier: str) -> bool:
    kept = (jnp.zeros(4), jnp.zeros(4), jnp.zeros(4))
    slots = jnp.array([0])
    ahead, _, _ = rays.recast(kept, _hull(barrier), _points(0.0)[0], slots, reach=None, heights=None)
    return float(ahead[0]) * rays.RANGE > RIGHT - LEFT


def _fixed_glass(play: Callable[[str], Any]) -> Callable[[str], Any]:
    """The play for a round, whose pane is glass that no round breaks: a pane that breaks costs it nothing."""
    return lambda barrier: play("fixed_glass" if barrier == "pane" else barrier)


def _round_solids(barrier: str) -> tuple[Any, Any]:
    """The field that a round reads, of the mesh with a material on each face, and its codes."""
    mesh = copy.copy(_mesh(barrier))
    mesh.face_materials = np.full(len(mesh.faces), ord("C"), np.uint8)
    box = np.array([-250.0, -250.0, 450.0, 450.0])
    solids = roundfield.round_field(roundfield.round_triangles(mesh), box, (-40.0, 300.0))
    return tuple(jnp.asarray(x) for x in (solids.floors, solids.free, solids.origin)), jnp.asarray(solids.materials)


def _round(barrier: str) -> bool:
    return int(hullfield.walls_on_line(_round_solids(barrier)[0], None, *_points(60.0)).held) == 0


def _round_unhurt(barrier: str) -> bool:
    """The whole answer of a level: whether a round arrives with all its power. Sight is asked first."""
    grid, codes = _round_solids(barrier)
    shut = ~jnp.asarray(_sight_line(barrier))
    costs = roundfield.costs(np.ones(256))
    return float(bullet_pierce.line_use(grid, *_points(60.0), materials=codes, costs=costs, shut=shut)) == 0.0


def _pickup(barrier: str) -> bool:
    """A bot presses use at an item on the floor, 90 units ahead."""
    eye, item = jnp.array([[LEFT, 50.0, 64.0]]), jnp.array([LEFT + 70.0, 50.0, 0.0])
    items = jaxdrops.no_items()
    items = items._replace(kind=items.kind.at[0].set(jaxdrops.FIREARM), pos=items.pos.at[0].set(item))
    return bool(jaxdrops.hand_reaches(_hull(barrier), eye, items)[0, 0])


def _barrel_level0(barrier: str) -> bool:
    solid, origin = sightfield.grid_of(_field(barrier))
    state: Any = SimpleNamespace(
        gun=None,
        has_hull=jnp.bool_(True),
        sight_solid=solid[None],
        sight_origin=origin[None],
        map_id=0,
        wall_reach=50.0,
        breaking=None,
        breaking_taken=None,
    )
    return not bool(level0env._wall_ahead(state, motor_state([LEFT, 50.0, 0.0])))


def _barrel_level1(barrier: str) -> bool:
    motor = level0env._with_weapon_lowering(motor_state([LEFT, 50.0, 0.0]), True)
    many = type(motor)(*(None if leaf is None else jnp.asarray(leaf)[None] for leaf in motor))
    hook: Any = SimpleNamespace(_walls=_walls_of(_field(barrier)), switches=SimpleNamespace(weapon_reach=50.0))
    return not bool(Level0Hook._wall_ahead(hook, many, jnp.zeros(1))[0])


def _bipod_line(barrier: str) -> bool:
    """A prone bot needs only the line ahead."""
    return bool(bipod.can_deploy(sightfield.grid_of(_field(barrier)), jnp.array([80.0, 50.0, 0.0]), 0.0, True))


def _bipod_rest(barrier: str) -> bool:
    """A standing bot looks over a low barrier: whether the gun finds nothing to rest on."""
    top = bipod.STAND_EYE_HEIGHT - bipod.HEIGHT - bipod.BOX_HALF - bipod.TRACE_DOWN / 2
    feet = jnp.array([106.0 - bipod.LENGTH, 50.0, 0.0])
    return not bool(bipod.can_deploy(sightfield.grid_of(_field(barrier, top)), feet, 0.0, False))


def _spot_cover(barrier: str) -> bool:
    """Whether a hiding spot 40 units before the barrier has no cover to the east."""
    sim = _sim(barrier)
    spots = (replace(sim.areas[0], hiding_spots=((LEFT, 50.0, 0.0),)), *sim.areas[1:])
    _, covers = jaxstock._spot_covers(replace(sim, areas=spots, hull_field=_field(barrier)))
    return not int(covers[0]) & 0x04


# How a question is asked: the play of the reader itself where it picks its own field, else of the name that it reads.
# Each gives whether the thing gets past the barrier.
PLAYS: Final[dict[str, Callable[[str], Any]]] = {
    "visible_many": lambda b: _mesh(b).visible_many(_segments())[0],
    "sim/reach.py _stage_reach open_many": lambda b: _mesh(b).open_many(_segments(), "blast")[0],
    "walkable_many": lambda b: _mesh(b).walkable_many(_segments())[0],
    "sim/grenadebounce.py settle.cast first_hits": lambda b: not _mesh(b).first_hits(_segments(), "grenade").hit[0],
    "sim/grenadeenv.py _clear open_many": lambda b: _mesh(b).open_many(_segments(), "grenade")[0],
    "sim/grenadeenv.py _flash_reaches first_hits": lambda b: not _mesh(b).first_hits(_segments(), "view").hit[0],
    "sim/grenadeenv.py blast_share open_many": lambda b: _mesh(b).open_many(_segments(), "blast")[0],
    "sim/grenadeenv.py fly first_hits": lambda b: not _mesh(b).first_hits(_segments(), "grenade").hit[0],
    "sim/grenadeenv.py fly open_many": lambda b: _mesh(b).open_many(_segments(), "grenade")[0],
    "sim/grenadeenv.py start_points open_many": lambda b: _mesh(b).open_many(_segments(), "grenade")[0],
    "ray_sees_pairs": lambda b: _sim(b).ray_sees_pairs(_mesh(b), [(1, 2)])[0],
    "grid_sees": lambda b: RegionSource(_sim(b), _mesh(b)).grid_sees(1, 2).all(),
    **dict.fromkeys(("ray_visibility", "_vis", "items_in_sight", "JaxExplosives._sight"), _areas),
    **dict.fromkeys(("lines_clear", "eye_line_clear", "sight_clear", "_sight_grid", "sight_solid"), _sight_line),
    **dict.fromkeys(("point_sight", "no_wall"), _sight_line),
    "muffled": _sound,
    "blast_lines": _blast,
    "sim/breakage.py _struck_by line_clear": _sight_line,
    "sim/explosives.py _shut_by_glass open_many": lambda b: _mesh(b).open_many(_segments(), "blast")[0],
    "sim/explosives.py blast_exposure ray_visibility": _blast_table,
    "sim/jaxexplosives.py JaxExplosives._shift blast_lines": _carried,
    "sim/jaxstock.py _spot_covers solid_at": _spot_cover,
    "sim/jaxstock.py toss solid_at": _toss,
    "sim/launcher_flight.py open_share solid_at": _rocket,
    "sim/flashlines.py flash_shares.open_lines blast_lines": _flash,
    "walls_on_line": _fixed_glass(_round),
    "line_use": _fixed_glass(_round_unhurt),
    **dict.fromkeys(
        ("sim/level0env.py _sees_along sight_clear", "sim/jaxbatch.py JaxBatch.shot_lines _sight_grid"),
        _fixed_glass(_round_unhurt),
    ),
    "link_passable": _walk,
    "hull_sight": lambda b: hullfield.hull_sight(_hull(b), *_points(60.0)),
    "rays.cast": _ring,
    "rays.recast": _ring_part,
    "hand_reaches": _pickup,
    # With no hull field the play has only the areas, which is no answer to the question.
    "sim/jaxdrops.py play_tick items_in_sight": _pickup,
    "sim/level0env.py _wall_ahead sight_clear": _barrel_level0,
    "sim/level0hook.py Level0Hook._wall_ahead.ahead line_clear": _barrel_level1,
    "sim/bipod.py deploy.clear_ahead solid_at": _bipod_line,
    "sim/bipod.py deploy.under solid_at": _bipod_rest,
}


@pytest.mark.parametrize("play", PLAYS)
def test_each_question_tells_a_wall_from_nothing(play: str) -> None:
    assert bool(PLAYS[play]("open"))
    assert not bool(PLAYS[play]("wall"))


def _asked() -> list[Any]:
    asked = {reader: word for reader, word in {**READERS, **UNREAD}.items() if word != HANDS_ON}
    return [
        pytest.param(
            reader,
            word,
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"lane {WAITS[reader]} fixes it")
            if reader in WAITS
            else (),
            id=reader,
        )
        for reader, word in asked.items()
    ]


@pytest.mark.parametrize(("reader", "word"), _asked())
def test_a_pane_and_a_grate_stop_what_they_stop_in_the_game(reader: str, word: str) -> None:
    play = PLAYS.get(reader) or PLAYS[reader.rsplit(maxsplit=1)[-1]]
    assert {barrier for barrier in ("wall", "pane", "grate") if bool(play(barrier))} == PASSES[word]


def test_no_lane_owes_a_fix_for_a_reader_that_is_gone() -> None:
    assert WAITS.keys() <= {**READERS, **UNREAD}.keys()
