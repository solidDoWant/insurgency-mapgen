"""At level 0 the walls on the way of a round decide what it does: a thin one takes a part of its damage, a thick one
or one of unknown material stops it, for the learner's rounds and for the target's."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.geometry.materials import NAMES
from mapgen.sim import bullet_damage, bullet_pierce, roundfield, theater_values, wall_penetration
from mapgen.sim.guns import Gun
from mapgen.sim.hullfield import HullField, build_field, pack_fields, walls_on_line
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import Level0Config, Level0State, reset, step
from mapgen.sim.wall_penetration import BRUSH_MATERIAL, Surface
from tests.sim.test_hullfield import BOX, GROUND, _boxes, _field

CODE = {name: code for code, name in NAMES.items()}
WEAPON = "weapon_fal"
APART = 200.0
HEALTH = 1e5
EXACT = ("reaction_time", "aim_spread", "tracking_lag", "decision_noise")
CONFIG = Level0Config(
    batch=4,
    episode_seconds=2.0,
    map_seeds=2,
    guns="full",
    weapon=WEAPON,
    gun=Gun(cycle=0.1, magazine=200, spares=0, chamber=False, tactical=1.0, empty=1.0),
    target_health=True,
    target_fires=True,
    falling=True,
    knob_ranges=dict.fromkeys(EXACT, (0.0, 0.0)),
)
WALL = (-3.0, -200.0, 0.0, 3.0, 200.0, 200.0)
LOW_WALL = (-40.0, -200.0, 0.0, 40.0, 200.0, 32.0)


def _scene(
    *boxes: Any,
    material: str | None = BRUSH_MATERIAL,
    seen: bool = True,
    felt: bool = True,
    fields: HullField | None = None,
) -> tuple[Level0State, Any]:
    """The bots on open ground on both sides of `boxes`, in areas that see each other, each looking at the other. Nobody
    dies and no gun kicks. Without `seen` sight passes the boxes, and without `felt` the hull field
    lacks them; `fields` replaces both. Also the hull field as `walls_on_line` reads it."""
    state, _ = reset(jax.random.key(0), CONFIG)
    walled, bare = _field(*boxes), _field()
    field, view = walled if felt else bare, (walled if seen else bare).sight
    if fields is not None:
        field, view = fields, fields.sight
    assert view is not None
    heights, corners = pack_fields(field.floors[None], field.free[None], np.asarray(field.origin, np.float32)[None])
    codes = jnp.where(jnp.isfinite(jnp.asarray(field.floors[None])), 0 if material is None else CODE[material], 0)
    position = state.motors.position.at[:, 0].set(jnp.array([APART / 2, 0.0, 0.0]))
    position = position.at[:, 1].set(jnp.array([-APART / 2, 0.0, 0.0]))
    batch = CONFIG.batch
    still = jax.tree.map(jnp.zeros_like, (state.recoil_table, state.target_recoil_table))
    state = state._replace(
        motors=state.motors._replace(
            position=position,
            yaw=jnp.broadcast_to(jnp.array([180.0, 0.0]), (batch, 2)),
            pitch=jnp.zeros((batch, 2)),
            # The target aims at the middle of the chest too.
            aim_spread=jnp.zeros_like(state.motors.aim_spread),
        ),
        hull_heights=jnp.asarray(heights),
        round_heights=jnp.asarray(heights),
        round_materials=codes.astype(jnp.uint8),
        round_origin=jnp.broadcast_to(jnp.asarray(corners[0]), (batch, *corners[0].shape)),
        hull_origin=jnp.broadcast_to(jnp.asarray(corners[0]), (batch, *corners[0].shape)),
        has_hull=jnp.ones(batch, jnp.bool_),
        sight_solid=jnp.asarray(view.solid)[None],
        sight_origin=jnp.broadcast_to(jnp.asarray(view.origin, jnp.float32), (batch, 4)),
        map_id=jnp.zeros(batch, jnp.int32),
        visible=jnp.ones_like(state.visible),
        sight=jnp.ones_like(state.sight),
        # The target holds its place.
        target_route=jnp.broadcast_to(position[:, 1:2], state.target_route.shape),
        target_health=jnp.full(batch, HEALTH, jnp.float32),
        fall_lost=state.fall_lost - HEALTH,
        recoil_table=still[0],
        target_recoil_table=still[1],
    )
    return state, (state.hull_heights, None, state.hull_origin[0], jnp.int32(0))


def _lost(state: Level0State) -> tuple[float, float]:
    """The health that one round of the learner takes from the target, and one of the target's from the learner (the
    most of any step, 0 when none lands)."""
    fire = idle_intents(CONFIG.batch)._replace(
        fire=jnp.ones(CONFIG.batch, jnp.bool_),
        aim_at=jnp.ones(CONFIG.batch, jnp.int32),
        view_change=jnp.zeros((CONFIG.batch, 2), jnp.float32),
    )
    dealt, taken = 0.0, 0.0
    for _ in range(12):
        before = state.target_health
        result = step(state, fire)
        state = result.state
        dealt = max(dealt, float((before - state.target_health).max()))
        taken = max(taken, float(result.info.taken.max()))
    return dealt, taken


def test_a_thin_wall_takes_the_share_of_the_wall_rule() -> None:
    open_ground, _ = _scene()
    dealt, taken = _lost(open_ground)
    assert (dealt, taken) == (100.0, 100.0)
    state, grid = _scene(WALL)
    eye = 64.0
    chest = float(state.hit_model.aim_height)
    line = (jnp.array([APART / 2, 0.0, eye]), jnp.array([-APART / 2, 0.0, chest]))
    walls = walls_on_line(grid, state.round_materials, *line)
    assert int(walls.held) == 1
    surface = Surface(BRUSH_MATERIAL, float(walls.entry[0]), float(walls.thickness[0]))
    way = wall_penetration.passage(theater_values.load(), WEAPON, [surface])
    assert way.stopped_at is None
    model = state.hit_model
    group = bullet_damage.HIT_GROUPS.index("chest")
    full = float(jnp.interp(APART, model.distances[0], model.damages[0]) * model.factors[0, group])
    expected = float(bullet_damage.health_taken(np.float32(full * way.damage_factor)))
    assert 0.0 < expected < 100.0
    # No bot of the one side sees an area of the other: the field alone decides on a round.
    dealt, taken = _lost(state._replace(visible=jnp.zeros_like(state.visible)))
    # The target does not see the learner through the wall, so it does not fire.
    assert (dealt, taken) == (expected, 0.0)


def test_a_wall_that_sight_passes_takes_nothing_off_the_round() -> None:
    # A player clip stops only bodies: the hull field has it and the sight field does not.
    state, _ = _scene((-20.0, -200.0, 0.0, 20.0, 200.0, 200.0), seen=False)
    assert _lost(state) == (100.0, 100.0)


def test_only_glass_that_no_round_breaks_takes_damage_on_an_open_line() -> None:
    shut, _ = _scene(WALL)
    state, _ = _scene(WALL, seen=False)
    glass = state._replace(
        round_materials=state.round_materials | roundfield.CLEAR,
        round_clear=jnp.ones(CONFIG.batch, jnp.bool_),
    )
    assert _lost(state) == (100.0, 100.0)
    dealt, taken = _lost(glass)
    assert dealt == _lost(shut)[0]
    assert 0.0 < taken < 100.0


@pytest.mark.parametrize("box", [WALL, (-20.0, -200.0, 0.0, 20.0, 200.0, 200.0)])
def test_an_unknown_or_a_thick_wall_stops_the_round(box: Any) -> None:
    thick = box is not WALL
    state, _ = _scene(box, material=BRUSH_MATERIAL if thick else None)
    assert _lost(state) == (0.0, 0.0)


def test_a_wall_below_the_line_of_the_round_changes_nothing() -> None:
    state, _ = _scene(LOW_WALL)
    assert _lost(state) == (100.0, 100.0)


def test_a_launchers_round_ends_at_the_first_wall() -> None:
    from mapgen.sim.level0env import _pierce_rows  # noqa: PLC0415

    curves = tuple(rows[-1] for rows in _pierce_rows([WEAPON], None, 1))
    for box, passes in ((WALL, 0.0), (LOW_WALL, 1.0)):
        state, grid = _scene(box)
        ends = (jnp.array([100.0, 0.0, 60.0]), jnp.array([-100.0, 0.0, 60.0]))
        costs, longest = bullet_pierce.wall_costs(), bullet_pierce.longest_way()
        used = bullet_pierce.wall_use(grid, *ends, materials=state.round_materials, costs=costs, longest=longest)
        assert float(bullet_pierce.factor_after(used, 200.0, curves)) == passes


def test_a_grate_takes_nothing_off_the_round() -> None:
    state, _ = _scene((-20.0, -200.0, 0.0, 20.0, 200.0, 200.0), material="char_tex_grate")
    assert _lost(state)[0] == 100.0


def test_a_wall_that_only_the_sight_field_has_stops_the_round() -> None:
    # A sheet with no thickness hides the target, and the hull field has no wall there.
    state, _ = _scene((-20.0, -200.0, 0.0, 20.0, 200.0, 200.0), felt=False)
    assert _lost(state) == (0.0, 0.0)


def _with_marks(*marks: str) -> HullField:
    """The fields over open ground with a wall 40 units thick whose faces carry `marks` (arguments of
    `CollisionMesh`)."""
    mesh = _boxes(GROUND, (-20.0, -200.0, 0.0, 20.0, 200.0, 200.0))
    wall = np.arange(len(mesh.faces)) >= len(mesh.faces) // 2
    return build_field(CollisionMesh(mesh.vertices, mesh.faces, **dict.fromkeys(marks, wall)), BOX, (-100.0, 300.0))


def test_a_player_clip_stops_no_round() -> None:
    fields = _with_marks("clip_faces")
    state, grid = _scene(fields=fields, material=None)
    # The hull field has it, of no known material: a round that read it would stop.
    ends = (jnp.array([100.0, 0.0, 60.0]), jnp.array([-100.0, 0.0, 60.0]))
    assert int(walls_on_line(grid, None, *ends).held) == 1
    assert _lost(state) == (100.0, 100.0)


def test_terrain_that_a_player_falls_through_stops_a_round() -> None:
    fields = _with_marks("sheet_faces", "no_floor_faces")
    state, grid = _scene(fields=fields)
    ends = (jnp.array([100.0, 0.0, 60.0]), jnp.array([-100.0, 0.0, 60.0]))
    assert int(walls_on_line(grid, None, *ends).held) == 0
    assert _lost(state) == (0.0, 0.0)
