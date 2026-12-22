"""An objective on a ledge that only a jump reaches, at levels 1 and 2: with the jump on a bot gets there by its own
jump, and with it off it stays on the floor."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import jumping
from mapgen.sim.hullroutes import with_hull_links
from mapgen.sim.jumplinks import JumpEdge, with_jump_links
from mapgen.sim.level0tables import map_world
from mapgen.sim.map import SimDoor
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.regions import RegionSource
from mapgen.sim.stepperception import step_volume
from tests.sim import parity_world as world

LEDGE = world.LEDGE
FLOOR = (3 * world.SPACING, world.SPACING, 0.0)
# The area behind the ledge: level 1 orders a bot to the next area of its way.
TOP = (world.SPACING, world.SPACING, LEDGE)
RUNS = {"level1": world.run_level1, "level2": world.run_level2}


def test_only_a_jump_passes_the_ledge_and_no_jump_a_higher_one() -> None:
    assert any(isinstance(e, JumpEdge) for _, e in world.ledge().sim.usable_edges("human"))
    assert not any(isinstance(e, JumpEdge) for _, e in world.ledge(56.0).sim.usable_edges("human"))


@pytest.mark.parametrize("level", RUNS)
def test_a_bot_jumps_onto_the_ledge_of_its_objective(level: str) -> None:
    trace = RUNS[level](world.ledge(), FLOOR, TOP, 60, jumping=True)
    z = trace.positions[:, 2]
    assert np.linalg.norm(trace.positions[-1, :2] - np.asarray(TOP[:2])) <= world.SPACING / 4
    assert z[-1] == pytest.approx(LEDGE, abs=0.5)
    # It gets up there through the air: no step rises faster than the take-off, and some place of it is over the floor
    # and under the ledge.
    assert np.diff(z).max() <= jumping.TAKE_OFF_SPEED * world.TICK
    assert ((z > 1.0) & (z < LEDGE - 1.0)).any() or z.max() > LEDGE + 1.0
    assert trace.lost[-1] == 0.0


@pytest.mark.parametrize("level", RUNS)
def test_a_bot_stays_under_the_ledge_with_the_jump_off(level: str) -> None:
    trace = RUNS[level](world.ledge(), FLOOR, TOP, 60, jumping=False)
    assert trace.positions[:, 2].max() <= 1.0


@pytest.mark.parametrize("jumping_on", [True, False])
def test_a_bot_on_a_map_without_a_collision_mesh_rises_only_in_a_jump(jumping_on: bool) -> None:
    yard = world.yard(LEDGE).sim
    high = {a.id for a in yard.areas if a.center[2] > 0.0}
    edges = tuple(replace(e, kind="jump") if e.target in high and e.source not in high else e for e in yard.edges)
    sim = with_jump_links(replace(yard, edges=edges), None)
    env = world.level1_env(RegionSource(sim, None), FLOOR, jumping=jumping_on, hull=False, combat=False)
    goto = world.move_to_area(env, world.nearest_area(RegionSource(sim, None), TOP))
    z = []
    for _ in range(60):
        env.step(goto)
        z.append(float(np.asarray(env.batch.positions)[0, 0, 2]))
    if jumping_on:
        assert z[-1] == pytest.approx(LEDGE, abs=0.5)
        assert len({round(v) for v in z if 1.0 < v < LEDGE - 1.0}) >= 1
    else:
        assert max(z) <= 1.0


# A wall across the yard, with an opening over a sill that no walk passes.
WALL, ROW, SILL, HIGH = 2.5 * world.SPACING, world.SPACING, 36.0, 200.0
WINDOW = SimDoor(
    1, "breakable", (WALL - 1.0, ROW - 40.0, SILL), (WALL + 1.0, ROW + 40.0, HIGH), "none", False, True, (), glass=True
)


def _window_yard() -> RegionSource:
    """The yard with that wall and a window in its opening. The link through the opening is that of the open one."""
    far, corner = world.SIDE * world.SPACING + 100.0, (world.SIDE - 1.5) * world.SPACING
    boxes: list[tuple[float, ...]] = [
        (-200.0, -200.0, -20.0, far, far, 0.0),
        (WALL - 4.0, -200.0, 0.0, WALL + 4.0, ROW - 40.0, HIGH),
        (WALL - 4.0, ROW + 40.0, 0.0, WALL + 4.0, far, HIGH),
        (WALL - 4.0, ROW - 40.0, 0.0, WALL + 4.0, ROW + 40.0, SILL),
        # The enemy's corner.
        (corner - 8.0, corner - 8.0, 0.0, corner, far, HIGH),
        (corner - 8.0, corner - 8.0, 0.0, far, corner, HIGH),
    ]
    plain, opening = world.yard(0.0).sim, world._box_mesh(boxes)
    routes = with_jump_links(with_hull_links(plain, opening), opening)
    mesh = world._box_mesh([*boxes, (*WINDOW.mins, *WINDOW.maxs)])
    glass = np.arange(len(mesh.faces)) >= len(opening.faces)
    return RegionSource(
        replace(routes, doors=(WINDOW,)), CollisionMesh(mesh.vertices, mesh.faces, glass_faces=glass, pane_faces=glass)
    )


@pytest.mark.parametrize("broken", [True, False])
@pytest.mark.parametrize("level", RUNS)
def test_a_bot_jumps_through_a_broken_window_and_not_through_a_whole_one(level: str, broken: bool) -> None:
    source = _window_yard()
    start, goal = (world.SPACING, ROW, 0.0), (3 * world.SPACING, ROW, 0.0)
    assert source.mesh is not None
    field = map_world(source.sim, source.mesh).hull_field
    if level == "level1":
        env: Any = world.level1_env(source, start, field=field, jumping=True)
        step = functools.partial(env.step, world.move_to_area(env, world.nearest_area(source, goal)))
    else:
        env = world.level2_env(source, start, goal, field=field, jumping=True)
        step = env.tick
    taken = env.batch.state["breaking_taken"]
    env.batch.state["breaking_taken"] = np.full(np.shape(taken), np.inf if broken else 0.0, np.float32)
    places = []
    for _ in range(60):
        step()
        places.append(np.asarray(env.batch.positions)[0, 0].copy())
    x, _, z = np.asarray(places).T
    # It leaves the floor at a whole window as well.
    assert z.max() > SILL
    if broken:
        assert x.max() > WALL + 24.0
    else:
        assert x.max() < WALL


def test_a_bot_in_the_air_makes_no_step() -> None:
    run, no = jnp.asarray([[RUN_SPEED, 0.0, 0.0]] * 2), jnp.zeros(2, bool)
    volume = step_volume(run, crouched=no, prone=no, climbing=no, airborne=jnp.asarray([True, False]))
    assert np.asarray(volume).tolist() == [0.0, pytest.approx(RUN_SPEED / SPRINT_SPEED)]


def test_the_world_knows_who_is_in_the_air() -> None:
    env = world.level1_env(world.ledge(), FLOOR, jumping=True)
    goto = world.move_to_area(env, world.nearest_area(world.ledge(), TOP))
    in_air = []
    for _ in range(60):
        env.step(goto)
        place, air = np.asarray(env.batch.positions)[0, 0, 2], bool(np.asarray(env.batch.state["airborne"])[0, 0])
        in_air.append(air)
        assert air or min(abs(place), abs(place - LEDGE)) <= 0.5
    assert 2 <= sum(in_air) <= 12
