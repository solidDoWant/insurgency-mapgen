"""An objective on a ledge that only a jump reaches, at levels 1 and 2: with the jump on a bot gets there by its own
jump, and with it off it stays on the floor."""

from __future__ import annotations

import functools
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import jumping
from mapgen.sim.hullroutes import with_hull_links
from mapgen.sim.jumplinks import JumpEdge, with_jump_links
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.regions import RegionSource
from mapgen.sim.stepperception import step_volume
from tests.sim import parity_world as world

LEDGE = 44.0
FLOOR = (3 * world.SPACING, world.SPACING, 0.0)
# The area behind the ledge: level 1 orders a bot to the next area of its way.
TOP = (world.SPACING, world.SPACING, LEDGE)
RUNS = {"level1": world.run_level1, "level2": world.run_level2}


@functools.cache
def ledge(height: float = LEDGE) -> RegionSource:
    """The parity yard with a ledge of `height` and no stairs: its links checked with the walk and with the jump."""
    yard = world.yard(height)
    assert yard.mesh is not None
    walked = with_hull_links(yard.sim, yard.mesh)
    return RegionSource(with_jump_links(walked, yard.mesh), yard.mesh)


def test_only_a_jump_passes_the_ledge_and_no_jump_a_higher_one() -> None:
    assert any(isinstance(e, JumpEdge) for _, e in ledge().sim.usable_edges("human"))
    assert not any(isinstance(e, JumpEdge) for _, e in ledge(56.0).sim.usable_edges("human"))


@pytest.mark.parametrize("level", RUNS)
def test_a_bot_jumps_onto_the_ledge_of_its_objective(level: str) -> None:
    trace = RUNS[level](ledge(), FLOOR, TOP, 60, jumping=True)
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
    trace = RUNS[level](ledge(), FLOOR, TOP, 60, jumping=False)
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


def test_a_bot_in_the_air_makes_no_step() -> None:
    run, no = jnp.asarray([[RUN_SPEED, 0.0, 0.0]] * 2), jnp.zeros(2, bool)
    volume = step_volume(run, crouched=no, prone=no, climbing=no, airborne=jnp.asarray([True, False]))
    assert np.asarray(volume).tolist() == [0.0, pytest.approx(RUN_SPEED / SPRINT_SPEED)]


def test_the_world_knows_who_is_in_the_air() -> None:
    env = world.level1_env(ledge(), FLOOR, jumping=True)
    goto = world.move_to_area(env, world.nearest_area(ledge(), TOP))
    in_air = []
    for _ in range(60):
        env.step(goto)
        place, air = np.asarray(env.batch.positions)[0, 0, 2], bool(np.asarray(env.batch.state["airborne"])[0, 0])
        in_air.append(air)
        assert air or min(abs(place), abs(place - LEDGE)) <= 0.5
    assert 2 <= sum(in_air) <= 12
