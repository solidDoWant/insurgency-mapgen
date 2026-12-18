"""The NumPy core's flash view turns like the JAX core's when `view_turns` is on."""

from __future__ import annotations

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, turning
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveFeatures, Explosives
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import new_batch

NO_WALL = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))


def _yaws(view_turns: bool) -> np.ndarray:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((3,),)), AgentSpec(ATTACK, ((7,),))]
    tables = explosives.build_tables(sim, NO_WALL)
    hook = Explosives(tables, [{"flash": 1}] * 3, [], features=ExplosiveFeatures(flash=True), view_turns=view_turns)
    batch = new_batch("numpy", sim, agents, seed=1, rounds=1, time_limit=30.0, hooks=(hook,), ends_on_arrival=False)
    out = []
    for _ in range(10):
        batch.step()
        out.append(hook.state["view_yaw"][0].copy())
    return np.array(out)


def test_the_view_turns_no_faster_than_the_motor_limit_a_tick_when_switched_on() -> None:
    limit = np.radians(turning.turn_limit("stand").yaw) * TICK
    yaws = _yaws(True)
    steps = np.abs(np.diff(np.vstack([np.zeros(3), yaws]), axis=0))
    assert steps.max() <= limit + 1e-6
    assert steps.max() > 0  # it does turn


def test_the_old_stand_in_view_snaps_to_its_target_in_one_tick_when_the_switch_is_off() -> None:
    limit = np.radians(turning.turn_limit("stand").yaw) * TICK
    assert np.abs(_yaws(False)[0]).max() > limit
