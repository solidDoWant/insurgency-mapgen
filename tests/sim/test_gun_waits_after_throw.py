"""A gun fires no round from the press of a throw until the grenade has left the hand and the gun is drawn again."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveCommand, ExplosiveFeatures
from mapgen.sim.grenadeenv import MOLOTOV_RELEASE, RELEASE
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.level0order import to_intents
from tests.sim import parity_puppets as puppets
from tests.sim import parity_world as world
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

WEAPON = "weapon_m4a1"
# The rifle was ready this long after a player took it in the hand (engine check, `rack.<weapon>.pickup.wait.ready`).
GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
DRAW = float(next(v["expected"] for v in GOLDEN["values"] if v["name"] == f"rack.{WEAPON}.pickup.wait.ready"))
THROW_TICK = 40  # after the rack at the spawn


def _shots(kind: str | None, *, held: int = 1, until: int = 150) -> list[int]:
    """The rounds of each tick of a bot with an enemy in sight all the time, which throws `kind` at `THROW_TICK`."""
    sim = corridor_map(sight=10)
    tables = explosives.build_tables(sim, CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int)))
    commands = [] if kind is None else [ExplosiveCommand(0, THROW_TICK, 0, kind, 3)]
    features = ExplosiveFeatures(frag=True, smoke=True, flash=True, fire=True)
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((6,),))]
    guns = JaxEngagement(["rifle", "rifle"], rate_scales=[0.0, 0.0], guns=[GUNS[WEAPON]] * 2)
    throws = JaxExplosives(tables, [{} if kind is None else {kind: held}, {}], commands, features=features)
    batch = JaxBatch(sim, agents, seed=3, rounds=1, time_limit=30.0, hooks=(throws, guns), ends_on_arrival=False)
    # A magazine that does not run dry in the time of the test.
    batch.hook_state[-1]["gun_clip"][:] = 10_000
    shots = []
    for _ in range(until):
        batch.step()
        shots.append(int(np.asarray(batch.hook_state[-1]["gun_shots"])[0, 0]))
    return shots


@pytest.mark.parametrize("kind", ["frag", "smoke", "flash", "fire"])
def test_a_thrower_with_the_trigger_held_fires_only_once_its_gun_is_drawn(kind: str) -> None:
    shots = _shots(kind)
    assert sum(shots[THROW_TICK - 3 : THROW_TICK - 1]) > 0
    fired = [i + 1 for i, n in enumerate(shots) if n > 0 and i + 1 > THROW_TICK]
    # The step that ends at `first * TICK` holds the first round.
    release = MOLOTOV_RELEASE if kind == "fire" else RELEASE[0]
    ready = THROW_TICK * TICK + release + DRAW
    assert fired[0] * TICK >= ready - TICK / 2
    if kind != "flash":  # its own flash blinds the thrower for longer than that
        assert fired[0] * TICK <= ready + 2 * TICK


def test_a_refused_throw_costs_no_gun_time() -> None:
    assert _shots("frag", held=0, until=60) == _shots(None, until=60)


def _fires_and_throws(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """Holds the trigger whatever its order says, and throws all its frags at the area in its carry."""
    del params, own
    frag = jnp.int32(KINDS.index("frag"))
    return to_intents(order)._replace(fire=jnp.bool_(True), throw_kind=frag, throw_area=carry), carry


def test_a_level0_that_always_fires_waits_for_its_gun_after_a_throw() -> None:
    source = world.yard(sees=True)
    env = world.level1_env(source, world.FLOOR_START, _fires_and_throws, carry=jnp.int32(-1))
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    throws: Any = next(h for h in env.batch.hooks if isinstance(h, JaxExplosives))
    puppets.step_level1(env, stay)
    here = int(np.asarray(env.batch.state["area_index"])[0, 0])
    frag = int(throws._land_kind[KINDS.index("frag")])
    can = np.asarray(throws._throw)[0, here] & np.asarray(throws._land_valid)[0, here, :, frag]
    # A throw names its area by the area's id. The far one keeps the blast off the thrower.
    area = np.flatnonzero(np.asarray(throws._area_index) == np.flatnonzero(can)[-1])[0]
    world.set_carry(env, jnp.full((1, 1), area, jnp.int32))
    shots, busy = [], []
    for tick in range(2, 60):
        puppets.step_level1(env, stay)
        free_at = float(np.asarray(env.batch.state["hands_free_at"])[0, 0])
        shots.append(int(np.asarray(env.batch.state["shots_fired"])[0, 0]))
        busy.append(free_at > 0 and free_at + DRAW / 2 > tick * TICK)
    # From the throw until the gun is up no round leaves, and before and after it the gun fires.
    first, last = busy.index(True), len(busy) - 1 - busy[::-1].index(True)
    assert (last - first + 1) * TICK >= RELEASE[0]
    assert not any(shots[first : last + 1])
    assert any(shots[last + 1 :])
