"""A kit's M26A2 is a frag that goes off at its first contact, and a dud when a player is what it touches."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import directhit, explosives, grenadeenv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import GONE_OFF, NOTHING, PENDING, ExplosiveFeatures
from mapgen.sim.grenadeenv import BODY_SHARE
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies
from mapgen.sim.jaxexplosives import DROP_SECONDS, JaxExplosives
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnKit
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_batch_reload_throw import _team
from tests.sim.test_kit_table import RIFLEMAN, _table
from tests.sim.test_player_throw_landing import _level0_throw

OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
MOLOTOV = list(grenadeenv.ENTITIES).index("molotov")


def _kit(*weapons: str) -> DrawnKit:
    return DrawnKit(RIFLEMAN, "security", explosives=tuple((w, 1) for w in weapons))


M26, M67, BOTH = _kit("weapon_m26a2"), _kit("weapon_m67"), _kit("weapon_m26a2", "weapon_m67")


def _throw(kit: DrawnKit, defender: int = 10) -> JaxBatch:
    """Agent 0 with `kit` throws a frag from the first area to the sixth, 500 units away."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((defender,),))]
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(kind=0, area=6)}, [1]),
        JaxKits(_table([[kit], [_kit()]])),
        JaxExplosives(
            explosives.build_tables(sim, OPEN_FIELD),
            [{}, {}],
            features=ExplosiveFeatures(frag=True, smoke=True),
            policy_throws=True,
        ),
    )
    return JaxBatch(sim, agents, seed=3, rounds=1, time_limit=12.0, hooks=hooks, ends_on_arrival=False)


def _own(batch: JaxBatch, name: str) -> Any:
    return np.asarray(batch.hook_state[2][name])[0]


def _until(batch: JaxBatch, state: int, ticks: int = 400) -> int:
    """Steps until the one thrown grenade is in `state`; the ticks that took."""
    for tick in range(ticks):
        batch.step()
        (slots,) = np.nonzero(_own(batch, "land_release") >= 0)
        if slots.size and _own(batch, "command_state")[slots[0]] == state:
            return tick
    raise AssertionError(f"no grenade reached state {state}")


def _slot(batch: JaxBatch) -> int:
    (slot,) = np.flatnonzero(_own(batch, "land_release") >= 0)
    return int(slot)


def test_it_leaves_the_hand_as_a_frag_does_and_goes_off_where_it_first_touches() -> None:
    batch = _throw(M26)
    _until(batch, PENDING)
    slot = _slot(batch)
    press, release = _own(batch, "command_tick")[slot], _own(batch, "land_release")[slot]
    assert release - press == round(grenadeenv.RELEASE[0] / TICK)
    # Its flight is the molotov's, which goes off at its first contact too.
    point, seconds, thrown_after = _level0_throw(MOLOTOV)
    air = (_own(batch, "blast_tick")[slot] - release) * TICK
    assert air == pytest.approx(seconds - thrown_after, abs=2 * TICK)
    np.testing.assert_allclose(_own(batch, "land_point")[slot], point, atol=1e-2)


@pytest.mark.parametrize("kit", [M67, BOTH], ids=["m67", "m67 and m26a2"])
def test_a_timed_frag_of_the_kit_goes_off_at_its_fuse(kit: DrawnKit) -> None:
    batch = _throw(kit)
    _until(batch, PENDING)
    slot = _slot(batch)
    held = (_own(batch, "blast_tick")[slot] - _own(batch, "command_tick")[slot]) * TICK
    assert held == pytest.approx(grenadeenv.FUSE_START[0] + grenadeenv.FUSES[0], abs=2 * TICK)


def test_one_that_touches_a_player_hurts_by_the_touch_and_never_goes_off() -> None:
    timed, contact = _throw(M67, defender=6), _throw(M26, defender=6)
    lost = []
    for batch in (timed, contact):
        for _ in range(400):
            batch.step()
        lost.append(100.0 - float(np.asarray(batch.state["health"])[0, 1]))
    assert _own(timed, "command_state")[_slot(timed)] == GONE_OFF
    assert _own(contact, "command_state")[_slot(contact)] == NOTHING
    # The same touch hurts both; only the timed one has a blast after it.
    assert 0.0 < lost[1] < 1200.0 * directhit.DAMAGE_PER_SPEED
    assert lost[0] > lost[1]


@pytest.mark.parametrize(("kit", "seconds"), [(M26, DROP_SECONDS), (M67, grenadeenv.FUSES[0])])
def test_one_dropped_by_a_thrower_who_dies_with_it_armed(kit: DrawnKit, seconds: float) -> None:
    batch = _throw(kit)
    _until(batch, PENDING)
    for _ in range(100):
        batch.step()
    slot = _slot(batch)
    died = _until_dead(batch)
    fuse = (_own(batch, "blast_tick")[slot] - died) * TICK
    assert fuse == pytest.approx(seconds, abs=2 * TICK)


def _until_dead(batch: JaxBatch) -> int:
    alive = np.asarray(batch.state["alive"]).copy()
    alive[0, 0] = False
    batch.state["alive"] = alive
    died = int(np.asarray(batch.state["tick"]).reshape(-1)[0])
    batch.step()
    return died


@pytest.mark.parametrize(("contact", "share"), [(True, 1.0 - BODY_SHARE), (False, 0.0)])
def test_it_reaches_an_eye_behind_a_wall_up_to_its_own_penetration_radius(contact: bool, share: float) -> None:
    batch = _throw(M26)
    batch.step()
    hook = batch.hooks[2]
    assert isinstance(hook, JaxExplosives)
    # Every area is behind a wall from every other, so only the penetration radius lets a blast through.
    hook._blast = jnp.zeros_like(hook._blast)
    eye = np.asarray(batch._eyes(batch.state))[1]
    # 45 units from the eye: past the M67's 40, within the M26A2's 50.
    point = jnp.asarray(eye - [45.0, 0.0, 0.0])[None] - hook._rise[jnp.zeros(1, jnp.int32)]
    kinds, sources = jnp.zeros(1, jnp.int32), jnp.zeros(1, jnp.int32)
    shares = hook._shares(
        batch, jnp.ones(1, bool), point, kinds, sources, batch.state, {}, jnp.full(1, contact)
    )
    assert float(shares[0, 1]) == pytest.approx(share)
