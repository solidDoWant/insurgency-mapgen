"""A kit's M26A2 is a frag that goes off at its first contact, and a dud when a player is what it touches."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import explosives, grenadeenv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import GONE_OFF, PENDING, ExplosiveFeatures
from mapgen.sim.grenadeenv import BODY_SHARE
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies
from mapgen.sim.jaxexplosives import DROP_SECONDS, JaxExplosives
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.kit_draw import DrawnKit
from mapgen.sim.settings import GameSettings
from mapgen.sim.thrown import thrown_names, values
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.parity_cases_life import contact_frag
from tests.sim.test_batch_reload_throw import _team
from tests.sim.test_kit_table import RIFLEMAN, _table
from tests.sim.test_player_throw_landing import _level0_throw

OPEN_FIELD = CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=int))
MOLOTOV = list(grenadeenv.ENTITIES).index("molotov")
_GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
# What the server library and the theater say of the M26A2.
READ = next(r for r in _GOLDEN["static_reads"] if r["name"] == "grenade_m26a2.contact")["expected"]


def _kit(*weapons: str) -> DrawnKit:
    return DrawnKit(RIFLEMAN, "security", explosives=tuple((w, 1) for w in weapons))


M26, M67, BOTH = _kit("weapon_m26a2"), _kit("weapon_m67"), _kit("weapon_m26a2", "weapon_m67")


def _throw(kit: DrawnKit, defender: int = 10, *, friend: bool = False) -> JaxBatch:
    """Agent 0 with `kit` throws a frag from the first area to the sixth, 500 units away. Agent 1 stands in the area
    `defender` and is an enemy, or a teammate who is hurt as one (`friend`)."""
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(ATTACK if friend else DEFEND, ((defender,),))]
    hooks = (
        JaxPolicies(sim, {ATTACK: _team(kind=0, area=6)}, [1]),
        JaxKits(_table([[kit], [_kit()]])),
        JaxExplosives(
            explosives.build_tables(sim, OPEN_FIELD),
            [{}, {}],
            features=ExplosiveFeatures(frag=True, smoke=True, fuse_timing=True),
            policy_throws=True,
            game_settings=GameSettings(friendly_fire_damage=1.0, friendly_fire_damage_spawn_area=1.0),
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


@pytest.mark.parametrize("friend", [False, True])
def test_one_that_touches_a_player_goes_off_on_the_body(friend: bool) -> None:
    batch = _throw(M26, defender=6, friend=friend)
    batch.state["health"] = np.full_like(np.asarray(batch.state["health"]), 1000.0)
    _until(batch, GONE_OFF)
    slot = _slot(batch)
    place, body = _own(batch, "land_point")[slot], np.asarray(batch.state["positions"])[0, 1]
    assert np.linalg.norm((place - body)[:2]) < 24.0
    lost = 1000.0 - float(np.asarray(batch.state["health"])[0, 1])
    # The game: 155 to 157 from the blast, and an enemy loses 20 to the touch besides.
    blast = lost if friend else lost - 20.0
    assert 145.0 < blast < 160.0


@pytest.mark.parametrize(("kit", "seconds"), [(M26, DROP_SECONDS), (M67, grenadeenv.FUSES[0])])
def test_one_dropped_by_a_thrower_who_dies_with_it_armed(kit: DrawnKit, seconds: float) -> None:
    batch = _throw(kit)
    _until(batch, PENDING)
    # The thrower dies now, before the grenade has left the hand.
    for _ in range(5):
        batch.step()
    alive = np.asarray(batch.state["alive"]).copy()
    alive[0, 0] = False
    batch.state["alive"] = alive
    assert (_until(batch, GONE_OFF) + 1) * TICK == pytest.approx(seconds, abs=2 * TICK)


_EYE_ALONE: Final = 1.0 - BODY_SHARE  # the eye without the body


@pytest.mark.parametrize(("contact", "share"), [(True, _EYE_ALONE), (False, 0.0)])
def test_it_reaches_an_eye_behind_a_wall_up_to_its_own_penetration_radius(contact: bool, share: float) -> None:
    item = thrown_names().index("weapon_m26a2")
    assert values("weapon_m26a2").penetration == READ["penetration_radius"]
    batch = _throw(M26)
    batch.step()
    hook = batch.hooks[2]
    assert isinstance(hook, JaxExplosives)
    # Every area is behind a wall from every other, so only the penetration radius lets a blast through.
    assert hook._blast is not None
    hook._blast = jnp.zeros_like(hook._blast)
    core = {k: v[0] for k, v in batch.state.items()}
    eye = np.asarray(batch._eyes(core))[1]
    # 45 units from the eye: past the M67's 40, within the M26A2's 50.
    point = jnp.asarray(eye - [45.0, 0.0, 0.0])[None] - hook._rise[jnp.zeros(1, jnp.int32)]
    kinds, sources = jnp.zeros(1, jnp.int32), jnp.zeros(1, jnp.int32)
    profiles = hook._profile(kinds, jnp.full(1, item if contact else -1))
    shares = hook._shares(batch, jnp.ones(1, bool), point, kinds, sources, core, {}, profiles)
    assert float(shares[0, 1]) == pytest.approx(share)


@pytest.mark.parametrize("level", ["level1", "level2"])
def test_both_levels_play_it_for_the_frag_of_a_drawn_kit(level: str) -> None:
    released, after_touch = contact_frag(level)
    cooked, _ = contact_frag(level, contact=False)
    # Thrown at once and off where it touches; a timed one is held to go off as it lands.
    assert released == round(grenadeenv.RELEASE[0] / TICK) < cooked
    assert after_touch == pytest.approx(0.0, abs=1.0)
