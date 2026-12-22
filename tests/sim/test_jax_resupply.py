"""Resupply zones, their delay and pending kit changes on the JAX core, with guns built in code."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxresupply import JaxResupply
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0)
BOLT = Gun(
    cycle=1.5,
    magazine=5,
    spares=10,
    round_by_round=True,
    first_round=1.0,
    per_round=0.8,
    chamber_time=0.4,
    interrupt=0.5,
    finish=0.2,
)
# Ticks between two resupplies: the 15 seconds of the checkpoint cfg's delay, read here from the cfg value.
DELAY_TICKS = round(15.0 / TICK)


def _batch(areas: list[int], teams: list[int], *, kits: tuple[Gun, ...] = ()) -> JaxBatch:
    """Agents standing in `areas` of the corridor map (attackers spawn in area 1, defenders in area 10),
    with rifles and no deaths; the resupply hook first, the engagement second."""
    agents = [AgentSpec(team, ((area,),)) for area, team in zip(areas, teams, strict=True)]
    engagement = JaxEngagement(
        ["rifle"] * len(agents), rate_scales=[0.0] * len(agents), guns=[RIFLE] * len(agents), kits=kits
    )
    return JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=1,
        time_limit=120.0,
        hooks=(JaxResupply(), engagement),
        ends_on_arrival=False,
    )


def _run(batch: JaxBatch, ticks: int) -> list[dict[str, Any]]:
    """Round 0 after each of `ticks` ticks: who resupplied, and the gun state."""
    seen = []
    for _ in range(ticks):
        batch.step()
        guns = {k.removeprefix("gun_"): np.asarray(v)[0].copy() for k, v in batch.hook_state[1].items()}
        seen.append({"resupplied": np.asarray(batch.state["resupplied"])[0].copy(), **guns})
    return seen


def test_an_agent_in_its_zone_is_refreshed_once_per_delay_however_long_it_stays() -> None:
    states = _run(_batch([1], [ATTACK]), 2 * DELAY_TICKS + 5)
    ticks = [i for i, s in enumerate(states) if s["resupplied"][0]]
    assert ticks == [ticks[0], ticks[0] + DELAY_TICKS, ticks[0] + 2 * DELAY_TICKS]


def test_an_agent_outside_its_own_zone_is_never_refreshed() -> None:
    # The defender stands in the attackers' zone, the attacker in no zone.
    states = _run(_batch([1, 5], [DEFEND, ATTACK]), DELAY_TICKS + 5)
    assert not any(s["resupplied"].any() for s in states)


def test_a_resupply_fills_the_gun_and_the_magazines_and_not_before() -> None:
    batch = _batch([1], [ATTACK])
    first = _run(batch, 1)[0]
    assert first["resupplied"][0]
    own = batch.hook_state[1]
    own["gun_clip"][0, 0], own["gun_mags"][0, 0] = 3, [0, 0, 10]
    # The agent believes its gun is full, so it starts no reload of its own.
    own["gun_estimate"][0, 0] = RIFLE.magazine
    states = _run(batch, DELAY_TICKS)
    before, at = states[DELAY_TICKS - 2], states[DELAY_TICKS - 1]
    assert not before["resupplied"][0]
    assert at["resupplied"][0]
    assert (int(before["clip"][0]), before["mags"][0].tolist()) == (3, [0, 0, 10])
    assert (int(at["clip"][0]), at["mags"][0].tolist()) == (30, [30, 30, 30])


def test_a_resupply_restores_full_health_and_not_before() -> None:
    batch = _batch([1], [ATTACK])
    batch.state["health"] = np.full((1, 1), 40.0, np.float32)
    _run(batch, 1)
    assert float(np.asarray(batch.state["health"])[0, 0]) == 100.0
    batch.state["health"] = np.full((1, 1), 40.0, np.float32)
    _run(batch, DELAY_TICKS - 1)
    assert float(np.asarray(batch.state["health"])[0, 0]) == 40.0
    _run(batch, 1)
    assert float(np.asarray(batch.state["health"])[0, 0]) == 100.0


def test_a_pending_kit_change_is_held_until_the_next_resupply() -> None:
    batch = _batch([1], [ATTACK], kits=(BOLT,))
    _run(batch, 1)
    batch.hook_state[1]["gun_pending"][0, 0] = 1  # the catalogue's entry after the agents' own guns
    states = _run(batch, DELAY_TICKS)
    before, at = states[DELAY_TICKS - 2], states[DELAY_TICKS - 1]
    assert (int(before["kit"][0]), int(before["pending"][0]), int(before["clip"][0])) == (0, 1, 30)
    assert at["resupplied"][0]
    assert (int(at["kit"][0]), int(at["pending"][0]), int(at["clip"][0])) == (1, -1, BOLT.magazine)
    assert at["mags"][0].tolist() == [BOLT.spares, 0, 0]


def test_a_pending_kit_change_applies_at_a_respawn() -> None:
    agents = [AgentSpec(ATTACK, ((5,),))]
    engagement = JaxEngagement(["rifle"], guns=[RIFLE], kits=(BOLT,))
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=30.0, hooks=(engagement,), ends_on_arrival=False
    )
    own = batch.hook_state[0]
    own["gun_pending"][0, 0] = 1
    batch.step()
    assert int(np.asarray(batch.hook_state[0]["gun_kit"])[0, 0]) == 0
    # The gun state saw the agent dead last tick, so this tick is its respawn.
    batch.hook_state[0]["gun_alive"][0, 0] = False
    batch.step()
    after = batch.hook_state[0]
    assert int(np.asarray(after["gun_kit"])[0, 0]) == 1
    assert int(np.asarray(after["gun_pending"])[0, 0]) == -1
    assert int(np.asarray(after["gun_clip"])[0, 0]) == BOLT.magazine


def test_an_empty_reserve_stops_reloads_and_the_gun_fires_no_more() -> None:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1, 0.1], rate_scales=[0.0, 0.0], guns=[RIFLE, RIFLE])
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=30.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.hook_state[0]["gun_mags"][0, 0] = [0, 0, 0]
    seen = []
    for _ in range(100):
        batch.step()
        own = batch.hook_state[0]
        seen.append({k: np.asarray(own[f"gun_{k}"])[0, 0].copy() for k in ("clip", "shots", "kind", "mags")})
    fired = sum(int(s["shots"]) for s in seen)
    assert fired == RIFLE.magazine
    empty_at = next(i for i, s in enumerate(seen) if s["clip"] == 0)
    assert all(s["kind"] == 0 and s["clip"] == 0 and s["shots"] == 0 for s in seen[empty_at + 1 :])
