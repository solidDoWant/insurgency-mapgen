"""Resupply zones, their delay and pending kit changes on the JAX core, with guns built in code."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxresupply import (
    HEALTH_AFTER,
    QUICK_COUNT,
    QUICK_DELAY,
    JaxResupply,
)
from mapgen.sim.settings import ROUND_SERVER, GameSettings
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=0.0)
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
    rack=0.0,
)
# Ticks between two resupplies: the 15 seconds of the checkpoint cfg's delay, read here from the cfg value.
DELAY_TICKS = round(15.0 / TICK)


def _batch(
    areas: list[int], teams: list[int], *, kits: tuple[Gun, ...] = (), settings: GameSettings = ROUND_SERVER
) -> JaxBatch:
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
        hooks=(JaxResupply(settings), engagement),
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


def _use_up(batch: JaxBatch, agent: int = 0) -> None:
    """The agent has 3 rounds in its gun and 10 in one magazine. It believes that its gun is full, so it starts no
    reload."""
    own = batch.hook_state[1]
    own["gun_clip"][0, agent], own["gun_mags"][0, agent] = 3, [0, 0, 10]
    own["gun_estimate"][0, agent] = RIFLE.magazine


def _refreshes(batch: JaxBatch, ticks: int) -> list[int]:
    """The ticks (1 is the first) at which agent 0 resupplied, while its gun is used up again after each tick."""
    seen = []
    for k in range(ticks):
        _use_up(batch)
        batch.step()
        if np.asarray(batch.state["resupplied"])[0, 0]:
            seen.append(k + 1)
    return seen


def test_the_times_of_a_resupply_are_the_games() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    reads = {r["name"]: r["expected"] for r in golden["static_reads"]}
    assert reads["resupply.seconds_between_two"] == {"later": ROUND_SERVER.resupply_delay, "quick": QUICK_DELAY}
    assert ROUND_SERVER.resupply_delay_max == ROUND_SERVER.resupply_delay
    quick = {
        "resupplies": QUICK_COUNT,
        "seconds": ROUND_SERVER.resupply_grace,
        "seconds_in_the_spawn_zone": ROUND_SERVER.resupply_grace_initial,
    }
    assert reads["resupply.quick"] == quick
    assert reads["resupply.heals_a_life_older_than"] == HEALTH_AFTER


def test_a_new_life_has_four_quick_resupplies_and_then_one_each_15_seconds() -> None:
    # The use of the magazines shows after the first tick.
    seen = _refreshes(_batch([1], [ATTACK]), 2 * DELAY_TICKS + 30)
    assert seen == [2, 7, 12, 17, 17 + DELAY_TICKS, 17 + 2 * DELAY_TICKS]


def test_a_server_with_other_settings_has_other_times() -> None:
    # 3 s, and 1 s more for each resupply of this life, at most 9 s; no quick ones after the first 0.8 s.
    settings = replace(
        ROUND_SERVER,
        resupply_delay=3.0,
        resupply_delay_max=9.0,
        resupply_penalty=1.0,
        resupply_grace=0.8,
        resupply_grace_initial=0.0,
    )
    seen = _refreshes(_batch([1], [ATTACK], settings=settings), 450)
    assert np.diff(seen).tolist() == [5, 50, 60, 70, 80, 90, 90]


@pytest.mark.parametrize(("left", "quick"), [(False, True), (True, False)])
def test_a_life_of_20_seconds_has_the_short_delay_only_in_the_spawn_zone_it_never_left(left: bool, quick: bool) -> None:
    batch = _batch([1], [ATTACK])
    _run(batch, round(20.0 / TICK))
    batch.hook_state[0]["left_spawn"][0, 0] = left
    first = _refreshes(batch, 20)
    # The first one of the round works at once in both.
    assert first[0] == 2
    assert (len(first) > 1) is quick


def test_a_respawn_gives_the_quick_resupplies_back() -> None:
    batch = _batch([1], [ATTACK])
    _refreshes(batch, 40)
    batch.state["respawns"][0, 0] += 1
    assert len(_refreshes(batch, 40)) == QUICK_COUNT


def test_an_agent_with_a_full_kit_or_with_a_few_rounds_gone_asks_for_nothing() -> None:
    batch = _batch([1], [ATTACK])
    batch.hook_state[1]["gun_clip"][0, 0] = 5
    batch.hook_state[1]["gun_estimate"][0, 0] = RIFLE.magazine
    assert not any(s["resupplied"].any() for s in _run(batch, 10))


def test_an_agent_outside_its_own_zone_is_never_refreshed() -> None:
    # The defender stands in the attackers' zone, the attacker in no zone.
    batch = _batch([1, 5], [DEFEND, ATTACK])
    for agent in (0, 1):
        _use_up(batch, agent)
    assert not any(s["resupplied"].any() for s in _run(batch, DELAY_TICKS + 5))


def test_a_resupply_fills_the_gun_and_the_magazines() -> None:
    batch = _batch([1], [ATTACK])
    _use_up(batch)
    before, at = _run(batch, 2)
    assert not before["resupplied"][0]
    assert (int(before["clip"][0]), before["mags"][0].tolist()) == (3, [0, 0, 10])
    assert at["resupplied"][0]
    assert (int(at["clip"][0]), at["mags"][0].tolist()) == (30, [30, 30, 30])


def test_a_resupply_heals_only_in_a_life_older_than_60_seconds() -> None:
    batch = _batch([1], [ATTACK])
    batch.state["health"] = np.full((1, 1), 40.0, np.float32)
    _use_up(batch)
    states = _run(batch, round(HEALTH_AFTER / TICK))
    assert [i for i, s in enumerate(states) if s["resupplied"][0]] == [1]
    assert float(np.asarray(batch.state["health"])[0, 0]) == 40.0
    # Its health alone is reason enough now.
    assert _run(batch, 1)[0]["resupplied"][0]
    assert float(np.asarray(batch.state["health"])[0, 0]) == 100.0


def test_a_pending_kit_change_applies_at_the_next_resupply() -> None:
    batch = _batch([1], [ATTACK], kits=(BOLT,))
    _run(batch, 1)
    batch.hook_state[1]["gun_pending"][0, 0] = 1  # the catalogue's entry after the agents' own guns
    before, at = _run(batch, 2)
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
    # It died and came back since the last tick: a respawn.
    batch.state["respawns"][0, 0] += 1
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
