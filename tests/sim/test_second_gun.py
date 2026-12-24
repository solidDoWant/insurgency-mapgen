"""The second gun of an agent in the JAX engagement: its own ammunition and the delay of a weapon switch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.sim import kits
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.guns import GUNS, Gun, stat_row
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

RIFLE_DRAW, PISTOL_DRAW, PISTOL_RACK = 0.8, 0.5, 1.0
RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, draw=RIFLE_DRAW, rack=1.5)
PISTOL = Gun(
    cycle=0.2, magazine=10, spares=2, chamber=True, tactical=1.5, empty=2.0, draw=PISTOL_DRAW, rack=PISTOL_RACK
)
SWITCH_TICK = 20


def _duel(secondaries: list[Gun | None] | None, *, racked: bool = True, primary: Gun = RIFLE) -> JaxBatch:
    """The attacker holds `primary`; `racked`: its second gun was racked before."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[0.0, 0.0],
        guns=[primary, primary],
        secondaries=secondaries,
    )
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=30.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.state["switch_weapon"] = np.zeros((1, 2), bool)
    if racked and secondaries is not None:
        batch.hook_state[0]["gun_list_racked"][..., 1] = True
    return batch


def _run(batch: JaxBatch, ticks: int, switch_at: int = SWITCH_TICK) -> list[dict[str, Any]]:
    seen = []
    for tick in range(ticks):
        batch.state["switch_weapon"][:] = False
        if tick == switch_at:
            batch.state["switch_weapon"][0, 0] = True
        batch.step()
        own = batch.hook_state[0]
        seen.append({k.removeprefix("gun_"): np.asarray(v)[0] for k, v in own.items() if k.startswith("gun_")})
    return seen


def test_no_shot_fires_until_the_holster_and_draw_times_have_passed() -> None:
    states = _run(_duel([PISTOL, None]), 120)
    assert states[SWITCH_TICK - 1]["shots"][0] > 0  # the rifle was firing
    after = [i for i in range(SWITCH_TICK, len(states)) if states[i]["shots"][0] > 0]
    assert after
    first = after[0]
    # The switch starts at the beginning of the tick it is asked in; the holster of the rifle and the pistol's draw
    # must both have passed before a round leaves.
    assert states[first]["shot_at"][0] >= SWITCH_TICK * TICK + RIFLE_DRAW + PISTOL_DRAW - 1e-4
    assert states[first]["shot_at"][0] < SWITCH_TICK * TICK + RIFLE_DRAW + PISTOL_DRAW + 2 * TICK
    assert all(states[i]["shots"][0] == 0 for i in range(SWITCH_TICK, first))


@pytest.mark.parametrize(
    ("primary", "pistol", "seconds"),
    [
        # Measured in the game: the holster of the first gun plus the draw of the second.
        ("weapon_m4a1", "weapon_m9", 0.5588 + 0.4687),
        ("weapon_rpk", "weapon_makarov", 0.6875 + 0.4687),
    ],
)
def test_a_switch_takes_the_measured_holster_and_draw_of_the_two_guns(
    primary: str, pistol: str, seconds: float
) -> None:
    first, second = kits.kit_guns([primary, pistol], {**GUNS, pistol: stat_row(pistol)})
    states = _run(_duel([second, None], primary=first), 60)
    assert states[SWITCH_TICK - 1]["kit"][0] != states[SWITCH_TICK]["kit"][0]
    shot = next(i for i in range(SWITCH_TICK, len(states)) if states[i]["shots"][0] > 0)
    waited = float(states[shot]["shot_at"][0]) - SWITCH_TICK * TICK
    assert seconds - 1e-4 <= waited <= seconds + TICK


def test_a_first_draw_that_a_switch_breaks_off_counts_as_the_rack_and_the_pistol_racks_in_a_spawn_zone() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    ticks = {r["name"]: r["expected"] for r in golden["values"] if r["name"].startswith("switch_first_draw.")}
    rifle, pistol = kits.kit_guns(["weapon_m4a1", "weapon_m9"], {**GUNS, "weapon_m9": stat_row("weapon_m9")})
    batch = _duel([pistol, None], racked=False, primary=rifle)
    batch.state["in_spawn_zone"] = np.ones((1, 2), bool)
    waits = [_run(batch, 1, switch_at=-1)[0]["wait"][0] + TICK]
    _run(batch, 2, switch_at=-1)
    for _ in range(4):
        # The wait after the tick of a switch runs from the start of that tick until the new gun can fire.
        waits.append(_run(batch, 1, switch_at=0)[0]["wait"][0] + TICK)
        _run(batch, 20, switch_at=-1)
    away, back = ticks["switch_first_draw.m4a1_holster_ticks"], ticks["switch_first_draw.m9_holster_ticks"]
    measured = [
        ticks["switch_first_draw.m4a1_rack_ticks"],
        away + ticks["switch_first_draw.m9_rack_ticks"],
        back + ticks["switch_first_draw.m4a1_return_ticks"],
        away + ticks["switch_first_draw.m9_return_ticks"],
        back + ticks["switch_first_draw.m4a1_return_ticks"],
    ]
    # Each measured part is whole ticks, so a sum of two is up to three ticks off.
    np.testing.assert_allclose(np.asarray(waits) * 64, measured, atol=3.0)


def test_after_the_switch_the_pistol_fires_at_its_own_cycle_from_its_own_magazine() -> None:
    states = _run(_duel([PISTOL, None]), 160)
    assert states[-1]["kit"][0] == 2  # the catalogue row after the two guns
    fired = [i for i in range(SWITCH_TICK, len(states)) if states[i]["shots"][0] > 0]
    times = [float(states[i]["shot_at"][0]) for i in fired]
    assert np.min(np.diff(times)) >= 0.2 - 1e-4
    assert states[fired[0]]["clip"][0] == 10 - 1  # a full pistol magazine, not the rifle's count


def test_each_gun_keeps_its_ammunition_across_switches() -> None:
    batch = _duel([PISTOL, None])
    states = _run(batch, SWITCH_TICK)
    rifle_clip = int(states[-1]["clip"][0])
    assert rifle_clip < 30
    assert states[-1]["list_clip"][0, 1] == 10
    after = _run(batch, 1, switch_at=0)[0]
    assert after["list_clip"][0, 0] == rifle_clip
    assert after["clip"][0] == 10
    assert after["list_mags"][0, 0].tolist()[:3] == [30, 30, 30]


def test_a_reload_under_way_stops_at_the_switch_and_the_gun_keeps_its_rounds() -> None:
    batch = _duel([PISTOL, None])
    batch.hook_state[0]["gun_clip"][0, 0] = 0
    batch.hook_state[0]["gun_estimate"][0, 0] = 0
    batch.state["reload_request"] = np.ones((1, 2), bool)
    states = _run(batch, 1, switch_at=-1)
    batch.state["reload_request"] = np.zeros((1, 2), bool)
    states += _run(batch, SWITCH_TICK + 1, switch_at=SWITCH_TICK - 1)
    assert states[SWITCH_TICK - 1]["kind"][0] == 2  # an empty reload under way
    assert states[SWITCH_TICK + 1]["kind"][0] == 0
    assert states[SWITCH_TICK + 1]["list_clip"][0, 0] == 0


def test_an_agent_without_a_secondary_cannot_switch() -> None:
    states = _run(_duel([None, None]), 60)
    assert all(s["kit"][0] == 0 for s in states)
    states = _run(_duel([None, PISTOL]), 60)
    assert all(s["kit"][0] == 0 for s in states)


def test_a_respawn_gives_the_primary_in_hand_and_a_full_secondary() -> None:
    batch = _duel([PISTOL, None])
    _run(batch, SWITCH_TICK + 1)
    assert batch.hook_state[0]["gun_kit"][0, 0] == 2
    # It died and came back since the last tick: a respawn.
    batch.state["respawns"][0, 0] += 1
    state = _run(batch, 1, switch_at=-1)[0]
    assert state["kit"][0] == 0
    assert state["list_kit"][0].tolist() == [0, 2, -1, -1]  # no third gun, and this duel gives no knife
    assert state["list_clip"][0, 1] == 10


def test_a_gun_not_yet_racked_takes_its_rack_time_when_drawn() -> None:
    states = _run(_duel([PISTOL, None], racked=False), 160, switch_at=60)
    fired = [i for i in range(60, len(states)) if states[i]["shots"][0] > 0]
    assert states[fired[0]]["shot_at"][0] >= 60 * TICK + RIFLE_DRAW + PISTOL_RACK - 1e-4


def test_the_switch_is_refused_with_bullet_damage_and_without_guns() -> None:
    with pytest.raises(ValueError, match="secondary guns need guns"):
        JaxEngagement(["rifle"], secondaries=[PISTOL])
    # A second gun may fire bullets, but only when its weapon is named: the name gives its damage rows.
    with pytest.raises(ValueError, match="need the weapon name of each secondary"):
        JaxEngagement(["rifle"], guns=[RIFLE], secondaries=[PISTOL], bullet_weapons=["weapon_m4a1"])
