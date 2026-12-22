"""Racking on the JAX core: a gun's first shot after a spawn, a respawn or a resupply waits for its rack."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import loadout
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.constants import TICK
from mapgen.sim.features import Features
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxplay import JaxPlayError, prepare
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.jaxscripted import (
    attack_state,
    attack_tables,
    defend_state,
    defend_tables,
    jax_params,
    round_keys,
    scripted_attackers,
    scripted_defenders,
)
from mapgen.sim.kits import (
    attacker_weapons,
    defender_weapons,
    kit_guns,
    missing_racks,
    rack_stand_ins,
    report_block,
)
from mapgen.sim.policy import team_observations
from mapgen.sim.routes import RouteBook
from mapgen.sim.scripted import ScriptedParams
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.test_jax_scripted import _step
from tests.sim.test_scripted import two_route_map

GOLDEN = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
RACK = 1.5
RIFLE = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=RACK)
REACTION = 0.1
# Ticks between two resupplies: the 15 seconds of the checkpoint cfg's delay, read here from the cfg value.
DELAY_TICKS = round(15.0 / TICK)


def _duel(*, racking: bool, resupply: bool = False, gun: Gun = RIFLE) -> JaxBatch:
    """An attacker in its spawn zone (area 1) and a defender in sight at area 10; nobody dies."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"], reactions=[REACTION] * 2, rate_scales=[0.0] * 2, guns=[gun, gun], racking=racking
    )
    hooks: tuple[Any, ...] = (JaxResupply(), engagement) if resupply else (engagement,)
    return JaxBatch(corridor_map(), agents, seed=3, rounds=1, time_limit=40.0, hooks=hooks, ends_on_arrival=False)


def _steps(batch: JaxBatch, ticks: int) -> list[dict[str, Any]]:
    """Round 0 after each of `ticks` ticks: the engagement's gun state and the published racking flags."""
    hook = len(batch.hooks) - 1
    seen = []
    for _ in range(ticks):
        batch.step()
        own = batch.hook_state[hook]
        state = {k.removeprefix("gun_"): np.asarray(v)[0].copy() for k, v in own.items() if k.startswith("gun_")}
        state["racking"] = np.asarray(batch.state["racking"])[0].copy()
        seen.append(state)
    return seen


def _first_shot(states: list[dict[str, Any]], agent: int, after: int = 0) -> float:
    return next(float(s["shot_at"][agent]) for s in states[after:] if s["shots"][agent] > 0)


def test_with_racking_the_first_shot_after_the_spawn_waits_for_the_rack_and_not_longer() -> None:
    first = _first_shot(_steps(_duel(racking=True), 200), 0)
    assert RACK - 1e-4 <= first <= RACK + TICK


def test_without_racking_the_first_shot_comes_after_the_reaction_time_only() -> None:
    first = _first_shot(_steps(_duel(racking=False), 200), 0)
    assert first < REACTION + 2 * TICK


def test_the_end_of_the_first_draw_marks_the_gun_racked_and_the_agent_stops_waiting() -> None:
    states = _steps(_duel(racking=True), 200)
    shot = next(i for i, s in enumerate(states) if s["shots"][0] > 0)
    racked = next(i for i, s in enumerate(states) if s["racked"][0])
    assert racked in (shot - 1, shot)
    assert racked == round(RACK / TICK) - 1
    assert all(s["racking"][0] for s in states[:racked])
    assert states[shot]["racked"][0]
    assert not any(s["racking"][0] for s in states[racked:])


def test_a_resupply_unracks_the_gun_and_the_next_shot_waits_for_the_rack_again() -> None:
    states = _steps(_duel(racking=True, resupply=True), DELAY_TICKS + 200)
    # The first resupply comes in the first tick, the next one DELAY_TICKS later.
    again = DELAY_TICKS
    assert states[again - 1]["racked"][0]
    assert not states[again]["racked"][0]
    assert states[again]["racking"][0]
    resupplied_at = again * TICK
    gap = _first_shot(states, 0, after=again) - resupplied_at
    assert RACK - TICK - 1e-4 <= gap <= RACK + TICK
    assert all(s["shots"][0] == 0 for s in states[again : again + round(RACK / TICK) - 1])


def test_a_respawn_unracks_the_gun() -> None:
    batch = _duel(racking=True)
    states = _steps(batch, 100)
    assert states[-1]["racked"][0]
    # The gun state saw the agent dead last tick, so this tick is its respawn.
    batch.hook_state[0]["gun_alive"][0, 0] = False
    after = _steps(batch, 1)[0]
    assert not after["racked"][0]
    assert after["racking"][0]
    assert after["shots"][0] == 0


def test_racking_refuses_a_gun_with_no_measured_rack_time() -> None:
    with pytest.raises(ValueError, match="rack"):
        _duel(racking=True, gun=replace(RIFLE, rack=None))
    _duel(racking=False, gun=replace(RIFLE, rack=None))


def test_racked_rounds_give_the_same_bytes_for_the_same_seed() -> None:
    runs = []
    for _ in range(2):
        states = _steps(_duel(racking=True, resupply=True), 400)
        runs.append(b"".join(s[k].tobytes() for s in states for k in sorted(s)))
    assert runs[0] == runs[1]


def test_racking_with_a_weapon_that_has_no_rack_time_and_no_stand_in_refuses_the_run_and_names_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kits = [loadout.kit("template_sniper_insurgent")]
    monkeypatch.setitem(GUNS, kits[0].primary, replace(GUNS[kits[0].primary], rack=None))
    with pytest.raises(JaxPlayError, match=kits[0].primary):
        prepare(corridor_map(), None, attackers=0, defenders=1, seed=0, rounds=1, racking=True, loadouts=kits)


def test_every_played_weapon_has_a_rack_time_measured_or_from_its_class_stand_in() -> None:
    assert missing_racks(attacker_weapons(6) + defender_weapons(6)) == []
    unmeasured = {**GUNS, "weapon_mosin": replace(GUNS["weapon_mosin"], rack=None)}
    assert missing_racks(["weapon_mosin", "weapon_akm", "weapon_m4a1"], unmeasured) == ["weapon_mosin"]


def test_a_weapon_with_no_measured_rack_time_takes_its_class_stand_ins() -> None:
    table = {
        **GUNS,
        "weapon_aks74u": replace(GUNS["weapon_aks74u"], rack=None),
        "weapon_mp40": replace(GUNS["weapon_mp40"], rack=None),
    }
    expected = {"weapon_aks74u": "weapon_m4a1", "weapon_mp40": "weapon_ump45"}
    assert rack_stand_ins([*expected, "weapon_m14", "weapon_mosin"], table) == expected
    played = kit_guns([*expected, "weapon_m14"], table)
    assert [g.rack for g in played] == [GUNS[s].rack for s in expected.values()] + [GUNS["weapon_m14"].rack]


def test_the_report_marks_each_stand_in_rack_time() -> None:
    racks = report_block()["racks"]
    assert isinstance(racks, dict)
    assert "weapon_aks74u" not in racks
    assert "weapon_m14" not in racks
    assert "weapon_m4a1" not in racks


# The empty reload, tactical reload and rack (ready after a give) of the weapons in the operator's TUG theater
# run. Under TUG the SMGs do not rack: their rack is their redraw.
TUG_MEASURED = {
    "weapon_ak74": (2.281, 2.281, 2.1875),
    "weapon_akm": (2.171, 2.171, 2.0468),
    "weapon_fal": (2.281, 2.281, 1.8125),
    "weapon_galil_sar": (2.187, 2.187, 2.6093),
    "weapon_l1a1": (2.281, 2.281, 1.8125),
    "weapon_m4a1": (2.843, 2.843, 2.25),
    "weapon_mk18": (2.843, 2.843, 2.25),
    "weapon_m16a4": (2.843, 2.843, 2.25),
    "weapon_m14": (3.015, 3.015, 1.5),
    "weapon_m1a1": (2.468, 2.468, 1.5),
    "weapon_mini14": (2.171, 2.171, 1.5),
    "weapon_sks": (2.406, 2.406, 1.5),
    "weapon_m249": (9.281, 7.187, 2.6093),
    "weapon_rpk": (3.546, 3.546, 2.1875),
    "weapon_aks74u": (2.281, 2.281, 0.7187),
    "weapon_mp40": (3.234, 2.203, 0.7031),
    "weapon_mp5": (2.343, 2.343, 0.6562),
    "weapon_sterling": (3.218, 2.453, 0.7343),
    "weapon_ump45": (2.546, 2.546, 0.6562),
}


def test_the_measured_tug_weapons_play_with_their_measured_reloads_and_racks() -> None:
    weapons = sorted(TUG_MEASURED)
    assert len(weapons) == 19
    assert rack_stand_ins(weapons) == {}
    played = kit_guns(weapons)
    # Within one tick and the 3 decimals the measurement is cut to: the gun plays the time the models give.
    for weapon, gun in zip(weapons, played, strict=True):
        empty, tactical, rack = TUG_MEASURED[weapon]
        # The runs gave the gun outside a spawn zone, where a gun of the secondary slot takes its redraw.
        draw = gun.draw if gun.rack_in_zone else gun.rack
        assert (gun.tactical, draw) == pytest.approx((tactical, rack), abs=1 / 64 + 1e-3), weapon
        # An empty reload that took the tactical time had a round left in the chamber.
        assert empty in (pytest.approx(gun.empty, abs=1 / 64 + 1e-3), pytest.approx(gun.tactical, abs=1 / 64 + 1e-3))
    racks = report_block()["racks"]
    assert isinstance(racks, dict)
    assert not set(weapons) & set(racks)


def test_the_rack_times_of_the_golden_weapons_are_their_measured_ready_times_after_a_give_and_a_resupply() -> None:
    values = {v["name"]: v.get("expected") for v in json.loads(GOLDEN.read_text())["values"]}
    weapons = sorted({name.split(".")[1] for name in values if name.startswith("rack.")})
    assert weapons == ["weapon_m249", "weapon_m40a1", "weapon_m4a1", "weapon_m590", "weapon_ump45"]
    for weapon in weapons:
        assert GUNS[weapon].rack == values[f"rack.{weapon}.give.wait.ready"]
        assert GUNS[weapon].rack == values[f"rack.{weapon}.resupply.wait.ready"]
        # The gun also plays that time: its first shot after the spawn comes no sooner, and at most a tick later.
        ready = float(values[f"rack.{weapon}.give.wait.ready"])
        first = _first_shot(_steps(_duel(racking=True, gun=GUNS[weapon]), round(ready / TICK) + 20), 0)
        assert ready - 1e-4 <= first <= ready + TICK, weapon


def test_the_racking_switch_is_off_by_default_and_leaves_the_scenario_as_it_is() -> None:
    assert Features().racking is False
    scenario: Any = object()
    assert Features(racking=True).apply(scenario) is scenario


def _orders(fn: Any, state: Any, racking: bool) -> Any:
    params = ScriptedParams(spread=0.0)
    step = _step(0.0, (0, 1, 2, 3, 4, 5), 8, 1)
    obs = team_observations(step)
    obs = obs._replace(racking=np.full(obs.alive.shape, racking))
    rounds = obs.alive.shape[0]
    keys = round_keys([7 + r for r in range(rounds)])
    batched = jax.tree_util.tree_map(lambda leaf: np.broadcast_to(leaf, (rounds, *leaf.shape)), state)
    orders, _ = jax.jit(jax.vmap(fn, in_axes=(0, 0, None, 0)))(obs, batched, jax_params(params), keys)
    return orders, obs


def test_scripted_attackers_wait_for_the_rack_before_they_move_out() -> None:
    sim = two_route_map()
    fn = scripted_attackers(attack_tables(sim, RouteBook(ScriptedParams(spread=0.0))))
    waiting, obs = _orders(fn, attack_state(6, 1), True)
    assert (np.asarray(waiting.move_area) == np.asarray(obs.nav_area)).all()
    ready, obs = _orders(fn, attack_state(6, 1), False)
    assert (np.asarray(ready.move_area) != np.asarray(obs.nav_area)).any()


def test_scripted_defenders_wait_for_the_rack_before_they_move_out() -> None:
    sim = two_route_map()
    fn = scripted_defenders(defend_tables(sim, ScriptedParams(spread=0.0)))
    waiting, obs = _orders(fn, defend_state(6), True)
    assert (np.asarray(waiting.move_area) == np.asarray(obs.nav_area)).all()
    ready, obs = _orders(fn, defend_state(6), False)
    assert (np.asarray(ready.move_area) != np.asarray(obs.nav_area)).any()
