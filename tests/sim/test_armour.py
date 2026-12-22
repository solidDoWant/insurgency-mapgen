"""The armour factor of the engagement model: read from the theater gear values, off unless asked for."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import loadout
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.armour import HIT_GROUPS, armour_factor, group_factor
from mapgen.sim.features import Features
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxplay import Played, prepare
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.screen import load_sim_map
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
GUN = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=1.5)


def test_armour_factor_is_the_mean_of_the_hit_group_factors() -> None:
    # Light armour: 0.4 on the chest and the stomach, 1 on the other five groups.
    assert armour_factor("sec_light_armor") == pytest.approx((0.4 * 2 + 5) / 7)
    # Heavy armour: 0.1 on the chest and the stomach.
    assert armour_factor("ins_heavy_armor") == pytest.approx((0.1 * 2 + 5) / 7)
    assert armour_factor("none") == 1.0


def _duel(armour: list[float] | None, scale: float = 50.0) -> JaxBatch:
    """A duel where each agent's armour has the same factor `armour` for every hit group."""
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1] * 2,
        rate_scales=[scale, 0.0],
        guns=[GUN, GUN],
        armour_rounds=None if armour is None else np.asarray([[[f] * len(HIT_GROUPS) for f in armour]], np.float32),
    )
    return JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=40.0, hooks=(engagement,), ends_on_arrival=False
    )


def _alive_after(batch: JaxBatch, ticks: int) -> list[bool]:
    for _ in range(ticks):
        batch.step()
    return [bool(v) for v in np.asarray(batch.state["alive"])[0]]


def _run(armour: list[float] | None) -> tuple[list[bool], Any]:
    batch = _duel(armour)
    alive = _alive_after(batch, 300)
    return alive, np.asarray(batch.state["positions"]).tobytes()


def test_a_target_with_no_damage_factor_is_not_killed() -> None:
    assert _run(None)[0] == [True, False]
    assert _run([1.0, 0.0])[0] == [True, True]


def test_factors_of_one_play_the_same_round_as_no_armour() -> None:
    assert _run([1.0, 1.0]) == _run(None)


def test_armour_switch_is_off_by_default() -> None:
    assert Features().armour is False


def test_played_rounds_with_the_switch_off_have_no_armour_and_the_same_bytes() -> None:
    sim = load_sim_map(BSP)
    kits = [loadout.kit("template_designated_marksman_security"), loadout.kit("template_fighter_insurgent")]

    def run(**extra: Any) -> Played:
        played = prepare(
            sim,
            lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
            attackers=1,
            defenders=1,
            seed=1,
            rounds=1,
            time_limit=30.0,
            loadouts=kits,
            **extra,
        )
        played.batch.run()
        return played

    default, off, on = run(), run(armour=False), run(armour=True)
    assert _engagement(default).armour_rounds is None
    assert dumps(default.rules.document(default.batch)) == dumps(off.rules.document(off.batch))
    expected = [[group_factor(k.armour, g) for g in HIT_GROUPS] for k in kits]
    armour_rounds = _engagement(on).armour_rounds
    assert armour_rounds is not None
    np.testing.assert_allclose(armour_rounds, np.asarray([expected]), rtol=1e-6)
    # The light armour has a different factor on the chest than on the head, so the model is not the mean factor.
    assert len(set(expected[0])) > 1
    assert kits[0].armour != "none"


def _engagement(played: Played) -> JaxEngagement:
    (engage,) = [h for h in played.batch.hooks if isinstance(h, JaxEngagement)]
    return engage


def _group_armour_duel(factors: dict[str, float]) -> list[bool]:
    """A duel with no bullet model, where the defender's armour has `factors` for the named hit groups (1 for the
    rest); the shooter aims at the chest."""
    row = [factors.get(group, 1.0) for group in HIT_GROUPS]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1] * 2,
        rate_scales=[50.0, 0.0],
        guns=[GUN, GUN],
        armour_rounds=np.asarray([[[1.0] * len(HIT_GROUPS), row]], np.float32),
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=40.0, hooks=(engagement,), ends_on_arrival=False
    )
    return _alive_after(batch, 300)


def test_the_kill_rate_takes_the_armour_factor_of_the_aimed_hit_group() -> None:
    assert _group_armour_duel({"chest": 0.0}) == [True, True]
    assert _group_armour_duel({"head": 0.0}) == [True, False]
