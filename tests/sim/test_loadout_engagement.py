"""Played rounds take each agent's weapon and optic from its loadout, and the loadout-variety switch samples
the class kits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import jaxplay, loadout
from mapgen.sim.guns import stock_spreads
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxplay import ATTACK, DEFEND, Played, play, prepare, sampled_loadouts
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.kits import kit_guns
from mapgen.sim.map import SimMap
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _policies(sim: SimMap) -> Any:
    return lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND)


def _engagement(played: Played) -> JaxEngagement:
    (engage,) = [h for h in played.batch.hooks if isinstance(h, JaxEngagement)]
    return engage


def _round_bytes(played: Played) -> bytes:
    return dumps(played.rules.document(played.batch))


def test_the_engagement_model_takes_the_weapon_and_optic_from_the_loadout() -> None:
    sim = load_sim_map(BSP)
    kits = [loadout.kit("template_designated_marksman_security"), loadout.kit("template_fighter_insurgent")]
    prepared = prepare(sim, _policies(sim), attackers=1, defenders=1, seed=1, rounds=1, time_limit=30.0, loadouts=kits)
    engage = _engagement(prepared)
    assert engage.guns == tuple(kit_guns(["weapon_m14", "weapon_akm"], stock_spreads(False)))
    assert engage.optics == ("optic_elcan", "none")
    assert [spec.loadout for spec in prepared.batch.agents] == [k.view() for k in kits]


def test_two_loadouts_give_different_engagement_results() -> None:
    sim = load_sim_map(BSP)

    def rounds_with(attacker_class: str) -> bytes:
        kits = [loadout.kit(attacker_class)] * 3 + [loadout.kit("template_fighter_insurgent")] * 3
        played = play(sim, _policies(sim), attackers=3, defenders=3, seed=7, rounds=4, time_limit=60.0, loadouts=kits)
        return _round_bytes(played)

    assert rounds_with("template_support_security") != rounds_with("template_breacher_security")


def test_with_loadout_variety_on_agents_play_sampled_class_kits() -> None:
    sim = load_sim_map(BSP)
    prepared = prepare(
        sim, _policies(sim), attackers=6, defenders=6, seed=3, rounds=1, time_limit=30.0, loadout_variety=True
    )
    kits = sampled_loadouts(6, 6, 3)
    assert [spec.loadout for spec in prepared.batch.agents] == [k.view() for k in kits]
    assert _engagement(prepared).guns == tuple(kit_guns([k.primary for k in kits], stock_spreads(False)))
    assert {k.team for k in kits[:6]} == {"security"}
    assert {k.team for k in kits[6:]} == {"insurgents"}
    assert len({k.template for k in kits}) > 2


def test_loadout_variety_samples_only_classes_whose_gun_can_be_played() -> None:
    played = set(loadout.played_classes("insurgents"))
    assert played == set(loadout.stock_classes("insurgents"))
    assert set(loadout.played_classes("security")) == set(loadout.stock_classes("security"))
    drawn = {k.template for seed in range(40) for k in sampled_loadouts(0, 8, seed)}
    assert drawn == played


def test_only_with_loadout_variety_on_do_the_sampled_kits_change_the_played_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim = load_sim_map(BSP)

    def rounds_with(*, variety: bool) -> bytes:
        played = play(
            sim, _policies(sim), attackers=3, defenders=3, seed=7, rounds=4, time_limit=60.0, loadout_variety=variety
        )
        return _round_bytes(played)

    off, on = rounds_with(variety=False), rounds_with(variety=True)
    assert on != off
    other = [loadout.kit("template_support_security")] * 3 + [loadout.kit("template_fighter_insurgent")] * 3
    assert other != sampled_loadouts(3, 3, 7)
    monkeypatch.setattr(jaxplay, "sampled_loadouts", lambda *_: other)
    assert rounds_with(variety=False) == off
    assert rounds_with(variety=True) != on
