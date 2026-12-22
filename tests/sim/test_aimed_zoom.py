"""The aimed zoom of the engagement model: read from the stock theater values, off unless asked for."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim import loadout, theater_reads, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.aimed_zoom import ZOOM_FILE, AimedZoomError, aimed_fov, document, load, magnifies, zoom_factor
from mapgen.sim.features import Features
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from mapgen.sim.jaxplay import Played, prepare
from mapgen.sim.jaxscripted import scripted_policies
from mapgen.sim.screen import load_sim_map
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
GUN = Gun(cycle=0.08, magazine=30, spares=3, chamber=True, tactical=2.0, empty=3.0, rack=1.5)
CELL = {"file": "f.theater", "key": "theater/weapons/weapon_x/fov/fov_plr_ironsight"}


def _values(**deltas: int) -> dict[str, Any]:
    scopes = {"optic_mag": {**CELL, "value": 14}, "optic_dot": {**CELL, "value": 0}}
    return {"weapons": {name: {**CELL, "value": v} for name, v in deltas.items()}, "scopes": scopes}


def test_the_default_fov_zooms_by_the_tangent_ratio() -> None:
    # tan(45 degrees) is 1 and tan(32.5 degrees) is 0.637070.
    assert zoom_factor("weapon_x", 90.0, _values(weapon_x=-25)) == pytest.approx(1 / 0.637070, rel=1e-5)


def test_a_fov_below_ninety_shrinks_the_change_with_it() -> None:
    # F = 70 gives s = 70 / 90, so the aimed FOV is 70 - 25 * 70 / 90 = 50.5556 degrees.
    assert aimed_fov(70.0, -25.0) == pytest.approx(50.5555556)
    assert aimed_fov(100.0, -25.0) == 75.0
    # tan(35 degrees) = 0.700208 and tan(25.27778 degrees) = 0.472223.
    assert zoom_factor("weapon_x", 70.0, _values(weapon_x=-25)) == pytest.approx(0.700208 / 0.472223, rel=1e-4)


def test_a_magnified_optic_sets_the_aimed_fov_to_its_scope_fov() -> None:
    values = _values(weapon_x=-25)
    # tan(45 degrees) = 1 and tan(7 degrees) = 0.122785.
    assert zoom_factor("weapon_x", 90.0, values, "optic_mag") == pytest.approx(1 / 0.122785, rel=1e-4)
    # The scope FOV does not follow the player's FOV setting: tan(35 degrees) = 0.700208.
    assert zoom_factor("weapon_x", 70.0, values, "optic_mag") == pytest.approx(0.700208 / 0.122785, rel=1e-4)


def test_a_red_dot_or_no_optic_keeps_the_weapons_aimed_fov() -> None:
    values = _values(weapon_x=-25)
    plain = zoom_factor("weapon_x", 90.0, values)
    assert zoom_factor("weapon_x", 90.0, values, "optic_dot") == plain
    assert zoom_factor("weapon_x", 90.0, values, "optic_unknown") == plain
    assert zoom_factor("weapon_x", 90.0, values, "none") == plain


def test_the_committed_values_hold_the_stock_scopes() -> None:
    scopes: Any = load()["scopes"]
    assert scopes["optic_elcan"]["value"] == 14
    assert "optic_aimpoint" not in scopes
    assert zoom_factor("weapon_m4a1", optic="optic_elcan") > 4 * zoom_factor("weapon_m4a1")


def test_a_magnified_optic_of_the_servers_theater_magnifies() -> None:
    """The kits of the server hold optics that the stock theater does not have."""
    upgrades: Any = weapon_stats.load()["upgrades"]
    scoped = {name for name, row in upgrades.items() if row["values"].get("optics_fov_override/fov_wpn_scope", 0) > 0}
    stock: Any = load()["scopes"]
    assert "optic_acog" in scoped - set(stock)
    assert {name for name in upgrades if magnifies(name)} == scoped
    assert zoom_factor("weapon_m4a1", optic="optic_acog") == zoom_factor("weapon_m4a1", optic="optic_elcan")


def test_every_optic_zooms_by_its_scope_in_the_servers_theater_and_no_other_does() -> None:
    scopes = {name: row["fov"].get("fov_wpn_scope") for name, row in theater_reads.load()["optics"].items()}
    magnified = {name: cell["value"] for name, cell in scopes.items() if cell is not None}
    assert len(magnified) == 10
    for name in scopes:
        assert magnifies(name) is (name in magnified)
    for name, fov in magnified.items():
        assert zoom_factor("weapon_m4a1", optic=name) == pytest.approx(1 / math.tan(math.radians(fov / 2)))


def test_a_weapon_without_the_key_has_no_zoom() -> None:
    assert zoom_factor("weapon_frag", 90.0, _values(weapon_x=-25)) == 1.0


def test_an_aimed_fov_outside_the_view_is_refused() -> None:
    with pytest.raises(AimedZoomError):
        zoom_factor("weapon_x", 90.0, _values(weapon_x=-90))


def test_the_committed_values_hold_the_stock_weapons() -> None:
    values = load()
    weapons = values["weapons"]
    assert weapons["weapon_m4a1"]["value"] == -25  # ty: ignore[not-subscriptable]
    assert zoom_factor("weapon_m4a1") > 1.5


def test_the_document_keeps_each_value_with_its_file_and_key() -> None:
    report = {
        "schema_version": 3,
        "theater": {"sha256": "ab"},
        "records": {
            "weapons": [{"name": "weapon_b", "values": {"fov/fov_plr_ironsight": {**CELL, "value": -5}}}],
            "weapon_upgrades": [
                {"name": "optic_a", "values": {"optics_fov_override/fov_wpn_scope": {**CELL, "value": 12}}},
                {"name": "optic_b", "values": {}},
            ],
        },
    }
    assert document(report)["weapons"] == {"weapon_b": {**CELL, "value": -5}}
    assert document(report)["scopes"] == {"optic_a": {**CELL, "value": 12}}
    bad = json.loads(json.dumps(report))
    del bad["records"]["weapons"][0]["values"]["fov/fov_plr_ironsight"]["file"]
    with pytest.raises(AimedZoomError):
        document(bad)


def _duel(zoom: list[float] | None) -> JaxBatch:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(
        ["rifle", "rifle"], reactions=[0.1] * 2, rate_scales=[50.0, 0.0], guns=[GUN, GUN], aimed_zoom=zoom
    )
    return JaxBatch(
        corridor_map(), agents, seed=3, rounds=1, time_limit=40.0, hooks=(engagement,), ends_on_arrival=False
    )


def _run(zoom: list[float] | None) -> tuple[list[bool], bytes]:
    batch = _duel(zoom)
    for _ in range(300):
        batch.step()
    return [bool(v) for v in np.asarray(batch.state["alive"])[0]], np.asarray(batch.state["positions"]).tobytes()


def test_a_shorter_half_distance_stops_the_kill_and_a_factor_of_one_changes_nothing() -> None:
    assert _run(None)[0] == [True, False]
    assert _run([1e-6, 1.0])[0] == [True, True]
    assert _run([1.0, 1.0]) == _run(None)


def test_aimed_zoom_switch_is_off_by_default() -> None:
    assert Features().aimed_zoom is False


def _engagement(played: Played) -> JaxEngagement:
    (engage,) = [h for h in played.batch.hooks if isinstance(h, JaxEngagement)]
    return engage


def test_played_rounds_with_the_switch_off_have_no_zoom_and_the_same_bytes() -> None:
    sim = load_sim_map(BSP)
    marksman = replace(loadout.kit("template_designated_marksman_security"), optic="none")
    kits = [marksman, loadout.kit("template_fighter_insurgent")]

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

    default, off, on = run(), run(aimed_zoom=False), run(aimed_zoom=True)
    assert _engagement(default).aimed_zoom is None
    assert dumps(default.rules.document(default.batch)) == dumps(off.rules.document(off.batch))
    assert _engagement(on).aimed_zoom == tuple(zoom_factor(k.primary, optic=k.optic) for k in kits)
    assert all(f > 1.0 for f in _engagement(on).aimed_zoom or ())


def test_a_played_magnified_optic_zooms_more_than_iron_sights() -> None:
    sim = load_sim_map(BSP)
    plain = loadout.kit("template_designated_marksman_security")
    scoped = replace(plain, optic="optic_elcan")
    kits = [scoped, loadout.kit("template_fighter_insurgent")]
    played = prepare(
        sim,
        lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
        attackers=1,
        defenders=1,
        seed=1,
        rounds=1,
        time_limit=30.0,
        loadouts=kits,
        aimed_zoom=True,
    )
    zoom = _engagement(played).aimed_zoom
    assert zoom is not None
    assert zoom[0] == zoom_factor(plain.primary, optic="optic_elcan")
    assert zoom[0] > 4 * zoom_factor(plain.primary)


def _prepared(optic: str, **extra: Any) -> Played:
    """Three marksmen with `optic` against three insurgents with iron sights, on the fixture map, not yet played."""
    sim = load_sim_map(BSP)
    marksman = replace(loadout.kit("template_designated_marksman_security"), optic=optic)
    return prepare(
        sim,
        lambda agents: scripted_policies(sim, attackers=ATTACK, defenders=DEFEND),
        attackers=3,
        defenders=3,
        seed=7,
        rounds=4,
        time_limit=60.0,
        loadouts=[marksman] * 3 + [loadout.kit("template_fighter_insurgent")] * 3,
        **extra,
    )


def _played(optic: str, **extra: Any) -> Played:
    played = _prepared(optic, **extra)
    played.batch.run()
    return played


def _bytes(played: Played) -> bytes:
    return dumps(played.rules.document(played.batch))


def test_only_a_magnified_optic_gets_the_zoom_by_default() -> None:
    scoped = zoom_factor("weapon_m14", optic="optic_elcan")
    assert scoped > 4 * zoom_factor("weapon_m14")
    assert _engagement(_played("optic_elcan")).aimed_zoom == (scoped,) * 3 + (1.0,) * 3
    assert _engagement(_played("optic_eotech")).aimed_zoom is None
    assert _engagement(_played("none")).aimed_zoom is None


def test_preparing_rounds_reads_the_zoom_file_at_most_once(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[Path] = []
    read_text = Path.read_text

    def counted(path: Path, *args: Any, **kwargs: Any) -> str:
        if path == ZOOM_FILE:
            reads.append(path)
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted)
    load()
    assert len(reads) == 1  # the counter sees a read of the file
    reads.clear()
    for _ in range(2):
        assert _engagement(_prepared("optic_elcan", aimed_zoom=True)).aimed_zoom is not None
    # None when an earlier test in this process already read it.
    assert len(reads) <= 1


def test_a_magnified_optic_changes_the_played_round_and_a_red_dot_does_not() -> None:
    iron = _bytes(_played("none"))
    assert _bytes(_played("optic_eotech")) == iron
    assert _bytes(_played("optic_elcan")) != iron


def test_the_players_fov_setting_reaches_the_magnified_optic() -> None:
    zoom = _engagement(_played("optic_elcan", view_fov=70.0)).aimed_zoom
    assert zoom == (zoom_factor("weapon_m14", 70.0, optic="optic_elcan"),) * 3 + (1.0,) * 3
