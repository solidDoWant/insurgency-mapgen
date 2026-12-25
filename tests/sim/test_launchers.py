"""The launcher table: rows built from a small theater written in code, and the committed table."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.analyze.output import dumps
from mapgen.build.theater import Theater, load
from mapgen.sim import launchers
from mapgen.sim.launchers import LauncherTableError, document, load_table


def _kv(block: list[tuple[str, object]], depth: int = 0) -> str:
    """Valve key-values text of (name, value-or-block) pairs; one key to a line, as the format needs."""
    pad = "\t" * depth
    lines = []
    for name, value in block:
        if isinstance(value, list):
            lines.append(f'{pad}"{name}"\n{pad}{{\n{_kv(value, depth + 1)}{pad}}}\n')
        else:
            lines.append(f'{pad}"{name}" "{value}"\n')
    return "".join(lines)


def theater_text(reverse: bool = False) -> str:
    """A small theater; with `reverse` its definitions and upgrades are written in the opposite order."""

    def order(items: list[Any]) -> list[Any]:
        return items[::-1] if reverse else items

    weapons = [
        (
            "weapon_rocket",
            [
                ("weapon_class", "launcher"),
                ("weapon_slot", "explosive"),
                ("single_use", "1"),
                ("explosives", [("entity", "rocket_a")]),
                ("ammo_clip", [("ammo_type", "no_carry"), ("clip_max_rounds", "1"), ("clip_default", "1")]),
            ],
        ),
        (
            "weapon_tube",
            [
                ("weapon_class", "launcher"),
                ("weapon_slot", "primary"),
                ("explosives", [("entity", "grenade_a")]),
                (
                    "ammo_clip",
                    [("ammo_type", "grenade_a"), ("clip_max_rounds", "1"), ("clip_default", "0"), ("clip_max", "4")],
                ),
            ],
        ),
        (
            "weapon_standalone",
            [
                ("weapon_class", "launcher"),
                ("weapon_slot", "explosive"),
                ("explosives", [("entity", "grenade_a")]),
                ("ammo_clip", [("ammo_type", "grenade_a"), ("clip_max_rounds", "1"), ("clip_default", "6")]),
            ],
        ),
        ("weapon_rifle", [("weapon_class", "rifle")]),
    ]
    explosives = [
        (
            "rocket_a",
            [
                ("entity_class", "rocket"),
                ("DetonateDamage", "230"),
                ("DetonateDamageRadius", "1000"),
                ("RocketStartSpeed", "200"),
                ("RocketTopSpeed", "2600"),
            ],
        ),
        (
            "grenade_base",
            [("ImpactDamage", [("0", "0"), ("1000", "20"), ("4000", "200")])],
        ),
        (
            "grenade_a",
            [
                ("import", "grenade_base"),
                ("entity_class", "grenade_frag"),
                ("DetonateDamage", "170"),
                ("DetonateDamageRadius", "600"),
                ("RocketStartSpeed", "3000"),
                ("ArmDelay", "0.12"),
                ("ImpactDamage", [("0", "0"), ("2000", "50")]),
            ],
        ),
        (
            "grenade_b",
            [("entity_class", "grenade_aoe"), ("DetonateDamage", "200"), ("RocketStartSpeed", "2000")],
        ),
    ]
    upgrades = [
        (
            "underbarrel_a",
            [
                ("upgrade_slot", "underbarrel"),
                ("attach_weapon", "weapon_tube"),
                ("allowed_weapons", [("weapon", "weapon_rifle"), ("weapon", "weapon_other")]),
            ],
        ),
        (
            "underbarrel_decoy",
            [
                ("upgrade_slot", "underbarrel"),
                ("print_name", "#weapon_tube"),
                ("allowed_weapons", [("weapon", "weapon_decoy_host")]),
            ],
        ),
        (
            "magazine_b",
            [
                ("upgrade_slot", "magazine"),
                ("explosive_override", "grenade_b"),
                ("maxcarry_override", "2"),
                ("magsize_override", "3"),
                ("allowed_weapons", [("weapon", "weapon_standalone")]),
            ],
        ),
    ]
    ammo = [("grenade_a", [("carry", "5")]), ("no_carry", [("carry", "0")])]
    return _kv(
        [
            (
                "theater",
                [
                    ("weapons", order(weapons)),
                    ("explosives", order(explosives)),
                    ("ammo", order(ammo)),
                    ("weapon_upgrades", order(upgrades)),
                ],
            )
        ]
    )


def theater(reverse: bool = False) -> Theater:
    text = theater_text(reverse)
    return load(lambda name: text.encode() if name == "t.theater" else None, "t.theater")


def rows(reverse: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = document(theater(reverse))["launchers"]
    return result


def test_each_launcher_as_configured_gets_a_row() -> None:
    assert sorted(rows()) == [
        "weapon_rocket",
        "weapon_standalone",
        "weapon_standalone+magazine_b",
        "weapon_tube+underbarrel_a",
    ]


def test_a_rocket_is_a_separate_weapon_and_a_tube_an_underbarrel_on_its_hosts() -> None:
    assert rows()["weapon_rocket"]["carry"]["kind"] == "separate"
    assert rows()["weapon_tube+underbarrel_a"]["carry"] == {
        "kind": "underbarrel",
        "slot": "primary",
        "upgrade": "underbarrel_a",
        "hosts": ["weapon_other", "weapon_rifle"],
        "allowed_on": [],
    }


def test_an_upgrade_is_matched_by_what_it_attaches_not_by_its_display_name() -> None:
    assert not any("decoy" in name for name in rows())
    assert "weapon_decoy_host" not in rows()["weapon_tube+underbarrel_a"]["carry"]["hosts"]


def test_an_upgrade_override_changes_the_round_the_carry_and_the_clip() -> None:
    plain, configured = rows()["weapon_standalone"], rows()["weapon_standalone+magazine_b"]
    assert (plain["entity"], configured["entity"]) == ("grenade_a", "grenade_b")
    assert (plain["rounds"]["clips_carried"]["value"], configured["rounds"]["clips_carried"]["value"]) == (5, 2)
    assert (plain["rounds"]["clip_rounds"]["value"], configured["rounds"]["clip_rounds"]["value"]) == (1, 3)
    assert configured["blast"]["detonatedamage"]["value"] == 200
    assert configured["carry"]["allowed_on"] == ["weapon_standalone"]


def test_clips_are_counted_in_clips_and_rounds_in_rounds() -> None:
    standalone = rows()["weapon_standalone"]["rounds"]
    assert (standalone["clip_rounds"]["value"], standalone["clips_at_spawn"]["value"]) == (1, 6)
    assert rows()["weapon_tube+underbarrel_a"]["rounds"]["clips_max"]["value"] == 4
    assert rows()["weapon_rocket"]["rounds"]["used_up"] is True


def test_blast_numbers_carry_their_theater_key_and_the_own_curve_replaces_the_imported_one() -> None:
    blast = rows()["weapon_tube+underbarrel_a"]["blast"]
    assert blast["detonatedamageradius"] == {
        "file": "t.theater",
        "key": "theater/explosives/grenade_a/detonatedamageradius",
        "value": 600,
    }
    assert sorted(blast["impact_damage_by_speed"]) == ["0", "2000"]


def test_arming_distance_is_the_delay_times_the_start_speed() -> None:
    arming = rows()["weapon_tube+underbarrel_a"]["arming"]
    assert arming["delay"]["value"] == 0.12
    assert arming["distance"]["value"] == pytest.approx(360.0)


def test_a_rocket_has_no_gravity_and_no_arming_and_a_grenade_has_server_gravity() -> None:
    rocket, tube = rows()["weapon_rocket"], rows()["weapon_tube+underbarrel_a"]
    assert rocket["projectile"]["gravity"]["value"] == 0
    assert rocket["arming"]["on_touch"]["value"] is True
    assert "distance" not in rocket["arming"]
    assert tube["projectile"]["gravity"]["value"] == 800
    assert rows()["weapon_standalone+magazine_b"]["arming"]["distance"]["value"] == 0


def test_only_the_arming_delay_of_a_round_without_armdelay_is_interim() -> None:
    table = rows()
    for fact in (
        table["weapon_rocket"]["projectile"]["gravity"],
        table["weapon_rocket"]["arming"]["on_touch"],
        table["weapon_tube+underbarrel_a"]["projectile"]["gravity"],
    ):
        assert "interim" not in fact
    delay = table["weapon_standalone+magazine_b"]["arming"]["delay"]
    assert delay["interim"] is True
    assert "3121" not in delay["source"]
    assert delay["source"].startswith("operator")


def test_the_settled_launcher_facts_cite_the_static_read_and_no_gap_is_closed_by_a_guess() -> None:
    table = load_table()
    for name in ("weapon_rpg7", "weapon_at4"):
        gravity, touch = table[name]["projectile"]["gravity"], table[name]["arming"]["on_touch"]
        assert (gravity["value"], touch["value"]) == (0, True)
        assert "operator measurement in the game" in gravity["source"]
        assert "static read of the server library" in touch["source"]
        for fact in (gravity, touch):
            assert "interim" not in fact
    grenade = table["weapon_gp25_he+underbarrel_gp25_he"]
    assert grenade["projectile"]["gravity"]["value"] == 675
    assert "interim" not in grenade["projectile"]["gravity"]
    assert "operator measurement in the game" in grenade["projectile"]["gravity"]["source"]
    for gap in ("arming_from_launch", "grenade_drag", "inside_arming_distance"):
        assert gap not in grenade["gaps"]
    arming = grenade["arming"]
    assert arming["dud_damage"]["value"] == 0
    assert arming["dud_seen_seconds"]["value"] == 2.0
    assert arming["dud_explodes"]["value"] is False
    sight = grenade["projectile"]["impact_seen"]
    assert (sight["clear_seconds"], sight["filmed"]) == (8.0, False)
    assert "not filmed" in sight["source"]
    rocket = table["weapon_rpg7"]["projectile"]["impact_seen"]
    assert (rocket["clear_seconds"], rocket["faint_seconds"], rocket["filmed"]) == (6.0, 16.0, True)


def test_a_value_not_known_yet_is_a_named_gap_with_its_operator_issue() -> None:
    for row in rows().values():
        assert {"switch_time", "reload_time", "spread_angle"} <= set(row["gaps"])
        assert all(isinstance(gap["ops_issue"], int) and gap["reason"] for gap in row["gaps"].values())
        assert "aim" not in row


def test_the_table_does_not_depend_on_the_order_of_the_theater() -> None:
    first = json.dumps(rows(), sort_keys=False)
    assert json.dumps(rows(reverse=True), sort_keys=False) == first
    assert json.dumps(rows(), sort_keys=False) == first


def test_a_theater_without_launchers_is_refused() -> None:
    empty = load(
        lambda name: _kv([("theater", [("weapons", [("w", [("weapon_class", "rifle")])])])]).encode(), "t.theater"
    )
    with pytest.raises(LauncherTableError):
        document(empty)


def test_a_table_of_another_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"schema_version": 99, "launchers": {}}), encoding="ascii")
    with pytest.raises(LauncherTableError):
        load_table(path)


def test_a_gap_without_an_operator_issue_is_refused(tmp_path: Path) -> None:
    row: dict[str, Any] = {s: {} for s in launchers.ROW_SECTIONS}
    row["gaps"] = {"gravity": {"reason": "x"}}
    path = tmp_path / "table.json"
    path.write_text(json.dumps({"schema_version": launchers.SCHEMA_VERSION, "launchers": {"w": row}}), encoding="ascii")
    with pytest.raises(LauncherTableError):
        load_table(path)


def test_the_committed_table_has_the_right_hosts_and_rounds() -> None:
    table = load_table()
    assert table["weapon_gp25_he+underbarrel_gp25_he"]["carry"]["hosts"] == ["weapon_ak74", "weapon_akm"]
    m203 = table["weapon_m203_he+underbarrel_m203_he"]["carry"]["hosts"]
    assert "weapon_akm" not in m203
    assert not any(h.startswith("weapon_ak") for h in m203)
    assert "weapon_m16a4" in m203
    assert table["weapon_rpg7"]["carry"]["kind"] == "separate"
    m79 = table["weapon_m79"]["rounds"]
    assert (m79["clip_rounds"]["value"], m79["clips_at_spawn"]["value"], m79["clips_carried"]["value"]) == (1, 6, 5)
    assert table["weapon_m79_napalm"]["rounds"]["clips_carried"]["value"] == 2
    assert table["weapon_m203_he+underbarrel_m203_he"]["arming"]["distance"]["value"] == pytest.approx(360.0)
    assert table["weapon_rpg7"]["blast"]["detonatedamageradius"]["value"] == 1000
    assert load_table() == table


def test_a_launcher_without_a_measurement_keeps_its_gaps_and_a_line_of_the_data_file_fills_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = launchers.measurements()
    tube = rows()["weapon_tube+underbarrel_a"]
    assert (tube["timing"], "impact_seen" in tube["projectile"]) == ({}, False)
    data["weapons"]["weapon_tube"] = {"like": "weapon_gp25_he"}
    data["rounds"][tube["entity"]] = {"like": "grenade_m203_he"}
    monkeypatch.setattr(launchers, "measurements", lambda: data)
    tube = rows()["weapon_tube+underbarrel_a"]
    assert tube["timing"]["reload_time"]["value"] == data["weapons"]["weapon_gp25_he"]["reload"]
    assert tube["projectile"]["drag"]["value"] == data["rounds"]["grenade_m203_he"]["drag"]
    assert set(tube["gaps"]) == {"spread_angle"}


def test_every_launcher_of_the_server_has_measured_times_a_flight_and_a_sound() -> None:
    """A launcher that the theater gained is red here: it needs a line in the measurements."""
    for name, row in load_table().items():
        assert "switch_time" in row["timing"], name
        assert "impact_seen" in row["projectile"], name
        assert "shot_db" in row["sound"], name


_MEASURED = {
    "weapon_m203_he+underbarrel_m203_he": (0.794, 3.867),
    "weapon_m203_he+underbarrel_ugl_he": (0.794, 3.867),
    "weapon_m203_incid+underbarrel_m203_incid": (0.794, 3.867),
    "weapon_m203_smoke+underbarrel_m203_smoke": (0.794, 3.867),
    "weapon_m203_smoke+underbarrel_ugl_smoke": (0.794, 3.867),
    "weapon_gp25_he+underbarrel_gp25_he": (0.636, 2.806),
    "weapon_gp25_smoke+underbarrel_gp25_smoke": (0.636, 2.806),
    "weapon_rifle_grenade+underbarrel_rifle_grenade": (4.507, 6.060),
    "weapon_m79": (1.000, 4.600),
    "weapon_m79_smoke": (1.000, 4.600),
    "weapon_m79_napalm": (1.000, 4.600),
    "weapon_rpg7": (1.143, 4.800),
}


def test_the_measured_switch_and_reload_times_fill_the_committed_table() -> None:
    table = load_table()
    for name, (switch, reload) in _MEASURED.items():
        timing = table[name]["timing"]
        assert timing["switch_time"]["value"] == switch
        assert timing["reload_time"]["value"] == reload
        assert "view-model animation lengths" in timing["switch_time"]["source"]
        assert "sha-b876e473e6e1" in timing["reload_time"]["source"]
    assert table["weapon_at4"]["timing"]["switch_time"]["value"] == 0.967


def test_every_row_holds_its_measured_holster_time() -> None:
    table = load_table()
    out = {name: row["timing"]["switch_out_time"] for name, row in table.items()}
    assert out["weapon_m203_he+underbarrel_m203_he"]["value"] == 0.889
    assert out["weapon_gp25_he+underbarrel_gp25_he"]["value"] == 0.788
    assert out["weapon_rifle_grenade+underbarrel_rifle_grenade"]["value"] == 4.328
    assert "excludes_draw" not in out["weapon_m203_he+underbarrel_m203_he"]
    # The measured holster of the launchers with no put-away of their own; the played weapon's draw is added on top.
    holsters = {
        "weapon_rpg7": 0.909,
        "weapon_at4": 1.000,
        "weapon_m79": 1.000,
        "weapon_m79_smoke": 1.000,
        "weapon_m79_napalm": 1.000,
    }
    for name, holster in holsters.items():
        assert out[name]["value"] == holster
        assert out[name]["excludes_draw"] is True
        assert "stand_in" not in out[name]
        assert "sha-ee6e06bbf03c" in out[name]["source"]
    assert table["weapon_at4"]["timing"]["switch_out_time_after_fire"]["value"] == 1.290
    assert all("stand_in" not in cell for row in table.values() for cell in row["timing"].values())


def test_the_switch_out_time_is_in_the_note_and_the_enfield_has_its_empty_time() -> None:
    table = load_table()
    assert "0.889" in table["weapon_m203_he+underbarrel_m203_he"]["timing"]["switch_time"]["note"]
    assert "0.788" in table["weapon_gp25_he+underbarrel_gp25_he"]["timing"]["switch_time"]["note"]
    note = table["weapon_rifle_grenade+underbarrel_rifle_grenade"]["timing"]["switch_time"]["note"]
    assert "4.328" in note
    assert "2.361" in note


def test_no_switch_or_reload_gap_is_left_and_the_at4_is_single_use() -> None:
    table = load_table()
    for name, row in table.items():
        assert "switch_time" not in row["gaps"], name
        assert "reload_time" not in row["gaps"], name
        assert set(row["interim"]) == {"spread_angle"}, name
        assert "spread_angle" in row["gaps"], name
    at4 = table["weapon_at4"]
    assert at4["timing"]["reload_time"]["single_use"] is True
    assert "value" not in at4["timing"]["reload_time"]
    assert at4["rounds"]["used_up"] is True
    assert "single_use" not in table["weapon_rpg7"]["timing"]["reload_time"]
