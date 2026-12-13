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


THEATER = _kv(
    [
        (
            "theater",
            [
                (
                    "weapons",
                    [
                        (
                            "weapon_rocket",
                            [
                                ("weapon_class", "launcher"),
                                ("weapon_slot", "explosive"),
                                ("single_use", "1"),
                                ("explosives", [("entity", "rocket_a")]),
                                (
                                    "ammo_clip",
                                    [("ammo_type", "no_carry"), ("clip_max_rounds", "1"), ("clip_default", "1")],
                                ),
                                ("sway", [("sway_radius_stand_frac", "1.0"), ("sway_radius_crouch_frac", "0.4")]),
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
                                    [("ammo_type", "grenade_a"), ("clip_max_rounds", "1"), ("clip_default", "0")],
                                ),
                            ],
                        ),
                        ("weapon_rifle", [("weapon_class", "rifle")]),
                    ],
                ),
                (
                    "explosives",
                    [
                        (
                            "rocket_a",
                            [
                                ("DetonateDamage", "230"),
                                ("DetonateDamageRadius", "1000"),
                                ("RocketStartSpeed", "200"),
                                ("RocketTopSpeed", "2600"),
                            ],
                        ),
                        (
                            "grenade_a",
                            [
                                ("DetonateDamage", "170"),
                                ("DetonateDamageRadius", "600"),
                                ("RocketStartSpeed", "3000"),
                                ("ArmDelay", "0.12"),
                                ("ImpactDamage", [("0", "0"), ("1000", "20")]),
                            ],
                        ),
                    ],
                ),
                ("ammo", [("grenade_a", [("carry", "5")]), ("no_carry", [("carry", "0")])]),
                (
                    "weapon_upgrades",
                    [
                        (
                            "underbarrel_a",
                            [
                                ("upgrade_slot", "underbarrel"),
                                ("attach_weapon", "weapon_tube"),
                                ("allowed_weapons", [("weapon", "weapon_rifle"), ("weapon", "weapon_other")]),
                            ],
                        )
                    ],
                ),
            ],
        )
    ]
)


def theater() -> Theater:
    return load(lambda name: THEATER.encode() if name == "t.theater" else None, "t.theater")


def test_only_projectile_weapons_get_a_row() -> None:
    assert sorted(document(theater())["launchers"]) == ["weapon_rocket", "weapon_tube"]


def test_a_rocket_is_a_separate_weapon_and_a_tube_an_underbarrel_on_its_hosts() -> None:
    rows = document(theater())["launchers"]
    assert rows["weapon_rocket"]["carry"]["kind"] == "separate"
    assert rows["weapon_tube"]["carry"] == {
        "kind": "underbarrel",
        "slot": "primary",
        "upgrades": ["underbarrel_a"],
        "hosts": ["weapon_other", "weapon_rifle"],
    }


def test_rounds_and_blast_numbers_carry_their_theater_key() -> None:
    row = document(theater())["launchers"]["weapon_tube"]
    assert row["rounds"]["carry"]["value"] == 5
    assert row["rounds"]["clip_default"]["value"] == 0
    assert row["blast"]["detonatedamageradius"] == {
        "file": "t.theater",
        "key": "theater/explosives/grenade_a/detonatedamageradius",
        "value": 600,
    }
    assert row["blast"]["impact_damage_by_speed"]["1000"]["value"] == 20
    assert document(theater())["launchers"]["weapon_rocket"]["rounds"]["used_up"] is True


def test_arming_distance_is_the_delay_times_the_start_speed() -> None:
    arming = document(theater())["launchers"]["weapon_tube"]["arming"]
    assert arming["delay"]["value"] == 0.12
    assert arming["distance"]["value"] == pytest.approx(360.0)


def test_a_round_without_an_arming_delay_has_a_named_gap_and_no_distance() -> None:
    row = document(theater())["launchers"]["weapon_rocket"]
    assert "distance" not in row["arming"]
    assert "arming_delay" in row["gaps"]
    assert "arming_delay" not in document(theater())["launchers"]["weapon_tube"]["gaps"]


def test_every_value_the_theater_lacks_is_a_gap_with_its_operator_issue() -> None:
    for row in document(theater())["launchers"].values():
        assert {"switch_time", "gravity", "inside_arming_distance", "reload_time", "spread_angle"} <= set(row["gaps"])
        assert all(isinstance(gap["ops_issue"], int) and gap["reason"] for gap in row["gaps"].values())


def test_the_same_theater_gives_the_same_bytes() -> None:
    first = json.dumps(document(theater()), sort_keys=False)
    assert json.dumps(document(theater()), sort_keys=False) == first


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
    path.write_text(json.dumps({"schema_version": 1, "launchers": {"w": row}}), encoding="ascii")
    with pytest.raises(LauncherTableError):
        load_table(path)


EXPECTED = {
    "weapon_rpg7": "separate",
    "weapon_at4": "separate",
    "weapon_m203_he": "underbarrel",
    "weapon_m203_smoke": "underbarrel",
    "weapon_gp25_he": "underbarrel",
    "weapon_gp25_smoke": "underbarrel",
    "weapon_m79": "separate",
}


def test_the_committed_table_loads_and_names_every_launcher() -> None:
    rows = load_table()
    assert {name: rows[name]["carry"]["kind"] for name in EXPECTED} == EXPECTED
    assert rows["weapon_rpg7"]["blast"]["detonatedamageradius"]["value"] == 1000
    assert rows["weapon_m203_he"]["projectile"]["rocketstartspeed"]["value"] == 3000
    assert load_table() == rows


THEATERS = Path("/workspace/ref/tug2/theaters")


@pytest.mark.skipif(not THEATERS.is_dir(), reason="the server theater files are not on this machine")
def test_the_committed_table_is_what_the_theater_files_give() -> None:
    entry = THEATERS / "src/theater_tug_nvg_default.theater"
    read = launchers.theater_reader([entry.parent, THEATERS / "vendor/tug-scripts-3.9"])

    assert dumps(document(load(read, entry.name))) == launchers.TABLE_FILE.read_bytes()
