"""The stock and TUG theater values file, its key list, its table and its agreement with the gun table."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.build.theater import WEAPON_FIELDS
from mapgen.sim import theater_values as tv
from mapgen.sim.guns import GUNS, theater_cycle

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "design" / "game-mechanics.md"


def value(number: object) -> dict[str, object]:
    return {"value": number, "file": "f.theater", "key": "k"}


def report(version: int, *, with_m4: bool = True, rpm: bool = True, player: bool = True) -> dict[str, object]:
    """A theater report written in code, with the layout of `mapgen theater-records`."""
    m4: dict[str, object] = {"ammo_clip/ammo_type": value("rifle_mag"), "ballistics/spread": value([0.2, 0.2, 0.2])}
    if rpm:
        m4["rounds_per_minute"] = value(740)
    weapons = [{"name": "weapon_m4a1", "values": m4, "lists": {}, "missing": []}] if with_m4 else []
    document: dict[str, object] = {
        "schema_version": version,
        "theater": {"sha256": f"entry{version}", "merged_sha256": f"merged{version}"},
        "fields": {
            "weapons": ["rounds_per_minute", "ammo_clip/ammo_type", "ballistics/spread", "sway/*"],
            "ammo": ["carry", "magsize"],
            "explosives": ["fusetime", "cookable"],
        },
        "records": {
            "weapons": weapons,
            "ammo": [{"name": "rifle_mag", "values": {"carry": value(12)}, "lists": {}, "missing": ["magsize"]}],
            "explosives": [{"name": "grenade_m67", "values": {"fusetime": value(4)}, "lists": {}, "missing": []}],
        },
    }
    if version >= 2:
        document["player_fields"] = ["health", "speed/*"]
        document["player"] = (
            {"name": "player_settings", "values": {"speed/speed_run": value(170)}, "lists": {}, "missing": []}
            if player
            else None
        )
    return document


def cell(document: dict[str, object], section: str, definition: str, key: str, theater: str) -> object:
    rows = document["rows"]
    assert isinstance(rows, list)
    return next(r[theater] for r in rows if (r["section"], r["definition"], r["key"]) == (section, definition, key))


def test_a_set_key_gives_its_value_and_an_unset_one_is_written_as_unset() -> None:
    document = tv.document(report(2), report(2, rpm=False))
    assert cell(document, "weapons", "weapon_m4a1", "rounds_per_minute", "stock") == {
        "state": "set",
        "value": 740,
        "key": "weapons/weapon_m4a1/rounds_per_minute",
        "file": "f.theater",
    }
    assert cell(document, "weapons", "weapon_m4a1", "rounds_per_minute", "tug") == {
        "state": "unset",
        "key": "weapons/weapon_m4a1/rounds_per_minute",
    }
    assert cell(document, "explosives", "grenade_m67", "cookable", "stock")["state"] == "unset"  # ty: ignore[not-subscriptable]
    assert cell(document, "player", "player_settings", "speed/speed_run", "stock")["value"] == 170  # ty: ignore[not-subscriptable]
    assert cell(document, "player", "player_settings", "health", "stock")["state"] == "unset"  # ty: ignore[not-subscriptable]


def test_a_weapons_ammo_keys_come_from_the_ammo_type_it_names() -> None:
    document = tv.document(report(2), report(2))
    assert cell(document, "weapon_ammo", "weapon_m4a1", "carry", "stock") == {
        "state": "set",
        "value": 12,
        "key": "ammo/rifle_mag/carry",
        "file": "f.theater",
    }
    assert cell(document, "weapon_ammo", "weapon_m4a1", "magsize", "stock")["state"] == "unset"  # ty: ignore[not-subscriptable]


def test_a_missing_definition_is_absent_and_a_key_the_report_does_not_read_is_not_read() -> None:
    document = tv.document(report(1), report(2, with_m4=False, player=False))
    assert cell(document, "weapons", "weapon_m4a1", "rounds_per_minute", "tug") == {"state": "absent"}
    assert cell(document, "weapon_ammo", "weapon_m4a1", "carry", "tug") == {"state": "absent"}
    assert cell(document, "player", "player_settings", "speed/speed_run", "tug") == {"state": "absent"}
    assert cell(document, "player", "player_settings", "speed/speed_run", "stock") == {"state": "not_read"}
    assert cell(document, "weapons", "weapon_m4a1", "ballistics/spread", "stock") == {"state": "not_read"}
    assert cell(document, "weapons", "weapon_m4a1", "ballistics/bulletcount", "stock") == {"state": "not_read"}
    assert cell(document, "weapons", "weapon_m4a1", "rounds_per_minute", "stock")["state"] == "set"  # ty: ignore[not-subscriptable]


def test_the_document_holds_every_key_of_the_key_list_once_sorted_and_with_its_schema_version() -> None:
    document = tv.document(report(2), report(2))
    rows = document["rows"]
    assert isinstance(rows, list)
    got = [(r["section"], r["definition"], r["key"]) for r in rows]
    assert got == sorted(got)
    assert len(set(got)) == len(got)
    present = set(got)
    for k in tv.KEYS:
        for d in k.definitions:
            for key in k.keys:
                if not key.endswith("/*"):
                    assert (k.section, d, key) in present
    assert document["schema_version"] == tv.SCHEMA_VERSION


def test_the_document_is_byte_identical_on_a_second_run() -> None:
    first = tv.to_bytes(tv.document(report(2), report(1)))
    assert first == tv.to_bytes(tv.document(report(2), report(1)))


def test_the_key_list_holds_the_gun_table_weapons_and_the_keys_it_is_built_from() -> None:
    weapons = next(k for k in tv.KEYS if k.section == "weapons")
    assert set(weapons.definitions) == set(GUNS)
    for key in ("rounds_per_minute", "ammo_clip/clip_max_rounds", "ammo_clip/clip_default"):
        assert key in weapons.keys


def test_the_committed_file_holds_every_key_of_the_key_list() -> None:
    committed = tv.load()
    rows = committed["rows"]
    assert isinstance(rows, list)
    got = {(r["section"], r["definition"], r["key"]) for r in rows}
    assert [(r["section"], r["definition"], r["key"]) for r in rows] == sorted(got)
    for k in tv.KEYS:
        for d in k.definitions:
            for key in k.keys:
                if key.endswith("/*"):
                    assert any(
                        (k.section, d, g[2][: len(key) - 1]) == (k.section, d, key[:-1])
                        for g in got
                        if g[:2] == (k.section, d)
                    )
                else:
                    assert (k.section, d, key) in got


def test_the_inventory_table_matches_the_committed_file() -> None:
    page = PAGE.read_text(encoding="utf-8")
    assert tv.update_page(page, tv.load()) == page


def test_a_stale_table_is_rewritten_from_the_file() -> None:
    page = f"intro\n{tv.TABLE_BEGIN}\n| old |\n{tv.TABLE_END}\noutro\n"
    values = tv.document(report(2), report(2))
    new = tv.update_page(page, values)
    assert "| old |" not in new
    assert "| weapons | `weapon_m4a1` | `rounds_per_minute` | 740 | 740 |" in new
    assert new.startswith("intro\n")
    assert new.endswith(f"{tv.TABLE_END}\noutro\n")
    with pytest.raises(tv.TheaterValuesError):
        tv.update_page("no markers", values)


def test_the_command_writes_the_file_and_the_table_from_the_same_reports(tmp_path: Path) -> None:
    stock, tug = tmp_path / "stock.json", tmp_path / "tug.json"
    stock.write_text(json.dumps(report(2)), encoding="utf-8")
    tug.write_text(json.dumps(report(2, rpm=False)), encoding="utf-8")
    page = tmp_path / "page.md"
    page.write_text(f"{tv.TABLE_BEGIN}\n{tv.TABLE_END}\n", encoding="utf-8")
    out = tmp_path / "values.json"
    command = [sys.executable, "-m", "mapgen.cli", "theater-values", str(stock), str(tug), "--out", str(out)]
    subprocess.run([*command, "--page", str(page)], check=True, capture_output=True)
    written = json.loads(out.read_text(encoding="ascii"))
    assert written == json.loads(tv.to_bytes(tv.document(report(2), report(2, rpm=False))))
    assert "| weapons | `weapon_m4a1` | `rounds_per_minute` | 740 | unset |" in page.read_text(encoding="utf-8")


# The gun table's values that differ from the stock theater, as (weapon, gun field, gun value, stock value): the
# TUG theater gives each rifle and submachine gun one magazine more, and the machine guns two more.
GUN_DIFFERENCES_FROM_STOCK: set[tuple[str, str, object, object]] = {
    *(
        (w, "spares", 4, 3)
        for w in (
            "weapon_ak74",
            "weapon_akm",
            "weapon_aks74u",
            "weapon_fal",
            "weapon_galil_sar",
            "weapon_l1a1",
            "weapon_m14",
            "weapon_m16a4",
            "weapon_m1a1",
            "weapon_m4a1",
            "weapon_mini14",
            "weapon_mk18",
            "weapon_mp40",
            "weapon_mp5",
            "weapon_sks",
            "weapon_sterling",
            "weapon_ump45",
        )
    ),
    ("weapon_m249", "spares", 3, 1),
    ("weapon_rpk", "spares", 3, 1),
    # The magazine-fed ammunition of the TUG Galil holds 35 rounds, and its size wins over the clip size of 30.
    ("weapon_galil_sar", "magazine", 35, 30),
}


def test_the_gun_table_differs_from_the_stock_theater_only_in_the_listed_values() -> None:
    values = tv.load()
    differences: set[tuple[str, str, object, object]] = set()
    for weapon, gun in GUNS.items():
        rpm = tv.stock_value(values, "weapons", weapon, "rounds_per_minute")
        if isinstance(rpm, int | float) and gun.cycle is not None and abs(gun.cycle - 60 / rpm) > 1e-9:
            differences.add((weapon, "cycle", gun.cycle, 60 / rpm))
        for field, key in (("magazine", "ammo_clip/clip_max_rounds"), ("spares", "ammo_clip/clip_default")):
            stock = tv.stock_value(values, "weapons", weapon, key)
            if stock is not None and getattr(gun, field) != stock:
                differences.add((weapon, field, getattr(gun, field), stock))
    assert differences == GUN_DIFFERENCES_FROM_STOCK


def test_an_unset_key_carries_the_engine_default_and_a_set_key_does_not() -> None:
    document = tv.document(report(2), report(2, rpm=False))
    rows = document["rows"]
    assert isinstance(rows, list)
    by_key = {(r["section"], r["definition"], r["key"]): r for r in rows}
    cookable = by_key[("explosives", "grenade_m67", "cookable")]["engine_default"]
    assert cookable["known"] is True
    assert cookable["read"] is True
    assert cookable["value"] == 1
    assert cookable["offset"] == "0x2c1f5e"
    rpm = by_key[("weapons", "weapon_m4a1", "rounds_per_minute")]["engine_default"]
    assert (rpm["read"], rpm["value"]) == (True, 0)
    health = by_key[("player", "player_settings", "health")]["engine_default"]
    assert (health["known"], health["read"], health["value"]) == (True, False, None)
    assert "engine_default" not in by_key[("explosives", "grenade_m67", "fusetime")]
    assert document["engine_library"] == tv.ENGINE_LIBRARY


def test_an_unset_key_with_no_known_default_is_written_as_unknown_with_a_reason() -> None:
    document = tv.document(report(2), report(2))
    magsize = cell(document, "weapon_ammo", "weapon_m4a1", "magsize", "stock")
    assert magsize["state"] == "unset"  # ty: ignore[not-subscriptable]
    rows = document["rows"]
    assert isinstance(rows, list)
    row = next(
        r for r in rows if (r["section"], r["definition"], r["key"]) == ("weapon_ammo", "weapon_m4a1", "magsize")
    )
    assert row["engine_default"]["known"] is False
    assert row["engine_default"]["reason"]


def test_the_table_shows_the_engine_default_of_an_unset_key() -> None:
    text = tv.table(tv.document(report(2), report(2)))
    assert (
        "| explosives | `grenade_m67` | `cookable` | unset | unset | "
        "1 (`explosiveDefinition_t::Clear()` at `0x2c1f5e`) |" in text
    )
    assert (
        "| player | `player_settings` | `health` | unset | unset | "
        "not read (`CINSPlayer::SharedSpawn()` at `0x295af3`) |" in text
    )
    assert "| explosives | `grenade_m67` | `fusetime` | 4 | 4 |  |" in text


def test_the_server_library_the_defaults_come_from_is_the_one_in_the_game_libraries_manifest() -> None:
    assert tv.ENGINE_LIBRARY["sha256"] == "5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483"


def test_every_key_the_committed_file_leaves_unset_has_a_known_engine_default() -> None:
    rows = tv.load()["rows"]
    assert isinstance(rows, list)
    unset = [r for r in rows if "unset" in (r["stock"]["state"], r["tug"]["state"])]
    assert unset
    # The reader of the armour penetration loss is not located in the server library; the engine damage runs
    # confirm that an unset loss counts as 0.
    unknown = [r for r in unset if not r.get("engine_default", {}).get("known")]
    assert {(r["section"], r["key"]) for r in unknown} <= {("player_gear", "penetration_power_loss")}


def test_the_fire_cycle_is_sixty_over_the_stock_rounds_per_minute_and_none_when_the_theater_leaves_it_unset() -> None:
    assert theater_cycle("weapon_m4a1", tv.document(report(2), report(2))) == pytest.approx(60 / 740)
    assert theater_cycle("weapon_m4a1", tv.document(report(2, rpm=False), report(2))) is None


@pytest.mark.parametrize(
    ("weapon", "rpm", "magazine", "spares"),
    [
        ("weapon_m16a4", 780, 30, 4),
        ("weapon_mk18", 740, 30, 4),
        ("weapon_m14", 710, 20, 4),
        ("weapon_mp5", 900, 30, 4),
        ("weapon_akm", 600, 30, 4),
        ("weapon_rpk", 600, 75, 3),
        ("weapon_sterling", 600, 34, 4),
    ],
)
def test_the_baseline_kit_weapons_take_the_tug_theater_values_and_wait_for_measured_reloads(
    weapon: str, rpm: int, magazine: int, spares: int
) -> None:
    # The TUG theater's numbers (the stock rates are the same; the spare magazines differ).
    gun = GUNS[weapon]
    assert gun.cycle == pytest.approx(60 / rpm)
    assert (gun.magazine, gun.spares) == (magazine, spares)
    # The reloads and the rack of every weapon of `TUG_TIMES` are measured, so the gun waits for nothing.
    assert gun.missing() == ()


@pytest.mark.parametrize(("weapon", "rpm"), [("weapon_m4a1", 740), ("weapon_m249", 775), ("weapon_ump45", 600)])
def test_the_measured_weapons_fire_at_the_stock_theater_rate(weapon: str, rpm: int) -> None:
    # The stock theater's rounds_per_minute (docs/design/game-mechanics.md, weapon numbers).
    assert GUNS[weapon].cycle == pytest.approx(60 / rpm)


def test_a_wildcard_key_gives_one_row_for_each_key_either_theater_holds() -> None:
    stock, tug = report(2), report(2)
    for rep, names in ((stock, ("hitgroup_head",)), (tug, ("hitgroup_head", "hitgroup_leg"))):
        rep["fields"]["ammo"].append("damagehitgroups/*")  # ty: ignore[not-subscriptable]
        rep["records"]["ammo"][0]["values"].update(  # ty: ignore[not-subscriptable]
            {f"damagehitgroups/{n}": value(1) for n in names}
        )
    stock["records"]["weapons"][0]["values"]["ammo_clip/ammo_type"] = value("rifle_mag")  # ty: ignore[not-subscriptable]
    rows = tv.document(stock, tug)["rows"]
    assert isinstance(rows, list)
    groups = {(r["key"], r["stock"]["state"], r["tug"]["state"]) for r in rows if "hitgroups" in r["key"]}
    assert ("damagehitgroups/hitgroup_head", "set", "set") in groups
    assert ("damagehitgroups/hitgroup_leg", "unset", "set") in groups


def test_a_gear_item_gives_one_row_for_each_armour_hit_group_either_theater_holds() -> None:
    stock, tug = report(2), report(2)
    stock["fields"]["player_gear"] = ["gear_weight", "penetration_power_loss", "damagehitgroups/*"]  # ty: ignore[invalid-assignment]
    stock["records"]["player_gear"] = [  # ty: ignore[invalid-assignment]
        {
            "name": "sec_heavy_armor",
            "values": {"damagehitgroups/hitgroup_chest": value(0.1)},
            "lists": {},
            "missing": [],
        }
    ]
    rows = tv.document(stock, tug)["rows"]
    assert isinstance(rows, list)
    armour = [r for r in rows if r["section"] == "player_gear" and r["definition"] == "sec_heavy_armor"]
    armour.sort(key=lambda r: r["key"])
    assert [r["key"] for r in armour] == [
        "damagehitgroups/hitgroup_chest",
        "penetration_power_loss",
        "penetration_power_required",
    ]
    assert armour[0]["stock"] == {
        "state": "set",
        "value": 0.1,
        "key": "player_gear/sec_heavy_armor/damagehitgroups/hitgroup_chest",
        "file": "f.theater",
    }
    assert armour[0]["tug"] == {"state": "not_read"}


def test_the_committed_file_holds_the_tug_armour_hit_group_factors_of_each_armour_item() -> None:
    rows = tv.load()["rows"]
    assert isinstance(rows, list)
    heavy = {
        r["key"]: r["tug"]["value"]
        for r in rows
        if (r["section"], r["definition"]) == ("player_gear", "sec_heavy_armor") and r["tug"]["state"] == "set"
    }
    assert heavy["damagehitgroups/hitgroup_chest"] == 0.1
    assert heavy["damagehitgroups/hitgroup_head"] == 1
    for item in tv.ARMOUR_ITEMS:
        assert any(r["definition"] == item and r["tug"]["state"] == "set" for r in rows)


def test_the_lean_spread_factor_is_a_weapon_key_the_records_read_with_its_engine_default() -> None:
    weapons = next(k for k in tv.KEYS if k.section == "weapons")
    assert "ballistics/spread_frac_lean" in weapons.keys
    assert "ballistics/spread_frac_lean" in WEAPON_FIELDS
    # weaponDefinition_t::Clear stores 1.0f in the factor, which InitFromKV keeps when the key is unset.
    assert tv.engine_default("weapons", "ballistics/spread_frac_lean")["value"] == 1


def _row(section: str, definition: str, key: str) -> dict[str, object]:
    rows = json.loads(tv.VALUES_FILE.read_text(encoding="utf-8"))["rows"]
    return next(r for r in rows if (r["section"], r["definition"], r["key"]) == (section, definition, key))


@pytest.mark.parametrize(
    ("key", "tug_value"),
    [
        ("damage/default_penetration_power", 10),
        ("damage/max_penetration_distance", 300),
        ("damage/bulletpenetrationpower/char_tex_wood", 30),
        ("damage/bulletpenetrationpower/char_tex_concrete", 50),
        ("damage/bulletpenetrationpower/char_tex_flesh", 35),
        ("damage/bulletpenetrationpower/char_tex_glass", 2),
    ],
)
def test_the_player_penetration_values_are_the_tug_theater_numbers(key: str, tug_value: int) -> None:
    cell = _row("player", "player_settings", key)["tug"]
    assert isinstance(cell, dict)
    assert (cell["state"], cell["value"]) == ("set", tug_value)


@pytest.mark.parametrize(
    ("section", "key", "value", "offset"),
    [
        ("player", "damage/default_penetration_power", 10, "0x2c8f4a"),
        ("player", "damage/max_penetration_distance", 300, "0x2c8f54"),
        ("player_gear", "penetration_power_loss", 0, "0x2c735f"),
        ("player_gear", "penetration_power_required", 0, "0x2c7355"),
    ],
)
def test_an_unset_penetration_key_has_the_engine_default_that_the_server_sets(
    section: str, key: str, value: int, offset: str
) -> None:
    default = tv.engine_default(section, key)
    assert (default["known"], default["value"], default["offset"]) == (True, value, offset)
