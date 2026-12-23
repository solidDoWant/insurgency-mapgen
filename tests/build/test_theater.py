"""The theater reader and its records, on synthetic theaters written in code."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.build import theater as th
from tests.build.test_theater_upgrades import lines

BASE = """
"theater"
{
    "weapons"
    {
        "weapon_base"
        {
            "IsBase" "1"
            "rounds_per_minute" "600"
            "weapon_weight" "4"
            "recoil" { "recoil_vertical_range" "1.5" "recoil_lateral_range" "0.5" "recoil_curve" "models/never/a" }
            "ballistics" { "spread" "0.2" "bulletcount" "1" "FireModes" { "single" "1" "auto" "1" } }
        }
        "weapon_rifle"
        {
            "import" "weapon_base"
            "weapon_cost" "2"
            "rounds_per_minute" "700"
            "ammo_clip" { "ammo_type" "Rifle_Mag" "clip_max" "30" "clip_max_rounds" "31" "clip_default" "6" }
        }
    }
    "ammo"
    {
        "ammo_base" { "IsBase" "1" "Damage" { "10" "100" "5000" "60" } "PenetrationPower" { "10" "200" } }
        "rifle_mag" { "import" "ammo_base" "carry" "6" "magsize" "30" }
    }
    "explosives"
    {
        "grenade_frag"
        {
            "entity_class" "grenade_m67"
            "DetonateDamage" "200"
            "DetonateDamageRadius" "500"
            "FuseTime" "4.5"
            "Cookable" "1"
            "Model" "models/never/in/the/report.mdl"
        }
    }
    "weapon_upgrades"
    {
        "ext_mag" { "upgrade_slot" "1" "upgrade_cost" "1" "allowed_weapons" { "weapon" "weapon_rifle" } }
    }
    "player_templates"
    {
        "template_rifleman"
        {
            "team" "security"
            "buy_order" { "weapon" "weapon_rifle" "weapon_upgrade" "ext_mag" "gear" "armor" }
        }
    }
}
"""

OVERRIDE = """
"#base" "base.theater"
"theater"
{
    "weapons"
    {
        "weapon_rifle" { "rounds_per_minute" "800" }
        "weapon_new" { "import" "weapon_base" "weapon_cost" "3" }
    }
    "ammo"
    {
        "rifle_mag" { "magsize" "40" }
    }
}
"""


def reader(files: dict[str, str]) -> th.Reader:
    def read(name: str) -> bytes | None:
        text = files.get(name)
        return None if text is None else lines(text).encode()

    return read


def by_name(rows: list[th.Record], name: str) -> th.Record:
    return next(r for r in rows if r.name == name)


def loaded() -> th.Theater:
    return th.load(reader({"server.theater": OVERRIDE, "base.theater": BASE}), "server.theater")


def test_the_derived_file_wins_and_base_keys_it_leaves_out_survive() -> None:
    weapons = th.records(loaded())["weapons"]
    rifle = by_name(weapons, "weapon_rifle")
    assert rifle.values["rounds_per_minute"].value == 800
    assert rifle.values["weapon_cost"].value == 2
    assert rifle.values["ammo_clip/clip_max"].value == 30
    assert th.records(loaded())["ammo"][0].values["magsize"].value == 40
    assert th.records(loaded())["ammo"][0].values["carry"].value == 6


def test_a_definition_takes_the_values_it_imports_and_its_own_win() -> None:
    weapons = th.records(loaded())["weapons"]
    new = by_name(weapons, "weapon_new")
    assert new.values["rounds_per_minute"].value == 600
    assert new.values["recoil/recoil_vertical_range"].value == 1.5
    assert new.values["weapon_cost"].value == 3


def test_definitions_marked_as_base_get_no_record() -> None:
    names = [r.name for r in th.records(loaded())["weapons"]]
    assert names == ["weapon_rifle", "weapon_new"]
    assert [r.name for r in th.records(loaded())["ammo"]] == ["rifle_mag"]


def test_a_base_definition_the_derived_side_lacks_is_appended_after_its_own() -> None:
    names = [
        r.name
        for r in th.records(
            th.load(
                reader({"a.theater": OVERRIDE.replace("weapon_rifle", "weapon_x"), "base.theater": BASE}), "a.theater"
            )
        )["weapons"]
    ]
    assert names == ["weapon_x", "weapon_new", "weapon_rifle"]


def test_every_value_names_its_source_file_and_key_path() -> None:
    sections = th.records(loaded())
    rifle = by_name(sections["weapons"], "weapon_rifle")
    assert rifle.values["rounds_per_minute"] == th.Sourced(
        800, "server.theater", "theater/weapons/weapon_rifle/rounds_per_minute"
    )
    assert rifle.values["weapon_cost"] == th.Sourced(2, "base.theater", "theater/weapons/weapon_rifle/weapon_cost")
    assert rifle.values["recoil/recoil_lateral_range"] == th.Sourced(
        0.5, "base.theater", "theater/weapons/weapon_base/recoil/recoil_lateral_range"
    )
    mag = sections["ammo"][0]
    assert mag.values["damage/5000"] == th.Sourced(60, "base.theater", "theater/ammo/ammo_base/damage/5000")


def test_each_record_type_holds_its_fields_and_lists_the_missing_ones() -> None:
    sections = th.records(loaded())
    rifle = by_name(sections["weapons"], "weapon_rifle")
    assert rifle.values["ammo_clip/ammo_type"].value == "rifle_mag"
    assert rifle.values["ballistics/firemodes/auto"].value == 1
    assert "weapon_slot" in rifle.missing
    frag = sections["explosives"][0]
    assert frag.values["fusetime"].value == 4.5
    assert frag.values["cookable"].value == 1
    assert frag.values["detonatedamageradius"].value == 500
    assert frag.values["entity_class"].value == "grenade_m67"
    assert "rocketstartspeed" in frag.missing
    upgrade = sections["weapon_upgrades"][0]
    assert upgrade.values["upgrade_cost"].value == 1
    assert [s.value for s in upgrade.lists["allowed_weapons"]] == ["weapon:weapon_rifle"]
    template = sections["player_templates"][0]
    assert template.values["team"].value == "security"
    assert [s.value for s in template.lists["buy_order"]] == [
        "weapon:weapon_rifle",
        "weapon_upgrade:ext_mag",
        "gear:armor",
    ]


def test_the_report_holds_no_theater_text_beyond_numbers_names_and_keys() -> None:
    text = th.report_json(loaded())
    assert "models/never" not in text
    assert "recoil/recoil_curve" not in text


def test_the_report_names_the_entry_file_hash_and_the_merged_hash() -> None:
    theater = loaded()
    document = json.loads(th.report_json(theater))
    assert document["schema_version"] == th.SCHEMA_VERSION
    assert document["theater"]["sha256"] == hashlib.sha256(lines(OVERRIDE).encode()).hexdigest()
    assert document["theater"]["file"] == "server.theater"
    assert [f["file"] for f in document["theater"]["files"]] == ["base.theater", "server.theater"]
    merged = document["theater"]["merged_sha256"]
    assert len(merged) == 64
    assert merged != document["theater"]["sha256"]


def test_the_merged_hash_changes_with_a_value_and_not_with_layout() -> None:
    first = loaded().merged_sha256()

    def spaced_read(name: str) -> bytes | None:
        text = {"server.theater": OVERRIDE, "base.theater": BASE}[name]
        return ("\n\n// a note\n" + lines(text).replace("\n", "\n\t")).encode()

    spaced = th.load(spaced_read, "server.theater")
    assert spaced.merged_sha256() == first
    changed = th.load(
        reader({"server.theater": OVERRIDE.replace('"800"', '"801"'), "base.theater": BASE}), "server.theater"
    )
    assert changed.merged_sha256() != first


def test_the_report_is_byte_identical_across_runs() -> None:
    assert th.report_json(loaded()) == th.report_json(loaded())


def test_a_directory_theater_and_a_file_theater_read_the_same(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(lines(OVERRIDE))
    (tmp_path / "base.theater").write_text(lines(BASE))
    from_dir = th.report_json(th.load_path(tmp_path))
    from_file = th.report_json(th.load_path(tmp_path / "default.theater"))
    assert from_dir == from_file
    assert (
        by_name(th.records(th.load_path(tmp_path))["weapons"], "weapon_rifle").values["rounds_per_minute"].value == 800
    )


def test_the_command_prints_the_report(tmp_path: Path) -> None:
    (tmp_path / "default.theater").write_text(lines(OVERRIDE))
    (tmp_path / "base.theater").write_text(lines(BASE))
    run = subprocess.run(
        [sys.executable, "-m", "mapgen.cli", "theater-records", str(tmp_path)], capture_output=True, check=False
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.decode() == th.report_json(th.load_path(tmp_path))


@pytest.mark.parametrize("name", ["../outside.theater", "a/../../b.theater", "c:/x.theater"])
def test_a_base_name_leaving_the_theater_directory_is_refused(name: str) -> None:
    files = {"a.theater": f'"#base" "{name}"\n"theater" {{ }}'}
    with pytest.raises(th.TheaterError, match="leaves"):
        th.load(reader(files), "a.theater")


def test_a_directory_reader_does_not_read_outside_its_directory(tmp_path: Path) -> None:
    inner = tmp_path / "inner"
    inner.mkdir()
    (tmp_path / "secret.theater").write_text('"theater" { }')
    assert th.directory_reader(inner)("../secret.theater") is None


def chain(length: int) -> dict[str, str]:
    files = {}
    for index in range(length + 1):
        base = f'"#base" "n_{index + 1}.theater"\n' if index < length else ""
        files[f"n_{index}.theater"] = base + '"theater" { }'
    return files


def test_a_base_chain_of_exactly_the_depth_bound_loads() -> None:
    theater = th.load(reader(chain(th.MAX_BASE_DEPTH)), "n_0.theater")
    assert theater.entry == "n_0.theater"
    assert len(theater.files) == th.MAX_BASE_DEPTH + 1


def test_a_base_chain_one_deeper_than_the_bound_is_refused() -> None:
    with pytest.raises(th.TheaterError, match="deeper"):
        th.load(reader(chain(th.MAX_BASE_DEPTH + 1)), "n_0.theater")


def fan(count: int) -> dict[str, str]:
    bases = "".join(f'"#base" "b_{i}.theater"\n' for i in range(count - 1))
    files = {f"b_{i}.theater": '"theater" { }' for i in range(count - 1)}
    files["top.theater"] = bases + '"theater" { }'
    return files


def test_exactly_the_file_bound_loads() -> None:
    assert len(th.load(reader(fan(th.MAX_FILES)), "top.theater").files) == th.MAX_FILES


def test_one_file_over_the_file_bound_is_refused() -> None:
    with pytest.raises(th.TheaterError, match="more than"):
        th.load(reader(fan(th.MAX_FILES + 1)), "top.theater")


def test_a_file_of_exactly_the_size_bound_loads_and_one_byte_more_is_refused() -> None:
    exact = b'"theater"\n{\n}\n'
    exact += b" " * (th.MAX_FILE_BYTES - len(exact))
    th.load(lambda _name: exact, "a.theater")
    with pytest.raises(th.TheaterError, match="larger"):
        th.load(lambda _name: exact + b" ", "a.theater")


def test_a_theater_with_more_keys_than_the_bound_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    keys = '"theater" { "a" "1" "b" "2" }'  # the theater block and two values: three keys
    monkeypatch.setattr(th, "MAX_KEYS", 3)
    th.load(reader({"a.theater": keys}), "a.theater")
    monkeypatch.setattr(th, "MAX_KEYS", 2)
    with pytest.raises(th.TheaterError, match="keys"):
        th.load(reader({"a.theater": keys}), "a.theater")


def import_chain(length: int) -> str:
    defs = "".join(f'"w_{i}" {{ "import" "w_{i + 1}" }}\n' for i in range(length))
    return f'"theater" {{ "weapons" {{ {defs} "w_{length}" {{ "rounds_per_minute" "5" }} }} }}'


def test_an_import_chain_of_exactly_the_bound_resolves_and_one_deeper_is_refused() -> None:
    ok = th.records(th.load(reader({"a.theater": import_chain(th.MAX_IMPORT_DEPTH)}), "a.theater"))
    assert ok["weapons"][0].values["rounds_per_minute"].value == 5
    with pytest.raises(th.TheaterError, match="import"):
        th.records(th.load(reader({"a.theater": import_chain(th.MAX_IMPORT_DEPTH + 1)}), "a.theater"))


def test_an_import_loop_ends() -> None:
    text = '"theater" { "weapons" { "a" { "import" "b" "weapon_cost" "1" } "b" { "import" "a" "weapon_slot" "2" } } }'
    rows = th.records(th.load(reader({"a.theater": text}), "a.theater"))["weapons"]
    assert rows[0].values["weapon_slot"].value == 2


def test_a_base_loop_is_refused() -> None:
    with pytest.raises(th.TheaterError):
        th.load(reader({"a.theater": '"#base" "a.theater"\n"theater" { }'}), "a.theater")


def test_a_missing_base_file_is_refused() -> None:
    with pytest.raises(th.TheaterError, match="not found"):
        th.load(reader({"a.theater": '"#base" "gone.theater"\n"theater" { }'}), "a.theater")


PLAYER_AND_VECTORS = """
"theater"
{
    "player_settings"
    {
        "health" { }
        "speed" { "speed_run" "170" "frac_side_move" "0.6" "SpeedByWeight" { "0" "1" } }
        "suppression" { "suppression_resistance" "0.15" }
        "stamina" { "stamina_regain" "2.5" "StaminaMaxByWeight" { "60" "120" "640" "40" } }
        "turning" { "prone_yaw" "40" "stand_pitch" "180.5" }
    }
    "weapons"
    {
        "weapon_shotgun"
        {
            "ballistics" { "spread" "2 2 0" "maxrange" "3000" }
            "sway" { "sway_radius_crouch_frac" "0.4" "sway_style" "noise" }
        }
        "weapon_text" { "ballistics" { "spread" "0.5 wide" } }
    }
}
"""


def player_and_vectors() -> th.Theater:
    return th.load(reader({"t.theater": PLAYER_AND_VECTORS}), "t.theater")


def test_the_player_block_gives_its_speed_and_suppression_numbers_and_an_empty_health_reads_as_missing() -> None:
    player = th.player_record(player_and_vectors())
    assert player is not None
    assert {k: v.value for k, v in player.values.items()} == {
        "speed/speed_run": 170,
        "speed/frac_side_move": 0.6,
        "stamina/stamina_regain": 2.5,
        "stamina/staminamaxbyweight/60": 120,
        "stamina/staminamaxbyweight/640": 40,
        "suppression/suppression_resistance": 0.15,
        "turning/prone_yaw": 40,
        "turning/stand_pitch": 180.5,
    }
    assert player.missing == [
        "health",
        "damage/damagehitgroups/*",
        "damage/default_penetration_power",
        "damage/max_penetration_distance",
        "damage/bulletpenetrationpower/*",
    ]
    report = th.report(player_and_vectors())
    assert report["player_fields"] == list(th.PLAYER_FIELDS)
    assert th.report(loaded())["player"] is None


def test_a_vector_value_reads_as_a_list_of_numbers_and_other_text_stays_out() -> None:
    weapons = th.records(player_and_vectors())["weapons"]
    shotgun = by_name(weapons, "weapon_shotgun")
    assert shotgun.values["ballistics/spread"].value == [2, 2, 0]
    assert shotgun.values["sway/sway_radius_crouch_frac"].value == 0.4
    assert "sway/sway_style" not in shotgun.values
    assert "ballistics/spread" in by_name(weapons, "weapon_text").missing


@pytest.mark.parametrize(
    ("text", "expected"),
    [("1 2", [1, 2]), ("1 2 3 4", [1, 2, 3, 4]), ("1 2 3 4 5", None), ("1 inf", None)],
)
def test_a_vector_has_two_to_four_finite_numbers(text: str, expected: list[float] | None) -> None:
    theater = th.load(
        reader({"t.theater": f'"theater" {{ "weapons" {{ "w" {{ "ballistics" {{ "spread" "{text}" }} }} }} }}'}),
        "t.theater",
    )
    record = th.records(theater)["weapons"][0]
    got = record.values.get("ballistics/spread")
    assert (got.value if got is not None else None) == expected


GEAR = """
"theater"
{
    "player_gear"
    {
        "sec_heavy_armor"
        {
            "gear_slot" "armor"
            "gear_weight" "0"
            "gear_cost" "3"
            "penetration_power_loss" "185"
            "print_name" "#never_in_the_report"
            "DamageHitgroups" { "HITGROUP_HEAD" "1.00" "HITGROUP_CHEST" "0.10" }
        }
        "secondary_sling" { "gear_slot" "sling" }
    }
}
"""


def test_a_gear_item_gives_its_hit_group_factors_and_a_gear_item_without_them_lists_them_missing() -> None:
    gear = {r.name: r for r in th.records(th.load(reader({"t.theater": GEAR}), "t.theater"))["player_gear"]}
    assert {k: v.value for k, v in gear["sec_heavy_armor"].values.items()} == {
        "gear_slot": "armor",
        "gear_weight": 0,
        "gear_cost": 3,
        "penetration_power_loss": 185,
        "damagehitgroups/hitgroup_head": 1,
        "damagehitgroups/hitgroup_chest": 0.1,
    }
    assert gear["secondary_sling"].missing == [
        "weapon_slots/*",
        "extra_ammo/*",
        "extra_ammo/primary/*",
        "extra_ammo/secondary/*",
        "extra_ammo/melee/*",
        "extra_ammo/explosive/*",
        "gear_weight",
        "gear_cost",
        "explosive_damage_frac",
        "penetration_power_loss",
        "penetration_power_required",
        "damagehitgroups/*",
    ]
    document = th.report(th.load(reader({"t.theater": GEAR}), "t.theater"))
    assert document["fields"]["player_gear"] == list(th.GEAR_FIELDS)  # ty: ignore[not-subscriptable]
    assert "never_in_the_report" not in th.report_json(th.load(reader({"t.theater": GEAR}), "t.theater"))


SLOTS = """
"theater"
{
    "weapons" { "weapon_a" { "weapon_slot" "Primary" "weapon_max_subslot" "0" "weapon_type" "ballistic" } }
    "player_gear"
    {
        "vest"
        {
            "gear_slot" "vest"
            "weapon_slots" { "explosive" "-1" }
            "extra_ammo" { "primary" "4" "explosive" { "6" "3" } }
        }
    }
}
"""


def test_the_report_gives_the_slots_of_weapons_and_what_gear_adds_to_them() -> None:
    sections = th.records(th.load(reader({"t.theater": SLOTS}), "t.theater"))
    weapon, vest = sections["weapons"][0], sections["player_gear"][0]
    assert {k: v.value for k, v in weapon.values.items()} == {
        "weapon_slot": "primary",
        "weapon_max_subslot": 0,
        "weapon_type": "ballistic",
    }
    assert "weapon_min_subslot" in weapon.missing
    assert {k: v.value for k, v in vest.values.items()} == {
        "gear_slot": "vest",
        "weapon_slots/explosive": -1,
        "extra_ammo/primary": 4,
        "extra_ammo/explosive/6": 3,
    }


SQUADS = """
"theater"
{
    "teams"
    {
        "security"
        {
            "squads"
            {
                "squad_a" { "slot_one" "Template_Rifleman" "slot_two" "template_gunner" }
                "squad_b" { "slot_one" "template_medic" }
            }
        }
        "insurgents" { "squads" { "squad_x" { "s" "template_ins" "print_name" "Never In The Report" } } }
    }
}
"""


def test_the_report_holds_the_squad_slots_of_each_team_in_order_with_their_source() -> None:
    document = json.loads(th.report_json(th.load(reader({"t.theater": SQUADS}), "t.theater")))
    squads = document["squads"]
    assert [[s["value"] for s in squad] for squad in squads["security"]] == [
        ["template_rifleman", "template_gunner"],
        ["template_medic"],
    ]
    assert squads["security"][0][1]["file"] == "t.theater"
    assert squads["security"][0][1]["key"] == "theater/teams/security/squads/squad_a/slot_two"
    assert squads["insurgents"][0][0]["value"] == "template_ins"


def test_a_theater_without_squads_gives_empty_squad_lists() -> None:
    document = json.loads(th.report_json(th.load(reader({"t.theater": GEAR}), "t.theater")))
    assert document["squads"] == {"security": [], "insurgents": []}


MODE_BASE = '"theater" { "weapons" { "weapon_rifle" { "weapon_cost" "4" } } }\n'
MODE_THEATER = """
"#base" "default.theater"
"theater"
{
    "teams"
    {
        "security" { "squads" { "#Fireteam" { "#Lead" "template_rifleman" "#Gun" "template_gunner" } } }
        "insurgents" { "squads" { "#Cell" { "#Fighter" "template_ins" } } }
    }
}
"""


def _mode_dir(tmp_path: Path) -> Path:
    (tmp_path / "default.theater").write_text(lines(MODE_BASE), encoding="latin-1")
    (tmp_path / "default_checkpoint.theater").write_text(lines(MODE_THEATER), encoding="latin-1")
    return tmp_path


def test_a_mode_theater_gives_its_squads_and_the_base_records_and_the_default_theater_has_none(tmp_path: Path) -> None:
    directory = _mode_dir(tmp_path)
    plain = json.loads(th.report_json(th.load_path(directory)))
    assert plain["squads"] == {"security": [], "insurgents": []}
    mode = json.loads(th.report_json(th.load_path(directory, "checkpoint")))
    assert [[s["value"] for s in squad] for squad in mode["squads"]["security"]] == [
        ["template_rifleman", "template_gunner"]
    ]
    assert mode["squads"]["insurgents"][0][0]["file"] == "default_checkpoint.theater"
    assert [r["name"] for r in mode["records"]["weapons"]] == ["weapon_rifle"]


def test_the_command_reads_a_mode_theater_with_the_mode_option(tmp_path: Path) -> None:
    directory = _mode_dir(tmp_path)
    run = subprocess.run(
        [sys.executable, "-m", "mapgen.cli", "theater-records", str(directory), "--mode", "checkpoint"],
        capture_output=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["squads"]["security"] != []


@pytest.mark.parametrize("mode", ["../x", "a/b", "Check point", ""])
def test_a_mode_that_is_not_a_plain_name_is_refused(tmp_path: Path, mode: str) -> None:
    with pytest.raises(th.TheaterError):
        th.load_path(_mode_dir(tmp_path), mode)


def test_a_missing_mode_theater_is_refused(tmp_path: Path) -> None:
    with pytest.raises(th.TheaterError):
        th.load_path(_mode_dir(tmp_path), "survival")


AMMO_CHAIN = """
"theater"
{
    "ammo"
    {
        "default"
        {
            "IsBase" "1"
            "Damage" { "10" "100" "8000" "60" }
            "PenetrationPower" { "10" "300" "8000" "100" }
            "DamageHitgroups" { "HITGROUP_HEAD" "1" "HITGROUP_CHEST" "0.8" }
        }
        "9x19" { "import" "default" "Damage" { "1" "60" "5000" "32" } }
        "9x19mm_smg"
        {
            "import" "9x19"
            "Damage" { "10" "60" "16000" "32" }
            "DamageHitgroups" { "HITGROUP_CHEST" "0.6" }
        }
        "762x38" { "import" "default" }
    }
}
"""


def _ammo(name: str) -> dict[str, object]:
    ammo = th.records(th.load(reader({"a.theater": AMMO_CHAIN}), "a.theater"))["ammo"]
    return {k: v.value for k, v in by_name(ammo, name).values.items()}


def test_an_ammo_curve_a_definition_sets_replaces_the_imported_curve_whole() -> None:
    values = _ammo("9x19mm_smg")
    assert {k: v for k, v in values.items() if k.startswith("damage/")} == {"damage/10": 60, "damage/16000": 32}
    # A curve the definition does not set comes whole from the nearest definition that sets one.
    assert {k: v for k, v in values.items() if k.startswith("penetrationpower/")} == {
        "penetrationpower/10": 300,
        "penetrationpower/8000": 100,
    }
    curve = {k: v for k, v in _ammo("762x38").items() if k.startswith("damage/")}
    assert curve == {"damage/10": 100, "damage/8000": 60}


def test_ammo_hit_group_factors_still_merge_key_by_key_through_imports() -> None:
    values = _ammo("9x19mm_smg")
    assert values["damagehitgroups/hitgroup_chest"] == 0.6
    assert values["damagehitgroups/hitgroup_head"] == 1


SPREAD_KEYS = (
    "spread_frac_lean",
    "spread_frac_jump",
    "spread_frac_bipod",
    "spray_frac_stand",
    "spray_frac_crouch",
    "spray_frac_prone",
    "spray_frac_ironsight",
    "spray_frac_lean",
    "spray_frac_bipod",
)
SPREAD_CURVES = (
    "SpreadStandFracBySpeed",
    "SpreadCrouchFracBySpeed",
    "SpreadProneFracBySpeed",
    "SpreadIronSightFracBySpeed",
    "SprayFracByRecoilShots",
    "SprayFracByRecoilPercent",
)


def spread_theater(own_curve: str) -> th.Theater:
    """A base weapon that sets every spread key and curve, and a weapon that imports it."""
    keys = " ".join(f'"{k}" "{n + 2}"' for n, k in enumerate(SPREAD_KEYS))
    curves = " ".join(f'"{c}" {{ "0" "{n + 1}" "150" "{n + 20}" }}' for n, c in enumerate(SPREAD_CURVES))
    text = f"""
"theater"
{{
    "weapons"
    {{
        "weapon_base" {{ "IsBase" "1" "ballistics" {{ "spread" "0.2" {keys} {curves} }} }}
        "weapon_rifle" {{ "import" "weapon_base" "ballistics" {{ {own_curve} }} }}
    }}
}}
"""
    return th.load(reader({"t.theater": text}), "t.theater")


def test_the_weapon_record_holds_every_spread_key_and_curve_in_lower_case() -> None:
    rifle = by_name(th.records(spread_theater(""))["weapons"], "weapon_rifle")
    for n, key in enumerate(SPREAD_KEYS):
        assert rifle.values[f"ballistics/{key}"].value == n + 2
    for n, curve in enumerate(SPREAD_CURVES):
        assert rifle.values[f"ballistics/{curve.lower()}/0"].value == n + 1
        assert rifle.values[f"ballistics/{curve.lower()}/150"].value == n + 20
    assert not [m for m in rifle.missing if m.startswith("ballistics/spr")]


def test_a_weapons_own_spread_curve_adds_to_the_imported_points() -> None:
    # The engine reads the imported weapon first and then the weapon itself into the same curve without
    # clearing it, so the imported points stay and a point the weapon sets again takes the weapon's value.
    rifle = by_name(
        th.records(spread_theater('"SpreadStandFracBySpeed" { "150" "5" "300" "6" }'))["weapons"], "weapon_rifle"
    )
    curve = {k: v.value for k, v in rifle.values.items() if k.startswith("ballistics/spreadstandfracbyspeed/")}
    assert curve == {
        "ballistics/spreadstandfracbyspeed/0": 1,
        "ballistics/spreadstandfracbyspeed/150": 5,
        "ballistics/spreadstandfracbyspeed/300": 6,
    }


RECOIL_CURVES = tuple(
    f"Recoil{n}FracByWeight"
    for n in ("Base", "IronSight", "Bipod", "Lean", "Move", "Stand", "Crouch", "Prone", "LowStamina", "Max")
)


def test_the_weapon_record_holds_every_recoil_curve_by_weight_in_lower_case() -> None:
    curves = " ".join(f'"{c}" {{ "0" "{n + 1}" "40" "{n + 30}" }}' for n, c in enumerate(RECOIL_CURVES))
    text = f"""
"theater"
{{
    "weapons"
    {{
        "weapon_rifle" {{ "recoil" {{ "recoil_ironsight_frac" "0.6" {curves} }} }}
    }}
}}
"""
    rifle = by_name(th.records(th.load(reader({"t.theater": text}), "t.theater"))["weapons"], "weapon_rifle")
    assert rifle.values["recoil/recoil_ironsight_frac"].value == 0.6
    for n, curve in enumerate(RECOIL_CURVES):
        assert rifle.values[f"recoil/{curve.lower()}/0"].value == n + 1
        assert rifle.values[f"recoil/{curve.lower()}/40"].value == n + 30
    assert not [m for m in rifle.missing if "fracbyweight" in m]


def test_recoil_curves_reach_a_weapon_through_base_files_and_imports() -> None:
    base = """
"theater"
{
    "weapons"
    {
        "weapon_base" { "IsBase" "1" "recoil" { "RecoilMoveFracByWeight" { "0" "1" "40" "1.5" } } }
    }
}
"""
    main = """
"#base" "base.theater"
"theater"
{
    "weapons"
    {
        "weapon_rifle" { "import" "weapon_base" "recoil" { "RecoilMoveFracByWeight" { "40" "2" "80" "3" } } }
    }
}
"""
    theater = th.load(reader({"t.theater": main, "base.theater": base}), "t.theater")
    rifle = by_name(th.records(theater)["weapons"], "weapon_rifle")
    curve = {k: v.value for k, v in rifle.values.items() if k.startswith("recoil/recoilmovefracbyweight/")}
    assert curve == {
        "recoil/recoilmovefracbyweight/0": 1,
        "recoil/recoilmovefracbyweight/40": 2,
        "recoil/recoilmovefracbyweight/80": 3,
    }


FIRE_BASE = """
"theater"
{
    "explosives"
    {
        "grenade_fire"
        {
            "AreaDamageTime" "15"
            "AREADAMAGEFREQUENCY" "0.44"
            "areadamageminradius" "240"
            "AreaDamageMaxRadius" "260"
            "AreaDamageGrowSpeed" "9"
        }
    }
}
"""

FIRE_OVERRIDE = """
"#base" "fire_base.theater"
"theater"
{
    "explosives"
    {
        "grenade_fire" { "AreaDamageAmount" "18" "AreaDamageTime" "20" }
    }
}
"""


def test_the_area_damage_keys_are_read_in_any_case_through_a_base_with_their_source_file() -> None:
    files = {"fire.theater": FIRE_OVERRIDE, "fire_base.theater": FIRE_BASE}
    fire = by_name(th.records(th.load(reader(files), "fire.theater"))["explosives"], "grenade_fire")
    seen = {k: (v.value, v.file) for k, v in fire.values.items() if k.startswith("areadamage")}
    assert seen == {
        "areadamagetime": (20, "fire.theater"),
        "areadamagefrequency": (0.44, "fire_base.theater"),
        "areadamageminradius": (240, "fire_base.theater"),
        "areadamagemaxradius": (260, "fire_base.theater"),
        "areadamagegrowspeed": (9, "fire_base.theater"),
        "areadamageamount": (18, "fire.theater"),
    }
    assert fire.values["areadamageamount"].key == "theater/explosives/grenade_fire/areadamageamount"


PENETRATION = """
"theater"
{
    "player_settings"
    {
        "damage"
        {
            "default_penetration_power" "10"
            "max_penetration_distance" "300"
            "BulletPenetrationPower" { "CHAR_TEX_WOOD" "30" "CHAR_TEX_CONCRETE" "50" }
        }
    }
    "player_gear"
    {
        "sec_heavy_armor" { "penetration_power_loss" "185" "penetration_power_required" "7" }
    }
}
"""


def test_the_player_block_and_the_armour_give_the_penetration_numbers() -> None:
    theater = th.load(reader({"t.theater": PENETRATION}), "t.theater")
    player = th.player_record(theater)
    assert player is not None
    assert {k: v.value for k, v in player.values.items()} == {
        "damage/default_penetration_power": 10,
        "damage/max_penetration_distance": 300,
        "damage/bulletpenetrationpower/char_tex_wood": 30,
        "damage/bulletpenetrationpower/char_tex_concrete": 50,
    }
    armour = {r.name: r for r in th.records(theater)["player_gear"]}["sec_heavy_armor"]
    assert armour.values["penetration_power_required"].value == 7
