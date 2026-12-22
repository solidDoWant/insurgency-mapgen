"""The limits document: squad slots, item costs and the supply budget, from a theater built in code."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.build import theater as th
from mapgen.sim import class_choice
from mapgen.sim import class_limits as limits
from tests.build.test_theater_upgrades import lines

THEATER = """
"theater"
{
    "weapons" { "weapon_rifle" { "weapon_cost" "4" } "weapon_nocost" { "rounds_per_minute" "600" } }
    "weapon_upgrades" { "upgrade_scope" { "upgrade_cost" "2" } }
    "player_gear" { "gear_vest" { "gear_cost" "3" } }
    "player_templates"
    {
        "template_rifleman" { "team" "2" "allowed_items" { "weapon" "weapon_m4a1" "weapon" "weapon_ump45"
            "gear" "sec_light_armor" } }
        "template_gunner" { "team" "2" "allowed_items" { "weapon" "weapon_m249" } }
        "template_medic" { "team" "2" }
    }
    "teams"
    {
        "security" { "squads"
            { "a" { "s0" "template_rifleman" "s1" "template_medic" }
            "b" { "s0" "template_gunner" } } }
        "insurgents" { "squads" { "x" { "s0" "template_ins" } } }
    }
}
"""


def report() -> dict[str, object]:
    theater = th.load(lambda n: lines(THEATER).encode() if n == "t.theater" else None, "t.theater")
    return json.loads(th.report_json(theater))


def test_the_document_holds_slots_costs_and_budget_each_with_file_and_key() -> None:
    doc = limits.document(report())
    squads = doc["squads"]
    assert [[s["value"] for s in squad] for squad in squads["security"]] == [  # ty: ignore[not-subscriptable]
        ["template_rifleman", "template_medic"],
        ["template_gunner"],
    ]
    assert squads["insurgents"][0][0]["key"] == "theater/teams/insurgents/squads/x/s0"  # ty: ignore[not-subscriptable]
    costs = doc["costs"]
    assert {k: v["value"] for k, v in costs["weapon_cost"].items()} == {"weapon_rifle": 4}  # ty: ignore[not-subscriptable]
    assert costs["upgrade_cost"]["upgrade_scope"] == {  # ty: ignore[not-subscriptable]
        "file": "t.theater",
        "key": "theater/weapon_upgrades/upgrade_scope/upgrade_cost",
        "value": 2,
    }
    assert costs["gear_cost"]["gear_vest"]["value"] == 3  # ty: ignore[not-subscriptable]
    budget = doc["supply_budget"]
    assert {k: (v["value"], v["key"]) for k, v in budget.items()} == {  # ty: ignore[missing-attribute]
        "mp_supply_token_base": (120, "mp_supply_token_base"),
        "mp_supply_token_bot_base": (120, "mp_supply_token_bot_base"),
        "sm_supply_bot_tokens": (35, "sm_supply_bot_tokens"),
    }
    assert "gg2_supply" in budget["sm_supply_bot_tokens"]["file"]  # ty: ignore[not-subscriptable]
    assert budget["mp_supply_token_base"]["file"].endswith("server_checkpoint.cfg")  # ty: ignore[not-subscriptable]


def test_the_document_reads_back_byte_identical(tmp_path: Path) -> None:
    first = limits.to_bytes(limits.document(report()))
    assert first == limits.to_bytes(limits.document(report()))
    path = tmp_path / "limits.json"
    path.write_bytes(first)
    assert limits.to_bytes(limits.load(path)) == first


def test_a_value_without_its_file_or_key_is_refused() -> None:
    for missing in ("file", "key"):
        broken = copy.deepcopy(report())
        del broken["squads"]["security"][0][0][missing]  # ty: ignore[not-subscriptable]
        with pytest.raises(limits.LimitsError):
            limits.document(broken)
    broken = copy.deepcopy(report())
    del broken["records"]["weapons"][0]["values"]["weapon_cost"]["key"]  # ty: ignore[not-subscriptable]
    with pytest.raises(limits.LimitsError):
        limits.document(broken)
    doc = limits.document(report())
    del doc["costs"]["gear_cost"]["gear_vest"]["file"]  # ty: ignore[not-subscriptable]
    with pytest.raises(limits.LimitsError):
        limits.to_bytes(doc)


def test_an_empty_file_or_key_is_refused() -> None:
    broken = copy.deepcopy(report())
    broken["squads"]["security"][0][0]["file"] = ""  # ty: ignore[not-subscriptable]
    with pytest.raises(limits.LimitsError):
        limits.document(broken)


def test_an_older_report_is_refused() -> None:
    old = report()
    old["schema_version"] = 2
    with pytest.raises(limits.LimitsError):
        limits.document(old)


def test_the_command_writes_the_document_from_a_report(tmp_path: Path) -> None:
    src = tmp_path / "report.json"
    src.write_text(json.dumps(report()))
    out = tmp_path / "out.json"
    run = subprocess.run(
        [sys.executable, "-m", "mapgen.sim.class_limits", str(src), str(out)], capture_output=True, check=False
    )
    assert run.returncode == 0, run.stderr
    assert out.read_bytes() == limits.to_bytes(limits.document(report()))


def test_the_committed_document_loads_and_every_value_has_its_file_and_key() -> None:
    doc = limits.load()
    assert doc["squads"]["security"]  # ty: ignore[not-subscriptable]
    assert doc["squads"]["insurgents"]  # ty: ignore[not-subscriptable]
    assert limits.to_bytes(doc) == limits.LIMITS_FILE.read_bytes()


def reordered_report() -> dict[str, object]:
    rifleman = THEATER[THEATER.index('        "template_rifleman"') : THEATER.index('        "template_gunner"')]
    gunner = THEATER[THEATER.index('        "template_gunner"') : THEATER.index('        "template_medic"')]
    reordered = THEATER.replace(rifleman + gunner, gunner + rifleman)
    assert reordered != THEATER
    theater = th.load(lambda n: lines(reordered).encode() if n == "t.theater" else None, "t.theater")
    return json.loads(th.report_json(theater))


def test_each_template_lists_its_allowed_items_with_file_and_key() -> None:
    allowed = limits.document(report())["allowed_items"]
    assert list(allowed) == ["template_gunner", "template_rifleman"]  # ty: ignore[invalid-argument-type]
    key = "theater/player_templates/template_rifleman/allowed_items/"
    assert allowed["template_rifleman"] == [  # ty: ignore[not-subscriptable]
        {"file": "t.theater", "key": key + "weapon", "value": "weapon:weapon_m4a1"},
        {"file": "t.theater", "key": key + "weapon", "value": "weapon:weapon_ump45"},
        {"file": "t.theater", "key": key + "gear", "value": "gear:sec_light_armor"},
    ]
    assert allowed["template_gunner"][0]["value"] == "weapon:weapon_m249"  # ty: ignore[not-subscriptable]


def test_a_template_without_the_block_is_left_out_and_order_in_the_theater_does_not_matter() -> None:
    assert "template_medic" not in limits.document(report())["allowed_items"]  # ty: ignore[unsupported-operator]
    assert reordered_report()["records"] != report()["records"]
    a = limits.document(reordered_report())["allowed_items"]
    assert json.dumps(a) == json.dumps(limits.document(report())["allowed_items"])


def test_an_entry_without_file_and_key_or_an_empty_list_is_refused() -> None:
    doc = limits.document(report())
    broken = copy.deepcopy(doc)
    del broken["allowed_items"]["template_rifleman"][0]["key"]  # ty: ignore[not-subscriptable]
    with pytest.raises(limits.LimitsError):
        limits.to_bytes(broken)
    empty = copy.deepcopy(report())
    for row in empty["records"]["player_templates"]:  # ty: ignore[not-subscriptable]
        if row["name"] == "template_gunner":
            row["lists"]["allowed_items"] = []
    with pytest.raises(limits.LimitsError):
        limits.document(empty)


def test_a_theater_that_imports_a_base_gives_the_merged_list_with_each_file() -> None:
    base = (
        '"theater" { "player_templates" { "template_rifleman" { "allowed_items" { "weapon" "weapon_m4a1" } }'
        ' "template_gunner" { "allowed_items" { "weapon" "weapon_m249" } } } }'
    )
    top = (
        '"#base" "base.theater"\n"theater" { "player_templates" { "template_rifleman" '
        '{ "allowed_items" { "weapon" "weapon_akm" } } } }'
    )
    files = {"top.theater": top, "base.theater": base}
    theater = th.load(lambda n: lines(files[n]).encode() if n in files else None, "top.theater")
    allowed = limits.document(json.loads(th.report_json(theater)) | {"squads": report()["squads"]})["allowed_items"]
    assert [(r["value"], r["file"]) for r in allowed["template_rifleman"]] == [("weapon:weapon_akm", "top.theater")]  # ty: ignore[not-subscriptable]
    assert [(r["value"], r["file"]) for r in allowed["template_gunner"]] == [("weapon:weapon_m249", "base.theater")]  # ty: ignore[not-subscriptable]


def test_the_committed_limits_give_a_bot_the_plugin_budget_and_a_player_the_engine_budget() -> None:
    doc = limits.load()
    assert (class_choice.budget(doc, "player"), class_choice.budget(doc, "bot")) == (120, 35)
    assert doc["supply_budget"]["mp_supply_token_bot_base"]["value"] == 120  # ty: ignore[not-subscriptable]
