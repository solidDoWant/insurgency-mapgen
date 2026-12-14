"""The limits document: squad slots, item costs and the supply budget, from a theater built in code."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mapgen.build import theater as th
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
        "template_rifleman" { "team" "2" "allowed_items" { "slot_a" "weapon_rifle" "slot_b" "upgrade_scope" } }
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
    return json.loads(th.report_json(theater))  # type: ignore[no-any-return]


def test_the_document_holds_slots_costs_and_budget_each_with_file_and_key() -> None:
    doc = limits.document(report())
    squads = doc["squads"]
    assert [[s["value"] for s in squad] for squad in squads["security"]] == [  # type: ignore[index]
        ["template_rifleman", "template_medic"],
        ["template_gunner"],
    ]
    assert squads["insurgents"][0][0]["key"] == "theater/teams/insurgents/squads/x/s0"  # type: ignore[index]
    costs = doc["costs"]
    assert {k: v["value"] for k, v in costs["weapon_cost"].items()} == {"weapon_rifle": 4}  # type: ignore[index]
    assert costs["upgrade_cost"]["upgrade_scope"] == {  # type: ignore[index]
        "file": "t.theater",
        "key": "theater/weapon_upgrades/upgrade_scope/upgrade_cost",
        "value": 2,
    }
    assert costs["gear_cost"]["gear_vest"]["value"] == 3  # type: ignore[index]
    budget = doc["supply_budget"]
    assert {k: (v["value"], v["key"]) for k, v in budget.items()} == {  # type: ignore[attr-defined]
        "mp_supply_token_base": (120, "mp_supply_token_base"),
        "mp_supply_token_bot_base": (120, "mp_supply_token_bot_base"),
    }
    assert all(v["file"].endswith("server_checkpoint.cfg") for v in budget.values())  # type: ignore[attr-defined]


def test_the_document_reads_back_byte_identical(tmp_path: Path) -> None:
    first = limits.to_bytes(limits.document(report()))
    assert first == limits.to_bytes(limits.document(report()))
    path = tmp_path / "limits.json"
    path.write_bytes(first)
    assert limits.to_bytes(limits.load(path)) == first


def test_a_value_without_its_file_or_key_is_refused() -> None:
    for missing in ("file", "key"):
        broken = copy.deepcopy(report())
        del broken["squads"]["security"][0][0][missing]  # type: ignore[index]
        with pytest.raises(limits.LimitsError):
            limits.document(broken)
    broken = copy.deepcopy(report())
    del broken["records"]["weapons"][0]["values"]["weapon_cost"]["key"]  # type: ignore[index]
    with pytest.raises(limits.LimitsError):
        limits.document(broken)
    doc = limits.document(report())
    del doc["costs"]["gear_cost"]["gear_vest"]["file"]  # type: ignore[index]
    with pytest.raises(limits.LimitsError):
        limits.to_bytes(doc)


def test_an_empty_file_or_key_is_refused() -> None:
    broken = copy.deepcopy(report())
    broken["squads"]["security"][0][0]["file"] = ""  # type: ignore[index]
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
    assert doc["squads"]["security"]  # type: ignore[index]
    assert doc["squads"]["insurgents"]  # type: ignore[index]
    assert limits.to_bytes(doc) == limits.LIMITS_FILE.read_bytes()


def test_each_template_lists_its_allowed_items_with_file_and_key() -> None:
    doc = limits.document(report())
    allowed = doc["allowed_items"]
    assert list(allowed) == ["template_rifleman"]  # type: ignore[call-overload]
    rows = allowed["template_rifleman"]  # type: ignore[index]
    assert [r["value"] for r in rows] == ["slot_a:weapon_rifle", "slot_b:upgrade_scope"]
    assert rows[0]["file"] == "t.theater"
    assert rows[0]["key"].startswith("theater/player_templates/template_rifleman/allowed_items/")
    broken = copy.deepcopy(doc)
    del broken["allowed_items"]["template_rifleman"][0]["key"]  # type: ignore[index]
    with pytest.raises(limits.LimitsError):
        limits.to_bytes(broken)
