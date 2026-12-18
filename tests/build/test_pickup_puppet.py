"""The pickup and drop tries of the measurement puppet: the lines they log read as the reader's rows, the
engine check's pickup run sets the items the golden file names, and the image ships the tries."""

import json
import re
from pathlib import Path

from mapgen.build import engine_check as ec
from mapgen.build.golden import flatten
from mapgen.build.measure import PICKUP_KINDS, read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
GOLDEN = ROOT / "tests" / "fixtures" / "engine_golden.json"


def _source() -> str:
    return (SOURCEMOD / "mapgen_pickup.inc").read_text()


def _format(kind: str) -> str:
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _source())
    assert len(formats) == 1, kind
    return str(formats[0])


def _step(name: str, weapon: str) -> str:
    return (
        f"mapgen_puppet measure step map=fixture_measure uid=7 name={name} weapon={weapon} status=ok"
        " reason=none tries=1 failed=0"
    )


def _plugin_lines() -> list[str]:
    pickup = _format("pickup")
    return [
        pickup % ("fixture_measure", 7, "weapon_ump45", "weapon_m4a1", 32.0, 1, "0.0156", 1, 0, 7, 7, 0, 1),
        pickup % ("fixture_measure", 7, "weapon_ump45", "weapon_m4a1", 160.0, 0, "-1", 0, -1, -1, -1, -1, 0),
        pickup % ("fixture_measure", 7, "weapon_m67", "weapon_m4a1", 32.0, 1, "0.0156", 0, 3, -1, -1, -1, 1),
        _format("pickup_load") % ("fixture_measure", 7, "weapon_m4a1", "weapon_m249", 1),
        _format("drop_life") % ("fixture_measure", 7, "weapon_m4a1", "30.0000", 120.0),
        _format("drop_life") % ("fixture_measure", 7, "weapon_m67", "-1", 120.0),
        _format("drop_limit") % ("fixture_measure", 7, "weapon_m4a1", 20, 12),
        *(_step(name, "weapon_m4a1") for name in PICKUP_KINDS),
    ]


def test_the_plugin_s_pickup_and_drop_lines_read_as_the_reader_s_rows() -> None:
    document = read_measurements(_plugin_lines(), {"weapon_m4a1": "rifle"})
    pickups = document["pickup"]
    assert isinstance(pickups, list)
    assert [(r["weapon"], r["picked"], r["longest_picked"], r["shortest_missed"]) for r in pickups] == [
        ("weapon_m67", "yes", 32.0, None),
        ("weapon_ump45", "mixed", 32.0, 160.0),
    ]
    assert document["pickup_load"] == [{"weapon": "weapon_m4a1", "carried": "weapon_m249", "tries": 1, "loads": "yes"}]
    lives = document["drop_life"]
    assert isinstance(lives, list)
    assert [(r["weapon"], r["removed"], r["lasted"]) for r in lives] == [
        ("weapon_m4a1", "yes", 30.0),
        ("weapon_m67", "no", None),
    ]
    assert document["drop_limit"] == [
        {"weapon": "weapon_m4a1", "tries": 1, "dropped": 20, "remaining": 12.0, "capped": "yes"}
    ]
    steps = document["steps"]
    assert isinstance(steps, list)
    assert sorted(s["name"] for s in steps) == sorted(PICKUP_KINDS)


def test_the_pickup_run_measures_the_items_the_golden_file_names() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    names = {entry["name"] for entry in golden["values"]}
    runs = {run.name: run for lane in ec.plan(golden["weapons"]) for run in lane}
    convars = dict(runs[ec.PICKUP_RUN].convars)
    assert convars["mapgen_puppet_measure_steps"].split(",") == [*PICKUP_KINDS, "flash", "grenade_bounce"]
    items = convars["mapgen_puppet_measure_pickup"].split(",")
    held = convars["mapgen_puppet_measure_pickup_held"]
    carried = convars["mapgen_puppet_measure_pickup_carried"].split(",")
    life = convars["mapgen_puppet_measure_pickup_life"].split(",")
    golden_pickups = {n.split(".")[1] for n in names if n.startswith("pickup.") and n.split(".")[2] == held}
    assert sorted(items) == sorted(golden_pickups)
    assert sorted(carried) == sorted(n.split(".")[2] for n in names if n.startswith(f"pickup_load.{held}."))
    assert sorted(life) == sorted({n.split(".")[1] for n in names if n.startswith("drop_life.")})
    assert {n.split(".")[1] for n in names if n.startswith("drop_limit.")} == {held}


def test_the_golden_names_come_from_the_reader_s_rows() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    names = {entry["name"] for entry in golden["values"]}
    values = flatten(read_measurements(_plugin_lines(), {"weapon_m4a1": "rifle"}))
    for name in ("pickup_load.weapon_m4a1.weapon_m249.loads", "drop_limit.weapon_m4a1.remaining"):
        assert name in values
        assert name in names


def test_the_image_ships_the_pickup_tries() -> None:
    assert '#include "mapgen_pickup.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "images/builder/sourcemod/mapgen_pickup.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_pickup.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    assert "PickupAddTries();" in measure
    assert "PickupAct(client, buttons, now, map, uid);" in measure
