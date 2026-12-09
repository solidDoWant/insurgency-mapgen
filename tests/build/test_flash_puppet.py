"""The flash tries of the measurement puppet: the line they log reads as the reader's rows, they are planned at
every flash station and angle of the fixture, the engine check runs them, and each try reads a clean flash."""

import re
from pathlib import Path

from srctools import VMF, Keyvalues

from mapgen.build.engine_check import PICKUP_RUN, plan
from mapgen.build.measure import read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"


def _flash_source() -> str:
    return (SOURCEMOD / "mapgen_flash.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _numbers(source: str, name: str) -> list[float]:
    found = re.search(rf"{name}\[\] = \{{([^}}]*)\}};", source)
    assert found is not None, name
    return [float(value) for value in found.group(1).split(",")]


def test_the_plugin_s_flash_line_reads_as_the_reader_s_rows() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure flash [^"]*)"', _flash_source())
    assert len(formats) == 1
    flash = str(formats[0])
    lines = [
        flash % ("fixture_measure", 7, 200.2, 0.4, 1, 4.5, 255.0),
        flash % ("fixture_measure", 7, 199.8, 0.0, 1, 3.5, 200.0),
        flash % ("fixture_measure", 7, 200.0, 45.0, 0, 0.0, 0.0),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=flash weapon=none status=ok reason=none"
        " tries=3 failed=0",
    ]
    document = read_measurements(lines, {})
    assert document["flash"] == [
        {
            "sight": "blocked",
            "distance": 200.0,
            "angle": 45.0,
            "tries": 1,
            "blinded": "no",
            "duration": 0.0,
            "alpha": 0.0,
        },
        {
            "sight": "clear",
            "distance": 200.0,
            "angle": 0.0,
            "tries": 2,
            "blinded": "yes",
            "duration": 4.0,
            "alpha": 227.5,
        },
    ]


def test_the_flash_step_is_planned_at_every_flash_station_and_angle_and_runs_in_the_pickup_run() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    step = re.search(r"#define MEASURE_STEP_FLASH (\d+)", measure)
    assert step is not None
    assert listed[int(step.group(1))] == "flash"
    assert "return MEASURE_STEP_FLASH;" in _function(measure, "MeasureStepOf")
    assert "GrenadeAddTries();\n        FlashAddTries();" in measure
    assert "FlashAct(client, now, map, uid);" in measure
    assert "FlashView(client, angles);" in measure
    source = _flash_source()
    distances = _numbers(source, "MEASURE_FLASH_DISTANCES")
    angles = _numbers(source, "MEASURE_FLASH_ANGLES")
    assert sorted(angles) == [0.0, 45.0, 90.0, 180.0]
    adds = _function(source, "FlashAddTries")
    assert '"measure_flash_%d%s"' in adds
    assert 'sight == 1 ? "" : "_blocked"' in adds
    # Every planned station is in the fixture: 6 stations at 4 angles make the 24 tries.
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    targets = {ent["targetname"] for ent in vmf.by_class["info_target"]}
    stations = [f"measure_flash_{d:.0f}{end}" for d in distances for end in ("", "_blocked")]
    assert set(stations) <= targets
    assert "measure_flash_bang" in targets
    assert len(stations) * len(angles) == 24
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert '#include "mapgen_flash.inc"' in puppet
    assert "images/builder/sourcemod/mapgen_flash.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_flash.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    runs = [run for lane in plan({"weapon_m4a1": "rifle"}) for run in lane]
    planned = [
        run.name for run in runs if "flash" in dict(run.convars).get("mapgen_puppet_measure_steps", "").split(",")
    ]
    assert planned == [PICKUP_RUN]
    (pickup,) = [run for run in runs if run.name == PICKUP_RUN]
    # The theater's explosive name of the M84 stun grenade.
    assert dict(pickup.convars)["mapgen_puppet_measure_flash"] == "grenade_m84"


def test_a_flash_try_clears_the_old_flash_and_reads_the_new_one_in_the_detonate_event() -> None:
    act = _function(_flash_source(), "FlashAct")
    clear = act.index('SetEntPropFloat(client, Prop_Send, "m_flFlashDuration", 0.0);')
    assert act.index('SetEntPropFloat(client, Prop_Send, "m_flFlashMaxAlpha", 0.0);') < act.index("CreateEntityByName")
    assert clear < act.index("CreateEntityByName")
    # The flashbang stays at the point while its fuse runs.
    assert "SetEntityMoveType(grenade, MOVETYPE_NONE);" in act
    detonated = _function(_flash_source(), "FlashDetonated")
    assert 'GetEntPropFloat(client, Prop_Send, "m_flFlashDuration")' in detonated
    assert 'GetEntPropFloat(client, Prop_Send, "m_flFlashMaxAlpha")' in detonated
    event = _function((SOURCEMOD / "mapgen_puppet.sp").read_text(), "Event_GrenadeDetonate")
    assert "FlashDetonated();" in event
