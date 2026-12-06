"""The round time of a measurement run: the plugin holds mp_roundtime above the longest run from before the
first preround, so a run never reaches the round timer's Insurgent win and the restart after it."""

import re
from pathlib import Path

from mapgen.build import engine_check as ec
from mapgen.build.activities import WorkerPaths

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"


def _source() -> str:
    return (
        "".join(path.read_text() for path in sorted(SOURCEMOD.glob("*.inc")))
        + (SOURCEMOD / "mapgen_puppet.sp").read_text()
    )


def _function(name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", _source(), re.S)
    assert found is not None, name
    return found.group(1)


def _round_seconds() -> int:
    found = re.search(r"#define MEASURE_ROUND_SECONDS (\d+)", _source())
    assert found is not None
    return int(found.group(1))


def test_the_measurement_round_time_outlasts_the_longest_engine_run() -> None:
    longest_game_seconds = WorkerPaths().engine_run_seconds * ec.TIMESCALE
    assert _round_seconds() > longest_game_seconds


def test_the_plugin_sets_the_round_time_once_its_config_ran_before_the_first_preround() -> None:
    # The game reads mp_roundtime on entering preround; the configs run at the map start, before it.
    assert "MeasureHoldRoundTime();" in _function("OnConfigsExecuted")
    hold = _function("MeasureHoldRoundTime")
    assert hold.index("if (!Measuring())") < hold.index('FindConVar("mp_roundtime")')
    assert "roundTime.IntValue = MEASURE_ROUND_SECONDS;" in hold
    # The cvar's upper bound would clamp the value.
    assert hold.index("roundTime.SetBounds(ConVarBound_Upper, false);") < hold.index(
        "roundTime.IntValue = MEASURE_ROUND_SECONDS;"
    )


def test_the_plugin_puts_the_round_time_back_when_anything_changes_it() -> None:
    assert "roundTime.AddChangeHook(MeasureRoundTimeChanged);" in _function("MeasureHoldRoundTime")
    changed = _function("MeasureRoundTimeChanged")
    assert re.search(r"if \(Measuring\(\) && convar\.IntValue != MEASURE_ROUND_SECONDS\)", changed)
    assert "convar.IntValue = MEASURE_ROUND_SECONDS;" in changed
