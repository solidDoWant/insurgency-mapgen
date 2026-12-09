"""The engine check's magazine run: the planned run, its checks against the theater, and its rows."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, cast

import pytest
from srctools.vpk import VPK
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.activities import BuildActivities
from mapgen.build.measure import MeasureError, read_measurements, to_json
from mapgen.build.measure_sequence import FIELDS as SEQUENCE_FIELDS
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup, _step
from tests.build.test_engine_check_damage import theater_text

WEAPON_TABLE = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}


def _sequence_line(
    *,
    weapon: str = "weapon_m4a1",
    upgrade: str = "none",
    reload: int = 1,
    before: str = "30_30_30",
    after: str = "30_30_25",
    chambered: int = 1,
    seconds: str = "2.250",
) -> str:
    return (
        f"{STAMP} measure magazine_sequence map={MAP} uid=2 weapon={weapon} upgrade={upgrade} reload={reload} "
        f"fired=5 clip_before=26 clip_after=31 chambered={chambered} seconds={seconds} before={before} after={after}"
    )


def _rows(lines: list[str]) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", read_measurements(lines, {})["magazine_sequence"])


def test_the_magazines_after_each_reload_are_kept_in_pattern_order() -> None:
    lines = [
        _sequence_line(upgrade="perk_quick_reload", reload=1, after="30_30_25"),
        _sequence_line(upgrade="perk_quick_reload", reload=2, after="30_25_16", chambered=0, seconds="1.500"),
        _sequence_line(reload=1, after="30_30_26"),
        _sequence_line(reload=2, after="30_26_21"),
    ]
    rows = _rows(lines)
    assert [(row["weapon"], row["upgrade"]) for row in rows] == [
        ("weapon_m4a1", None),
        ("weapon_m4a1", "perk_quick_reload"),
    ]
    upgraded = rows[1]["reloads"]
    assert [r["reload"] for r in upgraded] == [1, 2]
    assert [r["magazines_after"] for r in upgraded] == [[30, 30, 25], [30, 25, 16]]
    assert upgraded[1] == {
        "reload": 2,
        "fired": 5,
        "clip_before": 26,
        "clip_after": 31,
        "chambered": "no",
        "seconds": 1.5,
        "magazines_before": [30, 30, 30],
        "magazines_after": [30, 25, 16],
    }
    assert rows[0]["reloads"][0]["chambered"] == "yes"


def test_the_same_magazine_lines_give_the_same_bytes() -> None:
    lines = [_sequence_line(reload=1), _sequence_line(reload=2), _sequence_line(upgrade="perk_a", reload=1)]
    assert to_json(read_measurements(lines, {})) == to_json(read_measurements(list(lines), {}))


@pytest.mark.parametrize(
    "lines",
    [
        [_sequence_line(reload=2)],
        [_sequence_line(reload=1), _sequence_line(reload=3)],
        [_sequence_line(reload=1), _sequence_line(upgrade="perk_a", reload=2)],
    ],
)
def test_a_reload_that_does_not_follow_the_reload_before_it_is_refused(lines: list[str]) -> None:
    with pytest.raises(MeasureError, match="does not follow"):
        read_measurements(lines, {})


@pytest.mark.parametrize(
    ("after", "chambered"), [("1_2_3_4_5_6_7_8_9", 1), ("30_1001", 1), ("30_x", 1), ("30", 2), ("30", -2)]
)
def test_a_magazine_line_out_of_bounds_is_refused(after: str, chambered: int) -> None:
    with pytest.raises(MeasureError):
        read_measurements([_sequence_line(after=after, chambered=chambered)], {})


def test_an_unknown_chambered_round_reads_as_null_and_none_as_no_magazine() -> None:
    rows = _rows([_sequence_line(after="none", chambered=-1)])
    assert rows[0]["reloads"][0]["chambered"] is None
    assert rows[0]["reloads"][0]["magazines_after"] == []


def test_a_weapon_without_magazines_reads_as_null_magazine_lists() -> None:
    rows = _rows([_sequence_line(weapon="weapon_cobra", before="no_magazines", after="no_magazines")])
    reload = rows[0]["reloads"][0]
    assert reload["magazines_before"] is None
    assert reload["magazines_after"] is None


def test_the_magazine_run_sets_the_weapon_the_upgrades_and_the_pattern() -> None:
    sequence = ec.MagazineSequence("weapon_m4a1", ("perk_quick_reload", "weapon_mod_speed_reload"))
    runs = [run for lane in ec.plan(WEAPON_TABLE, None, None, sequence) for run in lane]
    magazine = [run for run in runs if run.name == ec.MAGAZINE_RUN]
    assert len(magazine) == 1
    assert dict(magazine[0].convars) == {
        "mapgen_puppet_measure": "1",
        "mapgen_puppet_measure_steps": "magazine_sequence",
        "mapgen_puppet_measure_weapons": "weapon_m4a1",
        "mapgen_puppet_measure_sequence_upgrades": "perk_quick_reload,weapon_mod_speed_reload",
        "mapgen_puppet_measure_sequence_pattern": "fire 5,reload,fire 10,reload",
    }
    plain = [run for lane in ec.plan(WEAPON_TABLE) for run in lane]
    assert [run for run in runs if run.name != ec.MAGAZINE_RUN] == plain
    extra = sum(ec.planned_seconds(lane, WEAPON_TABLE) for lane in ec.plan(WEAPON_TABLE, None, None, sequence)) - sum(
        ec.planned_seconds(lane, WEAPON_TABLE) for lane in ec.plan(WEAPON_TABLE)
    )
    assert extra == ec.RUN_START_SECONDS + 3 * ec.STEP_COST_SECONDS["magazine_sequence"]


@pytest.mark.parametrize(
    ("upgrades", "pattern"),
    [
        ((), ("fire 0", "reload")),
        ((), ("fire 201", "reload")),
        ((), ("fire 5",)),
        ((), ("fire  5", "reload")),
        ((), ("shoot 5", "reload")),
        ((), ()),
        ((), ("reload",) * 17),
        (tuple(f"perk_{n}" for n in range(8)), ("reload",)),
        (("perk_a", "perk_a"), ("reload",)),
        (("perk a",), ("reload",)),
    ],
)
def test_a_magazine_run_past_its_limits_is_refused(upgrades: tuple[str, ...], pattern: tuple[str, ...]) -> None:
    with pytest.raises(ec.EngineCheckError):
        ec.MagazineSequence("weapon_m4a1", upgrades, pattern)


def test_a_magazine_run_at_its_limits_is_planned() -> None:
    sequence = ec.MagazineSequence(
        "weapon_m4a1", tuple(f"perk_{n}" for n in range(7)), ("fire 200", "fire 1") + ("reload",) * 14
    )
    assert sequence.run().name == ec.MAGAZINE_RUN


def test_an_unknown_upgrade_name_is_refused_with_its_name() -> None:
    sequence = ec.MagazineSequence("weapon_m4a1", ("perk_quick_reload", "perk_missing"))
    with pytest.raises(ec.EngineCheckError, match="unknown upgrade perk_missing"):
        sequence.check_theater(["weapon_m4a1"], ["perk_quick_reload"])
    with pytest.raises(ec.EngineCheckError, match="weapon_m4a1"):
        sequence.check_theater(["weapon_m590"], ["perk_quick_reload", "perk_missing"])
    sequence.check_theater(["Weapon_M4A1"], ["PERK_quick_reload", "perk_missing"])


def _upgrade_theater() -> bytes:
    text = theater_text(dict.fromkeys(WEAPONS, "ammo_a"), [])
    upgrades = (
        '    "weapon_upgrades"\n    {\n        "perk_quick_reload"\n'
        '        {\n            "upgrade_cost" "1"\n        }\n    }\n'
    )
    return (text[: text.rindex("}")] + upgrades + "}\n").encode("latin-1")


def _magazine_check(acts: BuildActivities, upgrades: list[str]) -> EngineCheckResult:
    request = EngineCheckInput(
        build_id=BUILD,
        map_name=MAP,
        weapons=WEAPONS,
        magazine_weapon="weapon_m4a1",
        magazine_upgrades=upgrades,
        magazine_pattern=list(ec.DEFAULT_PATTERN),
    )
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    return result


def _with_theater(tmp_path: Path) -> None:
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    archive.add_file("scripts/theaters/default_checkpoint.theater", _upgrade_theater())
    archive.write_dirfile()


def test_a_check_with_an_unknown_upgrade_stops_before_any_run(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, dict(RUNS))
    _with_theater(tmp_path)
    with pytest.raises(ApplicationError, match="unknown upgrade perk_missing") as raised:
        _magazine_check(acts, ["perk_missing"])
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


def test_the_magazine_rows_are_written_to_measure_json(tmp_path: Path) -> None:
    runs = dict(RUNS)
    runs[ec.MAGAZINE_RUN] = [
        _sequence_line(reload=1),
        _sequence_line(reload=2, after="30_25_16"),
        _sequence_line(upgrade="perk_quick_reload", reload=1),
        _sequence_line(upgrade="perk_quick_reload", reload=2),
        _step("magazine_sequence", "weapon_m4a1"),
        DONE,
    ]
    acts, folder = _setup(tmp_path, runs)
    _with_theater(tmp_path)
    result = _magazine_check(acts, ["perk_quick_reload"])
    assert result.status == "ok", result.errors
    rows = json.loads((folder / "measure.json").read_text())["magazine_sequence"]
    assert [(row["upgrade"], [r["magazines_after"] for r in row["reloads"]]) for row in rows] == [
        (None, [[30, 30, 25], [30, 25, 16]]),
        ("perk_quick_reload", [[30, 30, 25], [30, 30, 25]]),
    ]


SOURCEMOD = Path(__file__).resolve().parents[2] / "images" / "builder" / "sourcemod"


def test_the_plugin_writes_the_fields_the_reader_reads_and_reads_the_planned_settings() -> None:
    source = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    written = re.search(r'"mapgen_puppet measure magazine_sequence ([^"]*)"', source)
    assert written is not None
    assert {pair.split("=")[0] for pair in written[1].split()} == set(SEQUENCE_FIELDS)
    created = set(re.findall(r'CreateConVar\("(mapgen_puppet_measure_sequence_[a-z_]+)"', source))
    planned = {key for key, _ in ec.MagazineSequence("weapon_m4a1").run().convars}
    assert created == {key for key in planned if key.startswith("mapgen_puppet_measure_sequence_")}
    assert '"magazine_sequence"' in (SOURCEMOD / "mapgen_measure.inc").read_text()
    assert '#include "mapgen_magazine.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()


# The ConCommand that calls CC_Install_Weapon_Upgrade, read from the ConCommand constructor call in the
# static initializer of server_srv.so (sha256 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483).
GAME_UPGRADE_COMMAND = "give_upgrade"


def test_the_plugin_installs_an_upgrade_with_the_games_command() -> None:
    source = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    sent = re.findall(r'FakeClientCommand\(client, "([a-z_]+) %s", name\)', source)
    assert sent == [GAME_UPGRADE_COMMAND]
    flagged = set(re.findall(r'(?:Get|Set)CommandFlags\("([a-z_]+)"', source))
    assert flagged == {GAME_UPGRADE_COMMAND}


def test_the_plugin_creates_the_magazines_with_the_games_give_ammo_and_logs_a_weapon_without_them() -> None:
    games = (SOURCEMOD / "mapgen_director.games.txt").read_text()
    assert '"linux"\t\t"@_ZN10CINSPlayer8GiveAmmoEiib"' in games
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    assert 'SDKConf_Signature, "CINSPlayer::GiveAmmo"' in measure
    source = (SOURCEMOD / "mapgen_magazine.inc").read_text()
    assert "SDKCall(g_giveAmmo, client, MEASURE_ADD_MAGAZINES, type, true)" in source
    # The reader's token for a weapon whose ammo uses no magazines.
    assert source.count('"no_magazines"') == 2
