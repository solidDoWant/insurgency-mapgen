"""The free burst: how far a puppet's own rounds turn its view, from the plugin's lines to view_kick.json."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from srctools.vpk import VPK
from temporalio.testing import ActivityEnvironment

from mapgen.build import engine_check as ec
from mapgen.build.gateway import ENGINE_CHECK_ARTIFACT_NAMES
from mapgen.build.models import EngineCheckInput, EngineCheckResult
from mapgen.build.theater import Record, Sourced
from mapgen.build.view_kick import ViewKickError, read_view_kick, to_json
from tests.build.puppet_source import puppet_source
from tests.build.test_engine_check_activity import BUILD, DONE, MAP, RUNS, STAMP, WEAPONS, _setup
from tests.build.test_puppet_protocol import _function

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
GUN = "weapon_m4a1"
ROUNDS = 10
CYCLE = 6
# 0.5 s at 64 ticks a second.
WATCH = 32
# The turn a tick of the kick gives, as a share of the kick: 6 full ticks of 1/64 s and the rest of 0.1 s.
SHARES = [0.28808594] * 6 + [0.12109375]


def _record(vertical: list[float], punch: list[float] | None) -> Record:
    values = {"recoil/recoil_vertical_range": Sourced(vertical, "f", "k")}
    if punch is not None:
        values["recoil/recoil_aim_punch"] = Sourced(punch, "f", "k")
    return Record(GUN, values)


def _burst(
    number: int = 0,
    *,
    weapon: str = GUN,
    kick: float = 1.0,
    side: float = 0.0,
    cycle: int = CYCLE,
    back: float = 0.0,
    fake: int = 0,
    yaw: float = 0.0,
) -> list[str]:
    """The lines of one try whose rounds each turn the view up by `kick` and left by `side` times the share of each
    tick since the round; the view comes down by `back` over the last ticks of the watch."""
    last = (ROUNDS - 1) * cycle
    lines: list[str] = []
    pitch = 1.5
    for tick in range(last + WATCH + 1):
        # The view at the start of the command of `tick + 1`; the first line is the view of round 1's own command.
        rounds = min(tick // cycle + 1, ROUNDS)
        since = tick - (rounds - 1) * cycle
        if tick == 0:
            lines.append(_line(weapon, number, 0, 0, tick=1000, view=(pitch, yaw), fake=fake))
        elif since == 0:
            # The kick before this round still turns the view in the command that fires it.
            pitch -= _share(cycle) * kick
            yaw += _share(cycle) * side
        else:
            pitch -= _share(since) * kick
            yaw += _share(since) * side
        if tick > last + WATCH - 10:
            pitch += back / 10
        shown = (yaw + 180.0) % 360.0 - 180.0
        lines.append(_line(weapon, number, len(lines), rounds, tick=1001 + tick, view=(pitch, shown), fake=fake))
    lines.append(
        f"{STAMP} view_kick_end weapon={weapon} try={number} samples={len(lines)} rounds={ROUNDS}",
    )
    return lines


def _share(since: int) -> float:
    return SHARES[since - 1] if since <= len(SHARES) else 0.0


def _line(
    weapon: str, number: int, sample: int, rounds: int, *, tick: int, view: tuple[float, float], fake: int
) -> str:
    return (
        f"{STAMP} view_kick weapon={weapon} try={number} sample={sample} rounds={rounds} tick={tick} "
        f"view={view[0]:.4f},{view[1]:.4f} fake={fake}"
    )


def _read(lines: list[str], record: Record | None = None) -> dict[str, Any]:
    document = read_view_kick(lines, [GUN], None if record is None else [record])
    weapons = document["weapons"]
    assert isinstance(weapons, list)
    (entry,) = weapons
    assert isinstance(entry, dict)
    return entry


@pytest.mark.parametrize(("cycle", "turn"), [(5, 1.4404), (6, 1.7285), (7, 1.8496)])
def test_a_kept_kick_gives_the_turn_of_the_ticks_between_two_rounds(cycle: int, turn: float) -> None:
    # A kick of 1 degree is the view part of a vertical recoil of 2 degrees with half of it in the aim punch.
    entry = _read(_burst(cycle=cycle), _record([1.5, 2.5], [0.4, 0.6]))
    assert entry["ticks_between_rounds"] == cycle
    assert entry["climb_per_round"] == pytest.approx(turn, abs=1e-3)
    assert entry["last_round_climb"] == pytest.approx(1.8496, abs=1e-3)
    assert entry["total_climb"] == pytest.approx(9 * turn + 1.8496, abs=2e-3)
    assert entry["returned"] == 0.0
    assert (entry["vertical_mean"], entry["kick_mean"]) == (2.0, 1.0)
    assert entry["ratio_to_vertical"] == pytest.approx(turn / 2, abs=1e-3)
    assert entry["ratio_to_kick"] == pytest.approx(turn, abs=1e-3)


def test_a_view_that_loses_the_kick_gives_a_ratio_of_zero() -> None:
    entry = _read(_burst(kick=0.0), _record([2.0, 2.0], [0.5, 0.5]))
    assert (entry["climb_per_round"], entry["total_climb"], entry["ratio_to_kick"]) == (0.0, 0.0, 0.0)


def test_a_view_that_comes_down_after_the_burst_shows_in_returned_and_not_in_the_climb() -> None:
    entry = _read(_burst(back=4.0))
    assert entry["returned"] == pytest.approx(4.0, abs=1e-3)
    assert entry["climb_per_round"] == pytest.approx(1.7285, abs=1e-3)
    assert entry["total_climb"] == pytest.approx(9 * 1.7285 + 1.8496, abs=2e-3)


def test_the_side_of_the_kick_reads_across_the_turn_from_180_to_minus_180() -> None:
    assert _read(_burst(side=0.5, yaw=176.0))["side_per_round"] == pytest.approx(0.8643, abs=1e-3)


def test_the_values_are_means_over_the_tries() -> None:
    entry = _read(_burst(0, kick=1.0) + _burst(1, kick=3.0))
    assert (entry["tries"], entry["rounds"], entry["cut_tries"]) == (2, 20, 0)
    assert entry["climb_per_round"] == pytest.approx(2 * 1.7285, abs=1e-3)


def test_the_flag_of_a_fake_client_is_reported() -> None:
    assert _read(_burst(fake=0))["fake_client"] is False
    assert _read(_burst(0, fake=0) + _burst(1, fake=1))["fake_client"] is True


def test_a_try_cut_by_a_round_end_is_left_out_and_counted() -> None:
    entry = _read(_burst(0, kick=5.0)[:30] + _burst(0) + _burst(1, kick=5.0)[:12])
    assert (entry["tries"], entry["cut_tries"]) == (1, 2)
    assert entry["climb_per_round"] == pytest.approx(1.7285, abs=1e-3)


def test_ratios_without_the_theater_or_its_aim_punch_are_null() -> None:
    entry = _read(_burst())
    assert [entry[key] for key in ("vertical_mean", "ratio_to_vertical", "kick_mean", "ratio_to_kick")] == [None] * 4
    entry = _read(_burst(), _record([2.0, 2.0], None))
    assert entry["ratio_to_vertical"] == pytest.approx(0.8643, abs=1e-3)
    assert (entry["kick_mean"], entry["ratio_to_kick"]) == (None, None)


def test_a_weapon_without_a_finished_try_is_missing_and_the_bytes_repeat() -> None:
    lines = [*_burst(), *_burst(weapon="weapon_m249")[:20]]
    planned = ["weapon_ump45", "weapon_m4a1", "weapon_m249"]
    first = to_json(read_view_kick(lines, planned))
    assert first == to_json(read_view_kick(lines, planned))
    document = json.loads(first)
    assert document["schema_version"] == 1
    assert document["missing"] == ["weapon_m249", "weapon_ump45"]
    assert [entry["weapon"] for entry in document["weapons"]] == [GUN]


@pytest.mark.parametrize(
    "spoil",
    [
        lambda lines: [*lines[:5], *lines[6:]],
        lambda lines: lines[1:],
        lambda lines: [*lines[:5], lines[5].replace("fake=0", "fake=2"), *lines[6:]],
        lambda lines: [*lines[:5], re.sub(r"tick=\d+", "tick=1", lines[5]), *lines[6:]],
        lambda lines: [*lines[:5], re.sub(r"rounds=\d+", "rounds=3", lines[5]), *lines[6:]],
        lambda lines: [*lines[:-1], lines[-1].replace("rounds=10", "rounds=9")],
        lambda lines: [*lines[:-1], re.sub(r"samples=\d+", "samples=4", lines[-1])],
        lambda lines: [*lines, lines[-1]],
        lambda lines: [re.sub(r"view=\S+", "view=nan,0", lines[0]), *lines[1:]],
        lambda lines: [re.sub(r"rounds=\d+", "rounds=1", lines[0]), *lines[1:]],
    ],
)
def test_lines_that_do_not_fit_together_stop_the_read(spoil: Callable[[list[str]], list[str]]) -> None:
    with pytest.raises(ViewKickError, match=r"^line \d+: "):
        read_view_kick(spoil(_burst()), [GUN])


def _runs(*, burst: bool) -> dict[str, ec.EngineRun]:
    return {run.name: run for lane in ec.plan(WEAPONS, burst=burst) for run in lane}


def test_the_burst_option_adds_a_run_of_free_bursts_with_the_three_weapons_at_one_wall() -> None:
    assert "view-kick" not in _runs(burst=False)
    run = _runs(burst=True)["view-kick"]
    assert dict(run.convars) == {
        "mapgen_puppet_measure": "1",
        "mapgen_puppet_measure_burst": "1",
        "mapgen_puppet_measure_burst_free": "1",
        "mapgen_puppet_measure_weapons": "weapon_m249,weapon_m4a1,weapon_ump45",
    }
    # One wall gives 20 tries of each weapon, not 20 for each distance.
    assert [text for _, text in run.files] == ["1000 0.000 0.000\n"]
    assert run.puppets == 1
    assert run.name in ec.RUN_NAMES
    assert "mapgen_puppet_measure_burst_free" not in dict(_runs(burst=True)["aim-burst"].convars)
    # Each of the 60 tries settles for 2 game seconds and watches the view for half a second.
    assert ec.planned_seconds([run], WEAPONS) - ec.RUN_START_SECONDS > 60 * 2.5 / ec.TIMESCALE


def _theater(tmp_path: Path) -> None:
    recoil = '"recoil"\n{\n"recoil_vertical_range" "1.5 2.5"\n"recoil_aim_punch" "0.4 0.6"\n}\n'
    guns = "".join(f'"{name}"\n{{\n{recoil}}}\n' for name in sorted({*WEAPONS, *ec.VIEW_KICK_WEAPONS}))
    text = f'"theater"\n{{\n"weapons"\n{{\n{guns}}}\n}}\n'
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    archive.add_file("scripts/theaters/default_checkpoint.theater", text.encode("latin-1"))
    archive.write_dirfile()


def _play(tmp_path: Path, lines: list[str], *, theater: bool) -> tuple[EngineCheckResult, Path]:
    burst = [f"{STAMP} aim_burst weapon={GUN} distance=250 shot=1 tick=10", *RUNS["aim-range"][:2], DONE]
    acts, folder = _setup(tmp_path, {**RUNS, "aim-burst": burst, "view-kick": [*lines, DONE]})
    if theater:
        _theater(tmp_path)
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, burst=True)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    return result, folder


def test_the_check_writes_the_view_kick_document_against_the_theater_of_the_server(tmp_path: Path) -> None:
    result, folder = _play(tmp_path, _burst(), theater=True)
    assert result.status == "ok", result.errors
    assert "view_kick.json" in result.files
    assert set(result.files) <= set(ENGINE_CHECK_ARTIFACT_NAMES), "a result file that no one can download"
    document = json.loads((folder / "view_kick.json").read_text())
    (entry,) = document["weapons"]
    assert entry["ratio_to_kick"] == pytest.approx(1.7285, abs=1e-3)
    assert document["missing"] == ["weapon_m249", "weapon_ump45"]


def test_a_view_kick_log_that_does_not_read_ends_the_check_as_unreadable(tmp_path: Path) -> None:
    result, folder = _play(tmp_path, _burst()[1:], theater=False)
    assert result.status == "unreadable"
    assert any("the run logs do not read: line 1: sample 1" in error for error in result.errors)
    assert not (folder / "view_kick.json").exists()


def _source() -> str:
    return (SOURCEMOD / "mapgen_view_kick.inc").read_text()


def test_the_plugin_lines_read_with_the_reader() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet view_kick[^"]*)"', _source())
    assert len(formats) == 2
    sample, end = formats[0].replace("%.4f", "%f"), formats[1]
    lines = [
        sample % (GUN, 3, 0, 0, 10, 0.5, 90.0, 0),
        sample % (GUN, 3, 1, 1, 11, 0.5, 90.0, 0),
        sample % (GUN, 3, 2, 2, 17, -1.0, 90.0, 0),
        end % (GUN, 3, 3, 2),
    ]
    entry = _read(lines)
    assert (entry["climb_per_round"], entry["ticks_between_rounds"], entry["fake_client"]) == (1.5, 6, False)


def test_a_free_burst_takes_the_view_of_the_game_after_its_first_round_and_steers_before_it() -> None:
    source = _source()
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    view = _function(source, "ViewKickView")
    steered, free = view.split("return;\n    }\n    if (g_viewKickSamples == 0)")
    assert "g_measureState != MEASURE_ACT || g_measureShots == 0" in steered
    assert "GetClientEyeAngles" not in steered
    assert "GetClientEyeAngles(client, angles);" in free
    # It has the last word on the view of the command, which then goes to the player.
    command = _function(measure, "MeasureRunCmd")
    order = [
        "MeasureAimRangeView(client, angles);",
        "ViewKickView(client, angles);",
        "TeleportEntity(client, NULL_VECTOR, angles, NULL_VECTOR);",
    ]
    assert [command.index(call) for call in order] == sorted(command.index(call) for call in order)
    # Without the setting a burst keeps its aim.
    assert "g_tryBurst[t] && g_measureBurstFree.BoolValue" in _function(source, "ViewKickTry")
    assert re.search(r'CreateConVar\("mapgen_puppet_measure_burst_free", "0"', source)
    assert "(GetEntityFlags(client) & FL_FAKECLIENT) != 0" in _function(source, "ViewKickLog")


def test_a_puppet_has_no_weapon_prediction_only_while_its_command_runs() -> None:
    source = puppet_source()
    # Only a puppet: a person and a stock bot leave the function before the call.
    run = _function(source, "OnPlayerRunCmd")
    order = ["!IsPuppet(client)", "return Plugin_Continue;", "HoldServerKick(client);", "MeasureRunCmd(client"]
    places = [run.index(call, run.index(order[0])) for call in order]
    assert places == sorted(places)
    assert len(re.findall(r"^ +HoldServerKick\(client\);", source, re.M)) == 1
    # The first statement, before the return for a puppet that died in the command.
    assert _function(source, "OnPlayerRunCmdPost").strip().startswith("ReleaseServerKick(client);")
    assert re.search(r"^#define PLAYER_PREDICT_WEAPONS 0xf6a$", source, re.M)
    hold, release = _function(source, "HoldServerKick"), _function(source, "ReleaseServerKick")
    assert re.findall(r"SetEntData\([^;]*;", hold) == ["SetEntData(client, PLAYER_PREDICT_WEAPONS, 0, 1);"]
    assert re.findall(r"SetEntData\([^;]*;", release) == ["SetEntData(client, PLAYER_PREDICT_WEAPONS, 1, 1);"]
    # A setting that the game had off stays off: only a held one goes back on.
    assert release.index("if (g_serverKickHeld[client])") < release.index("SetEntData")
    # A byte that is no flag means another library: the plugin stops before it writes.
    assert hold.index("predict != 1") < hold.index("return;", hold.index("LogError")) < hold.index("SetEntData")


def test_a_free_burst_watches_the_view_for_half_a_second_after_its_last_round() -> None:
    assert re.search(r"^#define VIEW_KICK_WATCH_SECONDS 0\.5$", _source(), re.M)
    assert "GetGameTime() - g_rangeLastShot < VIEW_KICK_WATCH_SECONDS" in _function(_source(), "ViewKickWatching")
    act = _function((SOURCEMOD / "mapgen_measure.inc").read_text(), "MeasureWallAct")
    done = act[act.index("if (g_measureShots >= g_wallRounds)") :]
    assert done.index("ViewKickWatching()") < done.index("ViewKickEnd();") < done.index("MeasureNext(client);")


def test_a_free_burst_writes_no_lines_of_its_impacts() -> None:
    damage = _function((SOURCEMOD / "mapgen_measure.inc").read_text(), "MeasureAimRangeDamage")
    assert damage.index("if (!g_tryRange[t] || ViewKickTry(t))") < damage.index("LogToGame")


def test_the_image_build_gets_the_view_kick_include() -> None:
    path = "images/builder/sourcemod/mapgen_view_kick.inc"
    assert '#include "mapgen_view_kick.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert path in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert f"!{path}" in (ROOT / ".dockerignore").read_text().splitlines()


def test_the_document_shows_the_state_of_the_shots_and_a_lost_upgrade_stops_it() -> None:
    def state(rounds: int, slot: int) -> str:
        return (
            f"mapgen_puppet measure_state try=0 tick={rounds} rounds={rounds} weapon={GUN} entity=9 held=9 stance=1"
            f" flags=0 slots=255,{slot}"
        )

    entry: Any = read_view_kick([*_burst(), state(1, 7), state(2, 7)], [GUN])["weapons"]
    assert entry[0]["states"] == [{"stance": 1, "upgrades": {"1": 7}}]
    with pytest.raises(ViewKickError, match="changed between its rounds"):
        read_view_kick([*_burst(), state(1, 7), state(2, 255)], [GUN])
