"""The engine_check activity against a stand-in round server and compiler."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import stat
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from srctools.vpk import VPK
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import activities
from mapgen.build import engine_check as ec
from mapgen.build import playtest as pt
from mapgen.build.activities import BuildActivities, WorkerPaths
from mapgen.build.gateway import EngineCheckOptions
from mapgen.build.models import ENGINE_CHECK_OPTION_KEYS, EngineCheckInput, EngineCheckResult
from mapgen.build.plugin_source import source_sha256

BUILD = "build-01ENGINECHECK"
MAP = "fixture_measure"
WEAPONS = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
STAMP = "L 12/03/2026 - 10:00:00: mapgen_puppet"
TIMING = pt.RoundTiming(quiet_seconds=0.2, quiet_limit_seconds=2.0, line_gap_seconds=0.0)

# The stand-in server reads the puppet settings the worker wrote, prints the lines the plan gives that
# run once it gets host_timescale, and quits on quit. Like the game, it prints a game log line ("L ...")
# only after log on and sv_logecho 1; a "sleep:S" entry waits S seconds. It records its stdin and its
# settings.
SERVER = """
    import json, pathlib, signal, sys, time
    plan = json.loads(pathlib.Path("plan.json").read_text())
    cfg = pathlib.Path("insurgency/cfg/sourcemod/mapgen_puppet.cfg").read_text()
    if "mapgen_puppet_measure_damage " in cfg:
        run = "damage-1" if "weapon_g00=" in cfg else "damage-2"
    elif "mapgen_puppet_measure_sequence_pattern" in cfg:
        run = "magazine"
    elif "mapgen_puppet_measure_fire_control" in cfg:
        run = "fire-control"
    elif 'mapgen_puppet_measure_steps "sprint_release_throw"' in cfg:
        run = "sprint-throw-1" if "weapon_m67" in cfg else "sprint-throw-2"
    elif 'mapgen_puppet_measure_steps "ammo_dry,' in cfg:
        run = "ammo"
    elif 'mapgen_puppet_measure_steps "movement"' in cfg:
        run = "movement"
    elif 'mapgen_puppet_measure_steps "bot_fire"' in cfg:
        run = "bot-fire"
    elif "mapgen_puppet_measure_counterattack" in cfg:
        run = "counterattack"
    elif "mapgen_puppet_measure_round_rules" in cfg:
        run = "round-rules"
    elif 'mapgen_puppet_measure_steps "underbarrel_reload"' in cfg:
        run = "underbarrel"
    elif 'mapgen_puppet_measure_steps "hit_slow"' in cfg:
        run = "hit-slow"
    elif 'mapgen_puppet_measure_steps "spawn_protection"' in cfg:
        run = "spawn-protection"
    elif 'mapgen_puppet_measure_steps "bot_damage"' in cfg:
        run = "bot-damage"
    elif "mapgen_puppet_measure_grenades" in cfg:
        run = "grenade"
    elif "mapgen_puppet_measure_pickup " in cfg:
        run = "pickup"
    elif "mapgen_puppet_measure_burst_free" in cfg:
        run = "view-kick"
    elif "mapgen_puppet_measure_burst" in cfg:
        run = "aim-burst"
    elif "mapgen_puppet_measure_aim_range" in cfg:
        run = "aim-range"
    elif 'mapgen_puppet_measure_steps "ladder,' in cfg:
        run = "ladder"
    elif 'mapgen_puppet_measure_steps "stock_fire"' in cfg:
        run = "stock-fire"
    elif 'mapgen_puppet_measure_steps "light"' in cfg:
        run = "light"
    elif 'mapgen_puppet_measure_steps "cache"' in cfg:
        run = "cache-attacker"
    elif 'mapgen_puppet_measure_steps "suppression"' in cfg:
        run = "suppression"
    elif "mapgen_puppet_measure_wall " in cfg:
        run = "aim"
    elif 'mapgen_puppet_measure_weapons "weapon_m590' in cfg:
        run = "measure-1"
    else:
        run = "measure-2"
    sm = pathlib.Path("insurgency/addons/sourcemod")
    plugin = (sm / "plugins/mapgen_puppet.smx").read_text()
    gamedata = sorted(p.name for p in (sm / "gamedata").glob("*")) if (sm / "gamedata").is_dir() else []
    offsets = sm / "data" / "mapgen_aim_range.txt"
    offsets = offsets.read_text() if offsets.is_file() else None
    with open(plan["seen"], "a") as f:
        port = sys.argv[sys.argv.index("-port") + 1]
        seen = {"run": run, "cfg": cfg, "port": port, "plugin": plugin, "gamedata": gamedata, "offsets": offsets}
        seen["at"] = time.time()
        seen["nav"] = sorted(p.name for p in pathlib.Path("insurgency/maps").glob("*.nav"))
        seen["args"] = sys.argv[1:]
        f.write(json.dumps(seen) + "\\n")
    what = plan["runs"].get(run, [])
    starts = sum(json.loads(l)["run"] == run for l in open(plan["seen"]))
    if what == "crash" or (what == "crash_once" and starts == 1):
        sys.exit(139)
    if what == "crash_once":
        what = plan["runs"]["after_crash"]
    print("Setting breakpad minidump AppID = 222880", flush=True)
    sent = set()
    for command in sys.stdin:
        with open(plan["stdin"], "a") as f:
            f.write(run + " " + command)
        command = command.strip()
        sent.add(command)
        echo = {"log on", "sv_logecho 1"} <= sent
        if command.startswith("host_timescale") and what != "hang":
            for line in what:
                if line.startswith("sleep:"):
                    time.sleep(float(line[len("sleep:") :]))
                elif line.startswith("quit_sleep:") or line == "ignore_term":
                    pass
                elif echo or not line.startswith("L "):
                    print(line, flush=True)
        if command == "quit":
            for line in what if isinstance(what, list) else []:
                if line == "ignore_term":
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                if line.startswith("quit_sleep:"):
                    time.sleep(float(line[len("quit_sleep:") :]))
            break
"""

COMPILE = """
    import os, pathlib, sys
    vmf, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    with open(os.environ["COMPILES"], "a") as f:
        f.write("x\\n")
    print("== vbsp")
    (out / (vmf.stem + ".bsp")).write_bytes(b"VBSP")
"""


# The stand-in spcomp: writes "compiled:" and the main file's text to the -o file, or fails with an
# error line when the source holds BROKEN. It records its arguments.
SPCOMP = """
    import os, pathlib, sys, time
    time.sleep(0.3)
    args = sys.argv[1:]
    with open(os.environ["SPCOMPS"], "a") as f:
        f.write(" ".join(args) + "\\n")
    out, main = pathlib.Path(args[args.index("-o") + 1]), pathlib.Path(args[-1])
    text = main.read_text()
    if "BROKEN" in text:
        print(f"{main}(3) : error 017: undefined symbol \\"BROKEN\\"")
        print("1 Error.")
        sys.exit(1)
    out.write_text("compiled:" + text)
"""


def _tool(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _sourcemod(home: Path) -> None:
    plugins = home / "addons" / "sourcemod" / "plugins" / "disabled"
    plugins.mkdir(parents=True)
    (plugins / pt.PUPPET_PLUGIN).write_bytes(b"baked")
    gamedata = home / "addons" / "sourcemod" / "gamedata"
    gamedata.mkdir(parents=True)
    (gamedata / "mapgen_director.games.txt").write_text("baked gamedata\n")
    _tool(home / "addons" / "sourcemod" / "scripting" / "spcomp64", SPCOMP)


def _setup(
    tmp_path: Path, runs: dict[str, Any], run_seconds: float = 30.0, step_seconds: float = 30.0
) -> tuple[BuildActivities, Path]:
    root = tmp_path / "server"
    _tool(root / "srcds_linux", SERVER)
    (root / "insurgency" / "maps").mkdir(parents=True)
    plan = {"runs": runs, "seen": str(tmp_path / "seen.jsonl"), "stdin": str(tmp_path / "stdin.txt")}
    (root / "plan.json").write_text(json.dumps(plan))
    folder = tmp_path / "artifacts" / BUILD
    folder.mkdir(parents=True)
    (folder / f"{MAP}.vmf").write_text("versioninfo {}\n")
    (folder / f"{MAP}.txt").write_text('"theaters" {}\n')
    # The light run's stock bot needs the fixture's nav mesh, made from this VMF.
    (folder / f"{MAP}.nav").write_bytes(b"\xce\xfa\xed\xfe nav stand-in")
    vmf_hash = hashlib.sha256(b"versioninfo {}\n").hexdigest()
    (folder / f"{MAP}.vmf.sha256").write_text(f"{vmf_hash}  {MAP}.vmf\n")
    os.environ["COMPILES"] = str(tmp_path / "compiles.txt")
    os.environ["SPCOMPS"] = str(tmp_path / "spcomps.txt")
    _sourcemod(tmp_path / "sourcemod")
    paths = WorkerPaths(
        artifacts_root=tmp_path / "artifacts",
        server_root=root,
        client_root=tmp_path / "client",
        compile_map=str(_tool(tmp_path / "bin" / "compile-map", COMPILE)),
        sourcemod_home=tmp_path / "sourcemod",
        engine_run_seconds=run_seconds,
        engine_step_seconds=step_seconds,
    )
    return BuildActivities(paths, round_timing=TIMING), folder


def _check(
    acts: BuildActivities, build: str = BUILD, theater: str | None = None, damage: bool = False
) -> EngineCheckResult:
    request = EngineCheckInput(build_id=build, map_name=MAP, weapons=WEAPONS, theater=theater, damage=damage)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    return result


def _step(name: str, weapon: str = "none") -> str:
    return f"{STAMP} measure step map={MAP} uid=2 name={name} weapon={weapon} status=ok reason=none tries=3 failed=0"


def _bullet(yaw: float) -> str:
    return (
        f"{STAMP} wall_hit uid=2 weapon=weapon_m4a1 pos=100.00,0.00,64.00 eye=0.00,0.00,64.00 "
        f"view=0.00,{yaw:.2f} t=1.25"
    )


def _aim_lines() -> list[str]:
    # One bullet along the view at each of the aim test's views, for each weapon.
    lines = []
    for weapon in sorted(WEAPONS):
        for pitch in (0.0, -20.0):
            for yaw in (0.0, 90.0, 180.0, 270.0):
                p, y = math.radians(pitch), math.radians(yaw)
                x, yy, z = 100 * math.cos(p) * math.cos(y), 100 * math.cos(p) * math.sin(y), 64 - 100 * math.sin(p)
                lines.append(
                    f"{STAMP} wall_hit uid=2 weapon={weapon} pos={x:.2f},{yy:.2f},{z:.2f} eye=0.00,0.00,64.00 "
                    f"view={pitch:.2f},{yaw:.2f} t=1.25"
                )
    return lines


DONE = f"{STAMP} measure_done uid=2 tries=3"
FIRE_CONTROL = (
    f"{STAMP} measure fire_control map={MAP} uid=2 teammate=3 commands=192 "
    "shots_in_line=0 teammate_hits=0 clear_shots=4 in_line=192"
)
RUNS: dict[str, Any] = {
    "measure-1": [f"{STAMP} measure jump_apex map={MAP} uid=2 apex=49.75", _step("jump"), DONE],
    "measure-2": [_step("reload_tactical", "weapon_m590"), _bullet(90.0), DONE],
    "aim": [*_aim_lines(), DONE],
    "aim-range": [
        f"{STAMP} aim_range_mode stance=stand speed=0.0 sights=0",
        f"{STAMP} aim_range uid=2 weapon=weapon_m4a1 distance=250 drawn=0.000,0.000 pos=0.00,250.00,64.00 "
        "eye=0.00,0.00,64.00 view=0.00,90.00 t=1.00",
        DONE,
    ],
    "fire-control": [FIRE_CONTROL, _step("fire_control"), f"{STAMP} measure_done uid=2 tries=1"],
    "grenade": [
        f"{STAMP} measure grenade map={MAP} uid=2 weapon=weapon_m67 mode=overhand cook=0.0 release=0.5000 "
        "detonate=4.0000 distance=812.5",
        _step("grenade", "weapon_m67"),
        f"{STAMP} measure_done uid=2 tries=1",
    ],
    "pickup": [
        f"{STAMP} measure pickup map={MAP} uid=2 weapon=weapon_ump45 held=weapon_m4a1 distance=32.0 picked=1 "
        "seconds=0.0000 swapped=1 slot=0 clip=7 loaded=7 reserve=0 gained=1",
        _step("pickup", "weapon_ump45"),
        f"{STAMP} measure_done uid=2 tries=1",
    ],
    "ladder": [f"{STAMP} measure crouch map={MAP} uid=2 eye=44.00", _step("crouch"), DONE],
    "light": [
        f"{STAMP} measure light map={MAP} uid=2 area=dark distance=768 watch=20.0 seconds=-1.000",
        _step("light"),
        f"{STAMP} measure_done uid=2 tries=1",
    ],
    "suppression": [_step("suppression", "weapon_m4a1"), DONE],
}


def _every_step(runs: dict[str, Any]) -> dict[str, Any]:
    """``runs`` with a step line, before the last line, for each step a run names and has no line for."""
    planned = {run.name: run for lane in ec.plan(WEAPONS) for run in lane}
    out: dict[str, Any] = {}
    for name, lines in runs.items():
        if name in planned and isinstance(lines, list):
            missing = ec.missing_steps(planned[name], lines)
            out[name] = [*lines[:-1], *(_step(step) for step in missing), lines[-1]]
        else:
            out[name] = lines
    return out


RUNS = _every_step(RUNS)


def _seen(tmp_path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in (tmp_path / "seen.jsonl").read_text().splitlines()]


def test_every_run_plays_with_its_settings_and_the_results_hold_every_run(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    result = _check(acts)
    assert result.status == "ok", result.errors
    assert [run.name for run in result.runs] == [
        "measure-1",
        "suppression",
        "measure-2",
        "light",
        "aim",
        "aim-range",
        "grenade",
        "ladder",
        "fire-control",
        "pickup",
    ]
    assert all(run.status == "ok" for run in result.runs)
    seen = {entry["run"]: entry["cfg"] for entry in _seen(tmp_path)}
    assert 'mapgen_puppet_measure_steps "light"' in seen["light"]
    assert "mapgen_puppet_count 2" in seen["suppression"]
    assert 'mapgen_puppet_measure_suppression "weapon_m4a1"' in seen["suppression"]
    assert (
        'mapgen_puppet_measure_steps "door,door_shot,rack_kit,breakable,jump,'
        'reload_tactical,reload_empty,reload_interrupt,slide,rack,stance"' in seen["measure-1"]
    )
    assert "mapgen_puppet_count 2" in seen["fire-control"]
    assert "mapgen_puppet_count 2" in seen["grenade"]
    assert "mapgen_puppet_count 2" in seen["pickup"]
    assert (
        'mapgen_puppet_measure_steps "pickup,pickup_load,drop_life,drop_limit,flash,grenade_bounce"' in seen["pickup"]
    )
    assert 'mapgen_puppet_measure_steps "ladder,ladder_exit,crouch,crouch_gap,lean,hitgroup"' in seen["ladder"]
    measure = json.loads((folder / "measure.json").read_text())
    assert measure["jump_apex"]["value"] == 49.75
    assert measure["fire_control"]["shots_in_line"] == 0
    # Every planned step wrote a step line (the fakes add the ones a run above leaves out).
    assert {s["name"] for s in measure["steps"]} == {
        "breakable",
        "crouch",
        "crouch_gap",
        "door",
        "door_shot",
        "drop_life",
        "drop_limit",
        "fire_control",
        "flash",
        "light",
        "grenade",
        "grenade_cancel",
        "grenade_death",
        "grenade_bounce",
        "hitgroup",
        "jump",
        "ladder",
        "ladder_exit",
        "lean",
        "mantle",
        "pickup",
        "pickup_load",
        "rack",
        "rack_kit",
        "reload_empty",
        "reload_interrupt",
        "reload_tactical",
        "slide",
        "stance",
        "suppression",
    }
    assert measure["crouch_eye"] == {"value": 44.0, "tries": 1}
    assert [(p["weapon"], p["picked"]) for p in measure["pickup"]] == [("weapon_ump45", "yes")]
    assert [(g["weapon"], g["distance"]) for g in measure["grenade"]] == [("weapon_m67", 812.5)]
    # measure-2's bullet along +x at view yaw 90 is not part of the aim result.
    assert json.loads((folder / "aim.json").read_text())["pass"] is True
    assert {"measure.json", "aim.json", "engine-aim.log", "engine-aim-console.txt"} <= set(result.files)
    # The aim-range run's server finds the drawn offsets where the plugin reads them.
    offsets = {entry["run"]: entry["offsets"] for entry in _seen(tmp_path)}
    assert offsets["aim-range"] == ec.offsets_text(ec.draw_aim_offsets())
    aim_range = json.loads((folder / "aim_range.json").read_text())
    assert [(g["distance"], g["shots"]) for g in aim_range["groups"]] == [(250.0, 1)]
    assert "aim_range.json" in result.files


def test_a_planned_step_that_wrote_no_step_line_fails_the_check_and_is_named(tmp_path: Path) -> None:
    ladder = [line for line in RUNS["ladder"] if "name=lean " not in line]
    acts, _ = _setup(tmp_path, {**RUNS, "ladder": ladder})
    result = _check(acts)
    assert result.status == "runs_failed"
    assert result.errors == ["ladder: planned steps wrote no step line: lean"]


def _bot_flag(uid: int, bot: int) -> str:
    return f"{STAMP} bot_flag uid={uid} bot={bot} flags={257 | (bot == 1) << 9} t=1.00"


def test_a_puppet_that_the_game_takes_for_a_bot_fails_the_check(tmp_path: Path) -> None:
    grenade = [_bot_flag(2, 0), _bot_flag(3, 0), _bot_flag(3, 1), *RUNS["grenade"]]
    pickup = [_bot_flag(2, -1), *RUNS["pickup"]]
    acts, _ = _setup(tmp_path, {**RUNS, "grenade": grenade, "pickup": pickup})
    result = _check(acts)
    assert result.status == "runs_failed"
    assert result.errors == [
        "grenade: the game takes puppet 3 for a bot (FL_FAKECLIENT is set)",
        "pickup: the plugin could not ask whether puppet 2 is a bot",
    ]


def test_puppets_that_the_game_takes_for_persons_pass_the_check(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, {**RUNS, "grenade": [_bot_flag(2, 0), _bot_flag(3, 0), *RUNS["grenade"]]})
    result = _check(acts)
    assert result.status == "ok", result.errors


def test_a_failed_step_still_counts_as_a_step_that_ran(tmp_path: Path) -> None:
    ladder = [line.replace("status=ok reason=none", "status=failed reason=stance") for line in RUNS["ladder"]]
    acts, _ = _setup(tmp_path, {**RUNS, "ladder": ladder})
    result = _check(acts)
    assert result.status == "ok", result.errors


def test_each_lane_plays_on_its_own_round_server(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    _check(acts)
    ports = {entry["run"]: entry["port"] for entry in _seen(tmp_path)}
    assert ports == {
        "measure-1": "27015",
        "suppression": "27015",
        "measure-2": "27016",
        "light": "27016",
        "aim": "27017",
        "aim-range": "27017",
        "grenade": "27018",
        "ladder": "27018",
        "fire-control": "27019",
        "pickup": "27019",
    }


def test_the_lanes_start_without_waiting_for_each_other(tmp_path: Path) -> None:
    pause = ["sleep:2.0"]
    runs = {**RUNS, "measure-1": [*pause, *RUNS["measure-1"]], "measure-2": [*pause, *RUNS["measure-2"]]}
    acts, _ = _setup(tmp_path, runs)
    _check(acts)
    starts = {entry["run"]: float(entry["at"]) for entry in _seen(tmp_path)}
    assert abs(starts["measure-1"] - starts["measure-2"]) < 1.5
    # The aim lane starts at the same time, not after a measurement run has ended.
    assert abs(starts["aim"] - starts["measure-1"]) < 1.5


def test_every_run_is_sped_up_to_timescale_4(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    _check(acts)
    sent = (tmp_path / "stdin.txt").read_text().splitlines()
    for run in RUNS:
        assert f"{run} host_timescale 4" in sent
        assert f"{run} sv_cheats 1" in sent


def test_every_run_turns_the_game_log_on_before_the_puppets_measure(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    _check(acts)
    sent = (tmp_path / "stdin.txt").read_text().splitlines()
    for run in RUNS:
        speed_up = sent.index(f"{run} host_timescale 4")
        assert sent.index(f"{run} log on") < speed_up
        assert sent.index(f"{run} sv_logecho 1") < speed_up


def test_a_second_check_of_the_same_vmf_takes_the_bsp_from_the_cache(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    first = _check(acts)
    second_build = "build-01ENGINECHECK2"
    second = tmp_path / "artifacts" / second_build
    second.mkdir()
    for suffix in (".vmf", ".txt", ".nav", ".vmf.sha256"):
        (second / f"{MAP}{suffix}").write_bytes((tmp_path / "artifacts" / BUILD / f"{MAP}{suffix}").read_bytes())
    again = _check(acts, second_build)
    assert (first.bsp_cached, again.bsp_cached) == (False, True)
    assert (tmp_path / "compiles.txt").read_text().splitlines() == ["x"]
    assert (second / f"{MAP}.bsp").read_bytes() == b"VBSP"


def test_a_changed_vmf_is_compiled_again(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    _check(acts)
    second_build = "build-01ENGINECHECK2"
    second = tmp_path / "artifacts" / second_build
    second.mkdir()
    (second / f"{MAP}.vmf").write_text("versioninfo { }\n")
    (second / f"{MAP}.txt").write_text((folder / f"{MAP}.txt").read_text())
    (second / f"{MAP}.nav").write_bytes((folder / f"{MAP}.nav").read_bytes())
    vmf_hash = hashlib.sha256(b"versioninfo { }\n").hexdigest()
    (second / f"{MAP}.vmf.sha256").write_text(f"{vmf_hash}  {MAP}.vmf\n")
    assert _check(acts, second_build).bsp_cached is False
    assert len((tmp_path / "compiles.txt").read_text().splitlines()) == 2


def test_a_run_that_crashes_fails_only_itself(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, {**RUNS, "measure-2": "crash"})
    result = _check(acts)
    assert result.status == "runs_failed"
    assert {run.name: run.status for run in result.runs} == {
        "measure-1": "ok",
        "suppression": "ok",
        "measure-2": "crashed",
        "light": "ok",
        "aim": "ok",
        "aim-range": "ok",
        "fire-control": "ok",
        "grenade": "ok",
        "ladder": "ok",
        "pickup": "ok",
    }
    measure = json.loads((folder / "measure.json").read_text())
    assert measure["jump_apex"]["value"] == 49.75
    assert any(error.startswith("measure-2: crashed") for error in result.errors)


def test_a_run_whose_server_dies_at_start_is_started_again(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, {**RUNS, "aim": "crash_once", "after_crash": RUNS["aim"]})
    result = _check(acts)
    assert result.status == "ok", result.errors
    assert {run.name: run.status for run in result.runs}["aim"] == "ok"
    assert [e["run"] for e in _seen(tmp_path)].count("aim") == 2
    assert (folder / "aim.json").is_file()


def test_a_run_that_dies_at_start_every_time_fails_after_three_starts(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, {**RUNS, "measure-2": "crash"})
    result = _check(acts)
    assert [e["run"] for e in _seen(tmp_path)].count("measure-2") == 3
    assert any(error.startswith("measure-2: crashed") for error in result.errors)


def test_a_run_without_its_last_line_times_out(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, {**RUNS, "aim": "hang"}, step_seconds=3.0)
    result = _check(acts)
    assert result.status == "runs_failed"
    aim = {run.name: run for run in result.runs}["aim"]
    assert aim.status == "timeout"
    assert aim.error == "no step ended within 3 s, before the first step ended; last plugin line: none"
    # The aim lane's second run still plays.
    assert {run.name: run.status for run in result.runs}["fire-control"] == "ok"


def test_a_run_that_times_out_keeps_the_rows_it_logged_before_it_stalled(tmp_path: Path) -> None:
    throw = (
        f"{STAMP} measure grenade map={MAP} uid=2 weapon=weapon_m67 mode=overhand cook=0.0 "
        "release=0.5000 detonate=4.0000 distance=812.5"
    )
    stalled = [throw, _step("grenade", "weapon_m67")]
    acts, folder = _setup(tmp_path, {**RUNS, "grenade": stalled}, step_seconds=2.0)
    result = _check(acts)
    assert {run.name: run.status for run in result.runs}["grenade"] == "timeout"
    assert result.status == "runs_failed"
    measure = json.loads((folder / "measure.json").read_text())
    assert [(g["weapon"], g["mode"], g["distance"]) for g in measure["grenade"]] == [("weapon_m67", "overhand", 812.5)]


def test_a_stalled_run_names_its_last_step_and_the_plugins_last_line(tmp_path: Path) -> None:
    last = f"{STAMP} measure_equip uid=2 weapon=weapon_m590 active=weapon_m590"
    stalled = [_step("reload_tactical", "weapon_m4a1"), last]
    acts, _ = _setup(tmp_path, {**RUNS, "measure-2": stalled}, step_seconds=2.0)
    result = _check(acts)
    error = {run.name: run.error for run in result.runs}["measure-2"]
    assert error is not None
    assert error.startswith("no step ended within 2 s, after step reload_tactical weapon=weapon_m4a1 status=ok;")
    assert error.endswith(f"last plugin line: {last}")
    assert f"measure-2: timeout: {error}" in result.errors


def test_the_timeout_is_per_step_so_a_run_longer_than_one_step_finishes(tmp_path: Path) -> None:
    # Five steps 1 s apart: the run takes 5 s, longer than the 4 s one step may take, and a slow start
    # of up to 3 s still leaves every gap inside the step limit.
    steps = [entry for n in range(5) for entry in ("sleep:1.0", _step("reload_empty", f"weapon_m{n}"))]
    acts, _ = _setup(tmp_path, {**RUNS, "measure-2": [*steps, DONE]}, step_seconds=4.0)
    result = _check(acts)
    assert {run.name: run.status for run in result.runs}["measure-2"] == "ok", result.errors


def test_a_run_that_keeps_ending_steps_stops_at_the_run_limit(tmp_path: Path) -> None:
    # The run limit counts from the server start, so the first step ends at once and the budget leaves
    # room for a slow start; the later steps are 1 s apart and run past the limit.
    steps = [_step("reload_empty", "weapon_m0")]
    steps += [entry for n in range(1, 10) for entry in ("sleep:1.0", _step("reload_empty", f"weapon_m{n}"))]
    acts, _ = _setup(tmp_path, {**RUNS, "measure-2": [*steps, DONE]}, run_seconds=5.0, step_seconds=30.0)
    result = _check(acts)
    run = {run.name: run for run in result.runs}["measure-2"]
    assert run.status == "timeout"
    assert run.error is not None
    assert run.error.startswith("the run passed 5 s, after step reload_empty")


@pytest.mark.parametrize("weapons", [{}, {"weapon_m4a1": "pistol"}])
def test_a_weapon_table_the_check_cannot_plan_is_not_retried(tmp_path: Path, weapons: dict[str, str]) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=weapons)
    with pytest.raises(Exception, match="weapon") as caught:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert getattr(caught.value, "non_retryable", False)


def _plugin_source(folder: Path, main: str = "// the puppet\n") -> dict[str, bytes]:
    source = {
        "mapgen_puppet.sp": main.encode(),
        "mapgen_measure.inc": b"// measure\n",
        "mapgen_director.games.txt": b"tar gamedata\n",
        "mapgen_extra.games.txt": b"tar only\n",
    }
    (folder / "plugin").mkdir()
    for name, content in source.items():
        (folder / "plugin" / name).write_bytes(content)
    return source


def test_plugin_source_in_the_upload_is_compiled_and_every_run_loads_it(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    source = _plugin_source(folder)
    result = _check(acts)
    assert result.status == "ok", result.errors
    assert (result.plugin, result.plugin_sha256) == ("tar", source_sha256(source))
    seen = _seen(tmp_path)
    assert {entry["run"] for entry in seen} == set(RUNS)
    assert all(entry["plugin"] == "compiled:// the puppet\n" for entry in seen)
    assert all({"mapgen_director.games.txt", "mapgen_extra.games.txt"} <= set(entry["gamedata"]) for entry in seen)
    call = (tmp_path / "spcomps.txt").read_text().split()
    assert call[-1] == str(folder / "plugin" / "mapgen_puppet.sp")
    assert f"-i{folder / 'plugin'}" in call
    assert "plugin-compile.log" in result.files


def test_the_upload_s_gamedata_does_not_outlive_the_check(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    _plugin_source(folder)
    _check(acts)
    gamedata = tmp_path / "server" / "insurgency" / "addons" / "sourcemod" / "gamedata"
    assert (gamedata / "mapgen_director.games.txt").read_text() == "baked gamedata\n"
    assert not (gamedata / "mapgen_extra.games.txt").exists()


def test_a_check_without_plugin_source_runs_the_baked_plugin_and_compiles_nothing(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    result = _check(acts)
    assert (result.plugin, result.plugin_sha256) == ("baked", None)
    assert all(entry["plugin"] == "baked" for entry in _seen(tmp_path))
    assert not (tmp_path / "spcomps.txt").exists()


def test_plugin_source_that_does_not_compile_fails_the_check_and_names_the_error(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    _plugin_source(folder, main="BROKEN\n")
    result = _check(acts)
    assert result.status == "plugin_compile_failed"
    assert len(result.errors) == 1
    assert "spcomp exit 1" in result.errors[0]
    assert 'error 017: undefined symbol "BROKEN"' in result.errors[0]
    assert result.runs == []
    assert not (tmp_path / "seen.jsonl").exists()
    assert "plugin-compile.log" in result.files


def test_the_result_gives_the_plugin_compile_time_and_each_run_s_start_and_total_time(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    _plugin_source(folder)
    result = _check(acts)
    assert result.plugin_compile_seconds >= 0.3
    assert result.runs
    for run in result.runs:
        assert 0.2 <= run.start_seconds <= run.seconds


def test_a_check_with_the_baked_plugin_has_no_plugin_compile_time(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    assert _check(acts).plugin_compile_seconds == 0.0


def test_the_measurement_runs_get_each_weapon_s_squad_slot_from_the_server_s_checkpoint_theater(
    tmp_path: Path,
) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    theater = (
        '"theater"\n{\n'
        '    "player_templates"\n    {\n'
        '        "template_rifleman"\n        {\n'
        '            "allowed_items"\n            {\n                "weapon" "weapon_m4a1"\n            }\n'
        "        }\n    }\n"
        '    "teams"\n    {\n        "security"\n        {\n            "squads"\n            {\n'
        '                "#Fireteam_Alpha"\n                {\n'
        '                    "#Squad_Medic" "template_medic"\n'
        '                    "#Squad_Rifleman" "template_rifleman"\n'
        "                }\n            }\n        }\n    }\n}\n"
    )
    archive = VPK(tmp_path / "server" / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    archive.add_file("scripts/theaters/default_checkpoint.theater", theater.encode("latin-1"))
    archive.write_dirfile()
    result = _check(acts)
    assert result.status == "ok", result.errors
    cfgs = " ".join(entry["cfg"] for entry in _seen(tmp_path) if entry["run"].startswith("measure-"))
    assert "weapon_m4a1=0:1" in cfgs
    # No other weapon of the table is in the rifleman's kit, so no other weapon has a slot.
    assert cfgs.count("=0:") == 1


def test_a_named_theater_reaches_every_server_command_line(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    result = _check(acts, theater="tug39")
    assert result.status == "ok", result.errors
    seen = _seen(tmp_path)
    assert seen
    for entry in seen:
        args = entry["args"]
        assert args[args.index("+mp_theater_override") + 1] == "tug39"


def test_the_stock_theater_is_the_default_and_adds_no_override(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    result = _check(acts)
    assert result.status == "ok", result.errors
    assert all("+mp_theater_override" not in entry["args"] for entry in _seen(tmp_path))


def test_a_run_gives_the_seconds_before_the_plugin_s_first_line_and_after_its_last_step(tmp_path: Path) -> None:
    runs = {
        **RUNS,
        "measure-1": [
            "sleep:0.6",
            f"{STAMP} measure jump_apex map={MAP} uid=2 apex=49.75",
            _step("jump"),
            "sleep:0.7",
            DONE,
        ],
    }
    acts, _ = _setup(tmp_path, runs)
    result = _check(acts)
    run = next(run for run in result.runs if run.name == "measure-1")
    assert 0.6 <= run.lead_seconds < 1.2
    assert 0.7 <= run.tail_seconds < 1.3
    other = next(run for run in result.runs if run.name == "measure-2")
    assert other.lead_seconds < 0.5
    assert other.tail_seconds < 0.5


def test_the_result_gives_the_seconds_before_the_first_server_and_after_the_last(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    _plugin_source(folder)
    result = _check(acts)
    # The stand-in spcomp takes 0.3 s and belongs to the setup.
    assert result.setup_seconds >= 0.3
    assert result.finish_seconds >= 0.0


def test_a_run_gives_the_seconds_the_server_takes_to_go_after_the_run_ends(tmp_path: Path) -> None:
    runs = {**RUNS, "measure-1": [*RUNS["measure-1"], "quit_sleep:0.8"]}
    acts, _ = _setup(tmp_path, runs)
    result = _check(acts)
    slow = next(run for run in result.runs if run.name == "measure-1")
    quick = next(run for run in result.runs if run.name == "measure-2")
    assert 0.8 <= slow.stop_seconds < 1.6
    assert quick.stop_seconds < 0.5


def test_a_server_that_ignores_quit_and_terminate_is_killed_after_a_short_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(activities, "ENGINE_STOP_SECONDS", 0.5)
    runs = {**RUNS, "measure-1": [*RUNS["measure-1"], "ignore_term", "quit_sleep:60"]}
    acts, _ = _setup(tmp_path, runs)
    result = _check(acts)
    slow = next(run for run in result.runs if run.name == "measure-1")
    assert slow.status == "ok"
    assert 1.0 <= slow.stop_seconds < 5.0


def test_a_step_that_keeps_writing_damage_lines_does_not_time_out_before_it_ends(tmp_path: Path) -> None:
    # Six damage lines 1 s apart take longer than the 2 s step limit, but none of the gaps does.
    line = f"{STAMP} measure damage map={MAP} uid=2 weapon=weapon_m1 ammo=a armour=none hitgroup=head lost=100"
    steps = [entry for _ in range(6) for entry in ("sleep:1.0", line)]
    acts, _ = _setup(tmp_path, {**RUNS, "measure-2": [*steps, _step("damage", "weapon_m1"), DONE]}, step_seconds=2.0)
    result = _check(acts)
    assert {run.name: run.status for run in result.runs}["measure-2"] == "ok", result.errors


def test_the_result_names_the_builder_image_of_the_worker_that_ran_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-0123456789ab")
    acts, _folder = _setup(tmp_path, RUNS)
    assert _check(acts).builder_tag == "sha-0123456789ab"


def test_a_request_with_an_option_key_the_worker_does_not_know_is_refused_and_names_the_key(
    tmp_path: Path,
) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    request = EngineCheckInput(
        build_id=BUILD, map_name=MAP, weapons=WEAPONS, option_keys=["map_name", "weapons", "future_run"]
    )
    with pytest.raises(ApplicationError, match="future_run") as raised:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert raised.value.non_retryable
    assert not (tmp_path / "seen.jsonl").exists()


def test_every_option_key_the_gateway_accepts_is_one_the_worker_knows() -> None:
    assert set(EngineCheckOptions.model_fields) == ENGINE_CHECK_OPTION_KEYS


def test_a_check_with_the_cache_option_plays_one_cache_run_with_a_security_puppet(tmp_path: Path) -> None:
    runs = {**RUNS, "cache-attacker": [_step("cache"), DONE]}
    acts, _ = _setup(tmp_path, runs)
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, cache=True)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert result.status == "ok", result.errors
    seen = {entry["run"]: entry["cfg"] for entry in _seen(tmp_path)}
    assert sorted(run for run in seen if run.startswith("cache")) == ["cache-attacker"]
    assert "mapgen_puppet_count 1\n" in seen["cache-attacker"]
    assert "mapgen_puppet_insurgent_count 0\n" in seen["cache-attacker"]
    assert 'mapgen_puppet_measure_steps "cache"' in seen["cache-attacker"]


def test_a_check_with_the_burst_option_writes_the_burst_document_with_the_single_shots(tmp_path: Path) -> None:
    burst = [
        f"{STAMP} aim_burst weapon=weapon_m4a1 distance=250 shot=1 tick=10",
        *RUNS["aim-range"][:2],
        DONE,
    ]
    acts, folder = _setup(tmp_path, {**RUNS, "aim-burst": burst, "view-kick": [DONE]})
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS, burst=True)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert result.status == "ok", result.errors
    seen = {entry["run"]: entry for entry in _seen(tmp_path)}
    assert 'mapgen_puppet_measure_burst "1"' in seen["aim-burst"]["cfg"]
    assert seen["aim-burst"]["offsets"] == ec.offsets_text([(d, 0.0, 0.0) for d in ec.AIM_RANGE_DISTANCES])
    document = json.loads((folder / "aim_burst.json").read_text())
    (group,) = document["groups"]
    assert (group["distance"], group["burst_1"]["shots"], group["single"]["shots"]) == (250.0, 1, 1)
    assert "aim_burst.json" in result.files


def test_a_check_without_the_burst_option_writes_no_burst_document(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=WEAPONS)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert "aim_burst.json" not in result.files
