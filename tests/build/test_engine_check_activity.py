"""The engine_check activity against a stand-in round server and compiler."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from temporalio.testing import ActivityEnvironment

from mapgen.build import playtest as pt
from mapgen.build.activities import BuildActivities, WorkerPaths
from mapgen.build.models import EngineCheckInput, EngineCheckResult

BUILD = "build-01ENGINECHECK"
MAP = "fixture_measure"
WEAPONS = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}
STAMP = "L 12/03/2026 - 10:00:00: mapgen_puppet"
TIMING = pt.RoundTiming(quiet_seconds=0.2, quiet_limit_seconds=2.0, line_gap_seconds=0.0)

# The stand-in server reads the puppet settings the worker wrote, prints the lines the plan gives that
# run once it gets host_timescale, and quits on quit. It records its stdin and its settings.
SERVER = """
    import json, pathlib, sys
    plan = json.loads(pathlib.Path("plan.json").read_text())
    cfg = pathlib.Path("insurgency/cfg/sourcemod/mapgen_puppet.cfg").read_text()
    if "mapgen_puppet_measure_fire_control" in cfg:
        run = "fire-control"
    elif "mapgen_puppet_measure_wall " in cfg:
        run = "aim"
    elif "jump" in cfg:
        run = "measure-1"
    else:
        run = "measure-2"
    with open(plan["seen"], "a") as f:
        port = sys.argv[sys.argv.index("-port") + 1]
        f.write(json.dumps({"run": run, "cfg": cfg, "port": port}) + "\\n")
    what = plan["runs"].get(run, [])
    if what == "crash":
        sys.exit(139)
    print("Setting breakpad minidump AppID = 222880", flush=True)
    for command in sys.stdin:
        with open(plan["stdin"], "a") as f:
            f.write(run + " " + command)
        command = command.strip()
        if command.startswith("host_timescale") and what != "hang":
            for line in what:
                print(line, flush=True)
        if command == "quit":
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


def _tool(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _sourcemod(home: Path) -> None:
    plugins = home / "addons" / "sourcemod" / "plugins" / "disabled"
    plugins.mkdir(parents=True)
    (plugins / pt.PUPPET_PLUGIN).write_bytes(b"smx")


def _setup(tmp_path: Path, runs: dict[str, Any], run_seconds: float = 30.0) -> tuple[BuildActivities, Path]:
    root = tmp_path / "server"
    _tool(root / "srcds_linux", SERVER)
    (root / "insurgency" / "maps").mkdir(parents=True)
    plan = {"runs": runs, "seen": str(tmp_path / "seen.jsonl"), "stdin": str(tmp_path / "stdin.txt")}
    (root / "plan.json").write_text(json.dumps(plan))
    folder = tmp_path / "artifacts" / BUILD
    folder.mkdir(parents=True)
    (folder / f"{MAP}.vmf").write_text("versioninfo {}\n")
    (folder / f"{MAP}.txt").write_text('"theaters" {}\n')
    os.environ["COMPILES"] = str(tmp_path / "compiles.txt")
    _sourcemod(tmp_path / "sourcemod")
    paths = WorkerPaths(
        artifacts_root=tmp_path / "artifacts",
        server_root=root,
        client_root=tmp_path / "client",
        compile_map=str(_tool(tmp_path / "bin" / "compile-map", COMPILE)),
        sourcemod_home=tmp_path / "sourcemod",
        engine_run_seconds=run_seconds,
    )
    return BuildActivities(paths, round_timing=TIMING), folder


def _check(acts: BuildActivities, build: str = BUILD) -> EngineCheckResult:
    request = EngineCheckInput(build_id=build, map_name=MAP, weapons=WEAPONS)
    result: EngineCheckResult = asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    return result


def _step(name: str, weapon: str = "none") -> str:
    return f"{STAMP} measure step map={MAP} uid=2 name={name} weapon={weapon} status=ok reason=none tries=3 failed=0"


def _bullet(yaw: float) -> str:
    return (
        f"{STAMP} bullet_impact uid=2 weapon=weapon_m4a1 start=0.0,0.0,64.0 dir=1.00000000,0.00000000,0.00000000 "
        f"end=100.0,0.0,64.0 eye=0.0,0.0,64.0 view=0.00,{yaw:.2f} t=1.25"
    )


DONE = f"{STAMP} measure_done uid=2 tries=3"
FIRE_CONTROL = (
    f"{STAMP} measure fire_control map={MAP} uid=2 teammate=3 commands=192 "
    "blocked_shots=0 teammate_hits=0 clear_shots=4"
)
RUNS: dict[str, Any] = {
    "measure-1": [f"{STAMP} measure jump_apex map={MAP} uid=2 apex=49.75", _step("jump"), DONE],
    "measure-2": [_step("reload_tactical", "weapon_m590"), _bullet(90.0), DONE],
    "aim": [_bullet(0.0), DONE],
    "fire-control": [FIRE_CONTROL, _step("fire_control"), f"{STAMP} measure_done uid=2 tries=1"],
}


def _seen(tmp_path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in (tmp_path / "seen.jsonl").read_text().splitlines()]


def test_every_run_plays_with_its_settings_and_the_results_hold_every_run(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, RUNS)
    result = _check(acts)
    assert result.status == "ok", result.errors
    assert [run.name for run in result.runs] == ["measure-1", "measure-2", "aim", "fire-control"]
    assert all(run.status == "ok" for run in result.runs)
    seen = {entry["run"]: entry["cfg"] for entry in _seen(tmp_path)}
    assert (
        'mapgen_puppet_measure_steps "jump,mantle,reload_tactical,reload_empty,reload_interrupt"' in seen["measure-1"]
    )
    assert "mapgen_puppet_count 2" in seen["fire-control"]
    measure = json.loads((folder / "measure.json").read_text())
    assert measure["jump_apex"]["value"] == 49.75
    assert measure["fire_control"]["blocked_shots"] == 0
    assert [s["name"] for s in measure["steps"]] == ["fire_control", "jump", "reload_tactical"]
    # measure-2's bullet along +x at view yaw 90 is not part of the aim result.
    assert json.loads((folder / "aim.json").read_text())["pass"] is True
    assert {"measure.json", "aim.json", "engine-aim.log", "engine-aim-console.txt"} <= set(result.files)


def test_each_lane_plays_on_its_own_round_server(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    _check(acts)
    ports = {entry["run"]: entry["port"] for entry in _seen(tmp_path)}
    assert ports == {"measure-1": "27015", "measure-2": "27016", "aim": "27017", "fire-control": "27017"}


def test_every_run_is_sped_up_to_timescale_4(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    _check(acts)
    sent = (tmp_path / "stdin.txt").read_text().splitlines()
    for run in RUNS:
        assert f"{run} host_timescale 4" in sent
        assert f"{run} sv_cheats 1" in sent


def test_a_second_check_of_the_same_vmf_takes_the_bsp_from_the_cache(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    first = _check(acts)
    second_build = "build-01ENGINECHECK2"
    second = tmp_path / "artifacts" / second_build
    second.mkdir()
    for suffix in (".vmf", ".txt"):
        (second / f"{MAP}{suffix}").write_text((tmp_path / "artifacts" / BUILD / f"{MAP}{suffix}").read_text())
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
    assert _check(acts, second_build).bsp_cached is False
    assert len((tmp_path / "compiles.txt").read_text().splitlines()) == 2


def test_a_run_that_crashes_fails_only_itself(tmp_path: Path) -> None:
    acts, folder = _setup(tmp_path, {**RUNS, "measure-2": "crash"})
    result = _check(acts)
    assert result.status == "runs_failed"
    assert {run.name: run.status for run in result.runs} == {
        "measure-1": "ok",
        "measure-2": "crashed",
        "aim": "ok",
        "fire-control": "ok",
    }
    measure = json.loads((folder / "measure.json").read_text())
    assert measure["jump_apex"]["value"] == 49.75
    assert any(error.startswith("measure-2: crashed") for error in result.errors)


def test_a_run_without_its_last_line_times_out(tmp_path: Path) -> None:
    acts, _ = _setup(tmp_path, {**RUNS, "aim": "hang"}, run_seconds=3.0)
    result = _check(acts)
    assert result.status == "runs_failed"
    assert {run.name: run.status for run in result.runs}["aim"] == "timeout"
    # The aim lane's second run still plays.
    assert {run.name: run.status for run in result.runs}["fire-control"] == "ok"


@pytest.mark.parametrize("weapons", [{}, {"weapon_m4a1": "pistol"}])
def test_a_weapon_table_the_check_cannot_plan_is_not_retried(tmp_path: Path, weapons: dict[str, str]) -> None:
    acts, _ = _setup(tmp_path, RUNS)
    request = EngineCheckInput(build_id=BUILD, map_name=MAP, weapons=weapons)
    with pytest.raises(Exception, match="weapon") as caught:
        asyncio.run(ActivityEnvironment().run(acts.engine_check, request))
    assert getattr(caught.value, "non_retryable", False)
