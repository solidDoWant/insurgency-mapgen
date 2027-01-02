"""The real build activities against stand-in tools this project writes; no game runs.

The stand-ins are small Python scripts placed where the worker looks for
``compile-map`` and ``srcds_linux``. They print what the real tools print at the
points the activities read.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import os
import stat
import sys
import textwrap
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
from srctools.vpk import VPK
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from mapgen.build import activities as act
from mapgen.build import gateway
from mapgen.build import playtest as pt
from mapgen.build import theater as th
from mapgen.build.activities import BuildActivities, WorkerPaths, _process_peak_mib, map_result
from mapgen.build.brain import recording_name
from mapgen.build.compile_log import read_compile_log
from mapgen.build.models import (
    BuildSummary,
    CompileInput,
    CompileResult,
    PlaytestInput,
    PlaytestResult,
    PuppetAim,
    PushCandidate,
    SlotLoadout,
    SummaryInput,
    TheaterRecord,
)
from mapgen.build.puppet_loadout import LOADOUT_FILE
from mapgen.sim.map import SimDoor
from tests.sim.test_scripted import two_route_map

MAP = "mg_first_coop"
BUILD = "build-01TESTBUILD"
RECIPE = [
    "log on",
    "sv_logecho 1",
    "mp_roundtime 60",
    "mp_checkpoint_counterattack_disable 1",
    "ins_bot_count_checkpoint 6",
    "mp_coop_ai_teammates 1",
    "mp_coop_ai_teammate_count 0",
    "ins_bot_add_t2 6",
    "ins_bot_add 6",
    "mp_waitingforplayers_cancel 1",
    "mp_restartround 1",
]
STAMP = "L 12/01/2026 - 10:00:00: "
STAMP_EPOCH = datetime.datetime(2026, 12, 1, 10, 0, 0).timestamp()


def joined(name: str, slot: int, team: str) -> str:
    return f'{STAMP}"{name}<{slot}><BOT><#Team_Unassigned>" joined team "#Team_{team}"'


def entered(slot: int) -> str:
    return f'{STAMP}"<{slot}><BOT><>" entered the game'


KILL = (
    f'{STAMP}"BOT A<2><BOT><#Team_Security>" killed "BOT B<9><BOT><#Team_Insurgent>"'
    ' with "weapon_m4a1" at (16.0, 32.0, 0.0)'
)
STUCK = f'{STAMP}"BOT C<3><BOT><#Team_Security>" stuck (position "1.0 2.0 3.0") (duration "4.5")'


def bot_lines(security: int, insurgent: int) -> list[str]:
    lines = []
    for i in range(security):
        lines += [entered(2 + i), joined(f"BOT S{i}", 2 + i, "Security")]
    for i in range(insurgent):
        lines += [entered(20 + i), joined(f"BOT I{i}", 20 + i, "Insurgent")]
    return lines


def write_tool(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(body), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# The real wineboot leaves only the directories; wineserver writes the registry when it shuts down.
FAKE_WINEBOOT = """
    import os, pathlib
    prefix = pathlib.Path(os.environ["WINEPREFIX"])
    (prefix / "drive_c").mkdir(parents=True, exist_ok=True)
    pathlib.Path(os.environ["WINE_ENV_LOG"]).write_text(os.environ.get("PATH", "") + "\\n")
"""

FAKE_WINESERVER = """
    import os, pathlib, sys
    assert sys.argv[1:] == ["-w"]
    pathlib.Path(os.environ["WINEPREFIX"], "system.reg").write_text("")
    with open(os.environ["WINE_ENV_LOG"], "a") as log:
        log.write(os.environ.get("PATH", "") + "\\n")
"""


def paths(tmp_path: Path, seconds_per_minute: float = 0.05, **kw: Any) -> WorkerPaths:
    wineboot = write_tool(tmp_path / "bin" / "wineboot", FAKE_WINEBOOT)
    wineserver = write_tool(tmp_path / "bin" / "wineserver", FAKE_WINESERVER)
    os.environ["WINE_ENV_LOG"] = str(tmp_path / "wine-env.log")
    defaults = WorkerPaths(
        wineboot=str(wineboot),
        wineserver=str(wineserver),
        wine_prefix=tmp_path / "wine" / "prefix",
        artifacts_root=tmp_path / "artifacts",
        server_root=tmp_path / "server",
        client_root=tmp_path / "client",
        seconds_per_minute=seconds_per_minute,
        x11_socket_dir=tmp_path / "x11",
        display_wait_seconds=5.0,
    )
    return replace(defaults, **kw)


def run(fn: Any, arg: Any) -> Any:
    return asyncio.run(ActivityEnvironment().run(fn, arg))


# --- compile ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("log", "code", "bsp", "status"),
    [
        ("vbsp ok\nvvis ok\n", 0, True, "ok"),
        ("**** leaked ****\n", 1, False, "leak"),
        ("Error: too many planes\n", 1, False, "compile_error"),
        ("Error loading material\n", 0, True, "compile_error"),
        ("ERROR? no: MAX_MAP_BRUSHES limit exceeded\n", 0, True, "compile_error"),
        ("all fine\n", 2, True, "compile_error"),
        ("all fine\n", 0, False, "compile_error"),
    ],
)
def test_compile_log_reads_leaks_errors_exit_codes_and_missing_output(
    log: str, code: int, bsp: bool, status: str
) -> None:
    got, errors = read_compile_log(log, code, bsp)
    assert got == status
    assert bool(errors) == (status != "ok")


def test_leak_is_reported_as_a_leak_with_its_line() -> None:
    status, errors = read_compile_log("vbsp\n**** leaked ****\nError: x\n", 1, False)
    assert status == "leak"
    assert errors == ["**** leaked ****"]


COMPILE_OK = """
    import sys, pathlib
    vmf, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    print("== vbsp")
    (out / (vmf.stem + ".bsp")).write_bytes(b"VBSP")
    (out / (vmf.stem + ".prt")).write_bytes(b"prt")
"""
COMPILE_LEAK = """
    import sys, pathlib
    vmf, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    print("**** leaked ****")
    (out / (vmf.stem + ".lin")).write_text("0 0 0")
    sys.exit(1)
"""


def compile_setup(tmp_path: Path, body: str) -> BuildActivities:
    tool = write_tool(tmp_path / "bin" / "compile-map", body)
    folder = tmp_path / "artifacts" / BUILD
    folder.mkdir(parents=True)
    (folder / f"{MAP}.vmf").write_text("versioninfo {}\n")
    return BuildActivities(paths(tmp_path, compile_map=str(tool)))


def test_compile_writes_the_bsp_and_compile_log_into_the_build_folder(tmp_path: Path) -> None:
    acts = compile_setup(tmp_path, COMPILE_OK)
    result = run(acts.compile, CompileInput(build_id=BUILD, map_name=MAP))
    assert result.status == "ok"
    assert result.files == ["compile.log", f"{MAP}.bsp"]
    folder = tmp_path / "artifacts" / BUILD
    assert "== vbsp" in (folder / "compile.log").read_text()


def test_compile_leak_raises_a_non_retryable_error_carrying_the_result(tmp_path: Path) -> None:
    acts = compile_setup(tmp_path, COMPILE_LEAK)
    with pytest.raises(ApplicationError) as caught:
        run(acts.compile, CompileInput(build_id=BUILD, map_name=MAP))
    err = caught.value
    assert err.non_retryable
    assert err.type == "leak"
    assert err.details[0]["status"] == "leak"
    assert err.details[0]["files"] == ["compile.log", f"{MAP}.lin"]


def test_compile_tool_that_cannot_start_raises_a_retryable_error(tmp_path: Path) -> None:
    acts = compile_setup(tmp_path, COMPILE_OK)
    acts = BuildActivities(replace(acts.paths, compile_map=str(tmp_path / "missing")))
    with pytest.raises(ApplicationError) as caught:
        run(acts.compile, CompileInput(build_id=BUILD, map_name=MAP))
    assert not caught.value.non_retryable


# --- the round on srcds_linux ----------------------------------------------

# The round clock moves only when the fake server prints a tick line: one tick is this many seconds.
TICK_SECONDS = 0.5
TICK_LINE = "fake-server clock tick"
# Ticks that cover the longest fake round: three stages of one minute plus the one-minute cutoff margin, at
# 1 s per minute; and ticks that pass the no-bots limit (1.5 s).
TICKS_PER_ROUND_END = 8
TICKS_PAST_NO_BOTS_LIMIT = 3

SERVER = """
    import sys, json, pathlib, select, time
    plan = json.loads(pathlib.Path("plan.json").read_text())
    TICK_LINE = "__TICK_LINE__"
    TICKS = __TICKS__
    port = sys.argv[sys.argv.index("-port") + 1]
    if plan.get("starts_log"):
        with pathlib.Path(plan["starts_log"]).open("a") as f:
            f.write(f"start {port}\\n")
    for line in plan["before"]:
        print(line, flush=True)
    if plan.get("exit_before_ready") is not None:
        sys.exit(plan["exit_before_ready"])
    # A command written before the ready line is a fault the test sees in early.txt.
    time.sleep(plan.get("ready_pause", 0.1))
    if select.select([sys.stdin], [], [], 0)[0]:
        pathlib.Path("early.txt").write_text("x")
    print("Setting breakpad minidump AppID = 222880", flush=True)
    chatter_left = [plan.get("chatter", 0)]
    def chatter():
        while chatter_left[0]:
            time.sleep(plan["chatter_gap"])
            print(f"start-up noise {chatter_left[0]}", flush=True)
            chatter_left[0] -= 1
    def ticks(count=TICKS):
        for _ in range(count):
            print(TICK_LINE, flush=True)
    import threading
    threading.Thread(target=chatter, daemon=True).start()
    got = pathlib.Path("stdin.txt")
    restarts = 0
    for command in sys.stdin:
        with got.open("a") as f:
            f.write(command)
        with pathlib.Path("chatter-left-at-command.txt").open("a") as f:
            f.write(f"{chatter_left[0]}\\n")
        command = command.strip()
        if command == "mp_restartround 1":
            restarts += 1
        if command not in plan.get("reply_after_count", {}):
            time.sleep(plan.get("reply_delay", {}).get(command, 0))
        # Lines the server prints once, the first time it gets the command.
        held = plan.get("responses", {}).pop(command, [])
        gate = plan.get("reply_after_count", {}).get(command)
        if gate is not None:
            # The reply waits until the worker has sent the command this many times, so it cannot
            # come before that send, however fast or slow the machine is.
            def late_reply(command=command, held=held, gate=gate):
                while sum(x.strip() == command for x in got.read_text().splitlines()) < gate:
                    time.sleep(0.005)
                # A pause after the last send puts the reply past that attempt's read window on an idle machine;
                # on a busy one it lands inside the window, and the attempt it belongs to is the same.
                time.sleep(plan.get("reply_delay", {}).get(command, 0))
                for line in held:
                    print(line, flush=True)
            threading.Thread(target=late_reply, daemon=True).start()
            held = []
        for line in held:
            print(line, flush=True)
        # Lines the server prints for the next occurrence of the command, one list per occurrence.
        queued = plan.get("sequence", {}).get(command)
        for line in queued.pop(0) if queued else []:
            print(line, flush=True)
        if command == "mp_restartround 1" and restarts >= plan.get("restarts_needed", 1):
            # The log file exists before the first console line, so the worker sees the bots
            # without having read a tick line, and the round clock starts at the same tick every run.
            if plan.get("log_file"):
                logs = pathlib.Path("insurgency/logs")
                logs.mkdir(parents=True, exist_ok=True)
                (logs / "L1201000.log").write_text("".join(x + "\\n" for x in plan["log_file"]))
            for name, content in plan.get("more_log_files", {}).items():
                logs = pathlib.Path("insurgency/logs")
                logs.mkdir(parents=True, exist_ok=True)
                (logs / name).write_text("".join(x + "\\n" for x in content))
            if not plan.get("never_running"):
                print("Gamerules: entering state 'GR_STATE_RND_RUNNING'", flush=True)
            if plan.get("starts_log"):
                print(f"L 12/01/2026 - 10:00:00: mark {port}", flush=True)
            later = plan.get("round_after_restart", [])
            for line in later[restarts - 2] if restarts >= 2 and len(later) >= restarts - 1 else plan["round"]:
                print(line, flush=True)
            if plan.get("condebug"):
                pathlib.Path("insurgency/console.log").write_text("condebug copy\\n")
            if plan.get("crash_in_round"):
                sys.exit(139)
            ticks(plan.get("ticks", TICKS))
        elif command == "mp_restartround 1":
            ticks(plan.get("ticks_before_round", 0))
        # Tells the test every reply to this command is in the pipe.
        with pathlib.Path("answered.txt").open("a") as f:
            f.write("x\\n")
        if command == "quit":
            break
"""

# How long the fake server waits before its ready line, to see a command written too early.
READY_PAUSE = 0.1

TIMING = pt.RoundTiming(
    quiet_seconds=0.3,
    quiet_limit_seconds=5.0,
    line_gap_seconds=0.0,
    join_check_seconds=0.4,
    max_resends=2,
    no_bots_seconds=1.5,
    poll_seconds=0.05,
    cheats_wait_seconds=0.15,
    reply_seconds=0.02,
    reply_wait_seconds=0.1,
    spawn_protection_seconds=0.1,
    cache_interval_seconds=0.05,
    candidate_seconds=0.3,
)


def server_setup(
    tmp_path: Path, plan: dict[str, Any], *, replies_before_next_command: bool = False
) -> tuple[BuildActivities, Path]:
    """The worker with the fake server.

    With ``replies_before_next_command``, the worker's pause after each command lasts until the server has
    printed every reply to it, so the next step cannot overtake the reply on a busy machine.
    """
    root = tmp_path / "server"
    write_tool(
        root / "srcds_linux",
        SERVER.replace("__TICK_LINE__", TICK_LINE).replace("__TICKS__", str(TICKS_PER_ROUND_END)),
    )
    (root / "plan.json").write_text(json.dumps({"before": [], "ready_pause": READY_PAUSE, **plan}))
    folder = tmp_path / "artifacts" / BUILD
    folder.mkdir(parents=True)

    # The worker's clock counts the tick lines the fake server has printed, so a round, the join
    # check and the no-bots limit end on the server's events and not on how fast the machine is.
    def clock() -> float:
        # Each round task counts the ticks of its own console, so a round that starts after another
        # finished still sees its own clock start at zero.
        task = asyncio.current_task()
        name = task.get_name() if task is not None else ""
        number = int(name.removeprefix("round-")) if name.startswith("round-") else 1
        try:
            lines = (folder / pt.round_file(pt.ROUND_CONSOLE, number)).read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return 1000.0
        return 1000.0 + TICK_SECONDS * sum(ln == TICK_LINE for ln in lines)

    # The stand-in's log lines are stamped at STAMP_EPOCH, so the wall clock starts there.
    def wall_clock() -> float:
        return STAMP_EPOCH + clock() - 1000.0

    sent_count = 0

    async def sleep(seconds: float) -> None:
        nonlocal sent_count
        if seconds != TIMING.line_gap_seconds:
            await asyncio.sleep(seconds)
            return
        sent_count += 1
        answered = root / "answered.txt"
        # The bound only ends a server that never answers; the wait itself is for the server's answer.
        for _ in range(60_000):
            if answered.is_file() and len(answered.read_text().splitlines()) >= sent_count:
                return
            await asyncio.sleep(0.001)
        raise AssertionError(f"the fake server did not answer command {sent_count}")

    acts = BuildActivities(
        paths(tmp_path, seconds_per_minute=1.0),
        clock=clock,
        wall_clock=wall_clock,
        round_timing=TIMING,
        sleep=sleep if replies_before_next_command else asyncio.sleep,
    )
    return acts, folder


def request(rounds: int = 1) -> PlaytestInput:
    return PlaytestInput(build_id=BUILD, map_name=MAP, rounds=rounds, round_minutes=1, bots_per_team=6)


def play(acts: BuildActivities, folder: Path, req: PlaytestInput) -> PlaytestResult:
    result = PlaytestResult(status="ok")

    async def go() -> None:
        await ActivityEnvironment().run(acts.play_rounds, req, folder, result)

    asyncio.run(go())
    return result


def test_round_recipe_is_the_linux_server_recipe() -> None:
    assert pt.round_recipe(6, round_minutes=1) == RECIPE


def test_recipe_is_sent_once_after_setting_breakpad_and_the_round_is_logged(tmp_path: Path) -> None:
    round_lines = [*bot_lines(6, 6), KILL, STUCK, "console noise"]
    acts, folder = server_setup(tmp_path, {"before": ["Loading map"], "round": round_lines})
    result = play(acts, folder, request())
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert sent == [*RECIPE, "log off", "quit"]
    assert not (tmp_path / "server" / "early.txt").exists()
    assert result.status == "ok"
    assert len(result.rounds) == 1
    r = result.rounds[0]
    assert (r.kills, r.stuck_events, r.bots, r.end_reason) == (1, 1, 12, "time")
    log = (folder / "server.log").read_text().splitlines()
    assert "console noise" not in log
    assert KILL in log
    assert result.files == [pt.ROUND_CONSOLE, "server.log", pt.ROUND_TELEMETRY[0]]


def test_without_a_timescale_no_host_timescale_is_sent_and_wall_time_is_game_time(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    result = play(acts, folder, request())
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert not any("host_timescale" in c or "sv_cheats" in c for c in sent)
    r = result.rounds[0]
    assert (r.timescale, r.wall_minutes) == (1, r.minutes)
    assert (r.frame_time_min_ms, r.frame_time_avg_ms, r.frame_time_max_ms) == (None, None, None)


def test_timescale_is_sent_after_the_recipe_and_the_round_ends_in_a_fraction_of_the_wall_time(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    req = PlaytestInput(build_id=BUILD, map_name=MAP, rounds=1, round_minutes=4, bots_per_team=6, timescale=4)
    result = play(acts, folder, req)
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    recipe = [("mp_roundtime 240" if c == "mp_roundtime 60" else c) for c in RECIPE]
    assert sent == [*recipe, "sv_cheats 1", "host_timescale 4", "log off", "quit"]
    console = (folder / pt.ROUND_CONSOLE).read_text()
    assert f"{pt.SENT_MARKER} host_timescale 4" in console
    r = result.rounds[0]
    assert r.timescale == 4
    assert r.minutes == pytest.approx(4 * r.wall_minutes, rel=0.01)
    assert 1.1 < r.wall_minutes < 1.6  # the limit plus the cutoff margin (5 game minutes), plus the last poll


def test_every_console_line_is_kept_in_the_console_file(tmp_path: Path) -> None:
    round_lines = [*bot_lines(6, 6), "console noise", "Unknown command: foo"]
    acts, folder = server_setup(tmp_path, {"before": ["Loading map"], "round": round_lines})
    result = play(acts, folder, request())
    kept = (folder / pt.ROUND_CONSOLE).read_text().splitlines()
    kept = [
        ln
        for ln in kept
        if f" {pt.SENT_MARKER} " not in ln and ln != TICK_LINE and not ln.startswith("# server command: ")
    ]
    assert kept == [
        "Loading map",
        "Setting breakpad minidump AppID = 222880",
        f"Gamerules: entering state '{pt.RUNNING_LINE}'",
        *round_lines,
    ]
    assert pt.ROUND_CONSOLE in result.files


def test_bots_are_counted_from_the_logs_folder_when_the_console_has_no_log_lines(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": ["console noise"], "log_file": [*bot_lines(6, 6), KILL]})
    result = play(acts, folder, request())
    assert result.status == "ok"
    assert (result.rounds[0].kills, result.rounds[0].bots) == (1, 12)
    assert KILL in (folder / "server.log").read_text().splitlines()
    assert KILL in (folder / pt.ROUND_LOGS).read_text().splitlines()
    assert pt.ROUND_LOGS in result.files


def test_kills_and_stuck_lines_only_in_the_log_file_are_counted_when_the_console_echoes_joins(tmp_path: Path) -> None:
    on_file = [*bot_lines(6, 6), *[KILL.replace("weapon_m4a1", f"w{i}") for i in range(5)], *[STUCK] * 4]
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6), "log_file": on_file})
    result = play(acts, folder, request())
    assert result.status == "ok"
    r = result.rounds[0]
    assert (r.kills, r.stuck_events, r.bots) == (5, 4, 12)


def test_a_line_in_both_the_console_and_the_log_file_counts_once(tmp_path: Path) -> None:
    both = [*bot_lines(6, 6), KILL, STUCK]
    acts, folder = server_setup(tmp_path, {"round": both, "log_file": both})
    result = play(acts, folder, request())
    assert (result.rounds[0].kills, result.rounds[0].stuck_events) == (1, 1)


def test_a_server_where_no_bot_joins_fails_as_a_bot_round_with_the_console_tail(tmp_path: Path) -> None:
    acts, folder = server_setup(
        tmp_path, {"round": ["console noise"], "restarts_needed": 99, "ticks_before_round": TICKS_PAST_NO_BOTS_LIMIT}
    )
    result = play(acts, folder, request())
    assert result.status == "bot_round_failed"
    assert result.rounds == []
    assert "bot joined" in result.errors[0]
    assert "Setting breakpad" in result.errors[0]


def test_a_round_where_bots_join_but_never_reach_running_fails_as_a_bot_round(tmp_path: Path) -> None:
    acts, folder = server_setup(
        tmp_path, {"round": bot_lines(6, 6), "never_running": True, "ticks": TICKS_PAST_NO_BOTS_LIMIT}
    )
    result = play(acts, folder, request())
    assert result.status == "bot_round_failed"
    assert result.rounds == []
    assert "round never started" in result.errors[0]
    assert "fake-server clock tick" in result.errors[0]


def test_a_round_that_reaches_running_plays_normally(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    result = play(acts, folder, request())
    assert result.status == "ok"
    assert len(result.rounds) == 1


def test_the_recipe_waits_for_a_quiet_console_and_goes_one_line_per_write(tmp_path: Path) -> None:
    # The quiet wait is 100 times the chatter gap, so a loaded machine that delays the fake server's
    # chatter thread by many gaps still does not look quiet.
    plan = {"round": bot_lines(6, 6), "chatter": 15, "chatter_gap": 0.01}
    acts, folder = server_setup(tmp_path, plan)
    acts.round_timing = replace(TIMING, quiet_seconds=1.0)
    result = play(acts, folder, request())
    assert result.status == "ok"
    left = [int(x) for x in (tmp_path / "server" / "chatter-left-at-command.txt").read_text().split()]
    # No command arrives while the server still prints start-up noise.
    assert left == [0] * len(left)
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert sent[: len(RECIPE)] == RECIPE


def test_every_sent_command_is_logged_with_a_timestamp_in_the_console_file(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    play(acts, folder, request())
    marked = [ln for ln in (folder / pt.ROUND_CONSOLE).read_text().splitlines() if f" {pt.SENT_MARKER} " in ln]
    assert [ln.split(f" {pt.SENT_MARKER} ")[1] for ln in marked] == [*RECIPE, "log off", "quit"]
    for ln in marked:
        datetime.datetime.fromisoformat(ln.split(" ")[0])


def test_stats_is_sent_once_each_interval_during_a_round_and_the_recipe_is_unchanged(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    # The round lasts 2 s (the limit plus the cutoff margin): a 1.5 s interval sends stats once.
    acts.round_timing = replace(TIMING, stats_seconds=1.5)
    result = play(acts, folder, request())
    assert result.status == "ok"
    marked = [ln for ln in (folder / pt.ROUND_CONSOLE).read_text().splitlines() if f" {pt.SENT_MARKER} " in ln]
    sent = [ln.split(f" {pt.SENT_MARKER} ")[1] for ln in marked]
    assert sent == [*RECIPE, "stats", "log off", "quit"]


def test_the_round_start_is_resent_until_the_server_leaves_pregame(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6), "restarts_needed": 2, "ticks_before_round": 1})
    result = play(acts, folder, request())
    assert result.status == "ok"
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert sent == [*RECIPE, *pt.RESEND_COMMANDS, "log off", "quit"]


def test_the_x64_console_is_moved_aside_and_the_condebug_copy_is_kept(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6), "condebug": True})
    x64 = tmp_path / "server" / "insurgency" / "console.log"
    x64.parent.mkdir(parents=True)
    x64.write_text("x64 console\n")
    result = play(acts, folder, request())
    assert (tmp_path / "server" / "insurgency" / pt.CLONE_X64_CONSOLE).read_text() == "x64 console\n"
    assert (folder / pt.ROUND_CONDEBUG).read_text() == "condebug copy\n"
    assert pt.ROUND_CONDEBUG in result.files


def test_the_round_server_is_started_with_condebug() -> None:
    assert "-condebug" in pt.round_server_command(MAP)


def test_three_rounds_run_at_the_same_time_on_consecutive_ports_with_their_own_files(tmp_path: Path) -> None:
    starts = tmp_path / "starts.txt"
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), KILL], "starts_log": str(starts)})
    result = play(acts, folder, request(rounds=3))
    assert sorted(starts.read_text().split("\n")[:-1]) == ["start 27015", "start 27016", "start 27017"]
    assert len(result.rounds) == 3
    for number, port in ((1, 27015), (2, 27016), (3, 27017)):
        log = (folder / pt.round_file("server.log", number)).read_text()
        marks = {ln.split(": ", 1)[1] for ln in log.splitlines() if ": mark " in ln}
        assert marks == {f"mark {port}"}
    assert (folder / "console-linux-2.log").is_file()
    assert (folder / "console-linux-3.log").is_file()
    assert not (tmp_path / "server" / pt.ROUND_CLONE_DIR).exists()


def test_a_one_round_build_runs_one_server_on_the_first_port(tmp_path: Path) -> None:
    starts = tmp_path / "starts.txt"
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), KILL], "starts_log": str(starts)})
    result = play(acts, folder, request(rounds=1))
    assert starts.read_text() == "start 27015\n"
    assert len(result.rounds) == 1
    assert (folder / "server.log").is_file()
    assert not (folder / "server-2.log").exists()


def test_the_round_servers_are_started_on_ports_counted_from_the_first() -> None:
    ports = [pt.round_server_command(MAP, port=pt.round_port(n)) for n in (1, 2, 3)]
    assert [c[c.index("-port") + 1] for c in ports] == ["27015", "27016", "27017"]


def test_a_further_round_gets_its_own_console_and_logs_but_shares_the_binary(tmp_path: Path) -> None:
    root = tmp_path / "server"
    (root / "insurgency" / "logs").mkdir(parents=True)
    (root / "insurgency" / "logs" / "old.log").write_text("x")
    (root / "insurgency" / "console.log").write_text("x")
    (root / "insurgency" / "maps").mkdir()
    (root / "insurgency" / "maps" / "m.bsp").write_text("bsp")
    (root / "srcds_linux").write_text("bin")
    clone = pt.clone_for_round(root, 2)
    assert pt.clone_for_round(root, 1) == root
    assert (clone / "srcds_linux").read_text() == "bin"
    assert (clone / "insurgency" / "maps" / "m.bsp").read_text() == "bsp"
    assert list((clone / "insurgency" / "logs").iterdir()) == []
    assert not (clone / "insurgency" / "console.log").exists()
    assert not (clone / pt.ROUND_CLONE_DIR).exists()


def test_server_exit_before_breakpad_is_a_map_load_crash(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"exit_before_ready": 139})
    result = play(acts, folder, request())
    assert result.status == "map_load_crashed"
    assert result.rounds == []


def test_server_exit_mid_round_is_a_retryable_infrastructure_error(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6), "crash_in_round": True})
    with pytest.raises(ApplicationError) as caught:
        play(acts, folder, request())
    assert not caught.value.non_retryable


def test_round_with_no_insurgent_bot_fails_as_a_bot_round(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 0), "ticks": TICKS_PAST_NO_BOTS_LIMIT})
    result = play(acts, folder, request())
    assert result.status == "bot_round_failed"
    assert any("insurgent" in e for e in result.errors)


def test_a_server_where_only_insurgent_bots_join_fails_naming_security(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(0, 6), "ticks": TICKS_PAST_NO_BOTS_LIMIT})
    result = play(acts, folder, request())
    assert result.status == "bot_round_failed"
    assert result.rounds == []
    assert "no security bot joined within" in result.errors[0]


def test_the_round_result_counts_bots_for_each_team(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 4)})
    result = play(acts, folder, request())
    assert result.status == "ok"
    assert (result.rounds[0].security_bots, result.rounds[0].insurgent_bots) == (6, 4)


def test_security_bots_are_added_after_insurgents_and_before_the_round_restart() -> None:
    recipe = pt.round_recipe(6)
    assert recipe.index("ins_bot_add 6") == recipe.index("ins_bot_add_t2 6") + 1
    assert recipe.index("ins_bot_add 6") < recipe.index("mp_waitingforplayers_cancel 1")


def test_bots_are_counted_from_entered_and_joined_team_lines() -> None:
    lines = [*bot_lines(6, 4), joined("BOT S0", 2, "Insurgent"), f'{STAMP}"Player<5><STEAM_1><>" entered the game']
    counts = pt.count_bots(lines)
    assert counts.entered == 10
    assert counts.teams == {"security": 5, "insurgent": 5}
    assert counts.missing_team() is None
    assert pt.count_bots(bot_lines(1, 0)).missing_team() == "insurgent"


WIN = f'{STAMP}Team "#Team_Insurgent" triggered "Round_Win"'


@pytest.mark.parametrize(
    ("seconds", "line", "stages", "reason"),
    [
        (299, WIN, 1, None),
        (300, WIN, 1, "round_win"),
        (960, WIN, 2, "round_win"),
        (959, None, 1, None),
        (960, None, 1, "time"),
        (1859, None, 2, None),
        (1860, None, 2, "time"),
    ],
)
def test_a_win_is_never_a_time_end_and_the_cutoff_is_above_the_longest_round(
    seconds: int, line: str | None, stages: int, reason: str | None
) -> None:
    assert pt.round_over(seconds, 15, line, stages) == reason


# --- nav generation and the clone ------------------------------------------


def test_nav_server_is_the_x64_server_in_gui_mode_with_rcon(tmp_path: Path) -> None:
    command = pt.nav_server_command(tmp_path, MAP, "pw")
    assert command[:2] == ["wine", str(tmp_path / "srcds_x64.exe")]
    assert "-console" not in command
    assert "-usercon" in command
    assert command[-2:] == ["+map", f"{MAP} checkpoint"]
    assert "-condebug" in command
    i = command.index("+sv_hibernate_when_empty")
    assert command[i + 1] == "0"
    assert pt.xvfb_command() == ["Xvfb", ":99", "-screen", "0", "1024x768x24"]
    assert pt.NAV_COMMANDS == ("sv_cheats 1", "nav_area_max_size 3", "nav_generate")


def test_round_server_is_srcds_linux_with_its_libraries(tmp_path: Path) -> None:
    command = pt.round_server_command(MAP)
    assert "./srcds_linux" in command
    assert "-console" in command
    assert command[-2:] == ["+map", f"{MAP} checkpoint"]
    assert pt.round_server_env(tmp_path)["LD_LIBRARY_PATH"] == f"{tmp_path}/bin:{tmp_path}"


def test_clone_is_cleaned_of_an_earlier_attempt_and_gets_the_bsp_and_map_script(tmp_path: Path) -> None:
    maps = pt.maps_dir(tmp_path)
    maps.mkdir(parents=True)
    for name in (f"{MAP}.nav", "mg_first.nav", f"{MAP}.txt", "ministry_coop.nav", "ministry_coop.txt"):
        (maps / name).write_bytes(b"old")
    bsp = tmp_path / "in.bsp"
    bsp.write_bytes(b"VBSP")
    script = tmp_path / "in.txt"
    script.write_bytes(b"new script")
    pt.prepare_clone(tmp_path, MAP, bsp, script)
    assert sorted(p.name for p in maps.iterdir()) == sorted(
        [f"{MAP}.bsp", f"{MAP}.txt", "ministry_coop.nav", "ministry_coop.txt"]
    )
    assert (maps / f"{MAP}.txt").read_bytes() == b"new script"
    with pytest.raises(ValueError, match="not a generated map name"):
        pt.prepare_clone(tmp_path, "ministry_coop", bsp, script)


def test_a_retry_removes_the_map_script_an_earlier_attempt_left(tmp_path: Path) -> None:
    maps = pt.maps_dir(tmp_path)
    maps.mkdir(parents=True)
    bsp = tmp_path / "in.bsp"
    bsp.write_bytes(b"VBSP")
    missing = tmp_path / "missing.txt"
    (maps / f"{MAP}.txt").write_bytes(b"from an earlier attempt")
    with pytest.raises(FileNotFoundError):
        pt.prepare_clone(tmp_path, MAP, bsp, missing)
    assert not (maps / f"{MAP}.txt").exists()


def test_playtest_without_a_map_script_in_the_build_is_infrastructure(tmp_path: Path) -> None:
    folder = tmp_path / "artifacts" / BUILD
    folder.mkdir(parents=True)
    (folder / f"{MAP}.bsp").write_bytes(b"VBSP")
    maps = pt.maps_dir(tmp_path / "server")
    maps.mkdir(parents=True)
    # A script already in the clone is not the build's own and must not be used.
    (maps / f"{MAP}.txt").write_bytes(b"left in the clone")
    acts = BuildActivities(paths(tmp_path))
    with pytest.raises(ApplicationError) as caught:
        run(acts.playtest, request())
    assert caught.value.type == "infrastructure"
    assert not caught.value.non_retryable
    assert f"{MAP}.txt" in str(caught.value)


# --- waiting for the map on the x64 server ----------------------------------

# Stands in for Wine: writes a console log as the x64 server would with -condebug, then idles.
FAKE_WINE = """
    import os, pathlib, sys, time
    assert (pathlib.Path(os.environ["WINEPREFIX"]) / "system.reg").is_file(), "no Wine prefix"
    assert "-condebug" in sys.argv
    log = pathlib.Path("insurgency/console.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    tmp = log.with_suffix(".tmp")
    tmp.write_text("".join(f"console line {i}\\n" for i in range(80)))
    tmp.replace(log)
    time.sleep(60)
"""
FAKE_XVFB = """
    import pathlib, time
    time.sleep(0.3)
    sock = pathlib.Path(__import__("sys").argv[0]).parents[1] / "x11" / "X99"
    sock.parent.mkdir(parents=True, exist_ok=True)
    sock.write_text("")
    time.sleep(60)
"""
DISPLAY_CHECKING_WINE = """
    import pathlib, sys, time
    sock = pathlib.Path(sys.argv[0]).parents[1] / "x11" / "X99"
    log = pathlib.Path("insurgency/console.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    # Appear whole: the fake RCON appends to the log as soon as the file exists.
    tmp = log.with_suffix(".tmp")
    tmp.write_text("display ready\\n" if sock.exists() else "no display\\n")
    tmp.replace(log)
    time.sleep(60)
"""
IDLE = """
    import time
    time.sleep(60)
"""


class FakeClock:
    """A clock that moves only when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


class FakeRcon:
    """Answers ``status`` without a map line; logs the map as loaded after ``loads_after`` polls."""

    def __init__(self, server_root: Path, loads_after: int | None) -> None:
        self.server_root = server_root
        self.loads_after = loads_after
        self.sent: list[str] = []

    async def __call__(self, command: str, **_: Any) -> str:
        # The fake server answers once it has written its console, as the real one logs before RCON is up.
        for _attempt in range(1000):
            if pt.console_log(self.server_root).is_file():
                break
            await asyncio.sleep(0.01)
        self.sent.append(command)
        if command == "status":
            polls = self.sent.count("status")
            if self.loads_after is not None and polls == self.loads_after + 1:
                with pt.console_log(self.server_root).open("a") as log:
                    log.write(f"Host_NewGame on map {MAP}\nFailed finding CP area for 0!\n")
                    log.write("Gamerules: entering state 'GR_STATE_PREGAME'\n")
            return "hostname: test\nversion : 2.4.2.4\nplayers : 0 humans (hibernating)\n"
        if command == "nav_generate":
            (pt.maps_dir(self.server_root) / f"{MAP}.nav").write_bytes(b"\xce\xfa\xed\xfe")
        return ""


def nav_setup(tmp_path: Path, loads_after: int | None) -> tuple[BuildActivities, Path, FakeRcon, FakeClock]:
    root = tmp_path / "server"
    pt.maps_dir(root).mkdir(parents=True)
    wine = write_tool(tmp_path / "bin" / "wine", FAKE_WINE)
    xvfb = write_tool(tmp_path / "bin" / "Xvfb", FAKE_XVFB)
    folder = tmp_path / "artifacts" / BUILD
    folder.mkdir(parents=True)
    clock = FakeClock()
    fake = FakeRcon(root, loads_after)
    acts = BuildActivities(
        paths(tmp_path, wine=str(wine), xvfb=str(xvfb)), clock=clock, sleep=clock.sleep, rcon_call=fake
    )
    return acts, folder, fake, clock


def generate(acts: BuildActivities, folder: Path, result: PlaytestResult) -> Path | None:
    async def go() -> Path | None:
        nav: Path | None = await ActivityEnvironment().run(acts.generate_nav, MAP, folder, result)
        return nav

    return asyncio.run(go())


def test_nav_generate_is_sent_only_once_the_map_is_loaded(tmp_path: Path) -> None:
    acts, folder, fake, _ = nav_setup(tmp_path, loads_after=3)
    result = PlaytestResult(status="ok")
    nav = generate(acts, folder, result)
    assert nav == pt.maps_dir(tmp_path / "server") / f"{MAP}.nav"
    assert result.status == "ok"
    assert fake.sent == ["status"] * 4 + list(pt.NAV_COMMANDS)
    assert "console line 79" in (folder / "server-x64.log").read_text().splitlines()
    assert result.files == [pt.XVFB_OUTPUT_LOG, pt.NAV_SERVER_OUTPUT_LOG, "server-x64.log"]


def test_the_nav_step_creates_the_wine_prefix_when_no_compile_ran_first(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=0)
    assert not acts.paths.wine_prefix.exists()
    assert generate(acts, folder, PlaytestResult(status="ok")) is not None
    assert (acts.paths.wine_prefix / "system.reg").is_file()


def test_the_wine_calls_that_create_the_prefix_keep_path(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=0)
    generate(acts, folder, PlaytestResult(status="ok"))
    lines = (tmp_path / "wine-env.log").read_text().splitlines()
    assert lines == [os.environ["PATH"]] * 2


def test_an_existing_wine_prefix_is_not_created_again(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=0)
    prefix = acts.paths.wine_prefix
    prefix.mkdir(parents=True)
    (prefix / "system.reg").write_text("kept")
    write_tool(tmp_path / "bin" / "wineboot", "raise SystemExit(1)")
    generate(acts, folder, PlaytestResult(status="ok"))
    assert (prefix / "system.reg").read_text() == "kept"


def test_a_wineboot_that_leaves_no_prefix_is_an_infrastructure_failure(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=0)
    write_tool(tmp_path / "bin" / "wineboot", "raise SystemExit(1)")
    with pytest.raises(ApplicationError, match="left no Wine prefix") as error:
        generate(acts, folder, PlaytestResult(status="ok"))
    assert error.value.type == "infrastructure"


FAILING_WINE = """
    import sys
    print("wine says hello")
    print("wine cannot start", file=sys.stderr)
    sys.exit(1)
"""
CHATTY_XVFB = """
    import pathlib, sys, time
    print("xvfb out", flush=True)
    print("xvfb err", file=sys.stderr)
    sock = pathlib.Path(sys.argv[0]).parents[1] / "x11" / "X99"
    sock.parent.mkdir(parents=True, exist_ok=True)
    sock.write_text("")
    time.sleep(60)
"""


async def refused(command: str, **_: Any) -> str:
    await asyncio.sleep(0.5)  # a real connection attempt takes time; the fake server has exited by then
    raise ConnectionRefusedError(command)


def test_a_server_that_exits_at_once_still_leaves_its_output_and_the_failure(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=None)
    acts.rcon_call = refused
    write_tool(tmp_path / "bin" / "wine", FAILING_WINE)
    write_tool(tmp_path / "bin" / "Xvfb", CHATTY_XVFB)
    result = PlaytestResult(status="ok")
    with pytest.raises(ApplicationError, match="exited with status 1 before it loaded"):
        generate(acts, folder, result)
    server_out = (folder / pt.NAV_SERVER_OUTPUT_LOG).read_text()
    assert "wine says hello" in server_out
    assert "wine cannot start" in server_out
    xvfb_out = (folder / pt.XVFB_OUTPUT_LOG).read_text()
    assert "xvfb out" in xvfb_out
    assert "xvfb err" in xvfb_out
    assert result.files == [pt.XVFB_OUTPUT_LOG, pt.NAV_SERVER_OUTPUT_LOG]


def test_a_map_that_does_not_load_in_five_minutes_fails_with_the_console_tail(tmp_path: Path) -> None:
    acts, folder, fake, clock = nav_setup(tmp_path, loads_after=None)
    started = clock.now
    result = PlaytestResult(status="ok")
    assert generate(acts, folder, result) is None
    assert clock.now - started == 300
    assert "nav_generate" not in fake.sent
    assert result.status == "map_load_crashed"
    assert "did not load" in result.errors[0]
    assert result.errors[1:] == [f"console line {i}" for i in range(30, 80)]
    assert (folder / "server-x64.log").is_file()
    assert result.files == [pt.XVFB_OUTPUT_LOG, pt.NAV_SERVER_OUTPUT_LOG, "server-x64.log"]


def test_a_map_that_loads_on_the_last_poll_before_five_minutes_is_used(tmp_path: Path) -> None:
    # Polls run every 5 seconds from 0 to 300 seconds: 61 polls, the last one exactly at the limit.
    acts, folder, fake, _ = nav_setup(tmp_path, loads_after=60)
    result = PlaytestResult(status="ok")
    assert generate(acts, folder, result) is not None
    assert result.status == "ok"
    assert fake.sent.count("status") == 61


def test_nav_saved_under_the_base_name_is_renamed_to_the_map_name(tmp_path: Path) -> None:
    maps = pt.maps_dir(tmp_path)
    maps.mkdir(parents=True)
    since = time.time() - 1
    (maps / "mg_first.nav").write_bytes(b"\xce\xfa\xed\xfe")
    found = pt.find_generated_nav(tmp_path, MAP, since)
    assert found == maps / "mg_first.nav"
    assert pt.install_nav(found, tmp_path, MAP) == maps / f"{MAP}.nav"
    assert not (maps / "mg_first.nav").exists()


def test_nav_older_than_the_run_is_not_taken(tmp_path: Path) -> None:
    maps = pt.maps_dir(tmp_path)
    maps.mkdir(parents=True)
    nav = maps / f"{MAP}.nav"
    nav.write_bytes(b"x")
    os.utime(nav, (1, 1))
    assert pt.find_generated_nav(tmp_path, MAP, time.time()) is None


def test_patch_version_comes_from_steam_inf(tmp_path: Path) -> None:
    inf = tmp_path / "insurgency" / "steam.inf"
    inf.parent.mkdir(parents=True)
    inf.write_text("ClientVersion=1\nPatchVersion=2.4.2.4\nProductName=insurgency\n")
    assert pt.patch_version(tmp_path) == "2.4.2.4"
    assert pt.patch_version(tmp_path / "none") is None


# --- artifacts -------------------------------------------------------------


def test_collect_copies_only_build_artifacts_into_the_build_folder(tmp_path: Path) -> None:
    src = tmp_path / "x.nav"
    src.write_bytes(b"nav")
    folder = tmp_path / "out"
    assert pt.collect(src, folder, f"{MAP}.nav", MAP) == f"{MAP}.nav"
    assert (folder / f"{MAP}.nav").read_bytes() == b"nav"
    for bad in ("ministry_coop.nav", "insurgency_misc_dir.vpk", "../server.log", "gameinfo.txt"):
        with pytest.raises(ValueError, match="not a build artifact"):
            pt.collect(src, folder, bad, MAP)
    link = tmp_path / "link.nav"
    link.symlink_to(src)
    with pytest.raises(ValueError, match="not a regular file"):
        pt.collect(link, folder, f"{MAP}.nav", MAP)
    assert sorted(p.name for p in folder.iterdir()) == [f"{MAP}.nav"]


def test_write_summary_writes_into_the_build_folder_only(tmp_path: Path) -> None:
    acts = BuildActivities(paths(tmp_path))
    summary = BuildSummary(build_id=BUILD, map_name=MAP, state="failed", failure="nav_failed")
    run(acts.write_summary, SummaryInput(summary=summary))
    assert (tmp_path / "artifacts" / BUILD / "summary.json").is_file()
    escaping = replace(summary, build_id="build-X/../../escape")
    with pytest.raises(ApplicationError):
        run(acts.write_summary, SummaryInput(summary=escaping))
    assert not (tmp_path / "escape").exists()


def test_write_summary_records_the_builder_tag_of_the_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-0123456789ab")
    acts = BuildActivities(paths(tmp_path))
    run(acts.write_summary, SummaryInput(summary=BuildSummary(build_id=BUILD, map_name=MAP, state="failed")))
    written = json.loads((tmp_path / "artifacts" / BUILD / "summary.json").read_text())
    assert written["builder_tag"] == "sha-0123456789ab"
    monkeypatch.delenv("MAPGEN_BUILDER_TAG")
    run(acts.write_summary, SummaryInput(summary=BuildSummary(build_id=BUILD, map_name=MAP, state="failed")))
    assert json.loads((tmp_path / "artifacts" / BUILD / "summary.json").read_text())["builder_tag"] is None


# --- the baseline on a stock map --------------------------------------------

STOCK = "ministry_coop"


def stock_setup(
    tmp_path: Path, files: tuple[str, ...] = (f"{STOCK}.bsp", f"{STOCK}.nav")
) -> tuple[BuildActivities, Path]:
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), STUCK]})
    maps = pt.maps_dir(tmp_path / "server")
    maps.mkdir(parents=True)
    for name in files:
        (maps / name).write_bytes(b"made-by-this-test")
    return acts, folder


def stock_request(map_name: str = STOCK) -> PlaytestInput:
    return PlaytestInput(build_id=BUILD, map_name=map_name, rounds=1, round_minutes=1, bots_per_team=6)


def test_baseline_plays_the_stock_map_and_writes_only_the_server_log(tmp_path: Path) -> None:
    acts, folder = stock_setup(tmp_path)
    maps = pt.maps_dir(tmp_path / "server")
    result: PlaytestResult = run(acts.baseline, stock_request())
    assert result.status == "ok"
    assert [r.stuck_events for r in result.rounds] == [1]
    assert result.files == [pt.ROUND_CONSOLE, "server.log", pt.ROUND_TELEMETRY[0]]
    assert sorted(p.name for p in folder.iterdir()) == [pt.ROUND_CONSOLE, "server.log", pt.ROUND_TELEMETRY[0]]
    assert sorted(p.name for p in maps.iterdir()) == [f"{STOCK}.bsp", f"{STOCK}.nav"]
    assert (tmp_path / "server" / "stdin.txt").read_text().splitlines() == [*RECIPE, "log off", "quit"]


def test_baseline_records_the_theater_of_the_client_archive_and_the_reason_when_there_is_none(
    tmp_path: Path,
) -> None:
    acts, _ = stock_setup(tmp_path)
    missing: PlaytestResult = run(acts.baseline, stock_request())
    assert missing.theater is None
    assert missing.theater_error is not None
    assert str(tmp_path / "client" / "insurgency" / "insurgency_misc_dir.vpk") in missing.theater_error

    _write_theater_vpk(tmp_path / "client", THEATER_TEXT)
    found: PlaytestResult = run(acts.baseline, stock_request())
    assert found.theater_error is None
    assert found.theater is not None
    assert found.theater.merged_sha256 == th.load_path(Path(found.theater.source)).merged_sha256()


@pytest.mark.parametrize("files", [(f"{STOCK}.bsp",), (f"{STOCK}.nav",), ()])
def test_baseline_of_a_map_missing_from_the_clone_is_a_non_retryable_unknown_map(
    tmp_path: Path, files: tuple[str, ...]
) -> None:
    acts, folder = stock_setup(tmp_path, files)
    with pytest.raises(ApplicationError) as caught:
        run(acts.baseline, stock_request())
    assert caught.value.non_retryable
    assert caught.value.type == "unknown_map"
    assert not (tmp_path / "server" / "stdin.txt").exists()
    assert list(folder.iterdir()) == []


def test_baseline_refuses_a_linked_stock_map(tmp_path: Path) -> None:
    acts, _ = stock_setup(tmp_path, (f"{STOCK}.nav",))
    outside = tmp_path / "elsewhere.bsp"
    outside.write_bytes(b"made-by-this-test")
    (pt.maps_dir(tmp_path / "server") / f"{STOCK}.bsp").symlink_to(outside)
    with pytest.raises(ApplicationError) as caught:
        run(acts.baseline, stock_request())
    assert caught.value.type == "unknown_map"


@pytest.mark.parametrize("name", ["../ministry_coop", "mg_first_coop", "Ministry_coop", ""])
def test_baseline_refuses_a_name_that_is_not_a_stock_map(tmp_path: Path, name: str) -> None:
    # A generated map left in the clone by an earlier build is still not a stock map.
    acts, _ = stock_setup(tmp_path, (f"{STOCK}.bsp", f"{STOCK}.nav", "mg_first_coop.bsp", "mg_first_coop.nav"))
    with pytest.raises(ApplicationError) as caught:
        run(acts.baseline, stock_request(name))
    assert caught.value.non_retryable
    assert not (tmp_path / "server" / "stdin.txt").exists()


LOADED = [
    "Host_NewGame on map mg_first_coop",
    "Failed finding CP area for 0!",
    "Gamerules: entering state 'GR_STATE_PREGAME'",
]


@pytest.mark.parametrize(
    ("lines", "loaded"),
    [
        (LOADED, True),
        (["Host_NewGame on map mg_first_coop", "CCrashHandler - Attached and ready. (in-process)"], True),
        (["Host_NewGame on map mg_other_coop", "Gamerules: entering state 'GR_STATE_PREGAME'"], False),
        (["Host_NewGame on map mg_first_coop2", "Gamerules: entering state 'GR_STATE_PREGAME'"], False),
        (["Host_NewGame on map mg_first_coop", "Failed finding CP area for 0!"], False),
        (["Gamerules: entering state 'GR_STATE_PREGAME'", "Host_NewGame on map mg_first_coop"], False),
        (
            [
                "Host_NewGame on map mg_first_coop",
                "Host_NewGame on map mg_other_coop",
                "CCrashHandler - Attached and ready",
            ],
            False,
        ),
        (["PrecacheScriptSound 'x' failed", 'Unknown command "joy_advanced"', "Failed finding CP area for 1!"], False),
    ],
)
def test_the_console_shows_the_map_loaded_only_after_its_new_game_line(lines: list[str], loaded: bool) -> None:
    assert pt.map_loaded("\n".join(lines), MAP) is loaded


def test_every_game_log_file_the_server_wrote_is_read(tmp_path: Path) -> None:
    second = [KILL.replace("weapon_m4a1", "w2"), STUCK]
    acts, folder = server_setup(
        tmp_path,
        {"round": ["console noise"], "log_file": [*bot_lines(6, 6), KILL], "more_log_files": {"L1201001.log": second}},
    )
    result = play(acts, folder, request())
    assert result.status == "ok"
    assert (result.rounds[0].kills, result.rounds[0].stuck_events) == (2, 1)
    saved = (folder / pt.ROUND_LOGS).read_text().splitlines()
    assert KILL in saved
    assert second[0] in saved


def at(time_of_day: str, text: str) -> str:
    return f"L 12/01/2026 - {time_of_day}: {text}"


def epoch(time_of_day: str) -> float:
    h, m, s = (int(x) for x in time_of_day.split(":"))
    return datetime.datetime(2026, 12, 1, h, m, s).timestamp()


def killed(time_of_day: str, tag: str) -> str:
    return at(
        time_of_day,
        f'"BOT A<2><BOT><#Team_Security>" killed "BOT B<9><BOT><#Team_Insurgent>" with "{tag}" at (1.0, 2.0, 3.0)',
    )


def stuck(time_of_day: str) -> str:
    return at(time_of_day, '"BOT C<3><BOT><#Team_Security>" stuck (position "1.0 2.0 3.0") (duration "4.5")')


def test_kills_and_stuck_events_go_to_the_round_whose_time_span_holds_them() -> None:
    win = at("01:43:59", 'Team "#Team_Insurgent" triggered "Round_Win"')
    lines = [
        killed("01:20:00", "a"),
        killed("01:20:05", "b"),
        stuck("01:30:00"),
        win,
        killed("01:44:00", "warm-up"),  # between the rounds
        killed("01:50:00", "c"),
        stuck("01:50:01"),
        stuck("01:55:00"),
        killed("02:30:00", "after-the-end"),
    ]
    windows = [(epoch("01:15:00"), epoch("01:43:59")), (epoch("01:45:00"), epoch("02:00:00"))]
    first, second = pt.split_rounds(lines, windows)
    one, two = pt.round_result(first, lines, 28.0, "round_win"), pt.round_result(second, lines, 15.0, "time")
    assert (one.kills, one.stuck_events) == (2, 1)
    assert (two.kills, two.stuck_events) == (1, 2)
    # Every counted line is in exactly one round; the two lines outside both spans are in none.
    assert len(first) + len(second) == len(lines) - 2


STATS_FIXTURE = Path(__file__).parent.parent / "fixtures" / "stats_replies" / "console-linux.txt"
# The FPS column of each reply in the fixture, in order; the first reply comes from the idle server.
STATS_FIXTURE_FPS = [46.09, 681.20, 34.78, 22.01, 32.40, 19.46, 22.75, 23.49]


def test_the_stats_fixture_parses_to_its_fps_values_without_the_first_reply() -> None:
    lines = STATS_FIXTURE.read_text().splitlines()
    assert pt.stats_fps(lines) == STATS_FIXTURE_FPS[1:]


def test_a_round_with_stats_replies_gets_min_average_and_max_frame_time() -> None:
    lines = STATS_FIXTURE.read_text().splitlines()
    low, avg, high = pt.frame_times(pt.stats_fps(lines))
    fps = STATS_FIXTURE_FPS[1:]
    assert low == pytest.approx(1000 / 681.20, abs=1e-3)
    assert high == pytest.approx(1000 / 19.46, abs=1e-3)
    assert avg == pytest.approx(1000 / (sum(fps) / len(fps)), abs=1e-3)


def test_a_round_without_a_usable_stats_reply_keeps_null_frame_times() -> None:
    header = "CPU   In    Out   Uptime  Users   FPS    Players"
    bad = [
        header,
        " 0.00  0.00  0.00       1     0   46.09      10",  # first reply: dropped
        header,
        "garbage row",
        header,
        " 0.00  0.00  0.00       3     0    0.00      10",
        header,
        " 0.00  0.00  0.00       4     0     abc      10",
        header,
    ]
    assert pt.frame_times(pt.stats_fps(bad)) == (None, None, None)


def test_the_fps_column_is_read_from_the_row_and_a_short_row_is_skipped() -> None:
    header = "CPU In Out Uptime Users FPS Players"
    assert pt.stats_fps([header, "1 2 3 4 5 6 7", header, "1 2 3 4 5 50 7"]) == [50.0]
    # A row with one column fewer does not parse, even when a number sits at the old position.
    assert pt.stats_fps([header, "1 2 3 4 5 6 7", header, "1 2 3 4 50 7"]) == []


def test_the_activity_fills_frame_times_from_replies_read_during_the_round(tmp_path: Path) -> None:
    header = "CPU   In    Out   Uptime  Users   FPS    Players"
    reply = [header, " 0.00  0.00  0.00       1     0   40.00      10"]
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), *reply, *reply, *reply]})
    result = play(acts, folder, request())
    r = result.rounds[0]
    # Three replies; the first is dropped, the other two are 40 FPS = 25 ms.
    assert (r.frame_time_min_ms, r.frame_time_avg_ms, r.frame_time_max_ms) == (25.0, 25.0, 25.0)
    assert json.loads(json.dumps(asdict(r)))["frame_time_min_ms"] == 25.0


def test_the_x64_server_starts_only_after_xvfb_opens_the_display(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=0)
    write_tool(tmp_path / "bin" / "wine", DISPLAY_CHECKING_WINE)
    generate(acts, folder, PlaytestResult(status="ok"))
    assert (folder / "server-x64.log").read_text().startswith("display ready\n")


def test_an_xvfb_that_never_opens_the_display_is_an_infrastructure_failure(tmp_path: Path) -> None:
    acts, folder, _, _ = nav_setup(tmp_path, loads_after=0)
    write_tool(tmp_path / "bin" / "Xvfb", IDLE)
    acts.paths = paths(
        tmp_path, wine=str(tmp_path / "bin" / "wine"), xvfb=str(tmp_path / "bin" / "Xvfb"), display_wait_seconds=0.3
    )
    with pytest.raises(ApplicationError) as error:
        generate(acts, folder, PlaytestResult(status="ok"))
    assert error.value.type == "infrastructure"


# --- push mode on a stock map -----------------------------------------------

RESTART_LINES = [
    "INSNextBot - NavMesh exists but not currently loaded ...",
    "INSNextBot - Successfully loaded NavMesh on demand, restarting game.",
]


def bot_join(name: str, slot: int, team: str) -> list[str]:
    return [entered(slot), joined(name, slot, team)]


def push_setup(tmp_path: Path, security_adds: list[list[str]], insurgent_adds: list[list[str]]) -> tuple[Any, Path]:
    acts, folder = server_setup(
        tmp_path,
        {
            "round": [STUCK],
            "responses": {"find ins_bot": ["ins_bot_add - Adds a bot", "ins_bot_add_t2 - Adds a team 2 bot"]},
            "sequence": {"ins_bot_add 1": security_adds, "ins_bot_add_t2 1": insurgent_adds},
        },
    )
    return acts, folder


def push_request() -> PlaytestInput:
    return replace(request(), map_name="ministry", mode="push")


def test_push_round_server_starts_the_map_in_push_mode() -> None:
    assert pt.round_server_command("ministry", "push")[-2:] == ["+map", "ministry push"]
    assert pt.round_server_command("ministry")[-2:] == ["+map", "ministry checkpoint"]


def test_push_sends_one_bot_then_the_setup_after_the_restart_then_balances_to_six_each(tmp_path: Path) -> None:
    security = [RESTART_LINES] + [bot_join(f"BOT S{i}", 2 + i, "Security") for i in range(6)]
    insurgent = [bot_join(f"BOT I{i}", 20 + i, "Insurgent") for i in range(6)]
    acts, folder = push_setup(tmp_path, security, insurgent)
    result = play(acts, folder, push_request())
    assert result.status == "ok"
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    adds = ["ins_bot_add 1", "ins_bot_add_t2 1"] * 6
    assert sent == [
        "ins_bot_add 1",
        "log on",
        "sv_logecho 1",
        "mp_roundtime 60",
        "find ins_bot",
        *adds,
        "find mp_",
        "mp_minteamplayers 1",
        "mp_waitingforplayers_cancel 1",
        "mp_restartround 1",
        "log off",
        "quit",
    ]
    assert (result.rounds[0].security_bots, result.rounds[0].insurgent_bots) == (6, 6)
    console = (folder / pt.ROUND_CONSOLE).read_text()
    assert console.index("restarting game") < console.index(f"{pt.SENT_MARKER} log on")
    assert console.index(f"{pt.SENT_MARKER} find ins_bot") < console.index("ins_bot_add_t2 - Adds a team 2 bot")


def push_candidate_run(tmp_path: Path, extra: dict[str, Any]) -> tuple[PlaytestResult, list[str]]:
    security = [RESTART_LINES] + [bot_join(f"BOT S{i}", 2 + i, "Security") for i in range(6)]
    insurgent = [bot_join(f"BOT I{i}", 20 + i, "Insurgent") for i in range(6)]
    acts, folder = server_setup(
        tmp_path,
        {
            "round": [STUCK],
            "responses": {"find mp_": ["mp_minplayers : 2", "mp_joinwaittime : 30", "mp_unrelated : 1"]},
            "sequence": {"ins_bot_add 1": security, "ins_bot_add_t2 1": insurgent},
            **extra,
        },
        replies_before_next_command=True,
    )
    # The listing of the server's settings is read for ``reply_seconds`` after ``find mp_``. A loaded
    # machine that is slow to hand the listing to the worker must still deliver it inside that read.
    acts.round_timing = replace(TIMING, reply_seconds=0.5)
    result = play(acts, folder, push_request())
    return result, (tmp_path / "server" / "stdin.txt").read_text().splitlines()


def test_push_stops_at_the_candidate_after_which_the_round_runs(tmp_path: Path) -> None:
    result, sent = push_candidate_run(tmp_path, {"restarts_needed": 2, "ticks_before_round": 1})
    assert result.status == "ok"
    assert result.push_candidates == [
        PushCandidate("mp_minteamplayers", "1", False),
        PushCandidate("mp_timer_pregame", "1", True),
    ]
    tail = sent[sent.index("find mp_") :]
    assert tail[:-2] == [
        "find mp_",
        "mp_minteamplayers 1",
        "mp_waitingforplayers_cancel 1",
        "mp_restartround 1",
        "mp_timer_pregame 1",
        "mp_waitingforplayers_cancel 1",
        "mp_restartround 1",
    ]


def test_push_records_every_candidate_when_none_starts_the_round(tmp_path: Path) -> None:
    result, sent = push_candidate_run(tmp_path, {"never_running": True, "ticks_before_round": 1})
    assert result.status == "bot_round_failed"
    assert result.push_candidates == [
        PushCandidate("mp_minteamplayers", "1", False),
        PushCandidate("mp_timer_pregame", "1", False),
        PushCandidate("mp_timer_preround", "1", False),
        PushCandidate("mp_minplayers", "0", False),
        PushCandidate("mp_joinwaittime", "0", False),
    ]
    assert "round never started" in result.errors[0]
    assert "mp_joinwaittime 0" in result.errors[0]
    assert "mp_unrelated 0" not in sent


def test_push_candidates_use_listed_names_after_the_configured_ones() -> None:
    assert pt.push_candidates(["  mp_waitingforplayers_time : 30 : , sv", "mp_other : 1"]) == [
        ("mp_minteamplayers", "1"),
        ("mp_timer_pregame", "1"),
        ("mp_timer_preround", "1"),
        ("mp_waitingforplayers_time", "0"),
    ]
    assert len(pt.push_candidates([])) == 3


def test_push_sends_another_bot_to_the_short_team_when_a_bot_lands_on_the_wrong_side(tmp_path: Path) -> None:
    security = [RESTART_LINES, bot_join("BOT S0", 2, "Security")]
    security += [bot_join(f"BOT S{i}", 2 + i, "Security") for i in range(2, 6)]
    insurgent = [bot_join("BOT S1", 3, "Security")] + [bot_join(f"BOT I{i}", 20 + i, "Insurgent") for i in range(6)]
    acts, folder = push_setup(tmp_path, security, insurgent)
    result = play(acts, folder, push_request())
    assert result.status == "ok"
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert sent.count("ins_bot_add_t2 1") == 7
    assert (result.rounds[0].security_bots, result.rounds[0].insurgent_bots) == (6, 6)


def test_a_playtest_of_a_generated_map_refuses_push_mode(tmp_path: Path) -> None:
    acts, _ = server_setup(tmp_path, {})
    with pytest.raises(ApplicationError) as caught:
        run(acts.playtest, replace(request(), mode="push"))
    assert caught.value.non_retryable


@pytest.mark.parametrize(
    ("security", "insurgent", "team"),
    [(0, 0, "security"), (6, 5, "insurgent"), (5, 6, "security"), (3, 1, "insurgent"), (6, 6, None)],
)
def test_the_short_team_is_the_one_with_fewer_bots(security: int, insurgent: int, team: str | None) -> None:
    counts = pt.count_bots(bot_lines(security, insurgent))
    assert pt.short_team(counts, 6) == team


def test_round_server_command_has_no_tickrate_without_one_and_has_it_with_one() -> None:
    assert "-tickrate" not in pt.round_server_command(MAP)
    command = pt.round_server_command(MAP, tickrate=32)
    assert command[command.index("-tickrate") + 1] == "32"
    assert command[-2:] == ["+map", f"{MAP} checkpoint"]
    at = command.index("-tickrate")
    assert command[:at] + command[at + 2 :] == pt.round_server_command(MAP)


def test_the_console_file_starts_with_the_server_command_line_including_the_tickrate(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    play(acts, folder, replace(request(), tickrate=32))
    first = (folder / pt.ROUND_CONSOLE).read_text().splitlines()[0]
    assert first.startswith("# server command: stdbuf -oL -eL ./srcds_linux ")
    assert " -tickrate 32 " in first


def test_the_command_line_has_no_tickrate_when_none_is_asked_for() -> None:
    assert "-tickrate" not in pt.command_line_text(pt.round_server_command(MAP))
    assert "-tickrate 32 " in pt.command_line_text(pt.round_server_command(MAP, tickrate=32))


def test_the_tick_interval_logged_before_the_timed_window_is_still_recorded(tmp_path: Path) -> None:
    tick = "L 01/02/2026 - 03:04:05: mapgen_telemetry tick_interval s=0.031250"
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), tick]})
    result = play(acts, folder, request())
    assert result.rounds[0].tick_interval == 0.03125


def test_a_director_round_sends_its_security_bot_count_and_leaves_the_insurgents_alone(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(10, 6)})
    play(acts, folder, replace(request(), director=True, director_security_bots=10))
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert "ins_bot_add 10" in sent
    assert "ins_bot_add_t2 6" in sent
    assert "ins_bot_add 6" not in sent


def test_a_round_without_the_director_ignores_the_security_bot_option(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    play(acts, folder, replace(request(), director=False, director_security_bots=10))
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert sent == [*RECIPE, "log off", "quit"]


def test_the_default_director_security_bot_count_gives_the_usual_recipe(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6)})
    play(acts, folder, replace(request(), director=True))
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert sent[: len(RECIPE)] == RECIPE


def test_the_round_recipe_adds_the_given_security_count() -> None:
    recipe = pt.round_recipe(6, 10)
    assert "ins_bot_add 10" in recipe
    assert "ins_bot_add_t2 6" in recipe


@pytest.mark.parametrize(
    ("security", "insurgent", "team"),
    [(6, 0, "insurgent"), (9, 6, "security"), (10, 6, None), (10, 5, "insurgent")],
)
def test_the_short_team_follows_the_security_count(security: int, insurgent: int, team: str | None) -> None:
    assert pt.short_team(pt.count_bots(bot_lines(security, insurgent)), 6, 10) == team


def test_a_puppet_round_starts_the_brain_with_the_round_server_and_keeps_its_recording(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), KILL]})

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        return two_route_map()

    acts._puppet_sim_map = sim_map
    req = PlaytestInput(build_id=BUILD, map_name=MAP, rounds=1, round_minutes=1, bots_per_team=6, puppets=3)

    result = play(acts, folder, req)

    assert result.status == "ok", result.errors
    assert "puppets-round-1.json" in result.files
    assert json.loads((folder / "puppets-round-1.json").read_text())["schema_version"] == 1
    config = (tmp_path / "server" / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert "mapgen_puppet_count 3" in config
    assert "http://127.0.0.1:27080/step" in config


@pytest.mark.parametrize(("intents", "path"), [(False, "commands"), (True, "intents")])
def test_a_puppet_round_sets_the_aim_knobs_and_records_them_with_its_aim_path(
    tmp_path: Path, intents: bool, path: Literal["intents", "commands"]
) -> None:
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(0, 4), KILL]})

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        return two_route_map()

    acts._puppet_sim_map = sim_map
    req = PlaytestInput(
        build_id=BUILD, map_name=MAP, rounds=1, round_minutes=1, bots_per_team=6, puppets=3, puppet_intents=intents
    )

    result = play(acts, folder, req)

    assert result.status == "ok", result.errors
    assert result.puppet_aim == PuppetAim(
        path=path,
        reaction_time=0.3,
        aim_spread=1.42,
        tracking_lag=0.05,
        turn_rate=580.0,
        decision_noise=0.0,
        turn_limits={"stand": 580.0, "crouch": 580.0, "prone": 580.0, "sprint": 493.0, "crawl": 290.0},
        sprint_speed=170.17,
    )
    config = (tmp_path / "server" / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert "mapgen_puppet_reaction_time 0.3\n" in config
    assert "mapgen_puppet_tracking_lag 0.05\n" in config
    assert "mapgen_puppet_turn_rate 580.0\n" in config
    assert "mapgen_puppet_decision_noise 0.0\n" in config
    assert "mapgen_puppet_turn_limit_sprint 493.0\n" in config
    assert "mapgen_puppet_turn_limit_crawl 290.0\n" in config
    assert "mapgen_puppet_sprint_speed 170.17\n" in config


def test_a_puppet_round_with_a_model_gives_its_brain_the_model_and_its_aim_error(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(0, 4), KILL]})

    class Model:
        digest = "abc"
        sim_map = two_route_map()

        def team(self, team: int) -> Any:
            raise AssertionError("nobody asks in this round")

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        raise AssertionError("the model brings the map")

    async def model(request: PlaytestInput, root: Path) -> Any:
        assert request.puppet_model == "run-1"
        return Model()

    acts._puppet_sim_map = sim_map
    acts._puppet_model = model
    req = PlaytestInput(
        build_id=BUILD,
        map_name=MAP,
        rounds=1,
        round_minutes=1,
        bots_per_team=6,
        puppets=3,
        puppet_model="run-1",
        puppet_model_aim_spread=0.5,
    )

    result = play(acts, folder, req)

    assert result.status == "ok", result.errors
    assert result.puppet_aim is not None
    assert (result.puppet_aim.path, result.puppet_aim.aim_spread) == ("intents", 0.5)
    recording = json.loads((folder / "puppets-round-1.json").read_text())
    assert (recording["model"], recording["aim_spread"]) == ("abc", 0.5)


def test_a_model_that_does_not_load_ends_the_build_without_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acts, _ = server_setup(tmp_path, {})
    root = acts.paths.server_root
    bsp = pt.maps_dir(root) / f"{MAP}.bsp"
    bsp.parent.mkdir(parents=True, exist_ok=True)
    bsp.write_bytes(b"not a map")
    bsp.with_suffix(".nav").write_bytes(b"nav")
    asked: list[Path] = []

    def load_players(folder: Path, game: Any, *, exam_order: bool) -> Any:
        assert not exam_order
        asked.append(folder)
        assert (game.name, game.bsp_sha256) == (MAP, hashlib.sha256(b"not a map").hexdigest())
        assert game.nav_sha256 == hashlib.sha256(b"nav").hexdigest()
        if len(asked) > 1:
            game.build()
        raise ValueError("another layout")

    # The real module loads the simulator's core, which this group of tests runs without.
    monkeypatch.setitem(sys.modules, "mapgen.build.core_players", SimpleNamespace(load_players=load_players))
    request = PlaytestInput(BUILD, MAP, 1, 5, 6, puppets=2, puppet_model="run-1")
    with pytest.raises(ApplicationError, match="run-1: another layout") as refused:
        asyncio.run(acts._puppet_model(request, root))
    assert refused.value.non_retryable
    assert asked == [acts.paths.artifacts_root / "core-models" / "run-1"]
    # A map that can't be made is not the model's fault.
    with pytest.raises(ApplicationError, match="could not build the simulator map") as failed:
        asyncio.run(acts._puppet_model(request, root))
    assert not failed.value.non_retryable
    assert asyncio.run(acts._puppet_model(replace(request, puppet_model=None), root)) is None


def test_the_worker_heartbeats_while_it_makes_the_map_for_the_puppets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(6, 6), KILL]})
    monkeypatch.setattr("mapgen.build.activities.HEARTBEAT_SECONDS", 0.01)
    beats: list[None] = []
    during: list[int] = []

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        before = len(beats)
        await asyncio.sleep(0.2)
        during.append(len(beats) - before)
        return two_route_map()

    acts._puppet_sim_map = sim_map
    environment = ActivityEnvironment()
    environment.on_heartbeat = lambda *_: beats.append(None)
    req = PlaytestInput(build_id=BUILD, map_name=MAP, rounds=1, round_minutes=1, bots_per_team=6, puppets=3)
    asyncio.run(environment.run(acts.play_rounds, req, folder, PlaytestResult(status="ok")))
    assert during[0] > 1


def test_security_and_insurgent_puppets_set_both_cvars_and_the_insurgent_bots_fill_the_rest(tmp_path: Path) -> None:
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(0, 4), KILL]})

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        return two_route_map()

    acts._puppet_sim_map = sim_map
    req = PlaytestInput(
        build_id=BUILD, map_name=MAP, rounds=1, round_minutes=1, bots_per_team=6, puppets=6, puppets_insurgent=2
    )

    result = play(acts, folder, req)

    assert result.status == "ok", result.errors
    config = (tmp_path / "server" / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert "mapgen_puppet_count 6\n" in config
    assert "mapgen_puppet_insurgent_count 2\n" in config
    # The game counts puppets in the team, so it is told the team's size and four bots are added.
    console = (folder / pt.ROUND_CONSOLE).read_text()
    assert "ins_bot_count_checkpoint 6" in console
    assert "ins_bot_add_t2 4" in console


def test_the_playtest_cfg_sets_zero_insurgent_puppets_by_default(tmp_path: Path) -> None:
    pt.write_puppet_config(tmp_path, 3, "http://x")
    config = (tmp_path / pt.GAME / pt.PUPPET_CONFIG).read_text()
    assert "mapgen_puppet_count 3\n" in config
    assert "mapgen_puppet_insurgent_count 0\n" in config


def test_stopping_a_server_whose_console_nobody_reads_does_not_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    """A cancelled round stops reading its server; the server's full pipe must not block the stop."""
    monkeypatch.setattr(act, "STOP_SECONDS", 0.5)
    script = (
        "import signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sys.stdout.write('x' * 1000 + '\\n' * 1)\n"
        "for _ in range(2000): print('y' * 1000, flush=True)\n"
        "time.sleep(60)\n"
    )

    async def go() -> int | None:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-c", script, stdout=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.PIPE
        )
        await asyncio.sleep(0.5)  # the server has filled the pipe, and nobody reads it
        await asyncio.wait_for(act._stop(process), 10)
        return process.returncode

    assert asyncio.run(go()) is not None


# --- compile-only builds and reuse of their files ---------------------------

SOURCE_BUILD = "build-01M8QH25AYPCQ46S894VSE64K8"


def reuse_setup(tmp_path: Path) -> tuple[BuildActivities, Path, FakeRcon]:
    acts, folder, fake, _ = nav_setup(tmp_path, loads_after=1)
    source = tmp_path / "artifacts" / SOURCE_BUILD
    source.mkdir(parents=True)
    (source / f"{MAP}.bsp").write_bytes(b"VBSP-of-the-compile-only-build")
    (source / f"{MAP}.nav").write_bytes(b"\xce\xfa\xed\xfe-nav-of-the-compile-only-build")
    (folder / f"{MAP}.txt").write_text("script")
    return acts, folder, fake


def test_a_build_with_from_build_copies_the_bsp_and_nav_and_generates_no_nav(tmp_path: Path) -> None:
    acts, folder, fake = reuse_setup(tmp_path)
    result = run(acts.playtest, replace(request(rounds=0), from_build=SOURCE_BUILD))
    assert (folder / f"{MAP}.bsp").read_bytes() == b"VBSP-of-the-compile-only-build"
    assert (folder / f"{MAP}.nav").read_bytes() == b"\xce\xfa\xed\xfe-nav-of-the-compile-only-build"
    assert "nav_generate" not in fake.sent
    assert result.files == [f"{MAP}.nav"]


def test_a_build_with_no_rounds_makes_the_nav_and_plays_nothing(tmp_path: Path) -> None:
    acts, folder, fake, _ = nav_setup(tmp_path, loads_after=1)
    (folder / f"{MAP}.bsp").write_bytes(b"VBSP")
    (folder / f"{MAP}.txt").write_text("script")
    result = run(acts.playtest, request(rounds=0))
    assert "nav_generate" in fake.sent
    assert (folder / f"{MAP}.nav").is_file()
    assert result.rounds == []
    assert result.status == "ok"


def test_from_build_naming_a_folder_without_the_nav_is_infrastructure(tmp_path: Path) -> None:
    acts, _folder, _ = reuse_setup(tmp_path)
    (tmp_path / "artifacts" / SOURCE_BUILD / f"{MAP}.nav").unlink()
    with pytest.raises(ApplicationError) as caught:
        run(acts.playtest, replace(request(rounds=0), from_build=SOURCE_BUILD))
    assert caught.value.type == "infrastructure"


def test_nav_generation_caps_area_sides_at_the_stock_grain() -> None:
    assert f"nav_area_max_size {pt.NAV_AREA_MAX_SIDE // pt.NAV_GRID_UNITS}" in pt.NAV_COMMANDS
    assert pt.NAV_COMMANDS.index("nav_generate") > pt.NAV_COMMANDS.index("sv_cheats 1")
    assert pt.NAV_COMMANDS[-1] == "nav_generate"
    assert pt.NAV_AREA_MAX_SIDE == 75


@pytest.mark.parametrize(("insurgent_puppets", "bots"), [(0, 6), (2, 4), (5, 1)])
def test_insurgent_puppets_take_places_from_the_insurgent_bots(insurgent_puppets: int, bots: int) -> None:
    req = PlaytestInput(
        build_id=BUILD, map_name=MAP, rounds=1, round_minutes=1, bots_per_team=6, puppets_insurgent=insurgent_puppets
    )
    assert act._insurgent_bots(req) == bots


@pytest.mark.parametrize("minutes", [5, 15, 30])
def test_the_round_time_limit_is_set_from_the_round_minutes_and_our_cutoff_is_above_it(minutes: int) -> None:
    assert f"mp_roundtime {minutes * 60}" in pt.round_recipe(6, round_minutes=minutes)
    assert f"mp_roundtime {minutes * 60}" in pt.push_setup_commands(minutes)
    assert pt.round_over(minutes * 60, minutes, None) is None


def test_activity_results_carry_no_start_time_outside_an_activity() -> None:
    error = map_result(CompileResult(status="leak", errors=["x"]))
    assert error.details[0]["started_epoch"] is None


THEATER_TEXT = b'"theater"\n{\n\t"weapons"\n\t{\n\t\t"weapon_x"\n\t\t{\n\t\t\t"weapon_cost" "2"\n\t\t}\n\t}\n}\n'


def _write_theater_vpk(root: Path, text: bytes) -> None:
    (root / "insurgency").mkdir(parents=True, exist_ok=True)
    vpk = VPK(root / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
    vpk.add_file("scripts/theaters/default.theater", text)
    vpk.write_dirfile()


def test_theater_record_holds_the_merged_hash_of_the_stock_theater(tmp_path: Path) -> None:
    _write_theater_vpk(tmp_path, THEATER_TEXT)
    record, why = pt.theater_record(tmp_path)

    archive = tmp_path / "insurgency" / "insurgency_misc_dir.vpk"
    assert record is not None
    assert why is None
    assert record.merged_sha256 == th.load_path(archive).merged_sha256()
    assert record.source == str(archive)
    assert (record, why) == pt.theater_record(tmp_path)
    _write_theater_vpk(tmp_path, THEATER_TEXT.replace(b'"2"', b'"3"'))
    changed, _ = pt.theater_record(tmp_path)
    assert changed is not None
    assert changed.merged_sha256 != record.merged_sha256


def test_theater_record_reads_the_client_archive_when_the_server_root_has_none(tmp_path: Path) -> None:
    server, client = tmp_path / "server", tmp_path / "client"
    (server / "insurgency").mkdir(parents=True)
    _write_theater_vpk(client, THEATER_TEXT)

    record, why = pt.theater_record(server, client)

    assert why is None
    assert record is not None
    assert record.source == str(client / "insurgency" / "insurgency_misc_dir.vpk")
    assert record.merged_sha256 == th.load_path(Path(record.source)).merged_sha256()


def test_theater_record_prefers_the_server_archive(tmp_path: Path) -> None:
    server, client = tmp_path / "server", tmp_path / "client"
    _write_theater_vpk(server, THEATER_TEXT)
    _write_theater_vpk(client, THEATER_TEXT.replace(b'"2"', b'"3"'))

    record, _ = pt.theater_record(server, client)

    assert record is not None
    assert record.source.startswith(str(server))


def test_theater_record_says_where_it_looked_when_no_archive_exists(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING"):
        record, why = pt.theater_record(tmp_path / "a", tmp_path / "b")

    assert record is None
    assert why is not None
    assert "\n" not in why
    assert str(tmp_path / "a" / "insurgency" / "insurgency_misc_dir.vpk") in why
    assert str(tmp_path / "b" / "insurgency" / "insurgency_misc_dir.vpk") in why
    assert why in caplog.text


def test_theater_record_says_why_an_archive_does_not_read(tmp_path: Path) -> None:
    (tmp_path / "insurgency").mkdir()
    (tmp_path / "insurgency" / "insurgency_misc_dir.vpk").write_bytes(b"not a vpk")

    record, why = pt.theater_record(tmp_path)

    assert record is None
    assert why is not None
    assert "does not read" in why
    assert "insurgency_misc_dir.vpk" in why


def test_the_puppets_racks_logged_before_the_round_is_timed_count_in_its_summary(tmp_path: Path) -> None:
    # The first spawn's racks are stamped before the worker starts timing the round at STAMP_EPOCH.
    before = [
        "L 12/01/2026 - 09:59:58: mapgen_puppet rack uid=8 weapon=weapon_mp5 t=1.37",
        "L 12/01/2026 - 09:59:59: mapgen_puppet rack uid=13 weapon=weapon_m14 t=1.70",
    ]
    during = [f"{STAMP}mapgen_puppet rack uid=8 weapon=weapon_mp5 t=292.03"]
    acts, folder = server_setup(tmp_path, {"round": bot_lines(6, 6), "log_file": [*before, *bot_lines(6, 6), *during]})
    result = play(acts, folder, request())
    assert result.status == "ok"
    assert result.rounds[0].puppet_racks == 3


def test_baseline_records_the_peak_memory_of_each_round_server_and_of_the_pod(tmp_path: Path) -> None:
    acts, _ = stock_setup(tmp_path)
    cgroup = tmp_path / "memory.peak"
    cgroup.write_text(str(1536 * 1024 * 1024))
    acts.paths = replace(acts.paths, cgroup_peak_files=(tmp_path / "missing", cgroup))
    req = stock_request()
    req.rounds = 2
    result: PlaytestResult = run(acts.baseline, req)
    assert sorted(result.server_peak_rss_mib) == ["server-logs", "server-logs-2"]
    # The stand-in may be read before it has loaded its interpreter, so only the type is fixed here.
    assert all(isinstance(v, float) and v >= 0 for v in result.server_peak_rss_mib.values())
    assert result.pod_peak_rss_mib == 1536.0


def test_process_peak_memory_reads_the_kernel_high_water_mark_of_a_live_process() -> None:
    assert (_process_peak_mib(os.getpid()) or 0) > 1
    assert _process_peak_mib(2**22 + 1) is None


def test_failed_baseline_carries_the_peaks_in_its_error_result(tmp_path: Path) -> None:
    acts, _ = server_setup(tmp_path, {"round": [*bot_lines(6, 0), STUCK]})
    maps = pt.maps_dir(tmp_path / "server")
    maps.mkdir(parents=True)
    for name in (f"{STOCK}.bsp", f"{STOCK}.nav"):
        (maps / name).write_bytes(b"made-by-this-test")
    cgroup = tmp_path / "memory.peak"
    cgroup.write_text(str(1024 * 1024 * 1024))
    acts.paths = replace(acts.paths, cgroup_peak_files=(cgroup,))
    with pytest.raises(ApplicationError) as caught:
        run(acts.baseline, stock_request())
    assert caught.value.type == "bot_round_failed"
    details = caught.value.details[0]
    assert list(details["server_peak_rss_mib"]) == ["server-logs"]
    assert details["server_peak_rss_mib"]["server-logs"] >= 0
    assert details["pod_peak_rss_mib"] == 1024.0


def test_pod_peak_is_none_when_no_cgroup_file_reads(tmp_path: Path) -> None:
    acts, _ = stock_setup(tmp_path)
    acts.paths = replace(acts.paths, cgroup_peak_files=(tmp_path / "missing",))
    result: PlaytestResult = run(acts.baseline, stock_request())
    assert result.pod_peak_rss_mib is None


def test_baseline_puppet_stuck_next_to_a_door_names_it_and_the_summary_keeps_the_door_states(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The image's SourceMod is not on a development machine.
    monkeypatch.setattr(pt, "install_sourcemod", lambda *args, **kwargs: True)
    acts, folder = stock_setup(tmp_path)
    door = SimDoor(
        entity=17,
        kind="door",
        mins=(40.0, 40.0, -10.0),
        maxs=(60.0, 60.0, 60.0),
        opening_mode="none",
        locked=False,
        closed=True,
        crossings=(),
        hammerid=4242,
    )
    window = replace(
        door, entity=18, kind="breakable", mins=(900.0, 900.0, 0.0), maxs=(920.0, 920.0, 50.0), hammerid=None
    )
    sim = replace(two_route_map(), doors=(door, window))

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        return sim

    acts._puppet_sim_map = sim_map
    lines = [
        *bot_lines(0, 6),
        f"{STAMP}mapgen_puppet input uid=8 move=forward t=1.00",
        f"{STAMP}mapgen_telemetry pos uid=8 x=70.0 y=50.0 z=0.0 t=1.00",
        f"{STAMP}mapgen_telemetry pos uid=8 x=70.0 y=50.0 z=0.0 t=12.00",
        f"{STAMP}mapgen_puppet door_states watched=2 hammerid=1 bsp=1 unnamed=0 "
        "closed=2 opening=0 open=0 closing=0 broken=0 t=1.00",
    ]
    plan = json.loads((tmp_path / "server" / "plan.json").read_text())
    plan["log_file"] = lines
    (tmp_path / "server" / "plan.json").write_text(json.dumps(plan))

    result: PlaytestResult = run(acts.baseline, replace(stock_request(), puppets=3))

    assert result.status == "ok", result.errors
    rnd = result.rounds[0]
    assert rnd.puppet_stuck is not None
    assert [(e.uid, e.entity, e.kind) for e in rnd.puppet_stuck] == [(8, 4242, "door")]
    assert rnd.puppet_doors is not None
    assert (rnd.puppet_doors.watched, rnd.puppet_doors.by_hammerid, rnd.puppet_doors.by_lump) == (2, 1, 1)
    assert rnd.puppet_doors.states == {"closed": 2, "opening": 0, "open": 0, "closing": 0, "broken": 0}
    assert "puppets-round-1.json" in result.files
    assert (folder / "puppets-round-1.json").is_file()


def test_the_recordings_of_the_puppet_rounds_are_artifacts_a_baseline_serves() -> None:
    for number in range(1, pt.MAX_ROUNDS + 1):
        assert recording_name(number) in gateway.BASELINE_ARTIFACT_NAMES


def test_write_summary_keeps_the_builder_tag_of_the_worker_that_ran_the_game(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-newnewnewnew")
    acts = BuildActivities(paths(tmp_path))
    summary = BuildSummary(build_id=BUILD, map_name=MAP, state="failed", builder_tag="sha-oldoldoldold")
    run(acts.write_summary, SummaryInput(summary=summary))
    written = json.loads((tmp_path / "artifacts" / BUILD / "summary.json").read_text())
    assert written["builder_tag"] == "sha-oldoldoldold"


def test_the_round_recipe_tells_the_game_the_size_of_the_insurgent_team() -> None:
    assert "ins_bot_count_checkpoint 8" in pt.round_recipe(8)
    split = pt.round_recipe(6, 8, insurgents=4)
    assert "ins_bot_count_checkpoint 4" in split
    assert "ins_bot_add 8" in split


def test_a_bot_the_game_kicked_did_not_play() -> None:
    lines = bot_lines(8, 8) + [
        f'{STAMP}"BOT I{i}<{20 + i}><BOT><#Team_Insurgent>" disconnected (reason "Kicked by Console")' for i in range(4)
    ]
    result = pt.round_result(lines, lines, 1.0, "time")
    assert (result.security_bots, result.insurgent_bots, result.bots) == (8, 4, 12)


def test_the_bots_of_an_earlier_map_load_did_not_play() -> None:
    lines = [*bot_lines(2, 2), f'{STAMP}Loading map "{MAP}"', *bot_lines(1, 1)]
    assert pt.played_teams(lines) == {"security": 1, "insurgent": 1}


@pytest.mark.parametrize("has_theater", [True, False])
def test_each_round_orders_the_loadout_buys_by_the_theater_or_says_that_it_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_theater: bool
) -> None:
    (tmp_path / "default_checkpoint.theater").write_text(
        '"theater" { "player_gear" { "vest_b" { "extra_ammo" { "explosive" { "1" "1" } } } } }'
    )
    reading = (
        "L 01/01/2000 - 00:00:00: mapgen_puppet loadout uid=2 slot=0 items=bang_a:3/2 carried=bang_a:3 supply=0 t=1.00"
    )
    acts, folder = server_setup(tmp_path, {"round": [*bot_lines(0, 6), reading, KILL]})

    async def sim_map(request: PlaytestInput, root: Path) -> Any:
        return two_route_map()

    acts._puppet_sim_map = sim_map
    written: list[str] = []
    write = pt.write_puppet_config

    def keep(root: Path, *args: Any, **options: Any) -> None:
        write(root, *args, **options)
        written.append((root / pt.GAME / LOADOUT_FILE).read_text())

    monkeypatch.setattr(pt, "write_puppet_config", keep)
    req = replace(request(), puppets=6, puppet_loadout={"0": SlotLoadout(["vest_b"], [], {"bang_a": 2, "bang_b": 1})})
    result = PlaytestResult(status="ok", theater_error="no theater archive")
    if has_theater:
        result = PlaytestResult(status="ok", theater=TheaterRecord("0" * 64, str(tmp_path)))

    asyncio.run(ActivityEnvironment().run(acts.play_rounds, req, folder, result))

    assert result.status == "ok", result.errors
    # With the theater, the other kind is bought first and one of the first kind goes to the place with one more.
    buys = ["bang_b 1 1", "bang_a 2 1"] if has_theater else ["bang_a 2 2", "bang_b 1 1"]
    assert written[0].splitlines()[1:] == [f"0 weapon {line}" for line in buys]
    errors = result.rounds[0].puppet_loadout_errors
    assert errors is not None
    assert errors[-1] == "puppet_loadout slot 0: carried 3 of 'bang_a', asked 2"
    assert [("theater is missing" in e and "no theater archive" in e) for e in errors[:-1]] == (
        [] if has_theater else [True]
    )
