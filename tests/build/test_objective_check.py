"""The scripted objective check's stage plan, console reading and pass rule, from console text written here."""

import datetime
import functools
import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from mapgen.build import objective as obj
from mapgen.build import playtest as pt
from mapgen.build.activities import OBJECTIVE_STAGE_SECONDS, BuildActivities
from mapgen.build.models import ObjectiveStage, PlaytestResult
from mapgen.build.vmf import BuiltMap, build_map
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import lint_data, load_yaml
from tests.build import test_build_activities as act

# Tick lines that run the fake server's clock past one stage's wait.
# The shared fake-server timing with every real wait cut short: these tests send dozens of commands, and each
# one waits for its reply window. The reply order does not depend on the window, so a short one is enough.
FAST_TIMING = replace(
    act.TIMING,
    quiet_seconds=0.05,
    poll_seconds=0.01,
    cheats_wait_seconds=0.02,
    reply_seconds=0.003,
    reply_wait_seconds=0.05,
    spawn_protection_seconds=0.02,
    cache_interval_seconds=0.005,
)


_real_stage_plan = obj.stage_plan


@functools.cache
def _plan_of(script: str, vmf: str, name: str) -> tuple[obj.StagePlan, ...]:
    return tuple(_real_stage_plan(script, vmf, name))


def _cached_stage_plan(script: str, vmf: str, name: str) -> list[obj.StagePlan]:
    return list(_plan_of(script, vmf, name))


@pytest.fixture(autouse=True)
def _fast_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(act, "TIMING", FAST_TIMING)
    monkeypatch.setattr(act, "READY_PAUSE", 0.02)
    # Reading the stages parses the whole VMF each time; the plan is a pure function of its inputs.
    monkeypatch.setattr(obj, "stage_plan", _cached_stage_plan)


STAGE_TICKS = int(OBJECTIVE_STAGE_SECONDS / act.TICK_SECONDS) + 1
FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def _first() -> Spec:
    data = load_yaml(FIRST.read_text(encoding="utf-8"))
    spec, findings = parse_spec(data)
    assert lint_data(data) == []
    assert spec is not None, findings
    return spec


@functools.cache
def _first_built() -> BuiltMap:
    # The built files are immutable, and building them takes about 0.3 s: once for the whole file.
    return build_map(_first())


def zone(name: str, state: str, team: int) -> str:
    return f"[ins_spawnzone] '{name}' {state} for team {team}. bBlockZones = true"


CAPTURED = 'L 01/02/2030 - 10:00:00: Team "#Team_Security" triggered "obj_captured" (object "")'


DESTROYED_1 = "L 01/02/2030 - 10:00:00: mapgen_telemetry destroyed i=1 team=2 t=12.00"


def started(stage: int) -> str:
    return f"L 01/02/2030 - 10:00:00: mapgen_telemetry stage_start i={stage}"


def moved(current: str, following: str) -> list[str]:
    return [
        zone(current, "disabled", 2),
        zone(current, "disabled", 3),
        zone(following, "enabled", 2),
        zone(following, "enabled", 3),
    ]


def connected(name: str, uid: int) -> str:
    return f'L 01/02/2030 - 10:00:00: "{name}<{uid}><BOT><>" connected, address "none"'


def joined(name: str, uid: int, team: str) -> str:
    return f'L 01/02/2030 - 10:00:00: "{name}<{uid}><BOT><#Team_Unassigned>" joined team "#Team_{team}"'


def disconnected(name: str, uid: int) -> str:
    return f'L 01/02/2030 - 10:00:01: "{name}<{uid}><BOT><#Team_Security>" disconnected (reason "Kicked by Console")'


def test_the_stage_plan_follows_the_map_script_and_aims_captures_at_their_control_point() -> None:
    spec = _first()
    built = build_map(spec)
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    assert [(p.stage, p.kind, p.zone) for p in plan] == [
        ("stage_plaza", "capture", "spawnzone_1"),
        ("stage_bunker", "cache", "spawnzone_2"),
        ("stage_rear", "capture", "spawnzone_3"),
    ]
    # The capture zone of stage_plaza spans x 808-1304, y 8-504 from z 0 in the spec.
    x, y, z = plan[0].target or (0.0, 0.0, 0.0)
    assert 808 < x < 1304
    assert 8 < y < 504
    assert z >= 0
    assert plan[1].target is None


def test_zone_states_keep_the_last_line_for_each_zone_and_team() -> None:
    lines = [
        zone("spawnzone_1", "enabled", 2),
        "noise",
        zone("spawnzone_1", "disabled", 2),
        zone("spawnzone_2", "enabled", 3),
    ]
    assert obj.zone_states(lines) == {("spawnzone_1", 2): False, ("spawnzone_2", 3): True}


def test_spawns_moved_needs_both_teams_switched() -> None:
    assert obj.spawns_moved(obj.zone_states(moved("spawnzone_1", "spawnzone_2")), "spawnzone_1", "spawnzone_2")
    half = moved("spawnzone_1", "spawnzone_2")[:-1]
    assert not obj.spawns_moved(obj.zone_states(half), "spawnzone_1", "spawnzone_2")
    still_on = [*moved("spawnzone_1", "spawnzone_2"), zone("spawnzone_1", "enabled", 3)]
    assert not obj.spawns_moved(obj.zone_states(still_on), "spawnzone_1", "spawnzone_2")


def test_a_capture_is_read_from_the_security_obj_captured_log_line() -> None:
    assert obj.captured(["noise", CAPTURED])
    assert not obj.captured([CAPTURED.replace("#Team_Security", "#Team_Insurgent"), "<name> captured ALPHA"])


def test_capture_command_names_no_player_index_and_sits_16_above_the_floor_under_the_point() -> None:
    # The control point sits 64 above the floor; the plugin picks the Security bots when the command runs.
    stage = obj.StagePlan("a", "capture", (1152.4, 256.0, 64.0), "spawnzone_1")
    assert obj.capture_commands(stage) == ["mapgen_teleport 1152 256 16"]


def test_capture_command_limits_the_ring_to_half_the_zones_half_size() -> None:
    stage = obj.StagePlan("a", "capture", (5648.0, 784.0, 64.0), "spawnzone_1", 64.0)
    assert obj.capture_commands(stage) == ["mapgen_teleport 5648 784 16 32"]


def test_the_stage_plan_reads_each_capture_zones_half_size_from_the_vmf() -> None:
    built = _first_built()
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    # The spec zone of stage_plaza is the whole plaza less the 8-unit inset: 496 wide, half 248.
    assert plan[0].zone_half == 248.0
    assert plan[1].zone_half is None


def test_teleport_report_says_which_security_bots_moved_and_whether_they_landed_in_the_zone() -> None:
    target = (1152.0, 256.0, 64.0)
    lines = [
        "L 01/02/2030 - 10:00:00: mapgen_telemetry teleported uid=41 team=2 x=1152.0 y=256.0 z=16.0",
        "L 01/02/2030 - 10:00:00: mapgen_telemetry teleported uid=7 team=3 x=1152.0 y=256.0 z=16.0",
        "L 01/02/2030 - 10:00:05: mapgen_telemetry pos uid=41 team=2 x=1152.0 y=256.0 z=16.0 t=35.00",
        "L 01/02/2030 - 10:00:05: mapgen_telemetry pos uid=42 team=2 x=90.9 y=256.0 z=16.0 t=35.00",
        "L 01/02/2030 - 10:00:05: mapgen_telemetry pos uid=43 team=3 x=1152.0 y=256.0 z=16.0 t=35.00",
    ]
    assert obj.teleport_report(lines, target) == [
        "teleport uid=41: teleported",
        "teleport uid=41: in the capture zone at x=1152.0 y=256.0 z=16.0",
        "teleport uid=42: not in the capture zone at x=90.9 y=256.0 z=16.0",
    ]


def test_teleport_report_names_a_failure_and_a_missing_reply() -> None:
    target = (0.0, 0.0, 64.0)
    failed = ["mapgen_telemetry teleport_failed reason=bad_arguments"]
    assert obj.teleport_report(failed, target) == ["teleport: failed, bad_arguments"]
    assert obj.teleport_report([], target) == ["teleport: no reply"]


PLAN = [
    obj.StagePlan("a", "capture", (0.0, 0.0, 0.0), "spawnzone_1"),
    obj.StagePlan("b", "capture", (1.0, 0.0, 0.0), "spawnzone_2"),
]


def test_a_stage_passes_when_its_capture_moves_the_spawns_to_the_next_zone() -> None:
    lines = [CAPTURED, *moved("spawnzone_1", "spawnzone_2")]
    assert obj.stage_result(PLAN, 0, lines) == ObjectiveStage("a", objective_done=True, spawns_moved=True)
    assert obj.stage_result(PLAN, 0, [CAPTURED]) == ObjectiveStage("a", objective_done=True, spawns_moved=False)
    assert obj.stage_result(PLAN, 0, moved("spawnzone_1", "spawnzone_2")) == ObjectiveStage("a", objective_done=False)
    # The last stage has no next zone.
    assert obj.stage_result(PLAN, 1, [CAPTURED]) == ObjectiveStage("b", objective_done=True, spawns_moved=None)


def test_a_cache_stage_is_done_when_its_destroyed_line_is_logged() -> None:
    plan = [obj.StagePlan("a", "cache", None, "spawnzone_1"), PLAN[1]]
    destroyed = "L 01/02/2030 - 10:00:00: mapgen_telemetry destroyed i=0 team=2 t=12.00"
    assert obj.stage_result(plan, 0, [CAPTURED]) == ObjectiveStage("a", objective_done=False)
    assert obj.stage_result(plan, 0, moved("spawnzone_1", "spawnzone_2")) == ObjectiveStage("a", objective_done=False)
    assert obj.stage_result(plan, 0, [destroyed]) == ObjectiveStage("a", objective_done=True, spawns_moved=False)
    done = obj.stage_result(plan, 0, [destroyed, *moved("spawnzone_1", "spawnzone_2")])
    assert done == ObjectiveStage("a", objective_done=True, spawns_moved=True)
    # A cache in the last stage is done on its line too.
    last = [PLAN[0], obj.StagePlan("b", "cache", None, "spawnzone_2")]
    destroyed_last = destroyed.replace("i=0", "i=1")
    assert obj.stage_result(last, 1, [destroyed_last]) == ObjectiveStage("b", objective_done=True)


@pytest.mark.parametrize(
    ("stages", "passed"),
    [
        ([ObjectiveStage("a", True, True), ObjectiveStage("b", True, None)], True),
        ([ObjectiveStage("a", True, False), ObjectiveStage("b", True, None)], False),
        ([ObjectiveStage("a", True, True), ObjectiveStage("b", False, None)], False),
        ([ObjectiveStage("a", True, True)], False),
        ([], False),
    ],
)
def test_the_check_passes_only_when_every_planned_stage_passes(stages: list[ObjectiveStage], passed: bool) -> None:
    assert obj.check_result(stages, 2).passed is passed


def test_the_worker_completes_each_stage_in_order_and_records_the_spawn_moves(tmp_path: Path) -> None:
    spec = _first()
    built = build_map(spec)
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    assert plan[0].target is not None
    assert plan[2].target is not None
    plaza = obj.capture_commands(plan[0])[0]
    bunker = obj.cache_commands("stage_bunker")[0]
    rear = obj.capture_commands(plan[2])[0]
    bots = [
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [
                *act.bot_lines(1, 1),
                *bots,
                "Gamerules: entering state 'GR_STATE_RND_RUNNING'",
                started(0),
            ],
            "responses": {
                plaza: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                bunker: [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)],
                rear: [CAPTURED],
            },
        },
        replies_before_next_command=True,
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    result = act.play(acts, folder, req)
    assert result.objective_check is not None
    assert result.objective_check.stages == [
        ObjectiveStage("stage_plaza", objective_done=True, spawns_moved=True, attempt=1),
        ObjectiveStage(
            "stage_bunker",
            objective_done=True,
            spawns_moved=True,
            attempt=1,
            delay_seconds=act.TIMING.cache_interval_seconds,
        ),
        ObjectiveStage("stage_rear", objective_done=True, attempt=1),
    ]
    assert result.objective_check.passed is True
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    assert "nb_stop 1" not in sent
    check = sent[sent.index("sv_cheats 1") :]
    assert check[:6] == [
        "sv_cheats 1",
        "developer 2",
        "nb_stop 0",
        "nb_blind 1",
        "nb_player_move 0",
        "mp_restartround 1",
    ]
    assert check.index("mp_restartround 1") < check.index(plaza) < check.index(bunker) < check.index(rear)
    assert sent.index(rear) < sent.index("nb_blind 0") < sent.index("nb_player_move 1")
    assert len(result.rounds) == 1


def test_the_timed_round_loads_the_map_again_when_the_check_ended_the_game(tmp_path: Path) -> None:
    spec = _first()
    built = build_map(spec)
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    assert plan[0].target is not None
    assert plan[2].target is not None
    plaza = obj.capture_commands(plan[0])[0]
    bunker = obj.cache_commands("stage_bunker")[0]
    rear = obj.capture_commands(plan[2])[0]
    running = "Gamerules: entering state 'GR_STATE_RND_RUNNING'"
    round_win = 'L 01/02/2030 - 10:00:00: Team "#Team_Security" triggered "Round_Win"'
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [
                *act.bot_lines(1, 1),
                connected("BOT I", 40),
                joined("BOT I", 40, "Insurgent"),
                connected("BOT S", 41),
                joined("BOT S", 41, "Security"),
                running,
                started(0),
            ],
            "responses": {
                plaza: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                bunker: [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)],
                # The last stage ends the game; a finished game ignores mp_restartround.
                # The capture line comes last: the worker reads until it, so the lines that end the game
                # are read before it, however long the worker's reply window is.
                rear: [round_win, "Gamerules: entering state 'GR_STATE_GAME_OVER'", CAPTURED],
                f"changelevel {act.MAP}": [
                    connected("BOT I2", 50),
                    joined("BOT I2", 50, "Insurgent"),
                    connected("BOT S2", 51),
                    joined("BOT S2", 51, "Security"),
                    running,
                    *[act.TICK_LINE] * act.TICKS_PAST_NO_BOTS_LIMIT,
                ],
            },
        },
        replies_before_next_command=True,
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    result = act.play(acts, folder, req)
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    after_check = sent[sent.index(rear) :]
    assert f"changelevel {act.MAP}" in after_check
    assert "mp_restartround 1" in after_check[after_check.index(f"changelevel {act.MAP}") :]
    assert after_check.index("nb_blind 0") < after_check.index(f"changelevel {act.MAP}")
    assert len(result.rounds) == 1
    assert result.status == "ok"


def test_the_timed_round_loads_the_map_again_when_the_game_is_still_in_its_post_round_state(tmp_path: Path) -> None:
    spec = _first()
    built = build_map(spec)
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    assert plan[0].target is not None
    assert plan[2].target is not None
    plaza = obj.capture_commands(plan[0])[0]
    bunker = obj.cache_commands("stage_bunker")[0]
    rear = obj.capture_commands(plan[2])[0]
    running = "Gamerules: entering state 'GR_STATE_RND_RUNNING'"
    round_win = 'L 01/02/2030 - 10:00:00: Team "#Team_Security" triggered "Round_Win"'
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [
                *act.bot_lines(1, 1),
                connected("BOT I", 40),
                joined("BOT I", 40, "Insurgent"),
                connected("BOT S", 41),
                joined("BOT S", 41, "Security"),
                running,
                started(0),
            ],
            "responses": {
                plaza: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                bunker: [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)],
                # The last stage ends the game; a finished game ignores mp_restartround.
                # The game-over state only comes a minute later; the post-round state is all the worker sees.
                # The capture line comes last: the worker reads until it, so the lines that end the game
                # are read before it, however long the worker's reply window is.
                rear: [round_win, "Gamerules: entering state 'GR_STATE_POSTROUND'", CAPTURED],
                f"changelevel {act.MAP}": [
                    connected("BOT I2", 50),
                    joined("BOT I2", 50, "Insurgent"),
                    connected("BOT S2", 51),
                    joined("BOT S2", 51, "Security"),
                    running,
                    *[act.TICK_LINE] * act.TICKS_PAST_NO_BOTS_LIMIT,
                ],
            },
        },
        replies_before_next_command=True,
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    result = act.play(acts, folder, req)
    sent = (tmp_path / "server" / "stdin.txt").read_text().splitlines()
    after_check = sent[sent.index(rear) :]
    assert f"changelevel {act.MAP}" in after_check
    assert "mp_restartround 1" in after_check[after_check.index(f"changelevel {act.MAP}") :]
    assert after_check.index("nb_blind 0") < after_check.index(f"changelevel {act.MAP}")
    assert len(result.rounds) == 1
    assert result.status == "ok"


def test_bots_of_the_check_do_not_count_as_joined_after_the_map_is_loaded_again(tmp_path: Path) -> None:
    built = _first_built()
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    assert plan[0].target is not None
    assert plan[2].target is not None
    plaza = obj.capture_commands(plan[0])[0]
    bunker = obj.cache_commands("stage_bunker")[0]
    rear = obj.capture_commands(plan[2])[0]
    running = "Gamerules: entering state 'GR_STATE_RND_RUNNING'"
    round_win = 'L 01/02/2030 - 10:00:00: Team "#Team_Security" triggered "Round_Win"'
    first_round = [
        *act.bot_lines(1, 1),
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
        running,
        started(0),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": first_round,
            # The recipe after the reload (the third restart) brings no bot.
            "round_after_restart": [first_round, *[["console noise", act.TICK_LINE]] * 8],
            "responses": {
                plaza: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                bunker: [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)],
                # The capture line comes last: the worker reads until it, so the lines that end the game
                # are read before it, however long the worker's reply window is.
                rear: [round_win, "Gamerules: entering state 'GR_STATE_GAME_OVER'", CAPTURED],
                # The reloaded map gets no bot: the old joins must not stand in for it.
                f"changelevel {act.MAP}": [running, *[act.TICK_LINE] * act.TICKS_PAST_NO_BOTS_LIMIT],
            },
        },
        replies_before_next_command=True,
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    result = act.play(acts, folder, req)
    assert result.status == "bot_round_failed"
    assert any("after the map was loaded again" in error for error in result.errors)


def test_the_worker_stops_at_a_cache_whose_explosion_logs_no_destroyed_line(tmp_path: Path) -> None:
    spec = _first()
    built = build_map(spec)
    plaza = obj.stage_plan(built.script, built.vmf, built.name)[0]
    assert plaza.target is not None
    capture = obj.capture_commands(plaza)[0]
    bots = [
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [
                *act.bot_lines(1, 1),
                *bots,
                "Gamerules: entering state 'GR_STATE_RND_RUNNING'",
                started(0),
            ],
            "responses": {
                capture: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                # The explosion logs nothing; the server's clock runs past the stage's wait.
                obj.cache_commands("stage_bunker")[0]: [act.TICK_LINE] * STAGE_TICKS,
            },
        },
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    result = act.play(acts, folder, req)
    assert result.objective_check is not None
    assert result.objective_check.stages == [
        ObjectiveStage("stage_plaza", objective_done=True, spawns_moved=True, attempt=1),
        ObjectiveStage(
            "stage_bunker",
            objective_done=False,
            attempt=act.TIMING.cache_attempts,
            delay_seconds=act.TIMING.cache_attempts * act.TIMING.cache_interval_seconds,
        ),
        ObjectiveStage("stage_rear", objective_done=False, not_attempted="earlier_stage_failed"),
    ]
    assert result.objective_check.passed is False


def test_the_explosion_is_sent_only_after_the_stage_start_line_and_one_interval(tmp_path: Path) -> None:
    folder, _ = _check_round(tmp_path, {})
    console = (folder / pt.ROUND_CONSOLE).read_text(encoding="utf-8").splitlines()
    started_at = console.index(started(1))
    boom = obj.cache_commands("stage_bunker")[0]
    sent_at = next(i for i, ln in enumerate(console) if ln.endswith(f"{pt.SENT_MARKER} {boom}"))
    assert started_at < sent_at
    stamps = _stamped(folder)
    first = next(t for t, c in stamps if c == boom)
    capture_sent = next(t for t, c in stamps if c.startswith("mapgen_teleport"))
    assert (first - capture_sent).total_seconds() >= act.TIMING.cache_interval_seconds


def test_a_cache_turns_developer_on_when_its_stage_starts(tmp_path: Path) -> None:
    folder, _ = _check_round(tmp_path, {})
    sent = [c for _, c in _stamped(folder)]
    boom = obj.cache_commands("stage_bunker")[0]
    teleport = next(i for i, c in enumerate(sent) if c.startswith("mapgen_teleport"))
    assert sent.count("developer 2") == 2
    assert teleport < sent.index("developer 2", teleport) < sent.index(boom)


def test_a_destroyed_cache_records_the_attempt_and_the_delay_after_the_stage_start(tmp_path: Path) -> None:
    boom = obj.cache_commands("stage_bunker")[0]
    built = _first_built()
    rear = obj.stage_plan(built.script, built.vmf, built.name)[2]
    assert rear.target is not None
    # The last stage gets no reply; the server's clock runs past its wait so the check ends.
    ticks = {obj.capture_commands(rear)[0]: [act.TICK_LINE] * STAGE_TICKS}
    responses = {boom: [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)], **ticks}
    _, _, result = _check_round_result(tmp_path, responses)
    assert result.objective_check is not None
    summary = result.objective_check.stages
    assert summary[1].attempt == 1
    assert summary[1].delay_seconds == act.TIMING.cache_interval_seconds
    assert summary[1].developer_lines == []


def test_the_cache_is_damaged_through_the_plugin_command_named_after_the_stage() -> None:
    assert obj.cache_commands("stage_bunker") == ["mapgen_damage_cache stage_bunker"]


def test_a_cache_that_survives_every_attempt_records_the_last_attempt_and_the_lines_of_the_attempts(
    tmp_path: Path,
) -> None:
    command = obj.cache_commands("stage_bunker")[0]
    line = (
        "L 01/02/2030 - 10:00:00: mapgen_telemetry damage_cache stage=stage_bunker phase=before health=100 takedamage=2"
    )
    _, _, result = _check_round_result(tmp_path, {command: [line, *[act.TICK_LINE] * STAGE_TICKS]})
    assert result.objective_check is not None
    stage = result.objective_check.stages[1]
    assert stage.objective_done is False
    assert stage.attempt == act.TIMING.cache_attempts
    assert stage.delay_seconds == act.TIMING.cache_attempts * act.TIMING.cache_interval_seconds
    # The fake server answers the command once; later attempts print nothing.
    assert stage.developer_lines == [f"attempt 1: {line}"]


def test_a_damage_reply_that_comes_after_every_attempt_keeps_the_last_attempt_prefix(tmp_path: Path) -> None:
    command = obj.cache_commands("stage_bunker")[0]
    line = (
        "L 01/02/2030 - 10:00:00: mapgen_telemetry damage_cache stage=stage_bunker phase=before health=100 takedamage=2"
    )
    # The server answers only once the last attempt is sent, so no earlier attempt can own the reply.
    _, _, result = _check_round_result(
        tmp_path,
        {command: [line, *[act.TICK_LINE] * STAGE_TICKS]},
        reply_after_count={command: act.TIMING.cache_attempts},
        reply_delay={command: 0.3},
    )
    assert result.objective_check is not None
    stage = result.objective_check.stages[1]
    assert stage.developer_lines == [f"attempt {act.TIMING.cache_attempts}: {line}"]


def test_a_damage_reply_that_comes_between_two_attempts_belongs_to_the_attempt_before(tmp_path: Path) -> None:
    command = obj.cache_commands("stage_bunker")[0]
    line = (
        "L 01/02/2030 - 10:00:00: mapgen_telemetry damage_cache stage=stage_bunker phase=before health=100 takedamage=2"
    )
    # The server releases the reply once the first attempt is sent, and the wait before the second send is
    # far longer than any stall, so the reply always lands before the second send and never after it.
    _, _, result = _check_round_result(
        tmp_path,
        {command: [line, *[act.TICK_LINE] * STAGE_TICKS]},
        reply_after_count={command: 1},
        cache_interval_seconds=1.0,
        cache_attempts=2,
    )
    assert result.objective_check is not None
    assert result.objective_check.stages[1].developer_lines == [f"attempt 1: {line}"]


def test_a_cache_whose_destroyed_line_never_comes_is_fired_nine_times_one_interval_apart_then_fails(
    tmp_path: Path,
) -> None:
    folder, _ = _check_round(tmp_path, {})
    boom = obj.cache_commands("stage_bunker")[0]
    fired = [t for t, c in _stamped(folder) if c == boom]
    assert len(fired) == act.TIMING.cache_attempts == 9
    gaps = [(b - a).total_seconds() for a, b in itertools.pairwise(fired)]
    assert all(g >= act.TIMING.cache_interval_seconds for g in gaps)


def test_damage_lines_of_another_stage_are_not_recorded_for_a_cache() -> None:
    lines = [
        "L x: mapgen_telemetry damage_cache stage=stage_bunker phase=before health=5",
        "L x: mapgen_telemetry damage_cache stage=stage_bunker_two phase=before health=5",
    ]
    assert obj.attempt_lines(lines, "stage_bunker", 3) == [f"attempt 3: {lines[0]}"]


def test_a_failed_cache_keeps_the_developer_lines_that_name_the_explosion_and_the_cache() -> None:
    plan = [
        obj.StagePlan("stage_bunker", "cache", None, "spawnzone_1"),
        obj.StagePlan("stage_rear", "capture", (0.0, 0.0, 0.0), "spawnzone_2"),
    ]
    lines = [
        "noise",
        "  input boom_stage_bunker.Explode(): 1.00",
        "cache_stage_bunker take damage",
        "boom_stage_rear.Explode()",
    ]
    result = obj.stage_result(plan, 0, lines)
    assert result == ObjectiveStage(
        "stage_bunker",
        objective_done=False,
        developer_lines=["input boom_stage_bunker.Explode(): 1.00", "cache_stage_bunker take damage"],
    )


def test_a_cache_is_not_fired_again_once_its_destroyed_line_is_logged(tmp_path: Path) -> None:
    boom = obj.cache_commands("stage_bunker")[0]
    built = _first_built()
    rear = obj.stage_plan(built.script, built.vmf, built.name)[2]
    assert rear.target is not None
    # The last stage gets no reply; the server's clock runs past its wait so the check ends.
    ticks = {obj.capture_commands(rear)[0]: [act.TICK_LINE] * STAGE_TICKS}
    # A loaded machine can be slow to hand the reply to the worker; the read after the send must still get it,
    # or the worker takes the silence for a miss and fires again.
    folder, _, _ = _check_round_result(
        tmp_path,
        {boom: [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)], **ticks},
        ordered=True,
        reply_seconds=0.1,
    )
    assert [c for _, c in _stamped(folder)].count(boom) == 1


def test_without_the_option_the_worker_sends_no_check_and_records_none(tmp_path: Path) -> None:
    acts, folder = act.server_setup(tmp_path, {"round": act.bot_lines(1, 1)})
    result = act.play(acts, folder, act.request())
    assert result.objective_check is None
    assert "nb_blind 1" not in (tmp_path / "server" / "stdin.txt").read_text().splitlines()


def _stamped(folder: Path) -> list[tuple[datetime.datetime, str]]:
    sent = []
    for line in (folder / pt.ROUND_CONSOLE).read_text(encoding="utf-8").splitlines():
        stamp, marker, command = line.partition(f" {pt.SENT_MARKER} ")
        if marker:
            sent.append((datetime.datetime.fromisoformat(stamp), command))
    return sent


def _check_round(
    tmp_path: Path, responses: dict[str, list[str]], rounds: int = 1, ordered: bool = False
) -> tuple[Path, str]:
    folder, capture, _ = _check_round_result(tmp_path, responses, rounds, ordered)
    return folder, capture


def _check_round_result(
    tmp_path: Path,
    responses: dict[str, list[str]],
    rounds: int = 1,
    ordered: bool = False,
    *,
    reply_after_count: dict[str, int] | None = None,
    reply_delay: dict[str, float] | None = None,
    cheats_wait_seconds: float | None = None,
    reply_seconds: float | None = None,
    cache_interval_seconds: float | None = None,
    cache_attempts: int | None = None,
) -> tuple[Path, str, PlaytestResult]:
    built = _first_built()
    plaza = obj.stage_plan(built.script, built.vmf, built.name)[0]
    assert plaza.target is not None
    capture = obj.capture_commands(plaza)[0]
    bots = [
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [
                *act.bot_lines(1, 1),
                *bots,
                "Gamerules: entering state 'GR_STATE_RND_RUNNING'",
                started(0),
            ],
            "responses": {
                capture: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                # The cache stage that follows does nothing; the server's clock runs past its wait.
                obj.cache_commands("stage_bunker")[0]: [act.TICK_LINE] * STAGE_TICKS,
                **responses,
            },
            "reply_after_count": reply_after_count or {},
            "reply_delay": reply_delay or {},
        },
        replies_before_next_command=ordered,
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    if cheats_wait_seconds is not None:
        acts.round_timing = replace(acts.round_timing, cheats_wait_seconds=cheats_wait_seconds)
    if reply_seconds is not None:
        acts.round_timing = replace(acts.round_timing, reply_seconds=reply_seconds)
    if cache_interval_seconds is not None:
        acts.round_timing = replace(acts.round_timing, cache_interval_seconds=cache_interval_seconds)
    if cache_attempts is not None:
        acts.round_timing = replace(acts.round_timing, cache_attempts=cache_attempts)
    req = act.request(rounds=rounds)
    req.objective_check = True
    return folder, capture, act.play(acts, folder, req)


def test_cheat_commands_wait_for_the_server_to_confirm_sv_cheats(tmp_path: Path) -> None:
    # A fallback far longer than any CI stall: a gap below half of it can only mean the confirmation ended the wait.
    fallback = 60.0
    folder, _, _ = _check_round_result(tmp_path, {"sv_cheats 1": ['"sv_cheats" = "1"']}, cheats_wait_seconds=fallback)
    text = (folder / pt.ROUND_CONSOLE).read_text(encoding="utf-8").splitlines()
    confirmed = text.index('"sv_cheats" = "1"')
    first_cheat = next(i for i, ln in enumerate(text) if ln.endswith(f"{pt.SENT_MARKER} developer 2"))
    assert confirmed < first_cheat
    stamps = {c: t for t, c in reversed(_stamped(folder))}
    assert (stamps["developer 2"] - stamps["sv_cheats 1"]).total_seconds() < fallback / 2


def test_cheat_commands_go_out_after_the_fallback_wait_when_the_server_is_silent(tmp_path: Path) -> None:
    folder, _ = _check_round(tmp_path, {})
    stamps = {c: t for t, c in reversed(_stamped(folder))}
    waited = (stamps["developer 2"] - stamps["sv_cheats 1"]).total_seconds()
    assert waited >= act.TIMING.cheats_wait_seconds


def test_bots_are_moved_only_after_spawn_protection_ends(tmp_path: Path) -> None:
    folder, capture = _check_round(tmp_path, {"sv_cheats 1": ['"sv_cheats" = "1"']})
    stamps = {c: t for t, c in reversed(_stamped(folder))}
    waited = (stamps[capture] - stamps["mp_restartround 1"]).total_seconds()
    assert waited >= act.TIMING.spawn_protection_seconds


def test_the_servers_reply_to_a_command_is_in_the_console_log_right_after_it(tmp_path: Path) -> None:
    folder, _ = _check_round(tmp_path, {"nb_blind 1": ["reply to nb_blind"]}, ordered=True)
    text = (folder / pt.ROUND_CONSOLE).read_text(encoding="utf-8").splitlines()
    at = next(i for i, ln in enumerate(text) if ln.endswith(f"{pt.SENT_MARKER} nb_blind 1"))
    assert text[at + 1] == "reply to nb_blind"


def test_a_sv_cheats_reply_is_recognised() -> None:
    assert obj.cheats_confirmed('"sv_cheats" = "1"')
    assert not obj.cheats_confirmed('"sv_cheats" = "0"')
    assert not obj.cheats_confirmed("sv_cheats 1")


def test_the_check_runs_once_on_the_first_round_server_and_not_on_the_others(tmp_path: Path) -> None:
    folder, _ = _check_round(tmp_path, {}, rounds=2)
    sent = f"{pt.SENT_MARKER} {obj.CHEATS_COMMAND}"
    assert sent in (folder / pt.ROUND_CONSOLE).read_text(encoding="utf-8")
    assert sent not in (folder / pt.round_file(pt.ROUND_CONSOLE, 2)).read_text(encoding="utf-8")


def _three_round_check(tmp_path: Path, responses_for_cache: list[str], director: bool = False) -> PlaytestResult:
    built = _first_built()
    plan = obj.stage_plan(built.script, built.vmf, built.name)
    assert plan[0].target is not None
    assert plan[2].target is not None
    capture = obj.capture_commands(plan[0])[0]
    rear = obj.capture_commands(plan[2])[0]
    bots = [
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [*act.bot_lines(1, 1), *bots, "Gamerules: entering state 'GR_STATE_RND_RUNNING'", started(0)],
            "responses": {
                capture: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                obj.cache_commands("stage_bunker")[0]: responses_for_cache,
                rear: [CAPTURED],
            },
        },
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request(rounds=3)
    req.objective_check = True
    req.director = director
    plugins = tmp_path / "server" / pt.GAME / pt.SOURCEMOD_PLUGINS
    (plugins / "disabled").mkdir(parents=True)
    (plugins / pt.DIRECTOR_PLUGIN).write_bytes(b"plugin")
    (plugins / "disabled" / pt.DIRECTOR_PLUGIN).write_bytes(b"plugin")
    return act.play(acts, folder, req)


def test_a_failed_check_plays_no_rounds_and_says_why(tmp_path: Path) -> None:
    result = _three_round_check(tmp_path, [act.TICK_LINE] * STAGE_TICKS)
    assert result.status == "objective_check_failed"
    assert result.rounds == []
    assert result.objective_check is not None
    assert result.objective_check.passed is False
    assert "rounds were skipped" in result.errors[-1]
    assert not (tmp_path / "server" / pt.ROUND_CLONE_DIR).exists()


def test_a_passing_check_still_plays_every_round(tmp_path: Path) -> None:
    result = _three_round_check(tmp_path, [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)])
    assert result.objective_check is not None
    assert result.objective_check.stages[1].objective_done is True
    assert result.status != "objective_check_failed"
    assert len(result.rounds) == 3


def _scaled_check(tmp_path: Path, timescale: int) -> Path:
    built = _first_built()
    plaza = obj.stage_plan(built.script, built.vmf, built.name)[0]
    assert plaza.target is not None
    capture = obj.capture_commands(plaza)[0]
    bots = [
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [*act.bot_lines(1, 1), *bots, "Gamerules: entering state 'GR_STATE_RND_RUNNING'", started(0)],
            "ticks": 40,
            "responses": {
                capture: [CAPTURED, *moved("spawnzone_1", "spawnzone_2"), started(1)],
                obj.cache_commands("stage_bunker")[0]: [act.TICK_LINE] * STAGE_TICKS,
            },
        },
    )
    acts.round_timing = replace(act.TIMING, spawn_protection_seconds=0.4)
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    req.timescale = timescale
    act.play(acts, folder, req)
    return folder


def test_the_check_sets_the_timescale_before_its_first_teleport(tmp_path: Path) -> None:
    sent = [c for _, c in _stamped(_scaled_check(tmp_path, 4))]
    first_teleport = next(i for i, c in enumerate(sent) if c.startswith("mapgen_teleport"))
    assert "host_timescale 4" in sent[:first_teleport]


def test_the_check_shortens_the_spawn_protection_wait_by_the_timescale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits: list[float] = []
    real = BuildActivities._read_for

    async def spy(con: Any, seconds: float, until: Any = None) -> None:
        waits.append(seconds)
        await real(con, seconds, until)

    monkeypatch.setattr(BuildActivities, "_read_for", staticmethod(spy))
    _scaled_check(tmp_path, 4)
    # The first wait of the check is the spawn protection: 0.4 game seconds at timescale 4 are 0.1 wall seconds.
    assert 0.1 in waits
    assert 0.4 not in waits


def test_the_check_at_timescale_1_sends_no_timescale_command_and_waits_the_full_time(tmp_path: Path) -> None:
    stamps = _stamped(_scaled_check(tmp_path, 1))
    assert not any(c.startswith("host_timescale") for _, c in stamps)
    restart = next(t for t, c in stamps if c == "mp_restartround 1")
    teleport = next(t for t, c in stamps if c.startswith("mapgen_teleport"))
    assert (teleport - restart).total_seconds() >= 0.4


PASSING_CACHE = [DESTROYED_1, *moved("spawnzone_2", "spawnzone_3"), started(2)]


def _sent(tmp_path: Path) -> list[str]:
    return (tmp_path / "server" / "stdin.txt").read_text().splitlines()


def test_the_director_is_loaded_after_the_check_passes_and_before_the_round_restarts(tmp_path: Path) -> None:
    _three_round_check(tmp_path, PASSING_CACHE, director=True)
    sent = _sent(tmp_path)
    assert sent.count(pt.DIRECTOR_LOAD_COMMAND) == 1
    load = sent.index(pt.DIRECTOR_LOAD_COMMAND)
    assert sent.index(obj.CHEATS_COMMAND) < load
    assert "mp_restartround 1" in sent[load:]


def test_round_one_starts_without_the_director_plugin_and_the_other_rounds_with_it(tmp_path: Path) -> None:
    _three_round_check(tmp_path, PASSING_CACHE, director=True)
    root = tmp_path / "server"
    assert not (root / pt.GAME / pt.SOURCEMOD_PLUGINS / pt.DIRECTOR_PLUGIN).exists()
    assert (root / pt.GAME / pt.SOURCEMOD_PLUGINS / "disabled" / pt.DIRECTOR_PLUGIN).is_file()


def test_the_other_rounds_keep_the_director_plugin_from_the_start(tmp_path: Path) -> None:
    seen: list[bool] = []
    real = pt.remove_round_clones

    def spy(root: Path) -> None:
        for number in (2, 3):
            plugin = root / pt.ROUND_CLONE_DIR / str(number) / pt.GAME / pt.SOURCEMOD_PLUGINS / pt.DIRECTOR_PLUGIN
            seen.append(plugin.is_file())
        real(root)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pt, "remove_round_clones", spy)
        _three_round_check(tmp_path, PASSING_CACHE, director=True)
    assert seen == [True, True]


def test_a_failed_check_sends_no_director_load_command(tmp_path: Path) -> None:
    _three_round_check(tmp_path, [act.TICK_LINE] * STAGE_TICKS, director=True)
    assert pt.DIRECTOR_LOAD_COMMAND not in _sent(tmp_path)


def test_a_build_without_the_director_sends_no_load_command(tmp_path: Path) -> None:
    _three_round_check(tmp_path, PASSING_CACHE)
    assert pt.DIRECTOR_LOAD_COMMAND not in _sent(tmp_path)


STATE_LINES = [
    "L 12/02/2026 - 00:57:30: mapgen_telemetry objective_state active=2 num=3",
    "L 12/02/2026 - 00:57:30: mapgen_telemetry objective_state cp=2 type=-1 owner=3 pos=5088.0 1040.0 64.0",
]


def test_a_failed_capture_records_the_objective_state_the_plugin_reports(tmp_path: Path) -> None:
    unrelated = "L 12/02/2026 - 00:57:30: mapgen_telemetry pos uid=4 team=3 x=1.0 y=2.0 z=0.0 t=85.09"
    _, _, result = _check_round_result(
        tmp_path,
        {
            _first_capture_command(): [unrelated, *[act.TICK_LINE] * STAGE_TICKS],
            obj.STATE_COMMAND: STATE_LINES,
        },
    )
    assert result.objective_check is not None
    stage = result.objective_check.stages[0]
    assert stage.objective_done is False
    assert stage.developer_lines == [ln.split(": ", 1)[1] for ln in STATE_LINES]


def test_the_teleport_report_names_each_insurgent_removed_from_the_zone() -> None:
    lines = [
        "L 01/02/2030 - 10:00:00: mapgen_telemetry cleared uid=5 team=3 x=1376.0 y=2608.0 z=0.0",
        "L 01/02/2030 - 10:00:00: mapgen_telemetry teleported uid=8 team=2 x=1.0 y=2.0 z=16.0",
    ]
    report = obj.teleport_report(lines, (1.0, 2.0, 64.0))
    assert "teleport uid=5: Insurgent removed from the zone" in report
    assert "teleport uid=8: teleported" in report
    # A removed Insurgent alone is not a reply to the teleport.
    assert "teleport: no reply" in obj.teleport_report(lines[:1], (1.0, 2.0, 64.0))


def test_the_plugin_capture_line_completes_a_stage_whose_capture_ends_the_round() -> None:
    plan = [
        obj.StagePlan("a", "cache", None, "spawnzone_1"),
        obj.StagePlan("b", "capture", (0.0, 0.0, 64.0), "spawnzone_2", 64.0),
    ]
    ended = [
        "L 01/02/2030 - 10:00:00: mapgen_telemetry captured i=1 team=2 t=95.54",
        "L 01/02/2030 - 10:00:00: mapgen_telemetry stage_end i=2 reason=round_end",
    ]
    assert obj.stage_result(plan, 1, ended).objective_done is True
    assert obj.stage_result(plan, 1, ended[1:]).objective_done is False
    # A capture of another stage, or by the other team, is not this stage's.
    other = ["L 01/02/2030 - 10:00:00: mapgen_telemetry captured i=0 team=2 t=9.0"]
    assert obj.stage_result(plan, 1, other).objective_done is False
    insurgents = ["L 01/02/2030 - 10:00:00: mapgen_telemetry captured i=1 team=3 t=9.0"]
    assert obj.stage_result(plan, 1, insurgents).objective_done is False


def test_a_completed_capture_asks_for_no_objective_state(tmp_path: Path) -> None:
    folder, _ = _check_round(tmp_path, {})
    assert obj.STATE_COMMAND not in [c for _, c in _stamped(folder)]


def test_state_lines_keep_only_the_plugin_state_lines() -> None:
    other = "L 12/02/2026 - 00:57:30: mapgen_telemetry pos uid=4 team=3 x=1.0 y=2.0 z=0.0 t=85.09"
    assert obj.state_lines([other, *STATE_LINES, "noise"]) == [ln.split(": ", 1)[1] for ln in STATE_LINES]


def _first_plan_inputs() -> tuple[str, str, str]:
    built = _first_built()
    return built.script, built.vmf, built.name


def _first_capture_command() -> str:
    built = _first_built()
    return obj.capture_commands(obj.stage_plan(built.script, built.vmf, built.name)[0])[0]


def _plan(count: int) -> list[obj.StagePlan]:
    return [obj.StagePlan(f"s{i}", "capture", (0.0, 0.0, 0.0), f"z{i}", 64.0) for i in range(1, count + 1)]


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_the_budget_gives_every_stage_the_same_allowance_however_long_the_plan(scale: int) -> None:
    one = obj.check_budget_seconds(_plan(1), 120.0, 32.0, scale)
    assert one == (120.0 + 32.0) / scale
    for count in (2, 3, 5, 6):
        assert obj.check_budget_seconds(_plan(count), 120.0, 32.0, scale) == count * one


def test_a_cache_stage_allowance_has_no_spawn_protection_wait() -> None:
    cache = obj.StagePlan("c", "cache", None, "z")
    assert obj.stage_allowance_seconds(cache, 120.0, 32.0, 4) == 30.0


def test_stages_after_a_stop_carry_the_reason_they_were_not_attempted() -> None:
    stages = obj.unattempted(_plan(4), 2, "budget_used_up")
    assert [(s.stage, s.objective_done, s.not_attempted) for s in stages] == [
        ("s3", False, "budget_used_up"),
        ("s4", False, "budget_used_up"),
    ]
    assert obj.unattempted(_plan(2), 2, "game_over") == []


def _captured_by_plugin(stage: int) -> list[str]:
    return [
        f"L 01/02/2030 - 10:00:00: mapgen_telemetry captured i={stage} team=2 t=243.68",
        f"L 01/02/2030 - 10:00:00: mapgen_telemetry stage_end i={stage} reason=captured",
        started(stage + 1),
        f"L 01/02/2030 - 10:00:00: mapgen_telemetry stage_end i={stage + 1} reason=round_end",
    ]


def _capture_plan(count: int) -> list[obj.StagePlan]:
    return _mixed_plan(["capture"] * count)


def _mixed_plan(kinds: list[str]) -> list[obj.StagePlan]:
    return [
        obj.StagePlan(f"stage_{i}", "cache", None, f"spawnzone_{i}")
        if kind == "cache"
        else obj.StagePlan(f"stage_{i}", "capture", (100.0 * i, 0.0, 64.0), f"spawnzone_{i}", 64.0)
        for i, kind in enumerate(kinds, start=1)
    ]


def _late_last_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int, kinds: list[str] | None = None
) -> tuple[list[obj.StagePlan], PlaytestResult]:
    """A check whose last capture reaches the console after the objective-state request."""
    plan = _mixed_plan(kinds) if kinds is not None else _capture_plan(count)
    count = len(plan)
    monkeypatch.setattr(obj, "stage_plan", lambda *_args: plan)
    responses: dict[str, list[str]] = {}
    for i, stage in enumerate(plan[:-1]):
        done = (
            [f"L 01/02/2030 - 10:00:00: mapgen_telemetry destroyed i={i} team=2 t=12.00"]
            if stage.kind == "cache"
            else [CAPTURED]
        )
        command = obj.cache_commands(stage.stage)[0] if stage.kind == "cache" else obj.capture_commands(stage)[0]
        responses[command] = [*done, *moved(stage.zone, plan[i + 1].zone), started(i + 1)]
    responses[obj.capture_commands(plan[-1])[0]] = [act.TICK_LINE] * STAGE_TICKS
    responses[obj.STATE_COMMAND] = _captured_by_plugin(count - 1)
    built = _first_built()
    bots = [
        connected("BOT I", 40),
        joined("BOT I", 40, "Insurgent"),
        connected("BOT S", 41),
        joined("BOT S", 41, "Security"),
    ]
    acts, folder = act.server_setup(
        tmp_path,
        {
            "round": [*act.bot_lines(1, 1), *bots, "Gamerules: entering state 'GR_STATE_RND_RUNNING'", started(0)],
            "responses": responses,
        },
    )
    (folder / f"{act.MAP}.txt").write_text(built.script, encoding="utf-8")
    (folder / f"{act.MAP}.vmf").write_text(built.vmf, encoding="utf-8")
    req = act.request()
    req.objective_check = True
    return plan, act.play(acts, folder, req)


@pytest.mark.parametrize("count", [3, 4, 5])
def test_the_last_capture_counts_when_its_lines_reach_the_console_after_the_state_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    plan, result = _late_last_capture(tmp_path, monkeypatch, count)
    assert result.objective_check is not None
    last = result.objective_check.stages[-1]
    assert (last.stage, last.objective_done) == (plan[-1].stage, True)
    assert result.objective_check.passed is True


def test_the_last_capture_counts_after_a_cache_stage_on_a_four_stage_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, result = _late_last_capture(tmp_path, monkeypatch, 4, ["cache", "capture", "cache", "capture"])
    assert result.objective_check is not None
    assert [s.objective_done for s in result.objective_check.stages] == [True] * 4
    assert result.objective_check.stages[-1].stage == plan[-1].stage
    assert result.objective_check.passed is True


def test_every_stage_of_the_check_has_an_attempt_or_a_reason_it_was_not_attempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, result = _late_last_capture(tmp_path, monkeypatch, 5)
    assert result.objective_check is not None
    for stage in result.objective_check.stages:
        assert (stage.attempt is None) != (stage.not_attempted is None), stage


def test_a_stage_or_team_of_thousands_of_digits_is_skipped() -> None:
    huge = "9" * 5000
    for pattern, line in [
        (obj._DESTROYED, f"L 12/01/2026 - 12:53:51: mapgen_telemetry destroyed i={huge}"),
        (obj._TELEPORTED, f"mapgen_telemetry teleported uid=1 team={huge}"),
        (obj._ZONE, f"[ins_spawnzone] 'z' enabled for team {huge}."),
    ]:
        assert pattern.search(line) is None
