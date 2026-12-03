"""The scripted objective check: the stage plan, the console commands and the reading of their effect.

With ``developer 2`` on, the game prints a line each time it turns a spawn zone on or off
(``[ins_spawnzone] 'spawnzone_2' enabled for team 2. ...``) and logs ``triggered "obj_captured"``
when Security takes a point. ``ent_dump`` shows no enabled state for a spawn zone, so those lines
are the only record of the spawns moving. A capture is done by blinding the bots and moving every
live Security bot into the zone with one ``mapgen_teleport x y z`` command, a server command of
the ``mapgen_telemetry`` plugin (``setpos_player`` does nothing on a dedicated server, which has no command
client). The plugin picks the live Security bots itself, spreads them on a ring
and logs ``teleported uid=<id> team=<team> ...`` for each, and the next ``pos``
sample of each bot says whether it is in the zone; ``teleport_report`` turns both into log lines.
A cache is destroyed by
the plugin's ``mapgen_damage_cache <stage>`` command (blast damage through SDKHooks), only after the plugin
logs ``stage_start`` for the stage and a short delay: damage sent while the server still sets the stage up
does nothing. A cache stage is done when the telemetry plugin logs ``destroyed`` for it, also for the last stage.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

from srctools import Keyvalues, Vec
from srctools.vmf import VMF

from mapgen.build.entities import explosion_name
from mapgen.build.models import ObjectiveCheck, ObjectiveStage
from mapgen.build.script import INSURGENTS, SECURITY, spawn_zone_name
from mapgen.model.mapscript import parse_map_script

StageKind = Literal["capture", "cache"]

# ``sv_cheats 1`` goes first and nothing else until the server confirms it: a cheat command sent before the
# change applies is dropped without a reply. ``START_COMMANDS`` follow: developer 2 prints the spawn-zone lines.
CHEATS_COMMAND = "sv_cheats 1"
# Bots must keep updating to touch the capture trigger, so they are never stopped (``nb_stop 1``). They are
# blinded so the defenders do not shoot the teleported bot, and held in place; the restart gives the round
# a clean first stage.
START_COMMANDS = ("developer 2", "nb_stop 0", "nb_blind 1", "nb_player_move 0", "mp_restartround 1")
# Sent again at each cache stage's start, so the console shows every input the explosion receives.
DEVELOPER_COMMAND = "developer 2"
END_COMMANDS = ("nb_blind 0", "nb_player_move 1", "developer 0")
# Starts the timed round while the game is still running; a finished game ignores it.
RESTART_COMMAND = "mp_restartround 1"
# The game states the server enters after the last stage is won: the round's end screen, then the map-vote
# screen. The game-over state comes about a minute later, so either one means the game has ended.
GAME_OVER_LINE = "GR_STATE_GAME_OVER"
POST_ROUND_LINE = "GR_STATE_POSTROUND"
GAME_ENDED_LINES = (POST_ROUND_LINE, GAME_OVER_LINE)
# The VMF writer puts a control point this far above the floor; a bot is put 16 units above the floor.
POINT_HEIGHT = 64
BOT_HEIGHT = 16
TEAMS = (SECURITY, INSURGENTS)
# A bot whose position is within this many units of the capture target counts as in the capture zone.
ZONE_RADIUS = 64.0

# The plugin's report of the game's objective bookkeeping, sent when a capture does not complete.
STATE_COMMAND = "mapgen_objective_state"

_STATE = re.compile(r"mapgen_telemetry objective_state .*")
_ZONE = re.compile(r"^\[ins_spawnzone\] '(?P<zone>[^']+)' (?P<state>enabled|disabled) for team (?P<team>\d{1,10})\.")
# The server's reply to a cvar change: ``"sv_cheats" = "1"``.
_CHEATS_ON = re.compile(r'"sv_cheats" = "1"')
_CAPTURED = re.compile(r'^L [^"]*Team "#Team_Security" triggered "obj_captured"')
# The plugin's own record of a capture; the last stage's capture ends the round, and the game's
# ``obj_captured`` line is not relied on there.
_PLUGIN_CAPTURED = re.compile(r"^L [^\"]*mapgen_telemetry captured i=(?P<stage>\d{1,10}) team=2(?:\s|$)")
_DESTROYED = re.compile(r"^L [^\"]*mapgen_telemetry destroyed i=(?P<stage>\d{1,10})(?:\s|$)")
_STAGE_START = re.compile(r"^L [^\"]*mapgen_telemetry stage_start i=(?P<stage>\d{1,10})(?:\s|$)")
_TELEPORTED = re.compile(r"mapgen_telemetry teleported uid=(?P<uid>\d{1,10}) team=(?P<team>\d{1,10})(?:\s|$)")
_CLEARED = re.compile(r"mapgen_telemetry cleared uid=(?P<uid>\d{1,10}) team=3(?:\s|$)")
_TELEPORT_FAILED = re.compile(r"mapgen_telemetry teleport_failed reason=(?P<reason>\w+)")
_POS = re.compile(
    r"mapgen_telemetry pos uid=(?P<uid>\d{1,10}) team=(?P<team>\d{1,10})"
    r" x=(?P<x>-?[\d.]+) y=(?P<y>-?[\d.]+) z=(?P<z>-?[\d.]+)"
)


@dataclass(frozen=True)
class StagePlan:
    stage: str
    kind: StageKind
    # Where a capturing bot is put: the control point's origin. ``None`` for a cache.
    target: tuple[float, float, float] | None
    zone: str
    # Half the capture zone's shorter side from the VMF; ``None`` for a cache or a zone the VMF lacks.
    zone_half: float | None = None


def stage_plan(script_text: str, vmf_text: str, map_name: str) -> list[StagePlan]:
    """The stages in play order from the map script, each with its kind and capture target from the VMF.

    A stage whose cache the script places is a cache stage; any other is a capture stage, aimed at
    its ``point_controlpoint`` in the VMF. Raises ``ValueError`` when a capture stage has no control
    point (``MapScriptError`` is one).
    """
    script = parse_map_script(script_text, map_name)
    caches = {e.get("ControlPoint") for e in script.entities if e.classname == "obj_weapon_cache"}
    points: dict[str, tuple[float, float, float]] = {}
    vmf = VMF.parse(Keyvalues.parse(vmf_text))
    halves: dict[str, float] = {}
    for zone_ent in sorted(vmf.by_class["trigger_capture_zone"], key=lambda e: e.id):
        for solid in zone_ent.solids:
            low, high = solid.get_bbox()
            half = min(high.x - low.x, high.y - low.y) / 2
            halves[zone_ent["controlpoint"]] = min(half, halves.get(zone_ent["controlpoint"], half))
    for ent in sorted(vmf.by_class["point_controlpoint"], key=lambda e: e.id):
        origin = Vec.from_str(ent["origin"])
        points.setdefault(ent["targetname"], (origin.x, origin.y, origin.z))
    plan: list[StagePlan] = []
    for index, stage in enumerate(script.control_points):
        zone = script.spawn_zones.get(index, spawn_zone_name(index))
        if stage in caches:
            plan.append(StagePlan(stage, "cache", None, zone))
        elif stage in points:
            plan.append(StagePlan(stage, "capture", points[stage], zone, halves.get(stage)))
        else:
            raise ValueError(f"stage {stage!r} has no point_controlpoint in the VMF")
    return plan


def zone_states(lines: Iterable[str]) -> dict[tuple[str, int], bool]:
    """Each spawn zone's last reported state per team, from the ``[ins_spawnzone]`` lines."""
    states: dict[tuple[str, int], bool] = {}
    for line in lines:
        m = _ZONE.match(line.strip())
        if m is not None:
            states[(m["zone"], int(m["team"]))] = m["state"] == "enabled"
    return states


def state_lines(lines: Iterable[str]) -> list[str]:
    """The ``mapgen_telemetry objective_state ...`` lines, without the game log's time prefix."""
    return [m[0] for line in lines if (m := _STATE.search(line)) is not None]


def cheats_confirmed(line: str) -> bool:
    """Whether this console line is the server saying ``sv_cheats`` is now 1."""
    return _CHEATS_ON.search(line) is not None


def captured(lines: Iterable[str], stage: int | None = None) -> bool:
    """Whether Security captured a point in these game-log lines.

    With ``stage`` (from 0), the plugin's ``captured i=<stage> team=2`` line counts too: the capture
    of the last stage ends the round, so the game may log no ``obj_captured`` for it.
    """
    for line in lines:
        if _CAPTURED.match(line):
            return True
        if stage is not None and (m := _PLUGIN_CAPTURED.match(line)) is not None and int(m["stage"]) == stage:
            return True
    return False


def destroyed(lines: Iterable[str], stage: int) -> bool:
    """Whether the telemetry plugin logged the cache of stage ``stage`` (from 0) destroyed."""
    return any((m := _DESTROYED.match(line)) is not None and int(m["stage"]) == stage for line in lines)


def stage_started(lines: Iterable[str], stage: int) -> bool:
    """Whether the telemetry plugin logged that stage ``stage`` (from 0) began."""
    return any((m := _STAGE_START.match(line)) is not None and int(m["stage"]) == stage for line in lines)


def spawns_moved(states: dict[tuple[str, int], bool], current: str, following: str) -> bool:
    """The current stage's zones are off and the next stage's zones are on, for both teams."""
    return all(states.get((following, team)) is True and states.get((current, team)) is False for team in TEAMS)


def capture_commands(stage: StagePlan) -> list[str]:
    """Move every live Security bot into the capture zone, 16 units above the floor under the point, in one command.

    The plugin picks the bots when the command runs and spreads them on a ring around the point. The ring's
    largest radius is half the zone's half-size, so a bot that drifts a little still stands in a small zone.
    """
    assert stage.target is not None
    x, y, z = (round(v) for v in stage.target)
    z += BOT_HEIGHT - POINT_HEIGHT
    if stage.zone_half is None:
        return [f"mapgen_teleport {x} {y} {z}"]
    return [f"mapgen_teleport {x} {y} {z} {round(stage.zone_half / 2)}"]


def teleport_report(lines: Iterable[str], target: tuple[float, float, float]) -> list[str]:
    """One line per Security bot the plugin moved and per bot's last ``pos`` sample: was it moved, is it in the zone.

    Insurgents the plugin removed from the zone (they would hold the capture) are listed too. Other lines
    for a player that is not on Security are ignored.
    """
    moved: set[int] = set()
    cleared: set[int] = set()
    report: list[str] = []
    last_pos: dict[int, tuple[float, float, float]] = {}
    for line in lines:
        if (m := _TELEPORTED.search(line)) is not None:
            if int(m["team"]) == 2:
                moved.add(int(m["uid"]))
        elif (m := _CLEARED.search(line)) is not None:
            cleared.add(int(m["uid"]))
        elif (m := _TELEPORT_FAILED.search(line)) is not None:
            report.append(f"teleport: failed, {m['reason']}")
        elif (m := _POS.search(line)) is not None and int(m["team"]) == 2:
            last_pos[int(m["uid"])] = (float(m["x"]), float(m["y"]), float(m["z"]))
    report.extend(f"teleport uid={uid}: teleported" for uid in sorted(moved))
    if not moved and not report:
        report.append("teleport: no reply")
    report.extend(f"teleport uid={uid}: Insurgent removed from the zone" for uid in sorted(cleared))
    tx, ty, tz = target[0], target[1], target[2] + BOT_HEIGHT - POINT_HEIGHT
    for uid in sorted(last_pos):
        x, y, z = last_pos[uid]
        inside = ((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2) ** 0.5 <= ZONE_RADIUS
        report.append(
            f"teleport uid={uid}: {'in' if inside else 'not in'} the capture zone at x={x:.1f} y={y:.1f} z={z:.1f}"
        )
    return report


@dataclass(frozen=True)
class CacheAttempts:
    """What the damage attempts on a cache did: the last attempt, its delay and every attempt's console lines."""

    attempt: int
    delay_seconds: float
    lines: list[str]
    # How many console lines were recorded when the attempts ended; later lines are late replies.
    recorded_at_end: int = 0


def cache_commands(stage: str) -> list[str]:
    """Damage the stage's cache with the ``mapgen_telemetry`` plugin's server command."""
    return [f"mapgen_damage_cache {stage}"]


def attempt_lines(lines: Iterable[str], stage: str, attempt: int) -> list[str]:
    """The console lines of one attempt that name the stage's cache, each prefixed with the attempt number."""
    return [f"attempt {attempt}: {line}" for line in cache_developer_lines(lines, stage)]


def cache_developer_lines(lines: Iterable[str], stage: str) -> list[str]:
    """Lines that name the stage's cache: its ``damage_cache`` lines, ``cache_<stage>``, ``boom_<stage>``."""
    names = (explosion_name(stage), f"cache_{stage}", f"damage_cache stage={stage} ")
    return [line.strip() for line in lines if any(name in line for name in names)]


def stage_result(plan: Sequence[StagePlan], index: int, lines: Sequence[str]) -> ObjectiveStage:
    """Stage ``index``'s result from the console lines printed since its objective command was sent."""
    stage = plan[index]
    last = index + 1 >= len(plan)
    moved = None if last else spawns_moved(zone_states(lines), stage.zone, plan[index + 1].zone)
    done = captured(lines, index) if stage.kind == "capture" else destroyed(lines, index)
    if stage.kind == "cache" and not done:
        return ObjectiveStage(
            stage=stage.stage, objective_done=False, developer_lines=cache_developer_lines(lines, stage.stage)
        )
    if not done or last:
        return ObjectiveStage(stage=stage.stage, objective_done=done)
    return ObjectiveStage(stage=stage.stage, objective_done=done, spawns_moved=moved)


def stage_allowance_seconds(stage: StagePlan, stage_seconds: float, protection_seconds: float, scale: int) -> float:
    """Wall seconds one stage may take: its game-time allowance, plus the spawn protection a capture waits out."""
    wait = protection_seconds if stage.kind == "capture" and stage.target is not None else 0.0
    return (stage_seconds + wait) / scale


def check_budget_seconds(
    plan: Sequence[StagePlan], stage_seconds: float, protection_seconds: float, scale: int
) -> float:
    """Wall seconds the whole check may take: every stage gets the same allowance, however many stages there are."""
    return sum(stage_allowance_seconds(s, stage_seconds, protection_seconds, scale) for s in plan)


def unattempted(plan: Sequence[StagePlan], first: int, reason: str) -> list[ObjectiveStage]:
    """The stages from index ``first`` on, which the check never tried, each with the reason."""
    return [ObjectiveStage(stage=s.stage, objective_done=False, not_attempted=reason) for s in plan[first:]]


def check_result(stages: list[ObjectiveStage], planned: int) -> ObjectiveCheck:
    """Passed when every planned stage ran, completed its objective and, before the last, moved the spawns."""
    passed = len(stages) == planned > 0 and all(
        s.objective_done and (s.spawns_moved is True or i == planned - 1) for i, s in enumerate(stages)
    )
    return ObjectiveCheck(stages=stages, passed=passed)
