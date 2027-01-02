"""The real ``compile``, ``playtest``, ``baseline`` and ``write_summary`` activities the worker runs.

No server state crosses activities: ``compile`` leaves the BSP in the build's
folder on the artifacts volume, and ``playtest`` starts from that file on the
pod's own server clone. A map result (a compile error, a leak, a failed
``nav_generate``, a server crash loading the map, a round without bots) raises
a non-retryable ``ApplicationError`` whose details carry the result; anything
else that goes wrong is infrastructure and raises a retryable error.

``baseline`` plays a stock map with its shipped nav. It only reads the clone's
maps folder and writes nothing but the round server's log and console files into the build folder, so no
game file reaches the artifacts.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import datetime
import functools
import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import struct
import tempfile
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import IO, Any

from rcon.source import rcon
from temporalio import activity
from temporalio.exceptions import ApplicationError

from mapgen.build import engine_check as ec
from mapgen.build import engine_damage as ed
from mapgen.build import leader_spots, telemetry
from mapgen.build import objective as obj
from mapgen.build import playtest as pt
from mapgen.build import plugin_source as ps
from mapgen.build import puppet_loadout as pl
from mapgen.build import theater as th
from mapgen.build import theater_classes as tc
from mapgen.build import theater_compare as tcmp
from mapgen.build.aim import to_json as aim_json
from mapgen.build.aim_burst import to_json as aim_burst_json
from mapgen.build.aim_range import to_json as aim_range_json
from mapgen.build.brain import (
    BrainServer,
    GameMap,
    ModelPlayers,
    attacker_brain,
    brain_port,
    brain_seed,
    recording_name,
)
from mapgen.build.compile_log import read_compile_log, spec_ids_of_faults
from mapgen.build.counterattack import missing_cases as missing_counterattacks
from mapgen.build.counterattack import read_counterattacks
from mapgen.build.counterattack import to_json as counterattack_json
from mapgen.build.measure import to_json as measure_json
from mapgen.build.models import (
    ARTIFACTS_ROOT,
    CORE_MODELS_DIR,
    ENGINE_CHECK_OPTION_KEYS,
    CompileInput,
    CompileResult,
    EngineCheckInput,
    EngineCheckResult,
    EngineRunResult,
    EngineRunStatus,
    ObjectiveCheck,
    ObjectiveStage,
    PlaytestInput,
    PlaytestResult,
    PuppetAim,
    PushCandidate,
    SummaryInput,
    builder_tag,
)
from mapgen.build.puppet_level0 import SPRINT_SPEED, AimKnobs, theater_turn_limits
from mapgen.build.puppet_stuck import Obstacle
from mapgen.build.round_rules import missing_cases, read_round_rules
from mapgen.build.round_rules import to_json as round_rules_json
from mapgen.build.summary import write_summary
from mapgen.build.view_kick import read_view_kick
from mapgen.build.view_kick import to_json as view_kick_json
from mapgen.hashing import file_sha256
from mapgen.model.mapscript import parse_map_script
from mapgen.model.nav import NavFormatError, load_nav
from mapgen.model.objectives import AreaLocator
from mapgen.sim.map import SimMap, build_sim_map
from mapgen.workerpool import trim_heap

HEARTBEAT_SECONDS = 30.0
# The aim knobs of every puppet round: the plugin settings and the brain's aim spread come from them.
# The turn rate and the aim spread are measured from human traces. `MAPGEN_HUMAN_LIMITS` can switch either off, for
# the simulator and the puppets alike (`mapgen.sim.settings.HUMAN_LIMITS_MODE`).
PUPPET_AIM_KNOBS = AimKnobs()
RCON_WAIT_SECONDS = 300.0
MAP_LOAD_SECONDS = 300.0
POLL_SECONDS = 5.0
NAV_WAIT_SECONDS = 30 * 60.0
READY_WAIT_SECONDS = 600.0
# How long the objective check waits for the round to run, and for each stage's objective.
OBJECTIVE_START_SECONDS = 120.0
OBJECTIVE_STAGE_SECONDS = 120.0
# How often a round server's peak memory (the kernel's high-water mark) is read; an exited server keeps the last read.
PEAK_SAMPLE_SECONDS = 1.0
STOP_SECONDS = 30.0
# An engine-check run is over at the plugin's last line, and its logs are closed by `log off`. The server
# often ignores `quit` and `terminate` (30 s each) for no benefit, so a run waits this long for each.
ENGINE_STOP_SECONDS = 3.0
# The compiled measurement fixtures, by cache key, on the artifacts volume; build ids never start with a dot.
ENGINE_BSP_CACHE = ".engine-bsp-cache"
# Where an engine check compiles the upload's plugin, inside the check's folder; never served.
PLUGIN_BUILD = ".plugin-build"
SOURCEMOD_SCRIPTING = Path("addons") / "sourcemod" / "scripting"
SOURCEMOD_GAMEDATA = Path("addons") / "sourcemod" / "gamedata"
SPCOMP = "spcomp64"
PLUGIN_COMPILE_SECONDS = 120.0
# The most spcomp error lines the summary quotes; the whole output is in the compile log.
PLUGIN_ERROR_LINES = 5
# The measurement puppet asks the brain for nothing; the plugin still wants a URL.
NO_BRAIN_URL = "http://127.0.0.1:9/"
_SAFE_NAME = re.compile(r"[a-z0-9_]{1,64}")

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class WorkerPaths:
    """Where the worker finds its tools and volumes; the defaults are the chart's mounts."""

    artifacts_root: Path = Path(ARTIFACTS_ROOT)
    server_root: Path = Path("/game/server")
    client_root: Path = Path("/game/client")
    compile_map: str = "compile-map"
    wine: str = "wine"
    wineboot: str = "wineboot"
    wineserver: str = "wineserver"
    # The prefix Wine runs in. The image sets WINEPREFIX; nothing creates it before the first Wine call.
    wine_prefix: Path = Path(os.environ.get("WINEPREFIX", "/var/lib/wine/prefix"))
    wineboot_seconds: float = 180.0
    xvfb: str = "Xvfb"
    # Where Xvfb creates its display socket, and how long to wait for it before the server starts.
    x11_socket_dir: Path = Path("/tmp/.X11-unix")
    display_wait_seconds: float = 20.0
    # Wall seconds an engine-check run may go without a step ending, and the most one run may take in all.
    engine_step_seconds: float = ec.STEP_SECONDS
    engine_run_seconds: float = 600.0
    # Where the image keeps SourceMod and the project's plugins.
    sourcemod_home: Path = pt.SOURCEMOD_HOME
    # The files that hold the pod's peak memory in bytes (cgroup v2, then v1); the first that reads is used.
    cgroup_peak_files: tuple[Path, ...] = (
        Path("/sys/fs/cgroup/memory.peak"),
        Path("/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
    )
    # The round length is in minutes; tests shorten it.
    seconds_per_minute: float = 60.0


def started_epoch() -> float | None:
    """When this activity started, by the Temporal server's clock; ``None`` outside an activity."""
    try:
        return activity.info().started_time.timestamp()
    except RuntimeError:
        return None


def stamp_start[F: Callable[..., Awaitable[Any]]](func: F) -> F:
    """Make the activity's result carry ``started_epoch``, so the workflow can work out the queue wait."""

    @functools.wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = await func(*args, **kwargs)
        if getattr(result, "started_epoch", 0) is None:
            result.started_epoch = started_epoch()
        return result

    return wrapper  # ty: ignore[invalid-explicit-return]


def map_result(result: CompileResult | PlaytestResult) -> ApplicationError:
    """The non-retryable error that carries a map result to the workflow."""
    result.started_epoch = started_epoch()
    message = "; ".join(result.errors) or result.status
    return ApplicationError(message, asdict(result), type=result.status, non_retryable=True)


def infrastructure(message: str) -> ApplicationError:
    return ApplicationError(message, type="infrastructure", non_retryable=False)


def _install_upload_plugin(root: Path, folder: Path, plugin: Path | None) -> list[str]:
    """Put the plugin compiled from the upload, and its gamedata files, in place of the baked ones.

    Returns the gamedata file names it wrote, for ``_restore_gamedata``.
    """
    if plugin is None:
        return []
    game = root / pt.GAME
    shutil.copyfile(plugin, game / pt.SOURCEMOD_PLUGINS / pt.PUPPET_PLUGIN)
    gamedata = game / SOURCEMOD_GAMEDATA
    gamedata.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (folder / ps.PLUGIN_DIR).glob("*" + ps.GAMEDATA_SUFFIX) if p.is_file())
    for name in names:
        shutil.copyfile(folder / ps.PLUGIN_DIR / name, gamedata / name)
    return names


def write_run_files(root: Path, run: ec.EngineRun) -> None:
    """Write the files an engine run needs under the game folder of its round server in ``root``.

    A round server folder shares its files with the main clone by hard links, so an old file is removed
    first. A path that leaves the game folder is refused.
    """
    game = (root / pt.GAME).resolve()
    for relative, text in run.files:
        target = (game / relative).resolve()
        if not target.is_relative_to(game):
            raise ApplicationError(f"engine run file {relative!r} leaves the game folder", non_retryable=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.unlink(missing_ok=True)
        target.write_text(text, encoding="utf-8")


def _install_engine_nav(nav: Path | None, server: Path) -> Path:
    """Copy the upload's nav mesh beside the map in the round server ``server``; the copy's path."""
    if nav is None:
        raise ApplicationError("a run asks for bots, and the check found no nav mesh for it", non_retryable=True)
    target = pt.maps_dir(server) / nav.name
    try:
        shutil.copyfile(nav, target)
    except OSError as exc:
        raise infrastructure(f"could not put the nav mesh beside the map: {exc}") from exc
    return target


def _restore_gamedata(root: Path, sourcemod_home: Path, names: list[str]) -> None:
    """Put back the image's gamedata files that a check's upload replaced, and remove the ones it added.

    The server folder outlives the check, so later rounds must not read an upload's gamedata.
    """
    for name in names:
        baked = sourcemod_home / SOURCEMOD_GAMEDATA / name
        target = root / pt.GAME / SOURCEMOD_GAMEDATA / name
        if baked.is_file():
            shutil.copyfile(baked, target)
        else:
            target.unlink(missing_ok=True)


@contextlib.asynccontextmanager
async def heartbeating() -> AsyncGenerator[None]:
    """Heartbeat while the body waits on a process."""

    async def beat() -> None:
        while True:
            activity.heartbeat()
            await asyncio.sleep(HEARTBEAT_SECONDS)

    task = asyncio.create_task(beat())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def _start(*command: str, cwd: Path, env: dict[str, str] | None = None, **kw: Any) -> asyncio.subprocess.Process:
    try:
        return await asyncio.create_subprocess_exec(*command, cwd=cwd, env={**os.environ, **(env or {})}, **kw)
    except OSError as exc:
        raise infrastructure(f"could not start {command[0]}: {exc}") from exc


async def _stop(process: asyncio.subprocess.Process, patience: float | None = None) -> None:
    if process.returncode is not None:
        return
    patience = STOP_SECONDS if patience is None else patience
    # The pipes must be read until EOF: a server whose console nobody reads fills the pipe, and
    # asyncio's wait() does not return until the pipe is closed, even after the process is dead.
    drain = asyncio.create_task(_drain(process.stdout)) if process.stdout is not None else None
    try:
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), patience)
        except TimeoutError:
            process.kill()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), STOP_SECONDS)
    finally:
        if drain is not None:
            drain.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drain


def _process_peak_mib(pid: int) -> float | None:
    """The peak resident memory of a process in MiB (the kernel's ``VmHWM``); ``None`` when it is gone."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _pod_peak_mib(files: tuple[Path, ...]) -> float | None:
    """The pod's peak memory in MiB from the first cgroup file that reads; ``None`` when none does."""
    for path in files:
        try:
            return int(path.read_text(encoding="utf-8").strip()) / (1024 * 1024)
        except (OSError, ValueError):
            continue
    return None


def _note_peak(pid: int, name: str, peaks: dict[str, float]) -> None:
    """Keep the largest peak seen for ``name``; a process that is gone leaves the earlier value."""
    peak = _process_peak_mib(pid)
    if peak is not None:
        peaks[name] = round(max(peak, peaks.get(name, 0.0)), 1)


async def _watch_peak(pid: int, name: str, peaks: dict[str, float]) -> None:
    while True:
        _note_peak(pid, name, peaks)
        await asyncio.sleep(PEAK_SAMPLE_SECONDS)


async def _drain(stream: asyncio.StreamReader) -> None:
    while await stream.read(65536):
        pass


async def ensure_wine_prefix(paths: WorkerPaths) -> None:
    """Create the Wine prefix when it has no ``system.reg``.

    ``wineboot`` exits once the prefix exists, but the background ``wineserver`` writes the
    registry files only when it shuts down, so wait for it before the check.

    Every activity runs in a fresh worker Job, so no earlier activity has created it, and Wine
    cannot start without it.
    """
    prefix = paths.wine_prefix
    if (prefix / "system.reg").is_file():
        return
    try:
        prefix.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise infrastructure(f"could not create {prefix.parent}: {exc}") from exc
    env = {"WINEPREFIX": str(prefix)}
    quiet = {"stdout": asyncio.subprocess.DEVNULL, "stderr": asyncio.subprocess.DEVNULL}
    process = await _start(paths.wineboot, "-i", cwd=prefix.parent, env=env, **quiet)
    server = None
    try:
        async with heartbeating():
            await asyncio.wait_for(process.wait(), paths.wineboot_seconds)
            server = await _start(paths.wineserver, "-w", cwd=prefix.parent, env=env, **quiet)
            await asyncio.wait_for(server.wait(), paths.wineboot_seconds)
    except TimeoutError as exc:
        await _stop(process)
        if server is not None:
            await _stop(server)
        raise infrastructure(f"wineboot did not finish within {paths.wineboot_seconds:g} seconds") from exc
    if not (prefix / "system.reg").is_file():
        raise infrastructure(f"wineboot left no Wine prefix at {prefix} (exit status {process.returncode})")


async def _wait_for_display(xvfb: asyncio.subprocess.Process, socket: Path, seconds: float) -> None:
    """Wait until Xvfb opens its display; a server that starts first has none and falls back to a text console."""
    deadline = time.monotonic() + seconds
    while not socket.exists():
        if xvfb.returncode is not None:
            raise infrastructure(f"Xvfb exited with status {xvfb.returncode} before it opened the display")
        if time.monotonic() >= deadline:
            raise infrastructure(f"Xvfb did not open {socket} within {seconds:g} seconds")
        await asyncio.sleep(0.05)


RconCall = Callable[..., Awaitable[str]]


def _security_bots(request: PlaytestInput) -> int:
    """How many bots play Security: none when puppets do."""
    if request.puppets:
        return 0
    return request.director_security_bots if request.director else request.bots_per_team


def puppet_knobs(request: PlaytestInput) -> AimKnobs:
    """The aim knobs of the puppets: those of the simulator, for a trained model with the aim error of the request."""
    if request.puppet_model is None:
        return PUPPET_AIM_KNOBS
    return replace(PUPPET_AIM_KNOBS, aim_spread=request.puppet_model_aim_spread)


def puppet_aim(request: PlaytestInput) -> PuppetAim:
    """The aim knobs the puppets of `request` run with, and their aim path; a strategy and a model imply intents."""
    intents = request.puppet_intents or request.puppet_strategy is not None or request.puppet_model is not None
    return PuppetAim(
        path="intents" if intents else "commands",
        **puppet_knobs(request).to_dict(),
        turn_limits=theater_turn_limits(),
        sprint_speed=SPRINT_SPEED,
    )


def puppet_obstacles(sim_map: SimMap) -> list[Obstacle]:
    """The map's doors and windows as stuck-episode obstacles, named as the plugin names them in its lines."""
    return [
        Obstacle(
            entity=d.entity if d.hammerid is None else d.hammerid,
            kind="window" if d.kind == "breakable" else d.kind,
            mins=d.mins,
            maxs=d.maxs,
        )
        for d in sim_map.doors
    ]


def _has_puppets(request: PlaytestInput) -> bool:
    """Whether the round loads the puppet plugin and runs the brain: puppets on either team."""
    return request.puppets > 0 or request.puppets_insurgent > 0


def _insurgent_bots(request: PlaytestInput) -> int:
    """How many bots play Insurgent: the team's size less the Insurgent puppets."""
    return max(1, request.insurgents - request.puppets_insurgent)


class _RoundConsole:
    """The round server's console: lines read from its stdout, commands written to its stdin."""

    def __init__(
        self,
        *,
        stdin: asyncio.StreamWriter,
        stdout: asyncio.StreamReader,
        log: Any,
        console: Any,
        log_lines: list[str],
        root: Path,
        sleep: Callable[[float], Awaitable[None]],
        line_gap_seconds: float,
    ) -> None:
        self.stdin = stdin
        self.stdout = stdout
        self.log = log
        self.console = console
        self.log_lines = log_lines
        # The server folder this console's server runs in; its game logs are under it.
        self.root = root
        self.sleep = sleep
        self.line_gap_seconds = line_gap_seconds
        self.tail: collections.deque[str] = collections.deque(maxlen=pt.CONSOLE_TAIL_LINES)
        # Every line read while ``recording`` is set; the objective check reads its stages from them.
        self.recording = False
        self.recorded: list[str] = []
        self.running = False
        # Set when the server enters its post-round or game-over state, cleared when a round runs again.
        self.game_over = False
        # The ``stats`` replies (header and row) read so far; they carry no time stamp and are not log lines.
        self.stats_lines: list[str] = []
        self._after_stats_header = False

    async def next_line(self, timeout: float) -> str | None:
        """The next console line; ``None`` at the timeout. Raises EOFError when the server exits."""
        try:
            raw = await asyncio.wait_for(self.stdout.readline(), timeout)
        except TimeoutError:
            return None
        if not raw:
            raise EOFError
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        self.console.write(line + "\n")
        self.console.flush()
        self.tail.append(line)
        if self.recording:
            self.recorded.append(line)
        is_header = tuple(line.split()) == pt.STATS_HEADER
        if is_header or self._after_stats_header:
            self.stats_lines.append(line)
        self._after_stats_header = is_header
        if pt.RUNNING_LINE in line:
            self.running = True
            self.game_over = False
        if any(ended in line for ended in obj.GAME_ENDED_LINES):
            self.game_over = True
        if line.startswith("L "):
            self.log.write(line + "\n")
            self.log.flush()
            self.log_lines.append(line)
        return line

    async def send(self, commands: list[str]) -> None:
        """One line per write, each logged with its time into the console file."""
        for command in commands:
            stamp = datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")
            self.console.write(f"{stamp} {pt.SENT_MARKER} {command}\n")
            self.console.flush()
            self.stdin.write((command + "\n").encode())
            await self.stdin.drain()
            await self.sleep(self.line_gap_seconds)


# How many times an engine-check run's server is started when it dies before the plugin's first line.
ENGINE_START_ATTEMPTS = 3


def _write_burst_result(folder: Path, complete: dict[str, list[str]]) -> list[str]:
    """Write ``aim_burst.json`` when the burst run finished, with the single shots of the aim-range run
    (when it played) beside the bursts; the names written."""
    if ec.AIM_BURST_RUN not in complete:
        return []
    document = ec.aim_burst_document(complete[ec.AIM_BURST_RUN], complete.get(ec.AIM_RANGE_RUN, ()))
    (folder / ec.AIM_BURST_FILE).write_text(aim_burst_json(document), encoding="utf-8")
    return [ec.AIM_BURST_FILE]


def _write_view_kick_result(folder: Path, complete: dict[str, list[str]], theater: th.Theater | None) -> list[str]:
    """Write ``view_kick.json`` when the view-kick run finished, against the recoil values of the theater the
    server plays (when it has one); the names written."""
    if ec.VIEW_KICK_RUN not in complete:
        return []
    records = None if theater is None else th.records(theater)["weapons"]
    document = read_view_kick(complete[ec.VIEW_KICK_RUN], ec.VIEW_KICK_WEAPONS, records)
    (folder / ec.VIEW_KICK_FILE).write_text(view_kick_json(document), encoding="utf-8")
    return [ec.VIEW_KICK_FILE]


def _write_round_rules_result(folder: Path, complete: dict[str, list[str]], result: EngineCheckResult) -> list[str]:
    """Write ``round_rules.json`` when that run finished; the names written. A case that the plugin left out makes
    the check ``runs_failed``."""
    if ec.ROUND_RULES_RUN not in complete:
        return []
    document = read_round_rules(complete[ec.ROUND_RULES_RUN])
    (folder / ec.ROUND_RULES_FILE).write_text(round_rules_json(document), encoding="utf-8")
    if missing := missing_cases(document):
        result.status = "runs_failed"
        result.errors.append(f"{ec.ROUND_RULES_RUN}: cases without a line: {', '.join(missing)}")
    return [ec.ROUND_RULES_FILE]


def _write_counterattack_result(folder: Path, complete: dict[str, list[str]], result: EngineCheckResult) -> list[str]:
    """Write ``counterattack.json`` when that run finished; the names written. A case without a capture makes the
    check ``runs_failed``."""
    if ec.COUNTERATTACK_RUN not in complete:
        return []
    document = read_counterattacks(complete[ec.COUNTERATTACK_RUN])
    (folder / ec.COUNTERATTACK_FILE).write_text(counterattack_json(document), encoding="utf-8")
    if missing := missing_counterattacks(document):
        result.status = "runs_failed"
        result.errors.append(f"{ec.COUNTERATTACK_RUN}: cases without a capture: {', '.join(missing)}")
    return [ec.COUNTERATTACK_FILE]


def _write_run_results(
    folder: Path, complete: dict[str, list[str]], theater: th.Theater | None, result: EngineCheckResult
) -> None:
    """Write the documents of the burst and round-rules runs that finished and add them to ``result``. A log that does
    not read makes the check ``unreadable``: another attempt of the whole check would not read it either."""
    try:
        result.files += _write_burst_result(folder, complete)
        result.files += _write_view_kick_result(folder, complete, theater)
        result.files += _write_round_rules_result(folder, complete, result)
        result.files += _write_counterattack_result(folder, complete, result)
    except ValueError as exc:
        result.status = "unreadable"
        result.errors.append(f"the run logs do not read: {exc}")


def _write_engine_results(
    folder: Path,
    measure: dict[str, object],
    aim: dict[str, object] | None,
    aim_range: dict[str, object] | None,
) -> list[str]:
    """Write the engine check's result files that exist to ``folder``; their names."""
    written = [ec.MEASURE_FILE]
    (folder / ec.MEASURE_FILE).write_text(measure_json(measure), encoding="utf-8")
    if aim is not None:
        (folder / ec.AIM_FILE).write_text(aim_json(aim), encoding="utf-8")
        written.append(ec.AIM_FILE)
    if aim_range is not None:
        (folder / ec.AIM_RANGE_FILE).write_text(aim_range_json(aim_range), encoding="utf-8")
        written.append(ec.AIM_RANGE_FILE)
    return written


def _write_theater_compare(folder: Path, theater: th.Theater, measure: dict[str, object]) -> list[str]:
    """Write ``theater_compare.json``, the measurements against the theater's values; its name."""
    comparison = tcmp.compare(json.loads(th.report_json(theater)), measure)
    (folder / ec.THEATER_COMPARE_FILE).write_text(tcmp.to_json(comparison), encoding="utf-8")
    return [ec.THEATER_COMPARE_FILE]


def _check_run_guns(request: EngineCheckInput, found: th.Theater | None) -> None:
    """Raise ``EngineCheckError`` when the theater of the server lacks a gun of the movement or bot-fire run."""
    if request.movement:
        if found is None:
            raise ec.EngineCheckError("the movement run needs the server's theater, and the server has none")
        ec.check_movement_theater([record.name for record in th.records(found)["weapons"]])
    if request.bot_fire:
        if found is None:
            raise ec.EngineCheckError("the bot-fire run needs the server's theater, and the server has none")
        ec.check_bot_fire_theater([record.name for record in th.records(found)["weapons"]])


def _refuse_unknown_options(request: EngineCheckInput) -> None:
    """Raise a non-retryable error naming each ``options.json`` key this worker does not know."""
    unknown = sorted(set(request.option_keys) - ENGINE_CHECK_OPTION_KEYS)
    if unknown:
        raise ApplicationError(
            f"this worker (builder {builder_tag(os.environ) or 'unknown'}) does not know the engine-check "
            f"option {', '.join(unknown)}: it runs an older image than the gateway",
            non_retryable=True,
        )


class BuildActivities:
    """The activities; ``clock``, ``sleep`` and ``rcon_call`` are injected so tests never wait."""

    def __init__(
        self,
        paths: WorkerPaths | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        round_timing: pt.RoundTiming = pt.ROUND_TIMING,
        rcon_call: RconCall = rcon,
    ) -> None:
        self.paths = paths or WorkerPaths()
        self.clock = clock
        # Epoch seconds; the game log's time stamps are placed against it.
        self.wall_clock = wall_clock
        self.sleep = sleep
        self.round_timing = round_timing
        self.rcon_call = rcon_call

    def folder(self, build_id: str, map_name: str | None = None) -> Path:
        if map_name is not None:
            try:
                pt.check_map_name(map_name)
            except ValueError as exc:
                raise ApplicationError(str(exc), non_retryable=True) from exc
        folder = (self.paths.artifacts_root / build_id).resolve()
        if folder.parent != self.paths.artifacts_root.resolve() or not build_id.startswith("build-"):
            raise ApplicationError(f"bad build id {build_id!r}", non_retryable=True)
        return folder

    def activities(self) -> list[Callable[..., Awaitable[Any]]]:
        return [self.compile, self.playtest, self.baseline, self.engine_check, self.write_summary]

    @activity.defn(name="compile")
    @stamp_start
    async def compile(self, request: CompileInput) -> CompileResult:
        folder = self.folder(request.build_id)
        if _SAFE_NAME.fullmatch(request.map_name) is None:
            raise ApplicationError(f"bad map name {request.map_name!r}", non_retryable=True)
        vmf = folder / f"{request.map_name}.vmf"
        if not vmf.is_file():
            raise infrastructure(f"{vmf.name} is missing from the build folder")
        bsp = folder / f"{request.map_name}.bsp"
        bsp.unlink(missing_ok=True)
        env = {
            "GAME_DIR": str(self.paths.client_root / "insurgency"),
            "TOOLS_DIR": str(self.paths.client_root / "bin"),
        }
        started = time.monotonic()
        with (folder / "compile.log").open("wb") as log:
            process = await _start(
                self.paths.compile_map, str(vmf), str(folder), cwd=folder, env=env, stdout=log, stderr=log
            )
            async with heartbeating():
                code = await process.wait()
        seconds = round(time.monotonic() - started, 1)
        text = (folder / "compile.log").read_text(encoding="utf-8", errors="replace")
        status, errors = read_compile_log(text, code, bsp.is_file() and bsp.stat().st_size > 0)
        if status != "ok":
            ids = spec_ids_of_faults(text, vmf.read_text(encoding="utf-8", errors="replace"))
            errors = [*errors, *(f"spec ID: {spec_id}" for spec_id in ids)]
        files = sorted(n for n in pt.artifact_names(request.map_name) if (folder / n).is_file())
        result = CompileResult(status=status, compile_seconds=seconds, errors=errors, files=files)
        if status != "ok":
            raise map_result(result)
        return result

    def _reused_folder(self, request: PlaytestInput) -> Path:
        assert request.from_build is not None
        source = self.folder(request.from_build, request.map_name)
        if source == self.folder(request.build_id):
            raise ApplicationError("from_build is the build itself", non_retryable=True)
        return source

    def reuse_bsp(self, request: PlaytestInput, folder: Path) -> None:
        """Copy the compiled BSP of the ``from_build`` build into this build's folder; do nothing without one."""
        if request.from_build is None:
            return
        source = self._reused_folder(request) / f"{request.map_name}.bsp"
        try:
            pt.collect(source, folder, source.name, request.map_name)
        except (OSError, ValueError) as exc:
            raise infrastructure(f"cannot reuse {source.parent.name}/{source.name}: {exc}") from exc

    async def make_nav(self, request: PlaytestInput, folder: Path, result: PlaytestResult) -> Path | None:
        """The nav of the map: the one of the ``from_build`` build, or a newly generated one."""
        if request.from_build is None:
            return await self.generate_nav(request.map_name, folder, result)
        return self.reuse_nav(request, folder)

    def reuse_nav(self, request: PlaytestInput, folder: Path) -> Path:
        """Copy the generated nav of the ``from_build`` build to the server's maps folder; no nav generation."""
        source = self._reused_folder(request) / f"{request.map_name}.nav"
        target = pt.maps_dir(self.paths.server_root) / source.name
        try:
            pt.collect(source, folder, source.name, request.map_name)
            shutil.copyfile(source, target)
        except (OSError, ValueError) as exc:
            raise infrastructure(f"cannot reuse {source.parent.name}/{source.name}: {exc}") from exc
        return target

    @activity.defn(name="playtest")
    @stamp_start
    async def playtest(self, request: PlaytestInput) -> PlaytestResult:
        if request.mode != pt.MODE:
            raise ApplicationError(f"mode {request.mode!r} is for stock-map baselines only", non_retryable=True)
        folder = self.folder(request.build_id, request.map_name)
        bsp = folder / f"{request.map_name}.bsp"
        self.reuse_bsp(request, folder)
        if not bsp.is_file():
            raise infrastructure(f"{bsp.name} is missing from the build folder")
        script = folder / f"{request.map_name}.txt"
        if not script.is_file():
            raise infrastructure(f"{script.name} is missing from the build folder")
        root = self.paths.server_root
        try:
            pt.prepare_clone(root, request.map_name, bsp, script)
            pt.install_sourcemod(
                root,
                director=request.director,
                wave_seconds=request.director_wave_seconds,
                cache_range=request.director_cache_range,
                cache_seconds=request.director_cache_seconds,
                puppets=_has_puppets(request),
                puppet_charges=request.puppet_charges,
            )
        except OSError as exc:
            raise infrastructure(f"could not prepare the server clone: {exc}") from exc
        found, why = pt.theater_record(root, self.paths.client_root)
        result = PlaytestResult(status="ok", patch_version=pt.patch_version(root), theater=found, theater_error=why)
        self.check_loadout(request, result)
        nav = await self.make_nav(request, folder, result)
        if nav is None:
            if result.status == "ok":
                result.status = "nav_failed"
            raise map_result(result)
        nav = pt.install_nav(nav, root, request.map_name)
        try:
            result.nav_area_count = len(load_nav(nav).areas)
        except NavFormatError as exc:
            result.errors.append(f"the generated nav does not read: {exc}")
        result.files.append(pt.collect(nav, folder, f"{request.map_name}.nav", request.map_name))
        if request.rounds == 0:
            return result
        if request.director:
            leader_spots.write_leader_spots(root, nav, bsp, script, request.map_name)
        await self.play_rounds(request, folder, result)
        if result.status != "ok":
            raise map_result(result)
        return result

    def loadout_theater(self, request: PlaytestInput, result: PlaytestResult) -> tuple[th.Theater | None, str | None]:
        """The theater a round with a puppet loadout plays, and why it is missing; both ``None`` without a loadout."""
        if request.puppet_loadout is None:
            return None, None
        why = result.theater_error or "the server's theater is not recorded"
        if result.theater is not None:
            try:
                return th.load_path(Path(result.theater.source), request.mode), None
            except (OSError, ValueError, struct.error) as exc:
                why = str(exc)
        LOG.warning("the theater of the puppet loadout is missing: %s", why)
        return None, why

    def check_loadout(self, request: PlaytestInput, result: PlaytestResult) -> None:
        """Raise the ``bad_loadout`` map result when the server's theater cannot give the puppet loadout.

        A server whose theater does not read plays on: the plugin reports each item the puppets do not get.
        """
        theater, _ = self.loadout_theater(request, result)
        if request.puppet_loadout is None or theater is None:
            return
        if errors := pl.check_theater(request.puppet_loadout, theater):
            result.status = "bad_loadout"
            result.errors += errors
            raise map_result(result)

    @activity.defn(name="baseline")
    @stamp_start
    async def baseline(self, request: PlaytestInput) -> PlaytestResult:
        try:
            pt.check_stock_map_name(request.map_name)
        except ValueError as exc:
            raise ApplicationError(str(exc), non_retryable=True) from exc
        folder = self.folder(request.build_id)
        root = self.paths.server_root
        found, why = pt.theater_record(root, self.paths.client_root)
        result = PlaytestResult(status="ok", patch_version=pt.patch_version(root), theater=found, theater_error=why)
        if not pt.stock_map_present(root, request.map_name):
            result.status = "unknown_map"
            result.errors.append(f"{request.map_name} is not a stock map with a nav in the server clone")
            raise map_result(result)
        self.check_loadout(request, result)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            pt.install_sourcemod(
                root,
                director=request.director,
                wave_seconds=request.director_wave_seconds,
                cache_range=request.director_cache_range,
                cache_seconds=request.director_cache_seconds,
                puppets=_has_puppets(request),
                puppet_charges=request.puppet_charges,
            )
        except OSError as exc:
            raise infrastructure(f"could not install SourceMod into the server clone: {exc}") from exc
        if request.director:
            maps = pt.maps_dir(root)
            leader_spots.write_leader_spots(
                root,
                pt.stock_nav(root, request.map_name) or maps / f"{request.map_name}.nav",
                maps / f"{request.map_name}.bsp",
                maps / f"{request.map_name}.txt",
                request.map_name,
            )
        await self.play_rounds(request, folder, result)
        if result.status != "ok":
            raise map_result(result)
        return result

    async def generate_nav(self, map_name: str, folder: Path, result: PlaytestResult) -> Path | None:
        """``nav_generate`` on the x64 server under Wine on Xvfb; the saved nav, or ``None``.

        ``None`` with ``result.status`` still ``ok`` means ``nav_generate`` failed; a map
        that did not load sets ``map_load_crashed``. The server's console is copied into
        the build folder as ``server-x64.log`` whatever happens.
        """
        root = self.paths.server_root
        password = secrets.token_hex(16)
        console = pt.console_log(root)
        console.unlink(missing_ok=True)
        since = time.time()
        folder.mkdir(parents=True, exist_ok=True)
        # What Xvfb and the Wine process print is the only evidence of a server that dies before it writes a console.
        with (
            (folder / pt.XVFB_OUTPUT_LOG).open("wb") as xvfb_out,
            (folder / pt.NAV_SERVER_OUTPUT_LOG).open("wb") as server_out,
        ):
            result.files += [pt.XVFB_OUTPUT_LOG, pt.NAV_SERVER_OUTPUT_LOG]
            return await self._generate_nav(map_name, folder, result, xvfb_out, server_out, password, console, since)

    async def _generate_nav(  # noqa: PLR0917
        self,
        map_name: str,
        folder: Path,
        result: PlaytestResult,
        xvfb_out: IO[bytes],
        server_out: IO[bytes],
        password: str,
        console: Path,
        since: float,
    ) -> Path | None:
        root = self.paths.server_root
        out: dict[str, Any] = {"stdout": xvfb_out, "stderr": asyncio.subprocess.STDOUT}
        try:
            await ensure_wine_prefix(self.paths)
            xvfb = await _start(self.paths.xvfb, *pt.xvfb_command()[1:], cwd=root, **out)
            try:
                socket = self.paths.x11_socket_dir / f"X{pt.DISPLAY.lstrip(':')}"
                await _wait_for_display(xvfb, socket, self.paths.display_wait_seconds)
                command = pt.nav_server_command(root, map_name, password)
                server = await _start(
                    self.paths.wine,
                    *command[1:],
                    cwd=root,
                    env={"DISPLAY": pt.DISPLAY, "WINEPREFIX": str(self.paths.wine_prefix)},
                    stdout=server_out,
                    stderr=asyncio.subprocess.STDOUT,
                )
                try:
                    async with heartbeating():
                        errors = await self._wait_for_map(server, map_name, password)
                        if errors:
                            result.status = "map_load_crashed"
                            result.errors += errors
                            return None
                        await self._rcon_nav(server, password)
                        return await self._wait_for_nav(server, map_name, since, result)
                finally:
                    await _stop(server)
            finally:
                await _stop(xvfb)
        finally:
            if console.is_file() and not console.is_symlink():
                result.files.append(pt.collect(console, folder, pt.NAV_SERVER_LOG, map_name))

    async def _rcon(self, command: str, password: str) -> str:
        return await self.rcon_call(command, host="127.0.0.1", port=pt.PORT, passwd=password, timeout=10)

    async def _wait_for_map(self, server: asyncio.subprocess.Process, map_name: str, password: str) -> list[str]:
        """Poll until the console shows the map loaded: no errors, or the errors with the console's last lines.

        A server that never answers RCON, or exits before it does, failed to start: that is
        infrastructure. A server that answers but does not load our map is a map result.
        """
        console = pt.console_log(self.paths.server_root)
        deadline = self.clock() + MAP_LOAD_SECONDS
        answered = False
        problem = ""
        while True:
            if server.returncode is not None:
                problem = f"the x64 server exited with status {server.returncode} before it loaded {map_name}"
                if not answered:
                    raise infrastructure("\n".join([problem, *pt.console_tail(console)]))
                break
            try:
                await self._rcon("status", password)
            except (OSError, TimeoutError) as exc:
                problem = f"the x64 server's RCON did not answer: {exc}"
            else:
                answered = True
                if pt.map_loaded(pt.console_text(console), map_name):
                    return []
                problem = f"the x64 server did not load {map_name} in {MAP_LOAD_SECONDS / 60:g} minutes"
            if self.clock() >= deadline:
                if not answered:
                    raise infrastructure("\n".join([problem, *pt.console_tail(console)]))
                break
            await self.sleep(POLL_SECONDS)
        return [f"{problem}; the last lines of its console:", *pt.console_tail(console)]

    async def _rcon_nav(self, server: asyncio.subprocess.Process, password: str) -> None:
        deadline = self.clock() + RCON_WAIT_SECONDS
        commands = list(pt.NAV_COMMANDS)
        while commands:
            if server.returncode is not None:
                raise infrastructure(f"the x64 server exited with status {server.returncode} before RCON answered")
            try:
                await self._rcon(commands[0], password)
                commands.pop(0)
            except (OSError, TimeoutError) as exc:
                if self.clock() > deadline:
                    raise infrastructure(f"the x64 server's RCON did not answer: {exc}") from exc
                await self.sleep(POLL_SECONDS)

    async def _wait_for_nav(
        self, server: asyncio.subprocess.Process, map_name: str, since: float, result: PlaytestResult
    ) -> Path | None:
        deadline = self.clock() + NAV_WAIT_SECONDS
        last_size = -1
        while self.clock() < deadline:
            nav = pt.find_generated_nav(self.paths.server_root, map_name, since)
            if nav is not None:
                size = nav.stat().st_size
                if size > 0 and size == last_size:
                    return nav
                last_size = size
            elif server.returncode is not None:
                result.errors.append(f"nav_generate: the x64 server exited with status {server.returncode}")
                return None
            await self.sleep(POLL_SECONDS)
        result.errors.append("nav_generate saved no nav in time")
        return None

    @staticmethod
    def _puppet_map_files(map_name: str, root: Path) -> tuple[Path, Path]:
        """The BSP and the nav that the round servers play."""
        maps = pt.maps_dir(root)
        nav = maps / f"{map_name}.nav"
        if not nav.is_file():
            nav = pt.stock_nav(root, map_name) or nav
        return maps / f"{map_name}.bsp", nav

    @staticmethod
    def _build_puppet_sim_map(map_name: str, root: Path) -> SimMap:
        """The simulator map of a map in the clone; a stock map's script may only be inside a VPK."""
        maps = pt.maps_dir(root)
        bsp, nav = BuildActivities._puppet_map_files(map_name, root)
        script = maps / f"{map_name}.txt"
        with tempfile.TemporaryDirectory() as scratch:
            if not script.is_file():
                packed = leader_spots.packed_map_script(root, map_name)
                if packed is not None:
                    script = Path(scratch) / f"{map_name}.txt"
                    script.write_bytes(packed)
            return build_sim_map(bsp, nav, script)

    def _checked_puppet_sim_map(self, map_name: str, root: Path) -> SimMap:
        try:
            return self._build_puppet_sim_map(map_name, root)
        except (OSError, ValueError, LookupError) as exc:
            raise infrastructure(f"could not build the simulator map for the puppets: {exc}") from exc

    async def _puppet_sim_map(self, request: PlaytestInput, root: Path) -> SimMap | None:
        """The simulator map the puppet brains play on; ``None`` without puppets."""
        if not _has_puppets(request):
            return None
        return await asyncio.to_thread(self._checked_puppet_sim_map, request.map_name, root)

    async def _puppet_model(self, request: PlaytestInput, root: Path) -> ModelPlayers | None:
        """The saved model that plays the puppets of every round; ``None`` without one."""
        if request.puppet_model is None or not _has_puppets(request):
            return None
        # The simulator's core is large, and a build without a model doesn't need it.
        from mapgen.build.core_players import load_players  # noqa: PLC0415

        folder = self.paths.artifacts_root / CORE_MODELS_DIR / request.puppet_model
        bsp, nav = self._puppet_map_files(request.map_name, root)
        build = functools.partial(self._checked_puppet_sim_map, request.map_name, root)
        try:
            game = GameMap(request.map_name, file_sha256(bsp), file_sha256(nav), build)
        except OSError as exc:
            raise infrastructure(f"could not read the map for the puppets: {exc}") from exc
        try:
            exam_order = request.puppet_model_exam_order
            return await asyncio.to_thread(load_players, folder, game, exam_order=exam_order)
        except (OSError, ValueError, LookupError) as exc:
            raise ApplicationError(f"puppet_model {request.puppet_model}: {exc}", non_retryable=True) from exc

    async def _load_puppets(self, request: PlaytestInput, root: Path) -> tuple[ModelPlayers | None, SimMap | None]:
        """What the brains of all rounds share: the model, if one plays, and the simulator map."""
        if not _has_puppets(request):
            return None, None
        model = await self._puppet_model(request, root)
        sim_map = await self._puppet_sim_map(request, root) if model is None else model.sim_map
        # Loading them frees hundreds of MB, which this process would keep while the servers play.
        await asyncio.to_thread(trim_heap)
        return model, sim_map

    async def play_rounds(self, request: PlaytestInput, folder: Path, result: PlaytestResult) -> None:
        """Every requested round at the same time, each on its own ``srcds_linux`` and port.

        Round 1 runs in the server clone on 27015, round 2 in a linked copy of it on 27016, and so
        on, so the rounds share no console or log file. Each round's files go to the build folder under
        :func:`mapgen.build.playtest.round_file` names.
        """
        root = self.paths.server_root
        # Both servers write <game>/console.log; keep the x64 server's out of the way.
        x64_console = pt.console_log(root)
        if x64_console.is_file() and not x64_console.is_symlink():
            x64_console.replace(x64_console.with_name(pt.CLONE_X64_CONSOLE))
        try:
            roots = [pt.clone_for_round(root, number) for number in range(1, request.rounds + 1)]
        except OSError as exc:
            raise infrastructure(f"could not prepare the round servers: {exc}") from exc
        # Round 1 loads the director after the check passes; the other rounds have no check.
        pt.hold_back_director(roots[0], request.director and request.objective_check)
        # A build keeps its nav in the folder; a baseline plays the nav that ships with the stock map.
        nav = folder / f"{request.map_name}.nav"
        if not nav.is_file():
            nav = pt.stock_nav(root, request.map_name) or pt.maps_dir(root) / f"{request.map_name}.nav"
        locator = telemetry.locate(nav)
        # The simulator map of a large map takes longer than the workflow waits for a heartbeat.
        async with heartbeating():
            model, sim_map = await self._load_puppets(request, root)
        outcomes = [
            PlaytestResult(status="ok", theater=result.theater, theater_error=result.theater_error) for _ in roots
        ]
        try:
            async with heartbeating():
                tasks = [
                    asyncio.create_task(
                        self._play_round(request, folder, number, round_root, outcome, locator, sim_map, model),
                        name=f"round-{number}",
                    )
                    for number, (round_root, outcome) in enumerate(zip(roots, outcomes, strict=True), start=1)
                ]
                try:
                    pending = set(tasks)
                    while pending:
                        done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                        for task in tasks:
                            if task in done and task.exception() is not None:
                                raise task.exception()  # ty: ignore[invalid-raise]
                        # Round 1 ran the objective check; when it failed, the other rounds are cancelled below.
                        if tasks[0] in done and outcomes[0].status == "objective_check_failed":
                            break
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            pt.remove_round_clones(root)
        # A round that finished before the check failed is not kept: the build plays no rounds.
        skipped = outcomes[0].status == "objective_check_failed"
        for outcome in outcomes[:1] if skipped else outcomes:
            result.rounds += outcome.rounds
            result.files += outcome.files
            result.errors += outcome.errors
            result.push_candidates += outcome.push_candidates
            result.server_peak_rss_mib.update(outcome.server_peak_rss_mib)
            result.puppet_aim = result.puppet_aim or outcome.puppet_aim
            if result.status == "ok":
                result.status = outcome.status
        result.objective_check = outcomes[0].objective_check
        result.pod_peak_rss_mib = _pod_peak_mib(self.paths.cgroup_peak_files)

    async def _play_round(  # noqa: PLR0917
        self,
        request: PlaytestInput,
        folder: Path,
        number: int,
        root: Path,
        result: PlaytestResult,
        locator: AreaLocator | None,
        sim_map: SimMap | None = None,
        model: ModelPlayers | None = None,
    ) -> None:
        """One round on its own server in ``root``; writes its files and fills ``result`` with its outcome.

        With puppets, the round's brain runs in this process while the server does, and its recording goes
        to the build folder.
        """
        unplanned: list[str] = []
        with contextlib.ExitStack() as brains:
            if _has_puppets(request) and sim_map is not None:
                brain = BrainServer(
                    attacker_brain(
                        sim_map,
                        brain_seed(request.build_id, number),
                        fire=request.puppet_fire,
                        hold=request.puppet_hold,
                        intents=request.puppet_intents,
                        strategy=request.puppet_strategy,
                        knobs=puppet_knobs(request),
                        model=model,
                    ),
                    brain_port(number),
                    folder / recording_name(number),
                )
                try:
                    brains.enter_context(brain)
                except OSError as exc:
                    raise infrastructure(f"the puppet brain could not listen: {exc}") from exc
                theater, missing = self.loadout_theater(request, result)
                if missing is not None:
                    unplanned = [
                        "puppet_loadout: the server's theater is missing, so each explosive was bought once for each "
                        f"one asked and a puppet can carry more: {missing}"
                    ]
                pt.write_puppet_config(
                    root,
                    request.puppets,
                    brain.url,
                    puppet_knobs(request).convar_lines(),
                    insurgent_count=request.puppets_insurgent,
                    rack=request.puppet_rack,
                    movement_helpers=brain.brain.movement_helpers,
                    loadout=request.puppet_loadout,
                    loadout_theater=theater,
                )
                result.puppet_aim = puppet_aim(request)
                result.files.append(recording_name(number))
            obstacles = [] if sim_map is None else puppet_obstacles(sim_map)
            await self._play_round_server(
                request, folder, number, root, result, locator, obstacles, unplanned=unplanned
            )

    async def _play_round_server(  # noqa: PLR0917
        self,
        request: PlaytestInput,
        folder: Path,
        number: int,
        root: Path,
        result: PlaytestResult,
        locator: AreaLocator | None,
        obstacles: Sequence[Obstacle] = (),
        *,
        unplanned: Sequence[str] = (),
    ) -> None:
        command = pt.round_server_command(request.map_name, request.mode, request.tickrate, pt.round_port(number))
        command_text = pt.command_line_text(command)
        LOG.info("round %d server command: %s", number, command_text)
        since = time.time()
        server = await _start(
            *command,
            cwd=root,
            env=pt.round_server_env(root),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        assert server.stdin is not None
        assert server.stdout is not None
        log_lines: list[str] = []
        # The round's start and end as epoch seconds; the game log keeps only the lines inside.
        windows: list[tuple[float, float]] = []
        log_name = pt.round_file(pt.SERVER_LOG, number)
        console_name = pt.round_file(pt.ROUND_CONSOLE, number)
        peak_name = pt.round_file(pt.ROUND_LOGS, number).removesuffix(".log")
        watcher = asyncio.create_task(_watch_peak(server.pid, peak_name, result.server_peak_rss_mib))
        try:
            with (
                (folder / log_name).open("w", encoding="utf-8") as log,
                (folder / console_name).open("w", encoding="utf-8") as console,
            ):
                console.write(f"# server command: {command_text}\n")
                await self._rounds(
                    request=request,
                    server=server,
                    root=root,
                    check=number == 1,
                    stdin=server.stdin,
                    stdout=server.stdout,
                    log=log,
                    console=console,
                    log_lines=log_lines,
                    result=result,
                    since=since,
                    windows=windows,
                )
        finally:
            watcher.cancel()
            _note_peak(server.pid, peak_name, result.server_peak_rss_mib)
            await _stop(server)
        result.files.append(console_name)
        condebug = pt.console_log(root)
        if condebug.is_file() and not condebug.is_symlink():
            result.files.append(
                pt.collect(condebug, folder, pt.round_file(pt.ROUND_CONDEBUG, number), request.map_name)
            )
        logs = pt.server_logs(root, since)
        file_lines = pt.read_server_log_lines(logs)
        if logs:
            logs_name = pt.round_file(pt.ROUND_LOGS, number)
            (folder / logs_name).write_text("".join(line + "\n" for line in file_lines), encoding="utf-8")
            result.files.append(logs_name)
        merged = pt.merge_log_lines(file_lines, log_lines)
        if len(merged) > len(log_lines):
            # The server's log files hold lines the console did not echo; the files are the full record.
            log_lines[:] = merged
            (folder / log_name).write_text("".join(line + "\n" for line in merged), encoding="utf-8")
        # Kills and stuck events go to the round whose time span holds their time stamp.
        parts = pt.split_rounds(log_lines, windows)
        reported_tick = pt.reported_tick_interval(log_lines)
        racks = pt.racks_by_round(log_lines, windows)
        result.rounds = [
            replace(
                pt.round_result(
                    part,
                    log_lines,
                    rnd.wall_minutes,
                    rnd.end_reason,
                    request.timescale,
                    obstacles=obstacles,
                    door_lines=doors,
                ),
                tick_interval=reported_tick,
                # The first spawn's racks come before the round is timed; they still belong to it.
                puppet_racks=rack_count,
                puppet_loadout_spawns=spawns,
                puppet_loadout_refused=refused,
                puppet_loadout_errors=None if over is None else [*unplanned, *over],
                # The replies carry no time stamp, so they were read while the round ran.
                frame_time_min_ms=rnd.frame_time_min_ms,
                frame_time_avg_ms=rnd.frame_time_avg_ms,
                frame_time_max_ms=rnd.frame_time_max_ms,
            )
            for part, rnd, rack_count, doors, (spawns, refused, over) in zip(
                parts,
                result.rounds,
                racks,
                pt.door_states_by_round(log_lines, windows),
                pt.loadouts_by_round(log_lines, windows, request.puppet_loadout),
                strict=True,
            )
        ]
        result.files.append(log_name)
        if parts:
            name = pt.ROUND_TELEMETRY[number - 1]
            telemetry.write_telemetry(folder / name, telemetry.parse_round(parts[0]).samples, locator)
            result.files.append(name)
        if result.status == "ok":
            missing = pt.count_bots(log_lines).missing_team(request.puppets > 0)
            if missing is not None:
                result.status = "bot_round_failed"
                result.errors.append(f"no {missing} bot joined the round")

    async def _rounds(
        self,
        *,
        request: PlaytestInput,
        server: asyncio.subprocess.Process,
        root: Path,
        check: bool,
        stdin: asyncio.StreamWriter,
        stdout: asyncio.StreamReader,
        log: Any,
        console: Any,
        log_lines: list[str],
        result: PlaytestResult,
        since: float,
        windows: list[tuple[float, float]],
    ) -> None:
        minute = self.paths.seconds_per_minute
        clock = self.clock
        scale = request.timescale
        con = _RoundConsole(
            stdin=stdin,
            stdout=stdout,
            log=log,
            console=console,
            log_lines=log_lines,
            root=root,
            sleep=self.sleep,
            line_gap_seconds=self.round_timing.line_gap_seconds,
        )
        try:
            await self._await_quiet_console(con)
        except EOFError:
            await server.wait()
            result.status = "map_load_crashed"
            result.errors.append(f"the server exited with status {server.returncode} while loading the map")
            return
        first_start = len(log_lines)
        security_bots = _security_bots(request)
        try:
            started = (
                await self._start_push_bots(con, _insurgent_bots(request), since, security_bots, request.round_minutes)
                if request.mode == "push"
                else await self._start_bots(
                    con,
                    _insurgent_bots(request),
                    since,
                    security_bots,
                    puppets=request.puppets > 0,
                    round_minutes=request.round_minutes,
                    insurgents=request.insurgents,
                )
            )
            if not started:
                result.status = "bot_round_failed"
                lines = [*log_lines, *pt.read_server_log_lines(pt.server_logs(root, since))]
                missing = pt.count_bots(lines).missing_team(request.puppets > 0) or "a"
                result.errors.append(
                    f"no {missing} bot joined within {self.round_timing.no_bots_seconds:g} s of the recipe;"
                    " console tail:\n" + "\n".join(con.tail)
                )
                return
            if not await self._round_running(con, request.mode, result):
                self._fail_round_never_started(con, result)
                return
            # The check runs once, on the first round's server, before that round is timed.
            if request.objective_check and check:
                result.objective_check = await self._objective_check(con, request, since)
                if not result.objective_check.passed:
                    # The gate fails on the check anyway, so the timed rounds are not played.
                    result.status = "objective_check_failed"
                    result.errors.append("the objective check failed; the bot rounds were skipped")
                    await self._quit_server(con, server)
                    return
            if request.objective_check and check and not await self._begin_timed_round(con, request, since, result):
                return
            if scale != 1:
                await con.send(pt.timescale_commands(scale))
            stats_at = clock() + self.round_timing.stats_seconds
            stages = self._stage_count(request)
            began = clock()
            began_at = self.wall_clock()
            reason = None
            while reason is None:
                left = pt.round_cutoff_seconds(request.round_minutes, stages) / 60 * minute / scale - (clock() - began)
                line = await con.next_line(max(0.0, min(left, HEARTBEAT_SECONDS, stats_at - clock())))
                if clock() >= stats_at:
                    await con.send(["stats"])
                    stats_at = clock() + self.round_timing.stats_seconds
                game_minutes = (clock() - began) / minute * scale
                reason = pt.round_over(game_minutes * 60, request.round_minutes, line, stages)
            windows.append((began_at, self.wall_clock()))
            this_round = pt.round_result(log_lines[first_start:], log_lines, (clock() - began) / minute, reason, scale)
            fastest, average, slowest = pt.frame_times(pt.stats_fps(con.stats_lines))
            result.rounds.append(
                replace(this_round, frame_time_min_ms=fastest, frame_time_avg_ms=average, frame_time_max_ms=slowest)
            )
        except EOFError as exc:
            raise infrastructure(f"the Linux server exited mid-round (status {server.returncode})") from exc
        await self._quit_server(con, server)

    def _stage_count(self, request: PlaytestInput) -> int:
        """The objectives the map script lists (the game's time limit restarts for each); 1 without a script."""
        try:
            text = (self.folder(request.build_id) / f"{request.map_name}.txt").read_text(encoding="utf-8")
            return max(1, len(parse_map_script(text, request.map_name).control_points))
        except (OSError, ValueError):
            return 1

    async def _quit_server(
        self, con: _RoundConsole, server: asyncio.subprocess.Process, patience: float | None = None
    ) -> None:
        # `log off` closes and flushes the server's own log file too.
        await con.send(["log off", "quit"])
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(server.wait(), STOP_SECONDS if patience is None else patience)

    async def _round_running(self, con: _RoundConsole, mode: str, result: PlaytestResult) -> bool:
        """Push tries its candidate settings (which wait for the round themselves); other modes wait for it."""
        if mode == "push":
            await self._start_push_round(con, result)
            return con.running
        return await self._await_round_running(con)

    def _fail_round_never_started(self, con: _RoundConsole, result: PlaytestResult) -> None:
        result.status = "bot_round_failed"
        error = (
            f"round never started: {pt.RUNNING_LINE} did not show within"
            f" {self.round_timing.no_bots_seconds:g} s of the bots joining; console tail:\n" + "\n".join(con.tail)
        )
        if result.push_candidates:
            error += "\ntried: " + ", ".join(f"{c.cvar} {c.value}" for c in result.push_candidates)
        result.errors.append(error)

    async def _await_round_running(self, con: _RoundConsole) -> bool:
        """Read the console until the round reaches ``RUNNING_LINE``; ``False`` after the round-start timeout."""
        timing = self.round_timing
        until = self.clock() + timing.no_bots_seconds
        while not con.running:
            now = self.clock()
            if now >= until:
                return False
            await con.next_line(max(0.01, min(timing.poll_seconds, until - now)))
        return True

    async def _objective_check(self, con: _RoundConsole, request: PlaytestInput, since: float) -> ObjectiveCheck:
        """Complete each stage's objective in order and record whether the spawns moved; stops at the first failure.

        The round restarts afterwards, so the timed rounds start from the first stage.
        """
        folder = self.folder(request.build_id)
        try:
            plan = obj.stage_plan(
                (folder / f"{request.map_name}.txt").read_text(encoding="utf-8", errors="replace"),
                (folder / f"{request.map_name}.vmf").read_text(encoding="utf-8", errors="replace"),
                request.map_name,
            )
        except (OSError, ValueError, LookupError) as exc:
            raise infrastructure(f"the objective check could not read the stages: {exc}") from exc
        until = self.clock() + OBJECTIVE_START_SECONDS
        while not con.running and self.clock() < until:
            await con.next_line(max(0.01, min(self.round_timing.poll_seconds, until - self.clock())))
        await self._checked(con, [obj.CHEATS_COMMAND], wait_for=obj.cheats_confirmed)
        # The fallback wait has passed or the server confirmed; either way the cheat commands may go.
        await self._checked(con, list(obj.START_COMMANDS))
        # The check runs at the build's timescale; its waits are game seconds, so each is shortened by it.
        scale = request.timescale
        await self._checked(con, pt.timescale_commands(scale))
        stages: list[ObjectiveStage] = []
        protection = self.round_timing.spawn_protection_seconds
        budget_until = self.clock() + obj.check_budget_seconds(plan, OBJECTIVE_STAGE_SECONDS, protection, scale)
        for index, stage in enumerate(plan):
            if index > 0 and (reason := self._check_stop_reason(con, budget_until)) is not None:
                stages += obj.unattempted(plan, index, reason)
                break
            con.recorded = []
            con.recording = True
            worked: obj.CacheAttempts | None = None
            until = self.clock() + obj.stage_allowance_seconds(stage, OBJECTIVE_STAGE_SECONDS, protection, scale)
            if stage.kind == "capture" and stage.target is not None:
                # Bots spawn protected; a teleport during that time does nothing.
                await self._read_for(con, self.round_timing.spawn_protection_seconds / scale)
                await self._checked(con, obj.capture_commands(stage))
            else:
                worked = await self._blow_up_cache(con, plan, index, until, scale)
            # The reply window after the command may already have read the whole effect.
            while True:
                done = obj.stage_result(plan, index, con.recorded)
                if done.objective_done and (done.spawns_moved is True or index + 1 == len(plan)):
                    break
                if self.clock() >= until:
                    break
                await con.next_line(max(0.01, min(self.round_timing.poll_seconds, until - self.clock())))
            if worked is not None:
                # A reply slower than the attempts' read windows still belongs to the last attempt.
                late = obj.attempt_lines(con.recorded[worked.recorded_at_end :], stage.stage, worked.attempt)
                done = replace(
                    done,
                    attempt=worked.attempt,
                    delay_seconds=worked.delay_seconds,
                    developer_lines=[*worked.lines, *late] or done.developer_lines,
                )
            done = await self._with_objective_state(con, plan, index, done)
            if worked is None:
                # A capture is one teleport, so its one attempt.
                done = replace(done, attempt=1)
            con.recording = False
            self._log_teleport(con, stage)
            stages.append(done)
            if not done.objective_done or done.spawns_moved is False:
                stages += obj.unattempted(plan, index + 1, "earlier_stage_failed")
                break
        check = obj.check_result(stages, len(plan))
        await self._load_director(con, request, check)
        await con.send(list(obj.END_COMMANDS))
        return check

    def _log_teleport(self, con: _RoundConsole, stage: obj.StagePlan) -> None:
        """Log what the plugin replied to a capture stage's teleport."""
        if stage.kind == "capture" and stage.target is not None:
            for report_line in obj.teleport_report(con.recorded, stage.target):
                LOG.info("objective check %s: %s", stage.stage, report_line)

    def _check_stop_reason(self, con: _RoundConsole, budget_until: float) -> str | None:
        """Why the check cannot start its next stage: the game ended, or the whole check's budget is used up."""
        if con.game_over:
            return "game_over"
        return "budget_used_up" if self.clock() >= budget_until else None

    async def _begin_timed_round(
        self, con: _RoundConsole, request: PlaytestInput, since: float, result: PlaytestResult
    ) -> bool:
        """Start the round that is timed after the check; ``False`` (with ``result`` failed) when it cannot.

        The check wins the last stage, which ends the game, and a finished game ignores a round restart.
        Then the map is loaded again and the bots are added again, like at the build's start. The restart's
        own lines are left for the timed round's reader.
        """
        if not con.game_over:
            await con.send([obj.RESTART_COMMAND])
            return True
        con.running = False
        reloaded_at = self.wall_clock()
        first_line = len(con.log_lines)
        await con.send([f"changelevel {request.map_name}"])
        await self._await_quiet(con)
        security_bots = _security_bots(request)
        if not await self._start_bots(
            con,
            _insurgent_bots(request),
            reloaded_at,
            security_bots,
            first_line,
            puppets=request.puppets > 0,
            round_minutes=request.round_minutes,
            insurgents=request.insurgents,
        ):
            result.status = "bot_round_failed"
            result.errors.append("no bot joined after the map was loaded again; console tail:\n" + "\n".join(con.tail))
            return False
        if not await self._await_round_running(con):
            self._fail_round_never_started(con, result)
            return False
        return True

    async def _with_objective_state(
        self, con: _RoundConsole, plan: Sequence[obj.StagePlan], index: int, done: ObjectiveStage
    ) -> ObjectiveStage:
        """For a capture that did not complete, adds what the game's objective data says about the points.

        The server can print the lines of a capture that ends the round after the wait is over; the
        lines read while asking for the state are checked again before the stage counts as failed.
        """
        stage = plan[index]
        if stage.kind != "capture" or stage.target is None or done.objective_done:
            return done
        # The reply can come a few seconds after the command, so the read waits for its first line.
        await con.send([obj.STATE_COMMAND])
        await self._read_for(con, self.round_timing.reply_wait_seconds, lambda line: bool(obj.state_lines([line])))
        await self._read_for(con, self.round_timing.poll_seconds)
        late = obj.stage_result(plan, index, con.recorded)
        if late.objective_done:
            return late
        return replace(done, developer_lines=obj.state_lines(con.recorded))

    async def _load_director(self, con: _RoundConsole, request: PlaytestInput, check: ObjectiveCheck) -> None:
        """Load the director once the check passed, before the restart so it sees the timed round start.

        The check kicks and adds bots, which crashes the server while the director places its leader.
        A failed check plays no round, so it loads nothing.
        """
        if check.passed and request.director:
            await self._checked(con, [pt.DIRECTOR_LOAD_COMMAND])

    async def _blow_up_cache(
        self, con: _RoundConsole, plan: Sequence[obj.StagePlan], index: int, until: float, scale: int = 1
    ) -> obj.CacheAttempts | None:
        """Damage the cache every interval after the stage started, until it is destroyed.

        Turns ``developer 2`` on at the stage's start. Returns the last attempt (from 1) with its delay in
        seconds after the start line and the console lines each attempt printed (``None`` when the cache blew
        up before the first send, or when no attempt was sent). Stops without sending when the stage's start
        line does not come before ``until``.
        """
        timing = self.round_timing
        while not obj.stage_started(con.log_lines, index):
            if self.clock() >= until:
                LOG.info("objective check %s: no stage_start line before the stage's time ran out", plan[index].stage)
                return None
            await con.next_line(max(0.01, min(timing.poll_seconds, until - self.clock())))
        await self._checked(con, [obj.DEVELOPER_COMMAND])
        interval = timing.cache_interval_seconds
        wait = interval / scale
        stage = plan[index].stage
        lines: list[str] = []
        sent = 0
        # Where the last sent attempt's lines start: its reply window and the wait after it both belong to it.
        mark = 0
        for attempt in range(1, timing.cache_attempts + 1):
            await self._read_for(con, wait, lambda line: obj.destroyed([line], index))
            if sent:
                lines += obj.attempt_lines(con.recorded[mark:], stage, sent)
            if obj.destroyed(con.recorded, index):
                if not sent:
                    return None
                return obj.CacheAttempts(attempt - 1, (attempt - 1) * interval, lines, len(con.recorded))
            mark = len(con.recorded)
            await self._checked(con, obj.cache_commands(stage))
            sent = attempt
            if obj.destroyed(con.recorded, index):
                lines += obj.attempt_lines(con.recorded[mark:], stage, sent)
                break
        else:
            await self._read_for(con, wait, lambda line: obj.destroyed([line], index))
            lines += obj.attempt_lines(con.recorded[mark:], stage, sent)
        return obj.CacheAttempts(sent, sent * interval, lines, len(con.recorded))

    @staticmethod
    async def _read_for(con: _RoundConsole, seconds: float, until: Callable[[str], bool] | None = None) -> None:
        """Read (and so log) console lines for ``seconds``, or until a line satisfies ``until``."""
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            line = await con.next_line(left)
            if line is not None and until is not None and until(line):
                return

    async def _checked(
        self, con: _RoundConsole, commands: list[str], wait_for: Callable[[str], bool] | None = None
    ) -> None:
        """Send each command and read the console after it, so the server's reply lands in the console log.

        With ``wait_for``, the read after a command lasts up to ``cheats_wait_seconds`` and ends at the first
        line it accepts.
        """
        for command in commands:
            await con.send([command])
            if wait_for is None:
                await self._read_for(con, self.round_timing.reply_seconds)
            else:
                await self._read_for(con, self.round_timing.cheats_wait_seconds, wait_for)

    async def _await_quiet_console(self, con: _RoundConsole) -> None:
        """Read until the ready line, then until the console prints nothing for a while.

        Commands sent while the server still prints its start-up are lost.
        """
        ready_by = self.clock() + READY_WAIT_SECONDS
        while True:
            line = await con.next_line(max(0.0, ready_by - self.clock()))
            if line is not None and pt.READY_LINE in line:
                break
            if self.clock() >= ready_by:
                raise infrastructure("the Linux server never printed its ready line")
        await self._await_quiet(con)

    async def _await_quiet(self, con: _RoundConsole) -> None:
        """Read until the console prints nothing for a while, or the quiet limit passes."""
        timing = self.round_timing
        quiet_by = self.clock() + timing.quiet_limit_seconds
        while self.clock() < quiet_by:
            if await con.next_line(min(timing.quiet_seconds, quiet_by - self.clock())) is None:
                break

    async def _start_bots(  # noqa: PLR0917
        self,
        con: _RoundConsole,
        bots_per_team: int,
        since: float,
        security_bots: int | None = None,
        first_line: int = 0,
        puppets: bool = False,
        round_minutes: int = 15,
        insurgents: int | None = None,
    ) -> bool:
        """Send the recipe, and re-send the round start until both teams have a bot; ``False`` on timeout.

        With ``first_line`` set (a map load after the build's start), only the console's log lines from that
        index and the game-log lines stamped at or after ``since`` count, so bots of the earlier load do not
        stand in for the new ones.
        """
        timing = self.round_timing

        def bots_joined() -> bool:
            file_lines = [
                line
                for line in pt.read_server_log_lines(pt.server_logs(con.root, since))
                if first_line == 0 or (when := pt.log_epoch(line)) is None or when >= math.floor(since)
            ]
            return pt.count_bots([*con.log_lines[first_line:], *file_lines]).missing_team(puppets) is None

        await con.send(pt.round_recipe(bots_per_team, security_bots, round_minutes, insurgents))
        sent_at = self.clock()
        next_check = sent_at + timing.join_check_seconds
        resends = 0
        while not bots_joined():
            now = self.clock()
            if now - sent_at >= timing.no_bots_seconds:
                return False
            if now >= next_check and resends < timing.max_resends:
                resends += 1
                next_check = now + timing.join_check_seconds
                if not con.running:
                    await con.send(list(pt.RESEND_COMMANDS))
            await con.next_line(max(0.01, min(timing.poll_seconds, sent_at + timing.no_bots_seconds - now)))
        return True

    async def _start_push_bots(
        self,
        con: _RoundConsole,
        bots_per_team: int,
        since: float,
        security_bots: int | None = None,
        round_minutes: int = 15,
    ) -> bool:
        """The push recipe: one bot, the nav-load restart, the setup again, then bots to each short team.

        Push does not preload the nav mesh. The first bot add loads it and restarts the game, and
        every command sent during the restart is lost, ``log on`` included. So: send one bot, read until
        ``restarting game`` and then a quiet console, send the setup again, and add one bot at a time to
        whichever team has fewer ``joined team`` lines. Returns ``False`` when a team is still short
        after too many adds or the timeout.
        """
        timing = self.round_timing

        def joined_lines() -> list[str]:
            return [*con.log_lines, *pt.read_server_log_lines(pt.server_logs(con.root, since))]

        await con.send([pt.PUSH_FIRST_BOT])
        seen_by = self.clock() + timing.restart_seconds
        restarted = False
        while self.clock() < seen_by:
            line = await con.next_line(max(0.01, min(timing.poll_seconds, seen_by - self.clock())))
            if line is not None and pt.RESTART_LINE in line:
                restarted = True
                break
        if not restarted:
            LOG.warning("push: no %r line within %g s of the first bot", pt.RESTART_LINE, timing.restart_seconds)
        quiet_by = self.clock() + timing.quiet_limit_seconds
        while self.clock() < quiet_by:
            if await con.next_line(min(timing.quiet_seconds, max(0.01, quiet_by - self.clock()))) is None:
                break
        await con.send(pt.push_setup_commands(round_minutes))
        await self._read_for(con, timing.reply_seconds)
        for _ in range(4 * max(bots_per_team, security_bots or 0)):
            team = pt.short_team(pt.count_bots(joined_lines()), bots_per_team, security_bots)
            if team is None:
                return True
            before = sum(pt.count_bots(joined_lines()).teams.values())
            await con.send([pt.PUSH_ADD[team]])
            deadline = self.clock() + timing.add_wait_seconds
            while sum(pt.count_bots(joined_lines()).teams.values()) == before and self.clock() < deadline:
                await con.next_line(max(0.01, min(timing.poll_seconds, deadline - self.clock())))
        return False

    async def _start_push_round(self, con: _RoundConsole, result: PlaytestResult) -> None:
        """Find what starts a bots-only push round: try each candidate setting until the round runs.

        Sends ``find mp_`` so the console file lists every setting the server knows. For each candidate it
        sets the value, sends the round start and waits for ``RUNNING_LINE``. It logs and records each one
        in ``result.push_candidates`` and stops at the first after which the round runs. Earlier settings stay
        in place, so each try adds to the ones before it.
        """
        con.recording = True
        con.recorded = []
        await con.send([pt.FIND_ROUND_SETTINGS])
        await self._read_for(con, self.round_timing.reply_seconds)
        con.recording = False
        for cvar, value in pt.push_candidates(con.recorded):
            await con.send([f"{cvar} {value}", *pt.push_start_commands()])
            until = self.clock() + self.round_timing.candidate_seconds
            while not con.running and self.clock() < until:
                await con.next_line(max(0.01, min(self.round_timing.poll_seconds, until - self.clock())))
            result.push_candidates.append(PushCandidate(cvar, value, con.running))
            LOG.info("push: tried %s %s: round %s", cvar, value, "started" if con.running else "did not start")
            if con.running:
                return

    def _compile_identity(self) -> str:
        """What a compiled fixture depends on besides its VMF: the compile script and the client's patch."""
        found = shutil.which(self.paths.compile_map)
        script = Path(found).read_bytes() if found else self.paths.compile_map.encode()
        return f"{hashlib.sha256(script).hexdigest()} {pt.patch_version(self.paths.client_root)}"

    async def _engine_bsp(self, request: EngineCheckInput, folder: Path, result: EngineCheckResult) -> bool:
        """Put the compiled fixture in the build folder, from the cache or a compile; False when it fails."""
        vmf = folder / f"{request.map_name}.vmf"
        bsp = folder / f"{request.map_name}.bsp"
        try:
            key = ec.bsp_cache_key(vmf.read_bytes(), self._compile_identity())
        except OSError as exc:
            raise infrastructure(f"cannot read {vmf.name}: {exc}") from exc
        cache = self.paths.artifacts_root / ENGINE_BSP_CACHE
        cached = cache / f"{key}.bsp"
        if cached.is_file() and not cached.is_symlink():
            shutil.copyfile(cached, bsp)
            result.bsp_cached = True
            return True
        try:
            compiled = await self.compile(CompileInput(build_id=request.build_id, map_name=request.map_name))
        except ApplicationError as exc:
            if exc.non_retryable and exc.type in {"compile_error", "leak"}:
                result.status = "compile_failed"
                result.errors.append(f"the fixture did not compile: {exc.type}")
                result.files += [n for n in ("compile.log",) if (folder / n).is_file()]
                return False
            raise
        result.compile_seconds = compiled.compile_seconds
        result.files += [n for n in compiled.files if n == "compile.log"]
        cache.mkdir(parents=True, exist_ok=True)
        partial = cache / f"{key}.bsp.{secrets.token_hex(4)}"
        shutil.copyfile(bsp, partial)
        partial.replace(cached)
        return True

    @activity.defn(name="engine_check")
    @stamp_start
    async def engine_check(self, request: EngineCheckInput) -> EngineCheckResult:
        """Play the engine check's runs on up to ``ec.LANES`` round servers at once and read their logs.

        Writes ``measure.json``, ``aim.json`` and ``aim_range.json`` to the build folder; the caller compares
        them with its
        golden values. The fixture's BSP stays out of the served files.
        """
        if request.map_name != ec.MAP_NAME:
            raise ApplicationError(
                f"the engine check plays {ec.MAP_NAME}, not {request.map_name!r}", non_retryable=True
            )
        folder = self.folder(request.build_id, request.map_name)
        try:
            # The measurement puppet buys each weapon with a Security class that can carry it.
            lanes, found, nav = self._engine_plan(request, folder)
        except (ec.EngineCheckError, th.TheaterError) as exc:
            raise ApplicationError(str(exc), non_retryable=True) from exc
        result = EngineCheckResult(status="ok", builder_tag=builder_tag(os.environ))
        activity_began = self.clock()
        plugin = await self._engine_plugin(folder, result)
        if result.status != "ok":
            return result
        if not await self._engine_bsp(request, folder, result):
            return result
        root = self.paths.server_root
        roots, gamedata = self._engine_servers(request.map_name, folder, plugin, len(lanes))
        logs: dict[str, list[str]] = {}
        runs: dict[str, EngineRunResult] = {}

        async def play_lane(number: int, lane: Sequence[ec.EngineRun]) -> None:
            for run in lane:
                runs[run.name], logs[run.name] = await self._engine_attempts(
                    run, request, number, roots[number - 1], folder, nav=nav
                )

        lanes_began = self.clock()
        result.setup_seconds = round(lanes_began - activity_began, 1)
        try:
            async with heartbeating():
                await asyncio.gather(*(play_lane(n, lane) for n, lane in enumerate(lanes, start=1)))
        finally:
            lanes_ended = self.clock()
            pt.remove_round_clones(root)
            _restore_gamedata(root, self.paths.sourcemod_home, gamedata)
        order = [run.name for lane in lanes for run in lane]
        result.runs = [runs[name] for name in order if name in runs]
        result.files += [name for n in order for name in ec.run_files(n) if (folder / name).is_file()]
        complete = {name: lines for name, lines in logs.items() if runs[name].status == "ok"}
        # A finished run whose plugin left out a planned step fails too: no golden value shows the gap.
        failed = [f"{run.name}: {run.status}: {run.error}" for run in result.runs if run.status != "ok"]
        failed += [*ec.missing_step_errors(lanes, complete), *ec.bot_flag_errors(lanes, logs)]
        if failed:
            result.status = "runs_failed"
            result.errors += failed
        stalled = {name: lines for name, lines in logs.items() if runs[name].status == "timeout"}
        try:
            measure, aim, aim_range = ec.results(lanes, complete, request.weapons, stalled)
        except ValueError as exc:
            result.status = "unreadable"
            result.errors.append(f"the run logs do not read: {exc}")
            return result
        result.failed_steps = ec.failed_steps(measure)
        result.files += _write_engine_results(folder, measure, aim, aim_range)
        _write_run_results(folder, complete, found, result)
        if request.damage and found is not None:
            result.files += _write_theater_compare(folder, found, measure)
        result.finish_seconds = round(self.clock() - lanes_ended, 1)
        return result

    def _engine_plan(
        self, request: EngineCheckInput, folder: Path
    ) -> tuple[list[list[ec.EngineRun]], th.Theater | None, Path | None]:
        """The lanes of the check, the theater the server plays (``None`` when the server has none) and the
        upload's nav mesh when a run asks for bots (``None`` without such a run)."""
        _refuse_unknown_options(request)
        found = tc.read_theater(self.paths.server_root / pt.GAME / th.VPK_NAME, request.theater)
        slots = None if found is None else tc.weapon_slots(found, sorted(request.weapons))
        if request.round_rules:
            return [[ec.round_rules_run()], [ec.counterattack_run()]], found, None
        work = None
        if request.damage:
            if found is None:
                raise ec.EngineCheckError("the damage lane needs the server's theater, and the server has none")
            work = ed.damage_work(
                found,
                request.damage_armour,
                request.damage_weapons,
                request.damage_distances,
                request.damage_shots,
                walls=request.damage_walls,
            )
        magazine = None
        if request.magazine_weapon is not None:
            magazine = ec.MagazineSequence(
                request.magazine_weapon, tuple(request.magazine_upgrades), tuple(request.magazine_pattern)
            )
            if found is None:
                raise ec.EngineCheckError("the magazine run needs the server's theater, and the server has none")
            sections = th.records(found)
            magazine.check_theater(
                [record.name for record in sections["weapons"]], [record.name for record in sections["weapon_upgrades"]]
            )
        reload_press, combat = None, None
        if request.measure_steps:
            reload_press, combat = ec.measure_step_work(
                request.measure_steps, request.measure_grenades, request.measure_weapons, request.measure_armour
            )
            if found is None:
                raise ec.EngineCheckError("the measure steps need the server's theater, and the server has none")
            sections = th.records(found)
            weapons = [record.name for record in sections["weapons"]]
            reload_press = reload_press.check_theater(found)
            combat.check_theater(weapons, [record.name for record in sections["player_gear"]])
        if request.ammo:
            if found is None:
                raise ec.EngineCheckError("the ammunition run needs the server's theater, and the server has none")
            sections = th.records(found)
            ec.check_ammo_theater(
                [record.name for record in sections["weapons"]], [record.name for record in sections["player_gear"]]
            )
        _check_run_guns(request, found)
        lanes = ec.plan(
            request.weapons,
            slots,
            work,
            magazine,
            request.light_rounds,
            cache=request.cache,
            burst=request.burst,
            reload_press=reload_press,
            ammo=request.ammo,
            combat=combat,
            stock_fire=request.stock_fire,
            movement=request.movement,
            bot_fire=request.bot_fire,
        )
        nav = self._engine_nav(request.map_name, folder) if any(run.bots for lane in lanes for run in lane) else None
        return lanes, found, nav

    def _engine_nav(self, map_name: str, folder: Path) -> Path:
        """The upload's nav mesh of the fixture, for runs with bots; raises a non-retryable error when the
        upload has none or the nav was made from another VMF (the message names both hashes)."""
        nav = folder / f"{map_name}.nav"
        recorded = folder / f"{map_name}{ec.NAV_SOURCE_SUFFIX}"
        for path in (nav, recorded):
            if not path.is_file() or path.is_symlink():
                raise ApplicationError(
                    f"a run asks for bots, and the upload has no {path.name}: bots need the fixture's nav mesh",
                    non_retryable=True,
                )
        try:
            error = ec.nav_source_error((folder / f"{map_name}.vmf").read_bytes(), recorded.read_bytes())
        except OSError as exc:
            raise infrastructure(f"cannot read the fixture: {exc}") from exc
        if error is not None:
            raise ApplicationError(error, non_retryable=True)
        return nav

    async def _engine_attempts(
        self, run: ec.EngineRun, request: EngineCheckInput, number: int, root: Path, folder: Path, *, nav: Path | None
    ) -> tuple[EngineRunResult, list[str]]:
        """Play ``run`` on round server ``number``, again when the server died before the plugin said anything.

        Such a server never played; the game sometimes loses its Steam handshake when servers start together.
        The game fills the Insurgent team with its own bots in every run, and with a nav mesh they hunt the
        puppet; so only a run that asks for bots plays with ``nav`` beside the map.
        """
        run_nav = _install_engine_nav(nav, root) if run.bots else None
        try:
            for _ in range(ENGINE_START_ATTEMPTS - 1):
                played, lines = await self._engine_run(
                    run, request.map_name, number, root, folder, theater=request.theater
                )
                if played.status != "crashed" or any(ec.PLUGIN_LINE in line for line in lines):
                    return played, lines
            return await self._engine_run(run, request.map_name, number, root, folder, theater=request.theater)
        finally:
            if run_nav is not None:
                run_nav.unlink(missing_ok=True)

    def _engine_servers(
        self, map_name: str, folder: Path, plugin: Path | None, count: int
    ) -> tuple[list[Path], list[str]]:
        """Prepare the server folder with the check's plugin and clone it ``count`` times.

        Returns the clones and the gamedata file names the upload's plugin put in place.
        """
        root = self.paths.server_root
        try:
            pt.prepare_clone(root, map_name, folder / f"{map_name}.bsp", folder / f"{map_name}.txt")
            pt.install_sourcemod(root, self.paths.sourcemod_home, puppets=True, puppet_charges=False)
            gamedata = _install_upload_plugin(root, folder, plugin)
            x64_console = pt.console_log(root)
            if x64_console.is_file() and not x64_console.is_symlink():
                x64_console.replace(x64_console.with_name(pt.CLONE_X64_CONSOLE))
            return [pt.clone_for_round(root, number) for number in range(1, count + 1)], gamedata
        except OSError as exc:
            raise infrastructure(f"could not prepare the round servers: {exc}") from exc

    async def _engine_plugin(self, folder: Path, result: EngineCheckResult) -> Path | None:
        """Compile the upload's plugin source, if it has any; the compiled plugin, or None for the baked one.

        Records which plugin runs in ``result``. A compile error sets ``plugin_compile_failed`` and
        names spcomp's error lines.
        """
        source = folder / ps.PLUGIN_DIR
        if not source.is_dir() or source.is_symlink():
            return None
        files = {p.name: p.read_bytes() for p in sorted(source.iterdir()) if p.is_file() and not p.is_symlink()}
        result.plugin = "tar"
        result.plugin_sha256 = ps.source_sha256(files)
        scripting = self.paths.sourcemod_home / SOURCEMOD_SCRIPTING
        spcomp = scripting / SPCOMP
        if not spcomp.is_file():
            raise infrastructure(f"the image has no {spcomp} to compile the check's plugin")
        out = folder / PLUGIN_BUILD / pt.PUPPET_PLUGIN
        out.parent.mkdir(exist_ok=True)
        out.unlink(missing_ok=True)
        command = [
            str(spcomp),
            f"-i{source}",
            f"-i{scripting / 'include'}",
            "-o",
            str(out),
            str(source / ps.PLUGIN_MAIN),
        ]
        began = self.clock()
        process = await _start(
            *command, cwd=scripting, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
        )
        try:
            output, _ = await asyncio.wait_for(process.communicate(), PLUGIN_COMPILE_SECONDS)
        except TimeoutError:
            await _stop(process)
            raise infrastructure(f"spcomp did not finish in {PLUGIN_COMPILE_SECONDS:g} s") from None
        result.plugin_compile_seconds = round(self.clock() - began, 1)
        text = output.decode("utf-8", "replace")
        (folder / ps.PLUGIN_COMPILE_LOG).write_text(text, encoding="utf-8")
        result.files.append(ps.PLUGIN_COMPILE_LOG)
        if process.returncode != 0 or not out.is_file():
            errors = [line.strip() for line in text.splitlines() if "error" in line.lower()]
            result.status = "plugin_compile_failed"
            result.errors.append(
                f"the plugin source did not compile (spcomp exit {process.returncode}): "
                + ("; ".join(errors[:PLUGIN_ERROR_LINES]) or "no error line, see " + ps.PLUGIN_COMPILE_LOG)
            )
            return None
        return out

    async def _engine_run(
        self, run: ec.EngineRun, map_name: str, number: int, root: Path, folder: Path, *, theater: str | None = None
    ) -> tuple[EngineRunResult, list[str]]:
        """One run on its own server: the plugin's lines, and how the run ended."""
        pt.write_puppet_config(root, run.puppets, NO_BRAIN_URL, run.convar_lines(), insurgent_count=run.insurgents)
        write_run_files(root, run)
        command = pt.round_server_command(map_name, pt.MODE, None, pt.round_port(number), theater)
        LOG.info("engine run %s server command: %s", run.name, pt.command_line_text(command))
        since = time.time()
        began = self.clock()
        server = await _start(
            *command,
            cwd=root,
            env=pt.round_server_env(root),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        assert server.stdin is not None
        assert server.stdout is not None
        log_lines: list[str] = []
        status: EngineRunStatus = "ok"
        error: str | None = None
        started = lead = tail = 0.0
        stop_began = self.clock()
        log_name, console_name = ec.run_files(run.name)
        try:
            with (
                (folder / log_name).open("w", encoding="utf-8") as log,
                (folder / console_name).open("w", encoding="utf-8") as console,
            ):
                con = _RoundConsole(
                    stdin=server.stdin,
                    stdout=server.stdout,
                    log=log,
                    console=console,
                    log_lines=log_lines,
                    root=root,
                    sleep=self.sleep,
                    line_gap_seconds=self.round_timing.line_gap_seconds,
                )
                status, error, started, lead, tail = await self._engine_run_lines(run, con, began)
                stop_began = self.clock()
                if status != "crashed":
                    await self._quit_server(con, server, ENGINE_STOP_SECONDS)
        except ApplicationError as exc:
            status, error = "crashed", str(exc)
        finally:
            await _stop(server, ENGINE_STOP_SECONDS)
        stopped = round(self.clock() - stop_began, 1)
        merged = pt.merge_log_lines(pt.read_server_log_lines(pt.server_logs(root, since)), log_lines)
        (folder / log_name).write_text("".join(line + "\n" for line in merged), encoding="utf-8")
        seconds = round(self.clock() - began, 1)
        result = EngineRunResult(
            name=run.name,
            status=status,
            seconds=seconds,
            error=error,
            start_seconds=started,
            lead_seconds=lead,
            tail_seconds=tail,
            stop_seconds=stopped,
            step_seconds=ec.step_game_seconds(merged),
        )
        return result, merged

    async def _engine_run_lines(
        self, run: ec.EngineRun, con: _RoundConsole, began: float
    ) -> tuple[EngineRunStatus, str | None, float, float, float]:
        """Read the run's console until the plugin's last line; the run's status, its error and three wall
        times: the server start until it took the start commands, the start commands until the plugin's
        first line, and the last step line until the run's end.

        The run times out when no step ends for ``engine_step_seconds`` (counted from the start commands)
        or the whole run passes ``engine_run_seconds``.
        """
        progress = ec.RunProgress()
        started = 0.0
        sent = self.clock()
        try:
            await self._await_quiet_console(con)
            started = round(self.clock() - began, 1)
            await con.send(run.start_commands())
            sent = self.clock()
            step_by = self.clock() + self.paths.engine_step_seconds
            run_by = began + self.paths.engine_run_seconds
            while (left := min(step_by, run_by) - self.clock()) > 0:
                line = await con.next_line(min(left, HEARTBEAT_SECONDS))
                if line is None:
                    continue
                if run.finished(line):
                    return "ok", None, started, *self._run_gaps(progress, sent)
                if progress.read(line, self.clock()):
                    step_by = self.clock() + self.paths.engine_step_seconds
        except EOFError:
            return "crashed", "the server exited:\n" + "\n".join(con.tail), started, 0.0, 0.0
        gaps = self._run_gaps(progress, sent)
        if self.clock() >= run_by:
            return "timeout", f"the run passed {self.paths.engine_run_seconds:g} s, {progress.where()}", started, *gaps
        return "timeout", progress.timeout_error(self.paths.engine_step_seconds), started, *gaps

    def _run_gaps(self, progress: ec.RunProgress, sent: float) -> tuple[float, float]:
        """The wall seconds from the start commands to the plugin's first line, and from the last step
        line (the start commands, if no step ended) to now."""
        lead = (progress.first_at - sent) if progress.first_at is not None else 0.0
        last = progress.last_step_at if progress.last_step_at is not None else sent
        return round(max(0.0, lead), 1), round(max(0.0, self.clock() - last), 1)

    @activity.defn(name="write_summary")
    async def write_summary(self, request: SummaryInput) -> None:
        # A tag already set names the worker that played the game; keep it.
        if request.summary.builder_tag is None:
            request.summary.builder_tag = builder_tag(os.environ)
        write_summary(request.summary, self.folder(request.summary.build_id))
