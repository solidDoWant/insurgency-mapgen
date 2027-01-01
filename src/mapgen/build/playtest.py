"""The parts of a playtest that need no game: commands, the clone, the nav, bots and artifacts.

The nav is generated on the x64 dedicated server under Wine, which runs only in
GUI mode on a 24-bit Xvfb screen and is driven over RCON. The bot round runs on
the 32-bit Linux server from the same clone, whose stdin is its console: after
the console prints ``Setting breakpad`` and then goes quiet, the round recipe is
written there one line at a time.
"""

from __future__ import annotations

import collections
import datetime
import logging
import math
import os
import re
import shlex
import shutil
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from mapgen.build import theater
from mapgen.build.friendly_fire import friendly_fire
from mapgen.build.models import (
    DIRECTOR_CACHE_RANGE,
    DIRECTOR_CACHE_SECONDS,
    DIRECTOR_WAVE_SECONDS,
    GameRound,
    LoadoutRefusal,
    RoundResult,
    SlotLoadout,
    TheaterRecord,
)
from mapgen.build.puppet_loadout import LOADOUT_FILE, file_text, read_loadout
from mapgen.build.puppet_rack import count_puppet_racks
from mapgen.build.puppet_stuck import Obstacle, is_door_states_line, read_puppet_lines
from mapgen.build.stuck import count_stuck_episodes
from mapgen.build.telemetry import RoundTelemetry, parse_round
from mapgen.model.botlog import parse_log

GAME = "insurgency"
MODE = "checkpoint"
PORT = 27015
MAX_PLAYERS = 32
DISPLAY = ":99"
# An 8-bit screen, or none, makes the x64 server fall back to Wine's text console, which crashes.
XVFB_SCREEN = "1024x768x24"
READY_LINE = "Setting breakpad"
# The console line that shows the round is running; until then the round start is re-sent.
RUNNING_LINE = "GR_STATE_RND_RUNNING"
# What the worker writes before each command it sends, so the console file shows what it sent and when.
SENT_MARKER = "mapgen-sent:"
# The x64 server's console.log, under its name in the build folder.
NAV_SERVER_LOG = "server-x64.log"
# What the Wine process and Xvfb print (stdout and stderr together); a server that dies early writes no console.
NAV_SERVER_OUTPUT_LOG = "server-x64-output.log"
XVFB_OUTPUT_LOG = "xvfb-output.log"
# What the Linux round server leaves: everything it printed, its -condebug copy, and its logs/*.log lines.
ROUND_CONSOLE = "console-linux.log"
ROUND_CONDEBUG = "console.log"
ROUND_LOGS = "server-logs.log"
# One file per round (1-based) with the plugin's position samples; a build plays at most this many rounds.
MAX_ROUNDS = 3
ROUND_TELEMETRY = tuple(f"telemetry-{i}.jsonl" for i in range(1, MAX_ROUNDS + 1))
# One file per round with the puppet brain's recording (``mapgen.build.brain.recording_name`` names them).
ROUND_RECORDINGS = tuple(f"puppets-round-{i}.json" for i in range(1, MAX_ROUNDS + 1))


def round_file(name: str, number: int) -> str:
    """The per-round file name for round ``number`` (1-based): round 1 keeps ``name``, round 2 is ``stem-2.ext``."""
    if number == 1:
        return name
    stem, dot, ext = name.rpartition(".")
    return f"{stem}-{number}{dot}{ext}"


SERVER_LOG = "server.log"
ROUND_FILE_NAMES = tuple(
    round_file(name, i)
    for i in range(1, MAX_ROUNDS + 1)
    for name in (SERVER_LOG, ROUND_CONSOLE, ROUND_CONDEBUG, ROUND_LOGS)
)
# The clone of the server a further round runs in, inside the main clone; rounds do not share log files.
ROUND_CLONE_DIR = ".rounds"
# The x64 server's console.log, renamed inside the clone before the Linux server starts.
CLONE_X64_CONSOLE = "console-x64.log"
# The grid step of nav_generate, and the longest side of an area in grid steps. Without the cap,
# open flat floor becomes areas of 800 units, far coarser than the stock navs bots patrol on.
NAV_GRID_UNITS = 25
NAV_AREA_MAX_CELLS = 3
NAV_AREA_MAX_SIDE = NAV_GRID_UNITS * NAV_AREA_MAX_CELLS
NAV_COMMANDS = ("sv_cheats 1", f"nav_area_max_size {NAV_AREA_MAX_CELLS}", "nav_generate")
# A round counts when it reaches its length, or ends with Round_Win after this long.
MIN_ROUND_WIN_MINUTES = 5
# ``mp_roundtime`` is ``round_minutes * 60`` seconds for each objective: the game resets the clock at each
# capture. Our own cutoff only guards against a game that never ends the round, so it sits this many seconds
# above the longest possible round (every objective running its full time).
CUTOFF_MARGIN_SECONDS = 60
CONSOLE_TAIL_LINES = 50
SECURITY = "security"
INSURGENT = "insurgent"

_MAP_NAME = re.compile(r"mg_[a-z0-9_]+_coop")
# This project's measurement map (``tests/fixtures/src/fixture_measure.vmf``), which the engine check plays.
MEASURE_FIXTURE = "fixture_measure"
# A stock map's name: a plain file stem, never one of this project's ``mg_`` names.
STOCK_MAP_NAME = re.compile(r"(?!mg_)[a-z0-9_]{1,64}")
_JOINED = re.compile(r'^L [^"]*"(?P<name>[^"<]*)<\d+><BOT><[^>]*>" joined team "#Team_(?P<team>\w+)"')
_ENTERED = re.compile(r'^L [^"]*"(?P<name>[^"<]*)<\d+><BOT><[^>]*>" entered the game')
_LEFT = re.compile(r'^L [^"]*"(?P<name>[^"<]*)<\d+><BOT><[^>]*>" disconnected')
# A map change ends every connection, with or without a line for each.
_MAP_CHANGE = re.compile(r'^L [^"]*: Loading map "')
# The puppet that mapgen_director adds as co-op's escort leader. It is not a measured bot, so it is
# left out of bot counts, kills and stuck events.
LEADER_NAME = "mapgen_leader"
_LEADER_TAG = f'"{LEADER_NAME}<'

_NEW_GAME = re.compile(r"Host_NewGame on map (?P<name>\S+)$")
_LOADED_MARKERS = ("Gamerules: entering state", "CCrashHandler - Attached and ready")
_LOG_STAMP = re.compile(r"^L (\d\d)/(\d\d)/(\d{4}) - (\d\d):(\d\d):(\d\d): ")
_PATCH = re.compile(r"^\s*PatchVersion\s*=\s*(\S+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class RoundTiming:
    """Every wait around sending the recipe, in seconds; tests inject small values."""

    # The console must print nothing for this long before the recipe is sent ...
    quiet_seconds: float = 5.0
    # ... but the recipe goes out after this long even if it never goes quiet.
    quiet_limit_seconds: float = 45.0
    # The pause after each written line.
    line_gap_seconds: float = 0.5
    # Without a bot in the game log this long after the last send, the restart is sent again.
    join_check_seconds: float = 60.0
    max_resends: int = 2
    # Without a bot this long after the recipe, the round fails.
    no_bots_seconds: float = 180.0
    # How often the logs folder is read while waiting for bots.
    poll_seconds: float = 1.0
    # While a round runs, ``stats`` goes to the console this often so the log shows the server's frame rate.
    stats_seconds: float = 60.0
    # Cheat commands wait for the server to confirm ``sv_cheats 1``; without a reply they go out after this long.
    cheats_wait_seconds: float = 5.0
    # The console is read this long after each objective-check command, so the server's reply is logged with it.
    reply_seconds: float = 1.0
    # The most the failed-capture diagnostic waits for a reply that may come late.
    reply_wait_seconds: float = 10.0
    # A bot spawns protected (30 s); it is moved only after this long.
    spawn_protection_seconds: float = 32.0
    # The cache's explosion is sent this long after the plugin logs the stage's start, and again this long
    # after each send; an explosion sent while the server still sets the stage up does nothing.
    cache_interval_seconds: float = 10.0
    # Explosions sent for one cache before the stage fails: one every interval, 90 s in all.
    cache_attempts: int = 9
    # Push mode: the server must print ``restarting game`` this long after the first bot is added
    # (the nav mesh loads on demand), and goes quiet afterwards; else the setup goes out anyway.
    restart_seconds: float = 120.0
    # Push mode: each bot add waits this long for the ``joined team`` line it should cause.
    add_wait_seconds: float = 10.0
    # Push mode: each candidate setting gets this long to bring the round to ``RUNNING_LINE``.
    candidate_seconds: float = 30.0


ROUND_TIMING = RoundTiming()
# Re-sent while the round has not reached ``RUNNING_LINE``.
RESEND_COMMANDS = ("mp_waitingforplayers_cancel 1", "mp_restartround 1")


def round_time_command(round_minutes: int) -> str:
    """The setting that gives the round its length; the game ends the round when it runs out."""
    return f"mp_roundtime {round_minutes * 60}"


def round_recipe(
    bots_per_team: int, security_bots: int | None = None, round_minutes: int = 15, insurgents: int | None = None
) -> list[str]:
    """The console commands that start a bot round; sent one line at a time once the console is quiet.

    ``security_bots`` sets the Security count when it differs from ``bots_per_team``, the Insurgent count.
    ``round_minutes`` becomes the game's own time limit for each objective.

    The game kicks or adds bots until the Insurgent team has ``ins_bot_count_checkpoint`` players, puppets
    included, so it is sent the team's size: ``insurgents``, or ``bots_per_team`` when unset."""
    return [
        "log on",
        "sv_logecho 1",
        round_time_command(round_minutes),
        "mp_checkpoint_counterattack_disable 1",
        f"ins_bot_count_checkpoint {bots_per_team if insurgents is None else insurgents}",
        "mp_coop_ai_teammates 1",
        "mp_coop_ai_teammate_count 0",
        f"ins_bot_add_t2 {bots_per_team}",
        f"ins_bot_add {bots_per_team if security_bots is None else security_bots}",
        "mp_waitingforplayers_cancel 1",
        "mp_restartround 1",
    ]


# Push mode: the first bot add makes the server load the nav mesh and restart the game.
RESTART_LINE = "restarting game"
PUSH_FIRST_BOT = "ins_bot_add 1"
# The server command that lists the PvP bot commands; its output goes to the round console log.
FIND_BOT_COMMANDS = "find ins_bot"
# Each add puts one bot on a team: ``ins_bot_add`` is the Security command, ``ins_bot_add_t2`` the Insurgent one.
PUSH_ADD = {SECURITY: "ins_bot_add 1", INSURGENT: "ins_bot_add_t2 1"}


def push_setup_commands(round_minutes: int = 15) -> list[str]:
    """What is sent again after the nav-load restart, which drops everything sent before it."""
    return ["log on", "sv_logecho 1", round_time_command(round_minutes), FIND_BOT_COMMANDS]


# The console command whose output lists every ``mp_`` setting the server knows.
FIND_ROUND_SETTINGS = "find mp_"
# Settings the owner's server config sets (they are tried whether or not the server lists them) ...
PUSH_CANDIDATES_CONFIGURED = (("mp_minteamplayers", "1"), ("mp_timer_pregame", "1"), ("mp_timer_preround", "1"))
# ... then player minimums and warm-up times, tried only when the ``find mp_`` output lists them.
PUSH_CANDIDATES_LISTED = (("mp_minplayers", "0"), ("mp_waitingforplayers_time", "0"), ("mp_joinwaittime", "0"))
_LISTED_SETTING = re.compile(r"^\s*(mp_[a-z0-9_]+)\b")


def push_candidates(find_lines: Sequence[str]) -> list[tuple[str, str]]:
    """The settings to try, in order: the configured ones, then the listed ones from ``find_lines``."""
    listed = {m.group(1) for line in find_lines if (m := _LISTED_SETTING.match(line))}
    return [*PUSH_CANDIDATES_CONFIGURED, *(c for c in PUSH_CANDIDATES_LISTED if c[0] in listed)]


def push_start_commands() -> list[str]:
    return ["mp_waitingforplayers_cancel 1", "mp_restartround 1"]


def short_team(counts: BotCounts, bots_per_team: int, security_bots: int | None = None) -> str | None:
    """The team that has fewer bots than it should (Security first on a tie), or ``None`` when both are full.

    Insurgents want ``bots_per_team``; Security wants ``security_bots``, or ``bots_per_team`` when unset."""
    want = {SECURITY: bots_per_team if security_bots is None else security_bots, INSURGENT: bots_per_team}
    short = [t for t in (SECURITY, INSURGENT) if counts.teams.get(t, 0) < want[t]]
    if not short:
        return None
    return min(short, key=lambda t: counts.teams.get(t, 0))


def xvfb_command() -> list[str]:
    return ["Xvfb", DISPLAY, "-screen", "0", XVFB_SCREEN]


def nav_server_command(server_root: Path, map_name: str, rcon_password: str) -> list[str]:
    """The x64 server under Wine, in GUI mode (no ``-console``), with RCON on."""
    return [
        "wine",
        str(server_root / "srcds_x64.exe"),
        "-game",
        GAME,
        "-usercon",
        "-norestart",
        "-nohltv",
        # The console goes to <game>/console.log: the GUI server has no stdout to read.
        "-condebug",
        "-port",
        str(PORT),
        "-maxplayers",
        str(MAX_PLAYERS),
        "+sv_lan",
        "1",
        # A hibernating server with no players never finishes loading the map.
        "+sv_hibernate_when_empty",
        "0",
        "+rcon_password",
        rcon_password,
        "+map",
        f"{map_name} {MODE}",
    ]


def round_server_command(
    map_name: str,
    mode: str = MODE,
    tickrate: int | None = None,
    port: int = PORT,
    theater: str | None = None,
) -> list[str]:
    """The 32-bit Linux server, run from the clone's root with :func:`round_server_env`.

    ``-tickrate`` is only on the command line when a rate is asked for, and
    ``+mp_theater_override`` only when a named theater is asked for (the stock theater otherwise).
    """
    # Line-buffered, so each console line reaches the worker as it is printed.
    return [
        "stdbuf",
        "-oL",
        "-eL",
        "./srcds_linux",
        "-game",
        GAME,
        "-console",
        "-condebug",
        "-norestart",
        "-nohltv",
        "-port",
        str(port),
        "-maxplayers",
        str(MAX_PLAYERS),
        *(["-tickrate", str(tickrate)] if tickrate is not None else []),
        "+sv_lan",
        "1",
        "+sv_hibernate_when_empty",
        "0",
        *(["+mp_theater_override", theater] if theater is not None else []),
        "+map",
        f"{map_name} {mode}",
    ]


def command_line_text(command: Sequence[str]) -> str:
    """The command as one shell-quoted line, as it appears in the worker log and the console file."""
    return shlex.join(command)


def reported_tick_interval(lines: Iterable[str]) -> float | None:
    """The last tick interval the plugin logged in any of the server's log lines, or ``None``.

    The plugin logs it when a game round starts, which is before the timed window that
    splits the log into rounds, so the whole log is read.
    """
    return parse_round(lines).tick_interval


def round_server_env(server_root: Path) -> dict[str, str]:
    # srcds_run would set this; srcds_linux is started directly to own its stdin.
    return {"LD_LIBRARY_PATH": f"{server_root / 'bin'}:{server_root}"}


def round_port(number: int) -> int:
    """The port of round ``number`` (1-based): 27015 for round 1, 27016 for round 2."""
    return PORT + number - 1


def clone_for_round(server_root: Path, number: int) -> Path:
    """The server folder of round ``number``: the main clone itself for round 1.

    A further round gets a copy of the clone made of hard links (a file is copied when it cannot
    be linked), so the server binary, the map and the plugins are not copied again. Two servers in one
    folder would write the same ``insurgency/console.log`` and ``insurgency/logs``; here each folder
    has its own, so those two are left out. Files the server rewrites in place are shared; the round
    server only adds files.
    """
    if number == 1:
        return server_root
    target = server_root / ROUND_CLONE_DIR / str(number)
    shutil.rmtree(target, ignore_errors=True)
    skip = {server_root / ROUND_CLONE_DIR, console_log(server_root), server_root / GAME / "logs"}
    _link_tree(server_root, target, skip)
    (target / GAME / "logs").mkdir(parents=True, exist_ok=True)
    return target


def _link_tree(source: Path, target: Path, skip: set[Path]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(source.iterdir()):
        if entry in skip:
            continue
        dest = target / entry.name
        if entry.is_symlink():
            dest.symlink_to(entry.readlink())
        elif entry.is_dir():
            _link_tree(entry, dest, skip)
        else:
            try:
                os.link(entry, dest)
            except OSError:
                shutil.copy2(entry, dest)


def remove_round_clones(server_root: Path) -> None:
    shutil.rmtree(server_root / ROUND_CLONE_DIR, ignore_errors=True)


def maps_dir(server_root: Path) -> Path:
    return server_root / GAME / "maps"


def _base_name(map_name: str) -> str:
    return map_name.removesuffix("_coop")


def check_map_name(map_name: str) -> None:
    """Only this project's maps go into the clone, so cleaning it never touches a stock map."""
    if map_name != MEASURE_FIXTURE and _MAP_NAME.fullmatch(map_name) is None:
        raise ValueError(f"not a generated map name: {map_name!r}")


def check_stock_map_name(map_name: str) -> None:
    if STOCK_MAP_NAME.fullmatch(map_name) is None:
        raise ValueError(f"not a stock map name: {map_name!r}")


def _regular_in_maps(maps: Path, name: str) -> Path | None:
    path = maps / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != maps.resolve():
        return None
    return path


def stock_nav(server_root: Path, map_name: str) -> Path | None:
    """The nav the game loads for a stock map: ``<map>.nav``, else the base map's (``contact.nav``).

    ``None`` when neither is a regular file in the maps folder, or the name is not a stock map's.
    """
    if STOCK_MAP_NAME.fullmatch(map_name) is None:
        return None
    maps = maps_dir(server_root)
    for name in (f"{map_name}.nav", f"{_base_name(map_name)}.nav"):
        path = _regular_in_maps(maps, name)
        if path is not None:
            return path
    return None


def stock_map_present(server_root: Path, map_name: str) -> bool:
    """Whether the clone ships the stock map's BSP and a nav as regular files in its maps folder."""
    check_stock_map_name(map_name)
    return (
        _regular_in_maps(maps_dir(server_root), f"{map_name}.bsp") is not None
        and stock_nav(server_root, map_name) is not None
    )


def prepare_clone(server_root: Path, map_name: str, bsp: Path, script: Path) -> Path:
    """Remove what an earlier attempt left of this map, then copy the BSP and its map script in.

    Checkpoint mode reads the map script ``<map>.txt`` from the maps folder; without it
    the map never loads.
    """
    check_map_name(map_name)
    maps = maps_dir(server_root)
    for name in (f"{map_name}.bsp", f"{map_name}.txt", f"{map_name}.nav", f"{_base_name(map_name)}.nav"):
        (maps / name).unlink(missing_ok=True)
    target = maps / f"{map_name}.bsp"
    shutil.copyfile(bsp, target)
    shutil.copyfile(script, maps / f"{map_name}.txt")
    return target


SOURCEMOD_HOME = Path("/opt/sourcemod")
SOURCEMOD_PLUGINS = Path("addons") / "sourcemod" / "plugins"
# Loaded only for rounds that ask for it (``director``); the image keeps it in ``plugins/disabled``.
DIRECTOR_PLUGIN = "mapgen_director.smx"
# Loads the copy the image keeps in ``plugins/disabled``, for a round that holds the director back.
DIRECTOR_LOAD_COMMAND = f"sm plugins load disabled/{DIRECTOR_PLUGIN}"
# The director's settings; SourceMod runs it when the plugin loads (``AutoExecConfig``).
DIRECTOR_CONFIG = Path("cfg") / "sourcemod" / "mapgen_director.cfg"


# Loaded only for rounds with puppets; the image keeps it in ``plugins/disabled``.
PUPPET_PLUGIN = "mapgen_puppet.smx"
# The puppet plugin's settings; SourceMod runs it when the plugin loads (``AutoExecConfig``).
PUPPET_CONFIG = Path("cfg") / "sourcemod" / "mapgen_puppet.cfg"


def write_puppet_config(
    server_root: Path,
    count: int,
    url: str,
    extra: Sequence[str] = (),
    *,
    insurgent_count: int = 0,
    rack: bool = True,
    movement_helpers: bool = False,
    loadout: Mapping[str, SlotLoadout] | None = None,
    loadout_theater: theater.Theater | None = None,
) -> None:
    """Write the puppet plugin's settings for the round server in ``server_root``, ``extra`` lines last.

    ``count`` is the Security puppet count, ``insurgent_count`` the Insurgent one. ``rack`` makes each puppet
    rack its firearms after a spawn or a resupply. ``movement_helpers`` is for scripted puppets only:
    a blocked puppet walks out of the line of fire, and a stuck one jumps and steps aside. ``loadout`` is what
    the Security puppets of each squad slot buy (``mapgen.build.puppet_loadout``), and ``loadout_theater`` the
    server's theater, which says where to buy the explosives.

    A round server folder shares its files with the main clone by hard links, so the old file is removed
    first: writing in place would change every round's settings.
    """
    config = server_root / GAME / PUPPET_CONFIG
    config.parent.mkdir(parents=True, exist_ok=True)
    config.unlink(missing_ok=True)
    loadout_file = server_root / GAME / LOADOUT_FILE
    loadout_file.unlink(missing_ok=True)
    if loadout is not None:
        loadout_file.parent.mkdir(parents=True, exist_ok=True)
        loadout_file.write_text(file_text(loadout, loadout_theater), encoding="utf-8")
        extra = ["mapgen_puppet_loadout 1", *extra]
    config.write_text(
        "// Written by the build worker for this round.\n"
        f"mapgen_puppet_count {int(count)}\n"
        f"mapgen_puppet_insurgent_count {int(insurgent_count)}\n"
        f"mapgen_puppet_rack {int(rack)}\n"
        f"mapgen_puppet_movement_helpers {int(movement_helpers)}\n"
        f'mapgen_puppet_url "{url}"\n' + "".join(line + "\n" for line in extra),
        encoding="utf-8",
    )


def install_sourcemod(
    server_root: Path,
    source: Path = SOURCEMOD_HOME,
    *,
    director: bool = False,
    wave_seconds: int = DIRECTOR_WAVE_SECONDS,
    cache_range: int = DIRECTOR_CACHE_RANGE,
    cache_seconds: int = DIRECTOR_CACHE_SECONDS,
    puppets: bool = False,
    puppet_charges: bool = True,
) -> bool:
    """Copy MetaMod:Source, SourceMod and the telemetry plugin from the image into the clone.

    The image keeps ``mapgen_director`` in SourceMod's ``plugins/disabled``, which SourceMod never
    loads. With ``director`` it is copied up into ``plugins``; without it, a copy left in the clone by
    an earlier round is removed, because the clone outlives the round. The director's config file
    sets its seconds between reinforcement waves to ``wave_seconds``, and the range and game seconds a
    Security bot stays near the active cache before its planted charge destroys it to ``cache_range``
    and ``cache_seconds``.

    A ``puppets`` round without ``director`` loads the director in charge-only mode when
    ``puppet_charges`` is true: no leader and no waves, only the planted charge, which any Security
    fake client (the puppets too) may plant with the same ``cache_range`` and ``cache_seconds``.
    Without it nothing destroys a cache in a puppet round. The engine check's runs pass ``False``.

    Returns ``False`` when the image has none (a development machine), so the round runs without
    telemetry instead of failing. Raises ``FileNotFoundError`` when ``director`` is asked for and the
    image has SourceMod but not the plugin, so a director round never runs without its plugin. The same
    holds for ``puppets`` and the ``mapgen_puppet`` plugin, which is copied up into ``plugins`` the same way.
    """
    addons = source / "addons"
    if not addons.is_dir():
        if director or puppets:
            raise FileNotFoundError(f"the image has no {addons} for the director or puppet plugin")
        return False
    game = server_root / GAME
    # The archive also ships a 64-bit loader file (``metamod_x64.vdf``). The server reads every
    # ``addons/*.vdf``, and that one makes it try 64-bit paths that do not exist.
    shutil.copytree(
        addons,
        game / "addons",
        dirs_exist_ok=True,
        ignore=lambda _dir, names: [n for n in names if _is_extra_loader(_dir, addons, n)],
    )
    # SourceMod runs this file at every map start; it only writes it after a plugin asks for it.
    config = game / "cfg" / "sourcemod" / "sourcemod.cfg"
    config.parent.mkdir(parents=True, exist_ok=True)
    if not config.exists():
        config.write_text("// Settings for SourceMod; the defaults are enough here.\n", encoding="utf-8")
    plugins = game / SOURCEMOD_PLUGINS
    charge_only = puppets and puppet_charges and not director
    if director or charge_only:
        shutil.copyfile(source / SOURCEMOD_PLUGINS / "disabled" / DIRECTOR_PLUGIN, plugins / DIRECTOR_PLUGIN)
        (game / DIRECTOR_CONFIG).write_text(
            "// Written by the build worker for this round.\n"
            f"mapgen_director_charge_only {int(charge_only)}\n"
            f"mapgen_director_wave_seconds {int(wave_seconds)}\n"
            f"mapgen_director_cache_range {int(cache_range)}\n"
            f"mapgen_director_cache_seconds {int(cache_seconds)}\n",
            encoding="utf-8",
        )
    else:
        (plugins / DIRECTOR_PLUGIN).unlink(missing_ok=True)
    if puppets:
        shutil.copyfile(source / SOURCEMOD_PLUGINS / "disabled" / PUPPET_PLUGIN, plugins / PUPPET_PLUGIN)
    else:
        (plugins / PUPPET_PLUGIN).unlink(missing_ok=True)
    return True


def _is_extra_loader(directory: str, addons: Path, name: str) -> bool:
    """Whether ``name`` is a loader ``.vdf`` directly in ``addons`` other than ``metamod.vdf``."""
    return Path(directory) == addons and name.endswith(".vdf") and name != "metamod.vdf"


def console_log(server_root: Path) -> Path:
    """Where a server started with ``-condebug`` writes its console."""
    return server_root / GAME / "console.log"


def console_text(path: Path) -> str:
    """The whole console log, or an empty string when it is missing."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def console_tail(path: Path, lines: int = CONSOLE_TAIL_LINES) -> list[str]:
    """The last lines of a console log, or none when it is missing."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-lines:]


def map_loaded(console: str, map_name: str) -> bool:
    """Whether the server's console shows ``map_name`` loaded.

    ``Host_NewGame on map <name>`` for our map, then later a ``Gamerules: entering state``
    or ``CCrashHandler - Attached and ready`` line. RCON ``status`` does not name the map on
    this server. Other lines (``Failed finding CP area``, ``PrecacheScriptSound`` failures,
    unknown ``joy_`` commands) are normal and ignored.
    """
    started = False
    for line in console.splitlines():
        m = _NEW_GAME.match(line.strip())
        if m is not None:
            started = m["name"] == map_name
        elif started and any(marker in line for marker in _LOADED_MARKERS):
            return True
    return False


def find_generated_nav(server_root: Path, map_name: str, since: float) -> Path | None:
    """The nav ``nav_generate`` saved after ``since``, under the map's name or its base name."""
    maps = maps_dir(server_root)
    for name in (f"{map_name}.nav", f"{_base_name(map_name)}.nav"):
        path = maps / name
        if path.is_file() and not path.is_symlink() and path.stat().st_mtime >= since:
            return path
    return None


def install_nav(nav: Path, server_root: Path, map_name: str) -> Path:
    """Rename the generated nav to ``<map>.nav``, the name every later step reads."""
    target = maps_dir(server_root) / f"{map_name}.nav"
    if nav != target:
        nav.replace(target)
    return target


@dataclass(frozen=True)
class BotCounts:
    entered: int
    teams: dict[str, int]

    def missing_team(self, puppets: bool = False) -> str | None:
        """The first team with no bot, or ``None`` when both teams have bots.

        With ``puppets`` Security is played by puppet players, not bots, so only the Insurgents count."""
        for team in (INSURGENT,) if puppets else (SECURITY, INSURGENT):
            if self.teams.get(team, 0) == 0:
                return team
        return None


def count_bots(lines: Iterable[str]) -> BotCounts:
    """Bots from ``entered the game`` lines and, per team, from each bot's last ``joined team``; never the leader."""
    entered = 0
    team_of: dict[str, str] = {}
    for line in without_leader(lines):
        if _ENTERED.match(line):
            entered += 1
        elif (m := _JOINED.match(line)) is not None:
            team_of[m["name"]] = m["team"].lower()
    teams: dict[str, int] = {}
    for team in sorted(team_of.values()):
        teams[team] = teams.get(team, 0) + 1
    return BotCounts(entered=entered, teams=teams)


def played_teams(lines: Iterable[str]) -> dict[str, int]:
    """The bots on each team at the end of ``lines``: a bot the game kicked, or that left, does not count."""
    team_of: dict[str, str] = {}
    for line in without_leader(lines):
        if _MAP_CHANGE.match(line):
            team_of.clear()
        elif (m := _JOINED.match(line)) is not None:
            team_of[m["name"]] = m["team"].lower()
        elif (m := _LEFT.match(line)) is not None:
            team_of.pop(m["name"], None)
    teams = list(team_of.values())
    return {team: teams.count(team) for team in (SECURITY, INSURGENT)}


def without_leader(lines: Iterable[str]) -> list[str]:
    """The log lines that do not name the director's puppet leader as a player."""
    return [line for line in lines if _LEADER_TAG not in line]


def server_logs(server_root: Path, since: float) -> list[Path]:
    """The ``logs/*.log`` files the round server wrote after ``since``, in name order."""
    folder = server_root / GAME / "logs"
    try:
        found = sorted(folder.glob("*.log"))
    except OSError:
        return []
    return [p for p in found if p.is_file() and not p.is_symlink() and p.stat().st_mtime >= since]


def read_server_log_lines(paths: Iterable[Path]) -> list[str]:
    """The ``L `` lines of the given log files."""
    lines: list[str] = []
    for path in paths:
        lines += [ln for ln in console_text(path).splitlines() if ln.startswith("L ")]
    return lines


def merge_log_lines(file_lines: Sequence[str], console_lines: Sequence[str]) -> list[str]:
    """The file's lines, then any console line the file lacks; a line in both counts once.

    Equal lines are matched one for one, so two identical events stay two.
    """
    unmatched = collections.Counter(file_lines)
    extra: list[str] = []
    for line in console_lines:
        if unmatched[line] > 0:
            unmatched[line] -= 1
        else:
            extra.append(line)
    return [*file_lines, *extra]


def log_epoch(line: str) -> float | None:
    """The time stamp of a game-log line as epoch seconds in the server's local time, or ``None``."""
    match = _LOG_STAMP.match(line)
    if match is None:
        return None
    mo, da, yr, h, mi, s = (int(g) for g in match.groups())
    try:
        return datetime.datetime(yr, mo, da, h, mi, s).timestamp()
    except ValueError:
        return None


def log_span_minutes(lines: Sequence[str]) -> float | None:
    """Wall minutes from a round's first time-stamped line to its ``Round_Win`` line, or ``None``.

    The game's console output can reach us in late batches, so the time we read the ``Round_Win``
    line is not the time the game wrote it; the stamps are. Lines after it (the log closing) are
    not part of the round.
    """
    stamps = [(line, e) for line in lines if (e := log_epoch(line)) is not None]
    wins = [e for line, e in stamps if is_round_win(line)]
    if not wins:
        return None
    return max(0.0, wins[-1] - stamps[0][1]) / 60


def log_minutes(lines: Sequence[str]) -> float:
    """Wall minutes from the first to the last time-stamped line; 0 with fewer than two."""
    stamps = [e for line in lines if (e := log_epoch(line)) is not None]
    return max(0.0, stamps[-1] - stamps[0]) / 60 if stamps else 0.0


def game_rounds(round_lines: Sequence[str], timescale: int, telemetry: RoundTelemetry | None = None) -> list[GameRound]:
    """Each game round in a round's log lines, in log order, with its game minutes from the log's stamps.

    ``telemetry`` is ``parse_round(round_lines)`` when the caller has it already."""
    parsed = parse_round(round_lines) if telemetry is None else telemetry
    return [
        GameRound(
            stages_reached=g.stages_reached,
            captures=g.captures,
            winner=g.winner,
            ended=g.ended,
            minutes=round(log_minutes(round_lines[g.start : g.end]) * timescale, 2),
        )
        for g in parsed.game_rounds
    ]


def split_rounds(lines: Sequence[str], windows: Sequence[tuple[float, float]]) -> list[list[str]]:
    """Give each log line to the round whose ``(start, end)`` wall-clock window holds its time stamp.

    The log's stamps have whole seconds, so a window runs from its start second to its end second.
    A line outside every window, or without a stamp, is in no round; a line goes to the first
    window that holds it.
    """
    parts: list[list[str]] = [[] for _ in windows]
    for line in lines:
        when = log_epoch(line)
        if when is None:
            continue
        for part, (start, end) in zip(parts, windows, strict=True):
            if math.floor(start) <= when <= math.floor(end):
                part.append(line)
                break
    return parts


def racks_by_round(lines: Sequence[str], windows: Sequence[tuple[float, float]]) -> list[int]:
    """How many weapons the puppets racked in each round, one count per ``(start, end)`` window.

    The puppets rack their weapons when they first spawn, which is before the worker starts timing the
    round. So a rack line goes to the first window that has not ended at its time stamp, even when it
    comes before that window's start. A line after the last window's end, or without a stamp, is in no round.
    """
    counts = [0] * len(windows)
    for line in lines:
        when = log_epoch(line)
        if when is None or count_puppet_racks([line]) == 0:
            continue
        for index, (_, end) in enumerate(windows):
            if when <= math.floor(end):
                counts[index] += 1
                break
    return counts


def loadouts_by_round(
    lines: Sequence[str], windows: Sequence[tuple[float, float]], loadout: Mapping[str, SlotLoadout] | None
) -> list[tuple[int | None, list[LoadoutRefusal] | None, list[str] | None]]:
    """What the plugin read of the puppets' kits in each ``(start, end)`` window: the spawns it read and the
    items the puppets did not get, and the items they carried too many of (``read_loadout``); all ``None``
    without a ``loadout``. A line before the first window's
    start counts in the first, like a rack line.
    """
    if loadout is None:
        return [(None, None, None)] * len(windows)
    parts: list[list[str]] = [[] for _ in windows]
    for line in lines:
        if (when := log_epoch(line)) is None:
            continue
        for part, (_, end) in zip(parts, windows, strict=True):
            if when <= math.floor(end):
                part.append(line)
                break
    return [read_loadout(part) for part in parts]


def door_states_by_round(lines: Sequence[str], windows: Sequence[tuple[float, float]]) -> list[list[str]]:
    """The puppets' ``door_states`` lines of each ``(start, end)`` window.

    The plugin logs them when a round's puppets spawn, before the worker starts timing the round. So a
    line goes to the first window that has not ended at its time stamp, like a rack line. A line after
    the last window's end, or without a stamp, is in no round.
    """
    parts: list[list[str]] = [[] for _ in windows]
    for line in lines:
        when = log_epoch(line)
        if when is None or not is_door_states_line(line):
            continue
        for part, (_, end) in zip(parts, windows, strict=True):
            if when <= math.floor(end):
                part.append(line)
                break
    return parts


def timescale_commands(timescale: int) -> list[str]:
    """Console lines that speed the round up; none at the default of 1."""
    return [] if timescale == 1 else ["sv_cheats 1", f"host_timescale {timescale}"]


STATS_HEADER = ("CPU", "In", "Out", "Uptime", "Users", "FPS", "Players")


def stats_fps(lines: Sequence[str]) -> list[float]:
    """The FPS of each usable ``stats`` reply in the console lines, in order.

    A reply is a header line naming the columns, then one row of numbers. The FPS column is found by
    its name in the header. The first reply is dropped: it can come from the idle server. A reply
    whose row is missing, has the wrong column count, or has an FPS that is not a positive number
    is skipped.
    """
    fps: list[float] = []
    replies = 0
    for index, line in enumerate(lines):
        header = line.split()
        if tuple(header) != STATS_HEADER:
            continue
        replies += 1
        if replies == 1 or index + 1 >= len(lines):
            continue
        row = lines[index + 1].split()
        if len(row) != len(header):
            continue
        try:
            value = float(row[header.index("FPS")])
        except ValueError:
            continue
        if math.isfinite(value) and value > 0:
            fps.append(value)
    return fps


def frame_times(fps: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    """``(min, avg, max)`` frame time in ms from FPS samples: 1000 / highest, / mean, / lowest FPS."""
    if not fps:
        return None, None, None
    return (
        round(1000 / max(fps), 3),
        round(1000 / (sum(fps) / len(fps)), 3),
        round(1000 / min(fps), 3),
    )


def round_result(
    round_lines: Sequence[str],
    all_lines: Sequence[str],
    wall_minutes: float,
    end_reason: str,
    timescale: int = 1,
    *,
    obstacles: Sequence[Obstacle] = (),
    door_lines: Sequence[str] = (),
) -> RoundResult:
    """Kills and stuck events of one round's log lines; the bots on the teams at the end of ``all_lines``.

    The log's timestamps are wall-clock, so the round's game minutes are wall minutes x timescale. A round the game won
    takes its wall minutes from the log's own stamps; ``wall_minutes`` (when we read the round's end from
    the console) is the fallback, because console output can arrive late.
    """
    span = log_span_minutes(round_lines) if end_reason == "round_win" else None
    if span is not None:
        wall_minutes = span
    events = parse_log("\n".join(without_leader(round_lines)), {})
    teams = played_teams(all_lines)
    telemetry = parse_round(round_lines)
    puppet_found, puppet_seconds, puppet_doors = read_puppet_lines([*round_lines, *door_lines], obstacles)
    return RoundResult(
        minutes=round(wall_minutes * timescale, 2),
        timescale=timescale,
        wall_minutes=round(wall_minutes, 2),
        end_reason=end_reason,
        kills=len(events["kills"]),
        security_kills=sum(1 for k in events["kills"] if k["killer_team"] == SECURITY and k["victim_team"] != SECURITY),
        security_deaths=sum(
            1 for k in events["kills"] if k["victim_team"] == SECURITY and k["killer_team"] != SECURITY
        ),
        winner=next((r["winner"] for r in reversed(events["rounds"])), None),
        friendly_fire=friendly_fire(without_leader(round_lines)),
        stuck_events=len(events["stuck"]),
        stuck_episodes=count_stuck_episodes(without_leader(round_lines)),
        puppet_stuck_episodes=len(puppet_found),
        puppet_stuck_seconds=puppet_seconds,
        puppet_stuck=puppet_found,
        puppet_stuck_longest=max(puppet_found, key=lambda e: e.seconds, default=None),
        puppet_doors=puppet_doors,
        puppet_racks=count_puppet_racks(round_lines),
        bots=sum(teams.values()),
        security_bots=teams[SECURITY],
        insurgent_bots=teams[INSURGENT],
        stages_reached=telemetry.stages_reached,
        game_rounds=game_rounds(round_lines, timescale, telemetry),
        captures=telemetry.captures,
        waves=telemetry.waves,
        caches=telemetry.caches,
        bot_timeline=telemetry.bot_timeline,
        leader_areas=telemetry.leader_areas,
        telemetry_samples=len(telemetry.samples),
        telemetry_skipped=telemetry.skipped,
        tick_interval=telemetry.tick_interval,
    )


def is_round_win(line: str) -> bool:
    return line.startswith("L ") and '"Round_Win"' in line


def round_cutoff_seconds(round_minutes: int, stages: int = 1) -> float:
    """Game seconds after which our cutoff ends a round the game is still running."""
    return max(1, stages) * round_minutes * 60 + CUTOFF_MARGIN_SECONDS


def round_over(elapsed_seconds: float, round_minutes: int, line: str | None, stages: int = 1) -> str | None:
    """Why the round is over, or ``None`` while it runs; ``elapsed_seconds`` is game time.

    A round that captured objectives can win after ``round_minutes * 60``, so a Round_Win never counts as
    a time end; only our cutoff (``round_cutoff_seconds``) does."""
    if line is not None and is_round_win(line) and elapsed_seconds >= MIN_ROUND_WIN_MINUTES * 60:
        return "round_win"
    if elapsed_seconds >= round_cutoff_seconds(round_minutes, stages):
        return "time"
    return None


def patch_version(server_root: Path) -> str | None:
    """``PatchVersion`` from the clone's ``steam.inf``."""
    path = server_root / GAME / "steam.inf"
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _PATCH.search(text)
    return None if m is None else m[1]


def theater_record(*roots: Path) -> tuple[TheaterRecord | None, str | None]:
    """The merged hash of the stock theater the server loads (no theater override is set), and why not.

    The archive is the first ``<root>/insurgency/insurgency_misc_dir.vpk`` that exists, so the round server's
    own root comes first and the client install, where the worker pods keep the stock archives, second.
    ``source`` is the path read. The result is ``(None, reason)`` when no root holds the archive or it does
    not read; the reason is one line and is logged.
    """
    paths = [root / GAME / theater.VPK_NAME for root in roots]
    archive = next((p for p in paths if p.is_file()), None)
    if archive is None:
        reason = "theater archive not found at " + ", ".join(str(p) for p in paths)
    else:
        try:
            return TheaterRecord(theater.load_path(archive).merged_sha256(), str(archive)), None
        except (OSError, ValueError, struct.error) as exc:
            reason = f"theater archive {archive} does not read: {exc}"
    reason = " ".join(reason.split())
    logging.getLogger(__name__).warning("%s", reason)
    return None, reason


def artifact_names(map_name: str) -> frozenset[str]:
    """The only names an activity writes into the build folder."""
    return frozenset(
        {
            f"{map_name}.bsp",
            f"{map_name}.nav",
            f"{map_name}.lin",
            "compile.log",
            NAV_SERVER_LOG,
            NAV_SERVER_OUTPUT_LOG,
            XVFB_OUTPUT_LOG,
            *ROUND_FILE_NAMES,
            *ROUND_TELEMETRY,
        }
    )


def collect(source: Path, folder: Path, name: str, map_name: str) -> str:
    """Copy one produced file into the build folder under an allowed artifact name."""
    if name not in artifact_names(map_name) or Path(name).name != name:
        raise ValueError(f"not a build artifact: {name!r}")
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"not a regular file: {source}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    return name


def hold_back_director(server_root: Path, hold: bool) -> None:
    """When ``hold``, remove the director from this server folder's ``plugins`` so the server does not load it at start.

    Folders made by :func:`clone_for_round` before this call keep their own links to the plugin.
    The copy in ``plugins/disabled`` stays, and :data:`DIRECTOR_LOAD_COMMAND` loads it later.
    """
    if hold:
        (server_root / GAME / SOURCEMOD_PLUGINS / DIRECTOR_PLUGIN).unlink(missing_ok=True)
