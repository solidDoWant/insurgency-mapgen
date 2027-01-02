"""Versioned inputs and outputs of the BuildMap workflow and its activities.

Every dataclass carries a ``schema_version``. Bump it when a field changes
meaning, so a worker and a client on different versions notice.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

from mapgen.build.rules import ServerRules

SCHEMA_VERSION = 19
BUILDER_TAG_ENV = "MAPGEN_BUILDER_TAG"
TASK_QUEUE = "mapgen-build"
# Baselines and engine checks run on their own queues, each served by its own worker group, so a
# crowd of long baselines can neither starve a playtest nor an engine check.
BASELINE_TASK_QUEUE = f"{TASK_QUEUE}-baseline"
ENGINE_CHECK_TASK_QUEUE = f"{TASK_QUEUE}-engine-check"
# Set to ``1`` where one worker group serves every workflow (the chart without KEDA).
SINGLE_QUEUE_ENV = "MAPGEN_SINGLE_QUEUE"


def task_queue_for(kind: str, environ: Mapping[str, str]) -> str:
    """The task queue a workflow of this kind starts on: ``build``, ``baseline`` or ``engine_check``."""
    if environ.get(SINGLE_QUEUE_ENV) == "1":
        return TASK_QUEUE
    queues = {
        "baseline": BASELINE_TASK_QUEUE,
        "engine_check": ENGINE_CHECK_TASK_QUEUE,
    }
    return queues.get(kind, TASK_QUEUE)


ARTIFACTS_ROOT = "/artifacts"
# In the artifacts volume: one folder per saved model of the simulator's core, as its trainer wrote it.
CORE_MODELS_DIR = "core-models"
# Game seconds between the director's reinforcement waves of Security bots, and its limits.
DIRECTOR_WAVE_SECONDS = 30
DIRECTOR_WAVE_SECONDS_MIN = 5
DIRECTOR_WAVE_SECONDS_MAX = 300
# How near a Security bot must stay to the active cache, and for how many game seconds, before the
# director's planted charge destroys it; and their limits.
DIRECTOR_CACHE_RANGE = 300
DIRECTOR_CACHE_RANGE_MIN = 50
DIRECTOR_CACHE_RANGE_MAX = 2000
DIRECTOR_CACHE_SECONDS = 10
DIRECTOR_CACHE_SECONDS_MIN = 1
DIRECTOR_CACHE_SECONDS_MAX = 120
# How many Security bots play a director round. The maximum is the number of Security squad roles in the game's
# coop theater: a bot with no role cannot join the team, so a larger count would silently run fewer.
DIRECTOR_SECURITY_BOTS = 6
DIRECTOR_SECURITY_BOTS_MIN = 1
DIRECTOR_SECURITY_BOTS_MAX = 8
# How many Security puppet players a round may have: the limit of the mapgen_puppet plugin.
PUPPETS_MAX = 32

BuildState = Literal["queued", "running", "succeeded", "failed"]
# A build compiles our map; a baseline plays a stock map with its shipped nav; an engine check plays the
# measurement fixture with the measurement puppet.
BuildKind = Literal["build", "baseline", "engine_check"]
# Which puppet plugin an engine check ran: the image's, or one compiled from the upload's source.
PluginOrigin = Literal["baked", "tar"]
# The game mode a round server starts: ``push`` is for stock-map baselines only.
RoundMode = Literal["checkpoint", "push"]
FailureKind = Literal[
    "unknown_map",
    "compile_error",
    "leak",
    "nav_failed",
    "map_load_failed",
    "bot_round_failed",
    "bad_loadout",
    "objective_check_failed",
    "engine_check_failed",
    "infrastructure",
]


@dataclass
class SlotLoadout:
    """The items one squad slot of the Security puppets buys, by theater name (``mapgen.build.puppet_loadout``)."""

    gear: list[str] = field(default_factory=list)
    weapons: list[str] = field(default_factory=list)
    explosives: dict[str, int] = field(default_factory=dict)


@dataclass
class LoadoutRefusal:
    """An item that a puppet of squad slot ``slot`` asked for and did not get: ``got`` of ``wanted``."""

    slot: int
    item: str
    wanted: int
    got: int


@dataclass
class BuildInput:
    """What the gateway hands to BuildMap. The VMF and map script are already in the build folder."""

    build_id: str  # "build-<ULID>", also the workflow id
    map_name: str  # full map name, e.g. "mg_first_coop"
    rounds: int = 3  # 0-3; 0 compiles and generates the nav only
    round_minutes: int = 15  # 5-30
    bots_per_team: int = 6
    # The Insurgent team's size, puppets included; ``bots_per_team`` when unset.
    insurgent_bots: int | None = None
    timescale: int = 4  # 1-16; the Linux server's host_timescale once the bots have joined
    tickrate: int | None = None  # 16-66; the round server's -tickrate, none when unset
    # Complete each stage's objective by console command before the rounds, and record whether spawns moved.
    objective_check: bool = False
    # Load the mapgen_director plugin on the round server; off until it is calibrated.
    director: bool = False
    director_wave_seconds: int = DIRECTOR_WAVE_SECONDS
    director_cache_range: int = DIRECTOR_CACHE_RANGE
    director_cache_seconds: int = DIRECTOR_CACHE_SECONDS
    director_security_bots: int = DIRECTOR_SECURITY_BOTS
    # Security puppet players the puppet brain drives; 0 plays Security with bots.
    puppets: int = 0
    # Insurgent puppet players; the Insurgent bots fill the other places of the team.
    puppets_insurgent: int = 0
    # False sends every puppet command with fire off; the puppets still walk their route.
    puppet_fire: bool = True
    # True keeps the puppets where they spawn, with fire off.
    puppet_hold: bool = False
    # True makes each puppet rack its firearms after a spawn or a resupply before it moves on.
    puppet_rack: bool = True
    # False loads no charge-only director in a puppet round: only the puppets' own explosives take a cache.
    puppet_charges: bool = True
    # True plays the puppets through the layered skills; the plugin runs their level-0 intents every tick.
    puppet_intents: bool = False
    # An attackers' genome of the co-evolution, by parameter name; the puppets replay that strategy (layered skills).
    puppet_strategy: dict[str, float] | None = None
    # A model of the simulator's core, by its folder in `CORE_MODELS_DIR`; it plays the Security puppets.
    puppet_model: str | None = None
    # The aim error of that model's puppets, in degrees; 0 as in its training.
    puppet_model_aim_spread: float = 0.0
    # For test matches of a level 0 alone: the order of core's 8v8 level-0 exam.
    puppet_model_exam_order: bool = False
    # What the Security puppets of each squad slot buy; a slot without an entry keeps its class default.
    puppet_loadout: dict[str, SlotLoadout] | None = None
    mode: RoundMode = "checkpoint"
    # The caller's hash of what the build compiles; the gateway compares it with the one of ``from_build``.
    spec_sha256: str | None = None
    # A compile-only build whose BSP and nav this build plays instead of compiling and generating them again.
    from_build: str | None = None
    schema_version: int = SCHEMA_VERSION


@dataclass
class CompileInput:
    build_id: str
    map_name: str
    schema_version: int = SCHEMA_VERSION


@dataclass
class CompileResult:
    """``status`` is a map result; infrastructure trouble raises instead."""

    status: Literal["ok", "compile_error", "leak"]
    compile_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)  # names in the build folder
    # When the activity started, in seconds since the epoch by the Temporal server's clock; the
    # workflow derives the queue wait from the first one.
    started_epoch: float | None = None
    schema_version: int = SCHEMA_VERSION


@dataclass
class PlaytestInput:
    build_id: str
    map_name: str
    rounds: int
    round_minutes: int
    bots_per_team: int
    timescale: int = 1
    insurgent_bots: int | None = None
    objective_check: bool = False
    mode: RoundMode = "checkpoint"
    tickrate: int | None = None
    director: bool = False
    director_wave_seconds: int = DIRECTOR_WAVE_SECONDS
    director_cache_range: int = DIRECTOR_CACHE_RANGE
    director_cache_seconds: int = DIRECTOR_CACHE_SECONDS
    director_security_bots: int = DIRECTOR_SECURITY_BOTS
    puppets: int = 0
    puppets_insurgent: int = 0
    puppet_fire: bool = True
    puppet_hold: bool = False
    puppet_rack: bool = True
    # False loads no charge-only director in a puppet round: only the puppets' own explosives take a cache.
    puppet_charges: bool = True
    puppet_intents: bool = False
    puppet_strategy: dict[str, float] | None = None
    puppet_model: str | None = None
    puppet_model_aim_spread: float = 0.0
    # For test matches of a level 0 alone: the order of core's 8v8 level-0 exam.
    puppet_model_exam_order: bool = False
    puppet_loadout: dict[str, SlotLoadout] | None = None
    from_build: str | None = None
    schema_version: int = SCHEMA_VERSION

    @property
    def insurgents(self) -> int:
        """The Insurgent team's size."""
        return self.bots_per_team if self.insurgent_bots is None else self.insurgent_bots


@dataclass
class Capture:
    """One completed objective: the stage index (from 0) and its game seconds from the plugin."""

    stage: int
    t: float


@dataclass
class GameRound:
    """One game round inside an engine round: the game restarts after a win, so a round can hold several.

    ``stages_reached`` counts the objectives completed in this game round, ``winner`` is the team of its
    ``Round_Win`` line, ``ended`` is ``round_win`` or ``open`` (the log ended first) and ``minutes`` is its game
    time from the log's time stamps, from its first line to its ``Round_Win`` line (or its last line).
    """

    stages_reached: int
    captures: list[Capture]
    winner: str | None
    ended: str
    minutes: float


# How a cache fell: ``charge`` when the director's planted charge destroyed it, ``damage`` otherwise.
CacheCause = Literal["charge", "damage"]


@dataclass
class CacheFall:
    """One destroyed cache: the stage index (from 0), its game seconds from the plugin, and the cause."""

    stage: int
    t: float
    by: CacheCause


@dataclass
class StageWaves:
    """The director's reinforcement waves in one stage: how many, and the Security bots they respawned."""

    stage: int
    waves: int
    respawned: int


@dataclass
class LeaderArea:
    """The nav area the director put the puppet leader on in one stage, and its walk from the Security spawn."""

    stage: int
    area: int
    length: float


@dataclass
class BotSegment:
    """A run of consecutive timeline samples of one bot with the same action and escort-target state.

    ``t`` and ``until`` are the game seconds of its first and last sample; ``dist_min`` and ``dist_max``
    bound the bot's distance to the leader in the run, or are ``None`` when the bot had no leader.
    """

    t: float
    until: float
    action: str
    has_target: bool
    dist_min: float | None
    dist_max: float | None


@dataclass
class BotTimeline:
    """What the director's timeline lines say about one Security bot (by user ID) over a round."""

    bot: int
    samples: int
    # Samples per action name, sorted by name.
    actions: dict[str, int]
    # Samples in which the escort still had a target.
    with_target: int
    # The smallest and the last distance to the leader; ``None`` when no sample had a leader.
    closest: float | None
    last_dist: float | None
    segments: list[BotSegment]


FriendlyCause = Literal["weapon", "explosive", "other"]


@dataclass
class FriendlyCount:
    """Friendly kills or hits of a round by cause; ``total`` is the sum of the three causes."""

    total: int = 0
    weapon: int = 0
    # The shooter's line-of-fire state at the shot, by state. The game log does not carry it, so a weapon
    # kill or hit is always ``unknown``.
    weapon_line_of_fire: dict[str, int] = field(default_factory=dict)
    # Cache blasts, grenades and rockets.
    explosive: int = 0
    other: int = 0
    # The weapon names behind ``other``, sorted by name.
    other_weapons: dict[str, int] = field(default_factory=dict)


@dataclass
class FriendlyFire:
    kills: FriendlyCount = field(default_factory=FriendlyCount)
    hits: FriendlyCount = field(default_factory=FriendlyCount)


@dataclass
class PuppetStuckEpisode:
    """One puppet stuck episode; ``entity`` and ``kind`` name the door or window it is at, else ``None``."""

    uid: int
    start: float
    seconds: float
    entity: int | None = None
    kind: str | None = None
    # Where the episode started: x, y and z in whole units.
    place: list[int] | None = None


@dataclass
class PuppetDoors:
    """The ``door`` lines of a round: all of them, and the count for each door mode.

    ``watched`` and the fields after it come from the round's ``door_states`` line: how many doors and
    windows the plugin watches, how many are named by ``hammerid`` or by the door map, and how many are in
    each state. They are ``None`` when the log has no such line.
    """

    total: int = 0
    modes: dict[str, int] = field(default_factory=dict)
    watched: int | None = None
    by_hammerid: int | None = None
    by_lump: int | None = None
    unnamed: int | None = None
    states: dict[str, int] | None = None


@dataclass
class RoundResult:
    # Game minutes: wall minutes x timescale.
    minutes: float
    end_reason: str
    kills: int
    stuck_events: int
    bots: int
    # Kills by Security (the attackers) and Security deaths, from the round's `killed` lines.
    security_kills: int = 0
    security_deaths: int = 0
    # The team of the round's last `Round_Win` line; ``None`` when the round had none.
    winner: str | None = None
    # Friendly kills and hits by cause; ``None`` in a summary written before they were counted.
    friendly_fire: FriendlyFire | None = None
    # The bots per team, from each bot's last team join; ``bots`` is their sum.
    security_bots: int = 0
    insurgent_bots: int = 0
    # Stuck events per bot-minute; the workflow fills it in.
    stuck_rate: float | None = None
    # Stuck episodes (see ``mapgen.build.stuck``), and their count per bot-minute; ``None`` in a summary
    # written before episodes were counted.
    stuck_episodes: int | None = None
    stuck_episode_rate: float | None = None
    # Puppets with a move order that did not move (see ``mapgen.build.puppet_stuck``); kept apart
    # from the stuck values, which the gate compares with stock baselines that have no puppets.
    puppet_stuck_episodes: int | None = None
    puppet_stuck_seconds: float | None = None
    # The puppet stuck episodes one by one, and the puppets' door lines; ``None`` in a summary written before.
    puppet_stuck: list[PuppetStuckEpisode] | None = None
    # The episode in ``puppet_stuck`` with the most seconds; ``None`` without an episode.
    puppet_stuck_longest: PuppetStuckEpisode | None = None
    puppet_doors: PuppetDoors | None = None
    # Weapons the puppets racked after a spawn or a resupply (see ``mapgen.build.puppet_rack``); ``None`` in a
    # summary written before racks were counted.
    puppet_racks: int | None = None
    # Rounds with a puppet loadout only: the puppet spawns whose kit the plugin read, and what they did not get.
    puppet_loadout_spawns: int | None = None
    puppet_loadout_refused: list[LoadoutRefusal] | None = None
    # Why the round's loadout is not what the request asked for, other than a refused item; ``None`` without one.
    puppet_loadout_errors: list[str] | None = None
    timescale: int = 1
    wall_minutes: float = 0.0
    # Server frame time in milliseconds, from the round's ``stats`` replies; ``None`` without a usable reply.
    frame_time_min_ms: float | None = None
    frame_time_avg_ms: float | None = None
    frame_time_max_ms: float | None = None
    # Objectives completed in the first full game round inside the round; ``None`` when the plugin logged nothing.
    stages_reached: int | None = None
    # Each game round inside the round, in log order; ``captures`` below holds the captures of all of them.
    game_rounds: list[GameRound] = field(default_factory=list)
    captures: list[Capture] = field(default_factory=list)
    # Position samples written to ``telemetry-<round>.jsonl``, and plugin lines that did not parse.
    telemetry_samples: int = 0
    # Seconds per server tick, from the plugin's ``tick_interval`` line; ``None`` without a valid line.
    tick_interval: float | None = None
    telemetry_skipped: int = 0
    # The director's reinforcement waves per stage, sorted by stage; empty without the director.
    waves: list[StageWaves] = field(default_factory=list)
    # Each destroyed cache and how it fell, in log order.
    caches: list[CacheFall] = field(default_factory=list)
    # The director's per-bot timeline, sorted by bot; empty without the director.
    bot_timeline: list[BotTimeline] = field(default_factory=list)
    # The nav area of the director's puppet leader per stage, sorted by stage; empty without the director
    # or when the build side found no area for the stage.
    leader_areas: list[LeaderArea] = field(default_factory=list)


def stuck_rate(round_: RoundResult) -> float | None:
    """Stuck events / (bots x minutes the round ran); ``None`` for a round without bots or time."""
    if round_.bots <= 0 or round_.minutes <= 0:
        return None
    return round(round_.stuck_events / (round_.bots * round_.minutes), 6)


@dataclass
class ObjectiveStage:
    """One stage of the scripted objective check.

    ``spawns_moved`` is ``None`` for the last stage (no next spawn zone) and for a stage
    whose objective was not completed.
    """

    stage: str
    objective_done: bool
    spawns_moved: bool | None = None
    # The last attempt (from 1) of a stage the check tried: a cache's last damage attempt (the one that
    # destroyed it, when it did), or 1 for a capture's one teleport. ``delay_seconds`` is the game seconds
    # after ``stage_start`` at which a cache attempt was sent.
    attempt: int | None = None
    delay_seconds: float | None = None
    # Cache stage: the console lines of each attempt that name the cache, each prefixed ``attempt N: ``.
    # A capture stage that did not complete: the plugin's ``objective_state`` lines.
    developer_lines: list[str] = field(default_factory=list)
    # Why the check never tried this stage: ``earlier_stage_failed``, ``budget_used_up`` or ``game_over``.
    # ``None`` for a stage the check tried.
    not_attempted: str | None = None


@dataclass
class ObjectiveCheck:
    stages: list[ObjectiveStage] = field(default_factory=list)
    # True only when every stage completed its objective and moved the spawns.
    passed: bool = False


@dataclass
class PushCandidate:
    """One setting that a push round tried to make the round start, and whether the round started after it."""

    cvar: str
    value: str
    started: bool


@dataclass
class PuppetAim:
    """The aim knobs the puppets of a build ran with, and which aim path ran.

    `path` is `intents` when the brain sent level-0 intents and `commands` when it sent plain commands.
    The knobs have the simulator's names and units: seconds, degrees, seconds, degrees per second and seconds.
    `turn_limits` are the theater's turn limits the plugin applied, in degrees per second by state (stand,
    crouch, prone, sprint, crawl), and `sprint_speed` the speed in units per second above which a standing
    puppet turns as a sprinting one. A record from before these fields has their defaults.
    """

    path: Literal["intents", "commands"]
    reaction_time: float
    aim_spread: float
    tracking_lag: float
    turn_rate: float
    decision_noise: float = 0.0
    turn_limits: dict[str, float] = field(default_factory=dict)
    sprint_speed: float = 0.0


@dataclass
class TheaterRecord:
    """The theater the server loaded: the sha256 of the merged theater (``mapgen.build.theater``)."""

    merged_sha256: str
    # The path of the file the theater was read from, for example the stock ``insurgency_misc_dir.vpk``.
    source: str


@dataclass
class PlaytestResult:
    """``map_load_crashed`` means the server crashed loading the map, or did not load it in time.

    The workflow retries it once on a fresh clone.
    """

    status: Literal[
        "ok",
        "unknown_map",
        "nav_failed",
        "map_load_crashed",
        "bot_round_failed",
        "objective_check_failed",
        "bad_loadout",
    ]
    nav_area_count: int | None = None
    rounds: list[RoundResult] = field(default_factory=list)
    patch_version: str | None = None
    files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    objective_check: ObjectiveCheck | None = None
    # Push rounds only: each setting tried to start the round, in the order tried.
    push_candidates: list[PushCandidate] = field(default_factory=list)
    # Rounds with puppets only: the aim knobs the puppets ran with.
    puppet_aim: PuppetAim | None = None
    # The theater the server loaded; ``None`` when it could not be read.
    theater: TheaterRecord | None = None
    # Why ``theater`` is ``None``, on one line.
    theater_error: str | None = None
    # Baselines only: the peak resident memory (MiB) of each round server by log name (``server-logs``,
    # ``server-logs-2``, ...), and of the whole pod; ``None`` when the cgroup file could not be read.
    server_peak_rss_mib: dict[str, float] = field(default_factory=dict)
    pod_peak_rss_mib: float | None = None
    started_epoch: float | None = None
    schema_version: int = SCHEMA_VERSION


@dataclass
class BuildSummary:
    """The contents of ``summary.json``; documented in docs/user/build-summary.md."""

    build_id: str
    map_name: str
    state: BuildState
    kind: BuildKind = "build"
    failure: FailureKind | None = None
    errors: list[str] = field(default_factory=list)
    compile_seconds: float | None = None
    nav_area_count: int | None = None
    rounds_requested: int = 0
    # The engine time scale the rounds ran at, so a gate compares like with like.
    timescale: int = 1
    # The server rules the rounds were played under (``mapgen.build.rules``); ``None`` for an engine check.
    rules: ServerRules | None = None
    rounds: list[RoundResult] = field(default_factory=list)
    # The game's time limit for each objective, in minutes.
    round_minutes: int = 0
    # The rounds that did not play with the asked number of bots on a team; empty when every round did.
    team_size_mismatches: list[str] = field(default_factory=list)
    # A baseline whose result says little about the map (see ``mapgen.build.suspect``), and why.
    suspect: bool = False
    suspect_reasons: list[str] = field(default_factory=list)
    # The most objectives any round completed; ``None`` when no round has telemetry.
    stages_reached: int | None = None
    # ``None`` unless the build asked for the scripted objective check.
    objective_check: ObjectiveCheck | None = None
    # Push rounds only: the settings tried to start the round and whether it started after each.
    push_candidates: list[PushCandidate] = field(default_factory=list)
    # Why the timed rounds were not played; ``None`` when they were.
    rounds_skipped: Literal["objective_check_failed"] | None = None
    patch_version: str | None = None
    # Calibrations only: the fit's wall seconds, peak memory (MiB) and the cores it ran on.
    fit_seconds: float | None = None
    peak_rss_mib: float | None = None
    cores: int | None = None
    # Baselines only: the peak resident memory (MiB) of each round server by name, and of the whole pod.
    server_peak_rss_mib: dict[str, float] = field(default_factory=dict)
    pod_peak_rss_mib: float | None = None
    # Engine checks only: each round-server run, and whether the compiled fixture came from the cache.
    engine_runs: list[EngineRunResult] = field(default_factory=list)
    # One line for each measurement step with a failed try. The check can still be ``succeeded``.
    engine_failed_steps: list[str] = field(default_factory=list)
    bsp_cached: bool | None = None
    # Engine checks only: which puppet plugin ran (the image's, or one compiled from the upload's
    # source) and, for the upload's, the hash of its source.
    plugin: PluginOrigin | None = None
    plugin_sha256: str | None = None
    plugin_compile_seconds: float | None = None
    engine_setup_seconds: float | None = None
    engine_finish_seconds: float | None = None
    # Seconds from the submit to the start of the first activity, by the Temporal server's clock;
    # ``None`` when no activity started.
    queue_seconds: float | None = None
    # The builder image tag of the worker that ran the build (``None`` when the worker did not know it).
    builder_tag: str | None = None
    # Rounds with puppets only: the aim knobs the puppets ran with, so the simulator can run at the same ones.
    puppet_aim: PuppetAim | None = None
    # Rounds only: the theater the server loaded, so a calibration can tell when it changed.
    theater: TheaterRecord | None = None
    # Why ``theater`` is ``None``, on one line.
    theater_error: str | None = None
    files: list[str] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION


# The ``options.json`` keys of an engine-check upload. The gateway's options model must have exactly these
# fields, and a worker refuses a request that names any other key.
ENGINE_CHECK_OPTION_KEYS: Final = frozenset(
    {
        "map_name",
        "weapons",
        "theater",
        "damage",
        "damage_armour",
        "damage_weapons",
        "damage_distances",
        "damage_shots",
        "damage_walls",
        "magazine_sequence",
        "light_rounds",
        "cache",
        "burst",
        "measure_steps",
        "measure_grenades",
        "measure_weapons",
        "ammo",
        "measure_armour",
        "stock_fire",
        "movement",
        "bot_fire",
        "round_rules",
    }
)


@dataclass
class EngineCheckInput:
    """What the gateway hands to EngineCheck. The fixture's VMF and map script are already in the build folder."""

    build_id: str
    map_name: str
    # The weapons the check measures: classname to weapon class, from the golden file.
    weapons: dict[str, str]
    # A theater installed on the server (``scripts/theaters/<name>.theater``); none runs the stock theater.
    theater: str | None = None
    # Plan the damage lane (``mapgen.build.engine_damage``); ``damage_armour`` names the armour items instead
    # of the theater's ``player_gear``.
    damage: bool = False
    damage_armour: list[str] = field(default_factory=list)
    # ``weapon=ammo`` pairs to measure instead of one weapon for each ammo type, the distances of the tries
    # and the shots of each; empty and none keep the lane's defaults.
    damage_weapons: list[str] = field(default_factory=list)
    damage_distances: list[int] = field(default_factory=list)
    damage_shots: int | None = None
    # Fire through the fixture's wood walls, and past them in the open, in place of the tries at the distances.
    damage_walls: bool = False
    # Add the magazine run (``mapgen.build.engine_check.MagazineSequence``): the weapon, the theater upgrade
    # names it plays the pattern with (once with none, then once with each) and the pattern; no weapon, no run.
    magazine_weapon: str | None = None
    magazine_upgrades: list[str] = field(default_factory=list)
    magazine_pattern: list[str] = field(default_factory=list)
    # The rounds of light tries (``mapgen.build.engine_check.plan``); none keeps the plugin's default.
    light_rounds: int | None = None
    # Add the two cache runs (``mapgen.build.engine_check.plan``).
    cache: bool = False
    # Add the burst and view-kick runs (``mapgen.build.engine_check.plan``).
    burst: bool = False
    # Add the runs of these measurement steps (``mapgen.build.engine_check.MEASURE_STEPS``), with the
    # throwables of the sprint_release_throw step, the rifles of the underbarrel_reload step and the armour
    # item of the hit_slow step; no step, no run.
    measure_steps: list[str] = field(default_factory=list)
    measure_grenades: list[str] = field(default_factory=list)
    measure_weapons: list[str] = field(default_factory=list)
    measure_armour: str | None = None
    # Add the ammunition run (``mapgen.build.engine_check.ammo_run``).
    ammo: bool = False
    # Add the stock-fire run (``mapgen.build.engine_check.stock_fire_run``).
    stock_fire: bool = False
    # Add the movement run (``mapgen.build.engine_check.movement_run``).
    movement: bool = False
    # Add the bot-fire run (``mapgen.build.engine_check.bot_fire_run``).
    bot_fire: bool = False
    # Play only the round-rules run (``mapgen.build.engine_check.round_rules_run``).
    round_rules: bool = False
    # The ``options.json`` keys the upload set, and the builder image tag of the gateway that took it. A worker
    # refuses a key it does not know; the workflow fails the build when the worker's tag differs.
    option_keys: list[str] = field(default_factory=list)
    gateway_builder_tag: str | None = None
    schema_version: int = SCHEMA_VERSION


# How one round-server run of an engine check ended: ``crashed`` when the server exited or never
# became ready, ``timeout`` when the plugin did not finish in time.
EngineRunStatus = Literal["ok", "crashed", "timeout"]


@dataclass
class EngineRunResult:
    name: str
    status: EngineRunStatus
    # Wall seconds from the server start to the end of the run.
    seconds: float
    error: str | None = None
    # Wall seconds from the server start until the server took the run's start commands.
    start_seconds: float = 0.0
    # Wall seconds from the start commands to the plugin's first line.
    lead_seconds: float = 0.0
    # Wall seconds from the last step line (the start commands, without a step) to the end of the run.
    tail_seconds: float = 0.0
    # Wall seconds from the plugin's last line until the server process is gone (``quit``, then a stop).
    stop_seconds: float = 0.0
    # Game seconds of each measurement step, ``"name weapon"`` to seconds, from the log stamps.
    step_seconds: dict[str, float] = field(default_factory=dict)


@dataclass
class EngineCheckResult:
    """``compile_failed`` when the fixture did not compile and ``plugin_compile_failed`` when the upload's
    plugin source did not; ``measure.json`` and ``aim.json`` are in ``files``."""

    status: Literal["ok", "compile_failed", "plugin_compile_failed", "runs_failed", "unreadable"]
    plugin: PluginOrigin = "baked"
    plugin_sha256: str | None = None
    # True when the compiled fixture came from the cache.
    bsp_cached: bool = False
    compile_seconds: float = 0.0
    # Wall seconds spcomp took on the upload's plugin source; 0 for the baked plugin.
    plugin_compile_seconds: float = 0.0
    # Wall seconds of the activity before the first round server starts and after the last one ends.
    setup_seconds: float = 0.0
    finish_seconds: float = 0.0
    runs: list[EngineRunResult] = field(default_factory=list)
    # One line for each measurement step with a failed try (``mapgen.build.engine_check.failed_steps``).
    failed_steps: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    started_epoch: float | None = None
    # The builder image tag of the worker that ran the check; the engine-check pool can run an older image
    # than the worker that writes the summary.
    builder_tag: str | None = None
    schema_version: int = SCHEMA_VERSION


@dataclass
class SummaryInput:
    """What the last activity writes to ``summary.json``."""

    summary: BuildSummary
    schema_version: int = SCHEMA_VERSION


def builder_tag(environ: Mapping[str, str]) -> str | None:
    """The builder image tag the chart passed to this process, or ``None`` when unset."""
    return environ.get(BUILDER_TAG_ENV, "").strip() or None


def stuck_episode_rate(round_: RoundResult) -> float | None:
    """Stuck episodes / (bots x minutes the round ran); ``None`` without episodes, bots or time."""
    if round_.stuck_episodes is None or round_.bots <= 0 or round_.minutes <= 0:
        return None
    return round(round_.stuck_episodes / (round_.bots * round_.minutes), 6)
