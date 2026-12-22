"""Version 2 of the human trace: full samples, kits, settings and game events.

The format (`docs/dev/human-trace.md`) is written by tug2's server plugins,
one gzip-compressed JSON document per round. `parse_v2` checks every field
and returns a `HumanTrace`; `round_record` reduces it to the calibration's
`RoundRecord`, the same reduction version 1 gets.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final, NamedTuple

from mapgen_trace.fields import (
    MAX_COORDINATE,
    MAX_SECONDS,
    TraceError,
    UnknownFieldError,
    boolean,
    direction,
    identifier,
    identity_key,
    integer,
    items,
    keys,
    number,
    obj,
    point,
    text,
)
from mapgen_trace.record import SAMPLE_SECONDS, RoundRecord
from mapgen_trace.record import objectives as _objectives

VERSION: Final = 2
MIN_RATE: Final = 16
MAX_RATE: Final = 128
MAX_PLAYERS: Final = 128
MAX_STAGES: Final = 64
MAX_LIVES: Final = 1024
MAX_SAMPLES: Final = 8_000_000
MAX_EVENTS: Final = 2_000_000
MAX_CACHE_HEALTH: Final = 1_000_000
MAX_CVARS: Final = 1024
MAX_SPEED: Final = 10_000.0
MAX_ROUNDS: Final = 1000
MAX_MAGS: Final = 64
MAX_ITEMS: Final = 64
MAX_PELLETS: Final = 64
MAX_ENTITY: Final = 65_535
MAX_SPREAD: Final = 180.0
MAX_COOKED: Final = 10.0  # seconds a grenade fuse can burn before the throw
MAX_HITGROUP: Final = 7
MAX_HAMMER_ID: Final = 2_000_000_000
MAX_BLIND_SECONDS: Final = 60.0
BUTTON_BITS: Final = 0b1111
SAMPLE_FIELDS: Final = 15
CVAR_PREFIXES: Final = (
    "mp_cp_",
    "mp_checkpoint_counterattack_",
    "sm_respawn_",
    "sm_botspawn",
    "mp_supply_",
    "mp_player_resupply_",
    "ins_bot_",
    "bot_",
    "mp_friendlyfire",
    "mp_friendly_fire_",
    "mp_fire_support_",
    "sm_firesupport_",
    "mp_roundtime",
    "mp_timer_",
)
SLUG: Final = re.compile(r"[A-Za-z0-9_.-]{1,64}")
CVAR_NAME: Final = re.compile(r"[a-z0-9_]{1,128}")
SHA256: Final = re.compile(r"[0-9a-f]{64}")
TOP_KEYS: Final = frozenset(
    {
        "schema",
        "version",
        "round",
        "session",
        "map",
        "mode",
        "started_at",
        "rate_hz",
        "bot_rate_hz",
        "round_seconds",
        "stages",
        "settings",
        "players",
        "events",
    }
)
SETTINGS_KEYS: Final = frozenset({"cvars", "theater", "tickrate"})
THEATER_KEYS: Final = frozenset({"name", "sha256"})
PLAYER_KEYS: Final = frozenset({"id", "bot", "team", "lives"})
LIFE_KEYS: Final = frozenset({"start", "end", "died", "kit", "samples", "mags"})
KIT_KEYS: Final = frozenset({"class", "primary", "primary_attachments", "secondary", "explosives", "armor"})
# The key paths exempt from the identity-key check: the theater file's name is not a person's.
IDENTITY_EXEMPT: Final = frozenset({"settings.theater.name"})


class Sample(NamedTuple):
    """One tick of a life."""

    x: float
    y: float
    z: float
    yaw: float
    pitch: float
    vx: float
    vy: float
    vz: float
    stance: int  # 0 stand, 1 crouch, 2 prone, 3 sliding, 4 on a ladder
    lean: int  # -1 left, 0 none, 1 right
    sprint: int  # 0 or 1
    buttons: int  # bit flags: 1 fire, 2 aim down sights, 4 reload, 8 use
    weapon: str  # item name of the weapon in hand, "" for none
    clip: int  # -1 for a weapon with no magazine
    health: int


@dataclass(frozen=True)
class Kit:
    """What a player carries: game item names."""

    player_class: str
    primary: str  # "" for none, as for secondary and armor
    primary_attachments: tuple[str, ...]
    secondary: str
    explosives: tuple[tuple[str, int], ...]  # (item, count), sorted by item
    armor: str


@dataclass(frozen=True)
class Life:
    """From a spawn to the death or the round end."""

    start: float
    end: float
    died: bool
    kit: Kit
    samples: tuple[Sample, ...]
    mags: tuple[tuple[float, tuple[int, ...]], ...]  # (t, rounds in each carried magazine of the primary)


@dataclass(frozen=True)
class Player:
    """One connection: a random id, never a name."""

    id: str
    bot: bool
    team: int  # 2 Security, 3 Insurgents
    lives: tuple[Life, ...]


@dataclass(frozen=True)
class Theater:
    name: str
    sha256: str


@dataclass(frozen=True)
class Settings:
    cvars: tuple[tuple[str, str], ...]  # sorted by name
    theater: Theater
    tickrate: int


@dataclass(frozen=True)
class Event:
    """One game event; the fields its type does not have are None."""

    t: float
    type: str
    player: str | None = None
    attacker: str | None = None
    victim: str | None = None
    by: str | None = None
    weapon: str | None = None
    origin: tuple[float, float, float] | None = None
    dir: tuple[float, float] | None = None
    pos: tuple[float, float, float] | None = None
    spread: float | None = None
    pellets: tuple[tuple[float, float], ...] | None = None
    hitgroup: int | None = None
    amount: float | None = None
    health: int | None = None  # cache_damage only: the cache health left after the hit
    kind: str | None = None
    clip: int | None = None
    interrupted: bool | None = None
    mag_out: int | None = None
    mag_in: int | None = None
    kit: Kit | None = None
    stage: int | None = None
    attackers_alive: int | None = None
    reason: str | None = None
    item: str | None = None
    replaced: str | None = None
    entity: int | None = None
    state: str | None = None
    klass: str | None = None  # the `class` field of a break event
    target: tuple[float, float, float] | None = None
    mode: str | None = None
    deployed: bool | None = None
    dropped: bool | None = None  # throw only: an armed throwable that fell when its holder died, False when not written
    cooked: float | None = None  # throw only: seconds the fuse had burnt at release, 0 when not written
    deadline: float | None = None  # round_timer only: seconds from time zero
    hammer: int | None = None  # door and break: the map's hammer id, when written
    hold: float | None = None  # blinded only: seconds at full effect
    fade: float | None = None  # blinded only: seconds of fade
    alpha: int | None = None  # blinded only: 0 to 255
    source: str | None = None  # blinded only: what blinded the player, when written
    on: bool | None = None  # light and nvg only


@dataclass(frozen=True)
class HumanTrace:
    """A whole version 2 trace, checked."""

    round: str
    session: str
    map: str
    mode: str
    started_at: str
    rate_hz: int
    bot_rate_hz: int
    round_seconds: float
    stages: int
    settings: Settings
    players: tuple[Player, ...]
    events: tuple[Event, ...]


class EventContext:
    """What an event's fields are checked against."""

    def __init__(self, players: Mapping[str, Player], stages: int) -> None:
        self.players = players
        self.stages = stages


def _item(value: object, where: str) -> str:
    """A game item name, or "" for none."""
    return "" if value == "" else text(value, where)


def _slug(value: object, where: str) -> str:
    if not isinstance(value, str) or not SLUG.fullmatch(value):
        raise TraceError(f"{where}: must be 1 to 64 letters, digits, '_', '.' or '-'")
    return value


def _started_at(value: object, where: str) -> str:
    if not isinstance(value, str) or len(value) > 40:
        raise TraceError(f"{where}: must be an ISO 8601 UTC time")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise TraceError(f"{where}: must be an ISO 8601 UTC time") from error
    if parsed.utcoffset() != timedelta(0):
        raise TraceError(f"{where}: must be in UTC")
    return value


def _kit(raw: object, where: str) -> Kit:
    kit = obj(raw, where)
    keys(kit, KIT_KEYS, where)
    attachments = tuple(
        text(a, f"{where}.primary_attachments[{i}]")
        for i, a in enumerate(items(kit["primary_attachments"], where + ".primary_attachments", MAX_ITEMS))
    )
    explosives_raw = obj(kit["explosives"], where + ".explosives")
    if len(explosives_raw) > MAX_ITEMS:
        raise TraceError(f"{where}.explosives: more than {MAX_ITEMS} items")
    explosives = tuple(
        sorted(
            (text(kind, f"{where}.explosives"), integer(count, f"{where}.explosives.{kind}", 0, MAX_ROUNDS))
            for kind, count in explosives_raw.items()
        )
    )
    return Kit(
        text(kit["class"], where + ".class"),
        _item(kit["primary"], where + ".primary"),
        attachments,
        _item(kit["secondary"], where + ".secondary"),
        explosives,
        _item(kit["armor"], where + ".armor"),
    )


@dataclass(frozen=True)
class SampleCount:
    """Stands for a life's samples in a document whose samples are read separately (`mapgen_trace.stream`)."""

    count: int


def check_sample(raw: object, where: str) -> Sample:
    """One row of a life's samples, with every value checked."""
    row = items(raw, where, SAMPLE_FIELDS)
    if len(row) != SAMPLE_FIELDS:
        raise TraceError(f"{where}: needs {SAMPLE_FIELDS} values")
    c = MAX_COORDINATE
    return Sample(
        number(row[0], where + " x", -c, c),
        number(row[1], where + " y", -c, c),
        number(row[2], where + " z", -c, c),
        number(row[3], where + " yaw", -180.0, 180.0),
        number(row[4], where + " pitch", -90.0, 90.0),
        number(row[5], where + " vx", -MAX_SPEED, MAX_SPEED),
        number(row[6], where + " vy", -MAX_SPEED, MAX_SPEED),
        number(row[7], where + " vz", -MAX_SPEED, MAX_SPEED),
        integer(row[8], where + " stance", 0, 4),
        integer(row[9], where + " lean", -1, 1),
        integer(row[10], where + " sprint", 0, 1),
        integer(row[11], where + " buttons", 0, BUTTON_BITS),
        _item(row[12], where + " weapon"),
        integer(row[13], where + " clip", -1, MAX_ROUNDS),
        integer(row[14], where + " health", 0, 100),
    )


def _life(raw: object, where: str, end: float, rate: float, budget: list[int]) -> Life:
    life = obj(raw, where)
    keys(life, LIFE_KEYS, where)
    start = number(life["start"], where + ".start", 0.0, end)
    stop = number(life["end"], where + ".end", start, end)
    raw_samples = life["samples"]
    # The samples of an outline are checked one by one as they are read; here only their number counts.
    rows = [] if isinstance(raw_samples, SampleCount) else items(raw_samples, where + ".samples", MAX_SAMPLES)
    count = raw_samples.count if isinstance(raw_samples, SampleCount) else len(rows)
    budget[0] += count
    if budget[0] > MAX_SAMPLES:
        raise TraceError(f"trace: more than {MAX_SAMPLES} samples")
    if count and rate == 0:
        raise TraceError(f"{where}.samples: the player's rate is 0, so there are no samples")
    if count and start + (count - 1) / rate > stop + 1e-6:
        raise TraceError(f"{where}.samples: run past the life's end")
    samples = tuple(check_sample(s, f"{where}.samples[{i}]") for i, s in enumerate(rows))
    mags = []
    previous = -math.inf
    for m, entry in enumerate(items(life["mags"], where + ".mags", MAX_SAMPLES)):
        at = f"{where}.mags[{m}]"
        pair = items(entry, at, 2)
        if len(pair) != 2:
            raise TraceError(f"{at}: needs t and the magazines")
        t = number(pair[0], at + "[0]", start, stop)
        if t < previous:
            raise TraceError(f"{at}[0]: earlier than the entry before it")
        previous = t
        rounds = tuple(
            integer(r, f"{at}[1][{i}]", 0, MAX_ROUNDS) for i, r in enumerate(items(pair[1], at + "[1]", MAX_MAGS))
        )
        mags.append((t, rounds))
    return Life(
        start, stop, boolean(life["died"], where + ".died"), _kit(life["kit"], where + ".kit"), samples, tuple(mags)
    )


def _player(raw: object, where: str, end: float, rates: tuple[float, float], budget: list[int]) -> Player:
    player = obj(raw, where)
    keys(player, PLAYER_KEYS, where)
    uid = identifier(player["id"], where + ".id")
    bot = boolean(player["bot"], where + ".bot")
    team = integer(player["team"], where + ".team", 2, 3)
    lives: list[Life] = []
    for i, life in enumerate(items(player["lives"], where + ".lives", MAX_LIVES)):
        parsed = _life(life, f"{where}.lives[{i}]", end, rates[1] if bot else rates[0], budget)
        if lives and parsed.start < lives[-1].end:
            raise TraceError(f"{where}.lives[{i}].start: before the previous life ended")
        lives.append(parsed)
    return Player(uid, bot, team, tuple(lives))


def _settings(raw: object) -> Settings:
    settings = obj(raw, "settings")
    keys(settings, SETTINGS_KEYS, "settings")
    cvars_raw = obj(settings["cvars"], "settings.cvars")
    if len(cvars_raw) > MAX_CVARS:
        raise TraceError(f"settings.cvars: more than {MAX_CVARS} entries")
    cvars = []
    for name, value in cvars_raw.items():
        if identity_key(name):
            raise TraceError(
                f"settings.cvars: unknown field {name!r}: a trace holds no names, SteamIDs or IP addresses"
            )
        if not CVAR_NAME.fullmatch(name) or not name.startswith(CVAR_PREFIXES):
            raise TraceError(f"settings.cvars: a name is outside the recorded prefixes ({', '.join(CVAR_PREFIXES)})")
        if not isinstance(value, str) or len(value) > 256 or not value.isprintable():
            raise TraceError(f"settings.cvars.{name}: must be the value as a string")
        cvars.append((name, value))
    theater = obj(settings["theater"], "settings.theater")
    keys(theater, THEATER_KEYS, "settings.theater")
    sha = theater["sha256"]
    if not isinstance(sha, str) or not SHA256.fullmatch(sha):
        raise TraceError("settings.theater.sha256: must be 64 lowercase hex digits")
    return Settings(
        tuple(sorted(cvars)),
        Theater(text(theater["name"], "settings.theater.name"), sha),
        integer(settings["tickrate"], "settings.tickrate", 1, 1000),
    )


# Event fields: each checker takes the raw value, its path and the context.
Checker = Callable[[object, str, EventContext], object]


def _who(value: object, where: str, ctx: EventContext) -> str:
    uid = identifier(value, where)
    if uid not in ctx.players:
        raise TraceError(f"{where}: no such player")
    return uid


def _who_or_none(value: object, where: str, ctx: EventContext) -> str | None:
    return None if value is None else _who(value, where, ctx)


def _stage(value: object, where: str, ctx: EventContext) -> int:
    return integer(value, where, 0, ctx.stages - 1)


def _choice(*allowed: str) -> Checker:
    def check(value: object, where: str, _: EventContext) -> str:
        if value not in allowed:
            raise TraceError(f"{where}: must be one of {', '.join(allowed)}")
        assert isinstance(value, str)
        return value

    return check


def _pellets(value: object, where: str, _: EventContext) -> tuple[tuple[float, float], ...]:
    return tuple(direction(p, f"{where}[{i}]") for i, p in enumerate(items(value, where, MAX_PELLETS)))


_TEXT: Checker = lambda v, w, _: text(v, w)  # noqa: E731
_POINT: Checker = lambda v, w, _: point(v, w)  # noqa: E731
_DIR: Checker = lambda v, w, _: direction(v, w)  # noqa: E731
_CLIP: Checker = lambda v, w, _: integer(v, w, 0, MAX_ROUNDS)  # noqa: E731
_BOOL: Checker = lambda v, w, _: boolean(v, w)  # noqa: E731
_ALIVE: Checker = lambda v, w, _: integer(v, w, 0, MAX_PLAYERS)  # noqa: E731


def _whole(value: object, where: str, low: int, high: int) -> int:
    """An integer; a float with no fraction (`140.0`) counts, because a writer may emit one."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return integer(value, where, low, high)


_TEXT_OR_EMPTY: Checker = lambda v, w, _: "" if v == "" else text(v, w)  # noqa: E731
_FIELDS: Final[dict[str, Checker]] = {
    "kind": _TEXT,
    "player": _who,
    "attacker": _who_or_none,
    "victim": _who,
    "by": _who_or_none,
    "weapon": _TEXT,
    "origin": _POINT,
    "dir": _DIR,
    "pos": _POINT,
    "spread": lambda v, w, _: number(v, w, 0.0, MAX_SPREAD),
    "pellets": _pellets,
    "hitgroup": lambda v, w, _: integer(v, w, 0, MAX_HITGROUP),
    "amount": lambda v, w, _: number(v, w, 0.0, math.inf),
    "health": lambda v, w, _: _whole(v, w, 0, MAX_CACHE_HEALTH),
    "clip": _CLIP,
    "interrupted": _BOOL,
    "mag_out": _CLIP,
    "mag_in": _CLIP,
    "kit": lambda v, w, _: _kit(v, w),
    "stage": _stage,
    "attackers_alive": _ALIVE,
    "dropped": _BOOL,
    "item": _TEXT,
    "replaced": _TEXT,
    "entity": lambda v, w, _: integer(v, w, 0, MAX_ENTITY),
    "state": _choice("open", "closed"),
    "class": _TEXT,
    "target": _POINT,
    "mode": _choice("semi", "burst", "auto"),
    "deployed": _BOOL,
    "cooked": lambda v, w, _: number(v, w, 0.0, MAX_COOKED),
    "reason": _choice("capture", "wipe", "time", "other"),
    "deadline": lambda v, w, _: number(v, w, 0.0, MAX_SECONDS),
    "hammer": lambda v, w, _: integer(v, w, 0, MAX_HAMMER_ID),
    "hold": lambda v, w, _: number(v, w, 0.0, MAX_BLIND_SECONDS),
    "fade": lambda v, w, _: number(v, w, 0.0, MAX_BLIND_SECONDS),
    "alpha": lambda v, w, _: integer(v, w, 0, 255),
    "source": _TEXT,
    "on": _BOOL,
}
_RELOAD_KIND: Final = _choice("tactical", "empty")
_OBJECTIVE_KIND: Final = _choice("capture", "cache")
_LIGHT_KIND: Final = _choice("flashlight", "laser")


_Spec = tuple[frozenset[str], frozenset[str], Checker | None]


def _spec(required: str = "", optional: str = "", kind: Checker | None = None) -> _Spec:
    return frozenset(required.split()), frozenset(optional.split()), kind


# Each event type: its required fields, its optional fields and the checker of its `kind`.
EVENTS: Final = {
    "shot": _spec("player weapon origin dir spread", "pellets"),
    "damage": _spec("attacker victim weapon hitgroup amount"),
    "kill": _spec("attacker victim weapon"),
    "throw": _spec("player weapon origin", "dir cooked dropped"),
    "drop": _spec("player item pos", "clip"),
    "pickup": _spec("player item clip", "replaced"),
    "door": _spec("entity state", "player hammer"),
    "break": _spec("entity class", "player weapon hammer"),
    "fire_support_call": _spec("player kind target"),
    "fire_support_impact": _spec("kind pos"),
    "fire_mode": _spec("player weapon mode"),
    "bipod": _spec("player weapon deployed"),
    "rack": _spec("player weapon"),
    "jump": _spec("player pos"),
    "pin_pulled": _spec("player weapon"),
    "throw_cancelled": _spec("player weapon"),
    "detonate": _spec("weapon pos", "player"),
    "reload_start": _spec("player weapon kind clip", kind=_RELOAD_KIND),
    "reload_end": _spec("player weapon clip interrupted", "mag_out mag_in"),
    "round_loaded": _spec("player weapon clip"),
    "resupply": _spec("player"),
    "kit_change": _spec("player kit"),
    "objective_active": _spec("stage kind", kind=_OBJECTIVE_KIND),
    "zone_enter": _spec("player stage"),
    "zone_leave": _spec("player stage"),
    "capture_start": _spec("stage attackers_alive"),
    "capture_interrupted": _spec("stage attackers_alive"),
    "capture_end": _spec("stage attackers_alive"),
    "cache_destroyed": _spec("stage by weapon"),
    "cache_damage": _spec("stage amount weapon", "attacker health"),
    "counterattack_start": _spec("stage"),
    "counterattack_end": _spec("stage"),
    "round_start": _spec(),
    "round_timer": _spec("deadline"),
    "blinded": _spec("player hold fade alpha", "source"),
    "light": _spec("player weapon kind on", kind=_LIGHT_KIND),
    "nvg": _spec("player on"),
    "round_end": _spec("reason"),
}


# Plugin builds write the cache damage event under both names; both read as `cache_damage`.
EVENT_ALIASES: Final = {"cache_damaged": "cache_damage"}


def _event(raw: object, where: str, end: float, ctx: EventContext) -> Event:
    event = obj(raw, where)
    kind = event.get("type")
    if isinstance(kind, str) and kind in EVENT_ALIASES:
        if "by" in event and "attacker" not in event:
            # The plugin's `cache_damaged` names the attacker in `by`, as `cache_destroyed` does.
            event = {("attacker" if key == "by" else key): value for key, value in event.items()}
        kind = EVENT_ALIASES[kind]
    if isinstance(kind, str) and kind not in EVENTS and not identity_key(kind):
        raise UnknownFieldError(f"{where}.type: unknown event type {kind!r}")
    if not isinstance(kind, str) or kind not in EVENTS:
        raise TraceError(f"{where}.type: must be one of {', '.join(sorted(EVENTS))}")
    required, optional, kind_check = EVENTS[kind]
    keys(event, required | {"t", "type"}, where, optional)
    values: dict[str, object] = {}
    for field in sorted(set(event) - {"t", "type"}):
        check = kind_check if field == "kind" and kind_check is not None else _FIELDS[field]
        if kind in {"cache_damage", "cache_destroyed"} and field == "weapon":
            check = _TEXT_OR_EMPTY  # a hit with no weapon (fire, a blast) writes an empty string
        values["klass" if field == "class" else field] = check(event[field], f"{where}.{field}", ctx)
    if kind == "throw":
        values.setdefault("cooked", 0.0)
        values.setdefault("dropped", False)
        if "dir" not in values and not values["dropped"]:
            raise TraceError(f"{where}.dir: missing (only a dropped throw may leave it out)")
    return Event(number(event["t"], where + ".t", 0.0, end), kind, **values)  # ty: ignore[invalid-argument-type]


def check_event(raw: object, index: int, end: float, ctx: EventContext, previous: float) -> Event:
    """Entry `index` of the events, with every field checked; `previous` is the time of the entry before it."""
    where = f"events[{index}]"
    event = _event(raw, where, end, ctx)
    if event.t < previous:
        raise TraceError(f"{where}.t: earlier than the event before it")
    return event


def parse_v2(top: Mapping[str, object]) -> HumanTrace:
    """A version 2 trace document, already parsed from JSON and with its schema and version checked."""
    keys(top, TOP_KEYS, "trace")
    rate = integer(top["rate_hz"], "rate_hz", MIN_RATE, MAX_RATE)
    bot_rate = integer(top["bot_rate_hz"], "bot_rate_hz", 0, rate)
    end = number(top["round_seconds"], "round_seconds", 0.0, MAX_SECONDS)
    stages = integer(top["stages"], "stages", 1, MAX_STAGES)
    settings = _settings(top["settings"])
    budget = [0]
    players: dict[str, Player] = {}
    for p, raw in enumerate(items(top["players"], "players", MAX_PLAYERS)):
        player = _player(raw, f"players[{p}]", end, (rate, bot_rate), budget)
        if player.id in players:
            raise TraceError(f"players[{p}].id: repeated")
        players[player.id] = player
    ctx = EventContext(players, stages)
    events: list[Event] = []
    for e, raw in enumerate(items(top["events"], "events", MAX_EVENTS)):
        events.append(check_event(raw, e, end, ctx, events[-1].t if events else 0.0))
    return HumanTrace(
        identifier(top["round"], "round"),
        identifier(top["session"], "session"),
        _slug(top["map"], "map"),
        _slug(top["mode"], "mode"),
        _started_at(top["started_at"], "started_at"),
        rate,
        bot_rate,
        end,
        stages,
        settings,
        tuple(players.values()),
        tuple(events),
    )


def _track(life: Life, rate: float, zero: float) -> list[tuple[float, float]]:
    """The positions at each `SAMPLE_SECONDS` step from `zero` while the life runs, as the engine samples them."""
    if not life.samples:
        return []
    last = life.start + (len(life.samples) - 1) / rate
    step = math.ceil((life.start - zero) / SAMPLE_SECONDS - 1e-9)
    track = []
    while zero + step * SAMPLE_SECONDS <= last:
        t = zero + step * SAMPLE_SECONDS
        if t >= zero:
            sample = life.samples[min(round((t - life.start) * rate), len(life.samples) - 1)]
            track.append((sample.x, sample.y))
        step += 1
    return track


def _victim_position(trace: HumanTrace, event: Event, where: str) -> tuple[float, float] | None:
    player = next(p for p in trace.players if p.id == event.victim)
    life = next((life for life in player.lives if life.start <= event.t <= life.end), None)
    if life is None:
        raise TraceError(f"{where}.t: the victim is not alive at this time")
    if not life.samples:
        return None
    rate = trace.bot_rate_hz if player.bot else trace.rate_hz
    sample = life.samples[min(round((event.t - life.start) * rate), len(life.samples) - 1)]
    return sample.x, sample.y


def round_record(trace: HumanTrace) -> RoundRecord:
    """The calibration's record of the round: 5-second positions, lives, kill positions and objective times."""
    # Time zero is the start of the freeze; the calibration counts from the round_start event.
    zero = next((event.t for event in trace.events if event.type == "round_start"), 0.0)
    cells: list[tuple[float, float]] = []
    lives: list[float] = []
    for player in trace.players:
        rate = trace.bot_rate_hz if player.bot else trace.rate_hz
        for life in player.lives:
            track = _track(life, rate, zero)
            cells.extend(track)
            if track:
                lives.append(len(track) * SAMPLE_SECONDS)
    kills = []
    for e, event in enumerate(trace.events):
        if event.type == "kill":
            where = _victim_position(trace, event, f"events[{e}]")
            if where is not None:
                kills.append(where)
    # An objective is taken when its point is captured or its cache destroyed.
    captures = [event.t - zero for event in trace.events if event.type in {"capture_end", "cache_destroyed"}]
    durations, censored = _objectives(captures, trace.round_seconds - zero, trace.stages)
    return RoundRecord(tuple(cells), tuple(sorted(lives)), tuple(kills), durations, censored)
