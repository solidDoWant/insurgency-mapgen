"""Reading anonymised human traces into the calibration's round records.

A trace is one JSON document for one round (format: `docs/dev/human-trace.md`).
It holds only random ids, so any key the format does not list (a name or a
SteamID field, for example) is an error, as is a value outside its range.
The reader resamples the positions to `SAMPLE_SECONDS`, like the engine's
telemetry, and returns a `RoundRecord`, so `distributions` compares it with
engine and simulated rounds.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from mapgen.sim.calibrate import SAMPLE_SECONDS, RoundRecord, _objectives

SCHEMA_NAME: Final = "human-trace"
SCHEMA_VERSION: Final = 1
MIN_RATE: Final = 16.0
MAX_RATE: Final = 128.0
MAX_PLAYERS: Final = 64
MAX_SAMPLES: Final = 2_000_000
MAX_EVENTS: Final = 100_000
MAX_COORDINATE: Final = 65536.0
MAX_SECONDS: Final = 86_400.0
ID_PATTERN: Final = re.compile(r"[0-9a-f]{32}")
TOP_KEYS: Final = frozenset({"schema", "version", "session", "rate_hz", "stages", "round_seconds", "players", "events"})
PLAYER_KEYS: Final = frozenset({"id", "team", "start", "samples"})
EVENT_KEYS: Final = {"kill": frozenset({"type", "t", "victim"}), "capture": frozenset({"type", "t"})}


class TraceError(ValueError):
    """The trace is malformed, carries identifying data or has values out of range."""


def _number(value: object, where: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise TraceError(f"{where}: {value!r} is not a number")
    if not low <= value <= high:
        raise TraceError(f"{where}: {value!r} is outside {low} to {high}")
    return float(value)


def _keys(item: Mapping[str, object], allowed: frozenset[str], where: str) -> None:
    extra = sorted(set(item) - allowed)
    if extra:
        raise TraceError(f"{where}: unknown field {extra[0]!r} (a trace holds no names or SteamIDs)")
    missing = sorted(allowed - set(item))
    if missing:
        raise TraceError(f"{where}: missing field {missing[0]!r}")


def _identifier(value: object, where: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise TraceError(f"{where}: must be a random lowercase hex id of 32 digits")
    return value


def _object(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TraceError(f"{where}: not an object")
    return value


def _list(value: object, where: str, limit: int) -> Sequence[object]:
    if not isinstance(value, list):
        raise TraceError(f"{where}: not a list")
    if len(value) > limit:
        raise TraceError(f"{where}: more than {limit} entries")
    return value


def _player(raw: object, where: str, end: float, rate: float) -> tuple[str, float, list[tuple[float, float]]]:
    """A player's id, start time and full-rate (x, y) positions, with every field checked."""
    player = _object(raw, where)
    _keys(player, PLAYER_KEYS, where)
    uid = _identifier(player["id"], where + ".id")
    _number(player["team"], where + ".team", 2, 3)
    start = _number(player["start"], where + ".start", 0.0, end)
    samples = _list(player["samples"], where + ".samples", MAX_SAMPLES)
    if not samples:
        raise TraceError(f"{where}.samples: empty")
    rows: list[tuple[float, float]] = []
    for s, sample in enumerate(samples):
        at = f"{where}.samples[{s}]"
        row = _list(sample, at, 5)
        if len(row) != 5:
            raise TraceError(f"{at}: needs x, y, z, yaw and pitch")
        x = _number(row[0], at + " x", -MAX_COORDINATE, MAX_COORDINATE)
        y = _number(row[1], at + " y", -MAX_COORDINATE, MAX_COORDINATE)
        _number(row[2], at + " z", -MAX_COORDINATE, MAX_COORDINATE)
        _number(row[3], at + " yaw", -180.0, 180.0)
        _number(row[4], at + " pitch", -90.0, 90.0)
        rows.append((x, y))
    if start + (len(rows) - 1) / rate > end:
        raise TraceError(f"{where}.samples: run past round_seconds")
    return uid, start, rows


def _resample(start: float, rows: Sequence[tuple[float, float]], rate: float) -> list[tuple[float, float]]:
    """The positions at each multiple of `SAMPLE_SECONDS` while the player lives, as the engine samples them."""
    last = start + (len(rows) - 1) / rate
    step = math.ceil(start / SAMPLE_SECONDS)
    track = []
    while step * SAMPLE_SECONDS <= last:
        track.append(rows[round((step * SAMPLE_SECONDS - start) * rate)])
        step += 1
    return track


def _event(
    raw: object,
    where: str,
    end: float,
    rate: float,
    positions: Mapping[str, tuple[float, list[tuple[float, float]]]],
) -> tuple[str, float, tuple[float, float] | None]:
    """An event's type, time and, for a kill, the victim's position."""
    event = _object(raw, where)
    kind = event.get("type")
    if not isinstance(kind, str) or kind not in EVENT_KEYS:
        raise TraceError(f"{where}.type: must be one of {', '.join(sorted(EVENT_KEYS))}")
    _keys(event, EVENT_KEYS[kind], where)
    t = _number(event["t"], where + ".t", 0.0, end)
    if kind == "capture":
        return kind, t, None
    victim = _identifier(event["victim"], where + ".victim")
    if victim not in positions:
        raise TraceError(f"{where}.victim: no such player")
    start, rows = positions[victim]
    index = round((t - start) * rate)
    if not 0 <= index < len(rows):
        raise TraceError(f"{where}.t: the victim has no sample at this time")
    return kind, t, rows[index]


def parse(document: object) -> RoundRecord:
    """The round record of a trace document already parsed from JSON."""
    top = _object(document, "trace")
    _keys(top, TOP_KEYS, "trace")
    if top["schema"] != SCHEMA_NAME or top["version"] != SCHEMA_VERSION:
        raise TraceError(f"trace: schema must be {SCHEMA_NAME} version {SCHEMA_VERSION}")
    _identifier(top["session"], "session")
    rate = _number(top["rate_hz"], "rate_hz", MIN_RATE, MAX_RATE)
    stages = int(_number(top["stages"], "stages", 1, 64))
    end = _number(top["round_seconds"], "round_seconds", 0.0, MAX_SECONDS)

    positions: dict[str, tuple[float, list[tuple[float, float]]]] = {}
    lives: list[float] = []
    cells: list[tuple[float, float]] = []
    total = 0
    for p, raw in enumerate(_list(top["players"], "players", MAX_PLAYERS)):
        uid, start, rows = _player(raw, f"players[{p}]", end, rate)
        if uid in positions:
            raise TraceError(f"players[{p}].id: repeated")
        total += len(rows)
        if total > MAX_SAMPLES:
            raise TraceError(f"trace: more than {MAX_SAMPLES} samples")
        positions[uid] = (start, rows)
        track = _resample(start, rows, rate)
        cells.extend(track)
        if track:
            lives.append(len(track) * SAMPLE_SECONDS)

    kills: list[tuple[float, float]] = []
    captures: list[float] = []
    for e, raw in enumerate(_list(top["events"], "events", MAX_EVENTS)):
        _, t, where_died = _event(raw, f"events[{e}]", end, rate, positions)
        if where_died is None:
            captures.append(t)
        else:
            kills.append(where_died)
    durations, censored = _objectives(captures, end, stages)
    return RoundRecord(tuple(cells), tuple(sorted(lives)), tuple(kills), durations, censored)


def read_trace(path: Path) -> RoundRecord:
    """The round record of the trace file at `path`."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as error:
        raise TraceError(f"{path}: {error}") from error
    except ValueError as error:
        raise TraceError(f"{path}: not JSON") from error
    try:
        return parse(document)
    except TraceError as error:
        raise TraceError(f"{path}: {error}") from error
