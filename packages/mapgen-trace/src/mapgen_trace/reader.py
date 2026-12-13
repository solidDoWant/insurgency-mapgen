"""Reading anonymised human traces into the calibration's round records.

A trace is one JSON document for one round, plain or gzip-compressed (format:
`docs/dev/human-trace.md`). It holds only random ids, so any key the format
does not list (a name or a SteamID field, for example) is an error, as is a
value outside its range. Version 1 holds positions and view angles; version 2
(`mapgen_trace.v2`) adds full samples, kits, settings and game events.
The reader resamples the positions to `SAMPLE_SECONDS`, like the engine's
telemetry, and returns a `RoundRecord`, so `distributions` compares it with
engine and simulated rounds.
"""

from __future__ import annotations

import gzip
import json
import math
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from mapgen_trace.fields import MAX_COORDINATE, MAX_SECONDS, TraceError, refuse_identities
from mapgen_trace.fields import identifier as _identifier
from mapgen_trace.fields import items as _list
from mapgen_trace.fields import keys as _keys
from mapgen_trace.fields import number as _number
from mapgen_trace.fields import obj as _object
from mapgen_trace.parquet import is_parquet, prefix_of, read_document, write_copy
from mapgen_trace.record import SAMPLE_SECONDS, RoundRecord
from mapgen_trace.record import objectives as _objectives
from mapgen_trace.v2 import IDENTITY_EXEMPT, HumanTrace, parse_v2, round_record

__all__ = ["HumanTrace", "TraceError", "convert_trace", "load_trace", "parse", "read_trace"]

SCHEMA_NAME: Final = "human-trace"
SCHEMA_VERSION: Final = 1
VERSIONS: Final = (1, 2)
MIN_RATE: Final = 16.0
MAX_RATE: Final = 128.0
MAX_PLAYERS: Final = 64
MAX_SAMPLES: Final = 2_000_000
MAX_EVENTS: Final = 100_000
MAX_FILE_BYTES: Final = 1 << 30
GZIP_MAGIC: Final = b"\x1f\x8b"
TOP_KEYS: Final = frozenset({"schema", "version", "session", "rate_hz", "stages", "round_seconds", "players", "events"})
PLAYER_KEYS: Final = frozenset({"id", "team", "start", "samples"})
EVENT_KEYS: Final = {"kill": frozenset({"type", "t", "victim"}), "capture": frozenset({"type", "t"})}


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


def _version(document: object) -> tuple[Mapping[str, object], int]:
    """The document as an object and its version."""
    top = _object(document, "trace")
    if top.get("schema") != SCHEMA_NAME:
        raise TraceError(f"schema: must be {SCHEMA_NAME!r}")
    version = top.get("version")
    if isinstance(version, bool) or version not in VERSIONS:
        raise TraceError(f"version: must be one of {', '.join(map(str, VERSIONS))}")
    assert isinstance(version, int)
    return top, version


def parse(document: object) -> RoundRecord:
    """The round record of a trace document of either version, already parsed from JSON."""
    top, version = _version(document)
    if version == 2:
        trace = parse_v2(top)
        refuse_identities(top, "", IDENTITY_EXEMPT)
        return round_record(trace)
    record = _parse_v1(top)
    refuse_identities(top, "", IDENTITY_EXEMPT)
    return record


def _parse_v1(top: Mapping[str, object]) -> RoundRecord:
    _keys(top, TOP_KEYS, "trace")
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


def _document(path: Path) -> object:
    """The document in the file at `path`: plain or gzip JSON (at most `MAX_FILE_BYTES`) or a Parquet copy."""
    if is_parquet(path):
        try:
            return read_document(path)
        except TraceError as error:
            raise type(error)(f"{path}: {error}") from error
    try:
        with path.open("rb") as raw:
            compressed = raw.read(2) == GZIP_MAGIC
        with gzip.open(path, "rb") if compressed else path.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise TraceError(f"{path}: more than {MAX_FILE_BYTES} bytes of JSON")
        text = data.decode("utf-8")
        del data
        return json.loads(text)
    except TraceError:
        raise
    except (OSError, EOFError, zlib.error, UnicodeError) as error:
        raise TraceError(f"{path}: {error}") from error
    except ValueError as error:
        raise TraceError(f"{path}: not JSON") from error


def read_trace(path: Path) -> RoundRecord:
    """The round record of the trace file at `path`, of either version."""
    document = _document(path)
    try:
        return parse(document)
    except TraceError as error:
        raise type(error)(f"{path}: {error}") from error


def _load_v2(path: Path) -> tuple[Mapping[str, object], HumanTrace]:
    document = _document(path)
    try:
        top, version = _version(document)
        if version != 2:
            raise TraceError("version: only version 2 holds the full trace")
        trace = parse_v2(top)
        refuse_identities(top, "", IDENTITY_EXEMPT)
        return top, trace
    except TraceError as error:
        raise type(error)(f"{path}: {error}") from error


def load_trace(path: Path) -> HumanTrace:
    """The whole version 2 trace at `path` (JSON or a Parquet copy): samples, kits, settings and events."""
    return _load_v2(path)[1]


def convert_trace(source: Path, out: Path) -> list[Path]:
    """Check the version 2 trace at `source` and write its Parquet copy at the prefix `out`; the files written.

    `out` is the shared prefix of the three files; a path ending in `.trace.parquet` names the same prefix.
    """
    top = _load_v2(source)[0]
    return write_copy(top, prefix_of(out))
