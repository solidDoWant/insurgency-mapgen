"""The Parquet copy of a version 2 human trace: three tables in three files.

A Parquet file holds one schema, so the samples, events and players tables
of a round go to `<prefix>.samples.parquet`, `<prefix>.events.parquet` and
`<prefix>.players.parquet`. Each file's key-value metadata holds `trace`:
the round's top-level keys except `players` and `events`, as JSON.

`read_document` turns the three files back into the JSON document, so the
JSON reader checks it with the same rules and gives the same structures.
pyarrow reads and writes the files; the files are untrusted, so the reader
checks each file's size, row count and columns before it reads the rows.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import pyarrow as pa
import pyarrow.parquet as pq

from mapgen_trace.fields import TraceError, items, obj
from mapgen_trace.v2 import EVENTS, MAX_EVENTS, MAX_LIVES, MAX_PLAYERS, MAX_SAMPLES

TABLES: Final = ("samples", "events", "players")
SUFFIXES: Final = tuple(f".{name}.parquet" for name in TABLES)
COPY_SUFFIX: Final = ".trace.parquet"
METADATA_KEY: Final = b"trace"
MAX_FILE_BYTES: Final = 1 << 30
MAX_ROWS: Final = {"samples": MAX_SAMPLES, "events": MAX_EVENTS, "players": MAX_PLAYERS * MAX_LIVES}

_F64 = pa.float64()
_POINT = pa.list_(_F64)
SAMPLE_COLUMNS: Final[tuple[tuple[str, pa.DataType], ...]] = (
    ("x", _F64),
    ("y", _F64),
    ("z", _F64),
    ("yaw", _F64),
    ("pitch", _F64),
    ("vx", _F64),
    ("vy", _F64),
    ("vz", _F64),
    ("stance", pa.int8()),
    ("lean", pa.int8()),
    ("sprint", pa.int8()),
    ("buttons", pa.int8()),
    ("weapon", pa.dictionary(pa.int32(), pa.string())),
    ("clip", pa.int16()),
    ("health", pa.int8()),
)
_SAMPLE_FIELDS: list[tuple[str, pa.DataType]] = [
    ("player", pa.string()),
    ("life", pa.int32()),
    ("t", _F64),
    *SAMPLE_COLUMNS,
]
SAMPLES: Final = pa.schema(_SAMPLE_FIELDS)
# One nullable column for every event field; `kit` is the kit object as JSON.
EVENT_COLUMNS: Final[tuple[tuple[str, pa.DataType], ...]] = (
    ("player", pa.string()),
    ("attacker", pa.string()),
    ("victim", pa.string()),
    ("by", pa.string()),
    ("weapon", pa.dictionary(pa.int32(), pa.string())),
    ("origin", _POINT),
    ("dir", _POINT),
    ("pos", _POINT),
    ("spread", _F64),
    ("pellets", pa.list_(_POINT)),
    ("hitgroup", pa.int8()),
    ("amount", _F64),
    ("health", pa.int32()),
    ("kind", pa.string()),
    ("clip", pa.int16()),
    ("interrupted", pa.bool_()),
    ("mag_out", pa.int16()),
    ("mag_in", pa.int16()),
    ("kit", pa.string()),
    ("stage", pa.int8()),
    ("attackers_alive", pa.int16()),
    ("reason", pa.string()),
    ("cooked", _F64),
    ("dropped", pa.bool_()),
    ("item", pa.string()),
    ("replaced", pa.string()),
    ("entity", pa.int32()),
    ("state", pa.string()),
    ("class", pa.string()),
    ("target", _POINT),
    ("mode", pa.string()),
    ("deployed", pa.bool_()),
    ("deadline", _F64),
    ("hammer", pa.int32()),
    ("hold", _F64),
    ("fade", _F64),
    ("alpha", pa.int16()),
    ("source", pa.string()),
    ("on", pa.bool_()),
)
_EVENT_FIELDS: list[tuple[str, pa.DataType]] = [
    ("t", _F64),
    ("type", pa.dictionary(pa.int32(), pa.string())),
    *EVENT_COLUMNS,
]
EVENTS_SCHEMA: Final = pa.schema(_EVENT_FIELDS)
# The events table as written before the `health` column was added; still readable.
_EVENTS_WITHOUT_HEALTH: Final = pa.schema([f for f in _EVENT_FIELDS if f[0] != "health"])
# One row for each life; a player with no life has one row whose life columns are null.
_PLAYER_FIELDS: list[tuple[str, pa.DataType]] = [
    ("player", pa.string()),
    ("bot", pa.bool_()),
    ("team", pa.int8()),
    ("life", pa.int32()),
    ("start", _F64),
    ("end", _F64),
    ("died", pa.bool_()),
    ("class", pa.string()),
    ("primary", pa.string()),
    ("primary_attachments", pa.list_(pa.string())),
    ("secondary", pa.string()),
    ("explosives", pa.string()),
    ("armor", pa.string()),
    ("mags", pa.string()),
]
PLAYERS: Final = pa.schema(_PLAYER_FIELDS)
SCHEMAS: Final = {"samples": SAMPLES, "events": EVENTS_SCHEMA, "players": PLAYERS}
LIFE_COLUMNS: Final = ("start", "end", "died", "class", "primary", "primary_attachments", "secondary")


def prefix_of(path: Path) -> Path:
    """The shared prefix of a Parquet copy, from the prefix itself, one of its files or `<prefix>.trace.parquet`."""
    for suffix in (*SUFFIXES, COPY_SUFFIX):
        if path.name.endswith(suffix) and len(path.name) > len(suffix):
            return path.with_name(path.name[: -len(suffix)])
    return path


def is_parquet(path: Path) -> bool:
    return path.name.endswith((*SUFFIXES, COPY_SUFFIX))


def _dumps(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _tables(document: Mapping[str, Any]) -> dict[str, pa.Table]:
    """The three tables of a version 2 document that the reader already accepted."""
    rate, bot_rate = document["rate_hz"], document["bot_rate_hz"]
    samples: dict[str, list[Any]] = {field.name: [] for field in SAMPLES}
    players: dict[str, list[Any]] = {field.name: [] for field in PLAYERS}
    for player in document["players"]:
        lives: list[Any] = player["lives"] or [None]
        for index, life in enumerate(lives):
            row: dict[str, Any] = {"player": player["id"], "bot": player["bot"], "team": player["team"]}
            if life is not None:
                kit = life["kit"]
                row |= {"life": index, "start": life["start"], "end": life["end"], "died": life["died"]}
                row |= {key: kit[key] for key in ("class", "primary", "primary_attachments", "secondary", "armor")}
                row |= {"explosives": _dumps(kit["explosives"]), "mags": _dumps(life["mags"])}
                step = 1 / (bot_rate if player["bot"] else rate) if life["samples"] else 0.0
                for i, sample in enumerate(life["samples"]):
                    samples["player"].append(player["id"])
                    samples["life"].append(index)
                    samples["t"].append(life["start"] + i * step)
                    for (name, _), value in zip(SAMPLE_COLUMNS, sample, strict=True):
                        samples[name].append(value)
            for name, column in players.items():
                column.append(row.get(name))
    events: dict[str, list[Any]] = {field.name: [] for field in EVENTS_SCHEMA}
    for event in document["events"]:
        for name, column in events.items():
            value = event.get(name)
            column.append(_dumps(value) if name == "kit" and value is not None else value)
    return {
        "samples": pa.Table.from_pydict(samples, schema=SAMPLES),
        "events": pa.Table.from_pydict(events, schema=EVENTS_SCHEMA),
        "players": pa.Table.from_pydict(players, schema=PLAYERS),
    }


def write_copy(document: Mapping[str, Any], prefix: Path) -> list[Path]:
    """Write the Parquet copy of an accepted version 2 document next to `prefix`; the paths written."""
    header = _dumps({key: value for key, value in document.items() if key not in {"players", "events"}})
    written = []
    for name, table in _tables(document).items():
        path = prefix.with_name(prefix.name + f".{name}.parquet")
        pq.write_table(table.replace_schema_metadata({METADATA_KEY: header.encode()}), path, compression="zstd")
        written.append(path)
    return written


def _read_table(path: Path, name: str) -> tuple[pa.Table, bytes]:
    """One table of the copy, after the size, row-count and column checks."""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise TraceError(f"{path.name}: more than {MAX_FILE_BYTES} bytes")
        with pq.ParquetFile(path) as parquet:
            if parquet.metadata.num_rows > MAX_ROWS[name]:
                raise TraceError(f"{name}: more than {MAX_ROWS[name]} rows")
            schema = parquet.schema_arrow
            bare = schema.remove_metadata()
            older = name == "events" and bare.equals(_EVENTS_WITHOUT_HEALTH)
            if not older and not bare.equals(SCHEMAS[name]):
                raise TraceError(
                    f"{name}: the columns are not {', '.join(SCHEMAS[name].names)} with the documented types"
                )
            header = (schema.metadata or {}).get(METADATA_KEY)
            if header is None:
                raise TraceError(f"{name}: no trace metadata")
            table = parquet.read()
            if older:
                # Copies written before the cache health column existed read as a null column.
                table = table.add_column(
                    table.schema.get_field_index("amount") + 1, "health", pa.nulls(table.num_rows, pa.int32())
                )
        return table, header
    except (OSError, pa.ArrowException) as error:
        raise TraceError(f"{path.name}: not a readable Parquet table ({type(error).__name__})") from error


def _rows(table: pa.Table) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = table.to_pylist()
    return rows


def _json(value: object, where: str) -> Any:
    if not isinstance(value, str):
        raise TraceError(f"{where}: not a JSON string")
    try:
        return json.loads(value)
    except ValueError as error:
        raise TraceError(f"{where}: not JSON") from error


def _players(rows: Sequence[Mapping[str, Any]], samples: Mapping[tuple[str, int], list[list[Any]]]) -> list[Any]:
    players: dict[str, dict[str, Any]] = {}
    for r, row in enumerate(rows):
        where = f"players table row {r}"
        player = players.setdefault(row["player"], {"id": row["player"], "bot": row["bot"], "team": row["team"]})
        if (player["bot"], player["team"]) != (row["bot"], row["team"]):
            raise TraceError(f"{where}: bot or team differs from the player's other rows")
        if row["life"] is None:
            if any(row[name] is not None for name in (*LIFE_COLUMNS, "life", "explosives", "armor", "mags")):
                raise TraceError(f"{where}: a row with no life has life columns")
            player.setdefault("lives", [])
            continue
        lives = player.setdefault("lives", [])
        if row["life"] != len(lives):
            raise TraceError(f"{where}.life: lives are not numbered 0, 1, ... in order")
        kit = {key: row[key] for key in ("class", "primary", "primary_attachments", "secondary", "armor")}
        kit["explosives"] = _json(row["explosives"], where + ".explosives")
        lives.append(
            {
                "start": row["start"],
                "end": row["end"],
                "died": row["died"],
                "kit": kit,
                "samples": samples.get((row["player"], row["life"]), []),
                "mags": _json(row["mags"], where + ".mags"),
            }
        )
    known = {(uid, i) for uid, player in players.items() for i in range(len(player.get("lives", [])))}
    if set(samples) - known:
        raise TraceError("samples table: rows for a life the players table does not have")
    return list(players.values())


def _events(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    events = []
    for e, row in enumerate(rows):
        kind = row["type"]
        if kind not in EVENTS:
            raise TraceError(f"events table row {e}.type: must be one of {', '.join(sorted(EVENTS))}")
        required, optional, _ = EVENTS[kind]
        event: dict[str, Any] = {"t": row["t"], "type": kind}
        for name, value in row.items():
            if name in {"t", "type"}:
                continue
            if name in required or (name in optional and value is not None):
                event[name] = _json(value, f"events table row {e}.kit") if name == "kit" else value
            elif value is not None:
                raise TraceError(f"events table row {e}: {kind} has no field {name!r}")
        events.append(event)
    return events


def read_document(path: Path) -> dict[str, Any]:
    """The version 2 document held by the Parquet copy that `path` names, still to be checked."""
    prefix = prefix_of(path)
    tables: dict[str, pa.Table] = {}
    headers = set()
    for name in TABLES:
        tables[name], header = _read_table(prefix.with_name(prefix.name + f".{name}.parquet"), name)
        headers.add(header)
    if len(headers) != 1:
        raise TraceError("trace metadata differs between the three files")
    try:
        document = dict(obj(json.loads(headers.pop()), "trace metadata"))
    except (ValueError, UnicodeError) as error:
        raise TraceError("trace metadata: not JSON") from error
    if "players" in document or "events" in document:
        raise TraceError("trace metadata: holds players or events")
    timed: dict[tuple[str, int], list[tuple[float, list[Any]]]] = {}
    names = [name for name, _ in SAMPLE_COLUMNS]
    for row in _rows(tables["samples"]):
        timed.setdefault((row["player"], row["life"]), []).append((row["t"], [row[name] for name in names]))
    # Rows are in time order as written; a stable sort on t keeps that and repairs a reordered file.
    samples = {key: [sample for _, sample in sorted(rows, key=lambda r: r[0])] for key, rows in timed.items()}
    document["players"] = _players(_rows(tables["players"]), samples)
    document["events"] = _events(_rows(tables["events"]))
    items(document["players"], "players", MAX_PLAYERS)
    return document
