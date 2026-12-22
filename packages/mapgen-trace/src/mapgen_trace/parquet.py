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
from typing import Any, Final, Self

import pyarrow as pa
import pyarrow.parquet as pq

from mapgen_trace.fields import TraceError, items, obj
from mapgen_trace.v2 import EVENT_ALIASES, EVENTS, MAX_EVENTS, MAX_LIVES, MAX_PLAYERS, MAX_SAMPLES

TABLES: Final = ("samples", "events", "players")
SUFFIXES: Final = tuple(f".{name}.parquet" for name in TABLES)
COPY_SUFFIX: Final = ".trace.parquet"
METADATA_KEY: Final = b"trace"
MAX_FILE_BYTES: Final = 1 << 30
# The writer holds this many rows of a table in memory, then writes them as one row group.
ROWS_PER_GROUP: Final = 100_000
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
_EVENT_NAMES: Final = tuple(EVENTS_SCHEMA.names)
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


class _Table:
    """One Parquet file, written a row group at a time under a temporary name."""

    def __init__(self, path: Path, schema: pa.Schema, header: str) -> None:
        self.path = path
        self.partial = path.with_name(path.name + ".partial")
        self._schema = schema.with_metadata({METADATA_KEY: header.encode()})
        self._columns: list[list[Any]] = [[] for _ in schema]
        self._groups = 0
        self._writer = pq.ParquetWriter(self.partial, self._schema, compression="zstd")

    def add(self, row: Sequence[Any]) -> None:
        for column, value in zip(self._columns, row, strict=True):
            column.append(value)
        if len(self._columns[0]) >= ROWS_PER_GROUP:
            self._flush()

    def _flush(self) -> None:
        columns = dict(zip(self._schema.names, self._columns, strict=True))
        self._writer.write_table(pa.Table.from_pydict(columns, schema=self._schema))
        self._columns = [[] for _ in self._columns]
        self._groups += 1

    def finish(self) -> None:
        if self._columns[0] or not self._groups:
            self._flush()
        self._writer.close()

    def discard(self) -> None:
        try:
            self._writer.close()
        finally:
            self.partial.unlink(missing_ok=True)


class CopyWriter:
    """Writes the three files of a Parquet copy next to `prefix`, holding at most `ROWS_PER_GROUP` rows of each table.

    It takes the raw values of a document whose reader has accepted them. The files get their names when the
    `with` block ends without an error, so a refused trace leaves nothing behind.
    """

    def __init__(self, document: Mapping[str, Any], prefix: Path) -> None:
        header = _dumps({key: value for key, value in document.items() if key not in {"players", "events"}})
        self.paths = [prefix.with_name(prefix.name + f".{name}.parquet") for name in TABLES]
        self._tables: list[_Table] = []
        try:
            for name, path in zip(TABLES, self.paths, strict=True):
                self._tables.append(_Table(path, SCHEMAS[name], header))
        except BaseException:
            self._discard()
            raise
        self._samples, self._events, self._players = self._tables

    def __enter__(self) -> Self:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: object, trace: object) -> None:
        if kind is not None:
            self._discard()
            return
        try:
            for table in self._tables:
                table.finish()
        except BaseException:
            self._discard()
            raise
        for table in self._tables:
            table.partial.replace(table.path)

    def _discard(self) -> None:
        for table in self._tables:
            table.discard()

    def player(self, player: Mapping[str, Any]) -> None:
        """One row for each life of the player; the samples are added separately."""
        lives: list[Any] = player["lives"] or [None]
        for index, life in enumerate(lives):
            row: dict[str, Any] = {"player": player["id"], "bot": player["bot"], "team": player["team"]}
            if life is not None:
                kit = life["kit"]
                row |= {"life": index, "start": life["start"], "end": life["end"], "died": life["died"]}
                row |= {key: kit[key] for key in ("class", "primary", "primary_attachments", "secondary", "armor")}
                row |= {"explosives": _dumps(kit["explosives"]), "mags": _dumps(life["mags"])}
            self._players.add([row.get(name) for name in PLAYERS.names])

    def sample(self, player: str, life: int, t: float, values: Sequence[Any]) -> None:
        self._samples.add((player, life, t, *values))

    def event(self, event: Mapping[str, Any]) -> None:
        kit = event.get("kit")
        self._events.add(
            [_dumps(kit) if name == "kit" and kit is not None else event.get(name) for name in _EVENT_NAMES]
        )


def write_copy(document: Mapping[str, Any], prefix: Path) -> list[Path]:
    """Write the Parquet copy of an accepted version 2 document next to `prefix`; the paths written."""
    with CopyWriter(document, prefix) as writer:
        for player in document["players"]:
            writer.player(player)
            rate = document["bot_rate_hz"] if player["bot"] else document["rate_hz"]
            for index, life in enumerate(player["lives"]):
                for i, sample in enumerate(life["samples"]):
                    writer.sample(player["id"], index, life["start"] + i * (1 / rate), sample)
        for event in document["events"]:
            writer.event(event)
    return writer.paths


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
    for e, written in enumerate(rows):
        row, kind = written, EVENT_ALIASES.get(written["type"], written["type"])
        if kind != row["type"] and row["attacker"] is None:
            # The copy holds the event as the plugin wrote it, with the attacker in `by`.
            row = {**row, "attacker": row["by"], "by": None}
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
