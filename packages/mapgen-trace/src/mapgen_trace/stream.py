"""Converting a version 2 trace without holding its JSON in memory.

A round of a few MB gzipped can hold hundreds of MB of JSON, and ten times that as Python objects. The
keys of an object come in any order (`start` may follow `samples`, `events` may come before `players`), so
the file is read twice: `read_outline` keeps everything but the samples and the events, and `copy_rows`
then checks each sample and event against the outline and writes it to the Parquet copy in batches.
ijson parses the JSON; the field rules are those of `mapgen_trace.v2`.
"""

from __future__ import annotations

import gzip
import zlib
from collections.abc import Generator, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final, Protocol

import ijson

from mapgen_trace.fields import TraceError, refuse_identities
from mapgen_trace.parquet import CopyWriter
from mapgen_trace.v2 import MAX_EVENTS, EventContext, HumanTrace, Sample, SampleCount, check_event, check_sample

MAX_FILE_BYTES: Final = 1 << 30
GZIP_MAGIC: Final = b"\x1f\x8b"
WEAPON: Final = Sample._fields.index("weapon")
_STARTS: Final = frozenset({"start_map", "start_array"})
_ENDS: Final = frozenset({"end_map", "end_array"})

Token = tuple[str, Any]
Tokens = Iterator[Token]


class Readable(Protocol):
    def read(self, size: int, /) -> bytes: ...


class LimitedReader:
    """A stream that refuses to give more than `limit` bytes."""

    def __init__(self, stream: Readable, limit: int) -> None:
        self._stream = stream
        self._limit = limit
        self._left = limit

    def read(self, size: int = -1) -> bytes:
        most = self._left + 1
        data = self._stream.read(most if size < 0 else min(size, most))
        self._left -= len(data)
        if self._left < 0:
            raise TraceError(f"more than {self._limit} bytes of JSON")
        return data


@contextmanager
def open_json(path: Path) -> Generator[LimitedReader]:
    """The JSON text of a plain or gzip file; a file that cannot be read or is not JSON is a `TraceError`."""
    try:
        with path.open("rb") as raw:
            compressed = raw.read(2) == GZIP_MAGIC
        with gzip.open(path, "rb") if compressed else path.open("rb") as stream:
            yield LimitedReader(stream, MAX_FILE_BYTES)
    except TraceError:
        raise
    except (OSError, EOFError, zlib.error, UnicodeError) as error:
        raise TraceError(str(error)) from error
    except ijson.JSONError as error:
        raise TraceError("not JSON") from error


@contextmanager
def _open_tokens(path: Path) -> Generator[Tokens]:
    with open_json(path) as stream:
        tokens: Tokens = ijson.basic_parse(stream, use_float=True)
        yield tokens
        # Reading to the end finds text after the document and a damaged gzip tail.
        for _ in tokens:
            pass


def _value(first: Token, tokens: Tokens) -> Any:
    """The whole value that starts with the token `first`."""
    event, value = first
    if event not in _STARTS:
        return value
    builder = ijson.ObjectBuilder()
    builder.event(event, value)
    depth = 1
    while depth:
        event, value = next(tokens)
        builder.event(event, value)
        depth += (event in _STARTS) - (event in _ENDS)
    return builder.value


def _row(first: Token, tokens: Tokens) -> Any:
    """`_value` for a sample: a flat list, read without the general builder because there are millions."""
    if first[0] != "start_array":
        return _value(first, tokens)
    row = []
    for event, value in tokens:
        if event == "end_array":
            break
        row.append(_value((event, value), tokens) if event in _STARTS else value)
    return row


def _count(tokens: Tokens) -> int:
    """Passes over the rest of an open list or object; how many values (and keys) it holds."""
    count = depth = 0
    for event, _ in tokens:
        if event in _ENDS:
            if not depth:
                break
            depth -= 1
            continue
        if not depth:
            count += 1
        if event in _STARTS:
            depth += 1
    return count


def _members(tokens: Tokens, where: str) -> Iterator[tuple[str, Token]]:
    """Each key of an open object with its value's first token; the caller reads the value to its end."""
    seen = set()
    for event, key in tokens:
        if event == "end_map":
            return
        if key in seen:
            raise TraceError(f"{where}: a key is repeated")
        seen.add(key)
        yield key, next(tokens)


def _elements(tokens: Tokens) -> Iterator[tuple[int, Token]]:
    """Each value of an open list, as `_members` gives those of an object."""
    return enumerate(iter(lambda: next(tokens), ("end_array", None)))


def _outline_life(first: Token, tokens: Tokens, where: str) -> Any:
    if first[0] != "start_map":
        return _value(first, tokens)
    return {
        key: SampleCount(_count(tokens)) if (key, token[0]) == ("samples", "start_array") else _value(token, tokens)
        for key, token in _members(tokens, where)
    }


def _outline_player(first: Token, tokens: Tokens, where: str) -> Any:
    if first[0] != "start_map":
        return _value(first, tokens)
    player: dict[str, Any] = {}
    for key, token in _members(tokens, where):
        if (key, token[0]) == ("lives", "start_array"):
            player[key] = [_outline_life(life, tokens, f"{where}.lives[{i}]") for i, life in _elements(tokens)]
        else:
            player[key] = _value(token, tokens)
    return player


def read_outline(path: Path) -> Any:
    """The document at `path` with a `SampleCount` for each life's samples and no events, still to be checked."""
    with _open_tokens(path) as tokens:
        first = next(tokens)
        if first[0] != "start_map":
            return _value(first, tokens)
        top: dict[str, Any] = {}
        for key, token in _members(tokens, "trace"):
            if (key, token[0]) == ("players", "start_array"):
                top[key] = [_outline_player(player, tokens, f"players[{p}]") for p, player in _elements(tokens)]
            elif (key, token[0]) == ("events", "start_array"):
                _count(tokens)
                top[key] = []
            else:
                top[key] = _value(token, tokens)
        return top


def _copy_samples(tokens: Tokens, trace: HumanTrace, writer: CopyWriter, p: int, index: int) -> None:
    """The samples of life `index` of player `p`."""
    player = trace.players[p]
    rate = trace.bot_rate_hz if player.bot else trace.rate_hz
    step = 1 / rate if rate else 0.0
    start = player.lives[index].start
    at = f"players[{p}].lives[{index}].samples"
    weapon = None
    for i, first in _elements(tokens):
        row = _row(first, tokens)
        where = f"{at}[{i}]"
        sample = check_sample(row, where)
        if sample.weapon != weapon:  # the only text in a sample; it rarely changes between two
            refuse_identities(sample.weapon, f"{where}[{WEAPON}]")
            weapon = sample.weapon
        writer.sample(player.id, index, start + i * step, row)


def _copy_players(tokens: Tokens, trace: HumanTrace, writer: CopyWriter) -> None:
    for p, _ in _elements(tokens):
        for key, token in _members(tokens, f"players[{p}]"):
            if key != "lives":
                _value(token, tokens)
                continue
            for i, _ in _elements(tokens):
                for name, value in _members(tokens, f"players[{p}].lives[{i}]"):
                    if name == "samples":
                        _copy_samples(tokens, trace, writer, p, i)
                    else:
                        _value(value, tokens)


def _copy_events(tokens: Tokens, trace: HumanTrace, writer: CopyWriter) -> None:
    ctx = EventContext({player.id: player for player in trace.players}, trace.stages)
    previous = 0.0
    for e, first in _elements(tokens):
        if e >= MAX_EVENTS:
            raise TraceError(f"events: more than {MAX_EVENTS} entries")
        raw = _value(first, tokens)
        previous = check_event(raw, e, trace.round_seconds, ctx, previous).t
        refuse_identities(raw, f"events[{e}]")
        writer.event(raw)


def copy_rows(path: Path, outline: Mapping[str, Any], trace: HumanTrace, prefix: Path) -> list[Path]:
    """Write the Parquet copy of the document at `path`; `trace` is its outline, checked. The paths written."""
    with CopyWriter(outline, prefix) as writer, _open_tokens(path) as tokens:
        for player in outline["players"]:
            writer.player(player)
        next(tokens)
        for key, token in _members(tokens, "trace"):
            if key == "players":
                _copy_players(tokens, trace, writer)
            elif key == "events":
                _copy_events(tokens, trace, writer)
            else:
                _value(token, tokens)
    return writer.paths
