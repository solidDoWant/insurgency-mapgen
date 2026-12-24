"""A small reader for the animation timing of Source model files (``.mdl``).

srctools reads a model's sequences but not their frame counts or frame rates, and a weapon's reload, draw and
cock times are sequence durations. This module is the one other parser this project writes besides the
Insurgency nav reader (owner decision): it reads only the studio header's sequence and animation counts, the
sequence descriptors (label, activity, flags, events) and the animation descriptors (frame rate, frame count),
and the ``$includemodel`` list. The model is untrusted input: every count, offset and string is checked against
the file size, and a malformed file raises `MdlError`.

A sequence's duration is what the engine's ``SequenceDuration`` returns at playback rate 1:
``(numframes - 1) / fps`` of the sequence's first animation (0 for a one-frame animation).
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath

SUPPORTED_VERSIONS = range(44, 50)
MAX_INCLUDE_DEPTH = 4

_HEADER_MIN = 344
_ANIMDESC_SIZE = 100
_SEQDESC_SIZE = 212
_EVENT_SIZE = 80
_EVENT_NAME = 76  # the place of the name inside an event
_INCLUDE_SIZE = 8
_MAX_STRING = 256


class MdlError(ValueError):
    """The file is not a model this reader understands, or a field points outside it."""


@dataclass(frozen=True)
class Sequence:
    """One sequence: its label, its activity name (``""`` when it has none) and its length in seconds."""

    label: str
    activity: str
    duration: float
    fps: float
    frames: int
    events: tuple[tuple[float, int], ...]  # (cycle, event id), in file order
    named: tuple[tuple[float, str], ...] = ()  # (cycle, name) of the events that the file names, not numbers


@dataclass(frozen=True)
class Model:
    """The sequences a model file holds itself, and the models it includes (game paths)."""

    path: str
    sequences: tuple[Sequence, ...]
    includes: tuple[str, ...]


def _unpack(data: bytes, fmt: str, offset: int, what: str) -> tuple[int | float, ...]:
    size = struct.calcsize(fmt)
    if offset < 0 or offset + size > len(data):
        raise MdlError(f"{what}: bytes {offset}..{offset + size} are outside the file ({len(data)} bytes)")
    return struct.unpack_from(fmt, data, offset)


def _int(data: bytes, offset: int, what: str) -> int:
    return int(_unpack(data, "<i", offset, what)[0])


def _string(data: bytes, offset: int, what: str) -> str:
    if offset < 0 or offset >= len(data):
        raise MdlError(f"{what}: string at {offset} is outside the file ({len(data)} bytes)")
    end = data.find(b"\0", offset, min(len(data), offset + _MAX_STRING))
    if end < 0:
        raise MdlError(f"{what}: string at {offset} has no end within {_MAX_STRING} bytes")
    return data[offset:end].decode("ascii", errors="replace")


def _count(data: bytes, offset: int, count: int, size: int, what: str) -> None:
    if count < 0 or count > len(data) // size or offset < 0 or offset + count * size > len(data):
        raise MdlError(f"{what}: {count} entries of {size} bytes at {offset} do not fit in {len(data)} bytes")


def parse(data: bytes, path: str = "") -> Model:
    """Read the sequences and includes of a model file's bytes."""
    if len(data) < _HEADER_MIN:
        raise MdlError(f"{path}: {len(data)} bytes is shorter than a model header")
    if data[:4] != b"IDST":
        raise MdlError(f"{path}: not a studio model (magic {data[:4]!r})")
    version = _int(data, 4, "version")
    if version not in SUPPORTED_VERSIONS:
        raise MdlError(f"{path}: model version {version} is not supported")
    anim_count, anim_at, seq_count, seq_at = (_int(data, o, "header") for o in (180, 184, 188, 192))
    include_count, include_at = _int(data, 336, "header"), _int(data, 340, "header")
    _count(data, anim_at, anim_count, _ANIMDESC_SIZE, "animations")
    _count(data, seq_at, seq_count, _SEQDESC_SIZE, "sequences")
    _count(data, include_at, include_count, _INCLUDE_SIZE, "included models")

    anims: list[tuple[float, int]] = []
    for i in range(anim_count):
        base = anim_at + i * _ANIMDESC_SIZE
        fps = float(_unpack(data, "<f", base + 8, "animation")[0])
        frames = _int(data, base + 16, "animation")
        anims.append((fps, frames))

    sequences = []
    for i in range(seq_count):
        base = seq_at + i * _SEQDESC_SIZE
        label = _string(data, base + _int(data, base + 4, "sequence"), "sequence label")
        act_at = _int(data, base + 8, "sequence")
        activity = _string(data, base + act_at, "sequence activity") if act_at else ""
        event_count, event_at = _int(data, base + 24, "sequence"), _int(data, base + 28, "sequence")
        blends, anim_index_at = _int(data, base + 56, "sequence"), _int(data, base + 60, "sequence")
        if blends < 1:
            raise MdlError(f"{path}: sequence {label!r} has {blends} blends")
        anim_number = int(_unpack(data, "<h", base + anim_index_at, "sequence animation index")[0])
        if not 0 <= anim_number < len(anims):
            raise MdlError(f"{path}: sequence {label!r} uses animation {anim_number} of {len(anims)}")
        fps, frames = anims[anim_number]
        if frames < 0 or not fps >= 0:
            raise MdlError(f"{path}: sequence {label!r} has {frames} frames at {fps} fps")
        duration = (frames - 1) / fps if frames > 1 and fps > 0 else 0.0
        _count(data, base + event_at, event_count, _EVENT_SIZE, "events")
        events, named = [], []
        for j in range(event_count):
            at = base + event_at + j * _EVENT_SIZE
            cycle, event_id = _unpack(data, "<fi", at, "event")
            events.append((float(cycle), int(event_id)))
            name_at = _int(data, at + _EVENT_NAME, "event")
            if name_at and not event_id:
                named.append((float(cycle), _string(data, at + name_at, "event name")))
        sequences.append(Sequence(label, activity, duration, fps, frames, tuple(events), tuple(named)))

    includes = []
    for i in range(include_count):
        base = include_at + i * _INCLUDE_SIZE
        includes.append(_string(data, base + _int(data, base + 4, "included model"), "included model"))
    return Model(path, tuple(sequences), tuple(includes))


def game_path(name: str) -> str:
    """A model path as the game's file system resolves it: case-insensitive, with ``/`` or ``\\`` between
    parts (models name their includes with backslashes). Returned in lower case with ``/``."""
    return str(PurePosixPath(name.replace("\\", "/").lower()))


def load(read: Callable[[str], bytes | None], path: str) -> list[Model]:
    """The model at game path `path` and, after it, every model it includes (depth first, in file order).

    `read` takes a `game_path` and returns the file's bytes, or `None` when the game ships no such file; a
    missing include is skipped (the engine skips it too). The top model must exist. Includes nest at most
    `MAX_INCLUDE_DEPTH` deep and a path is loaded once."""
    seen: set[str] = set()

    def walk(name: str, level: int) -> list[Model]:
        key = game_path(name)
        if key in seen:
            return []
        seen.add(key)
        data = read(key)
        if data is None:
            if level == 0:
                raise MdlError(f"{name}: no such model")
            return []
        model = parse(data, name)
        if level >= MAX_INCLUDE_DEPTH and model.includes:
            raise MdlError(f"{name}: includes nest deeper than {MAX_INCLUDE_DEPTH}")
        found = [model]
        for inc in model.includes:
            found.extend(walk(inc, level + 1))
        return found

    return walk(path, 0)
