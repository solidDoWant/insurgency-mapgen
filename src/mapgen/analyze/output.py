"""The one serializer every analyzer document goes through.

Byte-identical output for the same inputs: keys sorted, floats rounded to a
fixed number of decimal places (and -0.0 written as 0.0), two-space indent,
ASCII only, one trailing newline. Values whose order or text is not stable
(sets, NaN, infinity, non-string keys) are refused instead of written.
"""

import io
import json
import math
from collections.abc import Iterator, Mapping
from itertools import chain, islice
from typing import IO, Final, cast

# Decimal places kept for every float. Hammer units are about an inch, so six
# places is far below anything a metric can resolve.
FLOAT_PLACES = 6
_ENCODER: Final = json.JSONEncoder(sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
# Compact C-accelerated encoder (CPython's `_json.make_encoder` only activates when `indent is None`).
_COMPACT_ENCODER: Final = json.JSONEncoder(
    sort_keys=True, indent=None, ensure_ascii=True, allow_nan=False, separators=(",", ":")
)


class SerializationError(TypeError):
    """The document holds a value that has no stable JSON form."""


class _FastNormError(Exception):
    """Internal signal to fall back to path-tracking `_normalize` for error reporting or non-builtin types."""


class _Streamed(list[object]):
    """A list for the JSON writer that holds one item at a time. It can be read once."""

    def __init__(self, items: Iterator[object]) -> None:
        super().__init__()
        self._first = list(islice(items, 1))
        self._rest = items

    def __len__(self) -> int:
        """Only whether there is an item: the writer asks no more."""
        return len(self._first)

    def __iter__(self) -> Iterator[object]:
        first, self._first = self._first, []
        return chain(first, self._rest)


def _normalize_fast_seq(value: list[object] | tuple[object, ...]) -> list[object]:
    out: list[object] = []
    append = out.append
    for item in value:
        it = type(item)
        if it is int or it is str or it is bool or item is None:
            append(item)
        elif it is float:
            fi = cast(float, item)
            if not math.isfinite(fi):
                raise _FastNormError
            rounded = round(fi, FLOAT_PLACES)
            append(0.0 if rounded == 0 else rounded)
        else:
            append(_normalize_fast(item))
    return out


def _normalize_fast_dict(value: dict[object, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, item in value.items():
        if type(key) is not str:
            raise _FastNormError
        it = type(item)
        if it is int or it is str or it is bool or item is None:
            out[key] = item
        elif it is float:
            fi = cast(float, item)
            if not math.isfinite(fi):
                raise _FastNormError
            rounded = round(fi, FLOAT_PLACES)
            out[key] = 0.0 if rounded == 0 else rounded
        else:
            out[key] = _normalize_fast(item)
    return out


def _normalize_fast(value: object) -> object:
    """Fast-path normalizer for plain Python containers/primitives without per-element path string allocations."""
    t = type(value)
    if t is int or t is str or t is bool or value is None:
        return value
    if t is float:
        f = cast(float, value)
        if not math.isfinite(f):
            raise _FastNormError
        rounded = round(f, FLOAT_PLACES)
        return 0.0 if rounded == 0 else rounded
    if t is list or t is tuple:
        return _normalize_fast_seq(cast(list[object] | tuple[object, ...], value))
    if t is dict:
        return _normalize_fast_dict(cast(dict[object, object], value))
    raise _FastNormError


def _normalize(value: object, where: str) -> object:
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError(f"{where}: {value} has no JSON form")
        rounded = round(value, FLOAT_PLACES)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, Mapping):
        normalized = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise SerializationError(f"{where}: key {key!r} is not a string")
            normalized[key] = _normalize(item, f"{where}.{key}")
        return normalized
    if isinstance(value, list | tuple):
        return [_normalize(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Iterator):
        return _Streamed(_normalize(item, f"{where}[{index}]") for index, item in enumerate(value))
    raise SerializationError(f"{where}: {type(value).__name__} has no stable JSON form (use a sorted list for sets)")


def _normalize_document(document: Mapping[str, object]) -> object:
    try:
        return _normalize_fast(document)
    except _FastNormError:
        return _normalize(document, "$")


def dumps(document: Mapping[str, object]) -> bytes:
    """The document as deterministic JSON bytes (UTF-8, ending in a newline)."""
    text = _ENCODER.encode(_normalize_document(document))
    return (text + "\n").encode("utf-8")


def dumps_compact(document: Mapping[str, object]) -> bytes:
    """The document as deterministic compact JSON bytes (UTF-8, ending in a newline), using CPython's C encoder."""
    text = _COMPACT_ENCODER.encode(_normalize_document(document))
    return (text + "\n").encode("utf-8")


def dump(document: Mapping[str, object], file: IO[bytes]) -> None:
    """Write the bytes of `dumps` to `file` piece by piece. An iterator in the document is written as a list and read
    while the file is written, so a document that is larger than the memory can be written."""
    text = io.TextIOWrapper(file, encoding="utf-8", newline="\n")
    try:
        text.writelines(_ENCODER.iterencode(_normalize(document, "$")))
        text.write("\n")
    finally:
        text.detach()
