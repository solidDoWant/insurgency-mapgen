"""The one serializer every analyzer document goes through.

Byte-identical output for the same inputs: keys sorted, floats rounded to a
fixed number of decimal places (and -0.0 written as 0.0), two-space indent,
ASCII only, one trailing newline. Values whose order or text is not stable
(sets, NaN, infinity, non-string keys) are refused instead of written.
"""

import json
import math
from collections.abc import Mapping

# Decimal places kept for every float. Hammer units are about an inch, so six
# places is far below anything a metric can resolve.
FLOAT_PLACES = 6


class SerializationError(TypeError):
    """The document holds a value that has no stable JSON form."""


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
    raise SerializationError(f"{where}: {type(value).__name__} has no stable JSON form (use a sorted list for sets)")


def dumps(document: Mapping[str, object]) -> bytes:
    """The document as deterministic JSON bytes (UTF-8, ending in a newline)."""
    text = json.dumps(_normalize(document, "$"), sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
    return (text + "\n").encode("utf-8")
