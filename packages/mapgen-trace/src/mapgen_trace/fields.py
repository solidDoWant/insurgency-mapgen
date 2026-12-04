"""Field checks shared by every version of the human trace reader.

A trace comes from a game server, so it is untrusted: every check bounds a
count or a value, and an error names the field's path but never repeats the
refused value (it could be a name or a SteamID).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Final

MAX_COORDINATE: Final = 65536.0
MAX_SECONDS: Final = 86_400.0
MAX_STRING: Final = 256
ID_PATTERN: Final = re.compile(r"[0-9a-f]{32}")

# Key names that would identify a person. A key is refused when its whole
# name, or one of its underscore-separated words, is in this set.
IDENTITY_WORDS: Final = frozenset(
    {
        "name",
        "names",
        "nick",
        "nickname",
        "username",
        "playername",
        "persona",
        "steam",
        "steamid",
        "steamid64",
        "steamid3",
        "accountid",
        "account",
        "userid",
        "uniqueid",
        "ip",
        "ipaddress",
        "addr",
        "address",
        "email",
    }
)
# Values that look like a SteamID (any of its three notations) or an IPv4 address.
IDENTITY_VALUE: Final = re.compile(
    r"STEAM_[0-5]:[01]:\d+|\[U:1:\d+\]|7656119\d{10}|(?<!\d)\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(?!\d)",
    re.IGNORECASE,
)


class TraceError(ValueError):
    """The trace is malformed, carries identifying data or has values out of range."""


class UnknownFieldError(TraceError):
    """The trace has an event type or a field this reader does not know yet (a newer writer, not a bad file)."""


def identity_key(key: str) -> bool:
    """Whether a key's name says it holds something that maps back to a person."""
    lowered = key.lower()
    words = [w for w in re.split(r"[^a-z0-9]+", lowered) if w]
    return re.sub(r"[^a-z0-9]", "", lowered) in IDENTITY_WORDS or any(w in IDENTITY_WORDS for w in words)


def refuse_identities(value: object, where: str, allowed: frozenset[str] = frozenset()) -> None:
    """Refuse an identity-like key or value anywhere under `value`; `allowed` lists exempt key paths."""
    stack: list[tuple[object, str]] = [(value, where)]
    while stack:
        item, at = stack.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                path = f"{at}.{key}" if at else str(key)
                if not isinstance(key, str):
                    raise TraceError(f"{at}: a key is not a string")
                if path not in allowed and identity_key(key):
                    raise TraceError(f"{at}: unknown field {key!r}: a trace holds no names, SteamIDs or IP addresses")
                if IDENTITY_VALUE.search(key):
                    raise TraceError(f"{at}: a key looks like a SteamID or an IP address")
                stack.append((child, path))
        elif isinstance(item, list):
            stack.extend((child, f"{at}[{i}]") for i, child in enumerate(item))
        elif isinstance(item, str) and IDENTITY_VALUE.search(item):
            raise TraceError(f"{at}: the value looks like a SteamID or an IP address")


def number(value: object, where: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise TraceError(f"{where}: not a number")
    if not low <= value <= high:
        raise TraceError(f"{where}: outside {low} to {high}")
    return float(value)


def integer(value: object, where: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TraceError(f"{where}: not an integer")
    if not low <= value <= high:
        raise TraceError(f"{where}: outside {low} to {high}")
    return value


def boolean(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise TraceError(f"{where}: not true or false")
    return value


def text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value or len(value) > MAX_STRING or not value.isprintable():
        raise TraceError(f"{where}: must be a printable string of 1 to {MAX_STRING} characters")
    return value


def keys(
    item: Mapping[str, object], required: frozenset[str], where: str, optional: frozenset[str] = frozenset()
) -> None:
    extra = sorted(set(item) - required - optional)
    if extra:
        if not identity_key(extra[0]):
            raise UnknownFieldError(f"{where}: unknown field {extra[0]!r}")
        raise TraceError(f"{where}: unknown field {extra[0]!r} (a trace holds no names or SteamIDs)")
    missing = sorted(required - set(item))
    if missing:
        raise TraceError(f"{where}: missing field {missing[0]!r}")


def identifier(value: object, where: str) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise TraceError(f"{where}: must be a random lowercase hex id of 32 digits")
    return value


def obj(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise TraceError(f"{where}: not an object")
    return value


def items(value: object, where: str, limit: int) -> Sequence[object]:
    if not isinstance(value, list):
        raise TraceError(f"{where}: not a list")
    if len(value) > limit:
        raise TraceError(f"{where}: more than {limit} entries")
    return value


def point(value: object, where: str) -> tuple[float, float, float]:
    row = items(value, where, 3)
    if len(row) != 3:
        raise TraceError(f"{where}: needs x, y and z")
    x, y, z = (number(v, f"{where}[{i}]", -MAX_COORDINATE, MAX_COORDINATE) for i, v in enumerate(row))
    return x, y, z


def direction(value: object, where: str) -> tuple[float, float]:
    row = items(value, where, 2)
    if len(row) != 2:
        raise TraceError(f"{where}: needs yaw and pitch")
    return number(row[0], where + "[0]", -180.0, 180.0), number(row[1], where + "[1]", -90.0, 90.0)
