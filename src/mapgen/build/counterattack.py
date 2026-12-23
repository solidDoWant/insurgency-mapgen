"""The counterattack-start lines of a measurement run: how often a capture starts a counterattack in the game.

The plugin (``mapgen_counterattack.inc``) takes an objective with a set number of attackers alive, many times, and
logs one ``mapgen_puppet counter`` line for each try (``docs/dev/puppet-protocol.md``, "Counterattack lines").
``read_counterattacks`` counts, for each case, the captures and the counterattacks that they started. Only a try
that ended well and had no counterattack before the capture counts; ``failed`` counts the others.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

# The cases on the two-point map. On a map with a weapon cache, the plugin plays CACHE_CASES only.
CASES = ("alive1", "alive2", "alive6", "last6", "team1")
CACHE_CASES = ("cache6",)
SCHEMA_VERSION = 1
_LINE = re.compile(r"mapgen_puppet counter (case=.+)$")
_KEYS = ("team", "alive", "point", "type")


class CounterattackError(ValueError):
    """A counterattack line that does not read."""


def read_counterattacks(lines: Iterable[str]) -> dict[str, Any]:
    """The document of the counterattack lines among ``lines``: one row for each case and state that was played."""
    rows: dict[tuple[Any, ...], dict[str, Any]] = {}
    failed = 0
    for line in lines:
        match = _LINE.search(line.rstrip("\n"))
        if match is None:
            continue
        fields = dict(part.partition("=")[::2] for part in match[1].split())
        if fields.get("case") not in CASES + CACHE_CASES:
            raise CounterattackError(f"unknown case {fields.get('case')!r}")
        try:
            state = tuple(int(fields[name]) for name in _KEYS)
            before, counter = int(fields["before"]), int(fields["counter"])
        except (KeyError, ValueError) as exc:
            raise CounterattackError(f"a counter line with a bad field: {exc}") from exc
        if fields.get("status") != "ok" or before:
            failed += 1
            continue
        row = rows.setdefault(
            (fields["case"], *state),
            {"case": fields["case"], **dict(zip(_KEYS, state, strict=True)), "captures": 0, "counterattacks": 0},
        )
        row["captures"] += 1
        row["counterattacks"] += counter != 0
    return {"schema_version": SCHEMA_VERSION, "failed": failed, "cases": list(rows.values())}


def missing_cases(document: Mapping[str, Any]) -> list[str]:
    """The cases that the document has no capture of. A document with a cache case is of a map with a cache."""
    played = {row["case"] for row in document["cases"]}
    wanted = CACHE_CASES if played & set(CACHE_CASES) else CASES
    return [case for case in wanted if case not in played]


def to_json(document: Mapping[str, object]) -> str:
    """The text of ``counterattack.json``."""
    return json.dumps(document, indent=2) + "\n"
