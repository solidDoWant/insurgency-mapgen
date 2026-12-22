"""The round-rules lines of a measurement run: capture, respawn and counterattack in checkpoint.

The plugin (``mapgen_round_rules.inc``) places puppets of both teams on the two-point map ``fixture_checkpoint`` and
plays each of ``CASES`` in every round of tries. It logs (``docs/dev/puppet-protocol.md``, "Round rules lines"):

- ``mapgen_puppet round_setting name=N value=V``: a rule cvar with the value the tries play with.
- ``mapgen_puppet round_state case=C round=R t=T since=S lazy=P counter=F health=H ...``: the state each 0.1 s. ``T``
  counts from the start of the try and ``S`` from the capture, -1 before it.
- ``mapgen_puppet round_event case=C round=R t=T since=S name=E ...``: a spawn, a death, the capture or a round end.

``read_round_rules`` gives one row per case, with a list of one value per try for each of ``METRICS``. Times are in game
seconds, and a value is null where the thing did not happen:

- ``captured``: the time of the capture, and ``full``: the first time the progress is full, before it.
- ``progress``: the highest progress before the capture, and ``emptied``: the seconds from the last time it was at its
  highest to 0.
- ``spawns_before``, ``spawns_at`` and ``wave``: the spawns before the capture, those in its tick, and the time from the
  capture to the first later spawn.
- ``health_before`` and ``health_after``: the health of the first attacker around the capture.
- ``counterattack``: the time from the capture to the end of the counterattack.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

CASES = (
    "solo", "six", "contested", "balanced", "fall_defender", "fall_outnumbered", "respawn", "heal", "counter_held",
    "counter_killed",
)  # fmt: skip
METRICS = (
    "captured", "full", "progress", "emptied", "spawns_before", "spawns_at", "wave", "health_before", "health_after",
    "counterattack",
)  # fmt: skip
SCHEMA_VERSION = 1
FULL = 0.99
_LINE = re.compile(r"mapgen_puppet round_(state|event|setting) (.+)$")
_NUMBERS = {"state": ("t", "since", "lazy", "counter", "health"), "event": ("t", "since")}


class RoundRulesError(ValueError):
    """A round-rules line that does not read."""


def _fields(kind: str, text: str) -> dict[str, str]:
    fields = dict(part.partition("=")[::2] for part in text.split())
    needed = ("name", "value") if kind == "setting" else ("case", "round", *_NUMBERS[kind])
    if missing := [name for name in needed if not fields.get(name)]:
        raise RoundRulesError(f"a round_{kind} line without {', '.join(missing)}")
    return fields


def _numbers(kind: str, fields: Mapping[str, str]) -> dict[str, float]:
    try:
        return {name: float(fields[name]) for name in _NUMBERS[kind]}
    except ValueError as exc:
        raise RoundRulesError(f"a round_{kind} line with a bad number: {exc}") from exc


def _try(states: Sequence[Mapping[str, float]], events: Sequence[tuple[str, Mapping[str, float]]]) -> dict[str, object]:
    """The metrics of one try."""
    out: dict[str, object] = dict.fromkeys(METRICS)
    out["captured"] = next((at["t"] for name, at in events if name == "captured"), None)
    # The state of the tick of the capture can still be the one before it, so the capture's own time decides.
    before = [s for s in states if s["since"] < 0]
    after = [s for s in states if s["since"] >= 0]
    if before:
        most = max(s["lazy"] for s in before)
        out["progress"] = round(most, 3)
        out["full"] = next((s["t"] for s in before if s["lazy"] >= FULL), None)
        top = max(s["t"] for s in before if s["lazy"] == most)
        empty = next((s["t"] for s in before if s["t"] > top and s["lazy"] <= 0), None)
        out["emptied"] = None if empty is None or most <= 0 else round(empty - top, 3)
    spawns = [at["since"] for name, at in events if name == "spawn"]
    out["spawns_before"] = sum(since < 0 for since in spawns)
    if out["captured"] is not None:
        out["spawns_at"] = sum(since == 0 for since in spawns)
        out["wave"] = next((since for since in spawns if since > 0), None)
        out["health_before"] = before[-1]["health"] if before else None
        out["health_after"] = after[0]["health"] if after else None
        began = next((n for n, s in enumerate(after) if s["counter"]), None)
        if began is not None:
            out["counterattack"] = next((s["since"] for s in after[began:] if not s["counter"]), None)
    return out


def read_round_rules(lines: Iterable[str]) -> dict[str, Any]:
    """The document of the round-rules lines among ``lines``: the settings and one row per case that was played."""
    settings: dict[str, str] = {}
    states: dict[tuple[str, str], list[dict[str, float]]] = {}
    events: dict[tuple[str, str], list[tuple[str, dict[str, float]]]] = {}
    for line in lines:
        match = _LINE.search(line.rstrip("\n"))
        if match is None:
            continue
        kind, fields = match[1], _fields(match[1], match[2])
        if kind == "setting":
            settings[fields["name"]] = fields["value"]
            continue
        if fields["case"] not in CASES:
            raise RoundRulesError(f"unknown case {fields['case']!r}")
        key = (fields["case"], fields["round"])
        if kind == "state":
            states.setdefault(key, []).append(_numbers(kind, fields))
        else:
            events.setdefault(key, []).append((fields.get("name", ""), _numbers(kind, fields)))
    rows = []
    for case in CASES:
        tries = [_try(states[key], events.get(key, [])) for key in states if key[0] == case]
        if tries:
            rows.append({"case": case, "tries": len(tries)} | {name: [row[name] for row in tries] for name in METRICS})
    return {
        "schema_version": SCHEMA_VERSION,
        "settings": dict(sorted(settings.items())),
        "cases": rows,
    }


def missing_cases(document: Mapping[str, Any]) -> list[str]:
    """The cases of ``CASES`` that the document has no row for."""
    played = {row["case"] for row in document["cases"]}
    return [case for case in CASES if case not in played]


def to_json(document: Mapping[str, object]) -> str:
    """The text of ``round_rules.json``."""
    return json.dumps(document, indent=2) + "\n"
