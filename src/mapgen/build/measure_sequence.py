"""The ``mapgen_puppet measure magazine_sequence`` lines of an engine measurement run.

The magazine run (``mapgen.build.engine_check.MagazineSequence``) gives the puppet one weapon, installs one
upgrade (or none), fills its carried magazines and plays a fixed pattern of shots and reloads
(``docs/dev/puppet-protocol.md``, "Measurement lines"). After each reload the plugin writes one line: the
weapon, the upgrade (``none`` without one), the reload's number in the pattern (from 1), the rounds fired
since the previous reload, ``m_iClip1`` at the press and at the end, the chambered round at the end
(``m_bChamberedRound``: 1 or 0, -1 when the weapon has no such prop), the seconds from the press to the end
of the reload, and the rounds of every magazine the puppet carries (its ``CINSWeaponMagazines`` list, in list
order, ``none`` for no magazine) before the press and at the end. A weapon whose ammo uses no magazines
(a revolver: the game keeps its rounds in the reserve) writes ``no_magazines`` for both lists, which read as
null.

``rows`` gives one row per played pattern: the weapon, the upgrade and the reloads in the order the pattern
played them. A line with reload 1 starts a pattern; a later reload must follow the reload before it of the
same weapon and upgrade, so a pattern cut short keeps the reloads it played. The rows are sorted by weapon
and upgrade, with patterns of the same weapon and upgrade in log order, so the same lines give the same bytes.

The reader works on already parsed ``key=value`` fields; ``mapgen.build.measure`` parses the lines and calls it
for the ``magazine_sequence`` kind.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

KIND = "magazine_sequence"
FIELDS = frozenset(
    {
        "map",
        "uid",
        "weapon",
        "upgrade",
        "reload",
        "fired",
        "clip_before",
        "clip_after",
        "chambered",
        "seconds",
        "before",
        "after",
    }
)
# The plugin's limits: entries of a pattern, magazines in one list and rounds in one magazine.
MAX_RELOADS = 16
MAX_MAGAZINES = 8
MAX_ROUNDS = 1000
MAX_SECONDS = 600.0


class SequenceError(ValueError):
    """A magazine_sequence line that is not valid."""


def _int(fields: Mapping[str, str], key: str, low: int, high: int) -> int:
    text = fields[key]
    if not text.lstrip("-").isdigit() or len(text) > 6 or not low <= int(text) <= high:
        raise SequenceError(f"{key} must be a whole number from {low} to {high}: {text!r}")
    return int(text)


def _magazines(fields: Mapping[str, str], key: str) -> list[int] | None:
    """The round counts of a magazine list such as ``30_17_30``; ``none`` is the empty list and
    ``no_magazines`` (a weapon whose ammo uses no magazines) is null."""
    text = fields[key]
    if text == "no_magazines":
        return None
    if text == "none":
        return []
    parts = text.split("_")
    if len(parts) > MAX_MAGAZINES or not all(part.isdigit() and len(part) <= 4 for part in parts):
        raise SequenceError(f"{key} is not a list of at most {MAX_MAGAZINES} round counts: {text!r}")
    rounds = [int(part) for part in parts]
    if max(rounds) > MAX_ROUNDS:
        raise SequenceError(f"{key} has a magazine of more than {MAX_ROUNDS} rounds: {text!r}")
    return rounds


def _seconds(fields: Mapping[str, str]) -> float:
    try:
        value = float(fields["seconds"])
    except ValueError as exc:
        raise SequenceError(f"seconds is not a number: {fields['seconds']!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= MAX_SECONDS:
        raise SequenceError(f"seconds must be from 0 to {MAX_SECONDS:g}: {fields['seconds']!r}")
    return value


@dataclass
class _Pattern:
    weapon: str
    upgrade: str | None
    reloads: list[dict[str, object]] = field(default_factory=list)


@dataclass
class Sequences:
    """The magazine_sequence lines read so far, as played patterns."""

    patterns: list[_Pattern] = field(default_factory=list)

    def add(self, fields: Mapping[str, str]) -> None:
        """Note one line; ``weapon`` and ``upgrade`` are names the caller checked."""
        weapon = fields["weapon"]
        upgrade = None if fields["upgrade"] == "none" else fields["upgrade"]
        number = _int(fields, "reload", 1, MAX_RELOADS)
        reload: dict[str, object] = {
            "reload": number,
            "fired": _int(fields, "fired", 0, MAX_ROUNDS),
            "clip_before": _int(fields, "clip_before", 0, MAX_ROUNDS),
            "clip_after": _int(fields, "clip_after", 0, MAX_ROUNDS),
            "chambered": {1: "yes", 0: "no", -1: None}[_int(fields, "chambered", -1, 1)],
            "seconds": _seconds(fields),
            "magazines_before": _magazines(fields, "before"),
            "magazines_after": _magazines(fields, "after"),
        }
        if number == 1:
            self.patterns.append(_Pattern(weapon, upgrade))
        else:
            last = self.patterns[-1] if self.patterns else None
            if last is None or (last.weapon, last.upgrade) != (weapon, upgrade) or len(last.reloads) != number - 1:
                raise SequenceError(
                    f"reload {number} of {weapon} with upgrade {fields['upgrade']} does not follow reload {number - 1}"
                )
        self.patterns[-1].reloads.append(reload)

    def rows(self) -> list[dict[str, object]]:
        """One row per played pattern, sorted by weapon and upgrade (no upgrade first)."""
        ordered = sorted(self.patterns, key=lambda p: (p.weapon, p.upgrade is not None, p.upgrade or ""))
        return [{"weapon": p.weapon, "upgrade": p.upgrade, "reloads": p.reloads} for p in ordered]
