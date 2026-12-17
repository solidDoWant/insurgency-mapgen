"""The turn limit of a player in each state, read from the stock theater values.

The theater gives no turn rate in degrees per second. Its ``turning`` block holds fractions that scale a
turn rate the theater does not name, and a prone yaw range. So the rate is an assumption: `BASE_TURN_RATE`
is a conservative cap for yaw and for pitch. It needs an engine measurement before anyone trusts it.

`turn_limit` gives the limit of one state: the cap times the theater fraction of that state. A state with no
fraction in the theater (standing, crouching, prone and still) gets fraction 1, so it gets the cap itself.
The prone yaw range (``prone_yaw_limit_amount``, ``prone_yaw_limit_approach`` and ``frac_turn_prone_limit``)
is exposed raw by `prone_limit`. What the engine does with these three numbers is not known, and the
simulator does not apply them here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from mapgen.sim import settings, theater_values

# Degrees per second, yaw and pitch. A placeholder, not a measurement: the game has no fixed base turn cap for a
# player's mouse. It is the base only while `MAPGEN_HUMAN_LIMITS` leaves the turn part off.
BASE_TURN_RATE: Final = 180.0
# The base with `MAPGEN_HUMAN_LIMITS=turn` (or `all`): the 99th percentile of the faster view axis of people
# (`settings.MEASURED_TURN_RATE`, from human traces). The theater fractions below are game values and scale it.
ACTIVE_BASE_TURN_RATE: Final = settings.MEASURED_TURN_RATE if settings.HUMAN_TURN else BASE_TURN_RATE

# The state of a player and the theater key whose fraction scales the cap. ``None``: the theater has no
# fraction for the state.
STATE_FRACTION_KEYS: Final[dict[str, str | None]] = {
    "stand": None,
    "crouch": None,
    "prone": None,
    "sprint": "turning/frac_turn_sprint",
    "lean": "turning/frac_turn_lean",
    "crawl": "turning/frac_turn_crawl",
}


@dataclass(frozen=True)
class TurnLimit:
    """A turn limit in degrees per second."""

    yaw: float
    pitch: float


@dataclass(frozen=True)
class ProneLimit:
    """The raw prone turning numbers of the theater (``None``: the theater does not set the key)."""

    yaw_amount: float | None
    yaw_approach: float | None
    fraction: float | None


def _value(values: dict[str, object], key: str) -> float | None:
    try:
        got = theater_values.stock_value(values, "player", "player_settings", key)
    except KeyError:
        return None
    if isinstance(got, bool) or not isinstance(got, int | float):
        return None
    return float(got)


def turn_limit(state: str, values: dict[str, object] | None = None, base: float | None = None) -> TurnLimit:
    """The turn limit of ``state`` (a key of `STATE_FRACTION_KEYS`): the cap times the theater fraction.

    ``values`` is a theater values document; it defaults to the committed one. When the theater does not set
    the fraction of a state, the fraction is 1 (the cap). ``base`` is the cap in degrees per second; it defaults
    to `ACTIVE_BASE_TURN_RATE`.
    """
    cap = ACTIVE_BASE_TURN_RATE if base is None else base
    if state not in STATE_FRACTION_KEYS:
        raise ValueError(f"unknown state {state!r}; expected one of {sorted(STATE_FRACTION_KEYS)}")
    doc = theater_values.load() if values is None else values
    key = STATE_FRACTION_KEYS[state]
    fraction = 1.0 if key is None else _value(doc, key)
    if fraction is None:
        fraction = 1.0
    return TurnLimit(cap * fraction, cap * fraction)


def prone_limit(values: dict[str, object] | None = None) -> ProneLimit:
    """The prone yaw range numbers as the theater holds them."""
    doc = theater_values.load() if values is None else values
    return ProneLimit(
        _value(doc, "turning/prone_yaw_limit_amount"),
        _value(doc, "turning/prone_yaw_limit_approach"),
        _value(doc, "turning/frac_turn_prone_limit"),
    )


__all__ = [
    "ACTIVE_BASE_TURN_RATE",
    "BASE_TURN_RATE",
    "STATE_FRACTION_KEYS",
    "ProneLimit",
    "TurnLimit",
    "prone_limit",
    "turn_limit",
]
