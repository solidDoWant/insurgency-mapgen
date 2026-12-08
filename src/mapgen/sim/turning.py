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

from mapgen.sim import theater_values

# Degrees per second, yaw and pitch. An assumption, not a measurement.
BASE_TURN_RATE: Final = 180.0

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


def turn_limit(state: str, values: dict[str, object] | None = None) -> TurnLimit:
    """The turn limit of ``state`` (a key of `STATE_FRACTION_KEYS`): the cap times the theater fraction.

    ``values`` is a theater values document; it defaults to the committed one. When the theater does not set
    the fraction of a state, the fraction is 1 (the cap).
    """
    if state not in STATE_FRACTION_KEYS:
        raise ValueError(f"unknown state {state!r}; expected one of {sorted(STATE_FRACTION_KEYS)}")
    doc = theater_values.load() if values is None else values
    key = STATE_FRACTION_KEYS[state]
    fraction = 1.0 if key is None else _value(doc, key)
    if fraction is None:
        fraction = 1.0
    return TurnLimit(BASE_TURN_RATE * fraction, BASE_TURN_RATE * fraction)


def prone_limit(values: dict[str, object] | None = None) -> ProneLimit:
    """The prone yaw range numbers as the theater holds them."""
    doc = theater_values.load() if values is None else values
    return ProneLimit(
        _value(doc, "turning/prone_yaw_limit_amount"),
        _value(doc, "turning/prone_yaw_limit_approach"),
        _value(doc, "turning/frac_turn_prone_limit"),
    )


__all__ = ["BASE_TURN_RATE", "STATE_FRACTION_KEYS", "ProneLimit", "TurnLimit", "prone_limit", "turn_limit"]
