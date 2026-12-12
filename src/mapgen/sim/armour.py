"""The damage factor of the armour an agent wears, read from the theater values.

Each armour item of the theater's gear section lists a damage factor for each hit group
(`damagehitgroups/hitgroup_*`); a hit group the item does not list is left as it is (factor 1). The
engagement model has no hit groups, so the factor of an item is the mean of the factors of the seven hit
groups, taken as equally likely. An agent with no armour has factor 1. The values are the stock theater's
(`mapgen.sim.theater_values`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from mapgen.sim import theater_values

HIT_GROUPS: Final = ("head", "chest", "stomach", "leftarm", "rightarm", "leftleg", "rightleg")


def group_factor(name: str, group: str, values: Mapping[str, object] | None = None) -> float:
    """The damage factor of armour item `name` for one hit group (1.0 for ``none``, or a group or item that the
    theater has no values for)."""
    if name == "none":
        return 1.0
    values = theater_values.load() if values is None else values
    try:
        value = theater_values.stock_value(values, "player_gear", name, f"damagehitgroups/hitgroup_{group}")
    except KeyError:
        return 1.0
    return 1.0 if value is None else float(value)  # type: ignore[arg-type]


def armour_factor(name: str, values: Mapping[str, object] | None = None) -> float:
    """The mean damage factor of armour item `name` over the hit groups (1.0 for ``none``, or an item that
    the theater has no values for)."""
    if name == "none":
        return 1.0
    values = theater_values.load() if values is None else values
    factors = []
    for group in HIT_GROUPS:
        try:
            value = theater_values.stock_value(values, "player_gear", name, f"damagehitgroups/hitgroup_{group}")
        except KeyError:
            return 1.0
        factors.append(1.0 if value is None else float(value))  # type: ignore[arg-type]
    return sum(factors) / len(factors)
