"""The damage factor of the armour an agent wears, read from the stat table of the server's theater.

Each armour item of the theater's gear section lists a damage factor for each hit group
(`damagehitgroups/hitgroup_*`); a hit group the item does not list is left as it is (factor 1). The
engagement model has no hit groups, so the factor of an item is the mean of the factors of the seven hit
groups, taken as equally likely. An agent with no armour has factor 1. The values are those of the stat
table (`mapgen.sim.guns.stat_table`), which the drawn kits read too.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from mapgen.sim import guns

HIT_GROUPS: Final = ("head", "chest", "stomach", "leftarm", "rightarm", "leftleg", "rightleg")


def group_factor(name: str, group: str, table: Mapping[str, Any] | None = None) -> float:
    """The damage factor of armour item `name` for one hit group (1.0 for ``none``, or a group or item that the
    stat table `table` has no values for)."""
    table = guns.stat_table() if table is None else table
    return float(table["gear"].get(name, {}).get(f"damagehitgroups/hitgroup_{group}", 1.0))


def armour_factor(name: str, table: Mapping[str, Any] | None = None) -> float:
    """The mean damage factor of armour item `name` over the hit groups (1.0 for ``none``, or an item that
    the stat table has no values for)."""
    return sum(group_factor(name, group, table) for group in HIT_GROUPS) / len(HIT_GROUPS)
