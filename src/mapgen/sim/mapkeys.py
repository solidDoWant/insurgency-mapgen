"""Keys of a map's text file (`maps/<map>.txt`) that set a rule for the round, as data of the map.

`nightlighting`: whether the game's own bots read the light of the nav when they look at an enemy
(`CMapDatabase::LoadMapDatabase` and `CINSNextBotManager::OnMapLoaded`, static read; `mapgen.sim.silhouettes`). A map
without the key has 0.

`KeyedMap` is a class of its own and not a field of `SimMap`: a change to `mapgen.sim.map` makes every export stale.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from srctools import Keyvalues

from mapgen.sim.map import SimMap

if TYPE_CHECKING:
    from mapgen.sim.spawnpoints import HurtVolume

SUFFIX: Final = ".simkeys.json"
_NIGHT: Final = "nightlighting"


@dataclass(frozen=True, eq=False)
class KeyedMap(SimMap):
    """A map with the keys of its text file and with what else is read beside an export."""

    night_lighting: bool = False
    # The triggers that hurt (`mapgen.sim.hurt`), from the file of the spawn points beside an export.
    hurts: tuple[HurtVolume, ...] = ()


def night_lighting(sim_map: SimMap) -> bool:
    """Whether the map turns night lighting on. A map built without its keys does not."""
    return isinstance(sim_map, KeyedMap) and sim_map.night_lighting


def script_night_lighting(script: Path) -> bool:
    """The key `nightlighting` of a map's text file: a key of the file's outer block, in any case, 0 without it."""
    if not script.is_file():
        return False
    blocks = Keyvalues.parse(script.read_text(encoding="utf-8", errors="replace"), filename=script.name)
    values = [child.value for block in blocks if block.has_children() for child in block if child.name == _NIGHT]
    return bool(values) and _number(values[0]) != 0


def _number(text: str) -> int:
    """The number a key holds, read as the game reads it: 0 for a text that is none."""
    try:
        return int(float(text))
    except ValueError:
        return 0


def with_night_lighting(sim_map: SimMap, night: bool) -> KeyedMap:
    """`sim_map` with the key set to `night`. All else that it holds stays."""
    return replace(_keyed(sim_map), night_lighting=night)


def with_hurts(sim_map: SimMap, hurts: tuple[HurtVolume, ...]) -> KeyedMap:
    """`sim_map` with the triggers `hurts`. All else that it holds stays."""
    return replace(_keyed(sim_map), hurts=hurts)


def hurts_of(sim_map: SimMap) -> tuple[HurtVolume, ...]:
    """The triggers of `sim_map` that hurt."""
    return sim_map.hurts if isinstance(sim_map, KeyedMap) else ()


def _keyed(sim_map: SimMap) -> KeyedMap:
    # A map of this class keeps its class: an exported one holds the way to its mesh.
    if isinstance(sim_map, KeyedMap):
        return sim_map
    return KeyedMap(**{f.name: getattr(sim_map, f.name) for f in fields(SimMap) if f.init})


def write_keys(sim_map: SimMap, path: Path) -> None:
    """Write the keys of an exported map."""
    path.write_text(json.dumps({_NIGHT: int(night_lighting(sim_map))}) + "\n", encoding="utf-8")


def read_night_lighting(path: Path) -> bool:
    """The key in the file of an exported map. An export from before the file has none of the maps that set it."""
    return path.is_file() and bool(json.loads(path.read_text(encoding="utf-8"))[_NIGHT])


__all__ = [
    "SUFFIX",
    "KeyedMap",
    "hurts_of",
    "night_lighting",
    "read_night_lighting",
    "script_night_lighting",
    "with_hurts",
    "with_night_lighting",
    "write_keys",
]
