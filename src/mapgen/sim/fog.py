"""The fog of a map: its `env_fog_controller` entities and `fog_volume` brushes, read with srctools.

The values are the entity keys as the map file holds them (game units). Whether the simulator uses fog to cut
sight is a separate rule; this module only exports the facts. Map files are untrusted: a key that is not a finite
number is an error, never a silent default."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mapgen.model.bsp_file import open_bsp

# The defaults of the entity definition (FGD), used when the map does not set a key.
DEFAULT_START: Final = 500.0
DEFAULT_END: Final = 2000.0
DEFAULT_MAX_DENSITY: Final = 1.0
# More entities than any real map has; a file past it is refused rather than read in full.
MAX_FOG_ENTITIES: Final = 4096


class FogError(ValueError):
    """The fog entities of a map file are not usable."""


@dataclass(frozen=True)
class FogController:
    """One `env_fog_controller`: fog starts at `start`, is at `max_density` opacity from `end` on."""

    name: str
    start: float
    end: float
    max_density: float


@dataclass(frozen=True)
class FogVolume:
    """One `fog_volume` brush: where the controller named `fog_name` applies (an empty name means the master)."""

    fog_name: str
    mins: tuple[float, float, float]
    maxs: tuple[float, float, float]

    def contains(self, point: tuple[float, float, float]) -> bool:
        return all(lo <= p <= hi for lo, p, hi in zip(self.mins, point, self.maxs, strict=True))


def _number(value: str, key: str, classname: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise FogError(f"{classname}: {key} {value!r} is not a number") from error
    if not math.isfinite(number):
        raise FogError(f"{classname}: {key} {value!r} is not finite")
    return number


def read_fog(bsp_path: Path) -> tuple[tuple[FogController, ...], tuple[FogVolume, ...]]:
    """The fog controllers and fog volumes of the BSP, in entity order. A map without fog gives two empty tuples."""
    bsp = open_bsp(bsp_path)
    bsp.read()
    controllers: list[FogController] = []
    volumes: list[FogVolume] = []
    wanted = [e for e in bsp.ents.entities if e["classname"] in ("env_fog_controller", "fog_volume")]
    if len(wanted) > MAX_FOG_ENTITIES:
        raise FogError(f"{bsp_path.name}: {len(wanted)} fog entities")
    for ent in wanted:
        classname = ent["classname"]
        if classname == "env_fog_controller":
            controllers.append(
                FogController(
                    ent.get("targetname", ""),
                    _number(ent.get("fogstart", str(DEFAULT_START)), "fogstart", classname),
                    _number(ent.get("fogend", str(DEFAULT_END)), "fogend", classname),
                    _number(ent.get("fogmaxdensity", str(DEFAULT_MAX_DENSITY)), "fogmaxdensity", classname),
                )
            )
            continue
        bmodel = bsp.bmodels.get(ent)
        if bmodel is None:
            raise FogError(f"{bsp_path.name}: a fog_volume has no brush model")
        volumes.append(
            FogVolume(
                ent.get("fogname", ""),
                (bmodel.mins.x, bmodel.mins.y, bmodel.mins.z),
                (bmodel.maxes.x, bmodel.maxes.y, bmodel.maxes.z),
            )
        )
    return tuple(controllers), tuple(volumes)


def area_fog_volume(volumes: tuple[FogVolume, ...], center: tuple[float, float, float]) -> int | None:
    """The index of the first volume that holds `center`, or None."""
    for i, volume in enumerate(volumes):
        if volume.contains(center):
            return i
    return None
