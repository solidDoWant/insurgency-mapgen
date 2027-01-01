"""The genome of one side of the co-evolution (`mapgen.sim.evolve`) and its decoder.

A genome is a vector of the level-2 (`ScriptedParams`) and level-1 (`SkillParams`) parameters of one side, each
inside its bounds. This module is apart from the co-evolution so that the live brain and the build gateway, which
only read strategies, do not load the simulator that plays them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Final

import numpy as np
import numpy.typing as npt

from mapgen.sim.routes import ScriptedParams
from mapgen.sim.skill_params import BOUNDS as SKILL_BOUNDS
from mapgen.sim.skill_params import SkillParams

ATTACK: Final = 2
DEFEND: Final = 3
SIDES: Final = {ATTACK: "attackers", DEFEND: "defenders"}

# Level-2 parameters in a genome: name -> (lowest, highest). `group_size` is rounded when a genome is decoded.
ATTACK_LEVEL2: Final[dict[str, tuple[float, float]]] = {
    "spread": (0.0, 1.0),
    "aggression": (0.0, 1.0),
    "group_size": (1.0, 6.0),
    "spacing_seconds": (0.5, 6.0),
    "calm_seconds": (1.0, 10.0),
}
DEFEND_LEVEL2: Final[dict[str, tuple[float, float]]] = {
    "hold_radius": (200.0, 1000.0),
    "rotate_seconds": (5.0, 60.0),
}
LEVEL2: Final = {ATTACK: ATTACK_LEVEL2, DEFEND: DEFEND_LEVEL2}

Vector = npt.NDArray[np.float64]
Genes = Sequence[float] | Vector


class EvolveError(ValueError):
    """The settings or the maps cannot be evolved on."""


def names(side: int) -> tuple[str, ...]:
    """The parameters of a side's genome, in vector order: level 2, then level 1."""
    return (*LEVEL2[side], *(f.name for f in fields(SkillParams)))


def bounds(side: int) -> list[tuple[float, float]]:
    return [{**LEVEL2[side], **SKILL_BOUNDS}[n] for n in names(side)]


def default_vector(side: int) -> Vector:
    defaults = {**vars(ScriptedParams()), **vars(SkillParams())}
    return np.array([defaults[n] for n in names(side)], dtype=np.float64)


def genome_vector(side: int, genome: Mapping[str, float]) -> Vector:
    """The vector of a genome given by parameter name; every name must be present and inside its bounds."""
    expected = names(side)
    if set(genome) != set(expected):
        raise EvolveError(f"a {SIDES[side]} genome has exactly the parameters {', '.join(expected)}")
    vector = np.array([genome[n] for n in expected], dtype=np.float64)
    if not np.all(np.isfinite(vector)):
        raise EvolveError("a genome parameter is not a finite number")
    for n, value, (low, high) in zip(expected, vector, bounds(side), strict=True):
        if not low <= value <= high:
            raise EvolveError(f"{n} is {value}, outside {low} to {high}")
    return vector


def clip(side: int, vector: Genes) -> Vector:
    lows, highs = zip(*bounds(side), strict=True)
    clipped: Vector = np.clip(np.asarray(vector, dtype=np.float64), lows, highs)
    return clipped


def decode(side: int, vector: Genes) -> tuple[ScriptedParams, SkillParams]:
    """The commander and skill parameters of a genome, cut to the bounds."""
    values = dict(zip(names(side), (float(v) for v in clip(side, vector)), strict=True))
    skill_values = {f.name: values[f.name] for f in fields(SkillParams)}
    level2 = {n: values[n] for n in LEVEL2[side]}
    if "group_size" in level2:
        level2["group_size"] = round(level2["group_size"])
    return ScriptedParams(**level2), SkillParams(**skill_values).clamped()  # ty: ignore[invalid-argument-type]
