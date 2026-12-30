"""The floor an objective takes away: nav areas over a breakable brush that an objective breaks.

A map can break a `func_breakable` when a stage's objective falls, for example a dock that a cache's
`OnDestroyed` output breaks. The shipped nav still holds the areas on that brush, so a route over them
leads into the gap. An area is on the brush when a point from 1 to `STAND_DEPTH` units under its centre, in
steps of 1 unit, lies inside one of the brush's brushes: a dock's deck can be 4 units thick. From the stage
after the objective's, those areas are gone.

The entity links are read from srctools' entity outputs: any output of an objective's entity (the cache,
the control point or the capture zone, by targetname) whose input is `Break` and whose target names a
`func_breakable`. A target that ends in `*` names every entity whose targetname starts with the rest, as
the game reads it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from srctools.bsp import BSP
from srctools.math import Matrix, Vec
from srctools.vmf import VMF, Entity

from mapgen.geometry.collision import BrushPlanes, brush_planes
from mapgen.model.bsp_file import open_bsp

# How far under an area's centre the brush must be for the area to stand on it (map units).
STAND_DEPTH: Final = 8.0
BREAKABLE_CLASS: Final = "func_breakable"
_BREAK_INPUT: Final = "break"


def _names(target: str, breakables: Mapping[str, Entity]) -> list[str]:
    wanted = target.strip().lower()
    if wanted.endswith("*"):
        return sorted(n for n in breakables if n.startswith(wanted[:-1]))
    return [wanted] if wanted in breakables else []


def broken_by(ents: VMF, objective_names: Iterable[str]) -> list[Entity]:
    """The `func_breakable` entities that an output of the named entities breaks, in entity order."""
    names = {n.strip().lower() for n in objective_names if n.strip()}
    breakables: dict[str, Entity] = {}
    for ent in ents.by_class[BREAKABLE_CLASS]:
        name = ent["targetname", ""].strip().lower()
        if name:
            breakables.setdefault(name, ent)
    hit: set[int] = set()
    for ent in ents.entities:
        if ent["targetname", ""].strip().lower() not in names:
            continue
        for output in ent.outputs:
            if output.input.strip().lower() != _BREAK_INPUT:
                continue
            for name in _names(output.target, breakables):
                hit.add(id(breakables[name]))
    return [ent for ent in ents.entities if id(ent) in hit]


def areas_on_brushes(
    areas: Sequence[tuple[int, tuple[float, float, float]]], brushes: Sequence[BrushPlanes]
) -> tuple[int, ...]:
    """The ids (sorted) of the areas, given as (id, centre), whose centre stands on one of the brushes."""
    if not areas or not brushes:
        return ()
    depths = np.arange(1.0, STAND_DEPTH + 1.0)
    centres = np.array([c for _, c in areas], dtype=np.float64)
    # Every area's centre, lowered by each depth: shape (areas, depths, 3).
    points = np.repeat(centres[:, None, :], len(depths), axis=1)
    points[:, :, 2] -= depths
    on = np.zeros(len(areas), dtype=np.bool_)
    for brush in brushes:
        on |= np.any(np.all(points @ brush.normals.T <= brush.dists, axis=2), axis=1)
    return tuple(sorted(areas[int(i)][0] for i in np.flatnonzero(on)))


def stage_broken_areas(
    stage_objective_names: Sequence[Iterable[str]],
    areas: Sequence[tuple[int, tuple[float, float, float]]],
    ents: VMF,
    brushes_of: Callable[[Entity], Sequence[BrushPlanes]],
) -> tuple[tuple[int, ...], ...]:
    """For each stage, the areas gone in it: those on a brush that an earlier stage's objective broke."""
    out: list[tuple[int, ...]] = []
    gone: set[int] = set()
    for names in stage_objective_names:
        out.append(tuple(sorted(gone)))
        brushes = [b for ent in broken_by(ents, names) for b in brushes_of(ent)]
        gone.update(areas_on_brushes(areas, brushes))
    return tuple(out)


def bsp_brush_reader(
    bsp_path: Path, *, bsp: BSP | None = None
) -> tuple[VMF, Callable[[Entity], Sequence[BrushPlanes]]]:
    """The BSP's entities and a function giving a brush entity's brushes, placed in the world."""
    bsp = open_bsp(bsp_path) if bsp is None else bsp

    def brushes_of(ent: Entity) -> Sequence[BrushPlanes]:
        model = bsp.bmodels.get(ent)
        if model is None:
            return []
        angles = Matrix.from_angstr(ent["angles", "0 0 0"])
        origin = Vec.from_str(ent["origin", "0 0 0"])
        seen: set[int] = set()
        found: list[BrushPlanes] = []
        for leaf in model.node.iter_leafs():
            for brush in leaf.brushes:
                if id(brush) in seen:
                    continue
                seen.add(id(brush))
                planes = brush_planes(brush, angles, origin)
                if planes is not None:
                    found.append(planes)
        return found

    return bsp.ents, brushes_of
