"""Nav areas over a breakable that an objective breaks are gone from the stages after it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from srctools.vmf import VMF, Entity, Output

from mapgen.geometry.collision import BrushPlanes
from mapgen.model.objectives import Objective, ObjectiveGraph, Stage
from mapgen.sim.breaks import STAND_DEPTH, broken_by
from mapgen.sim.map import SimArea, SimMap, read_sim_map, with_broken_areas, write_sim_map
from tests.sim.test_scripted import ATTACK, two_route_map

DOCK_TOP = 0.0


def _box(mins: tuple[float, float, float], maxs: tuple[float, float, float]) -> BrushPlanes:
    normals = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)], dtype=np.float64)
    dists = np.array([maxs[0], -mins[0], maxs[1], -mins[1], maxs[2], -mins[2]], dtype=np.float64)
    return BrushPlanes(normals, dists, np.ones(6, dtype=np.bool_))


def _cache_map() -> tuple[VMF, dict[str, Entity]]:
    """A cache whose destruction breaks a dock; a second breakable no objective names."""
    vmf = VMF()
    dock = vmf.create_ent("func_breakable", targetname="Dock")
    other = vmf.create_ent("func_breakable", targetname="Crate")
    cache = vmf.create_ent("obj_weapon_cache", targetname="Cache_B")
    cache.add_out(Output("OnDestroyed", "Dock", "Break"))
    cache.add_out(Output("OnDestroyed", "Crate", "Kill"))
    return vmf, {"dock": dock, "crate": other, "cache": cache}


def _objective(name: str) -> Objective:
    return Objective(name, "cache", (450.0, 100.0, 0.0), "bsp", None, (), (8,))


def test_an_objective_breaks_only_the_breakables_its_outputs_send_break_to() -> None:
    vmf, ents = _cache_map()

    assert broken_by(vmf, ["cache_b"]) == [ents["dock"]]
    assert broken_by(vmf, ["Cache_A"]) == []


def test_a_target_ending_in_a_star_breaks_every_breakable_whose_name_starts_with_the_rest() -> None:
    vmf, ents = _cache_map()
    ents["cache"].add_out(Output("OnDestroyed", "Cr*", "Break"))

    assert broken_by(vmf, ["Cache_B"]) == [ents["dock"], ents["crate"]]


def _point_area(i: int, centre: tuple[float, float, float]) -> SimArea:
    return SimArea(i, centre, 0, (centre, centre, centre, centre), None)


def _two_stage_map(extra: tuple[SimArea, ...] = ()) -> tuple[ObjectiveGraph, SimMap]:
    sim = two_route_map()
    first = sim.stages[0]
    sim = replace(
        sim,
        areas=tuple(sorted(sim.areas + extra, key=lambda a: a.id)),
        stages=(first, replace(first, index=1)),
    )
    stages = tuple(Stage(i, _objective(n), None, None, ()) for i, n in enumerate(("Cache_B", "Cache_C")))
    return ObjectiveGraph("dock", ATTACK, stages, ()), sim


def test_the_areas_on_a_brush_the_objective_breaks_are_gone_only_in_the_stages_after_it() -> None:
    above = _point_area(20, (150.0, 50.0, DOCK_TOP + STAND_DEPTH + 1.0))
    under = _point_area(21, (150.0, 50.0, -200.0))
    graph, sim = _two_stage_map((above, under))
    vmf, ents = _cache_map()
    # The dock's top is at the floor of the lower lane's area 5 (x 100 to 200, y 0 to 100, z 0).
    dock = _box((100.0, 0.0, -100.0), (200.0, 100.0, DOCK_TOP))
    # A deck 4 units thick under area 7: its bottom is deeper than the stand depth.
    plank = _box((300.0, 0.0, DOCK_TOP - 4.0), (400.0, 100.0, DOCK_TOP))
    crate = _box((200.0, 0.0, -100.0), (300.0, 100.0, DOCK_TOP))

    def brushes_of(ent: Entity) -> list[BrushPlanes]:
        return {id(ents["dock"]): [dock, plank], id(ents["crate"]): [crate]}[id(ent)]

    broken = with_broken_areas(sim, graph, vmf, brushes_of)

    assert broken.stages[0].broken_areas == ()
    assert broken.stages[1].broken_areas == (5, 7)


def test_the_stage_s_broken_areas_survive_writing_and_reading_the_map(tmp_path: Path) -> None:
    sim = two_route_map()
    sim = replace(sim, stages=(replace(sim.stages[0], broken_areas=(5, 6)),))
    path = write_sim_map(sim, tmp_path)

    assert read_sim_map(path).stages[0].broken_areas == (5, 6)
