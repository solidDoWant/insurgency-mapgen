"""The written VMF and map script are checked against the spec before a build is sent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from io import StringIO
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from srctools import Keyvalues, Vec
from srctools.vmf import VMF, Entity

from mapgen.build.layout import floor_under, make_layout
from mapgen.build.sky import SHIPPED_SKIES
from mapgen.build.speccheck import SpecMismatch, check_written_map, written_map_warnings
from mapgen.build.submit import prepare_build
from mapgen.build.vmf import BuiltMap, build_map
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import load_yaml

FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def _spec() -> Spec:
    spec, findings = parse_spec(load_yaml(FIRST.read_text(encoding="utf-8")))
    assert spec is not None, findings
    return spec


def _problems(built: BuiltMap) -> list[str]:
    return check_written_map(_spec(), built.vmf, built.script, built.name)


def test_a_capture_cache_capture_map_passes() -> None:
    spec = _spec()
    assert [s.objective.kind for s in spec.stages if s.objective] == ["capture", "cache", "capture"]
    assert _problems(build_map(spec)) == []


def _with_cache(script: str, stage: str) -> str:
    """The script with one more obj_weapon_cache tied to ``stage``."""
    root = Keyvalues.parse(script)
    block = root.find_block("cpsetup.txt").find_block("checkpoint")
    entities = block.find_block("entities", or_blank=True)
    if "entities" not in {kv.name for kv in block}:
        block.append(entities)
    entities.append(Keyvalues("obj_weapon_cache", [Keyvalues("origin", "1 1 1"), Keyvalues("ControlPoint", stage)]))
    return "".join(root.serialise())


def test_a_capture_stage_written_as_a_cache_names_the_stage_and_both_kinds() -> None:
    built = build_map(_spec())
    first = _spec().stages[0].id
    problems = _problems(replace(built, script=_with_cache(built.script, first)))
    assert any(first in p and "capture" in p and "cache" in p for p in problems), problems


def test_a_cache_stage_with_no_cache_is_a_mismatch() -> None:
    built = build_map(_spec())
    script = built.script.replace("obj_weapon_cache", "prop_dynamic")
    cache_stage = _spec().stages[1].id
    assert any(cache_stage in p for p in _problems(replace(built, script=script)))


def test_a_cache_stage_with_two_caches_is_a_mismatch() -> None:
    built = build_map(_spec())
    stage = _spec().stages[1].id
    assert any(stage in p for p in _problems(replace(built, script=_with_cache(built.script, stage))))


def test_a_cache_tied_to_another_control_point_is_a_mismatch() -> None:
    built = build_map(_spec())
    stage = _spec().stages[1]
    script = built.script.replace(f'"ControlPoint" "{stage.id}"', '"ControlPoint" "elsewhere"')
    assert script != built.script
    assert any(stage.id in p for p in _problems(replace(built, script=script)))


def test_a_capture_stage_without_its_capture_zone_is_a_mismatch() -> None:
    built = build_map(_spec())
    vmf = built.vmf.replace('"trigger_capture_zone"', '"trigger_multiple"')
    assert vmf != built.vmf
    assert any("capture" in p for p in _problems(replace(built, vmf=vmf)))


def test_a_changed_stage_order_is_a_mismatch() -> None:
    built = build_map(_spec())
    ids = [s.id for s in _spec().stages]
    script = built.script.replace(f'"controlpoint" "{ids[0]}"', '"controlpoint" "zzz"', 1)
    assert any("stage order" in p for p in _problems(replace(built, script=script)))


def test_a_missing_spawn_zone_in_the_script_is_a_mismatch() -> None:
    built = build_map(_spec())
    script = built.script.replace('"2" "spawnzone_3"', "")
    assert script != built.script
    assert any("spawn zones" in p for p in _problems(replace(built, script=script)))


def test_a_missing_spawn_zone_in_the_vmf_is_a_mismatch() -> None:
    built = build_map(_spec())
    vmf = built.vmf.replace('"targetname" "spawnzone_3"', '"targetname" ""')
    assert vmf != built.vmf
    assert any("spawn zones" in p for p in _problems(replace(built, vmf=vmf)))


def test_prepare_build_refuses_to_send_a_mismatched_map(tmp_path: Path) -> None:
    built = build_map(_spec())
    broken = replace(built, script=built.script.replace("obj_weapon_cache", "prop_dynamic"))
    with pytest.raises(SpecMismatch):
        prepare_build(broken, tmp_path, {})


def test_prepare_build_checks_the_vmf_that_replaces_the_generated_one(tmp_path: Path) -> None:
    built = build_map(_spec())
    other = built.vmf.replace('"trigger_capture_zone"', '"trigger_multiple"').encode()
    with pytest.raises(SpecMismatch):
        prepare_build(built, tmp_path, {}, other)
    assert prepare_build(built, tmp_path, {})


def test_a_cache_stage_without_its_control_point_is_a_mismatch() -> None:
    built = build_map(_spec())
    stage = _spec().stages[1].id
    script = built.script.replace(f'"targetname" "{stage}"', '"targetname" "orphan"')
    assert script != built.script
    assert any(stage in p for p in _problems(replace(built, script=script)))


def _with_zone_height(low: int, size: int) -> Spec:
    spec = _spec()
    stage = spec.stages[0]
    assert stage.objective is not None
    assert stage.objective.zone is not None
    zone = stage.objective.zone.model_copy(
        update={"min": (*stage.objective.zone.min[:2], low), "size": (*stage.objective.zone.size[:2], size)}
    )
    objective = stage.objective.model_copy(update={"zone": zone})
    stages = [stage.model_copy(update={"objective": objective}), *spec.stages[1:]]
    return spec.model_copy(update={"stages": stages})


@pytest.mark.parametrize(("low", "size", "bad"), [(0, 36, False), (0, 35, True), (36, 64, False), (37, 64, True)])
def test_a_capture_zone_must_span_the_nav_check_height_above_the_floor(low: int, size: int, bad: bool) -> None:
    spec = _with_zone_height(low, size)
    built = build_map(spec)
    problems = check_written_map(spec, built.vmf, built.script, built.name)
    assert any("covers no nav area" in p for p in problems) is bad


def _floating(spec: Spec, cache_lift: int, cover_lift: int) -> Spec:
    cover = [c.model_copy(update={"min": (*c.min[:2], c.min[2] + cover_lift)}) for c in spec.cover]
    stages = []
    for stage in spec.stages:
        goal = stage.objective
        if goal is not None and goal.position is not None:
            goal = goal.model_copy(update={"position": (*goal.position[:2], goal.position[2] + cache_lift)})
            stage = stage.model_copy(update={"objective": goal})  # noqa: PLW2901
        stages.append(stage)
    return spec.model_copy(update={"cover": tuple(cover), "stages": tuple(stages)})


def test_floating_cache_and_cover_are_set_on_the_floor_when_written() -> None:
    spec = _floating(_spec(), 12, 12)
    assert spec.cover
    built = build_map(spec)
    assert check_written_map(spec, built.vmf, built.script, built.name) == []
    cache = next(s.objective.position for s in spec.stages if s.objective and s.objective.position)
    assert cache is not None
    floor = next(
        a.min[2]
        for a in spec.areas
        if a.min[0] <= cache[0] < a.min[0] + a.size[0] and a.min[1] <= cache[1] < a.min[1] + a.size[1]
    )
    assert f'"origin" "{cache[0]} {cache[1]} {floor}"' in built.script


def test_a_cache_above_the_floor_in_the_written_script_is_reported() -> None:
    spec = _spec()
    built = build_map(spec)
    cache = next(s.objective.position for s in spec.stages if s.objective and s.objective.position)
    assert cache is not None
    old = f"{cache[0]} {cache[1]} 0"
    assert old in built.script
    script = built.script.replace(old, f"{cache[0]} {cache[1]} 12")
    assert any("cache is at z" in p for p in _problems(replace(built, script=script)))


def test_cover_above_the_floor_in_the_written_vmf_is_reported() -> None:
    spec = _spec()
    assert spec.cover
    lifted = _floating(spec, 0, 12)
    layout = make_layout(spec)
    cover_ids = {c.id for c in spec.cover}
    raised = tuple(
        s.__class__((s.lo[0], s.lo[1], s.lo[2] + 12), (s.hi[0], s.hi[1], s.hi[2] + 12), s.spec_id)
        if s.spec_id in cover_ids
        else s
        for s in layout.slabs
    )
    built = build_map(spec, replace(layout, slabs=raised))
    assert lifted.cover != spec.cover
    assert any("does not rest on the floor" in p for p in _problems(built))


def _zone_box(built: BuiltMap, stage: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    vmf = VMF.parse(Keyvalues.parse(built.vmf))
    ent = next(e for e in vmf.by_class["trigger_capture_zone"] if e["controlpoint"] == stage)
    low, high = ent.solids[0].get_bbox()
    return tuple(low), tuple(high)


def test_a_written_capture_zone_fills_its_room_and_stays_inside_its_area() -> None:
    spec = _spec()
    built = build_map(spec)
    low, high = _zone_box(built, "stage_rear")
    area = next(a for a in spec.areas if a.id == "rear_yard")
    # the spec zone is 192 wide; the yard is 512 wide, so the written zone is the whole yard
    assert high[0] - low[0] > 192
    assert high[1] - low[1] > 192
    assert all(area.min[i] <= low[i] and high[i] <= area.min[i] + area.size[i] for i in range(3))
    assert _problems(built) == []


def test_a_written_capture_zone_over_a_wall_is_reported() -> None:
    built = build_map(_spec())
    vmf = VMF.parse(Keyvalues.parse(built.vmf))
    ent = next(e for e in vmf.by_class["trigger_capture_zone"] if e["controlpoint"] == "stage_rear")
    ent.solids[0].translate(Vec(-400, 0, 0))  # past the west wall of the yard
    out = StringIO()
    vmf.export(out)
    problems = _problems(replace(built, vmf=out.getvalue()))
    assert any("stage_rear" in p and "crosses a wall" in p for p in problems), problems


def test_a_stage_without_a_security_spawn_zone_is_reported() -> None:
    built = build_map(_spec())
    vmf = built.vmf.replace('"TeamNum" "2"', '"TeamNum" "9"')
    problems = _problems(replace(built, vmf=vmf))
    assert any("Security spawn zone" in p and "not in the VMF" in p for p in problems), problems


def test_a_security_spawn_zone_with_other_keys_is_reported() -> None:
    built = build_map(_spec())
    vmf = built.vmf.replace('"spawnflags" "2"', '"spawnflags" "4"')
    assert any("stock keys" in p for p in _problems(replace(built, vmf=vmf)))


def test_a_security_spawn_zone_that_misses_its_spawn_points_is_reported() -> None:
    built = build_map(_spec())
    vmf = VMF.parse(Keyvalues.parse(built.vmf))
    for ent in vmf.entities:
        if ent["classname"] == "ins_spawnpoint" and ent["TeamNum"] == "2":
            ent["origin"] = "99999 99999 0"
    out = vmf.export()
    assert any("does not cover the spawn point" in p for p in _problems(replace(built, vmf=out)))


def test_a_script_without_disablespawns_is_reported() -> None:
    built = build_map(_spec())
    script = built.script.replace('"disablespawns" "1"', '"disablespawns" "0"')
    assert any("disablespawns" in p for p in _problems(replace(built, script=script)))


def test_a_capture_only_map_script_sets_disablespawns() -> None:
    spec = _spec()
    stages = [s for s in spec.stages if s.objective and s.objective.kind == "capture"]
    only = spec.model_copy(update={"stages": stages})
    assert '"disablespawns" "1"' in build_map(only).script


def test_a_skyname_the_game_does_not_ship_is_reported() -> None:
    built = build_map(_spec())
    vmf = built.vmf.replace('"skyname" "sky_insurgency04"', '"skyname" "sky_day01_01"')
    assert vmf != built.vmf
    assert any("skyname" in p and "sky_day01_01" in p for p in _problems(replace(built, vmf=vmf)))


def test_the_written_skyname_is_one_the_game_ships() -> None:
    built = build_map(_spec())
    assert any(f'"skyname" "{name}"' in built.vmf for name in SHIPPED_SKIES)


def test_a_yard_with_no_sky_brush_above_it_is_reported() -> None:
    built = build_map(_spec())
    vmf = built.vmf.replace("tools/toolsskybox", "tools/toolsnodraw")
    assert vmf != built.vmf
    problems = _problems(replace(built, vmf=vmf))
    assert any("sky" in p and "not sealed" in p for p in problems), problems


def test_points_of_another_stage_near_an_objective_are_warned_about_not_refused() -> None:
    built = build_map(_spec())
    assert _problems(built) == []
    warnings = written_map_warnings(_spec(), built.vmf)
    assert any(w.startswith("stage stage_rear: a spawn point of stage stage_bunker") for w in warnings)


def _room_ceiling_top(spec: Spec) -> tuple[str, float]:
    room = next(area for area in spec.areas if area.kind == "room")
    return room.id, room.min[2] + room.size[2]


def _vmf_text(vmf: VMF) -> str:
    buffer = StringIO()
    vmf.export(buffer)
    return buffer.getvalue()


def test_a_room_ceiling_textured_as_sky_is_reported() -> None:
    spec = _spec()
    built = build_map(spec)
    room, top = _room_ceiling_top(spec)
    vmf = VMF.parse(Keyvalues.parse(built.vmf))
    for solid in [s for s in vmf.brushes if abs(s.get_bbox()[0].z - top) < 0.5]:
        for side in solid.sides:
            side.mat = "tools/toolsskybox"
    problems = _problems(replace(built, vmf=_vmf_text(vmf)))
    assert any("ceiling" in p and room in p and "sky" in p for p in problems), problems


def test_a_room_with_no_ceiling_brush_is_reported() -> None:
    spec = _spec()
    built = build_map(spec)
    room, top = _room_ceiling_top(spec)
    vmf = VMF.parse(Keyvalues.parse(built.vmf))
    for solid in [s for s in vmf.brushes if abs(s.get_bbox()[0].z - top) < 0.5]:
        vmf.remove_brush(solid)
    problems = _problems(replace(built, vmf=_vmf_text(vmf)))
    assert any("ceiling" in p and room in p for p in problems), problems


def _edited_vmf(built: BuiltMap, stage: str, team: str, edit: Callable[[list[Entity]], None]) -> BuiltMap:
    """The built map with `edit` applied to the written spawn points of one team in one stage."""
    vmf = VMF.parse(Keyvalues.parse(built.vmf))
    points = [
        e
        for e in vmf.entities
        if e["classname"] == "ins_spawnpoint"
        and e["mapgen_id"] == stage
        and e["TeamNum"] == team
        and not e["objective_ring"]
    ]
    edit(points)
    out = StringIO()
    vmf.export(out)
    return replace(built, vmf=out.getvalue())


def test_a_written_team_with_fewer_spawn_points_than_the_minimum_is_a_mismatch() -> None:
    stage = _spec().stages[0].id
    built = _edited_vmf(build_map(_spec()), stage, "3", lambda points: points[0].remove())
    assert any(stage in p and "31 spawn points, needs 32" in p for p in _problems(built))


def test_written_spawn_points_closer_than_64_units_are_a_mismatch() -> None:
    stage = _spec().stages[0].id

    def stack(points: list[Entity]) -> None:
        points[1]["origin"] = points[0]["origin"]

    built = _edited_vmf(build_map(_spec()), stage, "3", stack)
    assert any(stage in p and "0 units apart" in p for p in _problems(built))


def _lifted_cache_spec(lift: int) -> Spec:
    """The example spec with its cache held `lift` units above the floor."""
    spec = _spec()
    index = next(i for i, s in enumerate(spec.stages) if s.objective is not None and s.objective.kind == "cache")
    goal = spec.stages[index].objective
    assert goal is not None
    assert goal.position is not None
    x, y, z = goal.position
    stage = spec.stages[index].model_copy(update={"objective": goal.model_copy(update={"position": (x, y, z + lift)})})
    stages = tuple(stage if i == index else s for i, s in enumerate(spec.stages))
    return spec.model_copy(update={"stages": stages})


def _ring_distance_problems(spec: Spec, reach: int) -> list[str]:
    """The ring problems of a written map plus one ring point `reach` units from the cache, level with the floor."""
    built = build_map(spec)
    vmf = VMF.parse(Keyvalues.parse(built.vmf, filename="map.vmf"))
    stage = next(s for s in spec.stages if s.objective is not None and s.objective.kind == "cache")
    assert stage.objective is not None
    assert stage.objective.position is not None
    x, y, z = stage.objective.position
    floor = floor_under(spec, x, y, z)
    assert floor is not None
    vmf.create_ent(
        "ins_spawnpoint",
        mapgen_id=stage.id,
        objective_ring=stage.id,
        origin=f"{x + reach} {y} {floor}",
    )
    return [p for p in check_written_map(spec, _vmf_text(vmf), built.script, built.name) if "ring spawn point" in p]


@pytest.mark.parametrize("lift", [0, 32, 100])
def test_a_ring_point_exactly_750_units_from_a_cache_held_above_the_floor_passes(lift: int) -> None:
    # The cache is written on the floor, so a ring point is measured from there, not from the spec's height.
    problems = _ring_distance_problems(_lifted_cache_spec(lift), 750)
    assert not any("more than 750" in p for p in problems), problems


def test_a_ring_point_751_units_from_a_cache_on_the_floor_is_reported() -> None:
    problems = _ring_distance_problems(_lifted_cache_spec(0), 751)
    assert any("more than 750" in p for p in problems), problems


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 150), st.integers(0, 750))
def test_a_ring_point_within_750_units_of_the_written_cache_never_fails_the_distance_check(
    lift: int, reach: int
) -> None:
    problems = _ring_distance_problems(_lifted_cache_spec(lift), reach)
    assert not any("more than 750" in p for p in problems), problems
