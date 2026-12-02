"""The written VMF and map script are checked against the spec before a build is sent."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from srctools import Keyvalues

from mapgen.build.speccheck import SpecMismatch, check_written_map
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
