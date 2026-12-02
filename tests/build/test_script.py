"""The map script the writer produces, read back through the map-script reader."""

from pathlib import Path

from mapgen.build.vmf import build_map
from mapgen.cli import main
from mapgen.model.mapscript import parse_map_script
from mapgen.spec import Spec, parse_spec
from mapgen.spec.lint import lint_data, load_yaml

FIRST = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def _first() -> Spec:
    data = load_yaml(FIRST.read_text(encoding="utf-8"))
    assert lint_data(data) == []
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    return spec


def test_script_reads_back_to_the_specs_stages_and_caches() -> None:
    spec = _first()
    built = build_map(spec)
    script = parse_map_script(built.script, built.name)
    assert script.attacking_team == "security"
    assert script.control_points == tuple(stage.id for stage in spec.stages)
    assert script.spawn_zones == {0: "spawnzone_1", 1: "spawnzone_2", 2: "spawnzone_3"}
    assert script.disable_spawns is True
    cache_stage = spec.stages[1]
    assert cache_stage.objective is not None
    assert cache_stage.objective.position is not None
    x, y, _z = cache_stage.objective.position
    cache = next(e for e in script.entities if e.classname == "obj_weapon_cache")
    # The spec's cache floats 16 above the floor of its area; the script sets it on the floor.
    assert cache.origin == (x, y, 0)
    assert cache.team == 3
    assert cache.get("controlpoint") == cache_stage.id
    point = next(e for e in script.entities if e.classname == "point_controlpoint")
    assert point.get("targetname") == cache_stage.id
    assert point.team is None
    assert [e.classname for e in script.entities] == ["obj_weapon_cache", "point_controlpoint"]


def test_script_is_byte_identical_across_builds_and_written_by_the_command(tmp_path: Path) -> None:
    assert build_map(_first()).script == build_map(_first()).script
    first, second = tmp_path / "a", tmp_path / "b"
    assert main(["build", str(FIRST), "--out", str(first)]) == 0
    assert main(["build", str(FIRST), "--out", str(second)]) == 0
    for out in (first, second):
        assert (out / "mg_first_coop.txt").read_bytes() == (first / "mg_first_coop.txt").read_bytes()
    assert parse_map_script((first / "mg_first_coop.txt").read_text(encoding="utf-8"), "mg_first_coop")


def test_script_places_a_cache_only_for_cache_stages_even_when_a_capture_has_a_position() -> None:
    data = _first().model_dump(mode="json")
    capture = data["stages"][0]["objective"]
    assert capture["kind"] == "capture"
    capture["position"] = [200, 200, 16]
    spec = Spec.model_validate(data)
    built = build_map(spec)
    script = parse_map_script(built.script, built.name)
    cache_stage = spec.stages[1]
    names = [e.get("targetname") for e in script.entities if e.classname == "obj_weapon_cache"]
    assert names == [f"cache_{cache_stage.id}"]
    points = [e.get("targetname") for e in script.entities if e.classname == "point_controlpoint"]
    assert points == [cache_stage.id]
    assert script.control_points == tuple(stage.id for stage in spec.stages)


def test_first_stage_cache_control_point_has_no_team_key() -> None:
    data = load_yaml(FIRST.read_text(encoding="utf-8"))
    data["stages"][0]["objective"] = {"kind": "cache", "position": [1008, 256, 16]}
    assert lint_data(data) == []
    spec, findings = parse_spec(data)
    assert spec is not None, findings
    script = parse_map_script(build_map(spec).script, "first")
    first_id = spec.stages[0].id
    point = next(e for e in script.entities if e.classname == "point_controlpoint" and e.get("targetname") == first_id)
    assert point.team is None
    assert script.control_points[0] == first_id
    assert script.spawn_zones[0] == "spawnzone_1"
