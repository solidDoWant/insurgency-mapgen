"""The collision-rules fixture VMF matches its generator and holds one named spot for every case."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from srctools import Keyvalues
from srctools.vmf import VMF

SRC = Path(__file__).parent / "fixtures" / "src" / "build_collision_rules.py"
COMMITTED = Path(__file__).parent / "fixtures" / "collision_rules" / "collision_rules.vmf"
# The displacement "flags" values of a VMF: 2 no physics, 4 no hull collision, 8 no ray collision.
NO_PHYSICS, NO_HULL, NO_RAY = "2", "4", "8"


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_collision_rules", SRC)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _vmf() -> VMF:
    return VMF.parse(Keyvalues.parse(COMMITTED.read_text(encoding="utf-8")))


def test_committed_collision_rules_vmf_matches_the_generator_byte_for_byte(tmp_path: Path) -> None:
    _generator().main(tmp_path)
    assert (tmp_path / "collision_rules.vmf").read_bytes() == COMMITTED.read_bytes()


def test_every_case_has_a_marker_at_its_spot() -> None:
    markers = {e["targetname"]: e["origin"] for e in _vmf().entities if e["classname"] == "info_target"}
    for case in _generator().CASES:
        x, y, z = case.spot
        assert markers[f"collision_rules_{case.name}"] == f"{x:g} {y:g} {z:g}"


def test_the_map_has_four_displacements() -> None:
    sides = [side for solid in _vmf().brushes for side in solid.sides if side.is_disp]
    assert len(sides) == 4


def test_the_exported_vmf_stores_the_inverted_collision_flags() -> None:
    text = COMMITTED.read_text(encoding="utf-8")
    values = [line.split('"')[3] for line in text.splitlines() if line.strip().startswith('"flags"')]
    assert sorted(values) == sorted(["0", NO_PHYSICS, NO_HULL, NO_RAY])


def test_the_map_has_the_entities_each_rule_needs() -> None:
    entities = _vmf().entities
    classes = [e["classname"] for e in entities]
    for needed in ("sky_camera", "func_wall_toggle", "prop_physics", "prop_dynamic", "prop_static"):
        assert needed in classes
    solidity = sorted(e["solidity"] for e in entities if e["classname"] == "func_brush")
    assert solidity == ["0", "0", "1", "2"]
    assert [e["StartDisabled"] for e in entities if e["targetname"] == "brush_toggle_disabled"] == ["1"]


def test_the_map_has_a_wall_for_each_door_breakable_and_clip_rule() -> None:
    classes = [e["classname"] for e in _vmf().entities]
    for needed in (
        "func_door",
        "prop_door_rotating",
        "func_breakable",
        "func_breakable_surf",
        "func_clip_vphysics",
        "func_ladder",
    ):
        assert needed in classes
    assert [e["spawnflags"] for e in _vmf().entities if e["targetname"] == "door_start_open"] == ["1"]
    assert [e["angles"] for e in _vmf().entities if e["targetname"] == "brush_angles"] == ["0 90 0"]


def test_the_hall_ceiling_is_sky_so_the_sky_name_shows() -> None:
    materials = {side.mat for solid in _vmf().brushes for side in solid.sides}
    assert "tools/toolsskybox" in materials
