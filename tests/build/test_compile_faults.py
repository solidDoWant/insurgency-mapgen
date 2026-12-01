"""The compile-fault VMFs match their generator and carry the faults they claim."""

import importlib.util
from pathlib import Path
from types import ModuleType

from srctools import Keyvalues

from mapgen.spec.model import Box

SRC = Path(__file__).parents[1] / "fixtures" / "src"
HULL_BRUSHES = 6
MAX_MAP_BRUSHES = 8192


def _generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_compile_faults", SRC / "build_compile_faults.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse(path: Path) -> Keyvalues:
    return Keyvalues.parse(path.read_text(encoding="utf-8"), allow_escapes=False)


def _world_brushes(path: Path) -> int:
    return len(list(_parse(path).find_block("world").find_all("solid")))


def _entities(path: Path) -> int:
    return len([kv for kv in _parse(path) if kv.name == "entity"])


def test_committed_fault_vmfs_match_the_generator_byte_for_byte(tmp_path: Path) -> None:
    _generator().main(tmp_path)
    for name in ("compile_clean", "compile_leak", "compile_fail"):
        assert (tmp_path / f"{name}.vmf").read_bytes() == (SRC / f"{name}.vmf").read_bytes(), name


def test_leaking_map_has_no_hull_and_one_yard_wall_less() -> None:
    clean, leak = _world_brushes(SRC / "compile_clean.vmf"), _world_brushes(SRC / "compile_leak.vmf")
    assert clean - leak == HULL_BRUSHES + 1


def test_failing_map_has_more_world_brushes_than_the_map_format_holds() -> None:
    assert _world_brushes(SRC / "compile_clean.vmf") < MAX_MAP_BRUSHES < _world_brushes(SRC / "compile_fail.vmf")


def _inside(origin: list[float], box: Box) -> bool:
    return all(box.min[i] <= origin[i] <= box.min[i] + box.size[i] for i in range(3))


def test_clean_and_leaking_maps_have_a_point_entity_inside_a_playable_area() -> None:
    spec = _generator().spec("clean")
    for name in ("compile_clean", "compile_leak"):
        origins = [
            [float(n) for n in kv["origin"].split()]
            for kv in _parse(SRC / f"{name}.vmf")
            if kv.name == "entity" and kv.find_key("origin", "").value
        ]
        assert any(_inside(o, area.box) for o in origins for area in spec.areas), name
