"""The compile-fault VMFs match their generator and carry the faults they claim."""

import importlib.util
from pathlib import Path
from types import ModuleType

from srctools import Keyvalues

SRC = Path(__file__).parents[1] / "fixtures" / "src"
HULL_BRUSHES = 6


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


def test_failing_map_has_more_entities_than_the_map_format_holds() -> None:
    assert _entities(SRC / "compile_clean.vmf") < 4096 < _entities(SRC / "compile_fail.vmf")
