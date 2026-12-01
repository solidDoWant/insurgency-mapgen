"""Compile faults in real logs are traced to spec IDs through the VMF the build wrote."""

import re
from pathlib import Path

from srctools import Keyvalues

from mapgen.build.compile_log import read_compile_log, spec_ids_of_faults

FIXTURES = Path(__file__).parents[1] / "fixtures"
LOGS = FIXTURES / "compile_faults"
SRC = FIXTURES / "src"


def _log(name: str) -> str:
    return (LOGS / f"{name}.log").read_text(encoding="utf-8", errors="replace")


def _vmf(name: str) -> str:
    return (SRC / f"{name}.vmf").read_text(encoding="utf-8")


def test_leaked_entity_is_traced_to_its_mapgen_id() -> None:
    assert read_compile_log(_log("compile_leak"), 1, False)[0] == "leak"
    assert spec_ids_of_faults(_log("compile_leak"), _vmf("compile_leak")) == ["map"]


def test_leaked_entity_with_another_origin_is_not_traced() -> None:
    text = _log("compile_leak").replace("(280.00 40.00 0.00)", "(281.00 40.00 0.00)")
    assert spec_ids_of_faults(text, _vmf("compile_leak")) == []


def test_failing_brush_is_traced_to_the_visgroup_it_is_in() -> None:
    root = Keyvalues.parse(_vmf("compile_clean"), allow_escapes=False)
    groups = {kv["visgroupid"]: kv["name"] for kv in root.find_block("visgroups").find_all("visgroup")}
    solid = next(
        s for s in root.find_block("world").find_all("solid") if s.find_block("editor", or_blank=True)["visgroupid", ""]
    )
    expected = groups[solid.find_block("editor")["visgroupid"]]
    text = re.sub(r"Brush \d+:", f"Brush {solid['id']}:", _log("compile_fail"))
    assert spec_ids_of_faults(text, _vmf("compile_clean")) == [expected]


def test_failing_brush_outside_every_visgroup_adds_no_spec_id() -> None:
    assert spec_ids_of_faults(_log("compile_fail"), _vmf("compile_fail")) == []


def test_unreadable_vmf_adds_no_spec_id() -> None:
    assert spec_ids_of_faults(_log("compile_leak"), '"world" {') == []


def test_leaked_entity_with_a_non_numeric_origin_is_skipped() -> None:
    vmf = 'world { }\nentity {\n"classname" "x"\n"origin" "0 0 0"\n"mapgen_id" "a"\n}\n'
    log = "Entity x (1.2.3 0 0) leaked!\nEntity x (-- . 0) leaked!\nEntity x (0.00 0.00 0.00) leaked!\n"
    assert spec_ids_of_faults(log, vmf) == ["a"]
