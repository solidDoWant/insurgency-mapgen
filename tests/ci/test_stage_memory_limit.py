"""A stage killed at its own memory limit is not a failed test for the red-master guard."""

import importlib.util
import re
import subprocess
from pathlib import Path
from types import ModuleType

from tests.ci import stage_closure as sc

FAILED_WORKER = "FAILED tests/sim/test_aimexam.py::test_a\n==== 1 failed, 30 passed in 210.10s ====\n"


def _guard() -> ModuleType:
    spec = importlib.util.spec_from_file_location("master_guard", sc.ROOT / "scripts/agents/master_guard.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _own_limit_line() -> str:
    """The line scripts/ci/memory-gate.sh prints, with its shell variables filled in."""
    match = re.search(r'echo "(::: memory limit of .*killed or crashed.*)" >&2', _gate())
    assert match is not None
    return match.group(1).replace("$own_limit", "2944").replace("$label", "sim-3")


def _gate() -> str:
    return (sc.ROOT / "scripts/ci/memory-gate.sh").read_text()


def _runs(*reports: str) -> list[dict[str, object]]:
    push: dict[str, object] = {
        "id": 1,
        "name": "Tekton CI / insurgency-mapgen-push-",
        "status": "completed",
        "conclusion": "failure",
    }
    stages: list[dict[str, object]] = [
        {
            "id": 2 + i,
            "name": f"stage: sim-{i}",
            "status": "completed",
            "conclusion": "failure",
            "output": {"text": text},
        }
        for i, text in enumerate(reports)
    ]
    return [{**push, "output": {"title": "Failed"}}, *stages]


def test_a_stage_killed_at_its_own_limit_is_an_infrastructure_failure() -> None:
    verdict = _guard().classify(_runs(FAILED_WORKER + _own_limit_line()))
    assert verdict["kind"] == "infra"


def test_a_stage_killed_at_the_cap_of_all_stages_is_an_infrastructure_failure() -> None:
    line = re.search(r'echo "(::: memory limit of .*cap of all stages.*)" >&2', _gate())
    assert line is not None
    assert _guard().classify(_runs(FAILED_WORKER + line.group(1)))["kind"] == "infra"


def test_a_failed_test_beside_a_killed_stage_still_counts() -> None:
    verdict = _guard().classify(_runs(FAILED_WORKER + _own_limit_line(), "FAILED tests/sim/test_b.py::test_b\n"))
    assert verdict["kind"] == "test"
    assert [stage["name"] for stage in verdict["stages"]] == ["sim-1"]


def _not_run_lines(folder: Path) -> str:
    """What a stage prints last when it was stopped or killed before one of its two tests ended."""
    plan = folder / "plan"
    quick, hangs = "tests/sim/test_b.py::test_quick", "tests/sim/test_b.py::test_hangs"
    plan.write_text(f"{quick}\n{hangs}\ndone {quick}\n")
    script = str(sc.ROOT / "scripts/ci/stage-not-run.sh")
    return subprocess.run([script, plan], capture_output=True, text=True, check=True).stdout


def test_a_killed_stage_that_names_what_it_did_not_run_has_no_failed_test(tmp_path: Path) -> None:
    # `timeout` returns 137 when pytest does not end within 10 s of the stop, and then no line tells of the hang guard.
    lines = _not_run_lines(tmp_path)
    assert "tests/sim/test_b.py: 1 of 2 tests" in lines
    assert _guard().classify(_runs(lines))["kind"] == "infra"
    # CI cuts a long report anywhere.
    assert {_guard().classify(_runs(lines[:end]))["kind"] for end in range(1, len(lines))} == {"infra"}
    verdict = _guard().classify(_runs("FAILED tests/sim/test_a.py::test_a\n" + lines))
    assert verdict["kind"] == "test"
