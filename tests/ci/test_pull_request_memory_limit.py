"""The memory gate of a pull request run must plan for the pull request pod's real dind limit."""

import re
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from tests.ci import select_tests as st

ROOT = Path(__file__).resolve().parents[2]


def _dind_limit_mib() -> int:
    doc = yaml.safe_load((ROOT / ".tekton" / "pull-request.yaml").read_text())
    (spec,) = [t for t in doc["spec"]["taskRunSpecs"] if t["pipelineTaskName"] == "ci"]
    (dind,) = [s for s in spec["sidecarSpecs"] if s["name"] == "dind"]
    value = dind["computeResources"]["limits"]["memory"]
    match = re.fullmatch(r"(\d+)Gi", value)
    assert match, value
    return int(match.group(1)) * 1024


def test_gated_pull_request_stages_plan_for_the_dind_limit() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    limit = _dind_limit_mib()
    for name, stage in stages.items():
        command = stage.get("run-pull-request", "")
        if "stage-memory.sh" not in command and "memory-gate.sh" not in command:
            continue
        found = re.search(r"MEMORY_POD_LIMIT_MIB=(\d+)", command)
        assert found, f"{name}: the pull request command does not tell the memory gate the pod limit"
        assert int(found.group(1)) == limit, name


def test_split_stages_of_a_pull_request_run_one_worker_and_budget_a_file_under_the_pod() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    limit = _dind_limit_mib()
    checked = 0
    for name, stage in stages.items():
        command = stage.get("run-pull-request", "")
        if "fast-lane.sh" not in command or "fast-lane.sh unit" in command or "fast-lane.sh scripts" in command:
            continue
        checked += 1
        assert "PYTEST_WORKERS=1 " in command, name
        budget = re.search(r"MEMORY_STAGE_BUDGET_MIB=(\d+)", command)
        assert budget, name
        assert int(budget.group(1)) < limit, name
    assert checked == len(st.SPLIT_STAGES)


def test_a_split_stage_decides_to_skip_before_it_waits_in_the_memory_gate() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    for name, stage in stages.items():
        command = stage.get("run-pull-request", "")
        if "fast-lane.sh" not in command or "fast-lane.sh unit" in command or "fast-lane.sh scripts" in command:
            continue
        assert command.index("fast-lane.sh") < command.index("stage-memory.sh"), name
        assert "MEMORY_GATE_FIRST=unit" in command, name


def test_every_memory_gated_pull_request_stage_plans_at_its_pull_request_peak() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    gated = [n for n, s in stages.items() if "MEMORY_GATE_FIRST=unit" in s.get("run-pull-request", "")]
    assert "unit" in gated
    for name in gated:
        assert "MEMORY_GATE_PLAN=pull-request" in stages[name]["run-pull-request"], name


def test_every_pull_request_stage_that_runs_the_python_environment_is_in_the_memory_gate() -> None:
    # The stages left out (`trace-package`, `chart`, `scoreboard`, `scripts`) use under 0.2 GiB and fit in the
    # 20% of the pod the gate's budget leaves.
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    for name, stage in stages.items():
        command = stage.get("run-pull-request", stage["run"])
        if "UV_PROJECT_ENVIRONMENT" in command:
            assert "memory-gate.sh" in command or "stage-memory.sh" in command, name
            assert "MEMORY_GATE_PLAN=pull-request" in command, name


def test_the_stages_every_pull_request_runs_start_at_once() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    for name in ("unit", "lint", "docs"):
        assert "MEMORY_GATE_NOWAIT=1 " in stages[name]["run-pull-request"], name
    for name, stage in stages.items():
        if name.startswith(("sim", "solve")):
            assert "MEMORY_GATE_NOWAIT" not in stage.get("run-pull-request", ""), name


def test_perf_gates_on_master_only() -> None:
    perf = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]["perf"]
    assert "make perf" not in perf["run-pull-request"]
    assert "--history" in perf["run"]
    assert "memory-gate.sh perf" in perf["run"]


def test_the_cpu_request_is_smaller_than_the_stages_cpu_budget() -> None:
    # The stages are pinned to `cpus` CPUs; the request only reserves room on a node, for what they use on average.
    doc = yaml.safe_load((ROOT / ".tekton" / "pull-request.yaml").read_text())
    (cpus,) = [p["value"] for p in doc["spec"]["params"] if p["name"] == "cpus"]
    (spec,) = [t for t in doc["spec"]["taskRunSpecs"] if t["pipelineTaskName"] == "ci"]
    (dind,) = [s for s in spec["sidecarSpecs"] if s["name"] == "dind"]
    assert cpus == "4"
    assert dind["computeResources"]["requests"]["cpu"] == "2"
    assert "cpu" not in dind["computeResources"]["limits"]
