"""The memory gate of a pull request run must plan for the pull request pod's real dind limit."""

import re
from pathlib import Path

import yaml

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


def test_split_stages_of_a_pull_request_are_collapsed_to_fast_stages() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    assert set(stages) == {
        "lint",
        "unit",
        "build-unit",
        "ci-tests",
        "sim-unit-a",
        "sim-unit-b",
        "sim-unit-c",
        "sim-jit-smoke-a",
        "sim-jit-smoke-b",
        "solve",
        "docs",
        "trace-package",
        "chart",
        "daily-check",
    }
    for name in ("unit", "build-unit", "ci-tests", "sim-unit-a", "sim-unit-b", "sim-unit-c"):
        assert "pytest-each-file.sh" not in stages[name]["run"], name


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
    for name in gated:
        assert "MEMORY_GATE_PLAN=pull-request" in stages[name]["run-pull-request"], name


def test_every_pull_request_stage_that_runs_the_python_environment_is_in_the_memory_gate() -> None:
    # Collapsed rescue layout: lint and solve run directly; unit starts immediately via MEMORY_GATE_NOWAIT=1.
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    for name in ("lint", "solve"):
        assert "memory-gate.sh" not in stages[name]["run"], name
    assert "MEMORY_GATE_NOWAIT=1" in stages["unit"]["run"]
    assert "./scripts/ci/memory-gate.sh unit " in stages["unit"]["run"]


def test_the_stages_every_pull_request_runs_start_at_once() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    for name in ("lint", "docs", "solve"):
        assert "memory-gate.sh" not in stages[name].get("run-pull-request", stages[name]["run"]), name
    unit_pr = stages["unit"].get("run-pull-request", stages["unit"]["run"])
    assert "MEMORY_GATE_NOWAIT=1" in unit_pr
    assert "memory-gate.sh unit" in unit_pr


def test_slow_bench_is_excluded_from_per_push_ci() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    assert "perf" not in stages
    assert "test-unit-core" in stages["unit"]["run"]
    assert "test-build-unit" in stages["build-unit"]["run"]
    assert "test-ci-unit" in stages["ci-tests"]["run"]
    assert "test-sim-unit-a" in stages["sim-unit-a"]["run"]
    assert "test-sim-unit-b" in stages["sim-unit-b"]["run"]
    assert "test-sim-unit-c" in stages["sim-unit-c"]["run"]
    assert "test-sim-jit-smoke-a" in stages["sim-jit-smoke-a"]["run"]
    assert "test-sim-jit-smoke-b" in stages["sim-jit-smoke-b"]["run"]
    assert "MAPGEN_TEST_EAGER=0" in stages["sim-unit-a"]["run"]
    assert "MAPGEN_TEST_EAGER=0" in stages["sim-unit-b"]["run"]
    assert "MAPGEN_TEST_EAGER=0" in stages["sim-unit-c"]["run"]
    assert "MAPGEN_TEST_EAGER=0" in stages["sim-jit-smoke-a"]["run"]
    assert "MAPGEN_TEST_EAGER=0" in stages["sim-jit-smoke-b"]["run"]


def test_the_cpu_request_is_smaller_than_the_stages_cpu_budget() -> None:
    # The stages are pinned to `cpus` CPUs; the request only reserves room on a node, for what they use on average.
    doc = yaml.safe_load((ROOT / ".tekton" / "pull-request.yaml").read_text())
    (cpus,) = [p["value"] for p in doc["spec"]["params"] if p["name"] == "cpus"]
    (spec,) = [t for t in doc["spec"]["taskRunSpecs"] if t["pipelineTaskName"] == "ci"]
    (dind,) = [s for s in spec["sidecarSpecs"] if s["name"] == "dind"]
    assert cpus == "8"
    assert dind["computeResources"]["requests"]["cpu"] == "2"
    assert "cpu" not in dind["computeResources"]["limits"]


def _pull_request_plan_mib(label: str) -> int:
    text = (ROOT / "scripts" / "ci" / "memory-gate.sh").read_text()
    section = text.split("pull_request_mib() {", 1)[1].split("\n}", 1)[0]
    match = re.search(rf"^\s*{re.escape(label)}\) echo (\d+) ;;", section, re.MULTILINE)
    assert match, f"{label}: missing from pull_request_mib in scripts/ci/memory-gate.sh"
    return int(match.group(1))


def test_heavy_pull_request_stages_are_gated_and_do_not_overlap() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    limit = _dind_limit_mib()
    gated_stages = (
        "sim-unit-a",
        "sim-unit-b",
        "sim-unit-c",
        "sim-jit-smoke-a",
        "sim-jit-smoke-b",
        "build-unit",
        "ci-tests",
    )
    budgets: set[int] = set()
    for name in gated_stages:
        command = stages[name]["run-pull-request"]
        assert "sleep " not in command, f"{name}: must use memory-gate.sh instead of a fixed sleep"
        assert f"./scripts/ci/memory-gate.sh {name} " in command, name
        assert "MEMORY_GATE_PLAN=pull-request" in command, name
        assert f"MEMORY_POD_LIMIT_MIB={limit}" in command, name
        pct_match = re.search(r"MEMORY_BUDGET_PERCENT=(\d+)", command)
        pct = int(pct_match.group(1)) if pct_match else 80
        budgets.add(limit * pct // 100)
    assert len(budgets) == 1, sorted(budgets)
    budget = budgets.pop()
    heavy = ("sim-unit-a", "sim-unit-b", "sim-unit-c", "sim-jit-smoke-a", "sim-jit-smoke-b", "build-unit")
    plans = {name: _pull_request_plan_mib(name) for name in heavy}
    for i, first in enumerate(heavy):
        for second in heavy[i + 1 :]:
            assert plans[first] + plans[second] > budget, (first, second, plans, budget)
    assert plans["sim-unit-a"] + _pull_request_plan_mib("ci-tests") > budget
    assert plans["sim-unit-b"] + _pull_request_plan_mib("ci-tests") > budget
    assert plans["sim-unit-c"] + _pull_request_plan_mib("ci-tests") > budget
    unit_plan = _pull_request_plan_mib("unit")
    for overlap_stage in ("sim-jit-smoke-a", "sim-jit-smoke-b", "build-unit", "ci-tests"):
        assert unit_plan + _pull_request_plan_mib(overlap_stage) <= budget, (unit_plan, overlap_stage, budget)
    for serial_stage in ("sim-unit-a", "sim-unit-b", "sim-unit-c"):
        assert unit_plan + _pull_request_plan_mib(serial_stage) > budget, (unit_plan, serial_stage, budget)


def _push_dind_limit_mib() -> int:
    doc = yaml.safe_load((ROOT / ".tekton" / "push.yaml").read_text())
    (spec,) = [t for t in doc["spec"]["taskRunSpecs"] if t["pipelineTaskName"] == "ci"]
    (dind,) = [s for s in spec["sidecarSpecs"] if s["name"] == "dind"]
    value = dind["computeResources"]["limits"]["memory"]
    match = re.fullmatch(r"(\d+)Gi", value)
    assert match, value
    return int(match.group(1)) * 1024


def _push_plan_mib(label: str) -> int:
    text = (ROOT / "scripts" / "ci" / "memory-gate.sh").read_text()
    section = text.split("expected_mib() {", 1)[1].split("\n}", 1)[0]
    match = re.search(rf"^\s*{re.escape(label)}\) echo (\d+) ;;", section, re.MULTILINE)
    assert match, f"{label}: missing from expected_mib in scripts/ci/memory-gate.sh"
    return int(match.group(1))


def test_push_test_stages_are_gated_under_the_push_dind_limit() -> None:
    stages = yaml.safe_load((ROOT / "ci.yaml").read_text())["stages"]
    limit = _push_dind_limit_mib()
    gated_stages = (
        "unit",
        "build-unit",
        "ci-tests",
        "sim-unit-a",
        "sim-unit-b",
        "sim-unit-c",
        "sim-jit-smoke-a",
        "sim-jit-smoke-b",
    )
    budgets: set[int] = set()
    for name in gated_stages:
        command = stages[name]["run"]
        assert f"./scripts/ci/memory-gate.sh {name} " in command, name
        assert "MEMORY_GATE_PLAN=pull-request" not in command, name
        assert f"MEMORY_POD_LIMIT_MIB={limit}" in command, name
        pct_match = re.search(r"MEMORY_BUDGET_PERCENT=(\d+)", command)
        pct = int(pct_match.group(1)) if pct_match else 80
        budgets.add(limit * pct // 100)
        assert _push_plan_mib(name) > 0, name
    assert len(budgets) == 1, sorted(budgets)
    budget = budgets.pop()
    # Leave headroom for dind, OS, and ungated fast stages (lint, solve).
    assert budget <= limit - 1536, (budget, limit)
    # All three heavy sim-unit shards must never run simultaneously inside the push pod.
    sim_unit_total = sum(_push_plan_mib(name) for name in ("sim-unit-a", "sim-unit-b", "sim-unit-c"))
    assert sim_unit_total > budget, (sim_unit_total, budget)
