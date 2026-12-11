"""The memory gate of a pull request run must plan for the pull request pod's real dind limit."""

import re
from pathlib import Path

import yaml  # type: ignore[import-untyped]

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
        if "stage-memory.sh" not in command:
            continue
        found = re.search(r"MEMORY_POD_LIMIT_MIB=(\d+)", command)
        assert found, f"{name}: the pull request command does not tell the memory gate the pod limit"
        assert int(found.group(1)) == limit, name
