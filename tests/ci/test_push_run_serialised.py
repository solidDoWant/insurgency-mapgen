"""The quick run and the daily run of a push: one of each at a time in the cluster, and neither waits for the other."""

from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped]

TEKTON = Path(__file__).resolve().parents[2] / ".tekton"
CEL = "pipelinesascode.tekton.dev/on-cel-expression"
PIPELINE = "pipelinesascode.tekton.dev/original-prname"


def _run(name: str) -> dict[str, Any]:
    return yaml.safe_load((TEKTON / name).read_text())


@pytest.mark.parametrize("file", ["push.yaml", "push-daily.yaml"])
def test_the_ci_pod_excludes_the_pods_of_its_own_file_on_every_node(file: str) -> None:
    doc = _run(file)
    (spec,) = [t for t in doc["spec"]["taskRunSpecs"] if t["pipelineTaskName"] == "ci"]
    terms = spec["podTemplate"]["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    (term,) = terms
    assert term["topologyKey"] == "kubernetes.io/os"
    labels = term["labelSelector"]["matchLabels"]
    assert labels["pipelinesascode.tekton.dev/event-type"] == "push"
    # Pipelines-as-Code takes this label from the run's name.
    assert f"{labels[PIPELINE]}-" == doc["metadata"]["generateName"]


def test_both_runs_start_on_the_same_pushes_with_the_same_pod() -> None:
    quick, daily = _run("push.yaml"), _run("push-daily.yaml")
    assert daily["metadata"]["annotations"][CEL] == quick["metadata"]["annotations"][CEL]
    parameters = {p["name"]: p["value"] for p in daily["spec"]["params"]}
    assert parameters.pop("push-run") == "daily"
    assert parameters == {p["name"]: p["value"] for p in quick["spec"]["params"]}
    pods = [
        {key: spec[key] for key in ("sidecarSpecs", "stepSpecs", "timeout")}
        for doc in (quick, daily)
        for spec in doc["spec"]["taskRunSpecs"]
        if spec["pipelineTaskName"] == "ci"
    ]
    assert pods[0] == pods[1]
