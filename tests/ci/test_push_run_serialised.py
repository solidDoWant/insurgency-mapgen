"""The master push run's CI pod may not share the cluster with another one."""

from pathlib import Path

import yaml  # type: ignore[import-untyped]

PUSH = Path(__file__).resolve().parents[2] / ".tekton" / "push.yaml"


def test_push_ci_pod_excludes_other_push_pods_on_every_node() -> None:
    doc = yaml.safe_load(PUSH.read_text())
    (spec,) = [t for t in doc["spec"]["taskRunSpecs"] if t["pipelineTaskName"] == "ci"]
    terms = spec["podTemplate"]["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    cluster_wide = [
        t
        for t in terms
        if t["topologyKey"] == "kubernetes.io/os"
        and t["labelSelector"]["matchLabels"].get("pipelinesascode.tekton.dev/event-type") == "push"
    ]
    assert len(cluster_wide) == 1
