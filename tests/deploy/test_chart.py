"""The chart's rendered pods, checked on the YAML `helm template` produces."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

CHART = Path(__file__).resolve().parents[2] / "deploy" / "chart"

CLIENT_VOLUME = "client-windows"
SERVER_VOLUME = "dedicated-server"


def render(*extra: str) -> list[dict[str, Any]]:
    out = subprocess.run(
        ["helm", "template", "insurgency-mapgen", str(CHART), "-f", str(CHART / "ci-values.yaml"), *extra],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [doc for doc in YAML(typ="safe").load_all(out) if doc]


def deployment(docs: list[dict[str, Any]], controller: str) -> dict[str, Any]:
    (found,) = [
        d
        for d in docs
        if d["kind"] == "Deployment" and d["metadata"]["labels"]["app.kubernetes.io/controller"] == controller
    ]
    return dict(found)


def pod(docs: list[dict[str, Any]], controller: str) -> dict[str, Any]:
    spec: dict[str, Any] = deployment(docs, controller)["spec"]["template"]["spec"]
    return spec


@pytest.fixture(scope="module")
def docs() -> list[dict[str, Any]]:
    return render()


def test_gateway_mounts_no_game_file_volume(docs: list[dict[str, Any]]) -> None:
    spec = pod(docs, "gateway")
    assert {v["name"] for v in spec["volumes"]} >= {"artifacts"}
    text = json.dumps(spec)
    assert CLIENT_VOLUME not in text
    assert SERVER_VOLUME not in text
    assert all("ephemeral" not in v for v in spec["volumes"])
    mounts = {m["mountPath"] for c in spec["containers"] for m in c["volumeMounts"]}
    assert not any(path.startswith("/game") for path in mounts)


def test_workers_mount_the_client_read_only(docs: list[dict[str, Any]]) -> None:
    spec = pod(docs, "worker")
    (volume,) = [v for v in spec["volumes"] if v.get("persistentVolumeClaim", {}).get("claimName") == CLIENT_VOLUME]
    assert volume["persistentVolumeClaim"]["readOnly"] is True
    (worker,) = [c for c in spec["containers"] if c["name"] == "worker"]
    (mount,) = [m for m in worker["volumeMounts"] if m["name"] == volume["name"]]
    assert mount["readOnly"] is True


def test_workers_clone_the_server_into_an_ephemeral_volume(docs: list[dict[str, Any]]) -> None:
    spec = pod(docs, "worker")
    (volume,) = [v for v in spec["volumes"] if "ephemeral" in v]
    claim = volume["ephemeral"]["volumeClaimTemplate"]["spec"]
    assert claim["dataSource"] == {"kind": "PersistentVolumeClaim", "name": SERVER_VOLUME}
    assert claim["storageClassName"] == "ssd-replicated-3x"


def test_scaling_follows_the_design(docs: list[dict[str, Any]]) -> None:
    (scaled,) = [d for d in docs if d["kind"] == "ScaledObject"]
    assert scaled["spec"]["minReplicaCount"] == 0
    assert scaled["spec"]["maxReplicaCount"] == 2
    assert scaled["spec"]["cooldownPeriod"] == 900
    assert scaled["spec"]["scaleTargetRef"]["name"] == "insurgency-mapgen-worker"
    assert pod(docs, "worker")["terminationGracePeriodSeconds"] == 6600
    gateway = deployment(docs, "gateway")["spec"]
    assert gateway["replicas"] == 1
    assert "replicas" not in deployment(docs, "worker")["spec"]


def test_fixed_names_and_ports(docs: list[dict[str, Any]]) -> None:
    assert {d["metadata"]["name"] for d in docs if d["kind"] == "ServiceAccount"} == {"insurgency-mapgen"}
    (service,) = [d for d in docs if d["kind"] == "Service"]
    assert service["metadata"]["name"] == "insurgency-mapgen-gateway"
    assert service["spec"]["ports"][0]["port"] == 8080
    for controller in ("gateway", "worker"):
        spec = pod(docs, controller)
        assert spec["serviceAccountName"] == "insurgency-mapgen"
        (main,) = [c for c in spec["containers"] if c["name"] == controller]
        ports = {p["name"]: p["containerPort"] for p in main["ports"]}
        assert ports["health"] == 8081
        assert ports["metrics"] == 9090
        assert {c["name"] for c in spec["containers"]} == {controller, "tbot"}


def test_the_chart_holds_no_steam_login_or_game_content() -> None:
    for path in CHART.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8").lower()
            assert "steam-home" not in text, path
            assert "steam_login" not in text, path


def test_schema_rejects_a_value_outside_the_contract() -> None:
    result = subprocess.run(
        ["helm", "template", "insurgency-mapgen", str(CHART), "--set", "unexpected=1"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "unexpected" in result.stderr
