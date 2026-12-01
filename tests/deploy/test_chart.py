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
        assert {c["name"] for c in spec["containers"]} == {controller}
        assert {c["name"] for c in spec["initContainers"]} == {"tbot"}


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


def tbot(docs: list[dict[str, Any]], controller: str) -> dict[str, Any]:
    (found,) = [c for c in pod(docs, controller)["initContainers"] if c["name"] == "tbot"]
    return dict(found)


@pytest.mark.parametrize("controller", ["gateway", "worker"])
def test_tbot_is_a_native_sidecar_with_the_cluster_join_setup(docs: list[dict[str, Any]], controller: str) -> None:
    spec = pod(docs, controller)
    bot = tbot(docs, controller)
    assert bot["restartPolicy"] == "Always"
    assert bot["args"] == ["start", "--config", "/etc/tbot/tbot.yaml", "--diag-addr", ":4444", "--log-format=json"]
    env = {e["name"]: e["value"] for e in bot["env"]}
    assert env["KUBERNETES_TOKEN_PATH"] == "/var/run/secrets/tokens/token"
    assert env["TBOT_USE_PROXY_ADDR"] == "yes"
    (port,) = bot["ports"]
    assert (port["name"], port["containerPort"]) == ("tbot-diag", 4444)
    assert bot["livenessProbe"]["httpGet"] == {"path": "/livez", "port": "tbot-diag"}
    assert bot["readinessProbe"]["httpGet"] == {"path": "/readyz", "port": "tbot-diag"}
    mounts = {m["mountPath"]: m for m in bot["volumeMounts"]}
    assert mounts["/var/run/secrets/tokens"]["readOnly"] is True
    ca = mounts["/etc/ssl/certs/root-ca.pem"]
    assert ca["subPath"] == "root-ca.pem"
    volumes = {v["name"]: v for v in spec["volumes"]}
    (source,) = volumes[mounts["/var/run/secrets/tokens"]["name"]]["projected"]["sources"]
    token = source["serviceAccountToken"]
    assert token == {"path": "token", "expirationSeconds": 600, "audience": "teleport.example.test"}
    ca_volume = volumes[ca["name"]]["secret"]
    assert ca_volume["secretName"] == "root-ca-pub-cert"
    assert ca_volume["items"] == [{"key": "ca.pem", "path": "root-ca.pem"}]


@pytest.mark.parametrize("controller", ["gateway", "worker"])
def test_tbot_is_locked_down_with_fixed_resources(docs: list[dict[str, Any]], controller: str) -> None:
    bot = tbot(docs, controller)
    expected = {"cpu": "25m", "memory": "64Mi"}
    assert bot["resources"] == {"requests": expected, "limits": expected}
    context = bot["securityContext"]
    assert context["readOnlyRootFilesystem"] is True
    assert context["allowPrivilegeEscalation"] is False
    assert context["capabilities"] == {"drop": ["ALL"]}


@pytest.mark.parametrize("controller", ["gateway", "worker"])
def test_pods_carry_the_network_policy_labels_and_dns_config(docs: list[dict[str, Any]], controller: str) -> None:
    template = deployment(docs, controller)["spec"]["template"]
    labels = template["metadata"]["labels"]
    assert labels["endpoints.netpols.home.arpa/temporal-frontend-client"] == "true"
    assert labels["endpoints.netpols.home.arpa/teleport-bot-client"] == "true"
    assert template["spec"]["dnsConfig"] == {"options": [{"name": "ndots", "value": "1"}]}
    # The selector must not include them: they are not part of the identity.
    selector = deployment(docs, controller)["spec"]["selector"]["matchLabels"]
    assert not any("netpols" in key for key in selector)


def test_app_resources_default_to_memory_request_equal_limit_and_no_cpu_limit(docs: list[dict[str, Any]]) -> None:
    (gateway,) = [c for c in pod(docs, "gateway")["containers"] if c["name"] == "gateway"]
    assert gateway["resources"] == {"requests": {"cpu": "50m", "memory": "256Mi"}, "limits": {"memory": "256Mi"}}
    (worker,) = [c for c in pod(docs, "worker")["containers"] if c["name"] == "worker"]
    assert worker["resources"] == {"requests": {"cpu": "4", "memory": "8Gi"}, "limits": {"memory": "8Gi"}}


def test_app_resources_come_from_values() -> None:
    docs = render("--set", "gateway.resources.cpu=100m", "--set", "worker.resources.memory=16Gi")
    (gateway,) = [c for c in pod(docs, "gateway")["containers"] if c["name"] == "gateway"]
    assert gateway["resources"]["requests"]["cpu"] == "100m"
    (worker,) = [c for c in pod(docs, "worker")["containers"] if c["name"] == "worker"]
    assert worker["resources"]["limits"] == {"memory": "16Gi"}


def test_keda_trigger_scales_on_workflow_and_activity_queues(docs: list[dict[str, Any]]) -> None:
    (scaled,) = [d for d in docs if d["kind"] == "ScaledObject"]
    assert scaled["spec"]["triggers"][0]["metadata"]["queueTypes"] == "workflow,activity"


def test_the_token_audience_is_required() -> None:
    result = subprocess.run(
        [
            "helm",
            "template",
            "insurgency-mapgen",
            str(CHART),
            "-f",
            str(CHART / "ci-values.yaml"),
            "--set",
            "tbot.tokenAudience=",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "tokenAudience" in result.stderr
