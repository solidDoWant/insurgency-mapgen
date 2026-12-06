"""The chart's rendered pods, checked on the YAML `helm template` produces."""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML

from mapgen.build import worker

CHART = Path(__file__).resolve().parents[2] / "deploy" / "chart"

CLIENT_VOLUME = "client-windows"
SERVER_VOLUME = "dedicated-server"


CHART_DEPS = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "chart-deps.sh"

# A copy of the chart with the common library fetched into it, so the tests
# never write into the source tree.
_built: dict[str, Path] = {}


@pytest.fixture(scope="module", autouse=True)
def built_chart(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if "chart" not in _built:
        copy = tmp_path_factory.mktemp("chart") / "insurgency-mapgen"
        shutil.copytree(CHART, copy, ignore=shutil.ignore_patterns("charts"))
        fetched = subprocess.run([str(CHART_DEPS), str(copy)], check=False, capture_output=True, text=True)
        if fetched.returncode != 0:
            pytest.fail(f"chart-deps.sh failed ({fetched.returncode}):\n{fetched.stderr}")
        _built["chart"] = copy
    return _built["chart"]


def helm_template(*extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["helm", "template", "insurgency-mapgen", str(_built["chart"]), *extra],
        check=False,
        capture_output=True,
        text=True,
    )


def render(*extra: str) -> list[dict[str, Any]]:
    out = subprocess.run(
        ["helm", "template", "insurgency-mapgen", str(_built["chart"]), "-f", str(CHART / "ci-values.yaml"), *extra],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [doc for doc in YAML(typ="safe").load_all(out) if doc]


def scaled_job(docs: list[dict[str, Any]], suffix: str = "") -> dict[str, Any]:
    (found,) = [
        d for d in docs if d["kind"] == "ScaledJob" and d["metadata"]["name"] == f"insurgency-mapgen-worker{suffix}"
    ]
    return dict(found)


def deployment(docs: list[dict[str, Any]], controller: str) -> dict[str, Any]:
    (found,) = [
        d
        for d in docs
        if d["kind"] == "Deployment" and d["metadata"]["labels"]["app.kubernetes.io/controller"] == controller
    ]
    return dict(found)


def pod(docs: list[dict[str, Any]], controller: str) -> dict[str, Any]:
    if controller == "worker":
        job_spec: dict[str, Any] = scaled_job(docs)["spec"]["jobTargetRef"]["template"]["spec"]
        return job_spec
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


def ephemeral_clone_of(volume: dict[str, Any], claim: str) -> bool:
    source = volume.get("ephemeral", {}).get("volumeClaimTemplate", {}).get("spec", {}).get("dataSource", {})
    return bool(source == {"kind": "PersistentVolumeClaim", "name": claim})


def test_workers_mount_the_client_read_only(docs: list[dict[str, Any]]) -> None:
    spec = pod(docs, "worker")
    assert all(v.get("persistentVolumeClaim", {}).get("claimName") != CLIENT_VOLUME for v in spec["volumes"])
    (volume,) = [v for v in spec["volumes"] if ephemeral_clone_of(v, CLIENT_VOLUME)]
    assert volume["ephemeral"]["volumeClaimTemplate"]["spec"]["accessModes"] == ["ReadWriteOnce"]
    (worker,) = [c for c in spec["containers"] if c["name"] == "worker"]
    (mount,) = [m for m in worker["volumeMounts"] if m["name"] == volume["name"]]
    assert mount["readOnly"] is True


def test_workers_clone_the_server_into_an_ephemeral_volume(docs: list[dict[str, Any]]) -> None:
    spec = pod(docs, "worker")
    (volume,) = [v for v in spec["volumes"] if ephemeral_clone_of(v, SERVER_VOLUME)]
    claim = volume["ephemeral"]["volumeClaimTemplate"]["spec"]
    assert claim["dataSource"] == {"kind": "PersistentVolumeClaim", "name": SERVER_VOLUME}
    assert claim["storageClassName"] == "ssd-replicated-3x"


def test_scaling_follows_the_design(docs: list[dict[str, Any]]) -> None:
    scaled = scaled_job(docs)["spec"]
    assert scaled["maxReplicaCount"] == 2
    assert scaled["pollingInterval"] == 30
    target = scaled["jobTargetRef"]
    assert target["backoffLimit"] == 0
    assert target["ttlSecondsAfterFinished"] == 900
    assert pod(docs, "worker")["terminationGracePeriodSeconds"] == 6600
    assert pod(docs, "worker")["restartPolicy"] == "Never"
    assert deployment(docs, "gateway")["spec"]["replicas"] == 1


def test_scaled_job_rollout_is_gradual_by_default_and_follows_the_value() -> None:
    assert scaled_job(render_defaults("--set", "worker.keda.enabled=true"))["spec"]["rollout"] == {
        "strategy": "gradual"
    }
    docs = render_defaults("--set", "worker.keda.enabled=true", "--set", "worker.keda.rolloutStrategy=default")
    assert scaled_job(docs)["spec"]["rollout"] == {"strategy": "default"}


def test_scaled_job_strategy_is_accurate_by_default_and_follows_the_value() -> None:
    assert scaled_job(render_defaults("--set", "worker.keda.enabled=true"))["spec"]["scalingStrategy"] == {
        "strategy": "accurate"
    }
    docs = render_defaults("--set", "worker.keda.enabled=true", "--set", "worker.scalingStrategy=eager")
    assert scaled_job(docs)["spec"]["scalingStrategy"] == {"strategy": "eager"}


def test_the_worker_is_a_scaled_job_not_a_deployment_or_scaled_object(docs: list[dict[str, Any]]) -> None:
    kinds = [(d["kind"], d["metadata"]["name"]) for d in docs]
    assert ("Deployment", "insurgency-mapgen-worker") not in kinds
    assert not [k for k, _ in kinds if k in {"ScaledObject", "Job"}]
    assert ("ScaledJob", "insurgency-mapgen-worker") in kinds


def test_scaled_job_pod_spec_equals_the_worker_deployment_pod_spec(docs: list[dict[str, Any]]) -> None:
    # Rendered with KEDA off, the worker is the Deployment it used to be.
    old = render("--set", "worker.keda.enabled=false")
    old_spec = dict(deployment(old, "worker")["spec"]["template"]["spec"])
    new_spec = dict(pod(docs, "worker"))
    assert new_spec.pop("restartPolicy") == "Never"
    old_spec.pop("restartPolicy", None)
    # Only the idle exit differs: a fixed Deployment must never exit when idle.
    (old_worker,) = [c for c in old_spec["containers"] if c["name"] == "worker"]
    assert old_worker["env"].pop()["name"] == "MAPGEN_WORKER_IDLE_EXIT_AFTER"
    assert new_spec == old_spec


def test_scaled_job_keeps_the_worker_labels_and_pod_labels(docs: list[dict[str, Any]]) -> None:
    job = scaled_job(docs)
    assert job["metadata"]["labels"]["app.kubernetes.io/controller"] == "worker"
    labels = job["spec"]["jobTargetRef"]["template"]["metadata"]["labels"]
    assert labels["app.kubernetes.io/controller"] == "worker"
    assert labels["endpoints.netpols.home.arpa/temporal-frontend-client"] == "true"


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
    # charts/ holds the fetched library, which is not ours and not in git.
    for path in CHART.rglob("*"):
        if path.is_file() and "charts" not in path.relative_to(CHART).parts:
            text = path.read_text(encoding="utf-8").lower()
            assert "steam-home" not in text, path
            assert "steam_login" not in text, path


def test_schema_rejects_a_value_outside_the_contract() -> None:
    result = helm_template("--set", "unexpected=1")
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
def test_app_waits_for_tbot_to_write_the_jwt(docs: list[dict[str, Any]], controller: str) -> None:
    probe = tbot(docs, controller)["startupProbe"]
    assert probe["httpGet"] == {"path": "/readyz", "port": "tbot-diag"}
    assert probe["periodSeconds"] * probe["failureThreshold"] >= 60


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
    template = (
        scaled_job(docs)["spec"]["jobTargetRef"]["template"]
        if controller == "worker"
        else deployment(docs, controller)["spec"]["template"]
    )
    labels = template["metadata"]["labels"]
    assert labels["endpoints.netpols.home.arpa/temporal-frontend-client"] == "true"
    assert labels["endpoints.netpols.home.arpa/teleport-bot-client"] == "true"
    assert template["spec"]["dnsConfig"] == {"options": [{"name": "ndots", "value": "1"}]}
    if controller == "gateway":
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
    trigger = scaled_job(docs)["spec"]["triggers"][0]
    assert trigger["metadata"]["queueTypes"] == "workflow,activity"
    assert trigger["metadata"]["taskQueue"] == "mapgen-build"


def test_the_token_audience_is_required_with_tbot() -> None:
    result = helm_template("-f", str(CHART / "ci-values.yaml"), "--set", "tbot.tokenAudience=")
    assert result.returncode != 0
    assert "tokenAudience" in result.stderr


def labels_of(docs: list[dict[str, Any]], kind: str, name: str) -> dict[str, str]:
    (found,) = [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]
    labels: dict[str, str] = found["metadata"]["labels"]
    return labels


def test_object_names_and_identity_labels_stay_what_the_cluster_refers_to(docs: list[dict[str, Any]]) -> None:
    # The names, labels, volumes, mount paths and variables of the chart before
    # it moved onto the common library; the cluster's release depends on them.
    names = {(d["kind"], d["metadata"]["name"]) for d in docs}
    assert names >= {
        ("ServiceAccount", "insurgency-mapgen"),
        ("Service", "insurgency-mapgen-gateway"),
        ("Deployment", "insurgency-mapgen-gateway"),
        ("TriggerAuthentication", "insurgency-mapgen-worker"),
        ("ScaledJob", "insurgency-mapgen-worker"),
    }
    identity = {"app.kubernetes.io/name": "insurgency-mapgen", "app.kubernetes.io/instance": "insurgency-mapgen"}
    assert labels_of(docs, "ServiceAccount", "insurgency-mapgen").items() >= identity.items()
    (service,) = [d for d in docs if d["kind"] == "Service"]
    assert service["spec"]["selector"] == {**identity, "app.kubernetes.io/controller": "gateway"}
    assert labels_of(docs, "Service", "insurgency-mapgen-gateway")["app.kubernetes.io/controller"] == "gateway"
    for controller in ("gateway", "worker"):
        selector = {**identity, "app.kubernetes.io/controller": controller}
        if controller == "worker":
            found = scaled_job(docs)
            template = found["spec"]["jobTargetRef"]["template"]
        else:
            found = deployment(docs, controller)
            assert found["spec"]["selector"]["matchLabels"] == selector
            template = found["spec"]["template"]
        assert found["metadata"]["labels"].items() >= selector.items()
        assert template["metadata"]["labels"].items() >= selector.items()


EXPECTED_MOUNTS = {
    "gateway": {
        "volumes": {"artifacts", "gateway-token", "root-ca", "tbot-config", "tbot-token", "teleport-jwt"},
        "tbot": {"/etc/ssl/certs/root-ca.pem", "/etc/tbot", "/var/run/secrets/tokens", "/var/run/teleport/jwt"},
        "app": {"/artifacts", "/var/run/mapgen/token", "/var/run/teleport/jwt"},
        "env": [
            "TEMPORAL_ADDRESS",
            "TEMPORAL_NAMESPACE",
            "TEMPORAL_TASK_QUEUE",
            "MAPGEN_BUILDER_TAG",
            "TEMPORAL_API_KEY",
            "TEMPORAL_TLS",
            "TEMPORAL_TLS_CA_CERT",
            "MAPGEN_GATEWAY_PORT",
            "MAPGEN_GATEWAY_TOKEN_FILE",
        ],
    },
    "worker": {
        "volumes": {"artifacts", "client-windows", "root-ca", "server", "tbot-config", "tbot-token", "teleport-jwt"},
        "tbot": {"/etc/ssl/certs/root-ca.pem", "/etc/tbot", "/var/run/secrets/tokens", "/var/run/teleport/jwt"},
        "app": {"/artifacts", "/game/client", "/game/server", "/var/run/teleport/jwt"},
        "env": [
            "TEMPORAL_ADDRESS",
            "TEMPORAL_NAMESPACE",
            "TEMPORAL_TASK_QUEUE",
            "MAPGEN_BUILDER_TAG",
            "TEMPORAL_API_KEY",
            "TEMPORAL_TLS",
            "TEMPORAL_TLS_CA_CERT",
        ],
    },
}


@pytest.mark.parametrize("controller", ["gateway", "worker"])
def test_volumes_mount_paths_and_variables_stay_what_the_image_reads(
    docs: list[dict[str, Any]], controller: str
) -> None:
    expected = EXPECTED_MOUNTS[controller]
    spec = pod(docs, controller)
    assert {v["name"] for v in spec["volumes"]} == expected["volumes"]
    (app,) = [c for c in spec["containers"] if c["name"] == controller]
    assert {m["mountPath"] for m in app["volumeMounts"]} == expected["app"]
    assert [e["name"] for e in app["env"]] == expected["env"]
    assert {m["mountPath"] for m in tbot(docs, controller)["volumeMounts"]} == expected["tbot"]
    claims = {v["persistentVolumeClaim"]["claimName"] for v in spec["volumes"] if "persistentVolumeClaim" in v}
    assert "build-artifacts" in claims


def test_gateway_route_attaches_to_the_internal_gateway_with_the_release_hostname() -> None:
    docs = render(
        "--api-versions",
        "gateway.networking.k8s.io/v1/HTTPRoute",
        "--set",
        "route.hostnames[0]=mapgen.example.test",
    )
    (route,) = [d for d in docs if d["kind"] == "HTTPRoute"]
    assert route["apiVersion"] == "gateway.networking.k8s.io/v1"
    assert route["spec"]["hostnames"] == ["mapgen.example.test"]
    (parent,) = route["spec"]["parentRefs"]
    assert (parent["name"], parent["namespace"]) == ("internal-gateway", "networking")
    (rule,) = route["spec"]["rules"]
    (backend,) = rule["backendRefs"]
    assert (backend["kind"], backend["name"], backend["port"]) == ("Service", "insurgency-mapgen-gateway", 8080)


def test_pod_monitor_scrapes_the_metrics_port_of_both_controllers(docs: list[dict[str, Any]]) -> None:
    (monitor,) = [d for d in docs if d["kind"] == "PodMonitor"]
    assert monitor["spec"]["podMetricsEndpoints"] == [{"port": "metrics"}]
    selector = monitor["spec"]["selector"]["matchLabels"]
    for controller in ("gateway", "worker"):
        template = (
            scaled_job(docs)["spec"]["jobTargetRef"]["template"]
            if controller == "worker"
            else deployment(docs, controller)["spec"]["template"]
        )
        pod_labels = template["metadata"]["labels"]
        assert selector.items() <= pod_labels.items()
        (app,) = [c for c in pod(docs, controller)["containers"] if c["name"] == controller]
        assert {"name": "metrics", "containerPort": 9090} in app["ports"]


GENERIC_IMAGE = ("--set", "image.repository=ghcr.io/example/builder", "--set", "image.tag=sha-0123456789ab")


def render_defaults(*extra: str) -> list[dict[str, Any]]:
    out = subprocess.run(
        ["helm", "template", "insurgency-mapgen", str(_built["chart"]), *GENERIC_IMAGE, *extra],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [doc for doc in YAML(typ="safe").load_all(out) if doc]


def test_defaults_render_nothing_specific_to_one_cluster() -> None:
    docs = render_defaults()
    text = json.dumps(docs)
    for word in ("home.arpa", "ssd-replicated-3x", "harbor-pull", "root-ca-pub-cert", "internal-gateway", "tbot"):
        assert word not in text
    assert {d["kind"] for d in docs} == {"ServiceAccount", "Service", "Deployment"}  # no KEDA: a fixed worker
    env = {
        e["name"]: e.get("value")
        for e in deployment(docs, "worker")["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["TEMPORAL_ADDRESS"] == "localhost:7233"
    assert env["TEMPORAL_NAMESPACE"] == "default"
    assert env["TEMPORAL_TLS"] == "false"
    assert "TEMPORAL_API_KEY" not in env
    assert "initContainers" not in deployment(docs, "worker")["spec"]["template"]["spec"]
    assert "imagePullSecrets" not in pod(docs, "gateway")


def test_without_keda_the_worker_has_a_fixed_replica_count_and_never_exits_idle() -> None:
    docs = render_defaults("--set", "worker.replicas=3")
    assert deployment(docs, "worker")["spec"]["replicas"] == 3
    env = {
        e["name"]: e.get("value")
        for e in deployment(docs, "worker")["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["MAPGEN_WORKER_IDLE_EXIT_AFTER"] == "0"


def test_default_storage_class_is_left_unset_and_a_value_sets_it() -> None:
    (volume,) = [
        v
        for v in pod(render_defaults("--set", "worker.keda.enabled=true"), "worker")["volumes"]
        if ephemeral_clone_of(v, SERVER_VOLUME)
    ]
    assert "storageClassName" not in volume["ephemeral"]["volumeClaimTemplate"]["spec"]
    docs = render_defaults("--set", "volumes.serverStorageClass=fast")
    (volume,) = [
        v
        for v in deployment(docs, "worker")["spec"]["template"]["spec"]["volumes"]
        if ephemeral_clone_of(v, SERVER_VOLUME)
    ]
    assert volume["ephemeral"]["volumeClaimTemplate"]["spec"]["storageClassName"] == "fast"


def test_pod_labels_and_annotations_come_from_values() -> None:
    docs = render_defaults("--set", "podLabels.team=a", "--set", "podAnnotations.note=b")
    for controller in ("gateway", "worker"):
        meta = deployment(docs, controller)["spec"]["template"]["metadata"]
        assert meta["labels"]["team"] == "a"
        assert meta["annotations"] == {"note": "b"}


def test_api_key_takes_a_secret_reference() -> None:
    docs = render_defaults(
        "--set", "config.temporal.apiKey.secretKeyRef.name=s", "--set", "config.temporal.apiKey.secretKeyRef.key=k"
    )
    env = {e["name"]: e for e in pod(docs, "gateway")["containers"][0]["env"]}
    assert env["TEMPORAL_API_KEY"]["valueFrom"]["secretKeyRef"] == {"name": "s", "key": "k"}


def test_route_and_pod_monitor_render_only_when_enabled() -> None:
    docs = render_defaults(
        "--api-versions", "gateway.networking.k8s.io/v1/HTTPRoute",
        "--set", "route.enabled=true", "--set", "route.parentRefs[0].name=gw",
        "--set", "metrics.podMonitor.enabled=true",
    )  # fmt: skip
    kinds = {d["kind"] for d in docs}
    assert {"HTTPRoute", "PodMonitor"} <= kinds
    (route,) = [d for d in docs if d["kind"] == "HTTPRoute"]
    assert route["spec"]["parentRefs"][0]["name"] == "gw"


def test_keda_without_secrets_renders_a_scaled_job_with_no_authentication() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true")
    assert "authenticationRef" not in scaled_job(docs)["spec"]["triggers"][0]
    assert not [d for d in docs if d["kind"] == "TriggerAuthentication"]
    assert "ScaledObject" not in {d["kind"] for d in docs}


def test_gateway_rolls_out_surge_first_and_the_worker_keeps_its_strategy(docs: list[dict[str, Any]]) -> None:
    gateway = deployment(docs, "gateway")["spec"]["strategy"]
    assert gateway["type"] == "RollingUpdate"
    assert gateway["rollingUpdate"] == {"maxUnavailable": 0, "maxSurge": 1}
    fixed = render("--set", "worker.keda.enabled=false")
    assert deployment(fixed, "worker")["spec"]["strategy"]["type"] == "RollingUpdate"
    assert "rollingUpdate" not in deployment(fixed, "worker")["spec"]["strategy"]


def test_gateway_is_ready_only_when_its_health_check_passes_and_it_drains_before_stopping(
    docs: list[dict[str, Any]],
) -> None:
    (container,) = [c for c in pod(docs, "gateway")["containers"] if c["name"] == "gateway"]
    assert container["readinessProbe"]["httpGet"] == {"path": "/healthz", "port": "http"}
    assert container["lifecycle"]["preStop"]["sleep"]["seconds"] > 0


@pytest.mark.parametrize("controller", ["gateway", "worker"])
def test_both_pods_get_the_builder_image_tag(controller: str) -> None:
    spec = pod(render("--set", "image.tag=sha-0123456789ab"), controller)
    (app,) = [c for c in spec["containers"] if c["name"] == controller]
    assert {e["name"]: e.get("value") for e in app["env"]}["MAPGEN_BUILDER_TAG"] == "sha-0123456789ab"


def test_baselines_and_engine_checks_have_their_own_capped_worker_groups() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true")
    groups = {}
    for suffix in ("", "-baseline", "-engine-check"):
        job = scaled_job(docs, suffix)
        (container,) = job["spec"]["jobTargetRef"]["template"]["spec"]["containers"]
        env = {e["name"]: e.get("value") for e in container["env"]}
        trigger = job["spec"]["triggers"][0]["metadata"]["taskQueue"]
        assert env["TEMPORAL_TASK_QUEUE"] == trigger
        groups[trigger] = job["spec"]["maxReplicaCount"]
    assert groups == {"mapgen-build": 2, "mapgen-build-baseline": 4, "mapgen-build-engine-check": 1}


def test_the_baseline_cap_and_engine_check_slots_are_values() -> None:
    docs = render_defaults(
        "--set",
        "worker.keda.enabled=true",
        "--set",
        "worker.baselineMaxReplicas=3",
        "--set",
        "worker.engineCheckMaxReplicas=2",
    )
    assert scaled_job(docs, "-baseline")["spec"]["maxReplicaCount"] == 3
    assert scaled_job(docs, "-engine-check")["spec"]["maxReplicaCount"] == 2


def test_without_keda_one_queue_serves_every_workflow() -> None:
    docs = render_defaults()
    assert not [d for d in docs if d["kind"] == "ScaledJob"]
    (gateway,) = [c for c in pod(docs, "gateway")["containers"] if c["name"] == "gateway"]
    assert {"name": "MAPGEN_SINGLE_QUEUE", "value": "1"} in gateway["env"]


def worker_env(docs: list[dict[str, Any]], suffix: str) -> dict[str, str | None]:
    (container,) = scaled_job(docs, suffix)["spec"]["jobTargetRef"]["template"]["spec"]["containers"]
    return {e["name"]: e.get("value") for e in container["env"]}


def test_each_worker_group_gets_its_own_idle_exit() -> None:
    docs = render_defaults(
        "--set",
        "worker.keda.enabled=true",
        "--set",
        "worker.idleExitSeconds=100",
        "--set",
        "worker.baselineIdleExitSeconds=200",
        "--set",
        "worker.engineCheckIdleExitSeconds=30",
    )
    assert worker_env(docs, "")["MAPGEN_WORKER_IDLE_EXIT_AFTER"] == "100"
    assert worker_env(docs, "-baseline")["MAPGEN_WORKER_IDLE_EXIT_AFTER"] == "200"
    assert worker_env(docs, "-engine-check")["MAPGEN_WORKER_IDLE_EXIT_AFTER"] == "30"


def test_an_unset_idle_exit_renders_nothing_and_zero_is_kept() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true", "--set", "worker.engineCheckIdleExitSeconds=0")
    assert "MAPGEN_WORKER_IDLE_EXIT_AFTER" not in worker_env(docs, "")
    assert "MAPGEN_WORKER_IDLE_EXIT_AFTER" not in worker_env(docs, "-baseline")
    assert worker_env(docs, "-engine-check")["MAPGEN_WORKER_IDLE_EXIT_AFTER"] == "0"


def test_the_deployment_keeps_idle_exit_off_whatever_the_pool_values() -> None:
    docs = render_defaults("--set", "worker.engineCheckIdleExitSeconds=30", "--set", "worker.idleExitSeconds=50")
    (container,) = [
        c for c in deployment(docs, "worker")["spec"]["template"]["spec"]["containers"] if c["name"] == "worker"
    ]
    values = [e["value"] for e in container["env"] if e["name"] == "MAPGEN_WORKER_IDLE_EXIT_AFTER"]
    assert values == ["0"]


def test_min_replica_count_follows_each_pool_value_and_defaults_to_zero() -> None:
    default = render_defaults("--set", "worker.keda.enabled=true")
    assert [scaled_job(default, s)["spec"]["minReplicaCount"] for s in ("", "-baseline", "-engine-check")] == [0, 0, 0]
    docs = render_defaults(
        "--set",
        "worker.keda.enabled=true",
        "--set",
        "worker.minReplicas=1",
        "--set",
        "worker.baselineMinReplicas=2",
        "--set",
        "worker.engineCheckMinReplicas=1",
    )
    assert [scaled_job(docs, s)["spec"]["minReplicaCount"] for s in ("", "-baseline", "-engine-check")] == [1, 2, 1]


def calibrate_pod(*extra: str) -> dict[str, Any]:
    docs = render_defaults("--set", "worker.keda.enabled=true", *extra)
    job = scaled_job(docs, "-calibrate")
    spec: dict[str, Any] = job["spec"]["jobTargetRef"]["template"]["spec"]
    return spec


def test_calibration_has_its_own_capped_worker_group_on_its_own_queue() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true")
    job = scaled_job(docs, "-calibrate")
    assert job["spec"]["maxReplicaCount"] == 1
    assert job["spec"]["minReplicaCount"] == 0
    assert job["spec"]["triggers"][0]["metadata"]["taskQueue"] == "mapgen-build-calibrate"
    assert worker_env(docs, "-calibrate")["TEMPORAL_TASK_QUEUE"] == "mapgen-build-calibrate"
    # No other group polls the calibration queue.
    for suffix in ("", "-baseline", "-engine-check"):
        assert worker_env(docs, suffix)["TEMPORAL_TASK_QUEUE"] != "mapgen-build-calibrate"


def test_the_calibration_pod_asks_for_its_own_cpu_and_memory_and_the_others_keep_theirs() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true")
    (container,) = calibrate_pod()["containers"]
    assert container["resources"] == {
        "requests": {"cpu": "16", "memory": "16Gi"},
        "limits": {"memory": "16Gi"},
    }
    (other,) = scaled_job(docs, "-baseline")["spec"]["jobTargetRef"]["template"]["spec"]["containers"]
    assert other["resources"]["requests"] == {"cpu": "4", "memory": "8Gi"}
    sized = calibrate_pod("--set", "worker.calibrateResources.cpu=8", "--set", "worker.calibrateResources.memory=12Gi")
    assert sized["containers"][0]["resources"]["requests"] == {"cpu": "8", "memory": "12Gi"}


def test_baseline_pods_use_baseline_resources_when_set_and_the_general_size_otherwise() -> None:
    def resources(docs: list[dict[str, Any]], suffix: str) -> dict[str, Any]:
        (container,) = scaled_job(docs, suffix)["spec"]["jobTargetRef"]["template"]["spec"]["containers"]
        result: dict[str, Any] = container["resources"]
        return result

    plain = render_defaults("--set", "worker.keda.enabled=true")
    assert resources(plain, "-baseline") == resources(plain, "")
    sized = render_defaults(
        "--set",
        "worker.keda.enabled=true",
        "--set",
        "worker.baselineResources.cpu=6",
        "--set",
        "worker.baselineResources.memory=12Gi",
    )
    assert resources(sized, "-baseline") == {"requests": {"cpu": "6", "memory": "12Gi"}, "limits": {"memory": "12Gi"}}
    assert resources(sized, "") == resources(plain, "")
    assert resources(sized, "-engine-check") == resources(plain, "")
    assert resources(sized, "-calibrate") == resources(plain, "-calibrate")


def test_the_calibration_pod_clones_no_game_volume() -> None:
    spec = calibrate_pod()
    text = json.dumps(spec)
    assert CLIENT_VOLUME not in text
    assert SERVER_VOLUME not in text
    assert all("ephemeral" not in v for v in spec["volumes"])
    assert {v["name"] for v in spec["volumes"]} >= {"artifacts"}
    mounts = {m["mountPath"] for c in spec["containers"] for m in c.get("volumeMounts", [])}
    assert "/artifacts" in mounts
    assert not any(path.startswith("/game") for path in mounts)


def test_the_corpus_claim_is_mounted_read_only_in_the_calibration_pod_only() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true", "--set", "volumes.corpus=official-corpus")
    spec = scaled_job(docs, "-calibrate")["spec"]["jobTargetRef"]["template"]["spec"]
    (volume,) = [v for v in spec["volumes"] if v["name"] == "corpus"]
    assert volume["persistentVolumeClaim"] == {"claimName": "official-corpus", "readOnly": True}
    (container,) = spec["containers"]
    assert {"name": "corpus", "mountPath": "/corpus", "readOnly": True} in container["volumeMounts"]
    assert worker_env(docs, "-calibrate")["MAPGEN_CORPUS"] == "/corpus"
    assert "corpus" not in json.dumps(scaled_job(docs, "-baseline"))
    assert "MAPGEN_CORPUS" not in worker_env(render_defaults("--set", "worker.keda.enabled=true"), "-calibrate")


def test_the_sim_cache_claim_is_mounted_read_write_in_the_calibration_pod_only() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true", "--set", "volumes.simCache=sim-maps")
    spec = scaled_job(docs, "-calibrate")["spec"]["jobTargetRef"]["template"]["spec"]
    (volume,) = [v for v in spec["volumes"] if v["name"] == "sim-cache"]
    assert volume["persistentVolumeClaim"] == {"claimName": "sim-maps"}
    (container,) = spec["containers"]
    assert {"name": "sim-cache", "mountPath": "/sim-cache"} in container["volumeMounts"]
    assert worker_env(docs, "-calibrate")["MAPGEN_SIM_CACHE"] == "/sim-cache"
    assert "sim-cache" not in json.dumps(scaled_job(docs, "-baseline"))
    plain = render_defaults("--set", "worker.keda.enabled=true")
    assert "MAPGEN_SIM_CACHE" not in worker_env(plain, "-calibrate")
    assert "sim-cache" not in json.dumps(scaled_job(plain, "-calibrate"))


def test_the_jax_cache_folder_is_on_the_sim_cache_claim_only_when_the_claim_is_set() -> None:
    docs = render_defaults("--set", "worker.keda.enabled=true", "--set", "volumes.simCache=sim-maps")
    assert worker_env(docs, "-calibrate")["MAPGEN_JAX_CACHE"] == "/sim-cache/jax"
    assert "MAPGEN_JAX_CACHE" not in worker_env(docs, "-baseline")
    plain = render_defaults("--set", "worker.keda.enabled=true")
    assert "MAPGEN_JAX_CACHE" not in worker_env(plain, "-calibrate")


@pytest.mark.parametrize("controller", ["gateway", "worker"])
def test_only_containers_that_serve_metrics_declare_the_metrics_port(
    docs: list[dict[str, Any]], controller: str
) -> None:

    serving = {"gateway": worker.run_gateway, "worker": worker.run_worker}
    spec = pod(docs, controller)
    for container in [*spec.get("initContainers", []), *spec["containers"]]:
        declared = [p for p in container.get("ports", []) if p["name"] == "metrics" or p["containerPort"] == 9090]
        if not declared:
            continue
        (role,) = container["args"]
        assert role in serving, f"{container['name']} declares a metrics port but runs {role!r}"
        assert "metrics_runtime(" in inspect.getsource(serving[role])


TRACE_SETS = (
    "--set",
    "worker.keda.enabled=true",
    "--set",
    "traces.bucket=tug2-traces",
    "--set",
    "traces.endpoint=https://s3.example.test",
    "--set",
    "traces.credentialsSecret=tug2-traces-bucket",
)


def test_trace_values_become_worker_environment_from_the_secret() -> None:
    docs = render_defaults(*TRACE_SETS, "--set", "traces.prefix=v3/", "--set", "traces.ingestMinutes=10")
    for suffix in ("", "-baseline", "-engine-check"):
        (container,) = scaled_job(docs, suffix)["spec"]["jobTargetRef"]["template"]["spec"]["containers"]
        env = {e["name"]: e for e in container["env"]}
        assert env["MAPGEN_TRACE_BUCKET"]["value"] == "tug2-traces"
        assert env["MAPGEN_TRACE_ENDPOINT"]["value"] == "https://s3.example.test"
        assert env["MAPGEN_TRACE_PREFIX"]["value"] == "v3/"
        assert env["MAPGEN_TRACE_INGEST_MINUTES"]["value"] == "10"
        for key in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
            assert env[key]["valueFrom"]["secretKeyRef"] == {"name": "tug2-traces-bucket", "key": key}


def test_trace_optional_values_render_nothing_when_unset() -> None:
    env = worker_env(render_defaults(*TRACE_SETS), "")
    assert "MAPGEN_TRACE_PREFIX" not in env
    assert "MAPGEN_TRACE_INGEST_MINUTES" not in env


def test_without_a_trace_bucket_no_trace_variable_renders() -> None:
    docs = render_defaults(
        "--set", "worker.keda.enabled=true", "--set", "traces.credentialsSecret=s", "--set", "traces.endpoint=https://x"
    )
    text = json.dumps(docs) + json.dumps(render_defaults())
    for name in ("MAPGEN_TRACE_", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        assert name not in text


def test_trace_environment_reaches_the_worker_deployment_without_keda() -> None:
    docs = render_defaults("--set", "traces.bucket=b")
    (dep,) = [
        d
        for d in docs
        if d["kind"] == "Deployment" and d["metadata"]["labels"]["app.kubernetes.io/controller"] == "worker"
    ]
    env = {e["name"] for e in dep["spec"]["template"]["spec"]["containers"][0]["env"]}
    assert "MAPGEN_TRACE_BUCKET" in env
