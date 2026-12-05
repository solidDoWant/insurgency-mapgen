"""The build service serves Prometheus text the chart's scraper reads."""

from __future__ import annotations

import asyncio
import socket
import urllib.request
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from temporalio.runtime import Runtime

from mapgen.build.gateway import create_app
from mapgen.build.metrics import METRICS_PORT, metrics_runtime
from tests.build.temporal_server import start_test_server
from tests.build.test_gateway import baseline_body

TOKEN = "s3cret-token"


def free_address() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


def scrape(address: str) -> tuple[int, str]:
    with urllib.request.urlopen(f"http://{address}/metrics", timeout=10) as response:
        return response.status, response.read().decode()


def test_the_chart_port_is_the_one_the_runtime_binds_by_default() -> None:
    assert METRICS_PORT == 9090


def test_runtime_serves_prometheus_text_with_recorded_metrics() -> None:
    address = free_address()
    runtime: Runtime = metrics_runtime(address)
    runtime.metric_meter.create_counter("mapgen_probe", "a probe").add(3)
    status, body = scrape(address)
    assert status == 200
    assert "# TYPE mapgen_probe" in body
    assert 'mapgen_probe{service_name="temporal-core-sdk"} 3' in body


def test_gateway_counts_requests_by_route_and_status_and_times_them(tmp_path: Path) -> None:
    address = free_address()
    runtime = metrics_runtime(address)

    async def go() -> None:
        env = await start_test_server()
        async with env, TestClient(TestServer(create_app(env.client, TOKEN, tmp_path, runtime.metric_meter))) as http:
            assert (await http.get("/builds/build-x")).status == 401
            assert (await http.get("/nowhere")).status == 401

    asyncio.run(go())
    _, body = scrape(address)
    assert "mapgen_gateway_requests{" in body
    assert 'route="/builds/{build_id}"' in body
    assert 'status="401"' in body
    assert 'route="unmatched"' in body
    assert "mapgen_gateway_request_seconds" in body


def test_gateway_counts_accepted_builds_by_kind_and_not_refused_ones(tmp_path: Path) -> None:
    address = free_address()
    runtime = metrics_runtime(address)
    auth = {"Authorization": f"Bearer {TOKEN}"}

    async def go() -> None:
        env = await start_test_server()
        async with env, TestClient(TestServer(create_app(env.client, TOKEN, tmp_path, runtime.metric_meter))) as http:
            assert (await http.post("/calibrations", data=b"{}", headers=auth)).status == 400
            assert (await http.post("/baselines", data=baseline_body(), headers=auth)).status == 202

    asyncio.run(go())
    _, body = scrape(address)
    assert 'mapgen_gateway_builds_submitted{kind="baseline"' in body
    assert 'kind="calibrate"' not in body
