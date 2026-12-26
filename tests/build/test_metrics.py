"""The build service serves Prometheus text the chart's scraper reads."""

from __future__ import annotations

import asyncio
import socket
import urllib.request
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from temporalio.client import Client
from temporalio.runtime import Runtime

from mapgen.build.gateway import create_app
from mapgen.build.metrics import METRICS_PORT, metrics_runtime, trace_metrics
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
            assert (await http.post("/baselines", data=b"{}", headers=auth)).status == 400
            assert (await http.post("/baselines", data=baseline_body(), headers=auth)).status == 202

    asyncio.run(go())
    _, body = scrape(address)
    assert 'mapgen_gateway_builds_submitted{kind="baseline"' in body
    assert 'kind="calibrate"' not in body


def closed_at(minute: int | None) -> datetime | None:
    return None if minute is None else datetime(2026, 1, 1, 0, minute, tzinfo=UTC)


class PassHistory:
    """A Temporal client that holds completed ingest passes; its first ``broken`` listings fail."""

    def __init__(self, passes: dict[str, tuple[int | None, dict[str, int]]], broken: int = 0) -> None:
        self.passes = passes
        self.broken = broken
        self.queries: list[str] = []

    async def list_workflows(self, query: str, page_size: int) -> AsyncIterator[Any]:
        self.queries.append(query)
        if self.broken:
            self.broken -= 1
            raise OSError("the server is away")
        for name, (minute, _) in self.passes.items():
            yield SimpleNamespace(id=name, run_id=f"run of {name}", close_time=closed_at(minute))

    def get_workflow_handle(self, workflow_id: str, run_id: str) -> Any:
        assert run_id == f"run of {workflow_id}"

        async def result() -> dict[str, int]:
            return self.passes[workflow_id][1]

        return SimpleNamespace(result=result)


def pass_counts(ingested: int, pending: int, rejected: int) -> dict[str, int]:
    return {"ingested": ingested, "pending": pending, "rejected": rejected, "unprocessed": 0}


async def body_with(address: str, text: str) -> str:
    for _ in range(200):
        _, body = await asyncio.to_thread(scrape, address)
        if text in body:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"{text} never appeared")


def sample(body: str, name: str) -> float:
    (line,) = [line for line in body.splitlines() if line.startswith((f"{name} ", f"{name}{{"))]
    return float(line.rsplit(" ", 1)[1])


def test_trace_gauges_hold_the_newest_pass_and_survive_a_failed_read(tmp_path: Path) -> None:
    address = free_address()
    runtime = metrics_runtime(address)
    history = PassHistory(
        {
            "older": (1, pass_counts(1, 1, 1)),
            "newest": (7, pass_counts(1799, 3, 2)),
            "open": (None, pass_counts(9, 9, 9)),
        },
        broken=1,
    )

    async def go() -> str:
        context = trace_metrics(cast(Client, history), runtime.metric_meter, interval=0.01)
        running = context(web.Application())
        await anext(running)
        try:
            return await body_with(address, "mapgen_trace_last_pass_timestamp_seconds{")
        finally:
            assert await anext(running, None) is None

    body = asyncio.run(go())
    assert sample(body, "mapgen_trace_ingested") == 1799
    assert sample(body, "mapgen_trace_pending") == 3
    assert sample(body, "mapgen_trace_rejected") == 2
    newest_end = datetime(2026, 1, 1, 0, 7, tzinfo=UTC).timestamp()
    assert sample(body, "mapgen_trace_last_pass_timestamp_seconds") == newest_end
    assert history.queries[0] == 'WorkflowType = "IngestTraces" AND ExecutionStatus = "Completed"'


def test_gateway_app_reports_the_trace_gauges(tmp_path: Path) -> None:
    address = free_address()
    runtime = metrics_runtime(address)
    history = PassHistory({"only": (2, pass_counts(5, 0, 1))})

    async def go() -> str:
        app = create_app(cast(Client, history), TOKEN, tmp_path, runtime.metric_meter)
        async with TestClient(TestServer(app)):
            return await body_with(address, "mapgen_trace_ingested{")

    assert sample(asyncio.run(go()), "mapgen_trace_ingested") == 5
