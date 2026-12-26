"""Prometheus metrics of the build service's processes.

Every process creates its Temporal client on a ``Runtime`` that serves
Prometheus text on ``METRICS_PORT``: the SDK's own client, worker and activity metrics, and
the gateway's request counters, which it records through the same runtime's meter. The chart
scrapes that one port on every pod.

The gateway also records the trace ingest's counts, from the result of the newest ingest pass. A
worker cannot: it exits as soon as its pass ends, mostly before a scrape.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from typing import Final

from aiohttp import web
from aiohttp.typedefs import Middleware
from temporalio.client import Client
from temporalio.common import MetricMeter
from temporalio.runtime import PrometheusConfig, Runtime, TelemetryConfig

METRICS_PORT = 9090
METRICS_BIND = f"0.0.0.0:{METRICS_PORT}"  # the pod's scraper reaches it from outside

# POST routes that start a build, and the kind each one starts.
_SUBMIT_ROUTES = {
    "/builds": "build",
    "/baselines": "baseline",
    "/engine-checks": "engine_check",
}
ACCEPTED = 202

TRACE_GAUGES: Final = ("ingested", "pending", "rejected")
TRACE_POLL_SECONDS: Final = 60.0
_PASSES: Final = 'WorkflowType = "IngestTraces" AND ExecutionStatus = "Completed"'
# The server lists closed workflows newest first; a few are read so the choice does not rest on the exact order.
_PASSES_READ: Final = 10

_log = logging.getLogger(__name__)


def metrics_runtime(bind_address: str = METRICS_BIND) -> Runtime:
    """A Temporal runtime that serves its metrics as Prometheus text on ``bind_address``."""
    return Runtime(telemetry=TelemetryConfig(metrics=PrometheusConfig(bind_address=bind_address)))


def request_metrics(meter: MetricMeter) -> Middleware:
    """An aiohttp middleware that counts requests and times them by route and status."""
    requests = meter.create_counter("mapgen_gateway_requests", "Gateway requests by route and status")
    seconds = meter.create_histogram_float(
        "mapgen_gateway_request_seconds", "Gateway request latency by route", unit="s"
    )
    builds = meter.create_counter("mapgen_gateway_builds_submitted", "Builds the gateway accepted, by kind")

    @web.middleware
    async def middleware(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        started = time.monotonic()
        status = 500
        try:
            response = await handler(request)
            status = response.status
            return response
        except web.HTTPException as error:
            status = error.status
            raise
        finally:
            resource = request.match_info.route.resource
            # An unmatched path has no route: one label, so a scanner cannot make unbounded series.
            route = resource.canonical if resource is not None else "unmatched"
            elapsed = time.monotonic() - started
            requests.with_additional_attributes({"route": route, "method": request.method, "status": str(status)}).add(
                1
            )
            seconds.with_additional_attributes({"route": route}).record(elapsed)
            kind = _SUBMIT_ROUTES.get(route) if request.method == "POST" else None
            if kind is not None and status == ACCEPTED:
                builds.with_additional_attributes({"kind": kind}).add(1)

    return middleware


async def _newest_pass(client: Client) -> tuple[datetime, str, str] | None:
    """The close time, workflow id and run id of the newest completed pass."""
    found: list[tuple[datetime, str, str]] = []
    async for execution in client.list_workflows(_PASSES, page_size=_PASSES_READ):
        if execution.close_time is not None:
            found.append((execution.close_time, execution.id, execution.run_id))
        if len(found) == _PASSES_READ:
            break
    return max(found, default=None)


def trace_metrics(
    client: Client, meter: MetricMeter, interval: float = TRACE_POLL_SECONDS
) -> Callable[[web.Application], AsyncIterator[None]]:
    """An aiohttp cleanup context that keeps the trace ingest's gauges at the newest completed pass.

    The gauges appear with the first pass it finds. A later failure keeps the old values, so the
    pass's close time is a gauge too: it shows how old the counts are.
    """
    counts = {name: meter.create_gauge(f"mapgen_trace_{name}", f"Human traces {name}") for name in TRACE_GAUGES}
    closed = meter.create_gauge(
        "mapgen_trace_last_pass_timestamp_seconds", "When the newest completed ingest pass ended, in Unix time"
    )

    async def report() -> None:
        newest = await _newest_pass(client)
        if newest is None:
            return
        close_time, workflow_id, run_id = newest
        result = await client.get_workflow_handle(workflow_id, run_id=run_id).result()
        for name, gauge in counts.items():
            gauge.set(result[name])
        closed.set(int(close_time.timestamp()))

    async def loop() -> None:
        while True:
            try:
                await report()
            except Exception:  # the next poll tries again; the gateway serves builds either way
                _log.warning("could not read the newest trace ingest pass", exc_info=True)
            await asyncio.sleep(interval)

    async def context(_: web.Application) -> AsyncIterator[None]:
        task = asyncio.create_task(loop())
        yield
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    return context
