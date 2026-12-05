"""Prometheus metrics of the build service's processes.

Every process creates its Temporal client on a ``Runtime`` that serves
Prometheus text on ``METRICS_PORT``: the SDK's own client, worker and activity metrics, and
the gateway's request counters, which it records through the same runtime's meter. The chart
scrapes that one port on every pod.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from aiohttp import web
from temporalio.common import MetricMeter
from temporalio.runtime import PrometheusConfig, Runtime, TelemetryConfig

METRICS_PORT = 9090
METRICS_BIND = f"0.0.0.0:{METRICS_PORT}"  # the pod's scraper reaches it from outside

# POST routes that start a build, and the kind each one starts.
_SUBMIT_ROUTES = {
    "/builds": "build",
    "/baselines": "baseline",
    "/engine-checks": "engine_check",
    "/calibrations": "calibrate",
}
ACCEPTED = 202


def metrics_runtime(bind_address: str = METRICS_BIND) -> Runtime:
    """A Temporal runtime that serves its metrics as Prometheus text on ``bind_address``."""
    return Runtime(telemetry=TelemetryConfig(metrics=PrometheusConfig(bind_address=bind_address)))


def request_metrics(meter: MetricMeter) -> web.middleware:  # type: ignore[valid-type]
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
