"""The build service's processes: the Temporal worker (default) and the HTTP gateway.

``python -m mapgen.build.worker [worker|gateway]``. Both read the chart's
``TEMPORAL_*`` environment. The worker runs one activity at a time, because
the game server needs the pod's CPUs, so it does not poll while one runs. On SIGTERM it stops polling and finishes
the activity it runs. A worker takes one activity: when it ends, the worker shuts down
and exits 0. Nothing but SIGTERM shuts a worker down while an activity runs, because the
graceful shutdown timeout would cancel that activity, so the next activity runs on a fresh Job
with the current image. The build's files live on the shared artifacts volume, which the
next Job sees. After ``MAPGEN_WORKER_IDLE_EXIT_AFTER`` seconds (default
300; 0 turns it off) with no activity running, the worker stops the same way and
exits 0, which ends its Job.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import timedelta
from pathlib import Path

from aiohttp import web
from temporalio.client import Client
from temporalio.runtime import Runtime
from temporalio.service import TLSConfig
from temporalio.worker import (
    ActivityInboundInterceptor,
    ExecuteActivityInput,
    Interceptor,
    Worker,
)

from mapgen.build.activities import BuildActivities
from mapgen.build.gateway import PORT as GATEWAY_PORT
from mapgen.build.gateway import serve
from mapgen.build.ingest_schedule import IngestActivities, ensure_schedule
from mapgen.build.metrics import metrics_runtime
from mapgen.build.models import TASK_QUEUE
from mapgen.build.workflow import Baseline, BuildMap, EngineCheck, IngestTraces
from mapgen.workerpool import keep_little_heap

HEALTH_PORT = 8081
# Just under the chart's terminationGracePeriodSeconds, which is longer than the longest playtest.
GRACEFUL_SHUTDOWN = timedelta(seconds=6600 - 60)
API_KEY_REFRESH_SECONDS = 60.0
IDLE_EXIT_DEFAULT_SECONDS = 300.0
IDLE_CHECK_SECONDS = 5.0
_FILE = "file://"


def read_api_key(value: str) -> str | None:
    """The API key: the value itself, or the contents of a ``file://`` path (a JWT tbot rotates)."""
    if not value:
        return None
    if value.startswith(_FILE):
        return Path(value.removeprefix(_FILE)).read_text(encoding="utf-8").strip()
    return value


def tls_config(environ: Mapping[str, str]) -> TLSConfig | bool:
    if environ.get("TEMPORAL_TLS", "false").lower() != "true":
        return False
    ca = environ.get("TEMPORAL_TLS_CA_CERT", "")
    return TLSConfig(server_root_ca_cert=ca.encode()) if ca else True


async def connect(environ: Mapping[str, str], runtime: Runtime | None = None) -> Client:
    return await Client.connect(
        environ.get("TEMPORAL_ADDRESS", "localhost:7233"),
        namespace=environ.get("TEMPORAL_NAMESPACE", "default"),
        api_key=read_api_key(environ.get("TEMPORAL_API_KEY", "")),
        tls=tls_config(environ),
        runtime=runtime,
    )


async def _refresh_api_key(client: Client, value: str) -> None:
    while True:
        await asyncio.sleep(API_KEY_REFRESH_SECONDS)
        with contextlib.suppress(OSError):
            client.api_key = read_api_key(value)


class IdleTracker:
    """Counts running activities and says when the worker has had none for ``after`` seconds."""

    def __init__(
        self,
        after: float,
        clock: Callable[[], float] = time.monotonic,
        on_first_finish: Callable[[], None] | None = None,
    ) -> None:
        self.after = after
        self._on_first_finish = on_first_finish
        self.took_activity = False
        self._finish_reported = False
        self._clock = clock
        self._running = 0
        self._idle_since = clock()

    def started(self) -> None:
        self._running += 1
        self.took_activity = True

    def finished(self) -> None:
        self._running -= 1
        if self._running == 0:
            self._idle_since = self._clock()
            if not self._finish_reported:
                self._finish_reported = True
                if self._on_first_finish is not None:
                    self._on_first_finish()

    def expired(self) -> bool:
        return self.after > 0 and self._running == 0 and self._clock() - self._idle_since >= self.after


def idle_exit_after(environ: Mapping[str, str]) -> float:
    return float(environ.get("MAPGEN_WORKER_IDLE_EXIT_AFTER", str(IDLE_EXIT_DEFAULT_SECONDS)))


async def stop_when_idle(
    tracker: IdleTracker,
    stop: Callable[[], Awaitable[None]],
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Calls ``stop`` once the tracker reports the worker idle."""
    while not tracker.expired():
        await sleep(IDLE_CHECK_SECONDS)
    await stop()


class _TrackActivities(Interceptor):
    def __init__(self, tracker: IdleTracker) -> None:
        self._tracker = tracker

    def intercept_activity(self, next: ActivityInboundInterceptor) -> ActivityInboundInterceptor:
        tracker = self._tracker

        class Inbound(ActivityInboundInterceptor):
            async def execute_activity(self, input: ExecuteActivityInput) -> object:
                tracker.started()
                try:
                    return await super().execute_activity(input)
                finally:
                    tracker.finished()

        return Inbound(next)


async def _health(_: web.Request) -> web.Response:
    return web.Response(text="ok\n")


async def run_worker(environ: Mapping[str, str]) -> None:
    client = await connect(environ, metrics_runtime())
    stopping: list[asyncio.Future[None]] = []
    tracker = IdleTracker(
        idle_exit_after(environ), on_first_finish=lambda: stopping.append(asyncio.ensure_future(worker.shutdown()))
    )
    worker = Worker(
        client,
        task_queue=environ.get("TEMPORAL_TASK_QUEUE", TASK_QUEUE),
        workflows=[BuildMap, Baseline, EngineCheck, IngestTraces],
        activities=[*BuildActivities().activities(), *IngestActivities(environ).activities()],
        max_concurrent_activities=1,
        graceful_shutdown_timeout=GRACEFUL_SHUTDOWN,
        interceptors=[_TrackActivities(tracker)],
    )
    if environ.get("MAPGEN_TRACE_BUCKET"):
        await ensure_schedule(client, environ)
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.ensure_future(worker.shutdown()))
    health = web.Application()
    health.router.add_get("/healthz", _health)
    runner = web.AppRunner(health)
    await runner.setup()
    await web.TCPSite(runner, port=HEALTH_PORT).start()
    refresh = asyncio.create_task(_refresh_api_key(client, environ.get("TEMPORAL_API_KEY", "")))
    idle = asyncio.create_task(stop_when_idle(tracker, worker.shutdown))
    try:
        await worker.run()
    finally:
        idle.cancel()
        refresh.cancel()
        await runner.cleanup()


async def run_gateway(environ: Mapping[str, str]) -> None:
    runtime = metrics_runtime()
    client = await connect(environ, runtime)
    refresh = asyncio.create_task(_refresh_api_key(client, environ.get("TEMPORAL_API_KEY", "")))
    try:
        await serve(
            client,
            Path(environ.get("MAPGEN_GATEWAY_TOKEN_FILE", "/var/run/mapgen/token/token")),
            port=int(environ.get("MAPGEN_GATEWAY_PORT", str(GATEWAY_PORT))),
            meter=runtime.metric_meter,
        )
    finally:
        refresh.cancel()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    role = args[0] if args else "worker"
    environ = dict(os.environ)
    if role == "worker":
        # The pod's memory also holds the round servers.
        keep_little_heap()
        asyncio.run(run_worker(environ))
    elif role == "gateway":
        asyncio.run(run_gateway(environ))
    else:
        print(f"usage: python -m mapgen.build.worker [worker|gateway], not {role!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
