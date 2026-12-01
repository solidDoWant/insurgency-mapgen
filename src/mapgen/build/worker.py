"""The build service's processes: the Temporal worker (default) and the HTTP gateway.

``python -m mapgen.build.worker [worker|gateway]``. Both read the chart's
``TEMPORAL_*`` environment. The worker runs one activity at a time, because
the game server needs the pod's CPUs. On SIGTERM it stops polling and finishes
the activity it runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

from aiohttp import web
from temporalio.client import Client
from temporalio.service import TLSConfig
from temporalio.worker import Worker

from mapgen.build.activities import BuildActivities
from mapgen.build.gateway import PORT as GATEWAY_PORT
from mapgen.build.gateway import serve
from mapgen.build.models import TASK_QUEUE
from mapgen.build.workflow import Baseline, BuildMap

HEALTH_PORT = 8081
# Just under the chart's terminationGracePeriodSeconds, which is longer than the longest playtest.
GRACEFUL_SHUTDOWN = timedelta(seconds=6600 - 60)
API_KEY_REFRESH_SECONDS = 60.0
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


async def connect(environ: Mapping[str, str]) -> Client:
    return await Client.connect(
        environ.get("TEMPORAL_ADDRESS", "localhost:7233"),
        namespace=environ.get("TEMPORAL_NAMESPACE", "default"),
        api_key=read_api_key(environ.get("TEMPORAL_API_KEY", "")),
        tls=tls_config(environ),
    )


async def _refresh_api_key(client: Client, value: str) -> None:
    while True:
        await asyncio.sleep(API_KEY_REFRESH_SECONDS)
        with contextlib.suppress(OSError):
            client.api_key = read_api_key(value)


async def _health(_: web.Request) -> web.Response:
    return web.Response(text="ok\n")


async def run_worker(environ: Mapping[str, str]) -> None:
    client = await connect(environ)
    worker = Worker(
        client,
        task_queue=environ.get("TEMPORAL_TASK_QUEUE", TASK_QUEUE),
        workflows=[BuildMap, Baseline],
        activities=BuildActivities().activities(),
        max_concurrent_activities=1,
        graceful_shutdown_timeout=GRACEFUL_SHUTDOWN,
    )
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, lambda: asyncio.ensure_future(worker.shutdown()))
    health = web.Application()
    health.router.add_get("/healthz", _health)
    runner = web.AppRunner(health)
    await runner.setup()
    await web.TCPSite(runner, port=HEALTH_PORT).start()
    refresh = asyncio.create_task(_refresh_api_key(client, environ.get("TEMPORAL_API_KEY", "")))
    try:
        await worker.run()
    finally:
        refresh.cancel()
        await runner.cleanup()


async def run_gateway(environ: Mapping[str, str]) -> None:
    client = await connect(environ)
    refresh = asyncio.create_task(_refresh_api_key(client, environ.get("TEMPORAL_API_KEY", "")))
    try:
        await serve(
            client,
            Path(environ.get("MAPGEN_GATEWAY_TOKEN_FILE", "/var/run/mapgen/token/token")),
            port=int(environ.get("MAPGEN_GATEWAY_PORT", str(GATEWAY_PORT))),
        )
    finally:
        refresh.cancel()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    role = args[0] if args else "worker"
    environ = dict(os.environ)
    if role == "worker":
        asyncio.run(run_worker(environ))
    elif role == "gateway":
        asyncio.run(run_gateway(environ))
    else:
        print(f"usage: python -m mapgen.build.worker [worker|gateway], not {role!r}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
