"""The trace ingest as a Temporal activity and its schedule.

``IngestTraces`` (in ``mapgen.build.workflow``) runs the ``ingest_traces`` activity once; a schedule starts
it every few minutes. The worker creates the schedule at start-up when ``MAPGEN_TRACE_BUCKET`` is set, and
leaves an existing one alone, so the operator can change its interval in Temporal.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable, Mapping
from datetime import timedelta
from typing import Any, Final

from temporalio import activity
from temporalio.client import (
    Client,
    Schedule,
    ScheduleActionStartWorkflow,
    ScheduleAlreadyRunningError,
    ScheduleIntervalSpec,
    ScheduleOverlapPolicy,
    SchedulePolicy,
    ScheduleSpec,
)

from mapgen.build.models import TASK_QUEUE
from mapgen.build.trace_ingest import (
    ingest_pass,
    prefix_from_environment,
    reader_version,
    store_from_environment,
)

SCHEDULE_ID: Final = "trace-ingest"
WORKFLOW_ID: Final = "trace-ingest"
INTERVAL_MINUTES_DEFAULT: Final = 5
GAUGES: Final = ("ingested", "pending", "rejected")
HEARTBEAT_SECONDS: Final = 15.0


class PassStopped(Exception):
    """Raised between rounds when the activity that runs the pass has ended."""


class IngestActivities:
    def __init__(self, environ: Mapping[str, str]) -> None:
        self._environ = environ

    def activities(self) -> list[Callable[..., Awaitable[Any]]]:
        return [self.ingest_traces]

    @activity.defn(name="ingest_traces")
    async def ingest_traces(self) -> dict[str, int]:
        """One ingest pass; reports the three counts as metrics and returns them."""
        store = store_from_environment(self._environ)
        # The pass runs in a thread while this task sends a heartbeat every few seconds, so a lost pod fails the
        # activity at the heartbeat timeout and a long round does not. When the activity is cancelled (a timeout),
        # the thread stops before its next round, so a later pass never runs beside a leftover one.
        stop = threading.Event()

        def before_round() -> None:
            if stop.is_set():
                raise PassStopped("the ingest activity was cancelled")

        async def beats() -> None:
            while True:
                activity.heartbeat()
                await asyncio.sleep(HEARTBEAT_SECONDS)

        beating = asyncio.create_task(beats())
        try:
            found = await asyncio.to_thread(
                ingest_pass,
                store,
                prefix_from_environment(self._environ),
                reader_version(self._environ),
                before_round,
            )
        finally:
            stop.set()
            beating.cancel()
        meter = activity.metric_meter()
        for name in GAUGES:
            meter.create_gauge(f"mapgen_trace_{name}", f"Human traces {name}").set(getattr(found, name))
        return {name: getattr(found, name) for name in (*GAUGES, "unprocessed")}


async def ensure_schedule(client: Client, environ: Mapping[str, str]) -> bool:
    """Creates the ingest schedule if it is missing; says whether it created it."""
    minutes = int(environ.get("MAPGEN_TRACE_INGEST_MINUTES", str(INTERVAL_MINUTES_DEFAULT)))
    schedule = Schedule(
        action=ScheduleActionStartWorkflow(
            "IngestTraces", id=WORKFLOW_ID, task_queue=environ.get("TEMPORAL_TASK_QUEUE", TASK_QUEUE)
        ),
        spec=ScheduleSpec(intervals=[ScheduleIntervalSpec(every=timedelta(minutes=minutes))]),
        policy=SchedulePolicy(overlap=ScheduleOverlapPolicy.SKIP),
    )
    try:
        await client.create_schedule(SCHEDULE_ID, schedule)
    except ScheduleAlreadyRunningError:
        return False
    return True
