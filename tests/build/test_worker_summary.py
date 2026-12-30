"""The worker stays for the summary of its engine check, and takes no further activity.

Runs the worker's two Temporal workers against the time-skipping test server with a fake engine check.
"""

from __future__ import annotations

import asyncio
import uuid

from temporalio import activity
from temporalio.api.enums.v1 import EventType
from temporalio.client import WorkflowHandle

from mapgen.build.models import TASK_QUEUE, BuildSummary, EngineCheckInput, EngineCheckResult, SummaryInput
from mapgen.build.worker import IdleTracker, SummaryWait, Workers
from mapgen.build.workflow import EngineCheck
from tests.build.temporal_server import start_test_server


def test_the_worker_writes_the_summary_of_its_engine_check_and_takes_no_second_one() -> None:
    checked: list[str] = []
    written: list[str] = []

    @activity.defn(name="engine_check")
    async def engine_check(check: EngineCheckInput) -> EngineCheckResult:
        checked.append(check.build_id)
        return EngineCheckResult(status="ok")

    @activity.defn(name="write_summary")
    async def write_summary(request: SummaryInput) -> None:
        written.append(request.summary.build_id)

    async def play() -> tuple[list[BuildSummary], list[object]]:
        env = await start_test_server()
        async with env:
            stopping: list[asyncio.Future[None]] = []
            tracker = IdleTracker(0, on_first_finish=lambda: stopping.append(asyncio.ensure_future(workers.leave())))
            workers = Workers(env.client, TASK_QUEUE, [engine_check, write_summary], write_summary, tracker)
            handles: list[WorkflowHandle[EngineCheck, BuildSummary]] = []
            for _ in range(2):
                build_id = f"build-{uuid.uuid4().hex[:26].upper()}"
                handles.append(
                    await env.client.start_workflow(
                        EngineCheck.run,
                        EngineCheckInput(build_id=build_id, map_name="fixture_measure", weapons={}),
                        id=build_id,
                        task_queue=TASK_QUEUE,
                    )
                )
            # The worker ends by itself, well before the time it would wait for a summary that never comes.
            await asyncio.wait_for(workers.run(), 20)
            done = [handle for handle in handles if handle.id in written]
            summaries = [await handle.result() for handle in done]
            events: list[object] = [event.event_type async for event in done[0].fetch_history_events()]
            return summaries, events

    summaries, events = asyncio.run(play())
    assert len(checked) == 1
    assert written == checked
    assert [summary.state for summary in summaries] == ["succeeded"]
    # One activity task: the engine check. The summary is a local activity of the workflow.
    assert events.count(EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED) == 1


def test_the_wait_for_a_summary_that_never_comes_ends() -> None:
    async def wait() -> None:
        summary = SummaryWait()
        summary.expect("build-mine")
        summary.written("build-other")
        await asyncio.wait_for(summary.wait(0.05), 5)

    asyncio.run(wait())


def test_the_worker_waits_for_its_own_summary_and_for_none_without_an_engine_check() -> None:
    async def wait() -> None:
        none = SummaryWait()
        await asyncio.wait_for(none.wait(3600), 5)
        mine = SummaryWait()
        mine.expect("build-mine")
        waiting = asyncio.ensure_future(mine.wait(3600))
        mine.written("build-other")
        await asyncio.sleep(0)
        assert not waiting.done()
        mine.written("build-mine")
        await asyncio.wait_for(waiting, 5)

    asyncio.run(wait())
