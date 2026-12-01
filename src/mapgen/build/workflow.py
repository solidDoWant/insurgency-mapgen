"""The BuildMap workflow: compile, then playtest, and always a summary.json.

Workflow code is deterministic: files, processes and the clock are touched
only in activities. Activities are declared by name so the workflow does not
import the worker's code.
"""

from __future__ import annotations

import contextlib
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.converter import value_to_type
from temporalio.exceptions import ActivityError, ApplicationError

from mapgen.build.models import (
    BuildInput,
    BuildSummary,
    CompileInput,
    CompileResult,
    FailureKind,
    PlaytestInput,
    PlaytestResult,
    SummaryInput,
)

COMPILE_MINUTES = 60
PLAYTEST_EXTRA_MINUTES = 30
HEARTBEAT = timedelta(minutes=2)
MAX_ATTEMPTS = 3
# A crash while loading the map retries once on a fresh clone, then it is the result.
MAP_LOAD_TRIES = 2

# Map results raise non-retryable errors, so only infrastructure failures retry.
RETRY = RetryPolicy(maximum_attempts=MAX_ATTEMPTS)
COMPILE_RESULTS = frozenset({"compile_error", "leak"})
PLAYTEST_RESULTS = frozenset({"nav_failed", "map_load_crashed", "bot_round_failed"})


def playtest_timeout(rounds: int, round_minutes: int) -> timedelta:
    return timedelta(minutes=rounds * round_minutes + PLAYTEST_EXTRA_MINUTES)


@workflow.defn(name="BuildMap")
class BuildMap:
    @workflow.run
    async def run(self, build: BuildInput) -> BuildSummary:
        summary = BuildSummary(
            build_id=build.build_id,
            map_name=build.map_name,
            state="running",
            rounds_requested=build.rounds,
        )
        try:
            await self._build(build, summary)
        except ActivityError as exc:
            _fail(summary, "infrastructure", [str(exc.cause or exc)])
        # If this fails too, the result stays in the return value for the gateway.
        with contextlib.suppress(ActivityError):
            await workflow.execute_activity(
                "write_summary",
                SummaryInput(summary=summary),
                start_to_close_timeout=timedelta(minutes=5),
                retry_policy=RETRY,
            )
        return summary

    async def _build(self, build: BuildInput, summary: BuildSummary) -> None:
        try:
            compiled: CompileResult = await workflow.execute_activity(
                "compile",
                CompileInput(build_id=build.build_id, map_name=build.map_name),
                result_type=CompileResult,
                start_to_close_timeout=timedelta(minutes=COMPILE_MINUTES),
                heartbeat_timeout=HEARTBEAT,
                retry_policy=RETRY,
            )
        except ActivityError as exc:
            compiled = _map_result(exc, CompileResult, COMPILE_RESULTS)
        summary.compile_seconds = compiled.compile_seconds
        summary.files += compiled.files
        if compiled.status != "ok":
            _fail(summary, compiled.status, compiled.errors)
            return

        request = PlaytestInput(
            build_id=build.build_id,
            map_name=build.map_name,
            rounds=build.rounds,
            round_minutes=build.round_minutes,
            bots_per_team=build.bots_per_team,
        )
        played: PlaytestResult | None = None
        for _ in range(MAP_LOAD_TRIES):
            try:
                played = await workflow.execute_activity(
                    "playtest",
                    request,
                    result_type=PlaytestResult,
                    start_to_close_timeout=playtest_timeout(build.rounds, build.round_minutes),
                    heartbeat_timeout=HEARTBEAT,
                    retry_policy=RETRY,
                )
            except ActivityError as exc:
                played = _map_result(exc, PlaytestResult, PLAYTEST_RESULTS)
            if played.status != "map_load_crashed":
                break
        assert played is not None
        summary.nav_area_count = played.nav_area_count
        summary.rounds = played.rounds
        summary.patch_version = played.patch_version
        summary.files += played.files
        if played.status == "ok":
            summary.state = "succeeded"
        elif played.status == "map_load_crashed":
            _fail(summary, "map_load_failed", played.errors)
        else:
            _fail(summary, played.status, played.errors)


def _map_result[T](exc: ActivityError, result_type: type[T], kinds: frozenset[str]) -> T:
    """The map result a non-retryable activity error carries; re-raises anything else."""
    cause = exc.cause
    if isinstance(cause, ApplicationError) and cause.non_retryable and cause.type in kinds and cause.details:
        result: T = value_to_type(result_type, cause.details[0])
        return result
    raise exc


def _fail(summary: BuildSummary, failure: FailureKind, errors: list[str]) -> None:
    summary.state = "failed"
    summary.failure = failure
    summary.errors = errors
