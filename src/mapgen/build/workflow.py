"""The BuildMap, Baseline and EngineCheck workflows, each ending in a summary.json.

BuildMap compiles our map, then playtests it. Baseline plays a stock map from
the server clone with its shipped nav, for the stuck-rate baseline. EngineCheck
plays the measurement fixture with the measurement puppet
(``mapgen.build.engine_check``).

Workflow code is deterministic: files, processes and the clock are touched
only in activities. Activities are declared by name so the workflow does not
import the worker's code.
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import timedelta

from temporalio import workflow
from temporalio.common import RetryPolicy
from temporalio.converter import value_to_type
from temporalio.exceptions import ActivityError, ApplicationError, TimeoutError, TimeoutType

from mapgen.build.models import (
    BuildInput,
    BuildKind,
    BuildSummary,
    CompileInput,
    CompileResult,
    EngineCheckInput,
    EngineCheckResult,
    FailureKind,
    PlaytestInput,
    PlaytestResult,
    SummaryInput,
    stuck_episode_rate,
    stuck_rate,
)
from mapgen.build.rules import sent_rules
from mapgen.build.suspect import suspect_reasons, team_size_mismatches

COMPILE_MINUTES = 60
PLAYTEST_EXTRA_MINUTES = 30
# A cold compile of the fixture, then two runs one after the other on one round server, with slack.
ENGINE_CHECK_MINUTES = 60
# The engine check's host_timescale (``mapgen.build.engine_check.TIMESCALE``); workflow code imports no worker code.
ENGINE_TIMESCALE = 4
# One pass converts each new round; a backlog may take a while.
INGEST_MINUTES = 30
HEARTBEAT = timedelta(minutes=2)
MAX_ATTEMPTS = 3
# A crash while loading the map retries once on a fresh clone, then it is the result.
MAP_LOAD_TRIES = 2

# Map results raise non-retryable errors, so only infrastructure failures retry.
RETRY = RetryPolicy(maximum_attempts=MAX_ATTEMPTS)
COMPILE_RESULTS = frozenset({"compile_error", "leak"})
PLAYTEST_RESULTS = frozenset(
    {"unknown_map", "nav_failed", "map_load_crashed", "bot_round_failed", "objective_check_failed", "bad_loadout"}
)


def playtest_timeout(rounds: int, round_minutes: int) -> timedelta:
    return timedelta(minutes=rounds * round_minutes + PLAYTEST_EXTRA_MINUTES)


async def _run_with_summary(
    build: BuildInput, kind: BuildKind, steps: Callable[[BuildSummary], Awaitable[None]]
) -> BuildSummary:
    summary = BuildSummary(
        build_id=build.build_id,
        map_name=build.map_name,
        state="running",
        kind=kind,
        rounds_requested=build.rounds,
        round_minutes=build.round_minutes,
        timescale=build.timescale,
        rules=None
        if kind == "engine_check"
        else sent_rules(
            bots_per_team=build.bots_per_team,
            round_minutes=build.round_minutes,
            director=build.director,
            wave_seconds=build.director_wave_seconds,
        ),
    )
    try:
        await steps(summary)
    except ActivityError as exc:
        _fail(summary, "infrastructure", [activity_error_reason(exc)])
    # If this fails too, the result stays in the return value for the gateway.
    with contextlib.suppress(ActivityError):
        await _write_summary(summary)
    return summary


async def _write_summary(summary: BuildSummary) -> None:
    # An engine check writes its summary as a local activity: the worker that played it takes no further
    # activity task, but still runs this workflow. The patch keeps the activity task only where the history
    # already holds one; a check that runs across a deploy writes locally if a new worker takes this step.
    local = summary.kind == "engine_check" and workflow.patched("engine-check-local-summary")
    execute = workflow.execute_local_activity if local else workflow.execute_activity
    await execute(
        "write_summary",
        SummaryInput(summary=summary),
        start_to_close_timeout=timedelta(minutes=5),
        retry_policy=RETRY,
    )


@workflow.defn(name="BuildMap")
class BuildMap:
    @workflow.run
    async def run(self, build: BuildInput) -> BuildSummary:
        return await _run_with_summary(build, "build", lambda summary: self._build(build, summary))

    async def _build(self, build: BuildInput, summary: BuildSummary) -> None:
        if build.from_build is not None:
            await _play("playtest", build, summary)
            return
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
        _note_queue(summary, compiled.started_epoch)
        summary.compile_seconds = compiled.compile_seconds
        summary.files += compiled.files
        if compiled.status != "ok":
            _fail(summary, compiled.status, compiled.errors)
            return
        await _play("playtest", build, summary)


@workflow.defn(name="Baseline")
class Baseline:
    """A stock map with its shipped nav: no compile, no nav generation, only the rounds."""

    @workflow.run
    async def run(self, build: BuildInput) -> BuildSummary:
        return await _run_with_summary(build, "baseline", lambda summary: _play("baseline", build, summary))


@workflow.defn(name="EngineCheck")
class EngineCheck:
    """The measurement fixture, compiled or taken from the cache, played by the measurement puppet."""

    @workflow.run
    async def run(self, check: EngineCheckInput) -> BuildSummary:
        build = BuildInput(build_id=check.build_id, map_name=check.map_name, rounds=0, timescale=ENGINE_TIMESCALE)
        return await _run_with_summary(build, "engine_check", lambda summary: _engine_check(check, summary))


@workflow.defn(name="IngestTraces")
class IngestTraces:
    """One pass over the trace bucket; a schedule starts it. No retry: the next pass is the retry."""

    @workflow.run
    async def run(self) -> dict[str, int]:
        result: dict[str, int] = await workflow.execute_activity(
            "ingest_traces",
            start_to_close_timeout=timedelta(minutes=INGEST_MINUTES),
            heartbeat_timeout=HEARTBEAT,
            retry_policy=RetryPolicy(maximum_attempts=1),
        )
        return result


async def _engine_check(check: EngineCheckInput, summary: BuildSummary) -> None:
    result: EngineCheckResult = await workflow.execute_activity(
        "engine_check",
        check,
        result_type=EngineCheckResult,
        start_to_close_timeout=timedelta(minutes=ENGINE_CHECK_MINUTES),
        heartbeat_timeout=HEARTBEAT,
        retry_policy=RETRY,
    )
    _note_queue(summary, result.started_epoch)
    summary.compile_seconds = result.compile_seconds
    summary.bsp_cached = result.bsp_cached
    summary.plugin = result.plugin
    summary.plugin_sha256 = result.plugin_sha256
    summary.plugin_compile_seconds = result.plugin_compile_seconds
    summary.engine_setup_seconds = result.setup_seconds
    summary.engine_finish_seconds = result.finish_seconds
    summary.engine_runs = result.runs
    summary.engine_failed_steps = result.failed_steps
    summary.builder_tag = result.builder_tag
    summary.files += result.files
    if check.gateway_builder_tag is not None and result.builder_tag != check.gateway_builder_tag:
        # A worker from another image may have skipped runs it does not know, so its result is not the check's.
        _fail(
            summary,
            "engine_check_failed",
            [
                f"the engine check ran on builder {result.builder_tag or 'unknown'}, but the gateway runs "
                f"{check.gateway_builder_tag}; wait for the deploy to finish and build again"
            ],
        )
        return
    if result.status == "ok":
        summary.state = "succeeded"
    elif result.status == "compile_failed":
        _fail(summary, "compile_error", result.errors)
    else:
        _fail(summary, "engine_check_failed", result.errors)


async def _play(activity: str, build: BuildInput, summary: BuildSummary) -> None:
    """Run a round-playing activity, retrying a map-load crash once, and record its result."""
    request = PlaytestInput(
        build_id=build.build_id,
        map_name=build.map_name,
        rounds=build.rounds,
        round_minutes=build.round_minutes,
        bots_per_team=build.bots_per_team,
        insurgent_bots=build.insurgent_bots,
        timescale=build.timescale,
        tickrate=build.tickrate,
        objective_check=build.objective_check,
        mode=build.mode,
        director=build.director,
        director_wave_seconds=build.director_wave_seconds,
        director_cache_range=build.director_cache_range,
        director_cache_seconds=build.director_cache_seconds,
        director_security_bots=build.director_security_bots,
        puppets=build.puppets,
        puppets_insurgent=build.puppets_insurgent,
        puppet_fire=build.puppet_fire,
        puppet_hold=build.puppet_hold,
        puppet_rack=build.puppet_rack,
        puppet_charges=build.puppet_charges,
        puppet_intents=build.puppet_intents,
        puppet_strategy=build.puppet_strategy,
        puppet_model=build.puppet_model,
        puppet_model_aim_spread=build.puppet_model_aim_spread,
        puppet_model_exam_order=build.puppet_model_exam_order,
        puppet_loadout=build.puppet_loadout,
        from_build=build.from_build,
    )
    played: PlaytestResult | None = None
    for _ in range(MAP_LOAD_TRIES):
        try:
            played = await workflow.execute_activity(
                activity,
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
    _note_queue(summary, played.started_epoch)
    summary.nav_area_count = played.nav_area_count
    summary.rounds = [
        replace(r, stuck_rate=stuck_rate(r), stuck_episode_rate=stuck_episode_rate(r)) for r in played.rounds
    ]
    security = request.puppets or (request.director_security_bots if request.director else request.bots_per_team)
    summary.team_size_mismatches = team_size_mismatches(summary.rounds, security, request.insurgents)
    summary.patch_version = played.patch_version
    summary.server_peak_rss_mib = played.server_peak_rss_mib
    summary.pod_peak_rss_mib = played.pod_peak_rss_mib
    if summary.kind == "baseline":
        summary.suspect_reasons = suspect_reasons(summary.rounds, build.round_minutes)
        summary.suspect = bool(summary.suspect_reasons)
    reached = [r.stages_reached for r in summary.rounds if r.stages_reached is not None]
    summary.stages_reached = max(reached) if reached else None
    summary.objective_check = played.objective_check
    summary.push_candidates = played.push_candidates
    summary.puppet_aim = played.puppet_aim
    summary.theater = played.theater
    summary.theater_error = played.theater_error
    summary.files += played.files
    if played.status == "ok":
        summary.state = "succeeded"
    elif played.status == "objective_check_failed":
        summary.rounds_skipped = "objective_check_failed"
        _fail(summary, "objective_check_failed", played.errors)
    elif played.status == "map_load_crashed":
        _fail(summary, "map_load_failed", played.errors)
    else:
        _fail(summary, played.status, played.errors)


def activity_error_reason(exc: ActivityError) -> str:
    """Why an activity ended, for the build summary: a timeout names which one (a lost pod stops its heartbeat)."""
    cause = exc.cause
    if isinstance(cause, TimeoutError) and cause.type is not None:
        kind = {
            TimeoutType.HEARTBEAT: (
                "the activity sent no heartbeat in time; its pod was probably lost, for example OOMKilled"
            ),
            TimeoutType.START_TO_CLOSE: "the activity ran past its time limit",
            TimeoutType.SCHEDULE_TO_START: "no worker started the activity in time",
            TimeoutType.SCHEDULE_TO_CLOSE: "the activity did not finish in time",
        }[cause.type]
        return f"{exc.activity_type} timed out: {kind}"
    return str(cause or exc)


def _map_result[T](exc: ActivityError, result_type: type[T], kinds: frozenset[str]) -> T:
    """The map result a non-retryable activity error carries; re-raises anything else."""
    cause = exc.cause
    if isinstance(cause, ApplicationError) and cause.non_retryable and cause.type in kinds and cause.details:
        result: T = value_to_type(result_type, cause.details[0])
        return result
    raise exc


def _note_queue(summary: BuildSummary, started_epoch: float | None) -> None:
    """Record the seconds from the workflow's submit to the first activity's start, once."""
    if summary.queue_seconds is None and started_epoch is not None:
        submitted = workflow.info().start_time.timestamp()
        summary.queue_seconds = round(max(0.0, started_epoch - submitted), 1)


def _fail(summary: BuildSummary, failure: FailureKind, errors: list[str]) -> None:
    summary.state = "failed"
    summary.failure = failure
    summary.errors = errors
