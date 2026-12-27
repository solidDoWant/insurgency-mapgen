"""BuildMap against Temporal's time-skipping test server and fake activities.

The fakes return canned results made by this project; no game tool runs.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import pytest
from temporalio import activity
from temporalio.api.enums.v1 import EventType
from temporalio.client import Client
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker

from mapgen.build.activities import BuildActivities
from mapgen.build.models import (
    TASK_QUEUE,
    BuildInput,
    BuildSummary,
    CompileInput,
    CompileResult,
    EngineCheckInput,
    EngineCheckResult,
    ObjectiveCheck,
    ObjectiveStage,
    PlaytestInput,
    PlaytestResult,
    PuppetAim,
    RoundResult,
    SummaryInput,
    TheaterRecord,
)
from mapgen.build.summary import summary_json, write_summary
from mapgen.build.workflow import Baseline, BuildMap, EngineCheck, playtest_timeout
from tests.build.temporal_server import start_test_server

OK_ROUND = RoundResult(minutes=15.0, end_reason="round_win", kills=40, stuck_events=3, bots=12)


class Fakes:
    def __init__(
        self,
        compile_results: list[CompileResult | Exception] | None = None,
        playtest_results: list[PlaytestResult | Exception] | None = None,
        baseline_results: list[PlaytestResult | Exception] | None = None,
    ) -> None:
        self.compile_results = compile_results or [CompileResult(status="ok", files=["a.bsp"])]
        self.playtest_results = playtest_results or [
            PlaytestResult(status="ok", nav_area_count=50, rounds=[OK_ROUND], files=["a.nav"])
        ]
        self.baseline_results = baseline_results or [
            PlaytestResult(status="ok", rounds=[OK_ROUND, OK_ROUND], files=["server.log"])
        ]
        self.compile_calls = 0
        self.playtest_calls = 0
        self.baseline_calls = 0
        self.summaries: list[BuildSummary] = []

    @staticmethod
    def _next(results: list[Any], calls: int) -> Any:
        item = results[min(calls - 1, len(results) - 1)]
        if isinstance(item, Exception):
            raise item
        return item

    def activities(self) -> list[Callable[..., Any]]:
        @activity.defn(name="compile")
        async def compile_(_: CompileInput) -> CompileResult:
            self.compile_calls += 1
            result: CompileResult = self._next(self.compile_results, self.compile_calls)
            return result

        @activity.defn(name="playtest")
        async def playtest(_: PlaytestInput) -> PlaytestResult:
            self.playtest_calls += 1
            result: PlaytestResult = self._next(self.playtest_results, self.playtest_calls)
            return result

        @activity.defn(name="baseline")
        async def baseline(_: PlaytestInput) -> PlaytestResult:
            self.baseline_calls += 1
            result: PlaytestResult = self._next(self.baseline_results, self.baseline_calls)
            return result

        @activity.defn(name="write_summary")
        async def write(arg: SummaryInput) -> None:
            self.summaries.append(arg.summary)

        return [compile_, playtest, baseline, write]


def infra_error() -> ApplicationError:
    return ApplicationError("pod lost")


async def run_build(
    fakes: Fakes,
    *,
    rounds: int = 1,
    round_minutes: int = 15,
    map_name: str = "mg_first_coop",
    workflow: str = "BuildMap",
    bots_per_team: int = 6,
    insurgent_bots: int | None = None,
) -> tuple[BuildSummary, list[Any]]:
    env = await start_test_server()
    async with env:
        client: Client = env.client
        async with Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[BuildMap, Baseline],
            activities=fakes.activities(),
        ):
            build_id = f"build-{uuid.uuid4().hex[:26].upper()}"
            handle = await client.start_workflow(
                workflow,
                BuildInput(
                    build_id=build_id,
                    map_name=map_name,
                    rounds=rounds,
                    round_minutes=round_minutes,
                    bots_per_team=bots_per_team,
                    insurgent_bots=insurgent_bots,
                ),
                id=build_id,
                task_queue=TASK_QUEUE,
                result_type=BuildSummary,
            )
            summary = await handle.result()
            history = await handle.fetch_history()
            return summary, list(history.events)


def run(fakes: Fakes, **kw: Any) -> tuple[BuildSummary, list[Any]]:
    return asyncio.run(run_build(fakes, **kw))


def test_clean_build_succeeds_and_writes_summary() -> None:
    fakes = Fakes()
    summary, _ = run(fakes)
    assert summary.state == "succeeded"
    assert summary.failure is None
    assert summary.nav_area_count == 50
    assert summary.files == ["a.bsp", "a.nav"]
    assert fakes.summaries == [summary]


def test_game_server_crash_mid_round_is_retried_and_completes() -> None:
    fakes = Fakes(
        playtest_results=[
            infra_error(),
            PlaytestResult(status="ok", nav_area_count=7, rounds=[OK_ROUND]),
        ]
    )
    summary, _ = run(fakes)
    assert fakes.playtest_calls == 2
    assert summary.state == "succeeded"


@pytest.mark.parametrize("status", ["compile_error", "leak"])
def test_compile_results_are_not_retried(status: Literal["compile_error", "leak"]) -> None:
    fakes = Fakes(compile_results=[CompileResult(status=status, errors=["**** leaked ****"])])
    summary, _ = run(fakes)
    assert fakes.compile_calls == 1
    assert fakes.playtest_calls == 0
    assert summary.state == "failed"
    assert summary.failure == status
    assert summary.errors == ["**** leaked ****"]
    assert fakes.summaries == [summary]


@pytest.mark.parametrize("status", ["nav_failed", "bot_round_failed"])
def test_playtest_results_are_not_retried(status: Literal["nav_failed", "bot_round_failed"]) -> None:
    fakes = Fakes(playtest_results=[PlaytestResult(status=status, errors=["x"])])
    summary, _ = run(fakes)
    assert fakes.playtest_calls == 1
    assert summary.failure == status


def test_map_load_crash_retries_once_then_is_the_result() -> None:
    fakes = Fakes(playtest_results=[PlaytestResult(status="map_load_crashed", errors=["crash"])])
    summary, _ = run(fakes)
    assert fakes.playtest_calls == 2
    assert summary.failure == "map_load_failed"
    assert summary.state == "failed"


def test_map_load_crash_then_success_completes() -> None:
    fakes = Fakes(
        playtest_results=[
            PlaytestResult(status="map_load_crashed"),
            PlaytestResult(status="ok", nav_area_count=1, rounds=[OK_ROUND]),
        ]
    )
    summary, _ = run(fakes)
    assert fakes.playtest_calls == 2
    assert summary.state == "succeeded"


def test_infrastructure_failure_stops_after_three_attempts() -> None:
    fakes = Fakes(compile_results=[infra_error()])
    summary, _ = run(fakes)
    assert fakes.compile_calls == 3
    assert summary.failure == "infrastructure"
    assert fakes.summaries == [summary]


def test_infrastructure_failure_keeps_logs_already_collected() -> None:
    fakes = Fakes(playtest_results=[infra_error()])
    summary, _ = run(fakes)
    assert fakes.playtest_calls == 3
    assert summary.failure == "infrastructure"
    assert summary.files == ["a.bsp"]


def scheduled(events: list[Any], name: str) -> Any:
    for e in events:
        if e.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED:
            attrs = e.activity_task_scheduled_event_attributes
            if attrs.activity_type.name == name:
                return attrs
    raise AssertionError(name)


def test_activity_timeouts_and_retry_policy() -> None:
    _, events = run(Fakes(), rounds=2, round_minutes=20)
    comp = scheduled(events, "compile")
    play = scheduled(events, "playtest")
    assert comp.start_to_close_timeout.ToTimedelta() == timedelta(minutes=60)
    assert play.start_to_close_timeout.ToTimedelta() == timedelta(minutes=2 * 20 + 30)
    for a in (comp, play):
        assert a.heartbeat_timeout.ToTimedelta() == timedelta(minutes=2)
        assert a.retry_policy.maximum_attempts == 3


@pytest.mark.parametrize(("rounds", "minutes", "expected"), [(1, 5, 35), (3, 30, 120), (1, 15, 45)])
def test_playtest_timeout_is_rounds_times_length_plus_thirty(rounds: int, minutes: int, expected: int) -> None:
    assert playtest_timeout(rounds, minutes) == timedelta(minutes=expected)


def test_summary_json_is_versioned_and_byte_identical(tmp_path: Path) -> None:
    summary = BuildSummary(build_id="build-X", map_name="m", state="failed", failure="leak")
    first = summary_json(summary)
    assert first == summary_json(summary)
    doc = json.loads(first)
    assert doc["schema_version"] == 19
    assert doc["failure"] == "leak"
    path = write_summary(summary, tmp_path / "build-X")
    assert path.read_text(encoding="utf-8") == first


def map_result_error(result: CompileResult | PlaytestResult) -> ApplicationError:
    return ApplicationError("map result", asdict(result), type=result.status, non_retryable=True)


def test_map_result_raised_as_non_retryable_error_is_not_retried_and_is_the_failure() -> None:
    leak = CompileResult(status="leak", errors=["**** leaked ****"], files=["compile.log", "m.lin"])
    fakes = Fakes(compile_results=[map_result_error(leak)])
    summary, _ = run(fakes)
    assert fakes.compile_calls == 1
    assert fakes.playtest_calls == 0
    assert summary.failure == "leak"
    assert summary.errors == ["**** leaked ****"]
    assert summary.files == ["compile.log", "m.lin"]
    assert fakes.summaries == [summary]


@pytest.mark.parametrize(
    ("status", "calls", "failure"),
    [
        ("nav_failed", 1, "nav_failed"),
        ("bot_round_failed", 1, "bot_round_failed"),
        ("map_load_crashed", 2, "map_load_failed"),
    ],
)
def test_playtest_map_results_raised_as_errors_give_their_failure(
    status: Literal["nav_failed", "bot_round_failed", "map_load_crashed"], calls: int, failure: str
) -> None:
    played = PlaytestResult(status=status, errors=["x"], files=["server.log"])
    fakes = Fakes(playtest_results=[map_result_error(played)])
    summary, _ = run(fakes)
    assert fakes.playtest_calls == calls
    assert summary.failure == failure
    assert summary.state == "failed"


def test_build_runs_the_compile_and_playtest_activities_then_writes_the_summary() -> None:
    _, events = run(Fakes())
    names = [
        e.activity_task_scheduled_event_attributes.activity_type.name
        for e in events
        if e.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
    ]
    assert names == ["compile", "playtest", "write_summary"]
    registered = sorted(activity._Definition.must_from_callable(a).name or "" for a in BuildActivities().activities())
    assert registered == ["baseline", "compile", "engine_check", "playtest", "write_summary"]


def scheduled_names(events: list[Any]) -> list[str]:
    return [
        e.activity_task_scheduled_event_attributes.activity_type.name
        for e in events
        if e.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
    ]


def run_baseline(fakes: Fakes, **kw: Any) -> tuple[BuildSummary, list[Any]]:
    return run(fakes, map_name="ministry_coop", workflow="Baseline", **kw)


def test_baseline_plays_the_stock_map_without_compile_or_nav_generation() -> None:
    fakes = Fakes()
    summary, events = run_baseline(fakes, rounds=2, round_minutes=15)
    assert scheduled_names(events) == ["baseline", "write_summary"]
    assert (fakes.compile_calls, fakes.playtest_calls, fakes.baseline_calls) == (0, 0, 1)
    assert summary.kind == "baseline"
    assert summary.map_name == "ministry_coop"
    assert summary.state == "succeeded"
    assert summary.rounds_requested == 2
    assert len(summary.rounds) == 2
    assert summary.files == ["server.log"]
    assert fakes.summaries == [summary]
    play = scheduled(events, "baseline")
    assert play.start_to_close_timeout.ToTimedelta() == timedelta(minutes=2 * 15 + 30)
    assert play.retry_policy.maximum_attempts == 3


def test_baseline_summary_carries_the_peak_memory_of_the_servers_and_the_pod() -> None:
    played = PlaytestResult(
        status="ok",
        rounds=[OK_ROUND],
        server_peak_rss_mib={"server-logs": 700.5, "server-logs-2": 650.0},
        pod_peak_rss_mib=1900.0,
    )
    summary, _ = run_baseline(Fakes(baseline_results=[played]), rounds=2)
    assert summary.server_peak_rss_mib == {"server-logs": 700.5, "server-logs-2": 650.0}
    assert summary.pod_peak_rss_mib == 1900.0


def test_baseline_summary_records_the_profile_and_the_rules_in_force() -> None:
    summary, _ = run_baseline(Fakes(), rounds=1, round_minutes=10, bots_per_team=8)
    assert summary.rules is not None
    assert summary.rules.profile == "round-server"
    rules = summary.rules.rules
    assert (rules["bots_per_team"].value, rules["bots_per_team"].source) == (8, "sent")
    assert rules["round_seconds"].value == 600
    assert rules["counterattack_disabled"].value is True
    assert rules["reinforcement_waves"].value is False
    assert "round-server" in json.dumps(asdict(summary))


def test_build_summary_says_it_is_a_build() -> None:
    summary, _ = run(Fakes())
    assert summary.kind == "build"


def test_every_round_reports_stuck_events_per_bot_minute() -> None:
    rounds = [
        RoundResult(minutes=15.0, end_reason="time", kills=40, stuck_events=3, bots=12),
        RoundResult(minutes=7.5, end_reason="round_win", kills=10, stuck_events=9, bots=6),
        RoundResult(minutes=4.0, end_reason="time", kills=0, stuck_events=0, bots=0),
    ]
    played = PlaytestResult(status="ok", rounds=rounds, files=["server.log"])
    summary, _ = run_baseline(Fakes(baseline_results=[played]))
    assert [r.stuck_rate for r in summary.rounds] == [pytest.approx(3 / 180, abs=1e-6), pytest.approx(9 / 45), None]
    build, _ = run(Fakes(playtest_results=[played]))
    assert [r.stuck_rate for r in build.rounds] == [pytest.approx(3 / 180, abs=1e-6), pytest.approx(9 / 45), None]


def test_the_summary_stages_reached_is_the_most_any_round_reached() -> None:
    def rnd(reached: int | None) -> RoundResult:
        return RoundResult(minutes=15.0, end_reason="time", kills=0, stuck_events=0, bots=12, stages_reached=reached)

    played = PlaytestResult(status="ok", rounds=[rnd(0), rnd(2), rnd(1)], files=["server.log"])
    build, _ = run(Fakes(playtest_results=[played]))
    assert build.stages_reached == 2
    none = PlaytestResult(status="ok", rounds=[rnd(None)], files=["server.log"])
    stock, _ = run_baseline(Fakes(baseline_results=[none]))
    assert stock.stages_reached is None


def test_stuck_rate_denominator_is_game_minutes_at_a_timescale() -> None:
    # 4 wall minutes at timescale 4 are 16 game minutes; the recorded minutes are game minutes.
    played = PlaytestResult(
        status="ok",
        rounds=[
            RoundResult(
                minutes=16.0, end_reason="time", kills=0, stuck_events=8, bots=12, timescale=4, wall_minutes=4.0
            )
        ],
        files=["server.log"],
    )
    summary, _ = run_baseline(Fakes(baseline_results=[played]))
    assert summary.rounds[0].stuck_rate == pytest.approx(8 / (12 * 16), abs=1e-6)


def test_stock_map_missing_from_the_clone_is_a_failed_baseline_without_retries() -> None:
    missing = PlaytestResult(status="unknown_map", errors=["no such stock map"])
    fakes = Fakes(baseline_results=[map_result_error(missing)])
    summary, _ = run_baseline(fakes)
    assert fakes.baseline_calls == 1
    assert (summary.state, summary.failure, summary.errors) == ("failed", "unknown_map", ["no such stock map"])
    assert fakes.summaries == [summary]


def test_baseline_map_load_crash_retries_once_then_is_the_result() -> None:
    fakes = Fakes(baseline_results=[PlaytestResult(status="map_load_crashed", errors=["crash"])])
    summary, _ = run_baseline(fakes)
    assert fakes.baseline_calls == 2
    assert summary.failure == "map_load_failed"


@pytest.mark.parametrize("workflow", ["BuildMap", "Baseline"])
def test_summary_records_the_time_scale_of_the_request(workflow: str) -> None:
    summary, _ = run(Fakes(), workflow=workflow)
    assert summary.timescale == 4


def test_a_failed_objective_check_ends_the_build_with_the_check_and_no_rounds() -> None:
    check = ObjectiveCheck(stages=[ObjectiveStage("stage_a", False)])
    played = PlaytestResult(
        status="objective_check_failed", errors=["the objective check failed"], objective_check=check
    )
    fakes = Fakes(playtest_results=[map_result_error(played)])
    summary, _ = run(fakes)
    assert fakes.playtest_calls == 1
    assert summary.state == "failed"
    assert summary.failure == "objective_check_failed"
    assert summary.rounds_skipped == "objective_check_failed"
    assert summary.rounds == []
    assert summary.objective_check == check


def test_a_build_that_played_its_rounds_does_not_skip_them() -> None:
    summary, _ = run(Fakes())
    assert summary.rounds_skipped is None


def test_the_baseline_summary_holds_the_aim_knobs_the_puppets_used() -> None:
    aim = PuppetAim(
        path="commands",
        reaction_time=0.3,
        aim_spread=1.5,
        tracking_lag=0.1,
        turn_rate=360.0,
        decision_noise=0.1,
        turn_limits={"stand": 180.0, "sprint": 153.0},
        sprint_speed=170.17,
    )
    played = PlaytestResult(status="ok", rounds=[OK_ROUND], files=["server.log"], puppet_aim=aim)

    summary, _ = run_baseline(Fakes(baseline_results=[played]))

    assert summary.puppet_aim == aim
    assert json.loads(summary_json(summary))["puppet_aim"] == {
        "path": "commands",
        "reaction_time": 0.3,
        "aim_spread": 1.5,
        "tracking_lag": 0.1,
        "turn_rate": 360.0,
        "decision_noise": 0.1,
        "turn_limits": {"sprint": 153.0, "stand": 180.0},
        "sprint_speed": 170.17,
    }
    stock, _ = run_baseline(Fakes())
    assert stock.puppet_aim is None


def test_the_summary_holds_the_theater_hash_the_playtest_reported() -> None:
    theater = TheaterRecord(merged_sha256="ab" * 32, source="insurgency_misc_dir.vpk")
    played = PlaytestResult(status="ok", rounds=[OK_ROUND], files=["server.log"], theater=theater)

    summary, _ = run_baseline(Fakes(baseline_results=[played]))

    assert json.loads(summary_json(summary))["theater"] == {
        "merged_sha256": "ab" * 32,
        "source": "insurgency_misc_dir.vpk",
    }
    again, _ = run_baseline(Fakes(baseline_results=[played]))
    assert again.theater == summary.theater == theater


def test_the_summary_holds_why_the_theater_was_not_read() -> None:
    played = PlaytestResult(
        status="ok", rounds=[OK_ROUND], files=["server.log"], theater_error="theater archive not found"
    )

    summary, _ = run_baseline(Fakes(baseline_results=[played]))

    document = json.loads(summary_json(summary))
    assert document["theater"] is None
    assert document["theater_error"] == "theater archive not found"


def test_summary_json_holds_the_queue_seconds_and_is_byte_identical() -> None:
    summary = BuildSummary(build_id="build-X", map_name="m", state="succeeded", queue_seconds=12.5)
    first = summary_json(summary)
    assert first == summary_json(summary)
    assert json.loads(first)["queue_seconds"] == 12.5
    assert json.loads(summary_json(BuildSummary(build_id="b", map_name="m", state="failed")))["queue_seconds"] is None


def test_queue_seconds_run_from_the_submit_to_the_first_activity_start() -> None:
    started = time.time() + 30
    summary, _ = run(Fakes(compile_results=[CompileResult(status="ok", started_epoch=started)]))
    assert summary.queue_seconds is not None
    assert 25 <= summary.queue_seconds <= 31


def test_a_map_result_error_still_gives_the_queue_seconds() -> None:
    leak = CompileResult(status="leak", errors=["x"], started_epoch=time.time() + 20)
    summary, _ = run(Fakes(compile_results=[map_result_error(leak)]))
    assert summary.queue_seconds is not None
    assert 15 <= summary.queue_seconds <= 21


def test_a_build_whose_activities_report_no_start_has_no_queue_seconds() -> None:
    summary, _ = run(Fakes())
    assert summary.queue_seconds is None


async def run_engine_check(result: EngineCheckResult, gateway_tag: str | None) -> BuildSummary:
    @activity.defn(name="engine_check")
    async def engine_check(_: EngineCheckInput) -> EngineCheckResult:
        return result

    @activity.defn(name="write_summary")
    async def write(_: SummaryInput) -> None:
        return None

    env = await start_test_server()
    worker = Worker(env.client, task_queue=TASK_QUEUE, workflows=[EngineCheck], activities=[engine_check, write])
    async with env, worker:
        build_id = f"build-{uuid.uuid4().hex[:26].upper()}"
        check = EngineCheckInput(
            build_id=build_id, map_name="fixture_measure", weapons={}, gateway_builder_tag=gateway_tag
        )
        summary: BuildSummary = await env.client.execute_workflow(
            "EngineCheck", check, id=build_id, task_queue=TASK_QUEUE, result_type=BuildSummary
        )
        return summary


@pytest.mark.parametrize("worker_tag", ["sha-oldoldoldold", None])
def test_an_engine_check_from_another_builder_image_fails_the_build_and_names_both_tags(
    worker_tag: str | None,
) -> None:
    summary = asyncio.run(run_engine_check(EngineCheckResult(status="ok", builder_tag=worker_tag), "sha-newnewnewnew"))
    assert summary.state == "failed"
    assert summary.failure == "engine_check_failed"
    assert "sha-newnewnewnew" in summary.errors[0]
    assert (worker_tag or "unknown") in summary.errors[0]


def test_an_engine_check_from_the_gateways_builder_image_succeeds() -> None:
    summary = asyncio.run(
        run_engine_check(EngineCheckResult(status="ok", builder_tag="sha-newnewnewnew"), "sha-newnewnewnew")
    )
    assert summary.state == "succeeded"


def test_the_summary_marks_a_round_that_played_with_another_team_size() -> None:
    full = replace(OK_ROUND, security_bots=8, insurgent_bots=8)
    short = replace(OK_ROUND, security_bots=8, insurgent_bots=4)
    played = PlaytestResult(status="ok", rounds=[full, short])
    summary, _ = run_baseline(Fakes(baseline_results=[played]), rounds=2, bots_per_team=8)
    assert summary.team_size_mismatches == ["round 2: asked for 8 insurgent, 4 played"]
    asked, _ = run_baseline(Fakes(baseline_results=[played]), rounds=2, bots_per_team=8, insurgent_bots=4)
    assert asked.team_size_mismatches == ["round 1: asked for 4 insurgent, 8 played"]
