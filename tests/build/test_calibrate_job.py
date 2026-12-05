"""The calibration job: its helpers, its activity against a stand-in ``sim calibrate`` command, and the
gateway-to-report path through Temporal's test server."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from temporalio import activity
from temporalio.api.enums.v1 import EventType
from temporalio.exceptions import ActivityError, ApplicationError, TimeoutError, TimeoutType
from temporalio.testing import ActivityEnvironment
from temporalio.worker import Worker

from mapgen.build import calibrate_job as cj
from mapgen.build.activities import BuildActivities, WorkerPaths
from mapgen.build.gateway import create_app
from mapgen.build.models import (
    CALIBRATE_TASK_QUEUE,
    TASK_QUEUE,
    BuildSummary,
    CalibrateInput,
    CalibrateResult,
    SummaryInput,
    task_queue_for,
)
from mapgen.build.workflow import Calibrate, activity_error_reason
from tests.build.temporal_server import start_test_server

TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
BASELINE_A = "build-01BASELINE000000000000AAAA"
BASELINE_B = "build-01BASELINE000000000000BBBB"
CALIBRATION = "build-01CALIBRATE000000000000CCC"

# A stand-in for `mapgen sim calibrate`: it records what it was given and writes the report.
FAKE = """
    import json, os, pathlib, sys
    args = sys.argv[1:]
    engine = pathlib.Path(args[2])
    out = pathlib.Path(args[args.index("--out") + 1])
    if os.environ.get("FAKE_FAIL"):
        print("CalibrationError: no usable baselines")
        sys.exit(1)
    seen = {m.name: sorted(r.name for r in m.iterdir()) for m in sorted(engine.iterdir())}
    summaries = sorted(
        "summary.json" for m in engine.iterdir() for r in m.iterdir() if (r / "summary.json").is_file()
    )
    if os.environ.get("FAKE_FIT"):
        out.with_name("calibration.fit.json").write_text("{}")
    if os.environ.get("FAKE_REPORT_FAIL"):
        print("MemoryError")
        sys.exit(1)
    out.write_text(json.dumps({
        "args": args[3:], "seen": seen, "summaries": summaries,
        "jax_platforms": os.environ.get("JAX_PLATFORMS"), "xla_flags": os.environ.get("XLA_FLAGS"),
    }, sort_keys=True))
"""


def fake_command(tmp_path: Path) -> tuple[str, ...]:
    script = tmp_path / "fake_calibrate.py"
    script.write_text(textwrap.dedent(FAKE))
    return (sys.executable, str(script))


def paths(tmp_path: Path) -> WorkerPaths:
    root = tmp_path / "artifacts"
    root.mkdir(exist_ok=True)
    return WorkerPaths(artifacts_root=root, calibrate_command=fake_command(tmp_path))


def make_baseline(root: Path, build_id: str) -> None:
    folder = root / build_id
    folder.mkdir(parents=True)
    (folder / "summary.json").write_text("{}")
    (folder / "request.json").write_text(json.dumps({"kind": "baseline", "map_name": "ministry_coop"}))


def job(build_id: str = CALIBRATION, **options: int) -> CalibrateInput:
    return CalibrateInput(
        build_id=build_id,
        baselines={"ministry_coop": {"run1": BASELINE_A, "run2": BASELINE_B}},
        options=options,
    )


def test_a_calibration_request_with_an_unknown_option_a_bad_id_or_no_baselines_is_refused() -> None:
    cj.check_request(job(seed=1))
    with pytest.raises(cj.CalibrateError, match="unknown option"):
        cj.check_request(job(shell=1))
    with pytest.raises(cj.CalibrateError, match="bad baseline"):
        cj.check_request(CalibrateInput(build_id=CALIBRATION, baselines={"m": {"r": "../etc"}}))
    with pytest.raises(cj.CalibrateError, match="bad baseline"):
        cj.check_request(CalibrateInput(build_id=CALIBRATION, baselines={"..": {"r": BASELINE_A}}))
    with pytest.raises(cj.CalibrateError, match="no baselines"):
        cj.check_request(CalibrateInput(build_id=CALIBRATION, baselines={}))


def test_fit_maps_at_once_is_passed_on_and_a_value_below_one_is_refused() -> None:
    cj.check_request(job(fit_maps_at_once=1))
    args = cj.arguments(job(fit_maps_at_once=3), Path("/e"), Path("/o.json"), None)
    assert args[-2:] == ["--fit-maps-at-once", "3"]
    for value in (0, -1):
        with pytest.raises(cj.CalibrateError, match="at least 1"):
            cj.check_request(job(fit_maps_at_once=value))


def test_the_command_line_lists_options_in_a_fixed_order() -> None:
    args = cj.arguments(job(population=3, seed=7), Path("/e"), Path("/o.json"), Path("/corpus"))
    assert args == [
        "sim", "calibrate", "/e", "--out", "/o.json", "--corpus", "/corpus", "--population", "3", "--seed", "7",
    ]  # fmt: skip


def test_jax_runs_on_the_cpu_with_one_thread_for_each_core_and_replaces_older_thread_flags() -> None:
    env = cj.jax_environment(12, {"XLA_FLAGS": "--other intra_op_parallelism_threads=2", "PATH": "/bin"})
    assert env["JAX_PLATFORMS"] == "cpu"
    assert env["OMP_NUM_THREADS"] == "12"
    assert env["XLA_FLAGS"].split() == [
        "--other",
        "--xla_cpu_multi_thread_eigen=true",
        "intra_op_parallelism_threads=12",
    ]
    assert env["PATH"] == "/bin"


@pytest.mark.parametrize(
    ("quota", "cpus", "expected"),
    [("1600000 100000", 64, 16), ("max 100000", 8, 8), ("150000 100000", 64, 1), ("garbage", 8, 8)],
)
def test_the_core_count_follows_the_cgroup_quota(tmp_path: Path, quota: str, cpus: int, expected: int) -> None:
    cgroup = tmp_path / "cpu.max"
    cgroup.write_text(quota)
    assert cj.available_cores(affinity=cpus, cgroup=cgroup) == expected
    assert cj.available_cores(affinity=cpus, cgroup=tmp_path / "missing") == cpus


def test_the_activity_fits_on_linked_baselines_and_writes_the_report(tmp_path: Path) -> None:
    worker_paths = paths(tmp_path)
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(worker_paths.artifacts_root, build_id)
    activities = BuildActivities(worker_paths)
    result = asyncio.run(ActivityEnvironment().run(activities.calibrate, job(max_iterations=2, seed=5)))
    assert result.status == "ok"
    assert result.files == ["calibration.json"]
    assert result.fit_seconds is not None
    assert result.peak_rss_mib is not None
    assert result.cores is not None
    report = json.loads((worker_paths.artifacts_root / CALIBRATION / "calibration.json").read_text())
    assert report["seen"] == {"ministry_coop": ["run1", "run2"]}
    assert report["summaries"] == ["summary.json", "summary.json"]
    assert report["args"] == [
        "--out",
        str(worker_paths.artifacts_root / CALIBRATION / "calibration.json"),
        "--max-iterations",
        "2",
        "--seed",
        "5",
    ]
    assert report["jax_platforms"] == "cpu"
    assert f"intra_op_parallelism_threads={result.cores}" in report["xla_flags"]


def test_a_failed_fit_is_a_result_with_the_command_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    worker_paths = paths(tmp_path)
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(worker_paths.artifacts_root, build_id)
    monkeypatch.setenv("FAKE_FAIL", "1")
    result = asyncio.run(ActivityEnvironment().run(BuildActivities(worker_paths).calibrate, job()))
    assert result.status == "failed"
    assert result.files == []
    assert any("no usable baselines" in line for line in result.errors)


def test_a_baseline_missing_from_the_volume_is_not_retried(tmp_path: Path) -> None:
    worker_paths = paths(tmp_path)
    make_baseline(worker_paths.artifacts_root, BASELINE_A)
    with pytest.raises(ApplicationError, match=r"no summary\.json") as raised:
        asyncio.run(ActivityEnvironment().run(BuildActivities(worker_paths).calibrate, job()))
    assert raised.value.non_retryable


def test_calibrations_have_their_own_queue_unless_one_queue_serves_everything() -> None:
    assert task_queue_for("calibrate", {}) == CALIBRATE_TASK_QUEUE == "mapgen-build-calibrate"
    assert task_queue_for("calibrate", {"MAPGEN_SINGLE_QUEUE": "1"}) == TASK_QUEUE


async def _post(http: TestClient[Any, Any], body: dict[str, Any]) -> Any:
    return await http.post("/calibrations", data=json.dumps(body).encode(), headers=AUTH)


def test_a_submitted_calibration_runs_on_its_queue_and_serves_its_report(tmp_path: Path) -> None:
    worker_paths = paths(tmp_path)
    root = worker_paths.artifacts_root
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(root, build_id)

    async def go() -> None:
        env = await start_test_server()
        async with env:
            app = create_app(env.client, TOKEN, root)
            async with TestClient(TestServer(app)) as http:
                activities = BuildActivities(worker_paths)
                async with Worker(
                    env.client,
                    task_queue=CALIBRATE_TASK_QUEUE,
                    workflows=[Calibrate],
                    activities=activities.activities(),
                ):
                    resp = await _post(
                        http,
                        {"baselines": {"ministry_coop": {"a": BASELINE_A, "b": BASELINE_B}}, "options": {"seed": 3}},
                    )
                    assert resp.status == 202, await resp.text()
                    build_id = (await resp.json())["build_id"]
                    started = await env.client.get_workflow_handle(build_id).describe()
                    assert started.workflow_type == "Calibrate"
                    assert started.task_queue == CALIBRATE_TASK_QUEUE
                    await env.client.get_workflow_handle(build_id, result_type=BuildSummary).result()
                    body = await (await http.get(f"/builds/{build_id}", headers=AUTH)).json()
                    assert body["state"] == "succeeded"
                    assert body["summary"]["kind"] == "calibrate"
                    assert body["summary"]["cores"] >= 1
                    assert body["summary"]["fit_seconds"] is not None
                    assert body["files"] == ["calibration.json", "summary.json"]
                    report = await http.get(f"/builds/{build_id}/calibration.json", headers=AUTH)
                    assert json.loads(await report.read())["seen"] == {"ministry_coop": ["a", "b"]}
                    assert (await http.get(f"/builds/{build_id}/request.json", headers=AUTH)).status == 404

    asyncio.run(go())


def test_a_calibration_of_builds_that_are_not_baselines_is_refused_and_stores_nothing(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    make_baseline(root, BASELINE_A)
    (root / BASELINE_B).mkdir()
    (root / BASELINE_B / "request.json").write_text(json.dumps({"kind": "build", "map_name": "mg_x"}))

    async def go() -> None:
        env = await start_test_server()
        async with env, TestClient(TestServer(create_app(env.client, TOKEN, root))) as http:
            for baselines in (
                {"ministry_coop": {"a": BASELINE_B}},
                {"ministry_coop": {"a": "build-01UNKNOWN0000000000000000"}},
                {"ministry_coop": {"a": BASELINE_A}, "../x": {"a": BASELINE_A}},
            ):
                resp = await _post(http, {"baselines": baselines})
                assert resp.status == 400, baselines
            assert (await _post(http, {"baselines": {"m": {"a": BASELINE_A}}, "options": {"x": 1}})).status == 400
            assert (await http.post("/calibrations", data=b"{", headers=AUTH)).status == 400
        assert sorted(p.name for p in root.iterdir()) == sorted([BASELINE_A, BASELINE_B])

    asyncio.run(go())


# A stand-in that prints a progress line, then waits for the test to see it before it ends.
SLOW_FAKE = """
    import pathlib, sys, time
    args = sys.argv[1:]
    out = pathlib.Path(args[args.index("--out") + 1])
    print("calibrate: building maps", file=sys.stderr, flush=True)
    gate = pathlib.Path(sys.argv[0]).with_name("gate")
    for _ in range(300):
        if gate.exists():
            break
        time.sleep(0.1)
    print("calibrate: fitting", file=sys.stderr, flush=True)
    out.write_text("{}")
"""


def test_progress_lines_reach_the_pod_log_and_the_build_log_while_the_fit_runs(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    asyncio.run(progress_lines_stream(tmp_path, capfd))


async def progress_lines_stream(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    script = tmp_path / "slow_calibrate.py"
    script.write_text(textwrap.dedent(SLOW_FAKE))
    root = tmp_path / "artifacts"
    root.mkdir()
    worker_paths = WorkerPaths(artifacts_root=root, calibrate_command=(sys.executable, str(script)))
    make_baseline(worker_paths.artifacts_root, BASELINE_A)
    make_baseline(worker_paths.artifacts_root, BASELINE_B)
    log = worker_paths.artifacts_root / CALIBRATION / cj.CALIBRATE_LOG
    activities = BuildActivities(worker_paths)
    task = asyncio.create_task(ActivityEnvironment().run(activities.calibrate, job()))
    for _ in range(300):
        if log.is_file() and "building maps" in log.read_text():
            break
        await asyncio.sleep(0.1)
    assert not task.done()
    assert log.read_text() == "calibrate: building maps\n"
    assert "calibrate: building maps" in capfd.readouterr().err
    (tmp_path / "gate").write_text("")
    result = await task
    assert result.status == "ok"
    assert log.read_text() == "calibrate: building maps\ncalibrate: fitting\n"


def test_a_fit_killed_by_a_signal_is_a_failed_result_that_names_the_signal(tmp_path: Path) -> None:
    script = tmp_path / "killed.py"
    script.write_text("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
    worker_paths = WorkerPaths(
        artifacts_root=paths(tmp_path).artifacts_root, calibrate_command=(sys.executable, str(script))
    )
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(worker_paths.artifacts_root, build_id)
    result = asyncio.run(ActivityEnvironment().run(BuildActivities(worker_paths).calibrate, job()))
    assert result.status == "failed"
    assert "killed by SIGKILL" in result.errors[0]
    assert "out of memory" in result.errors[0]


def test_an_exit_status_and_an_unknown_signal_are_described() -> None:
    assert cj.exit_reason(2) == "sim calibrate exited 2"
    assert cj.exit_reason(-15) == "sim calibrate was killed by SIGTERM"
    assert cj.exit_reason(-200) == "sim calibrate was killed by signal 200"


def test_a_lost_pod_is_not_retried_and_its_timeout_is_named_in_the_build_failure() -> None:
    calls = {"calibrate": 0}

    @activity.defn(name="calibrate")
    async def calibrate(_: CalibrateInput) -> CalibrateResult:
        calls["calibrate"] += 1
        raise ApplicationError("pod lost")

    @activity.defn(name="write_summary")
    async def write(_: SummaryInput) -> None:
        return None

    async def go() -> list[Any]:
        env = await start_test_server()
        async with (
            env,
            Worker(env.client, task_queue=CALIBRATE_TASK_QUEUE, workflows=[Calibrate], activities=[calibrate, write]),
        ):
            handle = await env.client.start_workflow(
                "Calibrate",
                CalibrateInput(build_id=CALIBRATION, baselines={"m": {"a": BASELINE_A}}),
                id=CALIBRATION,
                task_queue=CALIBRATE_TASK_QUEUE,
                result_type=BuildSummary,
            )
            summary = await handle.result()
            assert summary.failure == "infrastructure"
            return list((await handle.fetch_history()).events)

    events = asyncio.run(go())
    scheduled = next(
        e.activity_task_scheduled_event_attributes
        for e in events
        if e.event_type == EventType.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
        and e.activity_task_scheduled_event_attributes.activity_type.name == "calibrate"
    )
    assert calls["calibrate"] == 1
    assert scheduled.retry_policy.maximum_attempts == 1
    assert scheduled.heartbeat_timeout.ToTimedelta() == timedelta(minutes=2)


@pytest.mark.parametrize(
    ("kind", "words"),
    [
        (TimeoutType.HEARTBEAT, "no heartbeat"),
        (TimeoutType.START_TO_CLOSE, "time limit"),
        (TimeoutType.SCHEDULE_TO_START, "no worker"),
    ],
)
def test_an_activity_timeout_is_named_in_the_failure_reason(kind: TimeoutType, words: str) -> None:
    exc = ActivityError(
        "x",
        scheduled_event_id=1,
        started_event_id=2,
        identity="w",
        activity_type="calibrate",
        activity_id="1",
        retry_state=None,
    )
    exc.__cause__ = TimeoutError("Timeout", type=kind, last_heartbeat_details=[])
    reason = activity_error_reason(exc)
    assert reason.startswith("calibrate timed out: ")
    assert words in reason


def test_a_fit_saved_before_a_failing_report_is_listed_in_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker_paths = paths(tmp_path)
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(worker_paths.artifacts_root, build_id)
    monkeypatch.setenv("FAKE_FIT", "1")
    monkeypatch.setenv("FAKE_REPORT_FAIL", "1")
    result = asyncio.run(ActivityEnvironment().run(BuildActivities(worker_paths).calibrate, job()))
    assert result.status == "failed"
    assert result.files == ["calibration.fit.json"]


def test_a_calibration_from_a_saved_fit_passes_its_path_to_the_command(tmp_path: Path) -> None:
    worker_paths = paths(tmp_path)
    root = worker_paths.artifacts_root
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(root, build_id)
    earlier = "build-01EARLIER00000000000000DDD"
    (root / earlier).mkdir()
    (root / earlier / "calibration.fit.json").write_text("{}")
    request = job()
    request.fit_from = earlier
    result = asyncio.run(ActivityEnvironment().run(BuildActivities(worker_paths).calibrate, request))
    assert result.status == "ok"
    args = json.loads((root / CALIBRATION / "calibration.json").read_text())["args"]
    assert args[args.index("--fit-from") + 1] == str(root / earlier / "calibration.fit.json")


def test_the_gateway_refuses_a_fit_from_an_unknown_build_a_build_without_a_fit_and_a_bad_id(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    make_baseline(root, BASELINE_A)
    without = "build-01NOFIT0000000000000000EEE"
    (root / without).mkdir()
    (root / without / "request.json").write_text(json.dumps({"kind": "calibrate", "map_name": "calibration"}))

    async def go() -> None:
        env = await start_test_server()
        async with env, TestClient(TestServer(create_app(env.client, TOKEN, root))) as http:
            baselines = {"ministry_coop": {"a": BASELINE_A}}
            for fit_from in ("build-01UNKNOWN0000000000000000", without, "../" + BASELINE_A, BASELINE_A):
                resp = await _post(http, {"baselines": baselines, "fit_from": fit_from})
                assert resp.status == 400, fit_from
        assert sorted(p.name for p in root.iterdir()) == sorted([BASELINE_A, without])

    asyncio.run(go())


def test_a_neutral_calibration_passes_the_flag_to_the_command(tmp_path: Path) -> None:
    worker_paths = paths(tmp_path)
    root = worker_paths.artifacts_root
    for build_id in (BASELINE_A, BASELINE_B):
        make_baseline(root, build_id)
    request = job()
    request.neutral = True
    result = asyncio.run(ActivityEnvironment().run(BuildActivities(worker_paths).calibrate, request))
    assert result.status == "ok"
    args = json.loads((root / CALIBRATION / "calibration.json").read_text())["args"]
    assert "--neutral" in args
    assert "--fit-from" not in args


def test_the_gateway_refuses_neutral_together_with_fit_from_and_stores_nothing(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    make_baseline(root, BASELINE_A)

    async def go() -> None:
        env = await start_test_server()
        async with env, TestClient(TestServer(create_app(env.client, TOKEN, root))) as http:
            baselines = {"ministry_coop": {"a": BASELINE_A}}
            both = await _post(http, {"baselines": baselines, "neutral": True, "fit_from": BASELINE_A})
            assert both.status == 400
            accepted = await _post(http, {"baselines": baselines, "neutral": True})
            assert accepted.status == 202
        assert len(list(root.iterdir())) == 2

    asyncio.run(go())
