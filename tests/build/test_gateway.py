"""The build gateway against Temporal's time-skipping test server and fake activities.

The fakes write small files made by this project; no game tool runs.
"""

from __future__ import annotations

import asyncio
import gzip
import hashlib
import io
import json
import os
import resource
import shutil
import tarfile
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from temporalio import activity
from temporalio.api.enums.v1 import PendingActivityState
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.worker import Worker
from ulid import ULID

from mapgen.build import engine_check as ec
from mapgen.build.gateway import (
    BUILD_ID,
    MAX_UPLOAD_BYTES,
    SHARED_DIR,
    UploadError,
    _workflow_state,
    check_core_model,
    create_app,
    prune_builds,
    read_baseline_request,
    read_engine_check_upload,
    read_upload,
    set_token,
    store_shared,
    store_upload,
)
from mapgen.build.models import (
    BASELINE_TASK_QUEUE,
    ENGINE_CHECK_TASK_QUEUE,
    SINGLE_QUEUE_ENV,
    TASK_QUEUE,
    BuildSummary,
    CompileInput,
    CompileResult,
    EngineCheckInput,
    EngineCheckResult,
    EngineRunResult,
    PlaytestInput,
    PlaytestResult,
    RoundResult,
    SummaryInput,
    task_queue_for,
)
from mapgen.build.plugin_source import source_sha256
from mapgen.build.summary import write_summary
from mapgen.build.workflow import Baseline, BuildMap, EngineCheck
from mapgen.sim import evolve
from tests.build.temporal_server import start_test_server

STOCK = "ministry_coop"
TOKEN = "s3cret-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
MAP = "mg_first_coop"


def make_tar(files: dict[str, bytes], extra: Callable[[tarfile.TarFile], None] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        if extra is not None:
            extra(tar)
    return buf.getvalue()


# What the baseline activity received, by build id: (tickrate, timescale).
SEEN: dict[str, tuple[int | None, int]] = {}
# Whether the round activity (build or baseline) was asked to load the director, by build id.
DIRECTOR: dict[str, bool] = {}
# The director's seconds between reinforcement waves that the round activity received, by build id.
WAVE_SECONDS: dict[str, int] = {}
# The director's cache range and cache seconds that the round activity received, by build id.
CACHE_CHARGE: dict[str, tuple[int, int]] = {}
SECURITY_BOTS: dict[str, int] = {}
PUPPETS: dict[str, int] = {}
# The builds that the compile activity ran for, and the `from_build` that the round activity received.
COMPILED: list[str] = []
FROM_BUILD: dict[str, str | None] = {}
ROUNDS_ASKED: dict[str, int] = {}
# The weapon table the engine_check activity received, by build id.
ENGINE_REQUESTS: dict[str, EngineCheckInput] = {}
ENGINE_WEAPONS: dict[str, dict[str, str]] = {}
PLUGIN_HASH = "ab" * 32


def good_files(**options: Any) -> dict[str, bytes]:
    return {
        f"{MAP}.vmf": b"versioninfo {}\n",
        f"{MAP}.txt": b'"checkpoint" {}\n',
        "options.json": json.dumps({"map_name": MAP, **options}).encode(),
    }


def activities(root: Path, compile_status: str) -> list[Callable[..., Any]]:
    @activity.defn(name="compile")
    async def compile_(arg: CompileInput) -> CompileResult:
        COMPILED.append(arg.build_id)
        folder = root / arg.build_id
        (folder / "compile.log").write_text("vbsp ...\n")
        (folder / f"{arg.map_name}.lin").write_text("0 0 0\n")
        if compile_status != "ok":
            return CompileResult(status="leak", errors=["**** leaked ****"], files=["compile.log"])
        (folder / f"{arg.map_name}.bsp").write_bytes(b"VBSP-made-by-this-test")
        return CompileResult(status="ok", files=["compile.log", f"{arg.map_name}.bsp"])

    @activity.defn(name="playtest")
    async def playtest(arg: PlaytestInput) -> PlaytestResult:
        DIRECTOR[arg.build_id] = arg.director
        WAVE_SECONDS[arg.build_id] = arg.director_wave_seconds
        CACHE_CHARGE[arg.build_id] = (arg.director_cache_range, arg.director_cache_seconds)
        SECURITY_BOTS[arg.build_id] = arg.director_security_bots
        PUPPETS[arg.build_id] = arg.puppets
        FROM_BUILD[arg.build_id] = arg.from_build
        ROUNDS_ASKED[arg.build_id] = arg.rounds
        folder = root / arg.build_id
        if arg.rounds == 0 or arg.from_build is not None:
            (folder / f"{arg.map_name}.nav").write_bytes(b"nav-made-by-this-test")
        if arg.from_build is not None:
            (folder / f"{arg.map_name}.bsp").write_bytes((root / arg.from_build / f"{arg.map_name}.bsp").read_bytes())
        if arg.rounds == 0:
            return PlaytestResult(status="ok", nav_area_count=40, files=[f"{arg.map_name}.nav"])
        (folder / "server.log").write_text("L round started\n")
        rounds = [RoundResult(minutes=15.0, end_reason="time", kills=30, stuck_events=1, bots=12)]
        return PlaytestResult(status="ok", nav_area_count=40, rounds=rounds, files=["server.log"])

    @activity.defn(name="baseline")
    async def baseline(arg: PlaytestInput) -> PlaytestResult:
        SEEN[arg.build_id] = (arg.tickrate, arg.timescale)
        DIRECTOR[arg.build_id] = arg.director
        WAVE_SECONDS[arg.build_id] = arg.director_wave_seconds
        CACHE_CHARGE[arg.build_id] = (arg.director_cache_range, arg.director_cache_seconds)
        SECURITY_BOTS[arg.build_id] = arg.director_security_bots
        PUPPETS[arg.build_id] = arg.puppets
        folder = root / arg.build_id
        (folder / "server.log").write_text("L push round started\n" if arg.mode == "push" else "L round started\n")
        # Stand-ins for game files that must never be served, even if they reached the folder.
        for name in (f"{arg.map_name}.bsp", f"{arg.map_name}.nav", "compile.log", f"{arg.map_name}.lin"):
            (folder / name).write_bytes(b"made-by-this-test")
        rounds = [RoundResult(minutes=15.0, end_reason="time", kills=30, stuck_events=3, bots=12)] * arg.rounds
        return PlaytestResult(status="ok", rounds=rounds, files=["server.log"])

    @activity.defn(name="engine_check")
    async def engine_check(arg: EngineCheckInput) -> EngineCheckResult:
        ENGINE_WEAPONS[arg.build_id] = dict(arg.weapons)
        ENGINE_REQUESTS[arg.build_id] = arg
        folder = root / arg.build_id
        for name in ("measure.json", "aim.json", "engine-aim.log", f"{arg.map_name}.bsp"):
            (folder / name).write_text("made-by-this-test\n")
        failed = "weapon_crashes" in arg.weapons
        runs = [EngineRunResult(name="aim", status="crashed" if failed else "ok", seconds=12.5)]
        return EngineCheckResult(
            status="runs_failed" if failed else "ok",
            bsp_cached=True,
            runs=runs,
            files=["aim.json", "engine-aim.log", "measure.json"],
            errors=["aim: crashed: the server exited"] if failed else [],
            plugin="tar" if (folder / "plugin").is_dir() else "baked",
            plugin_sha256=PLUGIN_HASH if (folder / "plugin").is_dir() else None,
        )

    @activity.defn(name="write_summary")
    async def write(arg: SummaryInput) -> None:
        arg.summary.builder_tag = "sha-0123456789ab"
        write_summary(arg.summary, root / arg.summary.build_id)

    return [compile_, playtest, baseline, engine_check, write]


@asynccontextmanager
async def gateway(
    root: Path, compile_status: str = "ok", worker: bool = True
) -> AsyncGenerator[tuple[TestClient[Any, Any], Client]]:
    env = await start_test_server()
    async with env:
        app = create_app(env.client, TOKEN, root)
        async with TestClient(TestServer(app)) as http:
            if worker:
                acts = activities(root, compile_status)
                async with AsyncExitStack() as stack:
                    for queue in (TASK_QUEUE, BASELINE_TASK_QUEUE, ENGINE_CHECK_TASK_QUEUE):
                        await stack.enter_async_context(
                            Worker(
                                env.client,
                                task_queue=queue,
                                workflows=[BuildMap, Baseline, EngineCheck],
                                activities=acts,
                            )
                        )
                    yield http, env.client
            else:
                yield http, env.client


@asynccontextmanager
async def refusing_gateway(root: Path) -> AsyncGenerator[TestClient[Any, Any]]:
    """A gateway for requests it refuses before it asks Temporal: it starts no test server.

    Its client has nothing on it, so a request that does reach Temporal is answered 500.
    """
    async with TestClient(TestServer(create_app(cast(Client, object()), TOKEN, root))) as http:
        yield http


async def submit(http: TestClient[Any, Any], body: bytes) -> str:
    resp = await http.post("/builds", data=body, headers=AUTH)
    assert resp.status == 202, await resp.text()
    build_id: str = (await resp.json())["build_id"]
    return build_id


def baseline_body(**fields: Any) -> bytes:
    return json.dumps({"map": STOCK, **fields}).encode()


async def finished(http: TestClient[Any, Any], client: Client, build_id: str) -> dict[str, Any]:
    await client.get_workflow_handle(build_id, result_type=BuildSummary).result()
    resp = await http.get(f"/builds/{build_id}", headers=AUTH)
    assert resp.status == 200
    body: dict[str, Any] = await resp.json()
    return body


def test_successful_build_is_stored_started_and_served(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            build_id = await submit(http, make_tar(good_files(rounds=2)))
            assert BUILD_ID.fullmatch(build_id)
            folder = tmp_path / build_id
            assert (folder / f"{MAP}.vmf").read_bytes() == b"versioninfo {}\n"
            assert (folder / f"{MAP}.txt").read_bytes() == b'"checkpoint" {}\n'
            started = await client.get_workflow_handle(build_id).describe()
            assert started.id == build_id
            assert started.workflow_type == "BuildMap"

            body = await finished(http, client, build_id)
            assert body["state"] == "succeeded"
            assert body["failure"] is None
            assert body["builder_tag"] == "sha-0123456789ab"
            assert body["summary"]["rounds_requested"] == 2
            assert body["files"] == sorted(["compile.log", f"{MAP}.bsp", f"{MAP}.lin", "server.log", "summary.json"])
            bsp = await http.get(f"/builds/{build_id}/{MAP}.bsp", headers=AUTH)
            assert bsp.status == 200
            assert await bsp.read() == b"VBSP-made-by-this-test"
            summary = await http.get(f"/builds/{build_id}/summary.json", headers=AUTH)
            assert json.loads(await summary.read())["state"] == "succeeded"

    asyncio.run(go())


def test_failed_build_reports_failure_and_the_files_it_got_to(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, compile_status="leak") as (http, client):
            build_id = await submit(http, make_tar(good_files()))
            body = await finished(http, client, build_id)
            assert body["state"] == "failed"
            assert body["failure"] == "leak"
            assert body["summary"]["errors"] == ["**** leaked ****"]
            assert body["files"] == sorted(["compile.log", f"{MAP}.lin", "summary.json"])
            log = await http.get(f"/builds/{build_id}/compile.log", headers=AUTH)
            assert log.status == 200

    asyncio.run(go())


def test_build_without_a_worker_is_queued_and_unknown_builds_are_not_found(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, client):
            build_id = await submit(http, make_tar(good_files()))
            resp = await http.get(f"/builds/{build_id}", headers=AUTH)
            assert (await resp.json())["state"] == "queued"
            await client.get_workflow_handle(build_id).terminate("pod lost")
            body = await (await http.get(f"/builds/{build_id}", headers=AUTH)).json()
            assert (body["state"], body["failure"]) == ("failed", "infrastructure")
            missing = await http.get(f"/builds/build-{ULID()}", headers=AUTH)
            assert missing.status == 404

    asyncio.run(go())


def test_the_calibrations_path_is_not_found(tmp_path: Path) -> None:
    async def go() -> None:
        async with refusing_gateway(tmp_path) as http:
            assert (await http.post("/calibrations", data=b"{}", headers=AUTH)).status == 404

    asyncio.run(go())


def test_a_queued_build_can_be_cancelled_and_a_finished_one_cannot(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, _client):
            build_id = await submit(http, make_tar(good_files()))
            resp = await http.post(f"/builds/{build_id}/cancel", headers=AUTH)
            assert resp.status == 200
            body = await (await http.get(f"/builds/{build_id}", headers=AUTH)).json()
            assert body["state"] == "failed"
            again = await http.post(f"/builds/{build_id}/cancel", headers=AUTH)
            assert again.status == 409
            missing = await http.post(f"/builds/build-{ULID()}/cancel", headers=AUTH)
            assert missing.status == 404

    asyncio.run(go())


def test_build_temporal_forgot_is_read_from_its_summary(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, _):
            build_id = f"build-{ULID()}"
            folder = tmp_path / build_id
            (folder).mkdir()
            (folder / "request.json").write_text(json.dumps({"map_name": MAP}))
            write_summary(BuildSummary(build_id=build_id, map_name=MAP, state="failed", failure="nav_failed"), folder)
            body = await (await http.get(f"/builds/{build_id}", headers=AUTH)).json()
            assert (body["state"], body["failure"], body["files"]) == ("failed", "nav_failed", ["summary.json"])

    asyncio.run(go())


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/builds"),
        ("POST", "/baselines"),
        ("GET", "/builds/build-01JZZZZZZZZZZZZZZZZZZZZZZZ"),
        ("GET", "/builds/x/summary.json"),
    ],
)
@pytest.mark.parametrize("header", [None, "Bearer wrong", f"Basic {TOKEN}", f"Bearer {TOKEN}x"])
def test_every_call_but_healthz_needs_the_token(tmp_path: Path, method: str, path: str, header: str | None) -> None:
    async def go() -> None:
        async with refusing_gateway(tmp_path) as http:
            headers = {} if header is None else {"Authorization": header}
            body = baseline_body() if path == "/baselines" else make_tar(good_files())
            resp = await http.request(method, path, headers=headers, data=body)
            assert resp.status == 401
            assert list(tmp_path.iterdir()) == []

    asyncio.run(go())


def test_healthz_reports_the_builder_tag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-0123456789ab")

    async def go() -> None:
        env = await start_test_server()
        async with env, TestClient(TestServer(create_app(env.client, TOKEN, tmp_path))) as http:
            assert (await (await http.get("/healthz")).json())["builder_tag"] == "sha-0123456789ab"

    asyncio.run(go())


def test_healthz_needs_no_token_and_follows_temporal(tmp_path: Path) -> None:
    async def go() -> None:
        env = await start_test_server()
        async with env:
            app = create_app(env.client, TOKEN, tmp_path)
            async with TestClient(TestServer(app)) as http:
                assert (await http.get("/healthz")).status == 200
                await env.shutdown()
                assert (await http.get("/healthz")).status == 503

    asyncio.run(go())


def _symlink(tar: tarfile.TarFile) -> None:
    info = tarfile.TarInfo(f"{MAP}.txt")
    info.type = tarfile.SYMTYPE
    info.linkname = "/etc/passwd"
    tar.addfile(info)


def _hardlink(tar: tarfile.TarFile) -> None:
    info = tarfile.TarInfo(f"{MAP}.txt")
    info.type = tarfile.LNKTYPE
    info.linkname = f"{MAP}.vmf"
    tar.addfile(info)


def _folder(tar: tarfile.TarFile) -> None:
    info = tarfile.TarInfo("sub")
    info.type = tarfile.DIRTYPE
    tar.addfile(info)


def _without(name: str) -> dict[str, bytes]:
    files = good_files()
    del files[name]
    return files


def _renamed(old: str, new: str) -> dict[str, bytes]:
    files = good_files()
    files[new] = files.pop(old)
    return files


BAD_UPLOADS: dict[str, bytes] = {
    "absolute path": make_tar(_renamed(f"{MAP}.txt", f"/tmp/{MAP}.txt")),
    "parent path": make_tar(_renamed(f"{MAP}.txt", f"../{MAP}.txt")),
    "sub folder": make_tar(_renamed(f"{MAP}.txt", f"sub/{MAP}.txt")),
    "symlink": make_tar(_without(f"{MAP}.txt"), _symlink),
    "hard link": make_tar(_without(f"{MAP}.txt"), _hardlink),
    "directory": make_tar(good_files(), _folder),
    "extra file": make_tar({**good_files(), "evil.sh": b"x"}),
    "missing script": make_tar(_without(f"{MAP}.txt")),
    "missing options": make_tar(_without("options.json")),
    "rounds above 3": make_tar(good_files(rounds=4)),
    "tickrate 15": make_tar(good_files(tickrate=15)),
    "tickrate 67": make_tar(good_files(tickrate=67)),
    "timescale 17": make_tar(good_files(timescale=17)),
    "round minutes below 5": make_tar(good_files(round_minutes=4)),
    "unknown option": make_tar(good_files(colour="red")),
    "map name with a path": make_tar({**_without("options.json"), "options.json": b'{"map_name": "../x"}'}),
    "not a tar": b"hello",
}


@pytest.mark.parametrize("name", sorted(BAD_UPLOADS))
def test_bad_upload_is_rejected_and_nothing_is_stored(tmp_path: Path, name: str) -> None:
    async def go() -> None:
        async with refusing_gateway(tmp_path) as http:
            resp = await http.post("/builds", data=BAD_UPLOADS[name], headers=AUTH)
            assert resp.status == 400, await resp.text()
            assert list(tmp_path.iterdir()) == []

    asyncio.run(go())


PATH_MAP_NAMES = ["../../x", "/tmp/x", "a/b", "a\nb", "-x"]


@pytest.mark.parametrize("map_name", PATH_MAP_NAMES)
def test_map_name_that_is_not_a_plain_name_is_rejected_and_nothing_is_written(tmp_path: Path, map_name: str) -> None:
    root = tmp_path / "work" / "artifacts"
    root.mkdir(parents=True)
    body = make_tar(
        {
            f"{map_name}.vmf": b"written outside\n",
            f"{map_name}.txt": b"also outside\n",
            "options.json": json.dumps({"map_name": map_name}).encode(),
        }
    )

    async def go() -> None:
        async with refusing_gateway(root) as http:
            resp = await http.post("/builds", data=body, headers=AUTH)
            assert resp.status == 400, await resp.text()

    asyncio.run(go())
    assert list(root.iterdir()) == []
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == ["work", "work/artifacts"]


@pytest.mark.parametrize("name", ["../x.vmf", "../../x.txt", "/tmp/x.vmf", "sub/x.vmf", "..", "."])
def test_store_upload_refuses_a_name_outside_the_build_folder(tmp_path: Path, name: str) -> None:
    folder = tmp_path / "artifacts" / "build"
    with pytest.raises(UploadError):
        store_upload(folder, {f"{MAP}.vmf": b"v", name: b"x"})
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == []


def test_valid_upload_writes_only_inside_its_build_folder(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()

    async def go() -> str:
        async with gateway(root, worker=False) as (http, _):
            return await submit(http, make_tar(good_files()))

    build_id = asyncio.run(go())
    folder = (root / build_id).resolve()
    written = sorted(tmp_path.rglob("*"))
    assert written == sorted([root, root / build_id, *(root / build_id).iterdir()])
    for path in (root / build_id).iterdir():
        assert path.resolve().parent == folder
    assert sorted(p.name for p in (root / build_id).iterdir()) == sorted([f"{MAP}.txt", f"{MAP}.vmf", "request.json"])


def test_upload_size_is_bounded_at_fifty_megabytes(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, _):
            at_limit = await http.post("/builds", data=b"\0" * MAX_UPLOAD_BYTES, headers=AUTH)
            assert at_limit.status == 400  # read in full, then refused as not a tar
            over = await http.post("/builds", data=b"\0" * (MAX_UPLOAD_BYTES + 1), headers=AUTH)
            assert over.status == 413

    asyncio.run(go())


def test_unpacked_size_is_bounded() -> None:
    def with_vmf_of(size: int) -> bytes:
        options = good_files()["options.json"]
        return make_tar({f"{MAP}.vmf": b"\0" * (size - len(options) - 1), f"{MAP}.txt": b"x", "options.json": options})

    options, _ = read_upload(with_vmf_of(MAX_UPLOAD_BYTES))
    assert options.map_name == MAP
    with pytest.raises(UploadError, match="larger"):
        read_upload(with_vmf_of(MAX_UPLOAD_BYTES + 1))


def test_artifact_endpoint_serves_only_build_outputs(tmp_path: Path) -> None:
    secret = tmp_path.parent / "secret.txt"
    secret.write_text("not an artifact")

    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            build_id = await submit(http, make_tar(good_files()))
            await finished(http, client, build_id)
            folder = tmp_path / build_id
            (folder / "server.log").unlink()
            (folder / "server.log").symlink_to(secret)
            for name in [
                f"{MAP}.vmf",
                "request.json",
                "server.log",
                "..%2Fsecret.txt",
                "%2E%2E",
                "other_coop.bsp",
            ]:
                resp = await http.get(f"/builds/{build_id}/{name}", headers=AUTH)
                assert resp.status == 404, name
            for bad_id in ["..", "build-..", "%2E%2E", build_id.lower()]:
                resp = await http.get(f"/builds/{bad_id}/summary.json", headers=AUTH)
                assert resp.status == 404, bad_id
            body = await (await http.get(f"/builds/{build_id}", headers=AUTH)).json()
            assert "server.log" not in body["files"]

    asyncio.run(go())


def test_artifact_endpoint_serves_the_x64_server_console(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            build_id = await submit(http, make_tar(good_files()))
            await finished(http, client, build_id)
            (tmp_path / build_id / "server-x64.log").write_text("console line\n")
            resp = await http.get(f"/builds/{build_id}/server-x64.log", headers=AUTH)
            assert resp.status == 200
            assert await resp.text() == "console line\n"
            body = await (await http.get(f"/builds/{build_id}", headers=AUTH)).json()
            assert "server-x64.log" in body["files"]

    asyncio.run(go())


def test_builds_older_than_fourteen_days_are_deleted(tmp_path: Path) -> None:
    now = datetime(2026, 12, 1, tzinfo=UTC)
    limit = now - timedelta(days=14)
    kept = f"build-{ULID.from_datetime(limit)}"
    old = f"build-{ULID.from_datetime(limit - timedelta(milliseconds=1))}"
    for name in (kept, old, "lost+found"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "summary.json").write_text("{}")

    assert prune_builds(tmp_path, now) == [old]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([kept, "lost+found"])


def test_baseline_plays_a_stock_map_and_serves_only_its_log_and_summary(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/baselines", data=baseline_body(rounds=2), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            assert BUILD_ID.fullmatch(build_id)
            started = await client.get_workflow_handle(build_id).describe()
            assert started.workflow_type == "Baseline"

            body = await finished(http, client, build_id)
            assert body["state"] == "succeeded"
            assert body["files"] == ["server.log", "summary.json"]
            assert body["summary"]["kind"] == "baseline"
            assert body["summary"]["map_name"] == STOCK
            assert [r["stuck_rate"] for r in body["summary"]["rounds"]] == [pytest.approx(3 / 180, abs=1e-6)] * 2
            log = await http.get(f"/builds/{build_id}/server.log", headers=AUTH)
            assert await log.read() == b"L round started\n"
            summary = await http.get(f"/builds/{build_id}/summary.json", headers=AUTH)
            assert json.loads(await summary.read())["kind"] == "baseline"
            for name in [f"{STOCK}.bsp", f"{STOCK}.nav", f"{STOCK}.lin", "compile.log", "request.json"]:
                assert (tmp_path / build_id / name).is_file()
                resp = await http.get(f"/builds/{build_id}/{name}", headers=AUTH)
                assert resp.status == 404, name

    asyncio.run(go())


def test_baseline_mode_push_reaches_the_activity_and_the_default_is_checkpoint(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            logs = {}
            for mode in (None, "push"):
                fields = {} if mode is None else {"mode": mode}
                resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                logs[mode] = await (await http.get(f"/builds/{build_id}/server.log", headers=AUTH)).read()
            assert logs == {None: b"L round started\n", "push": b"L push round started\n"}

    asyncio.run(go())


BAD_BASELINES: dict[str, bytes] = {
    "parent path": baseline_body(map=f"../{STOCK}"),
    "absolute path": baseline_body(map="/etc/passwd"),
    "sub folder": baseline_body(map=f"maps/{STOCK}"),
    "file name": baseline_body(map=f"{STOCK}.bsp"),
    "upper case": baseline_body(map="Ministry_coop"),
    "empty name": baseline_body(map=""),
    "name too long": baseline_body(map="a" * 65),
    "a generated map": baseline_body(map="mg_first_coop"),
    "name not a string": baseline_body(map=1),
    "push on a generated map": baseline_body(map="mg_first_coop", mode="push"),
    "an unknown mode": baseline_body(mode="deathmatch"),
    "missing map": json.dumps({"rounds": 1}).encode(),
    "rounds above 3": baseline_body(rounds=4),
    "rounds below 1": baseline_body(rounds=0),
    "round minutes above 30": baseline_body(round_minutes=31),
    "unknown key": baseline_body(colour="red"),
    "timescale 0": baseline_body(timescale=0),
    "timescale 17": baseline_body(timescale=17),
    "tickrate 15": baseline_body(tickrate=15),
    "tickrate 67": baseline_body(tickrate=67),
    "not json": b"hello",
    "a tar upload": make_tar(good_files()),
}


@pytest.mark.parametrize("name", sorted(BAD_BASELINES))
def test_bad_baseline_request_is_refused_and_nothing_is_stored(tmp_path: Path, name: str) -> None:
    async def go() -> None:
        async with refusing_gateway(tmp_path) as http:
            resp = await http.post("/baselines", data=BAD_BASELINES[name], headers=AUTH)
            assert resp.status == 400, await resp.text()
            assert list(tmp_path.iterdir()) == []

    asyncio.run(go())


def test_baseline_request_size_is_bounded_at_fifty_megabytes(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, _):
            body = baseline_body()
            at_limit = await http.post("/baselines", data=body + b" " * (MAX_UPLOAD_BYTES - len(body)), headers=AUTH)
            assert at_limit.status == 202, await at_limit.text()
            over = await http.post("/baselines", data=b" " * (MAX_UPLOAD_BYTES + 1), headers=AUTH)
            assert over.status == 413

    asyncio.run(go())


def test_fourth_member_is_refused_without_reading_further() -> None:
    files = good_files()
    read_upload(make_tar(files))  # exactly three members are accepted
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, content in {**files, "extra": b""}.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    # Garbage after the fourth header: reading on would fail as "not a tar archive".
    data = buf.getvalue()[: 512 * 2 * 3 + 512 * 2 + 512] + b"\x01" * 4096
    with pytest.raises(UploadError, match="more than 3 files"):
        read_upload(data)


def test_tar_of_many_empty_members_is_refused() -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for i in range(50_000):
            tar.addfile(tarfile.TarInfo(f"{i:08d}"))
    with pytest.raises(UploadError, match="more than 3 files"):
        read_upload(buf.getvalue())


def test_healthz_answers_while_an_upload_is_being_parsed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    started = threading.Event()
    waited: list[bool] = []

    def slow_read(data: bytes) -> Any:
        started.set()
        waited.append(release.wait(3))
        raise UploadError("stop")

    monkeypatch.setattr("mapgen.build.gateway.read_upload", slow_read)

    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, _):
            post = asyncio.ensure_future(http.post("/builds", data=b"x", headers=AUTH))
            while not started.is_set():
                await asyncio.sleep(0.01)
            health = await asyncio.wait_for(http.get("/healthz"), 5)
            assert health.status == 200
            release.set()
            assert (await post).status == 400
            assert waited == [True]  # healthz was answered before the parse gave up waiting

    try:
        asyncio.run(go())
    finally:
        release.set()


def test_tickrate_and_a_timescale_of_sixteen_reach_the_activity_and_the_request_record(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            seen = {}
            for fields in ({}, {"tickrate": 16, "timescale": 16}, {"tickrate": 66}):
                resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                stored = json.loads((tmp_path / build_id / "request.json").read_text())
                assert stored.get("tickrate") == fields.get("tickrate")
                assert ("tickrate" in stored) == ("tickrate" in fields)
                seen[json.dumps(fields)] = SEEN[build_id]
            assert seen == {"{}": (None, 4), '{"tickrate": 16, "timescale": 16}': (16, 16), '{"tickrate": 66}': (66, 4)}

    asyncio.run(go())


def test_the_director_option_reaches_the_round_activity_and_the_request_record(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            seen = {}
            for kind, fields in (("baseline", {}), ("baseline", {"director": True}), ("build", {"director": True})):
                if kind == "baseline":
                    resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                else:
                    resp = await http.post("/builds", data=make_tar(good_files(**fields)), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                stored = json.loads((tmp_path / build_id / "request.json").read_text())
                assert stored.get("director") == fields.get("director")
                seen[f"{kind} {json.dumps(fields)}"] = DIRECTOR[build_id]
            assert seen == {"baseline {}": False, 'baseline {"director": true}': True, 'build {"director": true}': True}

    asyncio.run(go())


def test_the_director_option_is_off_by_default_and_must_be_a_boolean() -> None:
    assert read_upload(make_tar(good_files()))[0].director is False
    assert read_upload(make_tar(good_files(director=True)))[0].director is True
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(director="yes")))
    assert read_baseline_request(baseline_body(map="ministry")).director is False
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", director=1))


def test_a_build_upload_accepts_a_tickrate_and_a_timescale_of_sixteen() -> None:
    options, _ = read_upload(make_tar(good_files(tickrate=32, timescale=16)))
    assert (options.tickrate, options.timescale) == (32, 16)
    options, _ = read_upload(make_tar(good_files()))
    assert (options.tickrate, options.timescale) == (None, 4)


def test_the_director_wave_seconds_reach_the_round_activity_and_the_request_record(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            for kind in ("baseline", "build"):
                fields = {"director": True, "director_wave_seconds": 45}
                if kind == "baseline":
                    resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                else:
                    resp = await http.post("/builds", data=make_tar(good_files(**fields)), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                stored = json.loads((tmp_path / build_id / "request.json").read_text())
                assert stored["director_wave_seconds"] == 45
                assert WAVE_SECONDS[build_id] == 45

    asyncio.run(go())


@pytest.mark.parametrize("seconds", [5, 300])
def test_the_director_wave_seconds_accept_five_to_three_hundred(seconds: int) -> None:
    assert read_upload(make_tar(good_files(director_wave_seconds=seconds)))[0].director_wave_seconds == seconds
    assert read_baseline_request(
        baseline_body(map="ministry", director_wave_seconds=seconds)
    ).director_wave_seconds == (seconds)


@pytest.mark.parametrize("seconds", [4, 301, "30", 30.0, True])
def test_the_director_wave_seconds_refuse_values_outside_five_to_three_hundred(seconds: object) -> None:
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(director_wave_seconds=seconds)))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", director_wave_seconds=seconds))


def test_the_director_wave_seconds_default_to_thirty() -> None:
    assert read_upload(make_tar(good_files()))[0].director_wave_seconds == 30
    assert read_baseline_request(baseline_body(map="ministry")).director_wave_seconds == 30


def test_the_director_cache_options_reach_the_round_activity_and_the_request_record(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            for kind in ("baseline", "build"):
                fields = {"director": True, "director_cache_range": 250, "director_cache_seconds": 7}
                if kind == "baseline":
                    resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                else:
                    resp = await http.post("/builds", data=make_tar(good_files(**fields)), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                stored = json.loads((tmp_path / build_id / "request.json").read_text())
                assert (stored["director_cache_range"], stored["director_cache_seconds"]) == (250, 7)
                assert CACHE_CHARGE[build_id] == (250, 7)

    asyncio.run(go())


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("director_cache_range", 50),
        ("director_cache_range", 2000),
        ("director_cache_seconds", 1),
        ("director_cache_seconds", 120),
    ],
)
def test_the_director_cache_options_accept_their_limits(option: str, value: int) -> None:
    assert getattr(read_upload(make_tar(good_files(**{option: value})))[0], option) == value
    assert getattr(read_baseline_request(baseline_body(map="ministry", **{option: value})), option) == value


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("director_cache_range", 49),
        ("director_cache_range", 2001),
        ("director_cache_range", "300"),
        ("director_cache_range", 300.0),
        ("director_cache_range", True),
        ("director_cache_seconds", 0),
        ("director_cache_seconds", 121),
        ("director_cache_seconds", "10"),
        ("director_cache_seconds", 10.0),
    ],
)
def test_the_director_cache_options_refuse_values_outside_their_limits(option: str, value: object) -> None:
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(**{option: value})))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", **{option: value}))


def test_the_director_cache_options_default_to_three_hundred_units_and_ten_seconds() -> None:
    options = read_upload(make_tar(good_files()))[0]
    assert (options.director_cache_range, options.director_cache_seconds) == (300, 10)
    baseline = read_baseline_request(baseline_body(map="ministry"))
    assert (baseline.director_cache_range, baseline.director_cache_seconds) == (300, 10)


def test_the_director_security_bots_option_reaches_the_round_activity_and_the_request_record(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            for kind in ("baseline", "build"):
                fields = {"director": True, "director_security_bots": 8}
                if kind == "baseline":
                    resp = await http.post("/baselines", data=baseline_body(map="ministry", **fields), headers=AUTH)
                else:
                    resp = await http.post("/builds", data=make_tar(good_files(**fields)), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                stored = json.loads((tmp_path / build_id / "request.json").read_text())
                assert stored["director_security_bots"] == 8
                assert SECURITY_BOTS[build_id] == 8

    asyncio.run(go())


@pytest.mark.parametrize("value", [1, 8])
def test_the_director_security_bots_option_accepts_its_limits(value: int) -> None:
    assert read_upload(make_tar(good_files(director_security_bots=value)))[0].director_security_bots == value
    assert (
        read_baseline_request(baseline_body(map="ministry", director_security_bots=value)).director_security_bots
        == value
    )


@pytest.mark.parametrize("value", [0, 9, 16, "6", 6.0, True])
def test_the_director_security_bots_option_refuses_values_outside_its_limits(value: object) -> None:
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(director_security_bots=value)))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", director_security_bots=value))


def test_the_director_security_bots_option_defaults_to_six() -> None:
    assert read_upload(make_tar(good_files()))[0].director_security_bots == 6
    assert read_baseline_request(baseline_body(map="ministry")).director_security_bots == 6


def test_the_puppets_option_reaches_the_round_activity_and_the_request_record(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            for kind in ("baseline", "build"):
                if kind == "baseline":
                    resp = await http.post("/baselines", data=baseline_body(map="ministry", puppets=6), headers=AUTH)
                else:
                    resp = await http.post("/builds", data=make_tar(good_files(puppets=6)), headers=AUTH)
                assert resp.status == 202, await resp.text()
                build_id = (await resp.json())["build_id"]
                await finished(http, client, build_id)
                assert json.loads((tmp_path / build_id / "request.json").read_text())["puppets"] == 6
                assert PUPPETS[build_id] == 6

    asyncio.run(go())


@pytest.mark.parametrize("value", [0, 32])
def test_the_puppets_option_accepts_its_limits(value: int) -> None:
    assert read_upload(make_tar(good_files(puppets=value)))[0].puppets == value
    assert read_baseline_request(baseline_body(map="ministry", puppets=value)).puppets == value


@pytest.mark.parametrize("value", [-1, 33, "6", 6.0, True])
def test_the_puppets_option_refuses_values_outside_its_limits(value: object) -> None:
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(puppets=value)))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", puppets=value))


def test_the_puppets_option_defaults_to_none() -> None:
    assert read_upload(make_tar(good_files()))[0].puppets == 0
    assert read_baseline_request(baseline_body(map="ministry")).puppets == 0


HASH = "a" * 64


def test_a_build_with_no_rounds_compiles_and_makes_the_nav_but_plays_nothing(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            build_id = await submit(http, make_tar(good_files(rounds=0)))
            body = await finished(http, client, build_id)
            assert body["state"] == "succeeded"
            assert body["summary"]["rounds"] == []
            assert f"{MAP}.bsp" in body["files"]
            assert f"{MAP}.nav" in body["files"]
            assert ROUNDS_ASKED[build_id] == 0

    asyncio.run(go())


def test_a_full_build_with_from_build_does_not_compile_again(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            compile_only = await submit(http, make_tar(good_files(rounds=0, spec_sha256=HASH)))
            await finished(http, client, compile_only)
            COMPILED.clear()
            full = await submit(
                http, make_tar(good_files(rounds=1, spec_sha256=HASH, from_build=compile_only, objective_check=True))
            )
            body = await finished(http, client, full)
            assert body["state"] == "succeeded"
            assert COMPILED == []
            assert FROM_BUILD[full] == compile_only
            assert len(body["summary"]["rounds"]) == 1
            assert (tmp_path / full / f"{MAP}.bsp").read_bytes() == b"VBSP-made-by-this-test"

    asyncio.run(go())


def test_from_build_with_another_spec_hash_is_refused_naming_both_hashes(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            compile_only = await submit(http, make_tar(good_files(rounds=0, spec_sha256=HASH)))
            await finished(http, client, compile_only)
            other = "b" * 64
            resp = await http.post(
                "/builds",
                data=make_tar(good_files(rounds=1, spec_sha256=other, from_build=compile_only)),
                headers=AUTH,
            )
            assert resp.status == 400
            text = await resp.text()
            assert HASH in text
            assert other in text

    asyncio.run(go())


@pytest.mark.parametrize(
    "options",
    [
        {"rounds": 1, "from_build": "build-01M8QH25AYPCQ46S894VSE64K7"},
        {"rounds": 1, "spec_sha256": HASH, "from_build": "build-01M8QH25AYPCQ46S894VSE64K7"},
        {"rounds": 0, "objective_check": True},
        {"rounds": 4},
    ],
)
def test_unusable_compile_only_and_reuse_requests_are_refused(tmp_path: Path, options: dict[str, Any]) -> None:
    async def go() -> None:
        async with refusing_gateway(tmp_path) as http:
            resp = await http.post("/builds", data=make_tar(good_files(**options)), headers=AUTH)
            assert resp.status == 400

    asyncio.run(go())


def test_small_gzip_with_huge_pax_header_is_rejected_without_reading_it_all() -> None:

    size = 600 * 1024 * 1024
    info = tarfile.TarInfo("././@PaxHeader")
    info.type = tarfile.XHDTYPE
    info.size = size
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=9) as gz:
        gz.write(info.tobuf(format=tarfile.USTAR_FORMAT))
        for _ in range(size // 2**20):
            gz.write(b"\0" * 2**20)
    data = buf.getvalue()
    assert len(data) < MAX_UPLOAD_BYTES
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with pytest.raises(UploadError):
        read_upload(data)
    grown_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
    assert grown_kb < 300 * 1024


def test_the_puppet_fire_option_defaults_to_on_and_accepts_off() -> None:
    assert read_upload(make_tar(good_files()))[0].puppet_fire is True
    assert read_baseline_request(baseline_body(map="ministry")).puppet_fire is True
    assert read_upload(make_tar(good_files(puppet_fire=False)))[0].puppet_fire is False
    assert read_baseline_request(baseline_body(map="ministry", puppet_fire=False)).puppet_fire is False


def test_the_puppet_hold_option_defaults_to_off_and_accepts_on() -> None:
    assert read_upload(make_tar(good_files()))[0].puppet_hold is False
    assert read_baseline_request(baseline_body(map="ministry")).puppet_hold is False
    assert read_upload(make_tar(good_files(puppet_hold=True)))[0].puppet_hold is True
    assert read_baseline_request(baseline_body(map="ministry", puppet_hold=True)).puppet_hold is True


def test_the_puppet_intents_option_defaults_to_off_and_accepts_on() -> None:
    assert read_upload(make_tar(good_files()))[0].puppet_intents is False
    assert read_baseline_request(baseline_body(map="ministry")).puppet_intents is False
    assert read_upload(make_tar(good_files(puppet_intents=True)))[0].puppet_intents is True
    assert read_baseline_request(baseline_body(map="ministry", puppet_intents=True)).puppet_intents is True


def test_the_puppet_strategy_option_defaults_to_off_and_takes_a_full_genome_inside_the_bounds() -> None:
    names = evolve.names(evolve.ATTACK)
    genome = {n: float(v) for n, v in zip(names, evolve.default_vector(evolve.ATTACK), strict=True)}
    assert read_upload(make_tar(good_files()))[0].puppet_strategy is None
    assert read_upload(make_tar(good_files(puppet_strategy=genome)))[0].puppet_strategy == genome
    assert read_baseline_request(baseline_body(map="ministry", puppet_strategy=genome)).puppet_strategy == genome
    high = evolve.bounds(evolve.ATTACK)[0][1]
    for bad in ({**genome, names[0]: high + 1.0}, {k: v for k, v in genome.items() if k != names[0]}, {"x": 1.0}):
        with pytest.raises(UploadError):
            read_upload(make_tar(good_files(puppet_strategy=bad)))
        with pytest.raises(UploadError):
            read_baseline_request(baseline_body(map="ministry", puppet_strategy=bad))


def test_the_puppet_model_option_plays_security_puppets_and_excludes_the_other_policies() -> None:
    plain = read_upload(make_tar(good_files()))[0]
    assert (plain.puppet_model, plain.puppet_model_aim_spread) == (None, 0.0)
    good: dict[str, Any] = {"puppets_security": 8, "puppet_model": "run-1.latest", "puppet_model_aim_spread": 1.5}
    for options in (
        read_upload(make_tar(good_files(**good)))[0],
        read_baseline_request(baseline_body(map="ministry", **good)),
    ):
        assert (options.puppet_model, options.puppet_model_aim_spread) == ("run-1.latest", 1.5)
        assert options.puppet_model_exam_order is False
    assert read_baseline_request(
        baseline_body(map="ministry", **good, puppet_model_exam_order=True)
    ).puppet_model_exam_order
    with pytest.raises(UploadError, match="needs puppet_model"):
        read_baseline_request(baseline_body(map="ministry", puppets_security=8, puppet_model_exam_order=True))
    for bad in (
        {"puppets_security": 0},
        {"puppets_insurgent": 1},
        {"puppet_intents": True},
        {"puppet_model": "../run"},
        {"puppet_model": None},
        {"puppet_model_aim_spread": -0.1},
        {"puppet_model_aim_spread": 10.1},
        {"puppet_model_exam_order": 1},
    ):
        with pytest.raises(UploadError):
            read_upload(make_tar(good_files(**{**good, **bad})))
        with pytest.raises(UploadError):
            read_baseline_request(baseline_body(map="ministry", **{**good, **bad}))


def test_a_puppet_model_must_be_in_the_folder_of_models(tmp_path: Path) -> None:
    check_core_model(tmp_path, None)
    with pytest.raises(UploadError, match="run-1"):
        check_core_model(tmp_path, "run-1")
    (tmp_path / "core-models" / "run-1").mkdir(parents=True)
    (tmp_path / "core-models" / "run-1" / "meta.json").write_text("{}")
    check_core_model(tmp_path, "run-1")


def test_a_gateway_without_its_token_answers_503_and_is_not_ready(tmp_path: Path) -> None:
    async def go() -> None:
        env = await start_test_server()
        async with env:
            app = create_app(env.client, None, tmp_path)
            async with TestClient(TestServer(app)) as http:
                for header in (None, f"Bearer {TOKEN}"):
                    headers = {} if header is None else {"Authorization": header}
                    resp = await http.get("/builds/build-01JZZZZZZZZZZZZZZZZZZZZZZZ", headers=headers)
                    assert resp.status == 503
                assert (await http.get("/healthz")).status == 503
                set_token(app, TOKEN)
                assert (await http.get("/healthz")).status == 200
                resp = await http.get("/builds/x/summary.json", headers={"Authorization": "Bearer wrong"})
                assert resp.status == 401

    asyncio.run(go())


FIXTURE = "fixture_measure"
CHECK_WEAPONS = {"weapon_m4a1": "rifle", "weapon_m590": "shotgun"}


def test_an_engine_check_request_carries_the_option_keys_and_the_gateways_builder_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-0123456789ab")

    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            files = engine_check_files(theater="th")
            resp = await http.post("/engine-checks", data=make_tar(files), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            await finished(http, client, build_id)
            sent = ENGINE_REQUESTS[build_id]
            assert sent.option_keys == ["map_name", "theater", "weapons"]
            assert sent.gateway_builder_tag == "sha-0123456789ab"

    asyncio.run(go())


def engine_check_files(**options: Any) -> dict[str, bytes]:
    fields = {"map_name": FIXTURE, "weapons": CHECK_WEAPONS, **options}
    return {
        f"{fields['map_name']}.vmf": b"versioninfo {}\n",
        f"{fields['map_name']}.txt": b'"checkpoint" {}\n',
        "options.json": json.dumps(fields).encode(),
    }


def test_an_engine_check_is_stored_started_and_serves_its_results_but_not_the_map(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files()), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            assert (tmp_path / build_id / f"{FIXTURE}.vmf").read_bytes() == b"versioninfo {}\n"
            started = await client.get_workflow_handle(build_id).describe()
            assert started.workflow_type == "EngineCheck"
            body = await finished(http, client, build_id)
            assert ENGINE_WEAPONS[build_id] == CHECK_WEAPONS
            assert body["state"] == "succeeded"
            assert body["summary"]["kind"] == "engine_check"
            assert body["summary"]["timescale"] == 4
            assert body["summary"]["bsp_cached"] is True
            assert body["summary"]["engine_runs"] == [
                {
                    "name": "aim",
                    "status": "ok",
                    "seconds": 12.5,
                    "error": None,
                    "start_seconds": 0.0,
                    "lead_seconds": 0.0,
                    "tail_seconds": 0.0,
                    "stop_seconds": 0.0,
                    "step_seconds": {},
                }
            ]
            assert body["files"] == ["aim.json", "engine-aim.log", "measure.json", "summary.json"]
            measure = await http.get(f"/builds/{build_id}/measure.json", headers=AUTH)
            assert await measure.read() == b"made-by-this-test\n"
            for name in (f"{FIXTURE}.bsp", "request.json"):
                assert (await http.get(f"/builds/{build_id}/{name}", headers=AUTH)).status == 404, name

    asyncio.run(go())


def test_a_gate_timeout_is_recorded_on_its_engine_check_and_listed_until_the_build_is_pruned(tmp_path: Path) -> None:
    record = {"pull_request": 4075, "commit": "ab" * 20}

    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.get("/gate-timeouts", headers=AUTH)
            assert (resp.status, (await resp.json())["builds"]) == (200, [])
            ids = []
            for _ in range(3):
                sent = await http.post("/engine-checks", data=make_tar(engine_check_files()), headers=AUTH)
                ids.append((await sent.json())["build_id"])
                await finished(http, client, ids[-1])
            for build_id in (ids[1], ids[0]):
                resp = await http.post(f"/builds/{build_id}/gate-timeout", json=record, headers=AUTH)
                assert resp.status == 200, await resp.text()
            resp = await http.get("/gate-timeouts", headers=AUTH)
            assert (await resp.json())["builds"] == [{"build_id": b, **record} for b in sorted(ids[:2])]
            assert (await http.get("/gate-timeouts")).status == 401
            prune_builds(tmp_path, datetime.now(UTC) + timedelta(days=15))
            resp = await http.get("/gate-timeouts", headers=AUTH)
            assert (await resp.json())["builds"] == []

    asyncio.run(go())


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"[]",
        b'{"pull_request": 1}',
        b'{"pull_request": 0, "commit": "%s"}' % (b"a" * 40),
        b'{"pull_request": "1", "commit": "%s"}' % (b"a" * 40),
        b'{"pull_request": 1, "commit": "%s"}' % (b"a" * 39),
        b'{"pull_request": 1, "commit": "%s"}' % (b"a" * 41),
        b'{"pull_request": 1, "commit": "%s\\n"}' % (b"a" * 40),
        b'{"pull_request": 1, "commit": "--upload-pack=x"}',
        b'{"pull_request": 1, "commit": "%s", "x": 1}' % (b"a" * 40),
    ],
)
def test_a_gate_timeout_that_names_no_pull_request_and_commit_is_refused(tmp_path: Path, body: bytes) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, _client):
            sent = await http.post("/engine-checks", data=make_tar(engine_check_files()), headers=AUTH)
            build_id = (await sent.json())["build_id"]
            resp = await http.post(f"/builds/{build_id}/gate-timeout", data=body, headers=AUTH)
            assert resp.status == 400, await resp.text()
            assert (await (await http.get("/gate-timeouts", headers=AUTH)).json())["builds"] == []

    asyncio.run(go())


def test_a_gate_timeout_is_refused_for_a_build_that_is_no_engine_check(tmp_path: Path) -> None:
    record = {"pull_request": 1, "commit": "a" * 40}

    async def go() -> None:
        async with gateway(tmp_path) as (http, _client):
            sent = await http.post("/builds", data=make_tar(good_files()), headers=AUTH)
            for build_id in ((await sent.json())["build_id"], f"build-{ULID()}"):
                resp = await http.post(f"/builds/{build_id}/gate-timeout", json=record, headers=AUTH)
                assert resp.status == 404

    asyncio.run(go())


def test_an_engine_check_with_a_failed_run_fails_and_names_the_run(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            weapons = {**CHECK_WEAPONS, "weapon_crashes": "rifle"}
            data = make_tar(engine_check_files(weapons=weapons))
            resp = await http.post("/engine-checks", data=data, headers=AUTH)
            assert resp.status == 202, await resp.text()
            body = await finished(http, client, (await resp.json())["build_id"])
            assert body["state"] == "failed"
            assert body["failure"] == "engine_check_failed"
            assert body["summary"]["errors"] == ["aim: crashed: the server exited"]
            assert "measure.json" in body["files"]

    asyncio.run(go())


@pytest.mark.parametrize(
    "options",
    [
        {"map_name": "fixture_box"},
        {"weapons": {}},
        {"weapons": {"weapon_m4a1": "pistol"}},
        {"weapons": {f"weapon_w{i}": "rifle" for i in range(9)}},
        {"rounds": 3},
    ],
)
def test_an_engine_check_the_service_cannot_plan_is_refused_and_nothing_is_stored(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    files = engine_check_files(**options)
    with pytest.raises(UploadError):
        read_engine_check_upload(make_tar(files))

    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, _):
            resp = await http.post("/engine-checks", data=make_tar(files), headers=AUTH)
            assert resp.status == 400
            assert not any(tmp_path.iterdir())

    asyncio.run(go())


def test_engine_checks_share_one_copy_of_the_uploaded_nav_for_as_long_as_their_folders_exist(
    tmp_path: Path,
) -> None:
    nav = b"nav-made-by-this-test"
    files = engine_check_files()
    files[f"{FIXTURE}.nav"] = nav
    files[f"{FIXTURE}{ec.NAV_SOURCE_SUFFIX}"] = hashlib.sha256(files[f"{FIXTURE}.vmf"]).hexdigest().encode()

    async def go() -> list[Path]:
        async with gateway(tmp_path, worker=False) as (http, _):
            navs = []
            for _number in range(2):
                resp = await http.post("/engine-checks", data=make_tar(files), headers=AUTH)
                assert resp.status == 202, await resp.text()
                navs.append(tmp_path / (await resp.json())["build_id"] / f"{FIXTURE}.nav")
            return navs

    first, second = asyncio.run(go())
    shared = tmp_path / SHARED_DIR / hashlib.sha256(nav).hexdigest()
    assert first.read_bytes() == second.read_bytes() == nav
    assert first.samefile(shared)
    assert second.samefile(shared)
    assert not first.is_symlink()

    shutil.rmtree(first.parent)
    assert prune_builds(tmp_path, datetime.now(UTC)) == []
    assert second.read_bytes() == nav
    assert shared.is_file()

    prune_builds(tmp_path, datetime.now(UTC) + timedelta(days=15))
    assert not second.parent.exists()
    assert list((tmp_path / SHARED_DIR).iterdir()) == []


def test_a_shared_file_is_a_plain_copy_when_no_link_can_be_made(tmp_path: Path) -> None:
    target = tmp_path / "copy"
    with mock.patch.object(os, "link", side_effect=OSError("no links here")):
        store_shared(tmp_path, target, b"content")
    assert target.read_bytes() == b"content"
    assert target.stat().st_nlink == 1


def test_a_shared_copy_of_the_wrong_size_is_replaced_without_changing_older_builds(tmp_path: Path) -> None:
    content = b"content"
    shared = tmp_path / SHARED_DIR / hashlib.sha256(content).hexdigest()
    shared.parent.mkdir()
    shared.write_bytes(b"cut")
    os.link(shared, tmp_path / "older")
    store_shared(tmp_path, tmp_path / "newer", content)
    assert (tmp_path / "newer").read_bytes() == content
    assert (tmp_path / "newer").samefile(shared)
    assert (tmp_path / "older").read_bytes() == b"cut"


def test_an_engine_check_upload_takes_exactly_the_fixture_s_vmf_and_map_script() -> None:
    files = engine_check_files()
    del files[f"{FIXTURE}.txt"]
    with pytest.raises(UploadError):
        read_engine_check_upload(make_tar(files))
    options, members, plugin = read_engine_check_upload(make_tar(engine_check_files()))
    assert options.weapons == CHECK_WEAPONS
    assert sorted(members) == [f"{FIXTURE}.txt", f"{FIXTURE}.vmf"]
    assert plugin == {}


PLUGIN_SOURCE = {
    "plugin/mapgen_puppet.sp": b'#include "mapgen_measure.inc"\n',
    "plugin/mapgen_measure.inc": b"// measure\n",
    "plugin/mapgen_director.games.txt": b'"Games" {}\n',
}


def test_an_engine_check_upload_carries_the_plugin_source_by_plain_name() -> None:
    _, members, plugin = read_engine_check_upload(make_tar({**engine_check_files(), **PLUGIN_SOURCE}))
    assert sorted(members) == [f"{FIXTURE}.txt", f"{FIXTURE}.vmf"]
    assert plugin == {name.removeprefix("plugin/"): data for name, data in PLUGIN_SOURCE.items()}


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"plugin/mapgen_puppet.smx": b"smx"}, "compiled plugin"),
        ({"plugin/rip.ext.so": b"ELF"}, "compiled plugin"),
        ({"plugin/mapgen_bullet.inc": b"\x7fELF\x00\x00"}, "binary"),
        ({"plugin/../mapgen_bullet.inc": b"x"}, "not plugin source"),
        ({"plugin/sub/mapgen_bullet.inc": b"x"}, "not plugin source"),
        ({"plugin/notes.md": b"x"}, "not plugin source"),
        ({"plugin/.sp": b"x"}, "not plugin source"),
    ],
)
def test_an_engine_check_upload_refuses_anything_but_plugin_source(files: dict[str, bytes], message: str) -> None:
    with pytest.raises(UploadError, match=message):
        read_engine_check_upload(make_tar({**engine_check_files(), **PLUGIN_SOURCE, **files}))


def test_plugin_source_without_the_puppet_plugin_is_refused() -> None:
    source = {name: data for name, data in PLUGIN_SOURCE.items() if not name.endswith(".sp")}
    with pytest.raises(UploadError, match=r"mapgen_puppet\.sp"):
        read_engine_check_upload(make_tar({**engine_check_files(), **source}))


def test_an_engine_check_upload_takes_at_most_forty_eight_plugin_files() -> None:
    def source(count: int) -> dict[str, bytes]:
        extra = {f"plugin/part_{i}.inc": b"//\n" for i in range(count - 1)}
        return {"plugin/mapgen_puppet.sp": b"//\n", **extra}

    _, _, plugin = read_engine_check_upload(make_tar({**engine_check_files(), **source(48)}))
    assert len(plugin) == 48
    with pytest.raises(UploadError, match="more than"):
        read_engine_check_upload(make_tar({**engine_check_files(), **source(49)}))


def test_an_engine_check_with_plugin_source_stores_it_and_records_its_hash(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            data = make_tar({**engine_check_files(), **PLUGIN_SOURCE})
            resp = await http.post("/engine-checks", data=data, headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            for name, content in PLUGIN_SOURCE.items():
                assert (tmp_path / build_id / name).read_bytes() == content
            request = json.loads((tmp_path / build_id / "request.json").read_text())
            assert request["plugin_sha256"] == source_sha256(
                {name.removeprefix("plugin/"): content for name, content in PLUGIN_SOURCE.items()}
            )
            body = await finished(http, client, build_id)
            assert body["summary"]["plugin"] == "tar"
            assert body["summary"]["plugin_sha256"] == PLUGIN_HASH

    asyncio.run(go())


def test_an_engine_check_without_plugin_source_runs_the_baked_plugin(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files()), headers=AUTH)
            build_id = (await resp.json())["build_id"]
            assert not (tmp_path / build_id / "plugin").exists()
            body = await finished(http, client, build_id)
            assert body["summary"]["plugin"] == "baked"
            assert body["summary"]["plugin_sha256"] is None

    asyncio.run(go())


def test_puppets_security_is_the_same_option_as_puppets() -> None:
    assert read_upload(make_tar(good_files(puppets_security=6)))[0].puppets == 6
    assert read_baseline_request(baseline_body(map="ministry", puppets_security=6)).puppets == 6
    assert read_upload(make_tar(good_files(puppets=6, puppets_security=6)))[0].puppets == 6


def test_puppets_and_puppets_security_with_different_counts_are_refused() -> None:
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(puppets=3, puppets_security=6)))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", puppets=3, puppets_security=6))


@pytest.mark.parametrize("value", [-1, 33, "2", True])
def test_the_puppets_insurgent_option_refuses_values_outside_its_limits(value: object) -> None:
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(puppets_insurgent=value)))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", puppets_insurgent=value))


def test_the_puppets_insurgent_option_leaves_a_place_for_a_bot() -> None:
    assert read_upload(make_tar(good_files(bots_per_team=6, puppets_insurgent=5)))[0].puppets_insurgent == 5
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(bots_per_team=6, puppets_insurgent=6)))
    with pytest.raises(UploadError):
        read_baseline_request(baseline_body(map="ministry", bots_per_team=6, puppets_insurgent=6))


def test_the_puppets_insurgent_option_reaches_the_request_record_and_defaults_to_none(tmp_path: Path) -> None:
    assert read_upload(make_tar(good_files()))[0].puppets_insurgent == 0
    assert read_baseline_request(baseline_body(map="ministry")).puppets_insurgent == 0

    async def go() -> None:
        async with gateway(tmp_path) as (http, client):
            resp = await http.post(
                "/baselines", data=baseline_body(map="ministry", puppets_security=6, puppets_insurgent=2), headers=AUTH
            )
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            await finished(http, client, build_id)
            stored = json.loads((tmp_path / build_id / "request.json").read_text())
            assert (stored["puppets"], stored["puppets_insurgent"]) == (6, 2)

    asyncio.run(go())


def test_each_kind_of_workflow_starts_on_its_own_task_queue(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, client):
            build = await submit(http, make_tar(good_files()))
            resp = await http.post("/baselines", data=baseline_body(), headers=AUTH)
            baseline = (await resp.json())["build_id"]
            resp = await http.post("/engine-checks", data=make_tar(engine_check_files()), headers=AUTH)
            check = (await resp.json())["build_id"]
            queues = {
                name: (await client.get_workflow_handle(i).describe()).task_queue
                for name, i in (("build", build), ("baseline", baseline), ("check", check))
            }
            assert queues == {
                "build": TASK_QUEUE,
                "baseline": BASELINE_TASK_QUEUE,
                "check": ENGINE_CHECK_TASK_QUEUE,
            }

    asyncio.run(go())


def test_one_queue_setting_puts_every_kind_on_the_build_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(SINGLE_QUEUE_ENV, "1")
    assert {task_queue_for(k, os.environ) for k in ("build", "baseline", "engine_check")} == {TASK_QUEUE}


class _FakeHandle:
    """A running workflow whose history is empty and whose only activity is in the given pending state."""

    def __init__(self, pending_state: int | None) -> None:
        pending = [] if pending_state is None else [SimpleNamespace(state=pending_state)]
        self._description = SimpleNamespace(
            status=WorkflowExecutionStatus.RUNNING, raw_description=SimpleNamespace(pending_activities=pending)
        )

    async def describe(self) -> Any:
        return self._description

    async def fetch_history_events(self) -> AsyncIterator[Any]:
        return
        yield


@pytest.mark.parametrize(
    ("pending_state", "expected"),
    [
        (PendingActivityState.PENDING_ACTIVITY_STATE_STARTED, "running"),
        (PendingActivityState.PENDING_ACTIVITY_STATE_SCHEDULED, "queued"),
        (None, "queued"),
    ],
)
def test_build_state_is_running_while_its_first_activity_runs(pending_state: int | None, expected: str) -> None:
    client = mock.Mock(spec=Client)
    client.get_workflow_handle.return_value = _FakeHandle(pending_state)
    known = asyncio.run(_workflow_state(client, "build-x"))
    assert known == (expected, None)


def test_an_engine_check_upload_reads_the_damage_options_and_refuses_armour_without_damage() -> None:
    options, _, _ = read_engine_check_upload(
        make_tar(engine_check_files(damage=True, damage_armour=["gear_a"], theater="tug39"))
    )
    assert options.damage is True
    assert options.damage_armour == ["gear_a"]
    for bad in ({"damage_armour": ["gear_a"]}, {"damage": True, "damage_armour": [f"g{n}" for n in range(9)]}):
        with pytest.raises(UploadError):
            read_engine_check_upload(make_tar(engine_check_files(**bad)))


def test_an_engine_check_upload_reads_the_magazine_sequence_and_refuses_a_bad_one() -> None:
    sequence = {"weapon": "weapon_m4a1", "upgrades": ["perk_quick_reload"]}
    options, _, _ = read_engine_check_upload(make_tar(engine_check_files(magazine_sequence=sequence)))
    assert options.magazine_sequence is not None
    assert options.magazine_sequence.sequence() == ec.MagazineSequence(
        "weapon_m4a1", ("perk_quick_reload",), ("fire 5", "reload", "fire 10", "reload")
    )
    for bad in (
        {"weapon": "m4a1"},
        {"weapon": "weapon_m4a1", "pattern": ["fire 5"]},
        {"weapon": "weapon_m4a1", "upgrades": ["perk a"]},
        {"weapon": "weapon_m4a1", "extra": 1},
    ):
        with pytest.raises(UploadError):
            read_engine_check_upload(make_tar(engine_check_files(magazine_sequence=bad)))


def test_an_engine_check_upload_reads_the_damage_weapons_distances_and_shots() -> None:
    chosen = {"damage_weapons": ["weapon_toz=buck"], "damage_distances": [1400, 1600], "damage_shots": 10}
    options, _, _ = read_engine_check_upload(make_tar(engine_check_files(damage=True, **chosen)))
    assert options.damage_weapons == ["weapon_toz=buck"]
    assert options.damage_distances == [1400, 1600]
    assert options.damage_shots == 10
    refused: list[dict[str, Any]] = [{name: value} for name, value in chosen.items()]
    refused += [
        {"damage": True, "damage_weapons": ["weapon_toz"]},
        {"damage": True, "damage_weapons": ["weapon_toz=a b"]},
        {"damage": True, "damage_distances": [3001]},
        {"damage": True, "damage_distances": [1, 2, 3, 4, 5]},
        {"damage": True, "damage_shots": 51},
    ]
    for bad in refused:
        with pytest.raises(UploadError):
            read_engine_check_upload(make_tar(engine_check_files(**bad)))


def test_an_engine_check_upload_reads_the_wall_option_and_refuses_it_with_armour_or_distances() -> None:
    options, _, _ = read_engine_check_upload(make_tar(engine_check_files(damage=True, damage_walls=True)))
    assert options.damage_walls is True
    plain, _, _ = read_engine_check_upload(make_tar(engine_check_files(damage=True)))
    assert plain.damage_walls is False
    refused: list[dict[str, Any]] = [
        {"damage_walls": True},
        {"damage": True, "damage_walls": True, "damage_armour": ["sec_light_armor"]},
        {"damage": True, "damage_walls": True, "damage_distances": [300]},
    ]
    for bad in refused:
        with pytest.raises(UploadError):
            read_engine_check_upload(make_tar(engine_check_files(**bad)))


def test_the_wall_option_reaches_the_request_record_and_the_worker_s_input(tmp_path: Path) -> None:
    async def go() -> None:
        async with gateway(tmp_path, worker=False) as (http, client):
            files = engine_check_files(damage=True, damage_walls=True, damage_weapons=["weapon_ak74=545x39"])
            resp = await http.post("/engine-checks", data=make_tar(files), headers=AUTH)
            assert resp.status == 202, await resp.text()
            build_id = (await resp.json())["build_id"]
            stored = json.loads((tmp_path / build_id / "request.json").read_text())
            assert (stored["damage"], stored["damage_walls"]) == (True, True)
            history = await client.get_workflow_handle(build_id).fetch_history()
            started = history.events[0].workflow_execution_started_event_attributes
            given = json.loads(started.input.payloads[0].data)
            assert (given["damage_walls"], given["damage_weapons"]) == (True, ["weapon_ak74=545x39"])

    asyncio.run(go())


def test_the_insurgent_count_can_differ_from_bots_per_team() -> None:
    options = read_upload(make_tar(good_files(bots_per_team=8, insurgent_bots=4, puppets_insurgent=3)))[0]
    assert (options.bots_per_team, options.insurgent_bots) == (8, 4)
    assert read_baseline_request(baseline_body(map="ministry", insurgent_bots=4)).insurgent_bots == 4
    with pytest.raises(UploadError):
        read_upload(make_tar(good_files(bots_per_team=8, insurgent_bots=4, puppets_insurgent=4)))
