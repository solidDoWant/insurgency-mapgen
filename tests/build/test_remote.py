"""The build service client against the real gateway app and the fake activities of the gateway tests."""

from __future__ import annotations

import asyncio
import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestServer
from temporalio.worker import Worker

from mapgen import cli
from mapgen.build.gateway import create_app
from mapgen.build.models import TASK_QUEUE
from mapgen.build.remote import (
    TOKEN_ENV,
    URL_ENV,
    Gateway,
    RemoteBuildError,
    pack_request,
    remote_build,
    service_from_environment,
    service_reachable,
)
from mapgen.build.workflow import BuildMap
from tests.build.test_gateway import MAP, TOKEN, activities, start_test_server

REQUEST = pack_request(MAP, b"versioninfo {}\n", b'"checkpoint" {}\n', {"rounds": 1})


async def _with_service(root: Path, compile_status: str, work: Any) -> Any:
    env = await start_test_server()
    async with env, TestServer(create_app(env.client, TOKEN, root)) as server:
        url = f"http://{server.host}:{server.port}"
        async with Worker(
            env.client, task_queue=TASK_QUEUE, workflows=[BuildMap], activities=activities(root, compile_status)
        ):
            return await asyncio.to_thread(work, url)


def test_successful_build_downloads_every_artifact(tmp_path: Path) -> None:
    out = tmp_path / "out"

    def work(url: str) -> Any:
        return remote_build(Gateway(url, TOKEN), REQUEST, out, poll_seconds=0.05)

    result = asyncio.run(_with_service(tmp_path / "svc", "ok", work))
    assert (result.state, result.failure) == ("succeeded", None)
    assert sorted(p.name for p in out.iterdir()) == sorted(
        ["compile.log", f"{MAP}.bsp", f"{MAP}.lin", "server.log", "summary.json"]
    )
    assert (out / f"{MAP}.bsp").read_bytes() == b"VBSP-made-by-this-test"
    assert json.loads((out / "summary.json").read_text())["state"] == "succeeded"


def test_failed_build_still_downloads_summary_and_logs_and_names_the_failure(tmp_path: Path) -> None:
    out = tmp_path / "out"

    def work(url: str) -> Any:
        return remote_build(Gateway(url, TOKEN), REQUEST, out, poll_seconds=0.05)

    result = asyncio.run(_with_service(tmp_path / "svc", "leak", work))
    assert (result.state, result.failure) == ("failed", "leak")
    assert sorted(p.name for p in out.iterdir()) == ["compile.log", f"{MAP}.lin", "summary.json"]


def test_command_exits_non_zero_on_a_failed_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    out = tmp_path / "out"
    spec = Path("specs/examples/first.yaml")

    def work(url: str) -> int:
        monkeypatch.setenv(URL_ENV, url)
        monkeypatch.setenv(TOKEN_ENV, TOKEN)
        return cli.main(["remote-build", str(spec), "--out", str(out)])

    status = asyncio.run(_with_service(tmp_path / "svc", "leak", work))
    assert status == 1
    assert "failed: leak" in capsys.readouterr().err
    assert (out / "summary.json").is_file()


def test_unsafe_file_names_from_the_service_are_refused(tmp_path: Path) -> None:
    class Evil(Gateway):
        def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
            if data is not None:
                return {"build_id": "build-" + "0" * 26}
            return {"state": "succeeded", "files": ["../escape.txt"]}

    with pytest.raises(RemoteBuildError, match="unsafe"):
        remote_build(Evil("http://x", "t"), REQUEST, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_a_build_that_never_finishes_times_out(tmp_path: Path) -> None:
    class Slow(Gateway):
        def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
            if data is not None:
                return {"build_id": "build-" + "0" * 26}
            return {"state": "running", "files": []}

    now = [0.0]
    with pytest.raises(RemoteBuildError, match="still running"):
        remote_build(
            Slow("http://x", "t"),
            REQUEST,
            tmp_path,
            wait_seconds=30,
            poll_seconds=10,
            sleep=lambda s: now.__setitem__(0, now[0] + s),
            clock=lambda: now[0],
        )


def test_request_tar_holds_exactly_the_three_files() -> None:
    with tarfile.open(fileobj=io.BytesIO(REQUEST), mode="r:gz") as tar:
        assert sorted(tar.getnames()) == [f"{MAP}.txt", f"{MAP}.vmf", "options.json"]


def test_service_comes_from_the_two_environment_variables() -> None:
    assert service_from_environment({URL_ENV: "https://b.example/", TOKEN_ENV: "t"}) == ("https://b.example", "t")
    with pytest.raises(RemoteBuildError, match=TOKEN_ENV):
        service_from_environment({URL_ENV: "https://b.example"})


def test_unreachable_service_is_not_reachable() -> None:
    assert not service_reachable("http://127.0.0.1:9", timeout=1)
