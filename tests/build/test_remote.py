"""The build service client against the real gateway app and the fake activities of the gateway tests."""

from __future__ import annotations

import asyncio
import functools
import io
import json
import tarfile
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestServer
from temporalio.worker import Worker

from mapgen import cli
from mapgen.build import submit
from mapgen.build.gateway import create_app
from mapgen.build.models import TASK_QUEUE
from mapgen.build.remote import (
    TOKEN_ENV,
    URL_ENV,
    BuildQueuedError,
    Gateway,
    RemoteBuildError,
    TransientGatewayError,
    builder_tag_warning,
    pack_request,
    remote_build,
    service_from_environment,
    service_reachable,
)
from mapgen.build.workflow import BuildMap
from mapgen.sim import evolve
from tests.build.temporal_server import start_test_server
from tests.build.test_gateway import MAP, TOKEN, activities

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
    assert result.builder_tag == "sha-0123456789ab"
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
    # The CLI uses the production poll interval; make the one poll between states quick.
    monkeypatch.setattr(cli, "remote_build", functools.partial(remote_build, poll_seconds=0.05))

    def work(url: str) -> int:
        monkeypatch.setenv(URL_ENV, url)
        monkeypatch.setenv(TOKEN_ENV, TOKEN)
        # The command polls every 10 seconds; poll fast so the test does not wait.
        monkeypatch.setattr(cli, "remote_build", functools.partial(remote_build, poll_seconds=0.05))
        return cli.main(["remote-build", str(spec), "--out", str(out)])

    status = asyncio.run(_with_service(tmp_path / "svc", "leak", work))
    assert status == 1
    assert "failed: leak" in capsys.readouterr().err
    assert (out / "summary.json").is_file()


class _Listing(Gateway):
    """A service that lists the given names and serves each one as a small file."""

    def __init__(self, names: list[str]) -> None:
        super().__init__("http://x", "t")
        self.names = names

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        if data is not None:
            return {"build_id": "build-" + "0" * 26}
        return {"state": "succeeded", "files": self.names}

    def download(self, path: str, target: Path) -> None:
        target.write_bytes(b"x")


@pytest.mark.parametrize("name", ["../x", "../escape.txt", "a/b", ".hidden", "-x", "a..b", "a\\b"])
def test_unsafe_file_names_from_the_service_are_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(RemoteBuildError, match="unsafe"):
        remote_build(_Listing([name]), REQUEST, tmp_path / "out")
    assert not (tmp_path / "x").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_hyphenated_log_names_from_the_service_are_downloaded(tmp_path: Path) -> None:
    names = ["server-x64.log", "server.log", "summary.json"]
    out = tmp_path / "out"
    result = remote_build(_Listing(names), REQUEST, out)
    assert sorted(p.name for p in out.iterdir()) == sorted(names)
    assert sorted(p.name for p in result.files) == sorted(names)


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


BUILD_ID = "build-" + "0" * 26


class Flaky(Gateway):
    """Answers ``failures`` polls with ``failure`` first, then a finished build."""

    def __init__(self, failures: int, failure: Exception) -> None:
        super().__init__("http://x", "t")
        self.failures = failures
        self.failure = failure
        self.posts = 0
        self.polls = 0

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        if data is not None:
            self.posts += 1
            return {"build_id": BUILD_ID}
        self.polls += 1
        if self.polls <= self.failures:
            raise self.failure
        return {"state": "succeeded", "files": []}


def _fake_time() -> tuple[list[float], Any, Any]:
    now = [0.0]
    return now, (lambda s: now.__setitem__(0, now[0] + s)), (lambda: now[0])


def test_a_poll_answered_503_is_retried_and_reported(tmp_path: Path) -> None:
    gateway = Flaky(2, TransientGatewayError("HTTP 503: no healthy upstream"))
    _, sleep, clock = _fake_time()
    messages: list[str] = []
    result = remote_build(gateway, REQUEST, tmp_path, sleep=sleep, clock=clock, progress=messages.append)
    assert result.state == "succeeded"
    assert sum("retrying" in m and "503" in m for m in messages) == 2
    assert gateway.posts == 1


def test_a_gateway_down_longer_than_the_limit_fails(tmp_path: Path) -> None:
    gateway = Flaky(10**6, TransientGatewayError("HTTP 503"))
    now, sleep, clock = _fake_time()
    with pytest.raises(RemoteBuildError, match="gave up"):
        remote_build(gateway, REQUEST, tmp_path, sleep=sleep, clock=clock)
    assert 270 <= now[0] <= 300
    assert gateway.posts == 1


def test_a_client_error_answer_fails_at_once(tmp_path: Path) -> None:
    gateway = Flaky(1, RemoteBuildError("HTTP 404: no such build"))
    with pytest.raises(RemoteBuildError, match="404"):
        remote_build(gateway, REQUEST, tmp_path, sleep=lambda s: None, clock=lambda: 0.0)
    assert gateway.polls == 1


def test_http_503_and_connection_errors_are_transient_and_401_and_404_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    def raiser(error: Exception) -> Any:
        def fail(*_a: Any, **_k: Any) -> Any:
            raise error

        return fail

    gateway = Gateway("http://x", "t")
    for code, transient in ((502, True), (503, True), (504, True), (401, False), (404, False), (500, False)):
        err = urllib.error.HTTPError("http://x", code, "m", Message(), io.BytesIO(b"x"))
        monkeypatch.setattr(urllib.request, "urlopen", raiser(err))
        with pytest.raises(RemoteBuildError) as info:
            gateway.json("/p")
        assert isinstance(info.value, TransientGatewayError) is transient
    monkeypatch.setattr(urllib.request, "urlopen", raiser(ConnectionResetError("reset")))
    with pytest.raises(TransientGatewayError):
        gateway.json("/p")


def test_a_download_is_retried_after_503(tmp_path: Path) -> None:
    class Download(Flaky):
        def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
            if data is None:
                return {"state": "succeeded", "files": ["summary.json"]}
            return {"build_id": BUILD_ID}

        def download(self, path: str, target: Path) -> None:
            self.polls += 1
            if self.polls <= 1:
                raise self.failure
            target.write_text("{}")

    gateway = Download(1, TransientGatewayError("HTTP 503"))
    _, sleep, clock = _fake_time()
    result = remote_build(gateway, REQUEST, tmp_path, sleep=sleep, clock=clock)
    assert [p.name for p in result.files] == ["summary.json"]
    assert gateway.polls == 2


def test_command_warns_naming_both_tags_when_the_service_has_a_newer_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-bbbbbbbbbbbb")

    def work(url: str) -> int:
        monkeypatch.setenv(URL_ENV, url)
        monkeypatch.setenv(TOKEN_ENV, TOKEN)
        monkeypatch.setattr(cli, "remote_build", functools.partial(remote_build, poll_seconds=0.05))
        return cli.main(["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out")])

    assert asyncio.run(_with_service(tmp_path / "svc", "ok", work)) == 0
    err = capsys.readouterr().err
    assert "warning" in err
    assert "sha-0123456789ab" in err
    assert "sha-bbbbbbbbbbbb" in err


def test_command_prints_no_warning_when_the_tags_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setenv("MAPGEN_BUILDER_TAG", "sha-0123456789ab")

    def work(url: str) -> int:
        monkeypatch.setenv(URL_ENV, url)
        monkeypatch.setenv(TOKEN_ENV, TOKEN)
        monkeypatch.setattr(cli, "remote_build", functools.partial(remote_build, poll_seconds=0.05))
        return cli.main(["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out")])

    assert asyncio.run(_with_service(tmp_path / "svc", "ok", work)) == 0
    assert "warning" not in capsys.readouterr().err


def test_no_warning_when_a_tag_is_unknown() -> None:
    assert builder_tag_warning(None, "sha-b") is None
    assert builder_tag_warning("sha-a", None) is None
    assert builder_tag_warning("sha-a", "sha-a") is None


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (
            ["--director"],
            {
                "director": True,
                "director_wave_seconds": 30,
                "director_cache_range": 300,
                "director_cache_seconds": 10,
                "director_security_bots": 6,
            },
        ),
        (
            ["--director", "--director-wave-seconds", "45"],
            {
                "director": True,
                "director_wave_seconds": 45,
                "director_cache_range": 300,
                "director_cache_seconds": 10,
                "director_security_bots": 6,
            },
        ),
        (
            ["--director", "--director-cache-range", "250", "--director-cache-seconds", "7"],
            {
                "director": True,
                "director_wave_seconds": 30,
                "director_cache_range": 250,
                "director_cache_seconds": 7,
                "director_security_bots": 6,
            },
        ),
        (
            ["--director", "--director-security-bots", "8"],
            {
                "director": True,
                "director_wave_seconds": 30,
                "director_cache_range": 300,
                "director_cache_seconds": 10,
                "director_security_bots": 8,
            },
        ),
        ([], {}),
    ],
)
def test_remote_build_sends_the_director_wave_seconds_with_the_director(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: dict[str, Any]
) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    assert cli.main(["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), *flags]) == 1
    assert {k: v for k, v in sent.items() if k.startswith("director")} == expected


@pytest.mark.parametrize("seconds", ["4", "301"])
def test_remote_build_refuses_director_wave_seconds_outside_five_to_three_hundred(seconds: str) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["remote-build", "s.yaml", "--director-wave-seconds", seconds])


@pytest.mark.parametrize(
    "flags",
    [
        ["--director-cache-range", "49"],
        ["--director-cache-range", "2001"],
        ["--director-cache-seconds", "0"],
        ["--director-cache-seconds", "121"],
    ],
)
def test_remote_build_refuses_director_cache_options_outside_their_limits(flags: list[str]) -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["remote-build", "s.yaml", "--out", "o", *flags])


@pytest.mark.parametrize(
    "flags",
    [
        ["--director-cache-range", "50"],
        ["--director-cache-range", "2000"],
        ["--director-cache-seconds", "1"],
        ["--director-cache-seconds", "120"],
    ],
)
def test_remote_build_accepts_director_cache_options_at_their_limits(flags: list[str]) -> None:
    parsed = cli.build_parser().parse_args(["remote-build", "s.yaml", "--out", "o", *flags])
    assert getattr(parsed, flags[0][2:].replace("-", "_")) == int(flags[1])


def test_remote_build_refuses_director_security_bots_above_eight_and_accepts_eight() -> None:
    parser = cli.build_parser()
    assert (
        parser.parse_args(
            ["remote-build", "s.yaml", "--out", "o", "--director-security-bots", "8"]
        ).director_security_bots
        == 8
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["remote-build", "s.yaml", "--out", "o", "--director-security-bots", "9"])


@pytest.mark.parametrize(("flags", "expected"), [(["--puppets", "6"], {"puppets": 6}), ([], {})])
def test_remote_build_sends_the_puppets_option_only_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: dict[str, Any]
) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    assert cli.main(["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), *flags]) == 1
    assert {k: v for k, v in sent.items() if k == "puppets"} == expected


@pytest.mark.parametrize(
    ("flags", "expected"), [(["--puppets", "6", "--no-puppet-fire"], {"puppet_fire": False}), (["--puppets", "6"], {})]
)
def test_remote_build_sends_puppet_fire_only_when_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: dict[str, Any]
) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    assert cli.main(["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), *flags]) == 1
    assert {k: v for k, v in sent.items() if k == "puppet_fire"} == expected


def test_remote_build_refuses_more_puppets_than_the_plugin_holds() -> None:
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["remote-build", "s.yaml", "--out", "o", "--puppets", "33"])


def test_remote_build_sends_puppet_hold_only_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    args = ["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), "--puppets", "25"]
    assert cli.main([*args, "--puppet-hold"]) == 1
    assert sent["puppet_hold"] is True
    sent.clear()
    assert cli.main(args) == 1
    assert "puppet_hold" not in sent


def test_remote_build_sends_puppet_intents_only_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    args = ["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), "--puppets", "25"]
    assert cli.main([*args, "--puppet-intents"]) == 1
    assert sent["puppet_intents"] is True
    sent.clear()
    assert cli.main(args) == 1
    assert "puppet_intents" not in sent


def test_remote_build_sends_the_puppet_model_only_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    args = ["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), "--puppets", "8"]
    assert cli.main([*args, "--puppet-model", "run-1", "--puppet-model-aim-spread", "1.5"]) == 1
    assert (sent["puppet_model"], sent["puppet_model_aim_spread"]) == ("run-1", 1.5)
    sent.clear()
    assert cli.main(args) == 1
    assert not {"puppet_model", "puppet_model_aim_spread", "puppet_model_exam_order"} & set(sent)
    assert cli.main([*args, "--puppet-model", "run-1", "--puppet-model-exam-order"]) == 1
    assert sent["puppet_model_exam_order"] is True


def test_remote_build_sends_the_puppet_strategy_genome_only_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: dict[str, Any] = {}

    def capture(name: str, vmf: bytes, script: bytes, options: dict[str, Any]) -> bytes:
        sent.update(options)
        raise RemoteBuildError("stop after packing")

    genome = {
        n: float(v) for n, v in zip(evolve.names(evolve.ATTACK), evolve.default_vector(evolve.ATTACK), strict=True)
    }
    path = tmp_path / "strategy-1.genome.json"
    path.write_text(json.dumps(genome))
    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.setattr(submit, "pack_request", capture)
    args = ["remote-build", "specs/examples/first.yaml", "--out", str(tmp_path / "out"), "--puppets", "25"]
    assert cli.main([*args, "--puppet-strategy", str(path)]) == 1
    assert sent["puppet_strategy"] == genome
    sent.clear()
    assert cli.main(args) == 1
    assert "puppet_strategy" not in sent
    path.write_text("[]")
    assert cli.main([*args, "--puppet-strategy", str(path)]) == 1


def test_progress_gives_the_seconds_since_submit_at_each_state_change(tmp_path: Path) -> None:
    class Queued(Flaky):
        def __init__(self) -> None:
            super().__init__(0, TransientGatewayError("x"))
            self.states = iter(["queued", "queued", "running", "running", "succeeded"])

        def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
            if data is not None:
                return {"build_id": "build-" + "0" * 26}
            return {"state": next(self.states), "files": []}

    _, sleep, clock = _fake_time()
    messages: list[str] = []
    remote_build(Queued(), REQUEST, tmp_path, sleep=sleep, clock=clock, progress=messages.append, poll_seconds=10)
    assert [m.split(": ", 1)[1] for m in messages if ": " in m and "retrying" not in m] == [
        "queued after 0 s",
        "running after 20 s",
        "succeeded after 40 s",
    ]


def test_a_build_still_queued_at_the_deadline_raises_a_queue_error_with_its_id(tmp_path: Path) -> None:
    class Busy(Gateway):
        def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
            if data is not None:
                return {"build_id": "build-" + "0" * 26}
            return {"state": "queued", "files": []}

    now = [0.0]
    with pytest.raises(BuildQueuedError) as info:
        remote_build(
            Busy("http://x", "t"),
            REQUEST,
            tmp_path,
            wait_seconds=30,
            poll_seconds=10,
            sleep=lambda s: now.__setitem__(0, now[0] + s),
            clock=lambda: now[0],
        )
    assert info.value.build_id == "build-" + "0" * 26
    assert info.value.waited == 30
