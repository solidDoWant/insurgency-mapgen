"""Which `Host` headers the dashboard servers answer, on both servers and through the command line."""

import http.client
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from mapgen.cli import main
from mapgen.report import dashboard, live, sweep_site
from mapgen.report.host_rule import HostRule
from tests.report.sweep_fixture import make_sweep


@pytest.mark.parametrize(
    "header",
    ["127.0.0.1", "127.0.0.1:8000", "localhost", "localhost:1", "LocalHost:65535"],
)
def test_the_loopback_names_are_answered_by_default(header: str) -> None:
    assert HostRule("127.0.0.1").allows(header)


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "evil.example",
        "evil.example:8000",
        "localhost.evil.example",
        "evil.example.localhost",
        "notlocalhost",
        "local",
        "127.0.0.1.evil.example",
        "evil.example@localhost",
        "localhost@evil.example",
        "localhost/evil",
        "localhost:abc",
        "localhost:8000:9000",
        "localhost.",
        "[::1]:8000",
        "::1",
    ],
)
def test_any_other_name_is_refused_by_default(header: str | None) -> None:
    assert not HostRule("127.0.0.1").allows(header)


@pytest.mark.parametrize(
    ("allowed", "header", "answered"),
    [
        ("gpu-box", "gpu-box", True),
        ("gpu-box", "GPU-Box:8000", True),
        ("GPU-Box", "gpu-box:1234", True),
        ("gpu-box", "gpu-box.lan", False),
        ("gpu-box", "my-gpu-box", False),
        ("gpu-box", "gpu", False),
        ("gpu-box.lan", "gpu-box", False),
        ("192.168.1.5", "192.168.1.5:8000", True),
        ("192.168.1.5", "192.168.1.50:8000", False),
        ("192.168.1.50", "192.168.1.5", False),
        ("::1", "[::1]", True),
        ("::1", "[::1]:8000", True),
        ("[::1]", "[::1]:8000", True),
        ("FE80::ab", "[fe80::AB]:8000", True),
        ("::1", "[::2]:8000", False),
        ("::1", "[::11]:8000", False),
        ("::1", "::1:8000", False),
    ],
)
def test_an_allowed_host_matches_the_whole_name_only(allowed: str, header: str, answered: bool) -> None:
    rule = HostRule("127.0.0.1", [allowed])
    assert rule.allows(header) is answered
    assert rule.allows("localhost")
    assert not rule.allows("evil.example")


@pytest.mark.parametrize(
    "text", ["", "gpu-box:8000", "[::1]:8000", "http://gpu-box", "gpu-box/", "*", "*.lan", "a@b", "a:b:c"]
)
def test_an_allowed_value_that_is_not_one_host_name_is_an_error(text: str) -> None:
    with pytest.raises(dashboard.DashboardError, match="--allow-host"):
        HostRule("127.0.0.1", [text])


def test_the_listening_address_is_answered_and_an_empty_one_admits_no_missing_header() -> None:
    assert HostRule("10.1.2.3").allows("10.1.2.3:8000")
    assert not HostRule("").allows(None)
    assert not HostRule("").allows("")


@pytest.mark.parametrize("header", [None, "", "evil.example", "[::1]:8000", "a@b"])
def test_allow_all_answers_every_header_and_none(header: str | None) -> None:
    assert HostRule("127.0.0.1", allow_all=True).allows(header)


def _status(port: int, host: str | None) -> int:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest("GET", "/index.html", skip_host=True)
        if host is not None:
            connection.putheader("Host", host)
        connection.endheaders()
        return connection.getresponse().status
    finally:
        connection.close()


def _serving(server: ThreadingHTTPServer) -> Iterator[int]:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture(params=["run", "sweep"])
def make_server(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    if request.param == "sweep":
        folder = make_sweep(tmp_path / "sweep")
        return lambda hosts: sweep_site.SweepServer(folder, 0, hosts=hosts)
    folder = tmp_path / "run"
    folder.mkdir()
    return lambda hosts: live.make_server(folder, 0, hosts=hosts)


@pytest.mark.parametrize(
    ("hosts", "expected"),
    [
        (None, {"localhost": 200, "gpu-box:80": 403, "[::1]:80": 403, "evil.example": 403, None: 403}),
        (
            HostRule("127.0.0.1", ["gpu-box", "::1"]),
            {"localhost": 200, "gpu-box:80": 200, "[::1]:80": 200, "evil.example": 403, None: 403},
        ),
        (HostRule("127.0.0.1", allow_all=True), {"evil.example": 200, None: 200}),
    ],
    ids=["default", "allow-host", "allow-all"],
)
def test_the_server_answers_by_its_host_rule(
    make_server: Any, hosts: HostRule | None, expected: dict[str | None, int]
) -> None:
    for port in _serving(make_server(hosts)):
        assert {host: _status(port, host) for host in expected} == expected


@pytest.mark.parametrize("kind", ["run", "sweep"])
@pytest.mark.parametrize(
    ("flags", "answered", "refused"),
    [
        ([], ["localhost"], ["gpu-box", "nas", "evil.example"]),
        (["--allow-host", "gpu-box", "--allow-host", "nas"], ["gpu-box:8000", "NAS"], ["evil.example"]),
        (["--allow-all-hosts"], ["gpu-box", "evil.example"], []),
    ],
)
def test_the_command_hands_its_host_flags_to_the_server(
    kind: str,
    flags: list[str],
    answered: list[str],
    refused: list[str],
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folder = make_sweep(tmp_path / "f") if kind == "sweep" else tmp_path / "f"
    folder.mkdir(exist_ok=True)
    given: list[Any] = []
    monkeypatch.setattr(
        sweep_site if kind == "sweep" else live, "serve", lambda *args, **kwargs: given.extend([args, kwargs])
    )
    assert main(["sim", "dashboard", str(folder), "--serve", *flags]) == 0
    args, kwargs = given
    hosts = kwargs["hosts"]
    assert args[3] == "127.0.0.1"  # the flags leave the listening address alone
    assert all(hosts.allows(name) for name in answered)
    assert not any(hosts.allows(name) for name in refused)


@pytest.mark.parametrize("flags", [["--allow-host", "gpu-box"], ["--allow-all-hosts"]])
def test_the_host_flags_without_serve_are_an_error(
    flags: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["sim", "dashboard", str(tmp_path), *flags]) == 1
    assert "need --serve" in capsys.readouterr().err
    assert not (tmp_path / "dashboard.html").exists()


def test_a_host_with_a_port_is_refused_by_the_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live, "serve", lambda *args, **kwargs: None)  # a command that got this far would serve forever
    assert main(["sim", "dashboard", str(tmp_path), "--serve", "--allow-host", "gpu-box:8000"]) == 1
    assert "without a port" in capsys.readouterr().err
