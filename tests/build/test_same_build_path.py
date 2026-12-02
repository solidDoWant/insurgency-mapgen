"""``mapgen generate`` and ``mapgen remote-build`` send the same request and keep the same local files."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from mapgen import cli
from mapgen.build.remote import TOKEN_ENV, URL_ENV, Gateway
from mapgen.build.submit import request_options
from mapgen.build.vmf import build_map
from mapgen.generate.loop import RemoteRunner
from mapgen.spec import parse_spec
from mapgen.spec.lint import load_yaml

SPEC = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


class _FakeGateway(Gateway):
    """Keeps the request it is sent and finishes the build at once with only a summary."""

    def __init__(self) -> None:
        super().__init__("http://x", "t")
        self.requests: list[bytes] = []

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        if data is not None:
            self.requests.append(data)
            return {"build_id": "build-" + "0" * 26}
        return {"state": "succeeded", "files": ["summary.json"]}

    def download(self, path: str, target: Path) -> None:
        target.write_text(json.dumps({"failure": None}))


def _members(request: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(request), mode="r:gz") as tar:
        result = {}
        for member in tar.getmembers():
            handle = tar.extractfile(member)
            assert handle is not None
            result[member.name] = handle.read()
        return result


def _files(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != "summary.json"
    }


def test_generate_and_remote_build_send_the_same_request_and_keep_the_same_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(URL_ENV, "http://x")
    monkeypatch.setenv(TOKEN_ENV, "t")
    gateway = _FakeGateway()
    monkeypatch.setattr(cli, "Gateway", lambda *_args: gateway)
    status = cli.main(
        [
            *("remote-build", str(SPEC), "--out", str(tmp_path / "cli"), "--objective-check"),
            *("--round-minutes", "7", "--timescale", "5", "--rounds", "3"),
        ]
    )
    assert status == 0

    spec, _ = parse_spec(load_yaml(SPEC.read_text(encoding="utf-8")))
    assert spec is not None
    built = build_map(spec)
    options = request_options(rounds=3, round_minutes=7, timescale=5, objective_check=True)
    RemoteRunner(gateway, options, 60.0).build(built, tmp_path / "generate")

    assert len(gateway.requests) == 2
    from_cli, from_generate = (_members(r) for r in gateway.requests)
    assert from_cli == from_generate
    assert sorted(from_cli) == sorted([f"{built.name}.vmf", f"{built.name}.txt", "options.json"])
    assert json.loads(from_cli["options.json"])["objective_check"] is True

    local = _files(tmp_path / "generate")
    assert local == _files(tmp_path / "cli")
    for suffix in (".vmf", ".txt", ".ids.json"):
        assert f"{built.name}{suffix}" in local


class _RecordingGateway(_FakeGateway):
    """Serves a compile-only build with a map and nav, and a full build with only a summary."""

    def json(self, path: str, data: bytes | None = None) -> dict[str, Any]:
        if data is not None:
            self.requests.append(data)
            return {"build_id": f"build-{len(self.requests):026d}"}
        if path.endswith(f"{1:026d}"):
            return {"state": "succeeded", "files": ["mg_first_coop.bsp", "mg_first_coop.nav"]}
        return {"state": "succeeded", "files": ["summary.json"]}

    def download(self, path: str, target: Path) -> None:
        target.write_text(json.dumps({"failure": None}) if target.name == "summary.json" else "made by the test")


def _built() -> Any:
    spec, _ = parse_spec(load_yaml(SPEC.read_text(encoding="utf-8")))
    assert spec is not None
    return build_map(spec)


def test_compile_asks_for_no_rounds_and_the_full_build_of_that_revision_reuses_it(tmp_path: Path) -> None:
    built = _built()
    gateway = _RecordingGateway()
    runner = RemoteRunner(gateway, request_options(rounds=3, round_minutes=7, timescale=5, objective_check=True), 60.0)

    bsp = runner.compile(built, tmp_path / "compile")
    runner.build(built, tmp_path / "build")

    assert bsp == tmp_path / "compile" / f"{built.name}.bsp"
    compile_options = json.loads(_members(gateway.requests[0])["options.json"])
    full_options = json.loads(_members(gateway.requests[1])["options.json"])
    assert compile_options["rounds"] == 0
    assert "objective_check" not in compile_options
    assert full_options["rounds"] == 3
    assert full_options["from_build"] == f"build-{1:026d}"
    assert full_options["spec_sha256"] == compile_options["spec_sha256"]


def test_a_full_build_of_a_revision_that_was_not_compiled_first_has_no_from_build(tmp_path: Path) -> None:
    built = _built()
    gateway = _FakeGateway()
    RemoteRunner(gateway, request_options(rounds=3, round_minutes=7, timescale=5), 60.0).build(built, tmp_path / "b")
    assert "from_build" not in json.loads(_members(gateway.requests[0])["options.json"])
