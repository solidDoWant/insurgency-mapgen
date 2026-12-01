"""The loop's remote-build step reaches the build service without a live service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mapgen import cli
from mapgen.build.remote import TOKEN_ENV, URL_ENV, RemoteBuildError

SPEC = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def test_loop_submits_the_remote_build_without_an_objective_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(URL_ENV, "http://127.0.0.1:9")
    monkeypatch.setenv(TOKEN_ENV, "x")
    submitted: list[Any] = []

    def fake_remote_build(gateway: object, request: object, *args: object, **kwargs: object) -> None:
        submitted.append(request)
        raise RemoteBuildError("stopped by the test")

    monkeypatch.setattr(cli, "remote_build", fake_remote_build)
    ranges = tmp_path / "ranges.json"
    ranges.write_text("{}")
    baselines = tmp_path / "baselines.json"
    baselines.write_text("{}")
    status = cli.main(
        ["loop", str(SPEC), "--out", str(tmp_path / "out"), "--ranges", str(ranges), "--baselines", str(baselines)]
    )
    assert status == 1
    assert len(submitted) == 1
