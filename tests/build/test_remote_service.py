"""Runs against the deployed build service; `make build-check` runs it. Skips when the service is unreachable."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen import cli
from mapgen.build.remote import TOKEN_ENV, URL_ENV

pytestmark = pytest.mark.service

SPEC = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def test_remote_build_of_the_first_example_returns_every_artifact(
    build_service: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, token = build_service
    monkeypatch.setenv(URL_ENV, url)
    monkeypatch.setenv(TOKEN_ENV, token)
    assert cli.main(["remote-build", str(SPEC), "--out", str(tmp_path)]) == 0
    names = {p.name for p in tmp_path.iterdir()}
    assert {"compile.log", "server.log", "summary.json"} <= names
    assert any(n.endswith(".bsp") for n in names)
    assert any(n.endswith(".nav") for n in names)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["state"] == "succeeded"
    assert summary["failure"] is None
    assert summary["errors"] == []
