"""Runs against the deployed build service: one build of the first example with the scripted objective check."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen import cli
from mapgen.build.remote import TOKEN_ENV, URL_ENV, RemoteBuildError, service_from_environment, service_reachable

pytestmark = pytest.mark.service

SPEC = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"


def test_every_objective_of_first_completes_in_order_and_moves_the_spawns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        url, token = service_from_environment()
    except RemoteBuildError as error:
        pytest.skip(str(error))
    if not service_reachable(url):
        pytest.skip(f"the build service at {url} did not answer GET /healthz")
    monkeypatch.setenv(URL_ENV, url)
    monkeypatch.setenv(TOKEN_ENV, token)
    args = [
        "remote-build",
        str(SPEC),
        "--out",
        str(tmp_path),
        "--objective-check",
        "--rounds",
        "1",
        "--round-minutes",
        "5",
    ]
    assert cli.main(args) == 0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    check = summary["objective_check"]
    assert [s["stage"] for s in check["stages"]] == ["stage_plaza", "stage_bunker", "stage_rear"], check
    assert check["passed"] is True, check
