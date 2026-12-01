"""Runs against the deployed build service: one remote build of the first example feeds every test here."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from mapgen import cli
from mapgen.analyze import registered, write
from mapgen.build import gate, loop
from mapgen.build.remote import TOKEN_ENV, URL_ENV, RemoteBuildError, service_from_environment, service_reachable

pytestmark = pytest.mark.service

SPEC = Path(__file__).parents[2] / "specs" / "examples" / "first.yaml"
EXPECTED = Path(__file__).parents[1] / "corpus" / "expected.json"


@dataclass(frozen=True)
class Built:
    folder: Path
    name: str
    summary: dict[str, object]


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    try:
        url, token = service_from_environment()
    except RemoteBuildError as error:
        pytest.skip(str(error))
    if not service_reachable(url):
        pytest.skip(f"the build service at {url} did not answer GET /healthz")
    folder = tmp_path_factory.mktemp("first_build")
    mp = pytest.MonkeyPatch()
    mp.setenv(URL_ENV, url)
    mp.setenv(TOKEN_ENV, token)
    try:
        assert cli.main(["remote-build", str(SPEC), "--out", str(folder)]) == 0
        # validate reads the script and the spec-ID map that sit next to the BSP.
        assert cli.main(["build", str(SPEC), "--out", str(folder)]) == 0
    finally:
        mp.undo()
    (bsp,) = folder.glob("*.bsp")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return Built(folder, bsp.stem, summary)


def test_validate_passes_on_the_built_first_map(built: Built, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["validate", str(built.folder / f"{built.name}.bsp")]) == 0
    assert json.loads(capsys.readouterr().out)["passed"] is True


def test_generated_nav_connects_every_stage_spawn_to_its_objective(built: Built, tmp_path: Path) -> None:
    # The analyzers look for <corpus>/<map>/<map>.bsp and its script.
    corpus = tmp_path / "corpus"
    shutil.copytree(built.folder, corpus / built.name)
    target = write(registered()["routes"], corpus, built.name, tmp_path / "out")
    stages = json.loads(target.read_bytes())["results"]["stages"]
    assert stages
    for stage in stages:
        assert stage["problems"] == []
    assert any(stage["attacker"] is not None for stage in stages)


def test_bot_round_plays_its_full_length_with_kills(built: Built) -> None:
    rounds = built.summary["rounds"]
    assert isinstance(rounds, list)
    assert rounds
    for round_ in rounds:
        assert round_["kills"] > 0
        assert round_["minutes"] > 0
        assert round_["end_reason"] in {"time", "round_win"}


def test_first_stuck_rate_is_within_twice_the_shipped_nav_median(built: Built) -> None:
    baselines = json.loads(EXPECTED.read_text())["stuck_baselines"]
    result = gate.check(built.summary, baselines)
    assert result.passed, f"stuck rate {result.rate:.3f} is over the limit {result.limit:.3f}"


def test_one_command_runs_the_whole_loop_for_first_in_under_thirty_minutes(
    corpus_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url, token = service_from_environment()
    if not service_reachable(url):
        pytest.skip(f"the build service at {url} did not answer GET /healthz")
    monkeypatch.setenv(URL_ENV, url)
    monkeypatch.setenv(TOKEN_ENV, token)
    ranges_folder = tmp_path / "ranges"
    assert cli.main(["corpus", "run", "--corpus", str(corpus_dir), "--out", str(ranges_folder)]) == 0

    out = tmp_path / "loop"
    started = time.monotonic()
    status = cli.main(
        [
            "loop",
            str(SPEC),
            "--out",
            str(out),
            "--ranges",
            str(ranges_folder / "metrics.json"),
            "--baselines",
            str(EXPECTED),
        ]
    )
    minutes = (time.monotonic() - started) / 60.0
    assert status == 0
    assert minutes < loop.BUDGET_MINUTES
    document = json.loads((out / loop.LOOP_FILE).read_text(encoding="utf-8"))
    assert document["passed"] is True
    assert [step["status"] for step in document["steps"]] == ["passed"] * 6
    assert (out / "report" / document["map"] / "report.html").is_file()
    assert (out / document["map"] / "summary.json").is_file()
