"""One real `mapgen generate` with the real LLM and the deployed build service.

`make generate-check` runs these; they skip without `claude` or the service, and CI never runs them.
One run on the fixed brief feeds every test here.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import pytest

from mapgen import cli
from mapgen.build.remote import TOKEN_ENV, URL_ENV
from mapgen.generate.llm import CLAUDE_EXECUTABLE, ClaudeCodeLLM, LLMError
from mapgen.generate.loop import DEFAULT_MAX_REVISIONS

pytestmark = pytest.mark.real_run

BRIEF = Path(__file__).parents[1] / "fixtures" / "real_run" / "brief.yaml"
STAGE_COUNT = 3


@dataclass(frozen=True)
class Generated:
    exit_code: int
    folder: Path
    run: dict[str, object]

    def final_summary(self) -> dict[str, object]:
        number = int(str(self.run["revisions"]))
        if not (self.folder / f"r{number:02d}.summary.json").is_file():
            pytest.fail(
                f"no build happened: the run ended {self.run['outcome']} after {number} revisions: {self.run['error']}"
            )
        summary: dict[str, object] = json.loads((self.folder / f"r{number:02d}.summary.json").read_text("utf-8"))
        return summary


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory, build_service_once: tuple[str, str]) -> Generated:
    if shutil.which(CLAUDE_EXECUTABLE) is None:
        pytest.skip(f"`{CLAUDE_EXECUTABLE}` is not on PATH")
    url, token = build_service_once
    try:
        ClaudeCodeLLM().complete("Reply with the word OK.")
    except LLMError as error:
        pytest.skip(f"`{CLAUDE_EXECUTABLE} -p` does not answer: {error}")
    out = tmp_path_factory.mktemp("generate")
    mp = pytest.MonkeyPatch()
    mp.setenv(URL_ENV, url)
    mp.setenv(TOKEN_ENV, token)
    try:
        code = cli.main(["generate", str(BRIEF), "--out", str(out), "--max-revisions", str(DEFAULT_MAX_REVISIONS)])
    finally:
        mp.undo()
    (folder,) = [p for p in out.iterdir() if p.is_dir()]
    return Generated(code, folder, json.loads((folder / "run.json").read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def build_service_once() -> tuple[str, str]:
    from mapgen.build.remote import RemoteBuildError, service_from_environment, service_reachable  # noqa: PLC0415

    try:
        url, token = service_from_environment()
    except RemoteBuildError as error:
        pytest.skip(str(error))
    if not service_reachable(url):
        pytest.skip(f"the build service at {url} did not answer GET /healthz")
    return url, token


def test_the_generated_map_passes_the_gate_within_the_revision_limit(generated: Generated) -> None:
    assert generated.run["outcome"] == "passed", generated.run
    assert generated.exit_code == 0
    assert 1 <= int(str(generated.run["revisions"])) <= DEFAULT_MAX_REVISIONS


def test_a_real_build_of_the_generated_map_reaches_a_stage_and_passes_the_objective_check(
    generated: Generated,
) -> None:
    summary = generated.final_summary()
    rounds = summary["rounds"]
    assert isinstance(rounds, list)
    assert len(rounds) == 3, summary
    reached = [r["stages_reached"] for r in rounds if r.get("stages_reached") is not None]
    assert reached
    assert max(reached) >= 1, [r.get("stages_reached") for r in rounds]
    check = summary["objective_check"]
    assert isinstance(check, dict)
    assert len(check["stages"]) == STAGE_COUNT, check
    assert check["passed"] is True, check
