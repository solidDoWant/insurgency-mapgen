"""The image PipelineRuns under .tekton/images match their generator and cancel superseded runs."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
IMAGE_RUNS = sorted((ROOT / ".tekton/images").glob("*-*.yaml"))
CANCEL = "pipelinesascode.tekton.dev/cancel-in-progress"


def test_every_image_run_is_found() -> None:
    assert len(IMAGE_RUNS) == 6


@pytest.mark.parametrize("path", IMAGE_RUNS, ids=lambda p: p.name)
def test_image_runs_cancel_superseded_runs(path: Path) -> None:
    assert f'{CANCEL}: "true"' in path.read_text()


@pytest.mark.parametrize("name", ["pull-request.yaml", "push.yaml"])
def test_main_ci_runs_are_not_cancelled(name: str) -> None:
    assert CANCEL not in (ROOT / ".tekton" / name).read_text()


def test_generated_files_match_the_generator() -> None:
    before = {p: p.read_text() for p in IMAGE_RUNS}
    subprocess.run([sys.executable, str(ROOT / ".tekton/images/generate.py")], check=True)
    assert {p: p.read_text() for p in IMAGE_RUNS} == before
