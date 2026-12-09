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


def test_pull_request_run_cancels_its_older_run() -> None:
    assert f'{CANCEL}: "true"' in (ROOT / ".tekton/pull-request.yaml").read_text()


def test_master_push_run_never_cancels_a_started_run() -> None:
    assert CANCEL not in (ROOT / ".tekton/push.yaml").read_text()


def test_chart_push_run_is_not_cancelled() -> None:
    assert CANCEL not in (ROOT / ".tekton/chart-push.yaml").read_text()


def test_generated_files_match_the_generator() -> None:
    before = {p: p.read_text() for p in IMAGE_RUNS}
    subprocess.run([sys.executable, str(ROOT / ".tekton/images/generate.py")], check=True)
    assert {p: p.read_text() for p in IMAGE_RUNS} == before


def test_builder_pull_request_run_ignores_src_only_changes() -> None:
    text = (ROOT / ".tekton/images/builder-pull-request.yaml").read_text()
    assert '"src/***"' not in text
    for path in (
        "images/builder/***",
        "pyproject.toml",
        "uv.lock",
        "packages/***",
        "images/compile/bin/***",
        "images/image.mk",
        ".tekton/images/***",
    ):
        assert f'"{path}".pathChanged()' in text


def test_builder_push_run_still_triggers_on_src() -> None:
    assert '"src/***".pathChanged()' in (ROOT / ".tekton/images/builder-push.yaml").read_text()
