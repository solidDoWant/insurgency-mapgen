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


@pytest.mark.parametrize("path", [p for p in IMAGE_RUNS if "pull-request" in p.name], ids=lambda p: p.name)
def test_image_pull_request_runs_cancel_superseded_runs(path: Path) -> None:
    assert f'{CANCEL}: "true"' in path.read_text()


@pytest.mark.parametrize("image", ["client", "compile"])
def test_push_runs_of_rarely_changed_images_are_never_cancelled(image: str) -> None:
    assert CANCEL not in (ROOT / f".tekton/images/{image}-push.yaml").read_text()


def test_a_newer_builder_push_run_cancels_the_older_one() -> None:
    assert f'{CANCEL}: "true"' in (ROOT / ".tekton/images/builder-push.yaml").read_text()


@pytest.mark.parametrize("path", IMAGE_RUNS, ids=lambda p: p.name)
def test_image_run_timeouts_fit_a_cold_build(path: Path) -> None:
    text = path.read_text()
    assert "timeout: 1h\n" in text
    assert "pipeline: 2h30m" in text


@pytest.mark.parametrize("image", ["client", "compile", "builder"])
def test_image_runs_watch_only_their_own_run_files(image: str) -> None:
    others = [i for i in ("client", "compile", "builder") if i != image]
    for kind in ("pull-request", "push"):
        text = (ROOT / f".tekton/images/{image}-{kind}.yaml").read_text()
        assert ".tekton/images/***" not in text
        assert f'".tekton/images/{image}-*.yaml".pathChanged()' in text
        assert '".tekton/images/generate.py".pathChanged()' in text
        for other in others:
            assert f"{other}-*.yaml" not in text


def test_pull_request_run_cancels_its_older_run() -> None:
    assert f'{CANCEL}: "true"' in (ROOT / ".tekton/pull-request.yaml").read_text()


@pytest.mark.parametrize(
    "path",
    [ROOT / ".tekton/pull-request.yaml", *(p for p in IMAGE_RUNS if "pull-request" in p.name)],
    ids=lambda p: p.name,
)
def test_a_draft_starts_no_run_until_it_is_ready_or_a_comment_asks(path: Path) -> None:
    text = path.read_text()
    # A comment's event has no body.pull_request: without has(), /retest fails to evaluate and starts nothing.
    assert "(!has(body.pull_request) || !body.pull_request.draft)" in text
    # Marking the draft ready is what starts its run.
    assert "ready_for_review" not in text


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
        ".tekton/images/builder-*.yaml",
    ):
        assert f'"{path}".pathChanged()' in text


def test_builder_push_run_still_triggers_on_src() -> None:
    assert '"src/***".pathChanged()' in (ROOT / ".tekton/images/builder-push.yaml").read_text()
