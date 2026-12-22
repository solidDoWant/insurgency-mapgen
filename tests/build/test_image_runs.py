"""The image PipelineRuns under .tekton/images match their generator and cancel superseded runs."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
IMAGE_RUNS = sorted((ROOT / ".tekton/images").glob("*-*.yaml"))
CANCEL = "pipelinesascode.tekton.dev/cancel-in-progress"


def test_every_image_run_is_found() -> None:
    assert len(IMAGE_RUNS) == 6


@pytest.mark.parametrize("path", [p for p in IMAGE_RUNS if "pull-request" in p.name], ids=lambda p: p.name)
def test_image_pull_request_runs_cancel_superseded_runs(path: Path) -> None:
    assert f'{CANCEL}: "true"' in path.read_text()


@pytest.mark.parametrize("image", ["client", "compile", "builder"])
def test_a_newer_push_run_never_cancels_a_started_build(image: str) -> None:
    # Merges come faster than a build ends: with a cancel, no image is ever finished.
    assert CANCEL not in (ROOT / f".tekton/images/{image}-push.yaml").read_text()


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


def push_script(image: str) -> str:
    run = yaml.safe_load((ROOT / f".tekton/images/{image}-push.yaml").read_text())
    (build,) = [t for t in run["spec"]["pipelineSpec"]["tasks"] if t["name"] == "build"]
    script = build["params"][0]["value"]
    for name, value in {"revision": "0" * 40, "registry": "h/p", "image": image, "target": "push"}.items():
        script = script.replace(f"$(params.{name})", value)
    return script


def run_push(tmp_path: Path, *, superseded: bool = False, fails: str = "") -> tuple[int, list[str]]:
    """Runs the builder's push script as the docker task does (sh, set -e), with every tool a stub."""
    log = tmp_path / "log"
    log.write_text("")
    source = tmp_path / "source"
    tools = tmp_path / "bin"
    for folder in (source / "scripts/ci", source / "images/builder", tools):
        folder.mkdir(parents=True, exist_ok=True)

    def stub(path: Path, body: str) -> None:
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    stub(tools / "apk", "exit 0")
    stub(tools / "docker", 'case "$*" in *" -Pk /d") printf "h\\nd 1 1 99999999 1 /d\\n";; esac')
    stub(tools / "make", f'case "$1" in push) echo build >>{log}; [ "{fails}" != build ];; *) echo name;; esac')
    stub(source / "scripts/ci/image-superseded.sh", f"exit {0 if superseded else 1}")
    stub(
        source / "scripts/ci/publish-chart-run.sh",
        f'echo "chart $*" >>{log}; [ "{fails}" != chart ]',
    )
    result = subprocess.run(
        ["sh", "-c", "set -e\n" + push_script("builder")],
        cwd=source,
        env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"},
        check=False,
    )
    return result.returncode, log.read_text().splitlines()


CHART = "chart h/p .git/registrygate-ca.crt"


def test_the_builder_push_publishes_the_chart_after_the_image(tmp_path: Path) -> None:
    assert run_push(tmp_path) == (0, ["build", CHART])


def test_a_failed_builder_build_publishes_no_chart(tmp_path: Path) -> None:
    code, steps = run_push(tmp_path, fails="build")
    assert code != 0
    assert steps == ["build"]


def test_a_failed_chart_publish_fails_the_run_and_a_rerun_publishes_it(tmp_path: Path) -> None:
    code, steps = run_push(tmp_path, fails="chart")
    assert code != 0
    assert steps == ["build", CHART]
    assert run_push(tmp_path) == (0, ["build", CHART])


def test_a_superseded_builder_push_builds_and_publishes_nothing(tmp_path: Path) -> None:
    assert run_push(tmp_path, superseded=True) == (0, [])


def test_the_builder_push_needs_one_docker_pod_and_only_it_may_push() -> None:
    spec = yaml.safe_load((ROOT / ".tekton/images/builder-push.yaml").read_text())["spec"]
    tasks = {t["name"]: t for t in spec["pipelineSpec"]["tasks"]}
    assert list(tasks) == ["clone", "stage-ca", "build"]
    assert tasks["stage-ca"]["runAfter"] == ["clone"]
    assert tasks["build"]["runAfter"] == ["stage-ca"]
    assert spec["taskRunSpecs"] == [{"pipelineTaskName": "build", "serviceAccountName": "ci-release"}]
