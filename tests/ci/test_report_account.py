"""Which tasks of the CI runs get the account that can write check runs."""

from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

TEKTON = Path(__file__).resolve().parents[2] / ".tekton"
REPORT_ACCOUNT = "ci-report"


def _accounts(run_file: str) -> tuple[str | None, dict[str, str | None]]:
    """The account of the whole run (None: the namespace's build account), and the account each task names."""
    spec = yaml.safe_load((TEKTON / run_file).read_text())["spec"]
    tasks = {t["pipelineTaskName"]: t.get("serviceAccountName") for t in spec["taskRunSpecs"]}
    return spec.get("taskRunTemplate", {}).get("serviceAccountName"), tasks


@pytest.mark.parametrize("run_file", ["pull-request.yaml", "push.yaml"])
def test_the_ci_pod_does_not_get_the_token_that_writes_check_runs(run_file: str) -> None:
    whole_run, tasks = _accounts(run_file)
    assert "ci" in tasks
    assert whole_run != REPORT_ACCOUNT
    assert tasks["ci"] != REPORT_ACCOUNT


@pytest.mark.parametrize("run_file", ["pull-request.yaml", "push.yaml"])
def test_no_reporter_pod_stays_while_a_run_waits(run_file: str) -> None:
    # With the token, report-live runs for as long as its ci pod, the wait for a node included. Without it, it exits.
    whole_run, tasks = _accounts(run_file)
    assert tasks.get("report-live") is None
    assert whole_run is None


@pytest.mark.parametrize("run_file", ["pull-request.yaml", "push.yaml"])
def test_the_report_at_the_end_of_a_run_can_write_check_runs(run_file: str) -> None:
    _, tasks = _accounts(run_file)
    assert tasks["report"] == REPORT_ACCOUNT
