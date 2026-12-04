"""Which Tekton runs cancel their superseded run."""

import re
from pathlib import Path

TEKTON = Path(__file__).resolve().parents[2] / ".tekton"
CANCEL = re.compile(r'^\s+pipelinesascode\.tekton\.dev/cancel-in-progress: "true"$', re.M)


def test_pull_request_run_cancels_its_older_run() -> None:
    assert CANCEL.search((TEKTON / "pull-request.yaml").read_text())


def test_master_runs_never_cancel_each_other() -> None:
    for name in ("push.yaml", "chart-push.yaml"):
        assert "cancel-in-progress" not in (TEKTON / name).read_text()
