#!/usr/bin/env python3
"""Tests scripts/ci/fast-lane.sh: which stages a pull request runs in full."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).resolve().parent / "fast-lane.sh"


def run(
    stage: str,
    labels: str | None,
    *,
    api: str | None = None,
    selection: str | None = None,
    known_sha: str | None = None,
    pipeline_labels: str | None = None,
    command: tuple[str, ...] = ("echo", "FULL-RAN"),
) -> subprocess.CompletedProcess[str]:
    """Run the script with fake `curl` (the GitHub API answer, or a failure), `python3` and `make`."""
    env = {k: v for k, v in os.environ.items() if k not in ("TEST_GUARD_PR_LABELS", "CI_PR_LABELS")}
    if pipeline_labels is not None:
        env["CI_PR_LABELS"] = pipeline_labels
    if labels is not None:
        env["TEST_GUARD_PR_LABELS"] = labels
    with tempfile.TemporaryDirectory() as tmp:
        answer = f"cat <<'EOF'\n{api}\nEOF" if api is not None else "exit 22"
        if known_sha is not None:
            # GitHub answers 422 for a commit it does not know.
            answer = f'case "$*" in *"/commits/{known_sha}/pulls"*) {answer}\n;; *) exit 22 ;; esac'
        for name, body in (
            ("curl", answer),
            ("python3", f"echo '{selection}'"),
            ("make", 'echo "MAKE $*"'),
            # A checkout that is a merge commit: its parents are HEAD^1 and HEAD^2.
            ("git", "for a; do last=$a; done; echo \"sha-of-$last\" | sed 's/\\^{commit}$//'"),
        ):
            fake = pathlib.Path(tmp) / name
            fake.write_text(f"#!/bin/sh\n{body}\n")
            fake.chmod(0o755)
        env["PATH"] = tmp + os.pathsep + env["PATH"]
        return subprocess.run(
            [str(SCRIPT), stage, *command], env=env, capture_output=True, text=True, cwd=SCRIPT.parents[2]
        )


class FastLane(unittest.TestCase):
    def test_a_slow_stage_is_skipped_without_the_full_label(self) -> None:
        for stage in ("sim", "sim-2", "sim-3", "sim-4", "sim-slow", "sim-slow-2", "solve", "scripts"):
            result = run(stage, "enhancement")
            self.assertEqual(result.returncode, 0)
            self.assertNotIn("FULL-RAN", result.stdout)

    def test_the_fast_lane_unit_stage_gets_twelve_workers(self) -> None:
        cmd = ("sh", "-c", "echo W=$PYTEST_WORKERS")
        self.assertIn("W=12", run("unit", "enhancement", selection="all", command=cmd).stdout)

    def test_the_full_label_keeps_the_stage_workers(self) -> None:
        cmd = ("sh", "-c", "echo W=${PYTEST_WORKERS-unset}")
        self.assertIn("W=unset", run("unit", "ci:full", command=cmd).stdout)
        self.assertIn("W=unset", run("unit", None, command=cmd).stdout)

    def test_the_full_label_runs_the_whole_stage(self) -> None:
        for stage in ("unit", "sim", "scripts"):
            self.assertIn("FULL-RAN", run(stage, "bug, ci:full ").stdout)

    def test_a_label_that_only_contains_the_name_does_not_count(self) -> None:
        self.assertNotIn("FULL-RAN", run("sim", "ci:full-not,xci:full").stdout)

    def test_an_empty_label_list_is_a_pull_request_without_labels(self) -> None:
        self.assertNotIn("FULL-RAN", run("sim", "").stdout)

    def test_labels_unknown_everywhere_run_the_whole_stage(self) -> None:
        self.assertIn("FULL-RAN", run("sim", None).stdout)

    def test_the_github_api_gives_the_labels_when_the_pipeline_does_not(self) -> None:
        with_label = '[{"state":"open","labels":[{"name":"bug"},{"name":"ci:full"}]}]'
        without = '[{"state":"open","labels":[{"name":"bug"}]}]'
        self.assertIn("FULL-RAN", run("sim", None, api=with_label).stdout)
        self.assertNotIn("FULL-RAN", run("sim", None, api=without).stdout)

    def test_the_pull_request_head_is_found_when_the_checkout_is_an_unknown_merge_commit(self) -> None:
        with_label = '[{"state":"open","labels":[{"name":"ci:full"}]}]'
        self.assertIn("FULL-RAN", run("sim", None, api=with_label, known_sha="sha-of-HEAD^2").stdout)
        without = '[{"state":"open","labels":[{"name":"bug"}]}]'
        result = run("sim", None, api=without, known_sha="sha-of-HEAD^2")
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertIn("(commit sha-of-HEAD^2)", result.stdout)

    def test_the_pipeline_labels_are_used_without_asking_the_api(self) -> None:
        # The fake curl would answer with the full label; the pipeline's empty list must win.
        api = '[{"state":"open","labels":[{"name":"ci:full"}]}]'
        self.assertNotIn("FULL-RAN", run("sim", None, api=api, pipeline_labels="").stdout)
        self.assertIn("FULL-RAN", run("sim", None, pipeline_labels="ci:full").stdout)

    def test_a_commit_the_api_does_not_know_at_all_runs_the_whole_stage(self) -> None:
        self.assertIn("FULL-RAN", run("sim", None, api="[]", known_sha="sha-of-nothing").stdout)

    def test_a_commit_with_no_open_pull_request_runs_the_whole_stage(self) -> None:
        self.assertIn("FULL-RAN", run("sim", None, api="[]").stdout)

    def test_unit_without_the_label_runs_the_selected_tests_not_the_full_command(self) -> None:
        result = run("unit", "", selection="tests/ci\ntests/a.py")
        self.assertNotIn("FULL-RAN", result.stdout)
        self.assertIn("MAKE test-selected-py TESTS=tests/ci tests/a.py", result.stdout)

    def test_unit_runs_the_whole_stage_when_the_selection_says_all(self) -> None:
        self.assertIn("FULL-RAN", run("unit", "", selection="all").stdout)


if __name__ == "__main__":
    unittest.main()
