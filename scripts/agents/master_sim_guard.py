"""Lets the master guard judge the results of master's simulator run on the test runner.

The guard (master_guard.py) judges check runs of push runs. `SimGuard` judges the results that master-sim.py keeps in
.pm/master-sim/results/COMMIT.json instead. It reverts the merge that broke a test, or reports the test as flaky when
that merge changed nothing the test depends on.

Only the newest commit is tested, so a red result covers several merges. master-sim.py then runs the newly failed files
(`new`) on commits between the last result in which they passed and the red one, until it has the merge that broke them
(`culprit`). Without a `culprit` nothing is reverted. The status `master-sim` on GitHub is red all the same.
"""

import json
from pathlib import Path

import master_guard


class SimGuard(master_guard.MasterGuard):
    """The master guard on the results of the test runner: same reverts and issues, another way to find the merge."""

    def __init__(self, gh, folder: Path, repo: str, *args, **kwargs):
        super().__init__(gh, *args, **kwargs)
        self._folder, self._repo = folder, repo

    def _result(self, sha):
        try:
            result = json.loads((self._folder / f"{sha}.json").read_text())
        except (OSError, ValueError):
            return None
        return None if result.get("partial") or result["state"] not in ("success", "failure") else result

    def _verdict(self, result, files):
        """The failed tests of `files`, in the shape of master_guard.classify. A file can name no test."""
        failed = {f: r for f, r in result["files"].items() if r["state"] == "failed" and f in files}
        url = f"https://github.com/{self._repo}/commit/{result['commit']}"
        tests = [t for f in sorted(failed) for t in failed[f].get("tests") or [f]]
        stages = [{"name": "master-sim", "url": url, "tests": tests}]
        return {"kind": "test", "run": f"master-sim-{result['commit'][:10]}", "url": url, "stages": stages}

    def step(self) -> None:
        if self.state.get("stopped"):
            self.decide("-", "no action: the guard is stopped")
            return
        commits = self.gh.master_commits(self.cfg.get("history_commits", 100))
        results = [r for sha in commits if (r := self._result(sha))]  # newest first
        if self.state.get("revert"):
            self.follow_revert(commits)
            if self.state.get("stopped") or self.state.get("revert"):
                self.decide("master-sim", "no action: waiting for the revert")
                return
        if not results:
            self.decide("master-sim", "no action: no result")
            return
        newest = results[0]
        name = f"master-sim-{newest['commit'][:10]}"
        # An older failure counts while its files stay red: a revert that was open then may have held it back.
        still_red = set(newest["files"])
        for result in results:
            still_red &= {f for f, r in result["files"].items() if r["state"] == "failed"}
            culprit, red = result.get("culprit"), still_red & set(result.get("new", []))
            if not culprit or not red or culprit in self.state["handled"]:
                continue
            verdict = self._verdict(result, red)
            if self.tied_to(culprit, verdict):
                self.decide(name, f"test failure, revert {culprit[:10]}")
                self.revert(culprit, verdict)
            else:
                self.decide(name, f"test failure not tied to {culprit[:10]}, no revert")
                self.report_flaky(culprit, verdict)
                self.state["handled"][culprit] = "not-tied"
            return
        self.decide(name, f"no action: {newest['state']}")

    def judge_revert(self, commits, merge_sha):
        """A result that contains the revert and has none of its files red shows that it worked; else the oldest one
        that has them red counts. A file without a result says nothing."""
        since = commits[: commits.index(merge_sha) + 1] if merge_sha in commits else []
        files = {master_guard.test_file(t) for t in self.state["revert"]["tests"]}
        verdict = {"kind": "pending"}
        for result in filter(None, map(self._result, since)):
            states = {result["files"].get(f, {}).get("state") for f in files}
            if "failed" in states:
                verdict = self._verdict(result, files)
            elif "no-result" not in states:
                return {"kind": "success"}
        return verdict

    def revert_worked(self, commits, revert, verdict):
        """True when only other tests of the files failed. A bare file name stands for each of its tests."""
        before, now = set(revert["tests"]), set(master_guard.verdict_tests(verdict))
        return not (before & now or any("::" not in t for t in before | now))
