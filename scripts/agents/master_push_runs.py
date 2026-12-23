"""Shows master's push runs to the master guard without their simulator stages.

Most push runs skip these stages (tests/ci/sim_due.py), so a failure in one that runs them can come from any merge of
the hours before. The guard (master_guard.py) would blame one of them without a search. The scheduler files an issue for
such a failure instead.
"""

import re

import master_guard

SIM_STAGE = re.compile(re.escape(master_guard.STAGE_PREFIX) + r"sim(-|$)")
TITLE = "master: simulator tests failed in a push run"


def failed(check):
    return (check.get("conclusion") or "").lower() in master_guard.FAILED


class PushRuns:
    """The push runs as if they had no simulator stages. `reports` gets the text of each failure that this hides."""

    def __init__(self, port):
        self._port, self.reports = port, {}

    def __getattr__(self, name):
        return getattr(self._port, name)

    def commit_check_runs(self, sha):
        runs = [r for r in self._port.commit_check_runs(sha) if r["name"] not in master_guard.SUM_STAGES]
        shown = [r for r in runs if not SIM_STAGE.match(r["name"])]
        for i, push in enumerate(shown):
            if push["name"] != master_guard.PUSH_CHECK or push.get("status") != "completed" or not failed(push):
                continue
            if master_guard.looks_unfinished(push):
                continue  # it still runs: more stages can fail
            name = master_guard.run_name(push)
            stages = [
                r
                for r in runs
                if master_guard.run_name(r) == name and r["name"].startswith(master_guard.STAGE_PREFIX) and failed(r)
            ]
            sim = [r for r in stages if SIM_STAGE.match(r["name"])]
            if not sim:
                continue
            self.reports[name] = self._report(sha, name, sim)
            if len(sim) == len(stages) and not master_guard.infra_reason(master_guard.report_text(push)):
                shown[i] = {**push, "conclusion": "success"}  # nothing else failed
        return shown

    @staticmethod
    def _report(sha, name, stages):
        lines = []
        for stage in sorted(stages, key=lambda r: r["name"]):
            tests = master_guard.failing_tests(master_guard.report_text(stage))
            named = ", ".join(f"`{t}`" for t in tests) or "no test named, so it can be a failure of the machine"
            lines.append(f"- `{stage['name']}`: {named} ([log]({stage.get('details_url') or ''}))")
        return (
            f"The push run `{name}` on {sha[:10]} failed in simulator stages. It covers every merge since the last run of "
            f"these stages, so the guard reverts nothing: run the failed tests on the commits in between to find the merge "
            f"that broke them, then fix it or revert it.\n\n" + "\n".join(lines)
        )
