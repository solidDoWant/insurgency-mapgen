#!/usr/bin/env python3
"""Tests scripts/agents/scheduler.py with fake GitHub data, a fake `claude`
executable and a throwaway git repository (no network, no real agents).

  python3 scripts/agents/scheduler_test.py   (also run by `make test`)
"""

from __future__ import annotations

import datetime as dt
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True  # no __pycache__ in the checkout
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scheduler as s  # noqa: E402

# A poll must never call the real build service: a test that needs one sets a stand-in.
os.environ.pop("MAPGEN_BUILD_URL", None)
os.environ.pop("MAPGEN_BUILD_TOKEN", None)

CFG = s.deep_merge(s.DEFAULT_CONFIG, {})
# The pr-reviewer stage is off by default; these tests cover its routing.
REVIEWED = s.deep_merge(CFG, {"reviews": True})
NOW = dt.datetime(2026, 10, 21, 5, 0, tzinfo=dt.timezone.utc)
MS1 = "Phase 1 — Core gateway"
MS2 = "Phase 2 — Security model and web UI"
MILESTONES = {MS1: 1, MS2: 2}


def issue(
    n,
    title=None,
    status="status:todo",
    milestone=MS1,
    labels=(),
    parent=None,
    blocked_by=(),
    author="solidDoWant",
    sub_issues=0,
    comments=0,
):
    lab = set(labels) | ({status} if status else set())
    return s.Issue(
        n, title or f"feat(x): issue {n}", author, lab, milestone, parent, list(blocked_by), sub_issues, comments
    )


def review(verdict, commit, url="https://example/r", headline=""):
    return s.Review(verdict, commit, url, "2026-10-21T00:00:00Z", headline or f"**Verdict: {verdict}**")


def pr(
    n,
    issue_n,
    head="h" * 40,
    check="success",
    draft=False,
    auto=False,
    mergeable="MERGEABLE",
    reviews=(),
    author="solidDoWant",
    branch=None,
    files=("src/mapgen/x.py",),
    failed=(),
    body="",
):
    return s.PR(
        n,
        f"feat(x): pr {n}",
        author,
        draft,
        branch or f"feat/x-{issue_n}",
        head,
        mergeable,
        "CLEAN",
        auto,
        [issue_n] if issue_n else [],
        list(files),
        list(reviews),
        check,
        list(failed),
        body=body,
    )


def snap(issues=(), prs=()):
    return s.Snapshot({i.number: i for i in issues}, {p.number: p for p in prs}, dict(MILESTONES))


def plan_for(sn, state=None, holds=None, cfg=CFG):
    st = {"sessions": {}, "running": {}, "failures": {}, "gave_up": {}, "ci_reruns": {}, "specials": {}}
    st.update(state or {})
    return s.build_plan(sn, st, cfg, holds or {}, NOW)


def keys(plan):
    return [j.key for j in plan.jobs]


class VerdictTest(unittest.TestCase):
    def test_real_headlines(self):
        cases = {
            "**Verdict: merge** (full review). No blocking findings.": "merge",
            "**Verdict: changes requested.** There is one blocking test gap": "changes",
            "**Verdict: no blocking findings; merging once CI is green on the updated branch.**": "merge",
            "**Verdict: request changes (rebase needed).** While CI ran": "changes",
            "**Verdict: approve and merge** (full review; no blocking findings).": "merge",
            "**Verdict: request changes** (one blocking finding, in the policy engine's handling": "changes",
            "**Verdict: reject.** The approach is out of scope.": "reject",
            "**Verdict: merge (light review).** Auto-merge armed at `9a5aa16f`.": "merge",
            # A "request changes" verdict that also says "no blocking".
            "**Verdict: request changes** (rebase needed; the content review of `9a230111` found no blocking "
            "defects)": "changes",
            "**Verdict: rebase needed** (no blocking findings in the content).": "changes",
            "**Verdict: merge (no blocking findings)**": "merge",
            "Thanks, addressed in abc123": None,
        }
        for body, want in cases.items():
            with self.subTest(body=body):
                self.assertEqual(s.parse_verdict(body)[0], want)


class DefaultsTest(unittest.TestCase):
    def test_project_defaults(self):
        self.assertEqual(CFG["repo"], "solidDoWant/insurgency-mapgen")
        self.assertEqual(CFG["required_check"], "Tekton CI / insurgency-mapgen-pull-request-")
        self.assertEqual(CFG["actionable_authors"], ["solidDoWant", "app/ghgate"])
        self.assertEqual(CFG["pr_authors"], ["solidDoWant", "app/ghgate"])
        self.assertEqual(CFG["no_rerun_jobs"], ["stage: lint", "stage: unit", "stage: docs", "stage: scoreboard"])
        self.assertFalse(CFG["reviews"])
        self.assertFalse(CFG["later_phase_work"])
        self.assertTrue(CFG["renovate_prs"])
        self.assertEqual(CFG["slots"], 5)
        self.assertEqual(CFG["max_new_work_slots"], 4)
        self.assertEqual(CFG["critical_parents"], [])
        self.assertEqual(CFG["current_phase"], 1)
        self.assertEqual(CFG["role_models"]["merge-fixer"], {"model": "sonnet", "effort": "low"})
        self.assertEqual(CFG["role_models"]["issue-worker"], {"model": "sonnet", "effort": "medium"})
        self.assertEqual(CFG["label_models"], {"model:opus": {"model": "opus"}})

    def test_model_override_by_role_and_label(self):
        sn = snap([issue(1), issue(2, labels=["model:opus"])])
        worker = lambda n: s.Job(f"worker:{n}", "issue-worker", 5, (), "", "", issue=n)
        self.assertEqual(s.model_override(CFG, worker(1), sn), {"model": "sonnet", "effort": "medium"})
        # The label replaces the role's entry whole: Opus at its default effort.
        self.assertEqual(s.model_override(CFG, worker(2), sn), {"model": "opus"})
        fixer = s.Job("fixer:pr-9", "merge-fixer", 2, (), "", "", issue=2, pr=9)
        self.assertEqual(s.model_override(CFG, fixer, sn), {"model": "sonnet", "effort": "low"})


class PlanTest(unittest.TestCase):
    def test_priority_order_across_tiers(self):
        sn = snap(
            [
                issue(1),
                issue(2, status="status:in-review"),
                issue(3, status="status:in-review"),
                issue(4, status="status:in-review"),
                issue(5, status="status:in-review"),
            ],
            [
                pr(10, 2, head="a" * 40, check="success"),  # T2 review
                pr(11, 3, head="b" * 40, reviews=[review("changes", "b" * 40)]),  # T3 worker
                pr(12, 4, auto=True, mergeable="CONFLICTING"),  # T1 reviewer
                pr(13, 5, check="pending"),  # waits for CI
            ],
        )
        plan = plan_for(sn, cfg=REVIEWED)
        self.assertEqual(keys(plan), ["reviewer:pr-12", "reviewer:pr-10", "worker:3", "worker:1"])
        self.assertIn(("PR #13", "CI pending"), plan.skipped)

    def infra_failed(self):
        return [{"name": "Tekton CI / engine-check", "url": "https://x/1", "run": "run-5", "infra": True}]

    def test_infrastructure_failure_is_rerun_not_sent_to_the_worker(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=self.infra_failed())])
        plan = plan_for(sn)
        self.assertEqual(plan.reruns, [(10, ["run-5"], ["Tekton CI / engine-check"])])
        self.assertEqual(keys(plan), [])

    def test_infrastructure_rerun_waits_between_runs(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=self.infra_failed())])
        wait = CFG["infra_rerun_wait_s"]
        cfg = s.deep_merge(CFG, {"infra_rerun_max": 2})
        for gap, expect_rerun in ((wait - 1, False), (wait, True)):
            at = s.iso(NOW - dt.timedelta(seconds=gap))
            plan = plan_for(sn, {"infra_reruns": {"10": {"sha": "h" * 40, "count": 1, "at": at}}}, cfg=cfg)
            self.assertEqual(bool(plan.reruns), expect_rerun)
            self.assertEqual(keys(plan), [])

    def test_infrastructure_reruns_are_bounded_then_the_worker_gets_the_pr(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=self.infra_failed())])
        at = s.iso(NOW - dt.timedelta(hours=1))
        last = CFG["infra_rerun_max"]
        plan = plan_for(sn, {"infra_reruns": {"10": {"sha": "h" * 40, "count": last - 1, "at": at}}})
        self.assertEqual(len(plan.reruns), 1)
        plan = plan_for(sn, {"infra_reruns": {"10": {"sha": "h" * 40, "count": last, "at": at}}})
        self.assertEqual(plan.reruns, [])
        self.assertEqual(keys(plan), ["worker:2"])

    def test_infrastructure_reruns_count_per_head(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=self.infra_failed())])
        old = {"sha": "o" * 40, "count": CFG["infra_rerun_max"], "at": s.iso(NOW)}
        self.assertEqual(len(plan_for(sn, {"infra_reruns": {"10": old}}).reruns), 1)

    def test_a_real_failure_next_to_an_infrastructure_one_goes_to_the_worker(self):
        failed = self.infra_failed() + [{"name": "stage: lint", "url": "https://x/2", "run": "run-5"}]
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=failed)])
        plan = plan_for(sn)
        self.assertEqual(plan.reruns, [])
        self.assertEqual(keys(plan), ["worker:2"])

    def test_armed_ci_failure_reruns_once_then_worker(self):
        failed = [{"name": "stage: e2e", "url": "https://x/1", "run": "run-99"}]
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)])
        plan = plan_for(sn)
        self.assertEqual(plan.reruns, [(10, ["run-99"], ["stage: e2e"])])
        self.assertEqual(keys(plan), [])
        plan = plan_for(sn, {"ci_reruns": {"10": {"sha": "h" * 40, "jobs": ["e2e"]}}})
        self.assertEqual(plan.reruns, [])
        self.assertEqual(keys(plan), ["worker:2"])
        self.assertIn("stage: e2e (https://x/1)", plan.jobs[0].trigger)

    def test_armed_lint_failure_goes_to_the_worker_without_a_rerun(self):
        failed = [
            {"name": "stage: lint", "url": "https://x/1", "run": "run-99"},
            {"name": "stage: unit", "url": "https://x/2", "run": "run-99"},
        ]
        plan = plan_for(
            snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)])
        )
        self.assertEqual(plan.reruns, [])
        self.assertEqual(keys(plan), ["worker:2"])
        self.assertIn("stage: lint (https://x/1)", plan.jobs[0].trigger)
        self.assertIn("reproduce the failing tests locally", plan.jobs[0].trigger)
        failed = [{"name": "stage: scoreboard", "url": "https://x/3", "run": "run-98"}]
        plan = plan_for(
            snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)])
        )
        self.assertEqual((plan.reruns, keys(plan)), ([], ["worker:2"]))

    def test_armed_assertion_failure_goes_to_the_worker_without_a_rerun(self):
        failed = [{"name": "stage: e2e", "url": "https://x/1", "run": "run-99", "assertion": True}]
        plan = plan_for(
            snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)])
        )
        self.assertEqual((plan.reruns, keys(plan)), ([], ["worker:2"]))
        self.assertIn("assertion failures, so it was not re-run", plan.jobs[0].trigger)
        failed[0]["assertion"] = False
        plan = plan_for(
            snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)])
        )
        self.assertEqual((plan.reruns, keys(plan)), ([(10, ["run-99"], ["stage: e2e"])], []))

    def test_red_unarmed_pr_goes_to_reviewer(self):
        plan = plan_for(snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure")]), cfg=REVIEWED)
        self.assertEqual(keys(plan), ["reviewer:pr-10"])

    def test_reviewed_head_and_moved_head(self):
        approved = pr(10, 2, head="a" * 40, reviews=[review("merge", "a" * 40)])
        self.assertEqual(keys(plan_for(snap([issue(2, status="status:in-review")], [approved]), cfg=REVIEWED)), [])
        # The worker pushed after a change request: back to a reviewer once CI finishes.
        moved = pr(10, 2, head="c" * 40, reviews=[review("changes", "a" * 40)])
        self.assertEqual(
            keys(plan_for(snap([issue(2, status="status:in-review")], [moved]), cfg=REVIEWED)), ["reviewer:pr-10"]
        )

    def test_fixer_that_found_nothing_is_not_launched_again_on_the_same_heads(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, mergeable="CONFLICTING")])
        self.assertEqual(keys(plan_for(sn)), ["fixer:pr-10"])
        noop = {"fixer:pr-10": {"head": "h" * 40, "master": "m1", "count": 1}}
        plan = plan_for(sn, state={"fixer_noop": noop, "master_sha": "m1"})
        self.assertEqual(keys(plan), [])
        self.assertIn("fixer:pr-10", [k for k, _ in plan.skipped])
        # A new master head allows one more run; a new PR head allows it again.
        self.assertEqual(keys(plan_for(sn, state={"fixer_noop": noop, "master_sha": "m2"})), ["fixer:pr-10"])
        moved = snap([issue(2, status="status:in-review")], [pr(10, 2, head="n" * 40, mergeable="CONFLICTING")])
        self.assertEqual(keys(plan_for(moved, state={"fixer_noop": noop, "master_sha": "m1"})), ["fixer:pr-10"])

    def test_reviewed_conflicting_pr_goes_to_the_fixer_not_a_worker(self):
        sn = snap(
            [issue(2, status="status:in-review")],
            [pr(10, 2, mergeable="CONFLICTING", reviews=[review("merge", "h" * 40)])],
        )
        self.assertEqual(keys(plan_for(sn)), ["fixer:pr-10"])

    def test_armed_conflicting_pr_obeys_the_fixer_record_too(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, mergeable="CONFLICTING", auto=True)])
        noop = {"fixer:pr-10": {"head": "h" * 40, "master": "m1", "count": 1}}
        self.assertEqual(keys(plan_for(sn, state={"fixer_noop": noop, "master_sha": "m1"})), [])

    def test_second_empty_fixer_run_stops_the_fixer_whatever_master_does(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, mergeable="CONFLICTING")])
        noop = {"fixer:pr-10": {"head": "h" * 40, "master": "m2", "count": 2}}
        self.assertEqual(keys(plan_for(sn, state={"fixer_noop": noop, "master_sha": "m3"})), [])

    def test_conflicting_unreviewed_pr_does_not_wait_for_ci(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, check="missing", mergeable="CONFLICTING")])
        self.assertEqual(keys(plan_for(sn, cfg=REVIEWED)), ["reviewer:pr-10"])

    def test_skips_drafts_renovate_foreign_prs_and_holds(self):
        sn = snap(
            [issue(2, status="status:in-review"), issue(3, status="status:in-review")],
            [
                pr(10, 2, draft=True),
                pr(11, None, author="renovate", branch="renovate/go"),
                pr(12, None, branch="renovate/npm"),
                pr(13, 3),
            ],
        )
        self.assertEqual(keys(plan_for(sn, holds={"pr:13": "operator"})), [])
        self.assertEqual(keys(plan_for(sn, holds={"issue:3": "wait for bug hunt"})), [])
        self.assertEqual(keys(plan_for(sn, cfg=REVIEWED)), ["reviewer:pr-13"])

    def test_ready_issue_filters(self):
        sn = snap(
            [
                issue(1),
                issue(2, author="mallory"),
                issue(3, labels=["needs-human"]),
                issue(4, blocked_by=[(1, "OPEN")]),
                issue(5, blocked_by=[(1, "CLOSED")]),
                issue(6, status="status:triage"),
                issue(7, sub_issues=3),  # a tracker
                issue(8, author="github-actions"),  # no workflow here files issues
                issue(9, status="status:blocked"),
            ]
        )
        plan = plan_for(sn, holds={"issue:5": "x"})
        self.assertEqual(sorted(keys(plan)), ["worker:1"])
        self.assertIn(("#4", "blocked by #1"), plan.skipped)

    def test_ready_order_phase_critical_dependents(self):
        sn = snap(
            [
                issue(1, labels=["severity:high"], milestone=MS2),  # later phase, even if critical
                issue(2),  # current phase, other
                issue(3, parent=77),  # child of a configured critical parent
                issue(4, parent=100),  # planned (parent is the phase epic)
                issue(100, labels=["epic"], status=None, sub_issues=5),
                issue(5, labels=["follow-up"], parent=100),  # follow-up: not planned
                issue(6),  # unblocks 7 and (transitively) 8
                issue(7, blocked_by=[(6, "OPEN")]),
                issue(8, blocked_by=[(7, "OPEN")]),
            ]
        )
        cfg = s.deep_merge(CFG, {"critical_parents": [77], "later_phase_work": True})
        self.assertEqual(
            keys(plan_for(sn, cfg=cfg)), ["worker:3", "worker:4", "worker:6", "worker:2", "worker:5", "worker:1"]
        )

    def test_in_progress_issue_without_pr_or_agent_is_resumed(self):
        sn = snap(
            [issue(1, status="status:in-progress"), issue(2, status="status:in-progress")], [pr(10, 2, check="pending")]
        )
        plan = plan_for(sn)
        self.assertEqual(keys(plan), ["worker:1"])
        self.assertEqual(plan.jobs[0].tier, 4)

    def test_in_progress_issue_after_done_handoff_waits_for_the_planner(self):
        def worker(**extra):
            return {"worker:1": {"role": "issue-worker", "issue": 1, **extra}}

        for state in ("done", "pr-ready"):
            plan = plan_for(
                snap([issue(1, status="status:in-progress")]), {"sessions": worker(handoff={"state": state})}
            )
            self.assertEqual(keys(plan), [])
            self.assertTrue(any(t == "#1" and state in why for t, why in plan.skipped))
        # A worker that never handed back is restarted.
        self.assertEqual(
            keys(plan_for(snap([issue(1, status="status:in-progress")]), {"sessions": worker()})), ["worker:1"]
        )
        # The planner sets the issue back to todo: the worker is queued.
        plan = plan_for(snap([issue(1)]), {"sessions": worker(handoff={"state": "done"})})
        self.assertEqual(keys(plan), ["worker:1"])

    def test_continuations_and_wait_pr(self):
        sessions = {
            "worker:1": {"role": "issue-worker", "issue": 1, "handoff": {"state": "incomplete"}},
            "worker:2": {"role": "issue-worker", "issue": 2, "interrupted": "usage limit"},
            "worker:3": {"role": "issue-worker", "issue": 3, "handoff": {"state": "wait-pr", "pr": 77}},
            "worker:4": {"role": "issue-worker", "issue": 4, "handoff": {"state": "wait-pr", "pr": 10}},
        }
        sn = snap([issue(n, status="status:in-progress") for n in (1, 2, 3, 4)], [pr(10, 99, check="pending")])
        plan = plan_for(sn, {"sessions": sessions})
        self.assertEqual(keys(plan), ["worker:1", "worker:2", "worker:3"])
        self.assertIn("PR #77", plan.jobs[2].trigger)
        # Each continuation run gets its own time box.
        self.assertIn("time box starts now", plan.jobs[0].trigger)
        self.assertIn("time box starts now", plan.jobs[1].trigger)

    def test_question_answered_resumes_with_note(self):
        sessions = {"worker:1": {"role": "issue-worker", "issue": 1, "handoff": {"state": "question"}}}
        self.assertEqual(keys(plan_for(snap([issue(1, status="status:in-progress")]), {"sessions": sessions})), [])
        plan = plan_for(snap([issue(1)]), {"sessions": sessions})
        self.assertIn("answered or unblocked", plan.jobs[0].trigger)

    def test_answered_question_resumes_despite_draft_pr(self):
        sessions = {"worker:1": {"role": "issue-worker", "issue": 1, "handoff": {"state": "question"}}}
        sn = snap([issue(1)], [pr(10, 1, draft=True)])
        plan = plan_for(sn, {"sessions": sessions})
        self.assertEqual(keys(plan), ["worker:1"])
        self.assertEqual(plan.jobs[0].pr, 10)
        self.assertIn("answered or unblocked", plan.jobs[0].trigger)
        # Without a hand-back, a todo issue whose open PR is a draft resumes on it (sent back for more work).
        self.assertEqual(keys(plan_for(sn, {"sessions": {}})), ["worker:1"])

    def test_todo_issue_with_only_a_draft_pr_resumes_on_it(self):
        sessions = {"worker:1": {"role": "issue-worker", "issue": 1, "handoff": {"state": "pr-ready"}}}
        plan = plan_for(snap([issue(1)], [pr(10, 1, draft=True)]), {"sessions": sessions})
        self.assertEqual(keys(plan), ["worker:1"])
        self.assertEqual(plan.jobs[0].pr, 10)
        self.assertIn("sent back for more work", plan.jobs[0].trigger)
        # A ready (non-draft) PR still waits for review instead.
        self.assertEqual(keys(plan_for(snap([issue(1)], [pr(10, 1, check="pending")]), {"sessions": sessions})), [])

    def test_pr_whose_issue_is_closed_starts_no_worker_and_is_named_in_the_plan(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        for auto in (False, True):
            failed = pr(10, 1, check="failure", auto=auto)
            plan = plan_for(snap([issue(2, status="status:blocked")], [failed]), cfg=cfg)
            self.assertEqual(keys(plan), [])
            self.assertIn("PR #10: its issue #1 is closed", plan.notes)
            self.assertEqual([t for t, _ in plan.skipped], ["PR #10"])
            # With the issue open the same PR does get a worker.
            self.assertEqual(keys(plan_for(snap([issue(1)], [failed]), cfg=cfg)), ["worker:1"])

    def test_ci_failure_skips_a_worker_waiting_on_an_open_pr(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        for auto in (False, True):
            failed = pr(10, 1, check="failure", auto=auto)
            wait = lambda n: {
                "sessions": {"worker:1": {"role": "issue-worker", "issue": 1, "handoff": {"state": "wait-pr", "pr": n}}}
            }
            sn = snap([issue(1, status="status:in-review")], [failed, pr(80, 2, check="pending")])
            plan = plan_for(sn, wait(80), cfg=cfg)
            self.assertEqual(keys(plan), [])
            self.assertIn(("PR #10", "worker waiting on PR #80"), plan.skipped)
            # Once the awaited PR is gone, the worker is resumed.
            plan = plan_for(snap([issue(1, status="status:in-review")], [failed]), wait(80), cfg=cfg)
            self.assertEqual(keys(plan), ["worker:1"])

    def test_ci_failure_resumes_a_worker_waiting_on_its_own_pr(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        sessions = {"worker:1": {"role": "issue-worker", "issue": 1, "handoff": {"state": "wait-pr", "pr": 10}}}
        for auto in (False, True):
            sn = snap([issue(1, status="status:in-review")], [pr(10, 1, check="failure", auto=auto)])
            plan = plan_for(sn, {"sessions": sessions}, cfg=cfg)
            self.assertEqual(keys(plan), ["worker:1"])

    def test_failure_already_waited_on_is_not_relaunched_until_it_changes(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        run = lambda n: {"name": "stage: unit", "url": f"u{n}", "run": "r", "check_id": n, "conclusion": "FAILURE"}
        for auto in (False, True):
            first = pr(10, 1, check="failure", auto=auto, failed=[run(1)])
            seen = {"fp": s.ci_failure_fingerprint(first), "at": s.iso(NOW - dt.timedelta(seconds=60))}
            sessions = {
                "worker:1": {
                    "role": "issue-worker",
                    "issue": 1,
                    "wait_own": seen,
                    "handoff": {"state": "wait-pr", "pr": 10},
                }
            }
            issues = [issue(1, status="status:in-review")]
            # Same head and same failed run, over several polls: never started.
            for _ in range(3):
                plan = plan_for(snap(issues, [first]), {"sessions": sessions}, cfg=cfg)
                self.assertEqual(keys(plan), [])
            # A new check run, a new head, or the time limit: routed again.
            new_run = pr(10, 1, check="failure", auto=auto, failed=[run(2)])
            new_head = pr(10, 1, head="g" * 40, check="failure", auto=auto, failed=[run(1)])
            for changed in (new_run, new_head):
                self.assertEqual(keys(plan_for(snap(issues, [changed]), {"sessions": sessions}, cfg=cfg)), ["worker:1"])
            old = {
                "worker:1": dict(sessions["worker:1"], wait_own={**seen, "at": s.iso(NOW - dt.timedelta(seconds=1800))})
            }
            self.assertEqual(keys(plan_for(snap(issues, [first]), {"sessions": old}, cfg=cfg)), ["worker:1"])

    def test_wait_on_an_open_issue_number_holds_the_worker_while_its_pr_is_red(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        run = lambda n: {"name": "stage: unit", "url": f"u{n}", "run": "r", "check_id": n, "conclusion": "FAILURE"}
        first = pr(10, 1, check="failure", failed=[run(1)])
        seen = {"fp": s.ci_failure_fingerprint(first), "at": s.iso(NOW - dt.timedelta(seconds=60))}
        sessions = {
            "worker:1": {
                "role": "issue-worker",
                "issue": 1,
                "wait_own": seen,
                "handoff": {"state": "wait-pr", "pr": 80},
            }
        }
        issues = [issue(1, status="status:in-review"), issue(80, status="status:blocked")]
        for _ in range(3):
            self.assertEqual(keys(plan_for(snap(issues, [first]), {"sessions": sessions}, cfg=cfg)), [])
        # The failure changes, the time limit passes, or #80 closes: the worker is started again.
        new_run = pr(10, 1, check="failure", failed=[run(2)])
        self.assertEqual(keys(plan_for(snap(issues, [new_run]), {"sessions": sessions}, cfg=cfg)), ["worker:1"])
        old = {"worker:1": dict(sessions["worker:1"], wait_own={**seen, "at": s.iso(NOW - dt.timedelta(seconds=1800))})}
        self.assertEqual(keys(plan_for(snap(issues, [first]), {"sessions": old}, cfg=cfg)), ["worker:1"])
        self.assertEqual(keys(plan_for(snap(issues[:1], [first]), {"sessions": sessions}, cfg=cfg)), ["worker:1"])

    def test_blocked_or_question_hand_back_is_not_resumed_on_the_same_failure(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        run = lambda n: {"name": "stage: unit", "url": f"u{n}", "run": "r", "check_id": n, "conclusion": "FAILURE"}
        for auto in (False, True):
            for state in ("blocked", "question"):
                first = pr(10, 1, check="failure", auto=auto, failed=[run(1)])
                issues = [issue(1, status="status:in-review", comments=2)]
                stalled = s.stalled_state(first, issues[0])
                sessions = {
                    "worker:1": {"role": "issue-worker", "issue": 1, "stalled_on": stalled, "handoff": {"state": state}}
                }
                for _ in range(3):
                    self.assertEqual(keys(plan_for(snap(issues, [first]), {"sessions": sessions}, cfg=cfg)), [])
                # A new check run, a new head, a new status or a new comment routes the PR again.
                new_run = pr(10, 1, check="failure", auto=auto, failed=[run(2)])
                new_head = pr(10, 1, head="g" * 40, check="failure", auto=auto, failed=[run(1)])
                for changed in (new_run, new_head):
                    self.assertEqual(
                        keys(plan_for(snap(issues, [changed]), {"sessions": sessions}, cfg=cfg)), ["worker:1"]
                    )
                for other in (
                    issue(1, status="status:todo", comments=2),
                    issue(1, status="status:in-review", comments=3),
                ):
                    self.assertEqual(
                        keys(plan_for(snap([other], [first]), {"sessions": sessions}, cfg=cfg)), ["worker:1"]
                    )

    def test_pr_listing_undone_steps_is_not_armed_and_goes_to_the_planner(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        body = "Refs #1\n\n## Not done\n- the integration test\n\n## Changelog\nx"
        plan = plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1, body=body)]), cfg=cfg)
        self.assertEqual((plan.arms, plan.undone), ([], [10]))

    def test_green_ready_pr_is_armed_only_when_arm_auto_merge_is_on(self):
        snapshot = snap([issue(1, status="status:in-review")], [pr(10, 1, body="## Not done\nNothing\n")])
        self.assertFalse(CFG["arm_auto_merge"])
        self.assertEqual(plan_for(snapshot, cfg=CFG).arms, [])
        on = s.deep_merge(CFG, {"arm_auto_merge": True})
        self.assertEqual(plan_for(snapshot, cfg=on).arms, [(10, "h" * 40)])

    def test_pr_with_nothing_not_done_or_no_section_is_armed(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        for body in ("## Not done\nNothing\n", "## Not done\n\nNothing.\n\n## Changelog\nx", "## Summary\nx", ""):
            plan = plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1, body=body)]), cfg=cfg)
            self.assertEqual((plan.arms, plan.undone), ([(10, "h" * 40)], []), body)

    def test_nothing_followed_by_a_note_is_armed_but_nothing_in_code_is_held(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        armed = (
            "## Not done\nNothing. Director baselines are not re-run, by the planner's decision on the issue.\n",
            "## Not done\nNothing\n\nThe builder Makefile has no IMAGE_REVISION.\n\n## Changelog\nx",
            "## Not done\nNothing (behaviour cloning is out of scope).\n",
            "## Not done\nNothing; the operator measured the rates.\n",
        )
        held = (
            "## Not done\nNothing in code. The operator must confirm live behaviour.\n",
            "## Not done\n- Nothing is wired up yet\n",
            "## Not done\nNone of the tests run.\n",
        )
        for body, want_armed in [(b, True) for b in armed] + [(b, False) for b in held]:
            plan = plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1, body=body)]), cfg=cfg)
            expect = ([(10, "h" * 40)], []) if want_armed else ([], [10])
            self.assertEqual((plan.arms, plan.undone), expect, body)

    def test_operator_step_pr_is_armed_only_when_it_closes_no_issue(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        tail = "\n\n## Not done\nNothing\n\n## After merge (operator)\nRun the aim check.\n\n## Changelog\nx"
        for body, closing, want_armed in (
            ("Refs #1" + tail, [], True),
            ("Fixes #1" + tail, [1], False),
            ("Closes #1" + tail, [1], False),
            ("Refs #1" + tail, [1], False),
            ("Refs #1; the later stage (`Fixes #1`) comes in another PR" + tail, [], True),
        ):
            p = pr(10, 1, body=body)
            p.closing = closing
            plan = plan_for(snap([issue(1, status="status:in-review")], [p]), cfg=cfg)
            self.assertEqual(bool(plan.arms), want_armed, (body, closing))
            self.assertEqual(keys(plan), [] if want_armed else ["worker:1"], (body, closing))

    def test_pr_ready_exit_on_an_unchanged_pr_is_not_relaunched(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        body = "Refs #1\n\n## Not done\nNothing\n\n## After merge (operator)\nRun it.\n"

        def planned(head_body, state_extra):
            p = pr(10, 1, body=head_body)
            p.closing = [1]
            st = {"sessions": {"worker:1": {"handoff": {"state": "pr-ready", "pr": None}, **state_extra}}}
            return plan_for(snap([issue(1, status="status:in-review")], [p]), st, cfg=cfg), p

        _, p = planned(body, {})
        reason = "PR would close an issue that needs an operator check"
        seen = {"pr_ready": s.pr_fingerprint(p, reason)}
        plan, _ = planned(body, {})
        self.assertEqual(keys(plan), ["worker:1"])
        plan, _ = planned(body, seen)
        self.assertEqual(keys(plan), [])
        self.assertTrue(any("pr-ready" in why for _, why in plan.skipped))
        plan, _ = planned(body + "more\n", seen)  # the body changed
        self.assertEqual(keys(plan), ["worker:1"])

    def test_merge_fixer_push_is_armed_only_after_every_check_passes(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        iss = [issue(1, status="status:in-review")]
        # The conflict job tells the merge-fixer to disarm and not to arm.
        plan = plan_for(snap(iss, [pr(10, 1, mergeable="CONFLICTING", auto=True)]), cfg=cfg)
        trigger = plan.jobs[0].trigger
        self.assertNotIn("arm auto-merge on", trigger)
        self.assertIn("never arm it", trigger)
        # After the push the PR is unarmed: not armed while checks run, armed once they pass.
        for check in ("pending", "failure"):
            self.assertEqual(plan_for(snap(iss, [pr(10, 1, check=check)]), cfg=cfg).arms, [])
        self.assertEqual(plan_for(snap(iss, [pr(10, 1, check="success")]), cfg=cfg).arms, [(10, "h" * 40)])

    def test_reviews_off_routes_prs_without_a_reviewer(self):
        cfg = s.deep_merge(CFG, {"reviews": False, "arm_auto_merge": True})
        # A finished PR with green CI is armed by the scheduler, with no reviewer job.
        plan = plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1)]), cfg=cfg)
        self.assertEqual(keys(plan), [])
        self.assertEqual(plan.arms, [(10, "h" * 40)])
        # ...but not while its worker is still running on it.
        running = {"running": {"x": {"key": "worker:1"}}}
        self.assertEqual(plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1)]), running, cfg=cfg).arms, [])
        # A conflict goes to the cheap merge-fixer, armed or not.
        for auto in (False, True):
            plan = plan_for(
                snap([issue(1, status="status:in-review")], [pr(10, 1, mergeable="CONFLICTING", auto=auto)]), cfg=cfg
            )
            self.assertEqual([(j.key, j.role) for j in plan.jobs], [("fixer:pr-10", "merge-fixer")])
        # A CI failure on an unarmed PR goes to its worker.
        plan = plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1, check="failure")]), cfg=cfg)
        self.assertEqual([(j.key, j.role) for j in plan.jobs], [("worker:1", "issue-worker")])
        # A request for changes given before reviews were turned off still goes to the worker, unarmed.
        changed = pr(10, 1, reviews=[review("changes", "h" * 40)])
        plan = plan_for(snap([issue(1, status="status:in-review")], [changed]), cfg=cfg)
        self.assertEqual(([(j.key, j.role) for j in plan.jobs], plan.arms), ([("worker:1", "issue-worker")], []))
        # A rejected head is never armed.
        rejected = pr(10, 1, reviews=[review("reject", "h" * 40)])
        self.assertEqual(plan_for(snap([issue(1, status="status:in-review")], [rejected]), cfg=cfg).arms, [])
        # With reviews on, the same green PR gets a reviewer and is not armed.
        plan = plan_for(snap([issue(1, status="status:in-review")], [pr(10, 1)]), cfg=REVIEWED)
        self.assertEqual(keys(plan), ["reviewer:pr-10"])
        self.assertEqual(plan.arms, [])

    def test_renovate_prs_are_routed_only_when_enabled(self):
        bot = dict(author="app/infra-mk3-renovate-operator", branch="renovate/go-modules")
        # Off: Renovate PRs are ignored entirely.
        off = s.deep_merge(CFG, {"renovate_prs": False})
        plan = plan_for(snap([], [pr(20, None, check="failure", **bot)]), cfg=off)
        self.assertEqual((keys(plan), plan.arms), ([], []))
        cfg = s.deep_merge(CFG, {"renovate_prs": True, "arm_auto_merge": True})
        # Green: armed by the scheduler.
        self.assertEqual(plan_for(snap([], [pr(20, None, **bot)]), cfg=cfg).arms, [(20, "h" * 40)])
        # CI failure: a worker on the PR, with no issue.
        plan = plan_for(snap([], [pr(20, None, check="failure", **bot)]), cfg=cfg)
        self.assertEqual([(j.key, j.role, j.issue) for j in plan.jobs], [("worker:pr-20", "issue-worker", None)])
        # Conflict: the merge-fixer.
        plan = plan_for(snap([], [pr(20, None, mergeable="CONFLICTING", **bot)]), cfg=cfg)
        self.assertEqual(keys(plan), ["fixer:pr-20"])
        # Held, drafted, or armed and still running CI: left alone.
        self.assertEqual(
            keys(plan_for(snap([], [pr(20, None, check="failure", **bot)]), holds={"pr:20": "x"}, cfg=cfg)), []
        )
        self.assertEqual(keys(plan_for(snap([], [pr(20, None, check="failure", draft=True, **bot)]), cfg=cfg)), [])
        self.assertEqual(plan_for(snap([], [pr(20, None, auto=True, check="pending", **bot)]), cfg=cfg).arms, [])
        # A renovate/ branch from anyone else is never touched.
        other = pr(21, None, check="failure", author="someone", branch="renovate/x")
        self.assertEqual(keys(plan_for(snap([], [other]), cfg=cfg)), [])

    def test_a_running_special_job_is_not_launched_again(self):
        job = s.Job("special:audit", "security-auditor", 4, (0,), "r", "t", None, None, (), ())
        plan = s.Plan([job], [], [], [], [])
        state = {"running": {"20261030T0000Z-special-audit": {"key": "special:audit", "claims": []}}}
        chosen, queue = s.select_jobs(plan, state, CFG, 3, {}, NOW)
        self.assertEqual(chosen, [])
        self.assertEqual(queue[0][1], "running")

    def test_later_phase_work_off_starts_only_current_phase(self):
        cfg = s.deep_merge(CFG, {"later_phase_work": False})
        sessions = {"worker:4": {"role": "issue-worker", "issue": 4, "handoff": {"state": "question"}}}
        sn = snap(
            [
                issue(1),
                issue(2, milestone=MS2),
                issue(3, milestone=MS2, status="status:in-progress"),
                issue(4, milestone=MS2),
            ]
        )
        plan = plan_for(sn, {"sessions": sessions}, cfg=cfg)
        # Started later-phase work continues; a new later-phase issue does not start.
        self.assertEqual(sorted(keys(plan)), ["worker:1", "worker:3", "worker:4"])
        self.assertIn(("#2", "outside the current phase (later_phase_work off)"), plan.skipped)
        # On, a later-phase issue is filler work.
        self.assertIn(
            "worker:2", keys(plan_for(sn, {"sessions": sessions}, cfg=s.deep_merge(CFG, {"later_phase_work": True})))
        )

    def test_time_box_note_gives_an_absolute_deadline(self):
        now = dt.datetime(2026, 10, 21, 18, 0, tzinfo=dt.timezone.utc)
        job = s.Job("worker:2", "issue-worker", 5, (0,), "r", "t", 2, None, ("issue:2",), ())
        self.assertIn("ends at 18:45 UTC", s.time_box_note(job, now))
        self.assertIn("ends at 19:30 UTC", s.time_box_note(job, now, "design(policy): interaction table"))
        self.assertIn("ends at 19:30 UTC", s.time_box_note(job, now, "design: phase 2"))
        self.assertIn("ends at 18:45 UTC", s.time_box_note(job, now, "fix(policy): design gap in rule order"))
        self.assertIn("ends at 18:45 UTC", s.time_box_note(job, now, "feat(ui): designer page"))

    def test_special_jobs_and_release_lock(self):
        specials = {
            "hunt-1": {"role": "bug-hunter", "brief": "policy under concurrent rule changes", "priority": 0},
            "rel": {"role": "release-manager", "brief": "release 0.2.0", "priority": 1},
        }
        sessions = {
            "worker:2": {
                "role": "issue-worker",
                "issue": 2,
                "handoff": {"state": "incomplete"},
                "last_trigger": "Implement issue #2",
            }
        }
        plan = plan_for(
            snap([issue(1), issue(2, status="status:in-progress")]), {"specials": specials, "sessions": sessions}
        )
        self.assertEqual(keys(plan), ["worker:2", "special:hunt-1", "special:rel", "worker:1"])
        self.assertIn("Its trigger was: Implement issue #2", plan.jobs[0].trigger)
        self.assertEqual(plan.jobs[2].locks, ("release",))

    def test_review_rounds_give_up_and_planner_override(self):
        reviews = [review("changes", c * 40) for c in "abc"]
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, head="c" * 40, reviews=reviews)])
        plan = plan_for(sn)
        self.assertEqual(keys(plan), [])
        self.assertEqual([g[0] for g in plan.gave_up], ["worker:2"])
        record = {"kind": "rounds", "issue": 2, "pr": 10, "head": "c" * 40, "why": "x", "rounds": 3}
        blocked = snap([issue(2, status="status:blocked")], [pr(10, 2, head="c" * 40, reviews=reviews)])
        plan = plan_for(blocked, {"gave_up": {"worker:2": record}})
        self.assertEqual((keys(plan), plan.gave_up), ([], []))
        # The planner lifted status:blocked: the worker runs again.
        plan = plan_for(sn, {"gave_up": {"worker:2": record}})
        self.assertEqual((keys(plan), plan.cleared), (["worker:2"], ["worker:2"]))
        # ...and the acknowledged rounds no longer count.
        self.assertEqual(keys(plan_for(sn, {"rounds_ack": {"worker:2": 3}})), ["worker:2"])

    def test_light_review_hint(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, files=["docs/a.md", "tests/model/test_nav.py"])])
        self.assertIn("light review", plan_for(sn, cfg=REVIEWED).jobs[0].trigger)
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, files=["docs/a.md", "src/mapgen/x.py"])])
        self.assertNotIn("light review", plan_for(sn, cfg=REVIEWED).jobs[0].trigger)

    def test_pr_issue_mapping(self):
        self.assertEqual(s.pr_issue(pr(1, 611, branch="feat/policy-569")), 611)
        p = pr(1, None, branch="feat/policy-569")
        p.closing = [611, 569, 628]
        self.assertEqual(s.pr_issue(p), 569)
        p.closing = []
        self.assertEqual(s.pr_issue(p), 569)
        self.assertIsNone(s.pr_issue(pr(1, None, branch="docs/readme")))


# A title lock, as .pm/scheduler.json can configure one.
LOCKED = s.deep_merge(CFG, {"locks": {"migrations": {"title_regex": r"^feat\(db\):"}}})
LOCKED_REVIEWED = s.deep_merge(LOCKED, {"reviews": True})


class PlannerRaceTest(unittest.TestCase):
    RUNNING = {
        "running": {
            "p": {
                "key": "planner",
                "planner_reasons": [
                    "/pm instruction https://github.com/o/r/issues/5#issuecomment-1: make it a tracker"
                ],
            }
        }
    }

    def test_worker_waits_for_planner_that_names_its_issue(self):
        plan = plan_for(snap([issue(5), issue(6)]), self.RUNNING)
        self.assertEqual(keys(plan), ["worker:6"])
        self.assertTrue(any(t == "worker:5" and "planner" in why for t, why in plan.skipped))

    def test_worker_launches_after_planner_exits(self):
        self.assertEqual(keys(plan_for(snap([issue(5)]))), ["worker:5"])

    def test_tracker_is_skipped_after_planner_exits(self):
        self.assertEqual(keys(plan_for(snap([issue(5, sub_issues=4)]))), [])

    def test_hash_reference_in_reason_names_issue(self):
        state = {"running": {"p": {"key": "planner", "planner_reasons": ["triage #5: feat(x): issue 5"]}}}
        self.assertEqual(keys(plan_for(snap([issue(5)]), state)), [])

    def test_issue_number_is_matched_whole(self):
        state = {"running": {"p": {"key": "planner", "planner_reasons": ["triage #55: t"]}}}
        self.assertEqual(keys(plan_for(snap([issue(5)]), state)), ["worker:5"])


class MasterRedTest(unittest.TestCase):
    def continuing(self, ns, streak=0):
        return {
            f"worker:{n}": {
                "role": "issue-worker",
                "issue": n,
                "handoff": {"state": "incomplete"},
                "incomplete_streak": streak,
            }
            for n in ns
        }

    def test_master_red_issue_outranks_continuations(self):
        issues = [issue(n, status="status:in-progress") for n in (1, 2)]
        issues.append(issue(9, labels=("master-red",), milestone=None))
        plan = plan_for(snap(issues), {"sessions": self.continuing((1, 2))})
        self.assertEqual(keys(plan), ["worker:9", "worker:1", "worker:2"])
        # Even a critical current-phase continuation sorts after it.
        self.assertLess(plan.jobs[0].sort, plan.jobs[1].sort)
        self.assertEqual(plan.jobs[0].sort[0], -1)
        self.assertEqual(plan.jobs[0].tier, 4)

    def test_master_red_is_not_held_back_by_the_new_work_cap(self):
        sn = snap([issue(9, labels=("master-red",))])
        plan = plan_for(sn)
        running = {str(i): {"key": f"x{i}", "tier": 5} for i in range(4)}
        chosen, _ = s.select_jobs(plan, {"running": running}, CFG, 1, {}, NOW)
        self.assertEqual([j.key for j in chosen], ["worker:9"])

    def test_continuation_cap_leaves_a_slot_for_fresh_work(self):
        issues = [issue(n, status="status:in-progress") for n in (1, 2, 3, 4)] + [issue(5)]
        plan = plan_for(snap(issues), {"sessions": self.continuing((1, 2, 3, 4))})
        chosen, queue = s.select_jobs(plan, {"running": {}}, CFG, 4, {}, NOW)
        self.assertEqual([j.key for j in chosen], ["worker:1", "worker:2", "worker:3", "worker:5"])
        self.assertEqual(dict((j.key, st) for j, st in queue)["worker:4"], "continuation cap (3 slots)")

    def test_running_continuations_count_against_the_cap(self):
        issues = [issue(n, status="status:in-progress") for n in (1, 2)]
        plan = plan_for(snap(issues), {"sessions": self.continuing((1, 2))})
        running = {str(i): {"key": f"x{i}", "continuation": True} for i in range(3)}
        chosen, _ = s.select_jobs(plan, {"running": running}, CFG, 2, {}, NOW)
        self.assertEqual(chosen, [])

    def test_third_run_after_two_incomplete_hand_backs_waits_for_the_planner(self):
        issues = [issue(1, status="status:in-progress"), issue(2, status="status:in-progress")]
        sessions = self.continuing((1,), streak=2) | self.continuing((2,), streak=1)
        plan = plan_for(snap(issues), {"sessions": sessions})
        self.assertEqual(keys(plan), ["worker:2"])
        self.assertTrue(any(k == "worker:1" and "planner" in why for k, why in plan.skipped))


class LaneTest(unittest.TestCase):
    LANE = "lane:l0"
    CFG2 = s.deep_merge(CFG, {"lane_max_slots": 2})

    def lane_issue(self, n, files="files:a", **kw):
        return issue(n, labels=(self.LANE,) + ((files,) if files else ()), **kw)

    def select(self, issues, free=4, cfg=None, state=None, prs=()):
        cfg = cfg or self.CFG2
        plan = plan_for(snap(issues, prs), state, cfg=cfg)
        chosen, queue = s.select_jobs(plan, state or {"running": {}}, cfg, free, {}, NOW)
        return plan, [j.key for j in chosen], dict((j.key, st) for j, st in queue)

    def test_lane_jobs_sort_after_every_other_job_whatever_their_severity(self):
        issues = [issue(1, labels=(self.LANE, "files:a", "severity:critical")), issue(2, milestone=MS2), issue(3)]
        plan = plan_for(snap(issues), cfg=self.CFG2)
        self.assertEqual(keys(plan), ["worker:3", "worker:1"])

    def test_lane_merge_fixer_sorts_after_other_jobs(self):
        sn = snap([self.lane_issue(1, status="status:in-review"), issue(2, status="status:in-review")],
                  [pr(11, 1, mergeable="CONFLICTING"), pr(12, 2, mergeable="CONFLICTING")])
        plan = plan_for(sn, cfg=self.CFG2)
        fixers = [j for j in plan.jobs if j.role == "merge-fixer"]
        self.assertEqual([j.pr for j in fixers], [12, 11])
        self.assertEqual([j.lane for j in fixers], [False, True])

    def test_lane_jobs_launch_only_after_the_other_job_is_placed_and_up_to_the_cap(self):
        issues = [issue(1, labels=("files:z",)), self.lane_issue(2, "files:a"), self.lane_issue(3, "files:b"),
                  self.lane_issue(4, "files:c")]
        _, chosen, status = self.select(issues[:3])
        self.assertEqual(chosen, ["worker:1"])
        self.assertEqual(status["worker:2"], "waiting for simulator work")
        # The non-lane job is already running: both lane jobs may launch, a third waits on the cap.
        state = {"running": {"x": {"key": "worker:1", "claims": [], "locks": [], "tier": 5}}}
        _, chosen, status = self.select(issues, state=state)
        self.assertEqual(chosen, ["worker:2", "worker:3"])
        self.assertEqual(status["worker:4"], "lane cap (2 slots)")

    def test_non_lane_ready_job_without_a_free_slot_holds_lane_jobs_back(self):
        issues = [issue(1), issue(2), self.lane_issue(3)]
        _, chosen, status = self.select(issues, free=1)
        self.assertEqual(chosen, ["worker:1"])
        self.assertEqual(status["worker:3"], "waiting for simulator work")

    def test_lane_cap_defaults_to_no_lane_jobs(self):
        _, chosen, status = self.select([self.lane_issue(1)], cfg=CFG)
        self.assertEqual(chosen, [])
        self.assertEqual(status["worker:1"], "lane cap (0 slots)")

    def test_running_lane_jobs_count_against_the_cap(self):
        state = {"running": {"x": {"key": "worker:9", "claims": [], "locks": [], "tier": 5, "lane": True}}}
        cfg = s.deep_merge(CFG, {"lane_max_slots": 1})
        _, chosen, status = self.select([self.lane_issue(1)], cfg=cfg, state=state)
        self.assertEqual(chosen, [])
        self.assertEqual(status["worker:1"], "lane cap (1 slots)")

    def test_lane_job_leaves_the_planners_slot_when_it_is_not_reserved(self):
        cfg = s.deep_merge(self.CFG2, {"planner": {"reserved_slot": False}})
        issues = [self.lane_issue(1), self.lane_issue(2, "files:b")]
        _, chosen, status = self.select(issues, free=1, cfg=cfg)
        self.assertEqual(chosen, [])
        self.assertEqual(status["worker:1"], "no free slot outside the planner's")
        _, chosen, _ = self.select(issues, free=2, cfg=cfg)
        self.assertEqual(chosen, ["worker:1"])

    def test_lane_job_waits_for_files_held_by_an_open_simulator_issue(self):
        # Issue 5 is not running (blocked by an open issue); it still owns files:a. 6 is parked, 7 is in a later phase.
        issues = [self.lane_issue(1, "files:a"), self.lane_issue(2, "files:b"), self.lane_issue(3, "files:c"),
                  issue(5, labels=("files:a",), blocked_by=((99, "OPEN"),)),
                  issue(6, labels=("files:b", "parked"), blocked_by=((99, "OPEN"),)), issue(7, labels=("files:c",), milestone=MS2)]
        _, chosen, status = self.select(issues)
        self.assertEqual(status["worker:1"], "file a reserved for simulator issue #5")
        self.assertEqual(chosen, ["worker:2", "worker:3"])

    def test_blocked_needs_human_and_epic_simulator_issues_still_hold_their_files(self):
        issues = [self.lane_issue(1, "files:a"), self.lane_issue(2, "files:b"), self.lane_issue(3, "files:c"),
                  issue(5, labels=("files:a",), status="status:blocked"),
                  issue(6, labels=("files:b", "needs-human")), issue(7, labels=("files:c", "epic"))]
        _, chosen, status = self.select(issues)
        self.assertEqual(status["worker:1"], "file a reserved for simulator issue #5")
        self.assertEqual(status["worker:2"], "file b reserved for simulator issue #6")
        self.assertEqual(status["worker:3"], "file c reserved for simulator issue #7")
        self.assertEqual(chosen, [])

    def test_lane_issue_without_a_files_label_is_not_launched(self):
        _, chosen, status = self.select([self.lane_issue(1, files=None)])
        self.assertEqual(chosen, [])
        self.assertEqual(status["worker:1"], "lane issue has no files: label")

    def test_lane_issue_does_not_reserve_files_against_other_lane_issues(self):
        _, chosen, _ = self.select([self.lane_issue(1, "files:a"), self.lane_issue(2, "files:a")])
        self.assertEqual(chosen, ["worker:1"])


class SelectTest(unittest.TestCase):
    def test_no_title_locks_by_default(self):
        self.assertEqual(set(CFG["locks"]), {"release"})

    def test_locks_one_holder(self):
        step = r"feat(db): migration {}"
        sn = snap([issue(1, step.format(5)), issue(2, step.format(6)), issue(3)])
        plan = plan_for(sn, cfg=LOCKED)
        chosen, queue = s.select_jobs(plan, {"running": {}}, LOCKED, 5, {}, NOW)
        self.assertEqual([j.key for j in chosen], ["worker:1", "worker:3"])
        self.assertEqual(dict((j.key, st) for j, st in queue)["worker:2"], "lock migrations held by #1")

    def test_in_review_issue_without_open_pr_holds_no_lock(self):
        sn = snap([issue(1, "feat(db): migration 5", status="status:in-review")])
        self.assertEqual(s.in_flight_locks(sn, {"running": {}}, LOCKED), {})

    def test_in_review_issue_with_only_a_refs_pr_holds_its_lock(self):
        refs = pr(10, 1)
        refs.closing = []
        refs.body = "Refs #1\n"
        sn = snap([issue(1, "feat(db): migration 5", status="status:in-review")], [refs])
        self.assertEqual(s.in_flight_locks(sn, {"running": {}}, LOCKED), {"migrations": "#1"})

    def test_lock_held_by_in_flight_issue(self):
        step = "feat(db): migration {}"
        sn = snap(
            [issue(1, step.format(5), status="status:in-review"), issue(2, step.format(6))],
            [pr(10, 1, check="success")],
        )
        locks = s.in_flight_locks(sn, {"running": {}}, LOCKED)
        self.assertEqual(locks, {"migrations": "#1"})
        chosen, _ = s.select_jobs(plan_for(sn, cfg=LOCKED_REVIEWED), {"running": {}}, LOCKED_REVIEWED, 5, locks, NOW)
        # The holder's own PR is reviewed; the next locked step waits.
        self.assertEqual([j.key for j in chosen], ["reviewer:pr-10"])

    def test_issues_with_the_same_files_label_never_run_together(self):
        sn = snap(
            [
                issue(1, labels=["files:level2env"]),
                issue(2, labels=["files:level2env"]),
                issue(3, labels=["files:trainer"]),
                issue(4),
            ]
        )
        plan = plan_for(sn)
        chosen, queue = s.select_jobs(plan, {"running": {}}, CFG, 5, {}, NOW)
        self.assertEqual([j.key for j in chosen], ["worker:1", "worker:3", "worker:4"])
        self.assertEqual(dict((j.key, st) for j, st in queue)["worker:2"], "lock files:level2env held by #1")

    def files_queue(self, issues, locks, free=5):
        chosen, queue = s.select_jobs(plan_for(snap(issues)), {"running": {}}, CFG, free, locks, NOW)
        return [j.key for j in chosen], dict((j.key, st) for j, st in queue)

    def test_critical_issue_comes_before_a_high_one_that_unblocks_more(self):
        sn = snap(
            [
                issue(1, labels=["severity:high"]),
                issue(2, labels=["severity:critical"]),
                issue(3, blocked_by=[(1, "OPEN")]),
                issue(4),
            ]
        )
        self.assertEqual(keys(plan_for(sn)), ["worker:2", "worker:1", "worker:4"])

    def test_locks_of_a_waiting_critical_issue_are_reserved(self):
        issues = [
            issue(1, labels=["severity:critical", "files:a", "files:b"]),
            issue(2, labels=["severity:high", "files:b"]),
            issue(3, labels=["files:c"]),
        ]
        chosen, status = self.files_queue(issues, {"files:a": "#9"})
        self.assertEqual(chosen, ["worker:3"])
        self.assertEqual(status["worker:1"], "lock files:a held by #9")
        self.assertEqual(status["worker:2"], "lock files:b reserved for worker:1")
        # The lock came free: the critical issue starts and holds both.
        chosen, status = self.files_queue(issues, {})
        self.assertEqual(chosen, ["worker:1", "worker:3"])
        self.assertEqual(status["worker:2"], "lock files:b held by #1")

    def test_a_waiting_high_issue_reserves_nothing(self):
        issues = [issue(1, labels=["severity:high", "files:a", "files:b"]), issue(2, labels=["files:b"])]
        self.assertEqual(self.files_queue(issues, {"files:a": "#9"})[0], ["worker:2"])

    def test_two_critical_issues_do_not_reserve_each_others_locks_for_ever(self):
        issues = [
            issue(1, labels=["severity:critical", "files:a", "files:b"]),
            issue(2, labels=["severity:critical", "files:b", "files:c"]),
        ]
        self.assertEqual(self.files_queue(issues, {"files:a": "#9"})[0], [])
        self.assertEqual(self.files_queue(issues, {})[0], ["worker:1"])
        self.assertEqual(self.files_queue(issues[1:], {})[0], ["worker:2"])

    def test_a_critical_issue_that_waits_for_a_reservation_reserves_its_locks_too(self):
        issues = [
            issue(1, labels=["severity:critical", "files:a", "files:b"]),
            issue(2, labels=["severity:critical", "files:b", "files:c"]),
            issue(3, labels=["files:c"]),
        ]
        chosen, status = self.files_queue(issues, {"files:a": "#9"})
        self.assertEqual(chosen, [])
        self.assertEqual(status["worker:2"], "lock files:b reserved for worker:1")
        self.assertEqual(status["worker:3"], "lock files:c reserved for worker:2")

    def test_a_job_that_the_lock_holder_waits_for_ignores_the_reservation(self):
        def queue(blocked_by):
            return self.files_queue(
                [
                    issue(1, labels=["severity:critical", "files:a", "files:b"]),
                    issue(2, labels=["files:b"]),
                    issue(9, status="status:blocked", labels=["files:a"], blocked_by=blocked_by),
                ],
                {"files:a": "#9"},
            )[0]

        self.assertEqual(queue([]), [])
        self.assertEqual(queue([(2, "OPEN")]), ["worker:2"])

    def test_a_waiting_critical_lane_issue_reserves_nothing(self):
        issues = [
            issue(1, labels=["lane:l0", "severity:critical", "files:a", "files:b"]),
            issue(2, labels=["lane:l0", "files:b"]),
        ]
        cfg = s.deep_merge(CFG, {"lane_max_slots": 2})
        chosen, _ = s.select_jobs(plan_for(snap(issues), cfg=cfg), {"running": {}}, cfg, 5, {"files:a": "#9"}, NOW)
        self.assertEqual([j.key for j in chosen], ["worker:2"])

    def test_the_reason_does_not_call_planned_work_high(self):
        sn = snap([issue(100, labels=["epic"], status=None, sub_issues=1), issue(4, parent=100)])
        self.assertIn("planned or high", plan_for(sn).jobs[0].reason)

    def test_the_holder_of_a_lock_keeps_it_when_a_critical_issue_waits(self):
        issues = [issue(1, labels=["severity:critical", "files:a"]), issue(2, labels=["files:a"])]
        self.assertEqual(self.files_queue(issues, {"files:a": "#2"})[0], ["worker:2"])

    def test_files_label_lock_is_held_by_an_in_progress_issue(self):
        sn = snap([issue(1, status="status:in-progress", labels=["files:trainer"]), issue(2, labels=["files:trainer"])])
        locks = s.in_flight_locks(sn, {"running": {}}, CFG)
        self.assertEqual(locks, {"files:trainer": "#1"})
        chosen, _ = s.select_jobs(plan_for(sn), {"running": {}}, CFG, 5, locks, NOW)
        self.assertNotIn("worker:2", [j.key for j in chosen])

    def test_blocked_or_needs_human_issue_with_a_pr_does_not_hold_its_files_lock(self):
        for parked in (dict(status="status:blocked"), dict(status="status:in-review")):
            extra = ["needs-human"] if parked["status"] == "status:in-review" else []
            sn = snap(
                [issue(1, labels=["files:trainer", *extra], **parked), issue(2, labels=["files:trainer"])],
                [pr(10, 1, check="failure")],
            )
            self.assertEqual(s.in_flight_locks(sn, {"running": {}}, CFG), {})

    def test_new_work_cap_keeps_slots_for_reviews(self):
        sn = snap([issue(n) for n in range(1, 6)], [])
        state = {
            "running": {
                "a": {"key": "worker:9", "claims": [], "locks": [], "tier": 5},
                "b": {"key": "reviewer:pr-8", "claims": [], "locks": [], "tier": 2},
            }
        }
        capped = s.deep_merge(CFG, {"max_new_work_slots": 3})
        chosen, queue = s.select_jobs(plan_for(sn, cfg=capped), state, capped, 3, {}, NOW)
        status = dict((j.key, st) for j, st in queue)
        # One new-work job is running, so only two more fit under the cap of 3.
        self.assertEqual([j.key for j in chosen], ["worker:1", "worker:2"])
        self.assertEqual(status["worker:3"], "new-work cap (3 slots)")

    def test_sent_back_draft_goes_ahead_of_new_work_and_outside_the_cap(self):
        # Issue 9 has a draft PR sent back for more work; issues 1-3 are new work. The cap of 1 is already used.
        sn = snap([issue(n) for n in (1, 2, 3, 9)], [pr(19, 9, draft=True)])
        sessions = {"worker:9": {"role": "issue-worker", "issue": 9, "handoff": {"state": "pr-ready"}}}
        state = {"sessions": sessions, "running": {"a": {"key": "worker:7", "claims": [], "locks": [], "tier": 5}}}
        capped = s.deep_merge(CFG, {"max_new_work_slots": 1})
        plan = plan_for(sn, state, cfg=capped)
        self.assertEqual(keys(plan)[0], "worker:9")
        self.assertEqual(plan.jobs[0].tier, 4)
        self.assertIn("sent back", plan.jobs[0].reason)
        chosen, queue = s.select_jobs(plan, state, capped, 2, {}, NOW)
        status = dict((j.key, st) for j, st in queue)
        # The rework runs although new work is at its cap; new issues wait.
        self.assertEqual([j.key for j in chosen], ["worker:9"])
        self.assertEqual(status["worker:1"], "new-work cap (1 slots)")

    def test_a_draft_answered_after_a_question_handoff_is_a_rework(self):
        # The worker handed back a question on its draft; the issue is todo again. The draft is still a rework
        # of a PR already written, so it goes ahead of new work and outside the new-work cap.
        sn = snap([issue(n) for n in (1, 9)], [pr(19, 9, draft=True)])
        sessions = {"worker:9": {"role": "issue-worker", "issue": 9, "handoff": {"state": "question"}}}
        state = {"sessions": sessions, "running": {"a": {"key": "worker:7", "claims": [], "locks": [], "tier": 5}}}
        capped = s.deep_merge(CFG, {"max_new_work_slots": 1})
        plan = plan_for(sn, state, cfg=capped)
        self.assertEqual(keys(plan)[0], "worker:9")
        self.assertEqual(plan.jobs[0].tier, 4)
        self.assertIn("sent back", plan.jobs[0].reason)
        self.assertIn("handed back `question`", plan.jobs[0].trigger)
        chosen, _ = s.select_jobs(plan, state, capped, 2, {}, NOW)
        self.assertEqual([j.key for j in chosen], ["worker:9"])

    def test_second_send_back_on_an_unchanged_draft_still_runs(self):
        # The worker handed back pr-ready on this exact head, body and reason; the review then sent it back by
        # comment only, so the fingerprint is unchanged. The rework must still run.
        draft = pr(19, 9, draft=True)
        fp = s.pr_fingerprint(draft, "sent back: rework of PR #19")
        sessions = {"worker:9": {"role": "issue-worker", "issue": 9, "handoff": {"state": "pr-ready"}, "pr_ready": fp}}
        plan = plan_for(snap([issue(9)], [draft]), {"sessions": sessions})
        self.assertEqual(keys(plan), ["worker:9"])
        self.assertIn("sent back", plan.jobs[0].reason)

    def test_titles_outside_the_lock_regex_do_not_take_it(self):
        # Only matching titles serialize; bug fixes run alongside them and rebase.
        sn = snap([issue(1, "fix(db): a", status="status:in-progress"), issue(2, "feat(db): migration 7")], [])
        self.assertEqual(s.in_flight_locks(sn, {"running": {}}, LOCKED), {})

    def test_claims_backoff_and_free_slots(self):
        sn = snap([issue(1), issue(2), issue(3), issue(4, status="status:in-review")], [pr(10, 4)])
        state = {
            "running": {"j": {"key": "worker:9", "claims": ["issue:4", "pr:10"], "locks": []}},
            "failures": {"worker:2": {"count": 1, "next_allowed": s.iso(NOW + dt.timedelta(minutes=5))}},
        }
        chosen, queue = s.select_jobs(plan_for(sn, cfg=REVIEWED), state, REVIEWED, 1, {}, NOW)
        status = dict((j.key, st) for j, st in queue)
        self.assertEqual([j.key for j in chosen], ["worker:1"])
        self.assertEqual(status["reviewer:pr-10"], "claimed by a running job")
        self.assertTrue(status["worker:2"].startswith("backoff until"))
        self.assertEqual(status["worker:3"], "ready")


class SessionTest(unittest.TestCase):
    def test_decide_session(self):
        self.assertEqual(s.decide_session(None, 150000)[0], "fresh")
        self.assertEqual(s.decide_session({"session_id": "x"}, 150000)[0], "fresh")
        self.assertEqual(s.decide_session({"session_id": "x", "context_tokens": 149999}, 150000)[0], "resume")
        self.assertEqual(s.decide_session({"session_id": "x", "context_tokens": 150000}, 150000)[0], "fresh")

    def test_usage_limit_session_resumes_above_the_normal_threshold(self):
        sess = {"session_id": "x", "context_tokens": 181863, "interrupted": "usage limit"}
        limit = s.DEFAULT_CONFIG["limit_resume_max_context_tokens"]
        normal = s.DEFAULT_CONFIG["resume_max_context_tokens"]
        self.assertEqual(s.decide_session(sess, normal, limit)[0], "resume")
        self.assertEqual(s.decide_session({**sess, "context_tokens": limit}, normal, limit)[0], "fresh")
        self.assertEqual(s.decide_session({**sess, "interrupted": "exit 1"}, normal, limit)[0], "fresh")
        self.assertEqual(
            s.decide_session({k: v for k, v in sess.items() if k != "interrupted"}, normal, limit)[0], "fresh"
        )

    def test_fresh_prompt_after_interruption_names_start_and_log(self):
        job = s.Job("special:x", "bug-hunter", None, (), "r", "hunt", None, None)
        sess = {
            "interrupted": "usage limit",
            "interrupted_started": "2026-11-30T19:00:00Z",
            "interrupted_logs": ["/logs/jobs/a.jsonl"],
        }
        text = s.fresh_prompt(job, Path("/wt"), "note", sess, "context 9 >= 1")
        self.assertIn("interrupted (usage limit)", text)
        self.assertIn("2026-11-30T19:00:00Z", text)
        self.assertIn("/logs/jobs/a.jsonl", text)
        self.assertNotIn("interrupted", s.fresh_prompt(job, Path("/wt"), "note", {}, "x"))

    def test_planner_limit_resumes_up_to_120k_tokens(self):
        limit = s.DEFAULT_CONFIG["planner"]["resume_max_context_tokens"]
        for tokens, mode in ((90000, "resume"), (119999, "resume"), (120000, "fresh")):
            self.assertEqual(s.decide_session({"session_id": "x", "context_tokens": tokens}, limit)[0], mode)

    def test_fresh_prompt_seeds_previous_report(self):
        job = s.Job("worker:5", "issue-worker", 3, (), "r", "Address the review", 5, 9)
        text = s.fresh_prompt(job, Path("/wt"), "note", {"last_report": "did A\nHANDOFF: pr-ready"}, "context 2 >= 1")
        self.assertIn("> did A", text)
        self.assertIn("Work only on issue #5", text)
        self.assertIn("issue #5 (PR #9)", text)
        self.assertIn("Never use `pkill -f`", text)
        self.assertIn("kill only that PID", text)


class ParseTest(unittest.TestCase):
    def test_bot_authors_take_the_app_form(self):
        # GraphQL gives the agents' App bot as "ghgate" (__typename Bot); the
        # config lists and gh use "app/ghgate". A user named "ghgate" is not
        # the bot and must not match it.
        def node(author):
            return {
                "number": 1,
                "title": "t",
                "author": author,
                "labels": {"nodes": []},
                "milestone": None,
                "parent": None,
                "blockedBy": {"nodes": []},
            }

        self.assertEqual(s.parse_issue(node({"login": "ghgate", "__typename": "Bot"})).author, "app/ghgate")
        self.assertEqual(s.parse_issue(node({"login": "ghgate", "__typename": "User"})).author, "ghgate")
        self.assertEqual(s.parse_issue(node({"login": "solidDoWant", "__typename": "User"})).author, "solidDoWant")
        self.assertEqual(s.parse_issue(node(None)).author, "ghost")
        self.assertEqual(
            s.actor_login({"login": "infra-mk3-renovate-operator", "__typename": "Bot"}),
            "app/infra-mk3-renovate-operator",
        )

    def test_limit_reset(self):
        cases = [
            ("You've hit your session limit · resets 3am (UTC)", NOW.replace(hour=3), True),
            ("You've hit your session limit · resets 10pm (UTC)", NOW.replace(hour=22), False),
            ("You've hit your session limit · resets 5:30am (UTC)", NOW.replace(hour=5, minute=30), False),
            ("You've hit your weekly limit · resets Oct 23, 9am (UTC)", NOW.replace(day=23, hour=9), False),
            ("You've hit your weekly limit · resets Mon 9am (UTC)", NOW.replace(day=26, hour=9), False),
        ]
        for text, want, next_day in cases:
            with self.subTest(text=text):
                if next_day:
                    want += dt.timedelta(days=1)
                self.assertEqual(s.parse_limit_reset(text, NOW), want)
        berlin = s.parse_limit_reset("resets 9am (Europe/Berlin)", NOW)
        self.assertEqual(berlin, NOW.replace(hour=7))
        self.assertIsNone(s.parse_limit_reset("You've hit your session limit", NOW))

    def test_handoff(self):
        self.assertEqual(s.parse_handoff("report\nHANDOFF: pr-ready"), {"state": "pr-ready", "pr": None})
        self.assertEqual(s.parse_handoff("x\nHANDOFF: wait-pr #123\n"), {"state": "wait-pr", "pr": 123})
        self.assertIsNone(s.parse_handoff("HANDOFF: maybe"))
        self.assertIsNone(s.parse_handoff(None))

    def test_classify_exit(self):
        limit = {
            "result": "You've hit your session limit · resets 3am (UTC)",
            "is_error": True,
            "api_error": "usage_limit_reached",
        }
        self.assertEqual(s.classify_exit(1, limit, ""), "limit")
        self.assertEqual(s.classify_exit(0, {"result": "ok", "is_error": False}, ""), "ok")
        self.assertEqual(s.classify_exit(1, {"result": None}, "boom"), "failed")
        self.assertEqual(s.classify_exit(0, {"result": "x", "is_error": True}, ""), "failed")
        self.assertEqual(s.classify_exit(1, {}, "No conversation found with session ID: x"), "resume-missing")

    def test_parse_stream_context_from_last_main_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            events = [
                {"type": "system", "subtype": "init", "session_id": "S"},
                {
                    "type": "assistant",
                    "session_id": "S",
                    "parent_tool_use_id": None,
                    "message": {
                        "usage": {
                            "input_tokens": 1,
                            "cache_read_input_tokens": 100,
                            "cache_creation_input_tokens": 10,
                            "output_tokens": 5,
                        }
                    },
                },
                {
                    "type": "assistant",
                    "session_id": "S",
                    "parent_tool_use_id": "sub",
                    "message": {"usage": {"input_tokens": 1, "cache_read_input_tokens": 99999}},
                },
                {
                    "type": "result",
                    "session_id": "S",
                    "result": "done",
                    "is_error": False,
                    "total_cost_usd": 0.5,
                    "num_turns": 2,
                    "usage": {"input_tokens": 2},
                },
            ]
            path.write_text("\n".join(json.dumps(e) for e in events) + "\nnot json\n")
            info = s.parse_stream(path)
            self.assertEqual(
                (info["session_id"], info["context_tokens"], info["cost_usd"], info["result"]), ("S", 116, 0.5, "done")
            )


# --------------------------------------------------------------------------
# Scheduler with a fake claude and a throwaway repository

FAKE_CLAUDE = textwrap.dedent("""\
    #!/usr/bin/env python3
    # Fake claude: appends its argv to $FAKE_CLAUDE_CALLS and behaves per
    # $FAKE_CLAUDE_MODE: ok | limit | crash | sleep.
    import json, os, sys, time
    args = sys.argv[1:]
    with open(os.environ["FAKE_CLAUDE_CALLS"], "a") as f:
        f.write(json.dumps({"argv": args, "cwd": os.getcwd(), "tmpdir": os.environ.get("TMPDIR"),
                            "box": os.environ.get("MAPGEN_TIME_BOX"), "times": os.environ.get("MAPGEN_RUN_TIMES")})
                + "\\n")
    if os.environ.get("TMPDIR"):
        open(os.path.join(os.environ["TMPDIR"], "scratch.txt"), "w").write("x")
    mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
    sid = args[args.index("--resume") + 1] if "--resume" in args else args[args.index("--session-id") + 1]
    def emit(ev):
        ev.setdefault("session_id", sid)
        print(json.dumps(ev), flush=True)
    if mode == "crash":
        print("boom", file=sys.stderr)
        sys.exit(1)
    if mode == "sleep":
        time.sleep(float(os.environ.get("FAKE_CLAUDE_SLEEP", "30")))
    emit({"type": "system", "subtype": "init"})
    if mode == "limit":
        emit({"type": "result", "subtype": "success", "is_error": True, "api_error": "usage_limit_reached",
              "result": "You've hit your session limit · resets 3am (UTC)", "total_cost_usd": 0})
        sys.exit(1)
    ctx = int(os.environ.get("FAKE_CLAUDE_CONTEXT", "1000"))
    cost = 0.5 if "--resume" in args else 0.25  # cumulative over the session
    emit({"type": "assistant", "parent_tool_use_id": None,
          "message": {"usage": {"input_tokens": 10, "cache_read_input_tokens": ctx - 10, "output_tokens": 0}}})
    emit({"type": "result", "subtype": "success", "is_error": False, "total_cost_usd": cost, "num_turns": 1,
          "result": os.environ.get("FAKE_CLAUDE_RESULT", "Did the thing.\\nHANDOFF: pr-ready"),
          "usage": {"input_tokens": 10}})
""")


ASSERTION_LOG = """unit	run	2026-11-06T01:00:00Z tests/model/test_nav.py::test_counts FAILED [ 50%]
unit	run	2026-11-06T01:00:01Z     waiting for the server: connection refused
unit	run	2026-11-06T01:00:09Z ____________________________ test_counts ____________________________
unit	run	2026-11-06T01:00:09Z >       assert graph.number_of_nodes() == 412
unit	run	2026-11-06T01:00:09Z E       assert 411 == 412
unit	run	2026-11-06T01:00:09Z E        +  where 411 = number_of_nodes()
unit	run	2026-11-06T01:00:09Z tests/model/test_nav.py:88: AssertionError
unit	run	2026-11-06T01:00:09Z =========================== short test summary info ============================
unit	run	2026-11-06T01:00:09Z FAILED tests/model/test_nav.py::test_counts - assert 411 == 412
unit	run	2026-11-06T01:00:09Z ========================= 1 failed, 3 passed in 9.00s =========================
"""


class LogClassifierTest(unittest.TestCase):
    def test_assertion_failure(self):
        # The connection error before the report is ordinary startup noise.
        self.assertTrue(s.is_assertion_failure(ASSERTION_LOG))
        self.assertTrue(
            s.is_assertion_failure("E       assert 1 == 2\nFAILED tests/test_x.py::test_x - assert 1 == 2\n")
        )
        # A test module that doesn't import is the code's fault too.
        self.assertTrue(s.is_assertion_failure("E   ImportError: cannot import name 'x'\nERROR tests/test_x.py\n"))

    def test_environment_failures_are_not_assertions(self):
        for log in (
            "",
            "error: Failed to download `numpy==2.5.5`\n",
            "E       Failed: Timeout >900.0s\nFAILED tests/test_x.py::test_x - Failed: Timeout >900.0s\n",
            "E       requests.exceptions.ConnectionError: connection refused\nFAILED tests/test_x.py::test_x\n",
            "E       OSError: [Errno 28] No space left on device\nFAILED tests/test_x.py::test_x\n",
            "E       MemoryError\nFAILED tests/test_x.py::test_x - MemoryError\n",
            "tests/test_x.py::test_x FAILED\n",
        ):
            with self.subTest(log=log[:40]):
                self.assertFalse(s.is_assertion_failure(log))

    def test_pipelinerun_from_url(self):
        self.assertEqual(
            s.pipelinerun_from_url(
                "https://tekton.example/#/namespaces/ci-x/pipelineruns/insurgency-mapgen-pull-request-abc12"
            ),
            "insurgency-mapgen-pull-request-abc12",
        )
        self.assertIsNone(s.pipelinerun_from_url("https://github.com/o/r/runs/5"))
        self.assertIsNone(s.pipelinerun_from_url(None))


def check_run(name, status="COMPLETED", conclusion="SUCCESS", url=None, check_id=1):
    return {
        "__typename": "CheckRun",
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "detailsUrl": url,
        "databaseId": check_id,
    }


def pr_node(contexts):
    return {
        "number": 10,
        "title": "t",
        "author": {"login": "solidDoWant"},
        "isDraft": False,
        "headRefName": "b",
        "headRefOid": "h" * 40,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "autoMergeRequest": None,
        "closingIssuesReferences": {"nodes": []},
        "files": {"nodes": []},
        "reviews": {"nodes": []},
        "commits": {"nodes": [{"commit": {"statusCheckRollup": {"contexts": {"nodes": contexts}}}}]},
    }


class ParsePRTest(unittest.TestCase):
    RUN_URL = "https://tekton.example/#/namespaces/ci-x/pipelineruns/insurgency-mapgen-pull-request-abc12"

    def test_the_tekton_check_decides_the_ci_state(self):
        required = CFG["required_check"]
        cases = {
            "missing": [check_run("stage: e2e")],
            "pending": [check_run(required, status="IN_PROGRESS", conclusion=None)],
            "success": [check_run(required)],
            "failure": [check_run(required, conclusion="FAILURE")],
        }
        for want, contexts in cases.items():
            with self.subTest(want=want):
                self.assertEqual(s.parse_pr(pr_node(contexts), CFG).check, want)

    def test_the_image_check_gates_the_pull_request(self):
        required = CFG["required_check"]
        image = "Tekton CI / builder-image-"
        cases = {
            "failure": [check_run(required), check_run(image, conclusion="FAILURE")],
            "pending": [check_run(required), check_run(image, status="IN_PROGRESS", conclusion=None)],
            "success": [check_run(required), check_run(image)],
        }
        for want, contexts in cases.items():
            with self.subTest(want=want):
                self.assertEqual(s.parse_pr(pr_node(contexts), CFG).check, want)
        # With no image check (docs only), the main check decides as before.
        self.assertEqual(s.parse_pr(pr_node([check_run(required)]), CFG).check, "success")

    def test_failed_stages_carry_their_pipelinerun_and_check_run(self):
        contexts = [
            check_run(CFG["required_check"], conclusion="FAILURE", url=self.RUN_URL, check_id=5),
            check_run("stage: e2e", conclusion="FAILURE", url=self.RUN_URL, check_id=7),
            check_run("stage: lint", url=self.RUN_URL, check_id=8),
        ]
        got = s.parse_pr(pr_node(contexts), CFG)
        self.assertEqual(
            got.failed_runs,
            [
                {
                    "name": "stage: e2e",
                    "url": self.RUN_URL,
                    "run": "insurgency-mapgen-pull-request-abc12",
                    "check_id": 7,
                    "conclusion": "FAILURE",
                }
            ],
        )


class RetestTest(unittest.TestCase):
    def test_retest_comments_the_tekton_pipelinerun_name_not_the_generated_one_on_the_pull_request(self):
        calls = []
        github = s.GitHub({"repo": "o/r"})
        github._gh = lambda *args, **kwargs: calls.append(args) or ""
        github.retest(10, "insurgency-mapgen-pull-request-abc12")
        self.assertEqual(
            calls, [("pr", "comment", "10", "-R", "o/r", "--body", "/retest insurgency-mapgen-pull-request-")]
        )

    def ready_github(self, view, dry_run=False):
        calls = []
        github = s.GitHub({"repo": "o/r"}, dry_run=dry_run)

        def fake(*args, **kwargs):
            calls.append(args)
            return view if args[:2] in (("pr", "view"), ("pr", "list")) else ""

        github._gh = fake
        return github, calls

    def test_find_pr_reports_a_draft_and_no_pr(self):
        github, _ = self.ready_github("true\n")
        self.assertEqual(github.find_pr(10, None), (10, True))
        github, _ = self.ready_github("[]")
        self.assertEqual(github.find_pr(None, "fix/x-1"), (None, False))

    def test_ready_draft_pr_runs_gh_pr_ready_on_a_draft(self):
        github, calls = self.ready_github("true\n")
        github.mark_ready(10)
        self.assertIn(("pr", "ready", "10", "--repo", "o/r"), calls)

    def test_ready_draft_pr_leaves_a_ready_pr_alone(self):
        github, calls = self.ready_github("false\n")
        self.assertEqual(github.find_pr(10, None), (10, False))
        self.assertFalse(any(c[:2] == ("pr", "ready") for c in calls))

    def test_ready_draft_pr_finds_the_pr_by_branch(self):
        github, calls = self.ready_github('[{"number": 77}]')
        github.find_pr(None, "fix/x-1")
        self.assertIn(
            ("pr", "list", "--repo", "o/r", "--head", "fix/x-1", "--state", "open", "--json", "number"), calls
        )

    def test_ready_draft_pr_dry_run_writes_nothing(self):
        github, calls = self.ready_github("true\n", dry_run=True)
        github.mark_ready(10)
        self.assertFalse(any(c[:2] == ("pr", "ready") for c in calls))

    def test_stage_report_holds_the_title_and_summary_of_a_check_run_without_text(self):
        line = "sim-2 did not finish: the ci pod was deleted (the run was cancelled or ran out of time)"
        github = s.GitHub({"repo": "o/r"})
        github._gh = lambda *args, **kwargs: json.dumps({"output": {"title": line, "summary": "why", "text": None}})
        self.assertEqual(github.stage_report(7), f"{line}\nwhy")

    def test_stage_report_is_the_check_run_output_text(self):
        github = s.GitHub({"repo": "o/r"})
        github._gh = lambda *args, **kwargs: (
            json.dumps({"output": {"text": "FAILED tests/test_x.py::test_x"}})
            if args == ("api", "repos/o/r/check-runs/7")
            else ""
        )
        self.assertEqual(github.stage_report(7), "FAILED tests/test_x.py::test_x")


class FakeGitHub:
    def __init__(self, snapshot):
        self.snap = snapshot
        self.writes = []
        self.status_removes = []
        self.comments = []  # what GitHub.pm_comments returns: /pm comments by the human
        self.comment_queries = []
        self.new_issue_comments = []  # what GitHub.new_comments returns
        self.logs = {}  # check run id -> what GitHub.stage_report returns
        self.log_reads = []
        self.merged_prs = set()

    def snapshot(self):
        return self.snap

    def pm_comments(self, since):
        self.comment_queries.append(since)
        return [c for c in self.comments if c["updated_at"] >= since]

    def pr_merged(self, number):
        return number in self.merged_prs

    comments_fail = False

    def new_comments(self, numbers, since):
        if self.comments_fail:
            raise RuntimeError("gh api: HTTP 502")
        return [c for c in self.new_issue_comments if c["number"] in numbers and c["created_at"] > since]

    def retest(self, pr, run):
        self.writes.append(("retest", pr, run))

    draft_prs = ()  # numbers of open draft PRs
    ready_fails = False

    open_prs = (10,)  # numbers of open PRs; a lookup by branch finds the first

    def find_pr(self, pr, branch):
        if pr is None:
            pr = self.open_prs[0] if self.open_prs else None
        if pr is None or pr not in self.open_prs:
            return None, False
        return pr, pr in self.draft_prs

    def mark_draft(self, pr):
        self.writes.append(("draft", pr))
        self.draft_prs = (*self.draft_prs, pr)

    def mark_ready(self, pr):
        if self.ready_fails:
            raise RuntimeError("gh pr ready: rc=1")
        self.writes.append(("ready", pr))

    def stage_report(self, check_id):
        self.log_reads.append(check_id)
        if check_id not in self.logs:
            raise RuntimeError("gh api: HTTP 404")
        return self.logs[check_id]

    def set_status(self, issue, status, remove):
        self.writes.append(("status", issue, status))
        getattr(self, "status_removes", []).append((issue, status, tuple(remove)))

    def comment(self, number, body):
        self.writes.append(("comment", number, body))

    # master_guard reads: master has no commits unless a test records some.
    master = []
    check_runs = {}

    def master_commits(self, count):
        return self.master[:count]

    def commit_check_runs(self, sha):
        return self.check_runs.get(sha, [])

    def commit_prs(self, sha):
        return [{"number": 30, "title": "feat(x): pr 30", "body": "Fixes #2"}]

    def commit_changes(self, sha):
        return None, ["tests/sim/test_walk.py"]

    def file_or_update_issue(self, title, body, labels):
        self.writes.append(("issue", title, body, tuple(labels)))


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo = root / "repo"
        git("init", "-q", "--bare", "-b", "master", str(root / "origin.git"), cwd=root)
        git("clone", "-q", str(root / "origin.git"), str(self.repo), cwd=root)
        for args in (("config", "user.email", "t@example.com"), ("config", "user.name", "t")):
            git(*args, cwd=self.repo)
        (self.repo / ".claude" / "agents").mkdir(parents=True)
        (self.repo / ".claude" / "agents" / "issue-worker.md").write_text(
            "---\nname: issue-worker\ndescription: Works one issue.\n---\n\nYou implement one issue.\n"
        )
        (self.repo / ".gitignore").write_text(".pm/\n.claude/worktrees/\n")
        git("add", ".gitignore", ".claude/agents/issue-worker.md", cwd=self.repo)
        git("commit", "-q", "-m", "init", cwd=self.repo)
        git("push", "-q", "origin", "HEAD:master", cwd=self.repo)
        git("switch", "-q", "-c", "feat/x-2", cwd=self.repo)
        git("commit", "-q", "--allow-empty", "-m", "pr", cwd=self.repo)
        git("push", "-q", "origin", "feat/x-2", cwd=self.repo)
        git("switch", "-q", "master", cwd=self.repo)
        git("branch", "-q", "-D", "feat/x-2", cwd=self.repo)
        fake = root / "claude"
        fake.write_text(FAKE_CLAUDE)
        fake.chmod(0o755)
        self.calls = root / "calls.jsonl"
        self.env = {"FAKE_CLAUDE_CALLS": str(self.calls), "FAKE_CLAUDE_MODE": "ok"}
        self.old_env = {
            k: os.environ.get(k)
            for k in list(self.env) + ["FAKE_CLAUDE_CONTEXT", "FAKE_CLAUDE_RESULT", "FAKE_CLAUDE_SLEEP"]
        }
        os.environ.update(self.env)
        self.gh = FakeGitHub(snap([issue(1)]))
        self.sched = s.Scheduler(
            self.repo, github=self.gh, claude_bin=str(fake), log_dir=root / "logs", out=io.StringIO()
        )
        self.sched.housekeeping = lambda: None
        # The real precheck runs the repository's tests: tests that finish runs stub it.
        self.sched.precheck_failures = lambda run: []
        self.scratch = root / "scratch"
        self.scratch.mkdir()
        self.sched.cfg["scratch_root"] = str(self.scratch)
        self.sched.cfg["disk_check_paths"] = []
        (self.repo / ".pm").mkdir(exist_ok=True)
        (self.repo / ".pm" / "scheduler.json").write_text(
            json.dumps({"scratch_root": str(self.scratch), "disk_check_paths": []})
        )

    def test_job_scratch_folder_is_used_then_removed_on_exit(self):
        self.sched.poll()
        self.wait_idle()
        call = self.calls_made()[0]
        self.assertEqual(Path(call["tmpdir"]).parent, self.scratch)
        self.assertTrue(Path(call["tmpdir"]).name.startswith("job-"))
        # A worker gets its time box, and a file for its runs that goes away with the job. The planner runs at the
        # same time and can be the first call.
        call = next(c for c in self.calls_made() if Path(c["cwd"]).name == "issue-1")
        start, minutes = map(int, call["box"].split())
        self.assertLess(abs(time.time() - start), 60)
        self.assertEqual(minutes, 45)
        self.assertEqual(Path(call["times"]).parent, Path(call["tmpdir"]))
        self.assertEqual(list(self.scratch.iterdir()), [])

    def test_master_sim_steps_run_one_at_a_time_beside_the_polls_and_only_when_switched_on(self):
        script = self.scratch.parent / "step.py"
        script.write_text(
            "import pathlib, sys, time\n"
            "folder = pathlib.Path(sys.argv[sys.argv.index('--folder') + 1])\n"
            "with open(folder / 'steps', 'a') as f: f.write('x')\n"
            "print('it started', flush=True)\n"
            "while not (folder / 'go').exists(): time.sleep(0.01)\n"
            "sys.exit(3)\n"
        )
        folder = self.repo / ".pm" / "master-sim"
        with mock.patch.object(s, "MASTER_SIM_SCRIPT", script):
            self.sched.step_master_sim()
            self.assertIsNone(self.sched.master_sim_proc)
            self.sched.cfg["master_sim"] = {"enabled": True, "every_s": 0}
            self.sched.step_master_sim()
            first = self.sched.master_sim_proc
            self.addCleanup(first.kill)
            self.sched.step_master_sim()
            self.assertIs(self.sched.master_sim_proc, first)
            (folder / "go").touch()
            first.wait(20)
            self.sched.step_master_sim()
            self.sched.master_sim_proc.wait(20)
        self.assertEqual((folder / "steps").read_text(), "xx")
        events = [json.loads(line) for line in self.sched.event_log.read_text().splitlines()]
        step = next(e for e in events if e["event"] == "master_sim")
        self.assertEqual((step["rc"], step["line"]), (3, "it started"))

    def test_sweep_removes_only_old_unowned_scratch(self):
        old = time.time() - 7 * 3600
        for name in ("venv-i1", "w12", "tmp.abc", "nix-shell.1", "job-dead", "job-live", "keep-me"):
            (self.scratch / name).mkdir()
            (self.scratch / name / "f").write_text("x")
            os.utime(self.scratch / name, (old, old))
        (self.scratch / "venv-new").mkdir()
        self.sched.state["running"]["live"] = {"key": "worker:9"}
        self.sched.sweep_scratch()
        self.assertEqual(sorted(p.name for p in self.scratch.iterdir()), ["job-live", "keep-me", "venv-new"])
        self.assertEqual(len(self.events("cleanup")), 1)

    def fake_systemctl(self, units):
        calls = []

        def systemctl(*args):
            calls.append(args)
            out = ""
            if args[0] == "list-units":
                out = "".join(f"{u} loaded active running scope\n" for u in units)
            elif args[0] == "show":
                out = "123456\n"
            return subprocess.CompletedProcess(args, 0, out, "")

        self.sched.systemctl = systemctl
        return calls

    def test_orphan_capped_scope_is_stopped_and_logged(self):
        dead = subprocess.Popen(["true"])
        dead.wait()
        calls = self.fake_systemctl(
            [f"pytest-capped-{dead.pid}.scope", f"run-capped-{dead.pid}.scope", "other-1.scope"]
        )
        self.sched.stop_orphan_capped_scopes()
        stopped = [c[-1] for c in calls if c[0] == "stop"]
        self.assertEqual(stopped, [f"pytest-capped-{dead.pid}.scope", f"run-capped-{dead.pid}.scope"])
        events = self.events("cleanup")
        self.assertEqual([e["unit"] for e in events], stopped)
        self.assertEqual(events[0]["memory_current"], "123456")

    def test_capped_scope_of_live_wrapper_is_left_alone(self):
        calls = self.fake_systemctl([f"run-capped-{os.getpid()}.scope"])
        self.sched.stop_orphan_capped_scopes()
        self.assertEqual([c for c in calls if c[0] in ("stop", "show")], [])
        self.assertEqual(self.events("cleanup"), [])

    def test_low_disk_blocks_launches_and_is_reported(self):
        self.write_config(
            json.dumps({"scratch_root": str(self.scratch), "disk_check_paths": ["/"], "min_free_gb": 10**9})
        )
        self.sched.poll()
        self.assertEqual(self.calls_made(), [])
        self.assertIn("low disk: /", self.sched.state["blocked_by"])
        self.assertIn("launching blocked: low disk", self.sched.status_text())

    def test_assertion_failure_skips_the_rerun(self):
        failed = [{"name": "stage: e2e", "url": "https://x/1", "run": "run-99", "check_id": 7, "conclusion": "FAILURE"}]
        self.gh.snap = snap(
            [issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)]
        )
        self.gh.logs = {7: ASSERTION_LOG}
        self.sched.poll()
        self.assertNotIn(("retest", 10, "run-99"), self.gh.writes)
        self.assertEqual(self.sched.state["ci_logs"], {"7": True, "infra:7": False})
        self.sched.poll()
        self.assertEqual(self.gh.log_reads, [7])  # read once, then cached

    def test_queued_build_report_triggers_a_counted_infrastructure_rerun(self):
        failed = [
            {
                "name": "Tekton CI / engine-check",
                "url": "https://x/1",
                "run": "run-99",
                "check_id": 7,
                "conclusion": "FAILURE",
            }
        ]
        self.gh.snap = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=failed)])
        self.gh.logs = {7: "INFRA: build queued: build-X waited 420 s for a worker\n"}
        self.sched.poll()
        self.assertEqual(self.gh.writes.count(("retest", 10, "run-99")), 1)
        record = self.sched.state["infra_reruns"]["10"]
        self.assertEqual((record["sha"], record["count"]), ("h" * 40, 1))
        self.sched.poll()  # inside the wait: no second re-run
        self.assertEqual(self.gh.writes.count(("retest", 10, "run-99")), 1)

    def test_engine_check_failure_without_the_queue_line_goes_to_the_worker(self):
        failed = [
            {
                "name": "Tekton CI / engine-check",
                "url": "https://x/1",
                "run": "run-99",
                "check_id": 7,
                "conclusion": "FAILURE",
            }
        ]
        self.gh.snap = snap([issue(2, status="status:in-review")], [pr(10, 2, check="failure", failed=failed)])
        self.gh.logs = {7: "FAIL: the results do not match the golden values\n"}
        self.sched.poll()
        self.assertNotIn(("retest", 10, "run-99"), self.gh.writes)

    def test_environment_failure_report_keeps_the_rerun(self):
        failed = [{"name": "stage: e2e", "url": "https://x/1", "run": "run-99", "check_id": 7, "conclusion": "FAILURE"}]
        self.gh.snap = snap(
            [issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)]
        )
        self.gh.logs = {
            7: "E       Failed: Timeout >900.0s\nFAILED tests/test_x.py::test_x - Failed: Timeout >900.0s\n"
        }
        self.sched.poll()
        self.assertIn(("retest", 10, "run-99"), self.gh.writes)

    def test_unreadable_report_or_timed_out_stage_keeps_the_rerun(self):
        failed = [
            {"name": "stage: e2e", "url": "https://x/1", "run": "run-99", "check_id": 7, "conclusion": "FAILURE"},
            {"name": "stage: e2e", "url": "https://x/1", "run": "run-99", "check_id": 9, "conclusion": "TIMED_OUT"},
        ]
        self.gh.snap = snap(
            [issue(2, status="status:in-review")], [pr(10, 2, check="failure", auto=True, failed=failed)]
        )
        self.sched.poll()  # check run 7's report is missing (404); 9 timed out, so it is read only for infrastructure signs
        self.assertEqual(self.gh.writes.count(("retest", 10, "run-99")), 1)
        self.assertEqual(self.gh.log_reads, [7, 9])

    def tearDown(self):
        for k, v in self.old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for proc in self.sched.procs.values():
            proc.kill()
            proc.wait()
        self.tmp.cleanup()

    def calls_made(self):
        if not self.calls.exists():
            return []
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def wait_idle(self):
        deadline = time.time() + 20
        while self.sched.state["running"] and time.time() < deadline:
            time.sleep(0.05)
            self.sched.reap()
        self.assertEqual(self.sched.state["running"], {})

    def write_config(self, text):
        # The file replaces the test's own settings on the next poll, so it keeps them: the free-disk check would
        # block every launch on a machine whose disk is nearly full, and the scratch folder must stay the test's.
        try:
            values = json.loads(text)
        except ValueError:
            values = None
        if isinstance(values, dict):
            values.setdefault("scratch_root", str(self.scratch))
            values.setdefault("disk_check_paths", [])
            text = json.dumps(values)
        (self.repo / ".pm").mkdir(exist_ok=True)
        (self.repo / ".pm" / "scheduler.json").write_text(text)

    def test_replay_of_a_redundant_conflicting_pr_launches_the_fixer_twice_then_wakes_the_planner(self):
        sn = snap([issue(2, status="status:in-review")], [pr(10, 2, mergeable="CONFLICTING")])
        self.sched.heads = {10: "h" * 40}
        launches = 0
        for i in range(63):  # one poll about every 28 s, as in the incident; master moves once, at poll 20
            self.sched.state["master_sha"] = "m1" if i < 20 else "m2"
            plan = s.build_plan(sn, self.sched.state, CFG, {}, NOW)
            if "fixer:pr-10" in keys(plan):
                launches += 1
                self.sched.note_fixer_noop("fixer:pr-10", 10)
        self.assertEqual(launches, 2)
        wakes = [r for r in self.sched.state["planner"]["pending"] if "PR #10" in r]
        self.assertEqual(len(wakes), 1)

    def test_config_change_applies_on_the_next_poll(self):
        self.disable_planner()
        self.gh.snap = snap([issue(1, milestone=MS1), issue(3, milestone=MS2)])
        self.sched.poll()
        self.assertIn(("#3", "outside the current phase (later_phase_work off)"), self.sched.last_plan.skipped)
        self.write_config('{"current_phase": 2}')
        self.sched.poll()
        self.assertIn(("#1", "outside the current phase (later_phase_work off)"), self.sched.last_plan.skipped)
        self.assertNotIn(("#3", "outside the current phase (later_phase_work off)"), self.sched.last_plan.skipped)

    def test_invalid_config_keeps_the_last_good_one(self):
        self.disable_planner()
        self.write_config('{"current_phase": 2}')
        self.sched.poll()
        self.write_config("{not json")
        self.sched.poll()
        self.assertEqual(self.sched.cfg["current_phase"], 2)
        self.assertEqual(len(self.events("config_error")), 1)

    def events(self, kind):
        log = self.sched.event_log
        return [e for e in map(json.loads, log.read_text().splitlines()) if e["event"] == kind] if log.exists() else []

    def disable_planner(self):
        # Pending reasons launch the planner whatever its last start was, so also hold it in
        # failure backoff: a planner that ran and exited between two polls would clear them.
        self.sched.state["planner"]["last_start"] = s.iso(s.now_utc())
        self.sched.state["failures"]["planner"] = {"next_allowed": "9999-01-01T00:00:00Z"}

    def test_launch_records_session_then_resumes_in_same_worktree(self):
        self.disable_planner()
        self.sched.poll()
        self.wait_idle()
        call = self.calls_made()[0]
        argv = call["argv"]
        self.assertEqual(argv[argv.index("--agent") + 1], "issue-worker")
        self.assertIn("--session-id", argv)
        self.assertNotIn("--resume", argv)
        self.assertEqual(Path(call["cwd"]).name, "issue-1")
        self.assertIn(("status", 1, "status:in-progress"), self.gh.writes)
        agents = json.loads(Path(argv[argv.index("--agents") + 1]).read_text())
        self.assertEqual(agents["issue-worker"]["prompt"], "You implement one issue.")
        sess = self.sched.state["sessions"]["worker:1"]
        first_sid = argv[argv.index("--session-id") + 1]
        self.assertEqual(
            (sess["session_id"], sess["context_tokens"], sess["handoff"]["state"]), (first_sid, 1000, "pr-ready")
        )
        self.assertTrue(json.loads(self.sched.state_path.read_text())["sessions"]["worker:1"])

        # Review requested changes: the same session resumes in the same worktree.
        self.gh.snap = snap(
            [issue(1, status="status:in-review")], [pr(10, 1, head="a" * 40, reviews=[review("changes", "a" * 40)])]
        )
        self.sched.poll()
        self.wait_idle()
        call = self.calls_made()[1]
        self.assertEqual(call["argv"][call["argv"].index("--resume") + 1], first_sid)
        self.assertEqual(Path(call["cwd"]).name, "issue-1")
        self.assertIn("requested changes", call["argv"][call["argv"].index("-p") + 1])
        self.assertEqual(
            [
                e["event"]
                for e in map(json.loads, self.sched.event_log.read_text().splitlines())
                if e["event"] in ("fresh", "resume")
            ],
            ["fresh", "resume"],
        )
        # The fake reports a cumulative session cost like claude does.
        self.assertEqual([e["cost_usd"] for e in self.events("exit")], [0.25, 0.25])
        self.assertEqual(self.sched.state["sessions"]["worker:1"]["cost_usd"], 0.5)

    def resumed_prompt(self):
        self.disable_planner()
        self.sched.poll()
        self.wait_idle()
        self.gh.snap = snap(
            [issue(1, status="status:in-review")], [pr(10, 1, head="a" * 40, reviews=[review("changes", "a" * 40)])]
        )
        self.sched.poll()
        self.wait_idle()
        argv = self.calls_made()[1]["argv"]
        return argv[argv.index("-p") + 1]

    def test_resume_prompt_shows_comments_posted_since_the_last_run(self):
        self.gh.new_issue_comments = [
            {
                "number": 1,
                "author": "app/ghgate",
                "created_at": "2999-01-01T00:00:00Z",
                "body": "Planner: use option B. Do not hand back question again.",
            }
        ]
        text = self.resumed_prompt()
        self.assertIn("#1 by app/ghgate at 2999-01-01T00:00:00Z: Planner: use option B.", text)

    def test_resume_prompt_without_new_comments_has_no_comment_section(self):
        self.gh.new_issue_comments = [
            {"number": 1, "author": "app/ghgate", "created_at": "2000-01-01T00:00:00Z", "body": "old comment"}
        ]
        text = self.resumed_prompt()
        self.assertNotIn("old comment", text)
        self.assertNotIn("Comments posted since", text)

    def finish_pr_ready_run(self, comments, **run_extra):
        """Ends a worker run that hands back pr-ready, with `comments` posted on its issue since it started."""
        self.disable_planner()
        started = s.iso(s.now_utc())
        log = Path(self.tmp.name) / "mid.jsonl"
        log.write_text(
            json.dumps({"type": "result", "result": "x\nHANDOFF: pr-ready", "is_error": False, "session_id": "M"})
            + "\n"
        )
        self.gh.new_issue_comments = comments
        self.sched.state["running"]["mid"] = {
            "key": "worker:1",
            "role": "issue-worker",
            "started": started,
            "mode": "fresh",
            "claims": [],
            "locks": [],
            "trigger": "t",
            "issue": 1,
            "pr": 10,
            "log": str(log),
            "fingerprint": "fp",
            **run_extra,
        }
        self.sched.end("mid", 0)
        self.wait_idle()
        return self.sched.state["sessions"]["worker:1"]

    def test_pr_ready_with_an_operator_comment_from_the_session_resumes_the_worker(self):
        sess = self.finish_pr_ready_run(
            [
                {"number": 10, "author": "app/ghgate", "created_at": "2999-01-01T00:00:00Z", "body": "my own note"},
                {
                    "number": 10,
                    "author": "solidDoWant",
                    "created_at": "2999-01-01T00:00:01Z",
                    "body": "/pm review failed",
                },
            ]
        )
        self.assertNotIn("pr_ready", sess)
        self.assertEqual(sess["handoff"]["state"], "incomplete")
        prompt = s.resume_prompt(
            s.Job("worker:1", "issue-worker", 4, 1, "r", "t", 1, 10, ()),
            sess,
            self.sched.new_comments_for(s.Job("worker:1", "issue-worker", 4, 1, "r", "t", 1, 10, ()), sess),
        )
        self.assertIn("/pm review failed", prompt)

    def test_failed_precheck_on_a_pr_ready_hand_back_resumes_the_worker_and_leaves_the_pr_draft(self):
        self.gh.draft_prs = (10,)
        self.sched.precheck_failures = lambda run: ["FAIL: tests/ci consistency tests - test_stage_timeout_signal"]
        sess = self.finish_pr_ready_run([])
        self.assertEqual(sess["handoff"]["state"], "incomplete")
        self.assertNotIn("pr_ready", sess)
        self.assertNotIn(("ready", 10), self.gh.writes)
        self.assertEqual(sess["precheck_failed"], ["FAIL: tests/ci consistency tests - test_stage_timeout_signal"])
        events = self.events("precheck_failed")
        self.assertEqual(events[0]["lines"], sess["precheck_failed"])

    def test_the_second_incomplete_hand_back_in_a_row_goes_to_the_planner(self):
        self.gh.draft_prs = (10,)
        self.sched.precheck_failures = lambda run: ["FAIL: x"]
        sess = self.finish_pr_ready_run([])
        self.assertEqual(sess["incomplete_streak"], 1)
        self.assertFalse(any("in a row" in r for r in self.sched.state["planner"].get("pending", [])))
        sess = self.finish_pr_ready_run([])
        self.assertEqual(sess["incomplete_streak"], 2)
        self.assertTrue(any("in a row" in r for r in self.sched.state["planner"].get("pending", [])))
        self.sched.precheck_failures = lambda run: []
        self.sched.precheck_failures = lambda run: ["FAIL: x"]
        self.sched.state["planner"]["pending"] = []
        sess = self.finish_pr_ready_run([])
        self.assertEqual(sess["incomplete_streak"], 3)
        self.assertTrue(any("in a row" in r for r in self.sched.state["planner"]["pending"]))
        self.sched.precheck_failures = lambda run: []
        sess = self.finish_pr_ready_run([])
        self.assertEqual(sess["incomplete_streak"], 0)

    def test_precheck_failures_are_the_fail_lines_of_make_precheck(self):
        wt = Path(self.tmp.name) / "wt"
        wt.mkdir()
        (wt / "Makefile").write_text("precheck:\n\t@echo 'PASS: a'; printf 'FAIL: b - why \\377\\n'; exit 1\n")
        self.assertEqual(
            s.Scheduler.precheck_failures(self.sched, {"key": "k", "worktree": str(wt)}), ["FAIL: b - why \ufffd"]
        )
        (wt / "Makefile").write_text("precheck:\n\t@echo 'PASS: a'\n")
        self.assertEqual(s.Scheduler.precheck_failures(self.sched, {"key": "k", "worktree": str(wt)}), [])

    SLICE_KILL = (
        "pytest-capped: the run was killed for memory, but not by its own cap of 4G: the shared slice of all capped "
        "runs (8G) was full. Re-run; this is not your test's size."
    )

    def precheck_with_outputs(self, *outputs):
        """(FAIL lines, runs, seconds waited between runs) of a precheck whose nth run prints the nth output."""
        wt = Path(tempfile.mkdtemp(dir=self.tmp.name))
        for n, text in enumerate(outputs, 1):
            (wt / f"out{n}").write_text(text + "\n")
        (wt / "Makefile").write_text(
            "precheck:\n\t@echo x >>runs; n=$$(grep -c x runs); cat out$$n && ! grep -q ^FAIL out$$n\n"
        )
        waits = []
        # Only the scheduler gets the fake: subprocess also sleeps while it waits for a process.
        fake_time = types.SimpleNamespace(**{**vars(time), "sleep": waits.append})
        with mock.patch.object(s, "time", fake_time):
            lines = s.Scheduler.precheck_failures(self.sched, {"key": "k", "worktree": str(wt)})
        return lines, len((wt / "runs").read_text().split()), waits

    def test_a_precheck_killed_by_the_full_memory_slice_runs_again(self):
        killed = f"PASS: a\nFAIL: changed test files (14) - ....{self.SLICE_KILL}\nPASS: b"
        self.assertEqual(self.precheck_with_outputs(killed, "PASS: a"), ([], 2, [120]))
        self.assertEqual(self.events("precheck_error"), [])
        self.assertEqual(len(self.events("precheck_retry")), 1)
        self.assertEqual(self.precheck_with_outputs(killed, "FAIL: b - why"), (["FAIL: b - why"], 2, [120]))

    def test_a_memory_slice_kill_is_found_on_a_later_line_of_the_failed_check(self):
        killed = f"FAIL: changed test files (14) - ....\n.......\n{self.SLICE_KILL}\nPASS: b"
        self.assertEqual(self.precheck_with_outputs(killed, "PASS: a"), ([], 2, [120]))

    def test_a_precheck_that_the_full_memory_slice_kills_every_time_could_not_run(self):
        killed = f"FAIL: changed test files (14) - ....{self.SLICE_KILL}"
        self.assertEqual(self.precheck_with_outputs(killed, killed, killed), ([], 3, [120, 120]))
        self.assertIn("memory", self.events("precheck_error")[0]["error"])

    def test_a_real_failure_next_to_a_memory_slice_kill_goes_to_the_worker_at_once(self):
        output = f"FAIL: ruff - x.py\nFAIL: changed test files (14) - ....{self.SLICE_KILL}"
        self.assertEqual(self.precheck_with_outputs(output), (["FAIL: ruff - x.py"], 1, []))

    def test_the_failed_tests_that_pytest_names_reach_the_worker(self):
        output = "FAIL: changed test files (1) - ..F\nE  assert 1\nFAILED tests/test_a.py::test_b\nPASS: b"
        lines = ["FAIL: changed test files (1) - ..F", "FAILED tests/test_a.py::test_b"]
        self.assertEqual(self.precheck_with_outputs(output), (lines, 1, []))

    def test_a_precheck_that_passes_its_own_memory_cap_fails(self):
        line = "FAIL: changed test files (2) - ..pytest-capped: the run was killed for memory: it passed its own cap of 4G."
        self.assertEqual(self.precheck_with_outputs(line), ([line], 1, []))

    def test_the_memory_slice_mark_is_in_the_message_the_capped_run_prints(self):
        self.assertIn(s.SLICE_FULL_MARK, self.SLICE_KILL)
        self.assertIn(s.SLICE_FULL_MARK, s.SCRIPT.with_name("run-capped-inner.sh").read_text())

    def start_slow_precheck(self):
        """Ends a worker whose precheck runs until the returned event is set."""
        go = threading.Event()
        self.addCleanup(go.set)

        def slow(run):
            go.wait(20)
            return []

        self.sched.precheck_failures = slow
        wait_idle, self.wait_idle = self.wait_idle, lambda: None
        self.sched.state["sessions"]["worker:1"] = {}
        self.finish_pr_ready_run([], marker=f"no-process-{uuid.uuid4()}", worktree=None)
        self.wait_idle = wait_idle
        return go

    def test_a_running_precheck_uses_no_slot_and_does_not_stop_the_loop(self):
        self.write_config('{"slots": 1, "max_new_work_slots": 1}')
        self.gh.snap = snap([issue(1), issue(2)])
        go = self.start_slow_precheck()
        self.sched.state["running"]["mid"]["tier"] = 5
        began = time.time()
        self.assertEqual(self.sched.reap(), 0)
        self.sched.poll()
        self.assertLess(time.time() - began, 10)
        self.assertTrue(self.sched.state["running"]["mid"]["checking"])
        self.assertEqual([e["key"] for e in self.events("launch")], ["worker:2"])
        self.assertIn("prechecks: 1;", self.sched.status_text(brief=True))
        self.assertEqual(self.sched.state["sessions"]["worker:1"], {})
        go.set()
        self.wait_idle()
        self.assertEqual(self.sched.state["sessions"]["worker:1"]["handoff"]["state"], "pr-ready")

    def end_workers(self, count):
        """Ends `count` workers that hand back pr-ready."""
        self.disable_planner()
        log = Path(self.tmp.name) / "many.jsonl"
        log.write_text(json.dumps({"type": "result", "result": "HANDOFF: pr-ready", "is_error": False}) + "\n")
        for n in range(count):
            self.sched.state["running"][f"j{n}"] = {
                "key": f"worker:{n}",
                "role": "issue-worker",
                "started": s.iso(s.now_utc()),
                "marker": f"no-process-{uuid.uuid4()}",
                "log": str(log),
                "claims": [],
                "locks": [],
            }
            self.assertEqual(self.sched.end(f"j{n}", 0), 0)

    def test_a_crash_in_a_precheck_does_not_count_as_a_pass(self):
        def crash(run):
            raise UnicodeDecodeError("utf-8", b"x", 0, 1, "bad byte")

        self.sched.precheck_failures = crash
        self.end_workers(1)
        self.wait_idle()
        sess = self.sched.state["sessions"]["worker:0"]
        self.assertEqual(sess["handoff"]["state"], "incomplete")
        self.assertIn("bad byte", sess["precheck_failed"][0])
        self.assertEqual(len(self.events("precheck_error")), 1)

    def test_only_three_prechecks_run_at_once_and_a_stop_starts_no_waiting_one(self):
        go, began = threading.Event(), []
        self.addCleanup(go.set)
        self.sched.precheck_failures = lambda run: began.append(run["key"]) or go.wait(20) and []
        self.end_workers(5)
        deadline = time.time() + 5
        while len(began) < 3 and time.time() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        self.assertEqual(len(began), 3)
        self.sched.stop_prechecks()
        go.set()
        for check in self.sched.prechecks.values():
            check["thread"].join(5)
            self.assertFalse(check["thread"].is_alive())
        self.assertEqual(len(began), 3)
        self.assertEqual(len(self.sched.state["running"]), 5)

    def test_every_way_out_of_the_loop_stops_the_prechecks(self):
        def crash():
            raise subprocess.TimeoutExpired("nix", 900)

        for poll, changed in ((crash, False), (lambda: None, True)):
            self.sched.prechecks_stopped = False
            self.sched.poll = poll
            self.sched.code_changed = lambda changed=changed: changed
            old = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
            try:
                if changed:
                    self.assertEqual(self.sched.run(), s.EXIT_RESTART)
                else:
                    self.assertRaises(subprocess.TimeoutExpired, self.sched.run)
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
            self.assertTrue(self.sched.prechecks_stopped)

    def run_once(self, precheck):
        self.sched.precheck_failures = precheck
        self.sched.poll = lambda: self.end_workers(1)
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            return self.sched.run(once=True)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)

    def test_once_waits_for_the_precheck_it_started(self):
        self.assertEqual(self.run_once(lambda run: time.sleep(0.5) or []), 0)
        self.assertEqual(self.sched.state["running"], {})
        self.assertEqual(self.sched.state["sessions"]["worker:0"]["handoff"]["state"], "pr-ready")

    def test_a_signal_ends_the_wait_of_once(self):
        go = threading.Event()
        self.addCleanup(go.set)

        def precheck(run):
            os.kill(os.getpid(), signal.SIGTERM)
            go.wait(20)
            return []

        self.assertEqual(self.run_once(precheck), 128 + signal.SIGTERM)
        self.assertIn("j0", self.sched.state["running"])

    def test_a_restart_for_new_code_waits_for_the_running_precheck_and_starts_no_other(self):
        runs = []
        polls = []

        def poll():
            polls.append(1)
            self.end_workers(1)

        def precheck(run):
            runs.append(run["key"])
            # A second worker hands back while the scheduler waits: its precheck is for the next scheduler.
            self.sched.state["running"]["j1"] = {**self.sched.state["running"]["j0"], "key": "worker:1", "checking": None}
            time.sleep(1)
            return []

        self.sched.precheck_failures = precheck
        self.sched.poll = poll
        self.sched.code_changed = lambda: True
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            self.assertEqual(self.sched.run(), s.EXIT_RESTART)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)
        self.assertEqual(self.sched.state["sessions"]["worker:0"]["handoff"]["state"], "pr-ready")
        self.assertEqual(list(self.sched.state["running"]), ["j1"])
        self.assertEqual((runs, len(polls)), (["worker:0"], 1))
        # The next scheduler reads the saved state: only the second worker gets a precheck.
        following = s.Scheduler(self.repo, github=self.sched.github, log_dir=self.sched.log_dir,
                                state_dir=self.sched.state_dir, out=self.sched.out)
        following.precheck_failures = lambda run: runs.append(run["key"]) or []
        following.reconcile()
        for check in following.prechecks.values():
            check["thread"].join(5)
        self.assertEqual(runs, ["worker:0", "worker:1"])

    def make_worktree(self, recipe):
        wt = Path(self.tmp.name) / "wt"
        wt.mkdir()
        (wt / "Makefile").write_text(f"precheck:\n\t@{recipe}\n")
        return wt

    def test_a_precheck_left_by_a_killed_scheduler_ends_before_the_next_one_starts(self):
        wt = self.make_worktree("sleep 60")
        left = subprocess.Popen(["make", "precheck"], cwd=wt, start_new_session=True)
        self.addCleanup(left.wait)
        self.addCleanup(left.kill)
        deadline = time.time() + 5
        while s.proc_cmdline(left.pid).split() != ["make", "precheck"] and time.time() < deadline:
            time.sleep(0.02)
        other = Path(self.tmp.name) / "other"
        other.mkdir()
        self.sched.stop_stale_precheck(str(other))
        self.assertIsNone(left.poll())
        ended = []
        threading.Thread(target=left.wait, daemon=True).start()
        self.sched.precheck_failures = lambda run: []
        self.end_workers(1)
        self.sched.prechecks.pop("j0")["thread"].join(5)
        self.sched.state["running"]["j0"]["worktree"] = str(wt)
        self.sched.precheck_failures = lambda run: ended.append(left.poll()) or []
        self.sched.reconcile()
        self.wait_idle()
        # `make` dies of the signal, or exits 2 when it sees first that the signal killed its child.
        self.assertIn(ended, ([-signal.SIGTERM], [2]))

    def test_the_time_limit_holds_when_a_child_outside_the_group_keeps_the_output_open(self):
        wt = self.make_worktree("setsid sleep 20 & sleep 20")
        self.sched.cfg["precheck_timeout_s"] = 1
        began = time.time()
        self.assertEqual(s.Scheduler.precheck_failures(self.sched, {"key": "k", "worktree": str(wt)}), [])
        self.assertLess(time.time() - began, 12)

    def test_the_time_limit_leaves_out_the_wait_for_a_run_slot(self):
        # The run waits 3 s in the queue, then fails. Without the wait it is well inside the limit of 2 s.
        wt = self.make_worktree('t=$$(date +%s); echo "$$$$ $$t" >>"$$RUN_QUEUE_WAITS"; sleep 3; '
                                'echo "$$$$ $$t $$(date +%s)" >>"$$RUN_QUEUE_WAITS"; echo "FAIL: x"; exit 1')
        self.sched.cfg["precheck_timeout_s"] = 2
        self.assertEqual(s.Scheduler.precheck_failures(self.sched, {"key": "k", "worktree": str(wt)}), ["FAIL: x"])
        # A wait whose process is gone, and a run after the wait, still count.
        (wt / "Makefile").write_text(
            'precheck:\n\t@echo "999999999 $$(date +%s)" >>"$$RUN_QUEUE_WAITS"; sleep 30\n')
        began = time.time()
        self.assertEqual(s.Scheduler.precheck_failures(self.sched, {"key": "k", "worktree": str(wt)}), [])
        self.assertLess(time.time() - began, 15)

    def test_queue_waits_that_overlap_count_once(self):
        waits = Path(self.tmp.name) / "waits"
        waits.write_text(f"1 100\n2 105\n1 100 110\n2 105 120\n{os.getpid()} 200\n")
        self.assertEqual(s.spans_s(waits, 230), 50)

    def test_a_restart_during_a_precheck_runs_it_again_and_keeps_the_exit_code(self):
        self.start_slow_precheck()
        after = s.Scheduler(
            self.repo, github=self.gh, claude_bin="false", log_dir=self.sched.log_dir, out=io.StringIO()
        )
        self.assertEqual(after.state["running"]["mid"]["rc"], 0)
        ran = []
        after.precheck_failures = lambda run: ran.append(run["key"]) or ["FAIL: x"]
        after.reconcile()
        deadline = time.time() + 20
        while after.state["running"] and time.time() < deadline:
            time.sleep(0.05)
            after.reap()
        self.assertEqual(ran, ["worker:1"])
        self.assertEqual(after.state["sessions"]["worker:1"]["precheck_failed"], ["FAIL: x"])

    def test_a_worker_that_does_not_hand_back_pr_ready_gets_no_precheck(self):
        log = Path(self.tmp.name) / "other.jsonl"
        for text, rc in (("HANDOFF: incomplete", 0), ("HANDOFF: pr-ready", 1)):
            log.write_text(json.dumps({"type": "result", "result": text, "is_error": rc != 0}) + "\n")
            self.assertFalse(self.sched.wants_precheck({"role": "issue-worker", "log": str(log)}, rc))

    def test_stop_prechecks_and_the_time_limit_end_the_whole_precheck(self):
        wt = Path(self.tmp.name) / "wt"
        wt.mkdir()
        (wt / "Makefile").write_text("precheck:\n\t@sleep 60 & echo $$! >child; wait\n")
        run = {"key": "k", "worktree": str(wt)}

        def child_ended():
            pid = int((wt / "child").read_text())
            deadline = time.time() + 5
            while s.pid_alive(pid) and "sleep" in s.proc_cmdline(pid) and time.time() < deadline:
                time.sleep(0.05)
            return "sleep" not in s.proc_cmdline(pid)

        self.sched.cfg["precheck_timeout_s"] = 1
        began = time.time()
        self.assertEqual(s.Scheduler.precheck_failures(self.sched, run), [])
        self.assertLess(time.time() - began, 30)
        self.assertTrue(child_ended())
        (wt / "child").unlink()
        self.sched.cfg["precheck_timeout_s"] = 60
        thread = threading.Thread(target=s.Scheduler.precheck_failures, args=(self.sched, run), daemon=True)
        thread.start()
        deadline = time.time() + 10
        while not ((wt / "child").exists() and (wt / "child").read_text().strip()) and time.time() < deadline:
            time.sleep(0.05)
        self.sched.stop_prechecks()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertTrue(child_ended())

    def test_failed_precheck_converts_a_pr_opened_in_the_run_to_a_draft(self):
        self.sched.precheck_failures = lambda run: ["FAIL: x"]
        self.finish_pr_ready_run([])
        self.assertIn(("draft", 10), self.gh.writes)
        self.assertNotIn(("ready", 10), self.gh.writes)
        self.assertEqual(self.events("pr_kept_draft")[0]["pr"], 10)

    def test_failed_precheck_leaves_a_draft_opened_in_the_run_alone(self):
        self.sched.precheck_failures = lambda run: ["FAIL: x"]
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([])
        self.assertNotIn(("draft", 10), self.gh.writes)

    def test_failed_precheck_does_not_draft_a_pr_that_was_ready_at_launch(self):
        self.sched.precheck_failures = lambda run: ["FAIL: x"]
        self.finish_pr_ready_run([], pr_draft_at_start=False)
        self.assertNotIn(("draft", 10), self.gh.writes)

    def test_passing_precheck_marks_a_pr_opened_as_draft_ready(self):
        self.sched.precheck_failures = lambda run: []
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([])
        self.assertIn(("ready", 10), self.gh.writes)
        self.assertNotIn(("draft", 10), self.gh.writes)

    def test_pr_ready_hand_back_on_a_draft_pr_marks_it_ready(self):
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([])
        self.assertIn(("ready", 10), self.gh.writes)

    def test_pr_ready_hand_back_on_a_non_draft_pr_makes_no_ready_call(self):
        self.finish_pr_ready_run([])
        self.assertNotIn(("ready", 10), self.gh.writes)

    def test_failed_ready_call_keeps_the_hand_back_and_is_recorded(self):
        self.gh.draft_prs = (10,)
        self.gh.ready_fails = True
        sess = self.finish_pr_ready_run([])
        self.assertEqual(sess["handoff"]["state"], "pr-ready")
        self.assertIn("ready_failed", sess)

    def test_sent_back_draft_with_a_review_comment_is_not_readied(self):
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run(
            [
                {
                    "number": 10,
                    "author": "solidDoWant",
                    "created_at": "2999-01-01T00:00:00Z",
                    "body": "/pm Operator: review FAIL",
                }
            ],
            pr_draft_at_start=True,
        )
        self.assertNotIn(("ready", 10), self.gh.writes)

    def test_failed_comment_check_does_not_ready_the_pr(self):
        self.gh.draft_prs = (10,)
        self.gh.comments_fail = True
        self.finish_pr_ready_run([], pr_draft_at_start=True)
        self.assertNotIn(("ready", 10), self.gh.writes)

    def test_pr_ready_at_launch_and_draft_at_exit_is_left_alone(self):
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([], pr_draft_at_start=False)
        self.assertNotIn(("ready", 10), self.gh.writes)

    def test_draft_at_launch_is_readied(self):
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([], pr_draft_at_start=True)
        self.assertIn(("ready", 10), self.gh.writes)

    def test_a_failed_comment_check_then_a_human_comment_keeps_the_draft(self):
        self.gh.draft_prs = (10,)
        calls = iter(
            [
                RuntimeError("github down"),
                [
                    {
                        "number": 10,
                        "author": "solidDoWant",
                        "created_at": "2999-01-01T00:00:01Z",
                        "body": "/pm review failed",
                    }
                ],
            ]
        )

        def flaky(numbers, since):
            got = next(calls)
            if isinstance(got, Exception):
                raise got
            return got

        self.gh.new_comments = flaky
        self.finish_pr_ready_run([], pr_draft_at_start=True)
        self.assertNotIn(("ready", 10), self.gh.writes)

    def test_launch_records_whether_the_pr_was_a_draft(self):
        self.disable_planner()
        self.sched.poll()
        self.wait_idle()
        p = pr(10, 1)
        p.draft = True
        self.gh.snap = snap([issue(1, status="status:todo")], [p])
        seen = []
        real = self.sched.finish
        self.sched.finish = lambda job_id, *result: (
            seen.append(dict(self.sched.state["running"][job_id])),
            real(job_id, *result),
        )
        self.sched.poll()
        self.wait_idle()
        self.assertEqual([r.get("pr_draft_at_start") for r in seen], [True])

    def test_branch_is_looked_up_when_the_run_has_no_pr(self):
        self.gh.draft_prs = (77,)
        calls = []
        self.gh.find_pr = lambda pr, branch: calls.append((pr, branch)) or (None, False)
        self.sched.git = lambda *a, **k: types.SimpleNamespace(stdout="fix/x-1\n")
        self.finish_pr_ready_run([], pr=None, worktree="/wt")
        self.assertEqual(calls, [(None, "fix/x-1")])

    def test_failed_ready_names_the_step_that_failed(self):
        self.gh.draft_prs = (10,)
        self.gh.ready_fails = True
        self.assertEqual(self.finish_pr_ready_run([])["ready_failed_step"], "ready call")
        self.gh.ready_fails = False
        self.gh.comments_fail = True
        self.assertEqual(self.finish_pr_ready_run([], pr_draft_at_start=True)["ready_failed_step"], "comment check")
        self.gh.comments_fail = False

        def broken(*a, **k):
            raise RuntimeError("git: rc=128")

        self.sched.git = broken
        sess = self.finish_pr_ready_run([], pr=None, worktree="/wt")
        self.assertEqual(sess["ready_failed_step"], "branch lookup")

    def test_failed_ready_call_records_the_pr_the_lookup_found(self):
        self.gh.draft_prs = (77,)
        self.gh.open_prs = (77,)
        self.gh.ready_fails = True
        self.sched.git = lambda *a, **k: types.SimpleNamespace(stdout="fix/x-1\n")
        sess = self.finish_pr_ready_run([], pr=None, worktree="/wt")
        self.assertEqual(sess["ready_failed_pr"], 77)

    def test_failed_pr_lookup_has_its_own_step(self):
        def broken(pr, branch):
            raise RuntimeError("gh pr view: rc=1")

        self.gh.find_pr = broken
        self.assertEqual(self.finish_pr_ready_run([])["ready_failed_step"], "pr lookup")

    def test_failed_comment_check_keeps_the_pr_the_lookup_found(self):
        self.gh.draft_prs = (10,)
        self.gh.comments_fail = True
        self.sched.git = lambda *a, **k: types.SimpleNamespace(stdout="fix/x-1\n")
        sess = self.finish_pr_ready_run([], pr=None, worktree="/wt")
        self.assertEqual((sess["ready_failed_step"], sess["ready_failed_pr"]), ("comment check", 10))

    def test_ready_pr_still_ready_after_the_run_moves_the_issue_to_in_review(self):
        self.finish_pr_ready_run([], pr_draft_at_start=False)
        self.assertIn(("status", 1, "status:in-review"), self.gh.writes)
        self.assertNotIn(("ready", 10), self.gh.writes)

    def test_the_in_review_write_drops_every_other_status_label(self):
        self.finish_pr_ready_run([], pr_draft_at_start=False)
        removed = [r for i, st, r in self.gh.status_removes if (i, st) == (1, "status:in-review")]
        self.assertEqual(len(removed), 1)
        self.assertEqual(set(removed[0]), {label for label in s.STATUS_LABELS if label != "status:in-review"})

    def test_a_failed_ready_call_still_logs_the_run_as_ok(self):
        self.gh.ready_fails = True
        self.finish_pr_ready_run([])
        self.assertEqual([e["outcome"] for e in self.events("exit")], ["ok"])

    def test_hand_back_with_no_pr_leaves_the_issue_status_alone(self):
        self.gh.open_prs = ()
        self.sched.git = lambda *a, **k: types.SimpleNamespace(stdout="fix/x-1\n")
        self.finish_pr_ready_run([], pr=None, worktree="/wt")
        self.assertFalse([w for w in self.gh.writes if w[0] == "status"])

    def failed_session(self, **extra):
        self.sched.state["sessions"]["worker:1"] = {
            "role": "issue-worker",
            "issue": 1,
            "pr": None,
            "handoff": {"state": "pr-ready", "pr": None},
            "ready_failed": "t",
            **extra,
        }

    def cleared_by_poll(self, world):
        self.disable_planner()
        self.gh.snap = world
        self.sched.poll()
        return "ready_failed" not in self.sched.state["sessions"].get("worker:1", {"ready_failed": 1})

    def test_ready_failed_is_cleared_when_a_poll_sees_the_pr_ready(self):
        self.failed_session(ready_failed_step="ready call", ready_failed_pr=10)
        p = pr(10, 1)
        p.draft = True
        self.assertFalse(self.cleared_by_poll(snap([issue(1, status="status:in-progress")], [p])))
        p.draft = False
        self.assertTrue(self.cleared_by_poll(snap([issue(1, status="status:in-progress")], [p])))

    def test_ready_failed_without_a_stored_pr_clears_through_the_issues_pr(self):
        for extra in ({"ready_failed_pr": None}, {}):
            self.failed_session(**extra)
            p = pr(10, 1)
            p.draft = True
            self.assertFalse(self.cleared_by_poll(snap([issue(1, status="status:in-progress")], [p])))
            p.draft = False
            self.assertTrue(self.cleared_by_poll(snap([issue(1, status="status:in-progress")], [p])))

    def test_ready_failed_clears_when_the_pr_is_gone_or_the_issue_moved_on(self):
        self.failed_session(ready_failed_pr=10)
        p = pr(10, 1)
        p.draft = True
        self.assertTrue(self.cleared_by_poll(snap([issue(1, status="status:in-progress")], [])))
        self.failed_session(ready_failed_pr=10)
        self.assertTrue(self.cleared_by_poll(snap([issue(1, status="status:todo")], [p])))

    def test_draft_reason_names_the_failed_step(self):
        p = pr(10, 1)
        p.draft = True
        for step in ("comment check", "branch lookup", "ready call"):
            base = {
                "sessions": {
                    "worker:1": {
                        "handoff": {"state": "pr-ready", "pr": None},
                        "ready_failed": "t",
                        "ready_failed_step": step,
                    }
                }
            }
            plan = plan_for(snap([issue(1, status="status:in-progress")], [p]), base)
            self.assertTrue(any(t == "PR #10" and f"the {step} failed" in why for t, why in plan.skipped), plan.skipped)

    def test_pr_ready_hand_back_moves_the_issue_to_in_review(self):
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([])
        self.assertIn(("status", 1, "status:in-review"), self.gh.writes)

    def test_skipped_ready_leaves_the_issue_status_alone(self):
        self.gh.draft_prs = (10,)
        self.finish_pr_ready_run([], pr_draft_at_start=False)
        self.assertNotIn(("status", 1, "status:in-review"), self.gh.writes)

    def test_launch_without_a_pr_records_the_draft_state_of_the_issues_pr(self):
        self.disable_planner()
        self.sched.poll()
        self.wait_idle()
        p = pr(10, 1)
        p.draft = False
        world = snap([issue(1, status="status:todo")], [p])
        seen = []
        real = self.sched.finish
        self.sched.finish = lambda job_id, *result: (
            seen.append(dict(self.sched.state["running"][job_id])),
            real(job_id, *result),
        )
        self.sched.launch(s.Job("worker:1", "issue-worker", 4, 1, "r", "t", 1, None, ()), world)
        self.wait_idle()
        self.assertEqual([r.get("pr_draft_at_start") for r in seen], [False])

    def test_draft_listed_with_the_ready_command_only_when_the_call_failed_and_no_worker_runs(self):
        p = pr(10, 1)
        p.draft = True
        base = {"sessions": {"worker:1": {"handoff": {"state": "pr-ready", "pr": None}, "ready_failed": "t"}}}
        world = snap([issue(1, status="status:in-progress")], [p])
        plan = plan_for(world, base)
        self.assertTrue(any(t == "PR #10" and "gh pr ready" in why for t, why in plan.skipped), plan.skipped)
        running = {**base, "running": {"j": {"key": "worker:1"}}}
        plan = plan_for(world, running)
        self.assertEqual([w for t, w in plan.skipped if t == "PR #10"], ["draft (sent back)"])
        no_fail = {"sessions": {"worker:1": {"handoff": {"state": "pr-ready", "pr": None}}}}
        plan = plan_for(world, no_fail)
        self.assertEqual([w for t, w in plan.skipped if t == "PR #10"], ["draft (sent back)"])

    def test_todo_issue_with_a_draft_pr_lists_the_draft_as_sent_back(self):
        p = pr(10, 1)
        p.draft = True
        plan = plan_for(snap([issue(1, status="status:todo")], [p]))
        self.assertEqual([w for t, w in plan.skipped if t == "PR #10"], ["draft (sent back)"])

    def test_pr_ready_without_an_operator_comment_stays_ready(self):
        sess = self.finish_pr_ready_run(
            [{"number": 10, "author": "app/ghgate", "created_at": "2999-01-01T00:00:00Z", "body": "my own note"}]
        )
        self.assertEqual(sess["pr_ready"], "fp")
        self.assertEqual(sess["handoff"]["state"], "pr-ready")

    def test_resume_prompt_forbids_broad_process_kills(self):
        text = self.resumed_prompt()
        self.assertIn("Never use `pkill -f`", text)
        self.assertIn("kill only that PID", text)

    def test_large_context_starts_fresh_seeded_with_report(self):
        self.disable_planner()
        os.environ["FAKE_CLAUDE_CONTEXT"] = "200000"
        os.environ["FAKE_CLAUDE_RESULT"] = "Implemented X; PR #10.\nHANDOFF: pr-ready"
        self.sched.poll()
        self.wait_idle()
        self.gh.snap = snap(
            [issue(1, status="status:in-review")], [pr(10, 1, head="a" * 40, reviews=[review("changes", "a" * 40)])]
        )
        self.sched.poll()
        self.wait_idle()
        argv = self.calls_made()[1]["argv"]
        self.assertNotIn("--resume", argv)
        self.assertIn("> Implemented X; PR #10.", argv[argv.index("-p") + 1])
        self.assertIn("200000 >= 150000", self.events("fresh")[-1]["why"])

    def test_worker_on_existing_pr_branch(self):
        self.disable_planner()
        self.gh.snap = snap(
            [issue(2, status="status:in-review")], [pr(10, 2, head="a" * 40, reviews=[review("changes", "a" * 40)])]
        )
        self.sched.poll()
        self.wait_idle()
        wt = self.repo / ".claude" / "worktrees" / "issue-2"
        head = subprocess.run(["git", "symbolic-ref", "--short", "HEAD"], cwd=wt, capture_output=True, text=True)
        self.assertEqual(head.stdout.strip(), "feat/x-2")

    def test_usage_limit_stops_launches_and_keeps_session(self):
        self.disable_planner()
        self.sched.poll()
        self.wait_idle()  # first run ok: session has context
        os.environ["FAKE_CLAUDE_MODE"] = "limit"
        self.gh.snap = snap(
            [issue(1, status="status:in-review")], [pr(10, 1, head="a" * 40, reviews=[review("changes", "a" * 40)])]
        )
        self.sched.poll()
        self.wait_idle()
        until = s.parse_iso(self.sched.state["limit_until"])
        self.assertGreater(until, s.now_utc())
        self.assertEqual(until.minute, 2)  # 3am + the 2-minute margin
        sess = self.sched.state["sessions"]["worker:1"]
        self.assertEqual(sess["interrupted"], "usage limit")
        self.assertTrue(sess["session_id"])
        n = len(self.calls_made())
        self.sched.poll()
        self.assertEqual(len(self.calls_made()), n)
        self.assertIn("usage limit", self.sched.state["blocked_by"])
        # After the reset the interrupted session resumes with a note.
        os.environ["FAKE_CLAUDE_MODE"] = "ok"
        self.sched.state["limit_until"] = s.iso(s.now_utc() - dt.timedelta(seconds=1))
        self.sched.poll()
        self.wait_idle()
        argv = self.calls_made()[-1]["argv"]
        self.assertIn("--resume", argv)
        self.assertIn("interrupted (usage limit)", argv[argv.index("-p") + 1])
        self.assertNotIn("interrupted", self.sched.state["sessions"]["worker:1"])

    def test_three_failures_back_off_then_block_the_issue(self):
        self.disable_planner()
        os.environ["FAKE_CLAUDE_MODE"] = "crash"
        for attempt in range(1, 4):
            self.sched.state["failures"].get("worker:1", {}).pop("next_allowed", None)
            self.sched.poll()
            self.wait_idle()
            self.assertEqual(self.sched.state["failures"]["worker:1"]["count"], attempt)
            if attempt == 1:
                n = len(self.calls_made())
                self.sched.poll()  # backing off: no relaunch
                self.assertEqual(len(self.calls_made()), n)
        self.assertIn(("status", 1, "status:blocked"), self.gh.writes)
        self.assertTrue(any(w[0] == "comment" and w[1] == 1 for w in self.gh.writes))
        self.assertIn("worker:1", self.sched.state["gave_up"])
        self.assertTrue(any("gave up on worker:1" in r for r in self.sched.state["planner"]["pending"]))

    def test_reconcile_adopts_live_jobs_and_finishes_dead_ones(self):
        marker = "sched-20261021T000000Z-worker-7"
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", marker], start_new_session=True)
        try:
            # Under load the command line can read empty for a moment after start-up:
            # wait until the sleeper is visible by its marker.
            deadline = time.monotonic() + 30
            while not s.proc_alive(proc.pid, marker) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(s.proc_alive(proc.pid, marker))
            log = Path(self.tmp.name) / "dead.jsonl"
            log.write_text(
                json.dumps({"type": "result", "result": "x\nHANDOFF: done", "is_error": False, "session_id": "D"})
                + "\n"
            )
            base = {
                "role": "issue-worker",
                "started": s.iso(s.now_utc()),
                "mode": "fresh",
                "claims": [],
                "locks": [],
                "trigger": "t",
            }
            self.sched.state["running"] = {
                "live": dict(base, key="worker:7", marker=marker, pid=proc.pid, issue=7, log=str(log)),
                "launching": dict(base, key="worker:7b", marker=marker, pid=None, issue=7, log=str(log)),
                "dead": dict(base, key="worker:8", marker="sched-gone", pid=proc.pid, issue=8, log=str(log)),
            }
            self.sched.reconcile()
            running = self.sched.state["running"]
            self.assertEqual(sorted(running), ["launching", "live"])
            self.assertEqual(running["launching"]["pid"], proc.pid)  # found by its marker
            self.assertEqual(self.sched.state["sessions"]["worker:8"]["handoff"]["state"], "done")
            # A live job is never relaunched: its claims hold.
            running["live"]["claims"] = ["issue:7"]
            self.gh.snap = snap([issue(7, status="status:in-progress")])
            self.disable_planner()
            self.sched.poll()
            self.assertEqual(self.calls_made(), [])
        finally:
            proc.kill()
            proc.wait()

    def test_cleanup_waits_for_running_job_and_complete_snapshot(self):
        self.disable_planner()
        self.sched.poll()
        self.wait_idle()
        wt = self.repo / ".claude" / "worktrees" / "issue-1"
        self.assertTrue(wt.is_dir())
        # Snapshot without issue 1 but marked incomplete: nothing is collected.
        partial = snap([])
        partial.complete = False
        self.sched.cleanup_closed(partial)
        self.assertTrue(wt.is_dir())
        # A job still running on it: kept.
        self.sched.state["running"]["x"] = {"key": "worker:1", "worktree": str(wt)}
        self.sched.cleanup_closed(snap([]))
        self.assertTrue(wt.is_dir())
        del self.sched.state["running"]["x"]
        # Closed (e.g. while the scheduler was down): worktree and session go.
        self.sched.cleanup_closed(snap([]))
        self.assertFalse(wt.exists())
        self.assertNotIn("worker:1", self.sched.state["sessions"])

    def test_running_worker_is_stopped_once_its_issue_closes(self):
        os.environ["FAKE_CLAUDE_MODE"] = "sleep"
        os.environ["FAKE_CLAUDE_SLEEP"] = "30"
        self.disable_planner()
        self.sched.poll()
        self.assertEqual([r["key"] for r in self.sched.state["running"].values()], ["worker:1"])
        self.gh.snap = snap([])
        self.sched.poll()
        self.sched.poll()  # a second poll must not stop it again
        self.wait_idle()
        events = self.events("stop_closed_issue")
        self.assertEqual([(e["key"], e["issue"]) for e in events], [("worker:1", 1)])

    def test_running_worker_is_kept_while_its_issue_is_open_or_the_snapshot_is_partial(self):
        os.environ["FAKE_CLAUDE_MODE"] = "sleep"
        os.environ["FAKE_CLAUDE_SLEEP"] = "30"
        self.disable_planner()
        self.sched.poll()
        partial = snap([])
        partial.complete = False
        self.gh.snap = partial
        self.sched.poll()
        self.gh.snap = snap([issue(1)])
        self.sched.poll()
        self.assertEqual(self.events("stop_closed_issue"), [])
        for run in self.sched.state["running"].values():
            os.killpg(run["pid"], s.signal.SIGKILL)
        self.wait_idle()

    def test_failing_fetch_in_sync_main_checkout_is_logged_not_raised(self):
        s.subprocess.run(
            ["git", "remote", "set-url", "origin", str(self.repo / "no-such-remote")], cwd=self.repo, check=True
        )
        self.sched.sync_main_checkout()
        errors = self.events("git_sync_error")
        self.assertEqual(len(errors), 1)
        self.assertIn("git fetch", errors[0]["error"])

    def _stuck_sync_setup(self):
        self.filed_sync = []
        self.gh.file_or_update_issue = lambda title, body, labels, milestone=None: self.filed_sync.append(
            (title, body, labels)
        )
        git("switch", "-q", "--detach", cwd=self.repo)
        self.clock = [s.now_utc().replace(microsecond=0)]
        old = s.now_utc
        s.now_utc = lambda: self.clock[0]
        self.addCleanup(setattr, s, "now_utc", old)

    def test_sync_skipped_for_over_an_hour_files_one_issue(self):
        self._stuck_sync_setup()
        self.sched.sync_main_checkout()
        self.assertEqual(self.filed_sync, [])
        self.clock[0] += dt.timedelta(hours=1)  # exactly one hour: not yet
        self.sched.sync_main_checkout()
        self.assertEqual(self.filed_sync, [])
        self.clock[0] += dt.timedelta(minutes=1)
        self.sched.sync_main_checkout()
        self.assertEqual(len(self.filed_sync), 1)
        title, body, labels = self.filed_sync[0]
        self.assertEqual(labels, ["needs-human", "area:ops"])
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=self.repo, capture_output=True, text=True
        ).stdout.strip()
        self.assertIn(head, body)
        self.assertIn("(detached HEAD)", body)
        self.assertIn("behind `origin/master`: 0", body)
        # The skips go on: no second report.
        self.clock[0] += dt.timedelta(hours=5)
        self.sched.sync_main_checkout()
        self.assertEqual(len(self.filed_sync), 1)

    def test_short_sync_skip_that_recovers_files_nothing_and_ends_the_episode(self):
        self._stuck_sync_setup()
        self.sched.sync_main_checkout()
        self.clock[0] += dt.timedelta(minutes=30)
        self.sched.sync_main_checkout()
        git("switch", "-q", "master", cwd=self.repo)
        self.sched.sync_main_checkout()
        git("switch", "-q", "--detach", cwd=self.repo)
        # A new episode starts its own clock: 45 more minutes is still short.
        self.clock[0] += dt.timedelta(minutes=45)
        self.sched.sync_main_checkout()
        self.clock[0] += dt.timedelta(minutes=45)
        self.sched.sync_main_checkout()
        self.assertEqual(self.filed_sync, [])
        self.clock[0] += dt.timedelta(minutes=30)
        self.sched.sync_main_checkout()
        self.assertEqual(len(self.filed_sync), 1)

    def test_uv_cache_prune_runs_beside_jobs_bounded(self):
        sched = self.sched
        del sched.housekeeping  # use the real one, with its side effects stubbed
        cmds = []
        sched.sync_main_checkout = lambda: None
        sched.refresh_env_file = lambda: None
        sched.sh = lambda cmd, timeout=600: cmds.append((cmd, timeout)) or subprocess.CompletedProcess(cmd, 0, "", "")
        sched.state["running"]["x"] = {
            "key": "worker:9",
            "claims": [],
            "locks": [],
            "marker": "m",
            "pid": None,
            "log": "/nonexistent",
            "started": s.iso(s.now_utc()),
        }
        sched.housekeeping()
        prunes = [(cmd, timeout) for cmd, timeout in cmds if "uv cache prune" in cmd]
        self.assertEqual(len(prunes), 1)
        self.assertIn("timeout 120 uv cache prune", prunes[0][0])
        self.assertLessEqual(prunes[0][1], 180)
        sched.housekeeping()  # not due again yet
        self.assertEqual(len([c for c, _ in cmds if "uv cache prune" in c]), 1)

    def test_pause_and_stop_files(self):
        self.disable_planner()
        (self.repo / ".pm").mkdir(exist_ok=True)
        (self.repo / ".pm" / "PAUSE").touch()
        self.sched.poll()
        self.assertEqual(self.calls_made(), [])
        (self.repo / ".pm" / "PAUSE").unlink()
        (self.repo / ".pm" / "STOP").touch()
        self.assertEqual(self.sched.run(), 0)  # nothing running: exits
        self.assertEqual(self.calls_made(), [])

    def test_queue_files_become_special_jobs(self):
        self.disable_planner()
        qdir = self.repo / ".pm" / "queue"
        qdir.mkdir(parents=True)
        (qdir / "hunt-policy.json").write_text(
            json.dumps({"role": "bug-hunter", "brief": "Focus: policy under concurrent rule changes"})
        )
        (qdir / "bad.json").write_text(json.dumps({"role": "issue-worker", "brief": "x"}))
        self.gh.snap = snap([])
        self.sched.poll()
        self.wait_idle()
        self.assertTrue((qdir / "bad.invalid").exists())
        self.assertFalse((qdir / "hunt-policy.json").exists())
        argv = self.calls_made()[0]["argv"]
        self.assertEqual(argv[argv.index("--agent") + 1], "bug-hunter")
        self.assertIn("Focus: policy under concurrent rule changes", argv[argv.index("-p") + 1])
        # HANDOFF pr-ready (not incomplete/wait-pr): the special is done.
        self.assertEqual(self.sched.state["specials"], {})

    def test_planner_runs_on_triggers_in_reserved_slot(self):
        self.write_config(json.dumps({"max_new_work_slots": 5}))  # fill every slot with new work
        self.gh.snap = snap([issue(n) for n in range(1, 8)] + [issue(50, status="status:triage")])
        self.sched.poll()
        self.wait_idle()
        roles = [
            c["argv"][c["argv"].index("--agent") + 1] if "--agent" in c["argv"] else "planner"
            for c in self.calls_made()
        ]
        self.assertEqual(roles.count("issue-worker"), 5)
        self.assertEqual(roles.count("planner"), 1)
        planner = [c for c in self.calls_made() if "--agent" not in c["argv"]][0]
        prompt = planner["argv"][planner["argv"].index("-p") + 1]
        self.assertIn("triage #50", prompt)
        self.assertEqual(Path(planner["cwd"]), self.repo)
        self.assertEqual(self.sched.state["planner"]["pending"], [])
        # Seen triage issues do not re-trigger it.
        self.sched.poll()
        self.assertEqual(len([c for c in self.calls_made() if "--agent" not in c["argv"]]), 1)

    def pm_comment(self, cid, updated_at):
        return {
            "id": cid,
            "url": f"https://github.com/o/r/issues/51#issuecomment-{cid}",
            "updated_at": updated_at,
            "line": f"/pm do thing {cid}",
        }

    def flake_reasons(self):
        return [r for r in self.sched.state["planner"].get("pending", []) if r.startswith("flake:")]

    def closed_reasons(self, before, after):
        """Planner reasons about closed issues after `before` polls, then `after` does."""
        self.sched.planner_triggers(snap(before, []), None)
        self.sched.state["planner"]["pending"] = []
        self.sched.planner_triggers(snap(after, []), {i.number for i in before})
        return [r for r in self.sched.state["planner"].get("pending", []) if "closed:" in r]

    def test_closed_issue_that_blocks_nothing_adds_no_reason(self):
        before = [issue(1), issue(2), issue(3)]
        self.assertEqual(self.closed_reasons(before, before[1:]), [])

    def test_closed_issue_that_blocked_an_open_issue_adds_a_reason(self):
        before = [issue(1), issue(2, blocked_by=[(1, "OPEN")]), issue(3)]
        self.assertEqual(len(self.closed_reasons(before, before[1:])), 1)

    def test_closed_issue_that_blocked_only_closed_issues_adds_no_reason(self):
        before = [issue(1), issue(2, blocked_by=[(1, "OPEN")]), issue(3)]
        self.assertEqual(self.closed_reasons(before, [before[2]]), [])

    def test_last_open_issue_of_a_milestone_adds_a_reason(self):
        before = [issue(1), issue(3, milestone=MS2)]
        self.assertEqual(len(self.closed_reasons(before, before[1:])), 1)

    def test_epic_does_not_keep_a_milestone_open_for_the_phase_check(self):
        before = [issue(1), issue(2, sub_issues=2)]
        self.assertEqual(len(self.closed_reasons(before, before[1:])), 1)

    def refs_reasons(self):
        return [r for r in self.sched.state["planner"].get("pending", []) if "merged with Refs" in r]

    def refs_poll(self, issues, prs, merged=()):
        self.gh.merged_prs = set(merged)
        self.sched.planner_triggers(snap(issues, prs), None)

    def test_merged_refs_pr_adds_one_reason_naming_issue_and_pr(self):
        open_pr = pr(9, 4)
        open_pr.body = "Refs #4\n\n## After merge (operator)\n- Run the compile.\n"
        self.refs_poll([issue(4, status="status:in-review")], [open_pr])
        self.refs_poll([issue(4, status="status:in-review")], [], merged={9})
        self.assertEqual(
            self.refs_reasons(),
            [
                "PR #9 merged with Refs #4: decide from the design whether it is done; "
                "ask the operator only for a check the design cannot settle"
            ],
        )

    def status_writes(self):
        return [w for w in self.gh.writes if w[0] == "status"]

    def test_merged_refs_pr_puts_its_in_review_issue_back_to_todo(self):
        open_pr = pr(9, 4)
        open_pr.body = "Refs #4\n"
        self.refs_poll([issue(4, status="status:in-review")], [open_pr])
        self.assertEqual(self.status_writes(), [])
        self.refs_poll([issue(4, status="status:in-review")], [], merged={9})
        self.assertEqual(self.status_writes(), [("status", 4, "status:todo")])

    def test_closed_unmerged_refs_pr_leaves_the_issue_in_review(self):
        open_pr = pr(9, 4)
        open_pr.body = "Refs #4\n"
        self.refs_poll([issue(4, status="status:in-review")], [open_pr])
        self.refs_poll([issue(4, status="status:in-review")], [])
        self.assertEqual(self.status_writes(), [])

    def test_merged_refs_pr_reason_lists_the_open_issues_it_blocks(self):
        open_pr = pr(9, 4)
        open_pr.body = "Refs #4\n\n## After merge (operator)\n- Run the compile.\n"
        blocked = [
            issue(4, status="status:in-review"),
            issue(5, blocked_by=[(4, "OPEN")]),
            issue(6, blocked_by=[(4, "OPEN")]),
            issue(7, blocked_by=[(4, "CLOSED")]),
        ]
        self.refs_poll(blocked, [open_pr])
        self.refs_poll(blocked, [], merged={9})
        self.assertIn("it blocks #5 #6:", self.refs_reasons()[0])

    def stalled_reasons(self):
        return [r for r in self.sched.state["planner"].get("pending", []) if "in-review with no open PR" in r]

    def stalled_poll(self, issues, prs, minutes):
        t0 = s.parse_iso("2026-12-15T00:00:00Z")
        self.sched.stalled_review_triggers(snap(issues, prs), t0 + dt.timedelta(minutes=minutes))

    def test_in_review_issue_without_pr_that_blocks_work_is_reported_after_an_hour(self):
        issues = [issue(4, status="status:in-review"), issue(5, blocked_by=[(4, "OPEN")])]
        self.stalled_poll(issues, [], 0)
        self.stalled_poll(issues, [], 59)
        self.assertEqual(self.stalled_reasons(), [])
        self.stalled_poll(issues, [], 90)
        self.assertEqual(len(self.stalled_reasons()), 1)
        self.assertIn("#4 in-review with no open PR for 1.5h; it blocks #5:", self.stalled_reasons()[0])

    def test_stalled_in_review_report_repeats_only_after_six_hours(self):
        issues = [issue(4, status="status:in-review"), issue(5, blocked_by=[(4, "OPEN")])]
        self.stalled_poll(issues, [], 0)
        self.stalled_poll(issues, [], 61)
        self.stalled_poll(issues, [], 61 + 359)
        self.assertEqual(len(self.stalled_reasons()), 1)
        self.stalled_poll(issues, [], 61 + 360)
        self.assertEqual(len(self.stalled_reasons()), 2)

    def test_in_review_issue_with_open_pr_or_no_blocked_issue_is_not_reported(self):
        blocking = [issue(4, status="status:in-review"), issue(5, blocked_by=[(4, "OPEN")])]
        for issues, prs in ((blocking, [pr(9, 4)]), ([issue(4, status="status:in-review"), issue(5)], [])):
            self.stalled_poll(issues, prs, 0)
            self.stalled_poll(issues, prs, 600)
        self.assertEqual(self.stalled_reasons(), [])
        self.sched.state["planner"]["pending"] = []
        self.refs_poll([issue(4, status="status:in-review")], [], merged={9})
        self.assertEqual(self.refs_reasons(), [])

    def test_merged_refs_pr_without_operator_step_adds_no_reason(self):
        for body in (
            "Refs #4\n",
            "Refs #4\n\n## After merge\n- read the stage times\n",
            "Refs #4\n\n## After merge (operator)\nNothing\n",
        ):
            open_pr = pr(9, 4)
            open_pr.body = body
            self.refs_poll([issue(4, status="status:in-review")], [open_pr])
            self.refs_poll([issue(4, status="status:in-review")], [], merged={9})
            self.assertEqual(self.refs_reasons(), [], body)

    def test_closed_unmerged_refs_pr_adds_no_reason(self):
        open_pr = pr(9, 4)
        open_pr.body = "Refs #4\n"
        self.refs_poll([issue(4)], [open_pr])
        self.refs_poll([issue(4)], [])
        self.assertEqual(self.refs_reasons(), [])

    def test_merged_pr_that_closes_its_issue_adds_no_refs_reason(self):
        open_pr = pr(9, 4)
        open_pr.body = "Fixes #4\n"
        self.refs_poll([issue(4)], [open_pr])
        self.refs_poll([], [], merged={9})
        self.assertEqual(self.refs_reasons(), [])

    def test_fix_at_a_later_head_is_not_a_flake(self):
        self.sched.state["ci_reruns"]["10"] = {"sha": "a" * 40, "jobs": ["stage: e2e"], "at": "x"}
        self.gh.snap = snap([issue(2, status="status:in-review")], [])
        self.sched.planner_triggers(self.gh.snap, None)
        self.assertEqual(self.flake_reasons(), [])
        self.assertNotIn("10", self.sched.state["ci_reruns"])

    def test_pass_at_the_re_run_head_is_a_flake_once(self):
        self.sched.state["ci_reruns"]["10"] = {"sha": "a" * 40, "jobs": ["stage: e2e"], "at": "x"}
        self.gh.snap = snap([issue(2, status="status:in-review")], [pr(10, 2, head="a" * 40, check="success")])
        self.sched.planner_triggers(self.gh.snap, None)
        self.sched.planner_triggers(self.gh.snap, None)
        self.assertEqual(len(self.flake_reasons()), 1)

    def test_pass_at_a_later_head_is_not_a_flake(self):
        self.sched.state["ci_reruns"]["10"] = {"sha": "a" * 40, "jobs": ["stage: e2e"], "at": "x"}
        self.gh.snap = snap([issue(2, status="status:in-review")], [pr(10, 2, head="b" * 40, check="success")])
        self.sched.planner_triggers(self.gh.snap, None)
        self.assertEqual(self.flake_reasons(), [])

    def test_pm_comment_while_planner_idle_becomes_a_reason(self):
        self.disable_planner()
        self.gh.comments = [self.pm_comment(7, "2099-01-01T00:00:00Z")]
        self.sched.poll()
        p = self.sched.state["planner"]
        reason = "/pm instruction https://github.com/o/r/issues/51#issuecomment-7: /pm do thing 7"
        self.assertIn(reason, p["pending"])
        self.assertEqual(p["seen_comments"], [7])
        self.assertEqual(p["comments_since"], "2099-01-01T00:00:00Z")
        self.assertEqual(json.loads(self.sched.state_path.read_text())["planner"]["pending"], p["pending"])
        # The next poll asks from the advanced cursor and does not repeat the reason.
        self.sched.poll()
        self.assertEqual(self.gh.comment_queries[-1], "2099-01-01T00:00:00Z")
        self.assertEqual(p["pending"].count(reason), 1)
        self.wait_idle()

    def test_pm_comment_during_planner_run_survives_its_exit(self):
        os.environ["FAKE_CLAUDE_MODE"] = "sleep"
        os.environ["FAKE_CLAUDE_SLEEP"] = "3"  # outlives the second poll
        os.environ["FAKE_CLAUDE_RESULT"] = "Handled.\nPLANNER-IDLE"
        self.gh.snap = snap([issue(50, status="status:triage")])
        self.sched.poll()
        running = [r for r in self.sched.state["running"].values() if r["key"] == "planner"]
        self.assertEqual(len(running), 1)
        self.gh.comments = [self.pm_comment(8, "2099-01-01T00:00:00Z")]
        self.sched.poll()  # planner still running: the reason is only recorded
        reason = "/pm instruction https://github.com/o/r/issues/51#issuecomment-8: /pm do thing 8"
        self.assertIn(reason, self.sched.state["planner"]["pending"])
        self.wait_idle()
        self.assertEqual(self.sched.state["planner"]["last_outcome"], "ok")
        self.assertEqual(self.sched.state["planner"]["pending"], [reason])
        os.environ["FAKE_CLAUDE_MODE"] = "ok"
        self.sched.poll()
        self.wait_idle()
        planners = [c for c in self.calls_made() if "--agent" not in c["argv"]]
        self.assertEqual(len(planners), 2)
        prompt = planners[1]["argv"][planners[1]["argv"].index("-p") + 1]
        self.assertIn(reason, prompt)
        self.assertNotIn("triage #50", prompt)
        self.assertEqual(self.sched.state["planner"]["pending"], [])


class GitHubPmCommentsTest(unittest.TestCase):
    def comment(self, cid, login, body, updated_at):
        return {
            "id": cid,
            "user": {"login": login},
            "body": body,
            "html_url": f"https://github.com/o/r/issues/1#issuecomment-{cid}",
            "updated_at": updated_at,
        }

    def test_paginates_and_encodes_since(self):
        gh = s.GitHub(CFG)
        human = CFG["human"]
        pages = [
            [self.comment(1, "bot", "/pm no", "2026-10-28T09:01:00Z")] * 100,
            [
                self.comment(2, human, "  /pm go\nmore", "2026-10-28T09:27:29Z"),
                self.comment(3, human, "not pm", "2026-10-28T09:30:00Z"),
            ],
        ]
        calls = []

        def fake_gh(*args, **kwargs):
            calls.append(args)
            return json.dumps(pages)

        gh._gh = fake_gh
        found = gh.pm_comments("2026-10-28T09:00:00+00:00")
        self.assertEqual([c["id"] for c in found], [2])
        self.assertEqual(found[0]["line"], "/pm go")
        args = calls[0]
        self.assertIn("--paginate", args)
        url = next(a for a in args if a.startswith("repos/"))
        self.assertIn("since=2026-10-28T09%3A00%3A00Z", url)
        self.assertNotIn("+", url)


# Check runs as GitHub's REST API returns them for a master commit (trimmed to the fields the guard reads).
DASH = "https://tekton.example/#/namespaces/ci-insurgency-mapgen/pipelineruns/"


def push_run(id_, conclusion, run, text="", status="completed"):
    return {
        "id": id_,
        "name": s.master_guard.PUSH_CHECK,
        "status": status,
        "conclusion": conclusion,
        "details_url": DASH + run,
        "output": {
            "title": "Failed" if conclusion == "failure" else "Success",
            "summary": f"Tekton CI/insurgency-mapgen-push- has <b>{conclusion}</b>.",
            "text": text,
        },
    }


def stage_run(id_, name, conclusion, text, run):
    return {
        "id": id_,
        "name": f"stage: {name}",
        "status": "completed",
        "conclusion": conclusion,
        "details_url": DASH + run,
        "output": {"title": f"{name} {'passed' if conclusion == 'success' else 'failed'}", "summary": "", "text": text},
    }


UNIT_FAILED = (
    "FAILED tests/sim/test_walk.py::test_walk_table_is_symmetric - assert 3 == 4\n"
    "====== 1 failed, 2294 passed, 3 skipped in 155.68s ======\n"
    "make: *** [Makefile:75: test-unit-py] Error 1\n"
)
TIME_LIMIT = (
    "......................................make: *** [Makefile:85: test-sim-slow-py] Terminated\n"
    "sim-slow stage stopped after its hang guard of 1800 s\n"
)
SIDECAR_OOM = "<td>🔴 Failed</td><td>ci</td><td>SidecarOOM: the sidecar container ran out of memory</td>"


def pod_deleted_stage(id_, name, run):
    """A stage check run as the report task posts it when the ci pod is deleted: `text` stays empty."""
    r = stage_run(id_, name, "cancelled", "", run)
    r["output"]["title"] = r["output"]["summary"] = (
        f"{name} did not finish: the ci pod was deleted (the run was cancelled or ran out of time)"
    )
    return r


def failed_run_report(check, failed_task, *passed_tasks):
    """The report of a failed run as Pipelines-as-Code writes it: only the task table, no log and no exit code."""
    link = "https://tekton.example/#/namespaces/ci-x/pipelineruns/r?pipelineTask="
    rows = [("🟢 Succeeded", t) for t in passed_tasks] + [("🔴 Failed", failed_task)]
    table = "".join(
        f"<tr>\n<td>{status}</td>\n<td>45 seconds</td><td>\n\n[{task}]({link}{task})\n\n</td></tr>\n"
        for status, task in rows
    )
    return (
        f"Failed\nTekton CI/{check} has <b>failed</b>.\n<h4>Task Statuses:</h4>\n\n<table>\n"
        f"  <tr><th>Status</th><th>Duration</th><th>Name</th></tr>\n{table}</table>\n"
    )


def report_text_of(check):
    return s.master_guard.report_text(check)


def fixture_runs(name):
    """Check runs recorded from real CI runs (tests/ fixtures of this project's own CI output)."""
    runs = json.loads((Path(__file__).parent / "fixtures" / f"master_guard_{name}.json").read_text())
    for r in runs:
        if r["name"].startswith("Tekton CI / ") and "-push-" not in r["name"]:
            r["name"] = s.master_guard.PUSH_CHECK
    return runs


def green(n, run):
    return [push_run(n, "success", run), stage_run(n + 1, "unit", "success", "unit passed", run)]


def red(n, run, stage="unit", text=UNIT_FAILED):
    return [
        push_run(n, "failure", run),
        stage_run(n + 1, "lint", "success", "lint passed", run),
        stage_run(n + 2, stage, "failure", text, run),
    ]


class FakeGuardGitHub:
    def __init__(self, master, runs):
        self.master, self.runs, self.writes = master, runs, []
        self.prs = {"c" * 40: {"number": 30, "title": "feat(sim): walk table", "body": "Summary.\n\nFixes #42\n"}}
        self.merged: dict = {}
        # sha -> (parent, changed files); a commit not listed changed the failing test's own file.
        self.changes: dict = {}
        self.inputs: dict = {}
        self.inputs_asked: list = []

    def master_commits(self, count):
        return self.master[:count]

    def commit_changes(self, sha):
        return self.changes.get(sha, (None, ["tests/sim/test_walk.py"]))

    def test_inputs(self, sha, tests):
        # sha -> {test file: files it depends on}; a test file not listed depends only on itself.
        self.inputs_asked.append((sha, tuple(tests)))
        return {t: self.inputs.get(sha, {}).get(t, [t]) for t in tests}

    def commit_check_runs(self, sha):
        return self.runs.get(sha, [])

    def commit_prs(self, sha):
        return [self.prs[sha]] if sha in self.prs else []

    def pr_merge_commit(self, pr):
        return ("MERGED", self.merged[pr]) if pr in self.merged else ("OPEN", None)

    def open_revert_pr(self, sha, title, body):
        self.writes.append(("revert", sha, title, body))
        return 77, "r" * 40

    def arm_auto_merge(self, pr, sha):
        self.writes.append(("arm", pr, sha))

    def reopen_issue(self, issue, body):
        self.writes.append(("reopen", issue, body))

    def set_status(self, issue, status, remove):
        self.writes.append(("status", issue, status))
        getattr(self, "status_removes", []).append((issue, status, tuple(remove)))

    def retest_commit(self, sha):
        self.writes.append(("retest", sha))

    def file_or_update_issue(self, title, body, labels):
        self.writes.append(("issue", title, body, tuple(labels)))

    def report_ci_health(self, title, body):
        self.writes.append(("ci-health", title, body))


class MasterGuardTest(unittest.TestCase):
    A, B, C, D, R = "a" * 40, "b" * 40, "c" * 40, "d" * 40, "r" * 40

    def guard(self, gh, state=None, dry_run=False, clock=None):
        self.lines = []
        state = {} if state is None else state
        extra = {} if clock is None else {"clock": clock}
        return s.master_guard.MasterGuard(
            gh, state, {"commits": 10}, lambda kind, **f: self.lines.append((kind, f)), dry_run=dry_run, **extra
        ), state

    def kinds(self, gh):
        return [w[0] for w in gh.writes]

    def test_a_merge_that_fails_a_test_is_reverted_and_its_issue_reopened(self):
        gh = FakeGuardGitHub(
            [self.C, self.B],
            {self.C: red(10, "insurgency-mapgen-push-x1"), self.B: green(1, "insurgency-mapgen-push-b1")},
        )
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(self.kinds(gh), ["revert", "arm", "reopen", "status"])
        self.assertEqual(gh.writes[0][1], self.C)
        self.assertIn("Refs #42", gh.writes[0][3])
        self.assertEqual(gh.writes[1], ("arm", 77, self.R))
        reopen = gh.writes[2]
        self.assertEqual(reopen[1], 42)
        self.assertIn("stage `unit`", reopen[2])
        self.assertIn("`tests/sim/test_walk.py::test_walk_table_is_symmetric`", reopen[2])
        self.assertIn(DASH + "insurgency-mapgen-push-x1", reopen[2])
        self.assertEqual(gh.writes[3], ("status", 42, "status:todo"))
        guard.step()  # one revert at a time: nothing more while the revert PR is open
        self.assertEqual(len(gh.writes), 4)
        gh.merged[77] = self.R
        gh.master = [self.R, self.C, self.B]
        gh.runs[self.R] = green(20, "insurgency-mapgen-push-r1")
        guard.step()
        self.assertEqual(len(gh.writes), 4)
        self.assertIsNone(state["revert"])
        self.assertNotIn("stopped", state)
        # A restart keeps the state: the same red commit is never reverted twice.
        again, _ = self.guard(gh, state)
        gh.master = [self.C, self.B]
        again.step()
        self.assertEqual(len(gh.writes), 4)

    def test_no_revert_when_a_newer_commit_has_a_run_where_every_stage_passed(self):
        sup = lambda n, run: [
            push_run(n, "success", run),
            stage_run(n + 1, "unit", "skipped", "superseded: superseded by eeeeeeeeeeee", run),
        ]
        e = "e" * 40
        for newer in (
            green(40, "run-e"),
            [
                push_run(40, None, "run-e", status="in_progress"),
                stage_run(41, "unit", "success", "unit passed", "run-e"),
            ],
        ):
            gh = FakeGuardGitHub(
                [e, self.D, self.C, self.B, self.A],
                {
                    self.A: red(1, "run-a"),
                    self.B: sup(10, "run-b"),
                    self.C: sup(20, "run-c"),
                    self.D: sup(30, "run-d"),
                    e: newer,
                },
            )
            guard, state = self.guard(gh)
            guard.step()
            self.assertEqual(gh.writes, [])
            self.assertEqual(state["handled"], {})
        # The failure is also seen when the newer commits are listed above the red one.
        gh = FakeGuardGitHub(
            [self.D, self.A], {self.A: red(1, "run-a"), self.D: [push_run(30, None, "run-d", status="in_progress")]}
        )
        gh.master = [e, self.D, self.A]
        gh.runs[e] = green(40, "run-e")
        gh.runs[self.D] = [push_run(30, None, "run-d", status="in_progress")]
        guard, _ = self.guard(gh)
        guard.step()
        self.assertEqual(gh.writes, [])

    def test_no_revert_when_a_newer_run_passes_the_failing_tests_but_fails_other_stages(self):
        e = "e" * 40
        newer = [
            push_run(40, "cancelled", "run-e"),
            stage_run(41, "unit", "success", "unit passed", "run-e"),
            stage_run(42, "scripts", "failure", TIME_LIMIT, "run-e"),
        ]
        gh = FakeGuardGitHub([e, self.A], {self.A: red(1, "run-a"), e: newer})
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(gh.writes, [])
        self.assertEqual(self.decisions(), ["run-a: no action: fixed on a newer commit " + "e" * 10])

    def test_a_newer_run_where_the_failed_stage_was_stopped_is_not_a_fix(self):
        e = "e" * 40
        newer = [push_run(40, "cancelled", "run-e"), stage_run(41, "unit", "failure", TIME_LIMIT, "run-e")]
        gh = FakeGuardGitHub([e, self.A], {self.A: red(1, "run-a"), e: newer})
        gh.changes[e] = (self.A, ["docs/user/x.md"])
        guard, _ = self.guard(gh)
        guard.step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.A))

    def test_newer_commits_that_are_pending_cancelled_or_red_do_not_hide_the_revert(self):
        e = "e" * 40
        gh = FakeGuardGitHub(
            [e, self.D, self.C, self.A],
            {
                self.A: red(1, "run-a"),
                self.C: [push_run(20, "cancelled", "run-c")],
                self.D: [push_run(30, None, "run-d", status="in_progress")],
                e: [
                    push_run(40, None, "run-e", status="in_progress"),
                    stage_run(41, "lint", "success", "lint passed", "run-e"),
                ],
            },
        )
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        gh.changes[e] = (self.D, ["docs/user/y.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.A))

    def pending_fix_case(self, newer_runs, changed):
        """A red run on C, a green B below it, and a newer commit N that changed `changed`."""
        n = "e" * 40
        gh = FakeGuardGitHub([n, self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b"), n: newer_runs})
        gh.changes[n] = (self.C, changed)
        return gh, n

    def test_a_pending_newer_commit_that_changes_the_failing_tests_inputs_is_waited_for(self):
        pending = [push_run(40, None, "run-n", status="in_progress")]
        gh, n = self.pending_fix_case(pending, ["tests/sim/test_walk.py"])
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(gh.writes, [])
        self.assertEqual(state["handled"], {})
        self.assertIn(f"waiting for {n[:10]}, which changes the failing test's inputs", self.lines[-1][1]["line"])
        # An input reached only through the import closure counts too.
        gh, n = self.pending_fix_case(pending, ["src/mapgen/sim/sweep_driver.py"])
        gh.inputs[n] = {"tests/sim/test_walk.py": ["tests/sim/test_walk.py", "src/mapgen/sim/sweep_driver.py"]}
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [])

    def test_the_wait_ends_with_no_revert_when_the_newer_run_passes(self):
        gh, n = self.pending_fix_case([push_run(40, None, "run-n", status="in_progress")], ["tests/sim/test_walk.py"])
        guard, _ = self.guard(gh)
        guard.step()
        gh.runs[n] = green(40, "run-n")
        guard.step()
        self.assertEqual(gh.writes, [])
        self.assertEqual(self.lines[-1][1]["line"], "run-n: no action: success")

    def test_the_wait_ends_with_a_revert_when_the_newer_run_fails_the_test_again(self):
        gh, n = self.pending_fix_case([push_run(40, None, "run-n", status="in_progress")], ["tests/sim/test_walk.py"])
        guard, _ = self.guard(gh)
        guard.step()
        self.assertEqual(gh.writes, [])
        gh.runs[n] = red(40, "run-n")
        guard.step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_cancelled_newer_run_does_not_hold_the_revert(self):
        gh, _ = self.pending_fix_case([push_run(40, "cancelled", "run-n")], ["tests/sim/test_walk.py"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_pending_newer_commit_that_changes_none_of_the_inputs_does_not_hold_the_revert(self):
        gh, _ = self.pending_fix_case([push_run(40, None, "run-n", status="in_progress")], ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_the_first_red_merge_is_reverted_not_the_newest(self):
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B], {self.D: red(30, "run-d"), self.C: red(10, "run-c"), self.B: green(1, "run-b")}
        )
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def long_history(self, tied):
        # The failing run's commit is the 10th newest, so the window ends on it; the older merge sits below.
        newer = [chr(ord("g") + i) * 40 for i in range(9)]
        head, older, base = "p" * 40, "q" * 40, self.A
        runs = {head: red(30, "run-head"), older: red(20, "run-older"), base: green(1, "run-base")}
        for sha in newer:
            runs[sha] = [push_run(40, None, "run-n", status="in_progress")]
        gh = FakeGuardGitHub([*newer, head, older, base], runs)
        gh.changes[head] = (older, ["docs/user/x.md"])
        gh.changes[older] = (base, ["tests/sim/test_walk.py"] if tied else ["docs/user/y.md"])
        for sha in newer:
            gh.changes[sha] = (head, ["docs/user/z.md"])
        return gh, older

    def test_a_tied_merge_below_the_commit_window_is_reverted(self):
        gh, older = self.long_history(tied=True)
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", older))

    def test_a_failure_with_no_tied_merge_before_the_last_green_run_is_filed_as_flaky(self):
        gh, _ = self.long_history(tied=False)
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh), ["issue"])
        self.assertIn("flaky test:", gh.writes[0][1])

    def unfinished_above(self, count, below):
        """Master with `count` commits whose runs were cancelled or are pending above the commits of `below`, and
        a log of the commits whose runs the guard reads."""
        above = [f"{i:040x}" for i in range(1, count + 1)]
        runs = dict(below)
        for i, sha in enumerate(above):
            runs[sha] = (
                [push_run(100 + i, "cancelled", f"run-{i}")]
                if i % 2
                else [push_run(100 + i, None, f"run-{i}", status="in_progress")]
            )
        gh = FakeGuardGitHub([*above, *below], runs)
        for sha in above:
            gh.changes[sha] = (None, ["docs/user/z.md"])
        read, check_runs = [], gh.commit_check_runs
        gh.commit_check_runs = lambda sha: read.append(sha) or check_runs(sha)
        return gh, above, read

    def test_a_failed_run_below_twelve_unfinished_commits_is_judged(self):
        gh, _, _ = self.unfinished_above(12, {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
        self.guard(gh)[0].step()
        self.assertEqual(self.decisions(), [f"run-c: test failure, revert {self.C[:10]}"])
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_failure_below_the_first_commits_waits_for_a_pending_run_that_changes_the_failing_test(self):
        # The 3rd and the 11th newest commits are pending; the search for a fix must reach both.
        for index in (2, 10):
            gh, above, _ = self.unfinished_above(12, {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
            gh.changes[above[index]] = (None, ["tests/sim/test_walk.py"])
            self.guard(gh)[0].step()
            self.assertEqual(gh.writes, [])
            self.assertEqual(
                self.decisions(),
                [f"run-c: no action: waiting for {above[index][:10]}, which changes the failing test's inputs"],
            )

    def test_the_guard_reads_no_commit_below_the_newest_finished_run(self):
        # At 9 the finished run is the last of the first 10 commits; at 10 it is the first one after them.
        for count in (9, 10, 12):
            gh, above, read = self.unfinished_above(count, {self.C: green(10, "run-c"), self.B: red(1, "run-b")})
            asked, master_commits = [], gh.master_commits
            gh.master_commits = lambda n: asked.append(n) or master_commits(n)
            self.guard(gh)[0].step()
            self.assertEqual(self.decisions(), ["run-c: no action: success"])
            self.assertEqual(read, [*above, self.C])
            self.assertEqual(asked, [10] if count == 9 else [10, 100])

    def test_a_green_selective_run_in_the_first_commits_keeps_the_search_there(self):
        # The newest finished run is among the first 10 commits, so the red run below them is not looked for.
        gh, above, read = self.unfinished_above(12, {self.C: red(10, "run-c")})
        gh.runs[above[4]] = self.selective_green(50, "run-s")
        self.guard(gh)[0].step()
        self.assertEqual(self.decisions(), ["run-9: no action: cancelled"])
        self.assertEqual(read, above[:10])

    def test_the_search_for_a_finished_run_ends_at_the_history_limit(self):
        for count, judged in ((99, True), (100, False)):
            gh, above, read = self.unfinished_above(count, {self.C: red(10, "run-c")})
            self.guard(gh)[0].step()
            self.assertEqual(self.kinds(gh)[:1], ["revert"] if judged else [])
            if not judged:
                self.assertEqual(self.decisions(), ["run-99: no action: cancelled"])
                self.assertEqual(read, above)

    def test_a_merge_that_lands_during_the_search_does_not_shift_the_commits_read(self):
        gh, above, read = self.unfinished_above(12, {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
        master_commits = gh.master_commits

        def lands_after_the_first_read(count):
            out = master_commits(count)
            if self.D not in gh.master:
                gh.master = [self.D, *gh.master]
            return out

        gh.master_commits = lands_after_the_first_read
        self.guard(gh)[0].step()
        self.assertEqual(read[:13], [*above, self.C])
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def selective_green(self, n, run):
        return [
            push_run(n, "success", run),
            stage_run(n + 1, "unit", "success", "unit passed\n::: fast-lane: selective since " + "a" * 12, run),
        ]

    def test_a_green_selective_run_does_not_end_the_row_so_the_merge_it_hides_is_reverted(self):
        # C ran only some tests and passed; the failing test's file changed in C, so C is the first red merge.
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B],
            {self.D: red(30, "run-d"), self.C: self.selective_green(10, "run-c"), self.B: green(1, "run-b")},
        )
        gh.changes[self.C] = (self.B, ["tests/sim/test_walk.py"])
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_merge_below_a_selective_run_that_passed_the_failing_stage_is_not_blamed(self):
        # The stage passed on X; a cancelled run sits between X and the red head. Both the merge below X and the
        # merge above it change the failing test's file: only the one above X can have broken it.
        x, below = "e" * 40, "f" * 40
        gh = FakeGuardGitHub(
            [self.D, self.C, x, below, self.A],
            {
                self.D: red(30, "run-d"),
                self.C: [push_run(20, "cancelled", "run-c")],
                x: self.selective_green(10, "run-x"),
                below: red(5, "run-below"),
                self.A: green(1, "run-a"),
            },
        )
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        gh.changes[self.C] = (x, ["tests/sim/test_walk.py"])
        gh.changes[x] = (below, ["docs/user/x.md"])
        gh.changes[below] = (self.A, ["tests/sim/test_walk.py"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_green_selective_run_that_changed_no_input_of_the_failing_test_is_not_reverted(self):
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B],
            {self.D: red(30, "run-d"), self.C: self.selective_green(10, "run-c"), self.B: green(1, "run-b")},
        )
        gh.changes[self.C] = (self.B, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.D))

    def test_a_green_selective_run_does_not_show_a_failure_fixed(self):
        n = "e" * 40
        gh = FakeGuardGitHub(
            [n, self.C, self.B],
            {n: self.selective_green(40, "run-n"), self.C: red(10, "run-c"), self.B: green(1, "run-b")},
        )
        gh.changes[n] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def lint_only_green(self, n, run):
        # A run that skipped the sim stage under stage selection: no sim check run, and no selective marker.
        return [push_run(n, "success", run), stage_run(n + 1, "lint", "success", "lint passed", run)]

    def test_a_run_that_skipped_the_failing_stage_does_not_end_the_row_of_red_commits(self):
        head, armour, later, middle, culprit, old = ("1" * 40, "2" * 40, "3" * 40, "4" * 40, "5" * 40, "6" * 40)
        sim_red = red(90, "run-head", stage="sim", text=UNIT_FAILED)
        gh = FakeGuardGitHub(
            [head, armour, later, middle, culprit, old],
            {
                head: sim_red,
                armour: self.lint_only_green(70, "run-armour"),
                later: self.lint_only_green(60, "run-later"),
                middle: self.lint_only_green(50, "run-middle"),
                culprit: self.lint_only_green(40, "run-culprit"),
                old: green(1, "run-old") + [stage_run(5, "sim", "success", "sim passed", "run-old")],
            },
        )
        # Only the culprit's merge, and the armour merge through the closure, change an input of the test.
        gh.changes[culprit] = (old, ["tests/sim/test_walk.py"])
        gh.changes[armour] = (later, ["tests/sim/test_walk.py"])
        gh.changes[later] = (middle, ["docs/user/x.md"])
        gh.changes[middle] = (culprit, ["docs/user/x.md"])
        gh.changes[head] = (armour, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", culprit))

    def test_a_green_full_run_on_top_means_master_is_green(self):
        n = "e" * 40
        gh = FakeGuardGitHub(
            [n, self.C, self.B], {n: green(40, "run-n"), self.C: red(10, "run-c"), self.B: green(1, "run-b")}
        )
        gh.changes[n] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [])
        self.assertIn("no action: success", self.lines[-1][1]["line"])

    def test_a_cancelled_older_run_does_not_hide_the_newest_failure_or_the_first_red_merge(self):
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B, self.A],
            {
                self.D: red(30, "run-d"),
                self.C: [push_run(20, "cancelled", "run-c")],
                self.B: red(10, "run-b"),
                self.A: green(1, "run-a"),
            },
        )
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.B))

    def test_a_cancelled_older_run_leaves_the_newest_failure_as_the_revert(self):
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B],
            {self.D: red(30, "run-d"), self.C: [push_run(20, "cancelled", "run-c")], self.B: green(1, "run-b")},
        )
        gh.changes[self.C] = (self.B, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.D))

    def test_a_cancelled_run_with_a_failed_stage_that_names_a_test_is_a_test_failure(self):
        runs = [push_run(20, "cancelled", "run-c"), stage_run(21, "unit", "failure", UNIT_FAILED, "run-c")]
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "test")
        self.assertEqual(verdict["stages"][0]["tests"], ["tests/sim/test_walk.py::test_walk_table_is_symmetric"])
        gh = FakeGuardGitHub([self.C, self.B], {self.C: runs, self.B: green(1, "run-b")})
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_superseded_skipped_run_is_cancelled_not_success(self):
        runs = [
            push_run(20, "skipped", "run-c"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c"),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "cancelled")

    def test_a_superseded_run_whose_push_check_succeeded_is_cancelled(self):
        runs = [
            push_run(20, "success", "run-c"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c"),
            stage_run(22, "lint", "skipped", "superseded: superseded by abc", "run-c"),
            stage_run(23, "cleanup", "success", "", "run-c"),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "cancelled")

    def test_a_successful_push_check_with_no_stage_check_runs_is_cancelled_and_never_passed(self):
        runs = [push_run(20, "success", "run-c")]
        verdict = s.master_guard.classify(runs)
        self.assertEqual((verdict["kind"], verdict.get("superseded")), ("cancelled", True))
        self.assertFalse(s.master_guard.passed_once(runs))

    def test_a_failed_push_check_with_no_stage_check_runs_is_still_infra(self):
        self.assertEqual(s.master_guard.classify([push_run(20, "failure", "run-c")])["kind"], "infra")

    def test_a_stageless_green_commit_in_a_red_row_can_be_the_culprit(self):
        stageless = [push_run(20, "success", "run-c")]
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B], {self.D: red(30, "run-d"), self.C: stageless, self.B: green(1, "run-b")}
        )
        gh.changes[self.C] = (self.B, ["tests/sim/test_walk.py"])
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_a_successful_run_with_one_unsuperseded_skipped_stage_stays_success(self):
        runs = [
            push_run(20, "success", "run-c"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c"),
            stage_run(22, "lint", "success", "lint passed", "run-c"),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "success")

    def test_a_superseded_parent_is_not_a_passing_run_and_the_row_reaches_the_older_red_commit(self):
        superseded = [
            push_run(20, "success", "run-c"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c"),
        ]
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B], {self.D: red(30, "run-d"), self.C: superseded, self.B: red(10, "run-b")}
        )
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.B))

    def test_a_commit_that_passed_once_is_not_the_culprit_when_a_later_superseded_run_hides_it(self):
        hidden = green(1, "run-c1") + [
            push_run(20, "success", "run-c2"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c2"),
        ]
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B], {self.D: red(30, "run-d"), self.C: hidden, self.B: red(10, "run-b")}
        )
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.D))

    def test_one_failed_run_is_decided_once_even_when_the_revert_pr_is_closed(self):
        gh = FakeGuardGitHub([self.D, self.C], {self.D: red(30, "run-d"), self.C: red(10, "run-c")})
        guard, state = self.guard(gh)
        guard.step()
        state["revert"] = None  # the revert PR was closed by hand
        state["handled"].clear()
        guard.step()
        self.assertEqual(self.kinds(gh).count("revert"), 1)

    def test_a_failed_arming_still_records_the_revert(self):
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b")})

        def refuse(pr, sha):
            raise RuntimeError("Pull request is in clean status")

        gh.arm_auto_merge = refuse
        guard, state = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual(self.kinds(gh).count("revert"), 1)
        self.assertEqual(state["revert"]["pr"], 77)

    def test_a_revert_that_conflicts_files_one_bug_issue_and_is_not_tried_again(self):
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b")})

        def conflict(sha, title, body):
            raise RuntimeError("git revert stopped with a conflict")

        gh.open_revert_pr = conflict
        guard, state = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue"])
        title, body, labels = gh.writes[0][1:]
        self.assertEqual(labels, ("bug", "ci-health"))
        self.assertIn(self.C[:10], body)
        self.assertIn("PR #30", body)
        self.assertIn("tests/sim/test_walk.py::test_walk_table_is_symmetric", body)
        self.assertIn(DASH + "run-c", body)
        self.assertEqual(state["handled"][self.C], "revert-failed")

    def test_a_skipped_run_without_the_superseded_report_stays_success(self):
        runs = [push_run(20, "skipped", "run-c"), stage_run(21, "unit", "skipped", "paths unchanged", "run-c")]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "success")

    def test_a_later_failure_is_tied_to_a_superseded_commit_that_touched_the_test(self):
        superseded = [
            push_run(20, "skipped", "run-c"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c"),
        ]
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B], {self.D: red(30, "run-d"), self.C: superseded, self.B: green(1, "run-b")}
        )
        gh.changes[self.C] = (self.B, ["tests/sim/test_walk.py"])
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_the_failing_runs_own_commit_is_the_culprit_before_a_superseded_commit_tied_by_data(self):
        superseded = [
            push_run(20, "success", "run-c"),
            stage_run(21, "unit", "skipped", "superseded: superseded by abc", "run-c"),
        ]
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B], {self.D: red(30, "run-d"), self.C: superseded, self.B: green(1, "run-b")}
        )
        gh.changes[self.C] = (self.B, ["tests/fixtures/fixture_measure/fixture_measure.nav"])
        gh.changes[self.D] = (self.C, ["tests/sim/test_walk.py"])
        gh.inputs[self.C] = {
            "tests/sim/test_walk.py": ["tests/sim/test_walk.py", "tests/fixtures/fixture_measure/fixture_measure.nav"]
        }
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.D))

    def test_a_cancelled_run_with_no_failed_stage_stays_cancelled(self):
        runs = [
            push_run(20, "cancelled", "run-c"),
            stage_run(21, "unit", "cancelled", "stopped", "run-c"),
            stage_run(22, "lint", "success", "lint passed", "run-c"),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "cancelled")
        gh = FakeGuardGitHub([self.C, self.B], {self.C: runs, self.B: green(1, "run-b")})
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [])

    def test_a_cancelled_commit_whose_merge_touched_the_failing_test_is_reverted_not_the_later_one(self):
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B],
            {self.D: red(30, "run-d"), self.C: [push_run(20, "cancelled", "run-c")], self.B: green(1, "run-b")},
        )
        gh.changes[self.C] = (self.B, ["tests/sim/test_walk.py"])
        gh.changes[self.D] = (self.C, ["docs/user/x.md"])
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))
        self.assertEqual([w[1] for w in gh.writes if w[0] == "revert"], [self.C])

    def test_no_revert_when_no_cancelled_commit_can_be_named_and_the_report_lists_them(self):
        gh = FakeGuardGitHub(
            [self.D, self.C, self.B],
            {self.D: red(30, "run-d"), self.C: [push_run(20, "cancelled", "run-c")], self.B: green(1, "run-b")},
        )
        gh.changes[self.C] = (self.B, ["docs/user/x.md"])
        gh.changes[self.D] = (self.C, ["docs/user/y.md"])
        guard, _ = self.guard(gh)
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue"])
        self.assertIn(f"cancelled commits: {self.C[:10]}", self.decisions()[0])

    def test_a_stage_stopped_at_its_time_limit_without_a_test_result_is_reported_not_retried_or_reverted(self):
        gh = FakeGuardGitHub([self.C], {self.C: red(10, "run-c", stage="sim-slow", text=TIME_LIMIT)})
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh), ["ci-health"])

    def test_stages_stopped_together_without_a_pytest_summary_are_reported_once_and_never_retried_or_reverted(self):
        gh = FakeGuardGitHub([self.C], {self.C: fixture_runs("killed_stages")})
        guard, _ = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual([w[0] for w in gh.writes], ["ci-health"])
        self.assertIn("insurgency-mapgen-push-jkp6f", gh.writes[0][2])
        self.assertEqual([k for k, _ in self.lines if k == "master_guard_retry"], [])

    def test_stages_failing_together_with_pytest_failures_or_collection_errors_are_test_failures(self):
        collection = (
            "ERROR tests/build/test_a.py - ImportError: cannot import name 'SPRINT_SHARE'\n"
            "!!! Interrupted: 1 error during collection !!!\n"
        )
        runs = [
            push_run(1, "failure", "run-c"),
            stage_run(2, "unit", "failure", collection, "run-c"),
            stage_run(3, "sim", "failure", UNIT_FAILED, "run-c"),
            stage_run(4, "lint", "failure", "====== 2 failed, 5 passed in 3.10s ======\n", "run-c"),
        ]
        for r in runs[1:]:
            r["completed_at"] = "2026-12-08T08:22:17Z"
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "test")
        self.assertEqual([st["name"] for st in verdict["stages"]], ["lint", "sim", "unit"])
        unit = next(st for st in verdict["stages"] if st["name"] == "unit")
        self.assertEqual(unit["tests"], ["tests/build/test_a.py"])

    def test_a_failure_report_of_a_run_that_only_started_is_pending_and_nothing_is_done(self):
        run = "insurgency-mapgen-push-7hglf"
        push = push_run(1, "failure", run)
        push["started_at"] = push["completed_at"] = "2026-12-08T08:22:17Z"
        push["output"] = {
            "title": "CI has Started",
            "summary": "Tekton CI/insurgency-mapgen-push- is running.",
            "text": "",
        }
        self.assertEqual(s.master_guard.classify([push]), {"kind": "pending"})
        gh = FakeGuardGitHub([self.C], {self.C: [push]})
        guard, _ = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual(gh.writes, [])
        self.assertEqual(self.decisions(), ["cccccccccc (pending): no action: pending"] * 2)

    def test_a_run_that_failed_to_start_is_infrastructure_and_retried_once(self):
        run = "insurgency-mapgen-push-start"
        push = push_run(1, "failure", run)
        push["started_at"] = push["completed_at"] = "2026-12-09T20:57:39Z"
        push["output"] = {"title": "pipelinerun start failure", "summary": "etcdserver: request timed out", "text": ""}
        self.assertEqual(s.master_guard.classify([push])["kind"], "infra")
        gh = FakeGuardGitHub([self.C], {self.C: [push]})
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [("retest", self.C)])
        self.assertEqual(self.decisions(), [f"{run}: infrastructure, retry once"])

    def test_equal_start_and_end_times_without_stages_are_pending(self):
        push = push_run(1, "failure", "insurgency-mapgen-push-abcde")
        push["started_at"] = push["completed_at"] = "2026-12-08T08:22:17Z"
        self.assertEqual(s.master_guard.classify([push])["kind"], "pending")

    def test_an_early_failure_with_a_failure_report_is_still_infrastructure(self):
        push = push_run(1, "failure", "insurgency-mapgen-push-abcde")
        push["started_at"], push["completed_at"] = "2026-12-08T08:22:17Z", "2026-12-08T08:25:40Z"
        self.assertEqual(s.master_guard.classify([push])["kind"], "infra")

    def test_a_run_whose_pod_was_deleted_is_retried_once_on_the_head_of_master(self):
        run = "insurgency-mapgen-push-tqrz2"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "lint", "success", "", run),
            pod_deleted_stage(3, "sim-2", run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["reason"], "the ci pod was deleted while its stages ran")
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        guard, _ = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual(gh.writes, [("retest", self.C)])
        self.assertEqual(self.decisions(), [f"{run}: infrastructure, retry once", f"{run}: already handled"])

    def test_a_run_whose_pod_was_deleted_is_not_retried_when_master_has_a_newer_head(self):
        run = "insurgency-mapgen-push-tqrz2"
        runs = [push_run(1, "failure", run), pod_deleted_stage(3, "sim-2", run)]
        gh = FakeGuardGitHub([self.D, self.C], {self.D: [], self.C: runs})
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [])
        self.assertEqual(self.decisions(), [f"{run}: no action: newer head"])

    def test_a_cancelled_run_with_deleted_stages_is_not_retried(self):
        run = "insurgency-mapgen-push-tqrz2"
        runs = [push_run(1, "cancelled", run), pod_deleted_stage(3, "sim-2", run)]
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [])

    def test_a_test_failure_next_to_deleted_stages_is_a_test_failure(self):
        run = "insurgency-mapgen-push-tqrz2"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "unit", "failure", UNIT_FAILED, run),
            pod_deleted_stage(3, "sim-2", run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "test")

    def test_a_failed_test_that_prints_the_deleted_pod_line_is_a_test_failure(self):
        run = "insurgency-mapgen-push-tqrz2"
        text = "E   'sim-2 did not finish: the ci pod was deleted'\n" + UNIT_FAILED
        runs = [push_run(1, "failure", run), stage_run(2, "scripts", "failure", text, run)]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "test")

    def test_a_named_failing_test_is_still_reverted(self):
        gh = FakeGuardGitHub([self.C], {self.C: fixture_runs("named_test_failure")})
        named = s.master_guard.failing_tests("\n".join(report_text_of(r) for r in gh.runs[self.C]))
        gh.changes[self.C] = (None, [s.master_guard.test_file(named[0])])
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh), ["revert", "arm", "reopen", "status"])
        self.assertIn("test_the_worker_completes_each_stage_in_order", gh.writes[2][2])

    def test_a_lone_stage_stopped_at_its_time_limit_is_reported_not_retried_or_reverted(self):
        gh = FakeGuardGitHub([self.C], {self.C: fixture_runs("time_limit_stop")})
        self.guard(gh)[0].step()
        self.assertEqual([w[0] for w in gh.writes], ["ci-health"])
        self.assertEqual(
            self.decisions()[0],
            "insurgency-mapgen-push-nbzvc: stages stopped at their time limit, report to ci-health, no revert",
        )

    def test_a_pytest_summary_printed_before_a_time_limit_stop_is_not_a_test_failure(self):
        runs = fixture_runs("time_limit_stop")
        sim = next(r for r in runs if r["name"] == "stage: sim")
        out = sim["output"]
        out["text"] = out["text"].replace(
            "::: peak memory", "====== 2 failed, 640 passed in 291.07s ======\n::: peak memory"
        )
        self.assertTrue(s.master_guard.has_test_result(out["text"]))
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(gh)[0].step()
        self.assertEqual([w[0] for w in gh.writes], ["ci-health"])

    def test_a_stage_whose_name_ends_in_a_digit_and_whose_report_was_cut_is_slow(self):
        run = "insurgency-mapgen-push-z258t"
        sim2 = stage_run(2, "sim-2", "failure", "......::: memor\n[...]\ns hang guard of 1800 s", run)
        sim2["output"]["summary"] = "sim-2 failed in 342s"
        self.assertFalse(s.master_guard.has_test_result(report_text_of(sim2)))
        runs = [push_run(1, "failure", run), sim2]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "slow")

    def test_a_stage_stopped_at_its_time_limit_that_names_a_failing_test_is_reported_not_reverted(self):
        runs = fixture_runs("time_limit_stop")
        sim = next(r for r in runs if r["name"] == "stage: sim")
        out = sim["output"]
        node = "tests/sim/test_walk.py::test_walk_table_is_symmetric"
        out["text"] = out["text"].replace("::: peak memory", f"FAILED {node} - assert 3 == 4\n::: peak memory")
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(gh)[0].step()
        self.assertEqual([w[0] for w in gh.writes], ["ci-health"])
        self.assertIn(f"`{node}`", gh.writes[0][2])

    def test_a_run_stopped_at_its_time_limit_is_reported_once_and_neither_reverted_nor_retried(self):
        run = "insurgency-mapgen-push-66hfj"
        summary = "====== 1 failed, 40 passed in 9.00s ======\n"
        stopped = "ci-stages: stopped after its limit: the run's time limit\n"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "unit", "success", "unit passed", run),
            stage_run(3, "sim", "failure", "..." + summary + "sim stage stopped after its hang guard of 1800 s\n", run),
            stage_run(4, "sim-3", "failure", summary + stopped, run),
            stage_run(5, "sim-pipeline", "failure", stopped, run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "slow")
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        guard, state = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual([w[0] for w in gh.writes], ["ci-health"])
        for name in ("sim", "sim-3", "sim-pipeline"):
            self.assertIn(f"`{name}`", gh.writes[0][2])
        self.assertNotIn("`unit`", gh.writes[0][2])
        self.assertIn(run, gh.writes[0][2])

    def test_stages_whose_failure_line_was_cut_short_are_test_failures_even_when_the_run_hit_its_limit(self):
        run = "insurgency-mapgen-push-fgvbl"
        stopped = "ci-stages: stopped after its limit: the run's time limit\n"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "sim-5", "failure", "FAILED tes", run),
            stage_run(3, "sim-9", "failure", "FAILED tes", run),
            stage_run(4, "sim-pipeline", "failure", stopped, run),
        ]
        for r in runs[1:3]:
            r["output"]["summary"] = r["output"]["title"] = r["name"].removeprefix("stage: ") + " failed in 1887s"
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "test")
        self.assertEqual([st["name"] for st in verdict["stages"]], ["sim-5", "sim-9"])
        self.assertEqual([st["tests"] for st in verdict["stages"]], [[], []])

    def test_a_report_ending_in_other_text_is_not_a_cut_failure_line(self):
        for text in ("FAILED tes\nmore", "ERROR something broke", "lint FAILED", "FAILED other/x"):
            self.assertFalse(s.master_guard.has_cut_failure_line(text), text)
        for text in ("x\nFAILED tes", "FAILED tests/sim/test_a", "ERROR tests/a.p"):
            self.assertTrue(s.master_guard.has_cut_failure_line(text), text)

    def test_a_summary_printed_by_a_stage_cut_by_the_run_stop_is_not_a_test_failure(self):
        run = "insurgency-mapgen-push-66hfj"
        stopped = "ci-stages: stopped after its limit: the run's time limit\n"
        text = "...\n====== 2 failed, 40 passed in 9.00s ======\n" + stopped
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "sim", "failure", text, run),
            stage_run(3, "sim-pipeline", "failure", stopped.replace("limit:", "limit (not started):"), run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "slow")

    def test_a_summary_only_failure_in_a_stage_that_finished_is_a_test_failure_in_a_stopped_run(self):
        run = "insurgency-mapgen-push-66hfj"
        finished = "....F.. [100%]\n====== 2 failed, 40 passed in 9.00s ======\nmake: *** [test-unit-py] Error 1\n"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "unit", "failure", finished, run),
            stage_run(3, "sim", "failure", "....\nsim stage stopped after its hang guard of 1800 s\n", run),
        ]
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "test")
        self.assertEqual([st["name"] for st in verdict["stages"]], ["unit"])

    def test_a_stage_that_failed_without_pytest_output_is_infrastructure_in_a_stopped_run(self):
        run = "insurgency-mapgen-push-66hfj"
        runs = [
            push_run(1, "failure", run, text="ci-stages: stopped after its limit: the run's time limit\n"),
            stage_run(2, "lint", "failure", "ruff: 3 errors\n", run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "infra")

    STOP_LINE = "ci-stages: stopped after its limit: the run's time limit\n"

    def test_a_test_interrupted_by_a_run_stop_is_not_a_failing_test(self):
        run = "insurgency-mapgen-push-66hfj"
        interrupted = "tests/sim/test_calibrate_fit.py::test_the_report_is_identical_for_any_report_chunk_size"
        text = f"E   KeyboardInterrupt\nFAILED {interrupted}\n" + self.STOP_LINE
        runs = [
            push_run(1, "failure", run, text=self.STOP_LINE),
            stage_run(2, "sim", "failure", text, run),
            stage_run(3, "sim-3", "failure", "....\n" + self.STOP_LINE.replace("limit:", "limit (not started):"), run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "slow")

    def title_only_stage(self, id_, name, run):
        r = stage_run(id_, name, "failure", "", run)
        r["output"]["title"] = r["output"]["summary"] = f"{name} failed in 1248s"
        return r

    def test_a_failed_stage_with_only_a_title_has_its_own_infrastructure_reason(self):
        run = "insurgency-mapgen-push-gf4m7"
        runs = [push_run(1, "failure", run), self.title_only_stage(2, "sim-5", run)]
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "infra")
        self.assertEqual(verdict["reason"], "stage report missing (no test result in the stage check run)")

    def test_a_stage_with_a_stop_line_keeps_the_stopped_reason_next_to_a_title_only_one(self):
        run = "insurgency-mapgen-push-gf4m7"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "sim", "failure", "....\nsim stage was killed or crashed\n", run),
        ]
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "infra")
        self.assertEqual(verdict["reason"], "a stage was killed or crashed")
        runs = [push_run(1, "failure", run), stage_run(2, "lint", "failure", "ruff: 3 errors\n", run)]
        self.assertEqual(
            s.master_guard.classify(runs)["reason"], "failed stages show no test result (killed or stopped)"
        )

    def test_the_bug_issue_for_a_repeated_missing_stage_report_names_the_case(self):
        gh = FakeGuardGitHub(
            [self.C], {self.C: [push_run(10, "failure", "run-1"), self.title_only_stage(11, "sim-5", "run-1")]}
        )
        guard, _ = self.guard(gh)
        guard.step()
        gh.runs[self.C] = [push_run(20, "failure", "run-2"), self.title_only_stage(21, "sim-5", "run-2")]
        guard.step()
        body = next(w[2] for w in gh.writes if w[0] == "issue")
        self.assertIn("stage report missing", body)
        self.assertIn("carry no report text", body)

    def test_a_stage_the_docker_client_reports_killed_in_a_stopped_run_is_infrastructure(self):
        run = "insurgency-mapgen-push-66hfj"
        runs = [
            push_run(1, "failure", run, text=self.STOP_LINE),
            stage_run(
                2,
                "sim",
                "failure",
                "....\nci-stages: docker run ended with status 137 (signal 9): the stage, its container or "
                "the docker client was killed or crashed\n",
                run,
            ),
            stage_run(3, "sim-pipeline", "failure", "", run),
        ]
        self.assertEqual(s.master_guard.classify(runs)["kind"], "infra")

    def test_a_named_failure_in_one_stage_is_reverted_while_another_stage_was_stopped_or_never_started(self):
        run = "run-c"
        runs = [
            push_run(1, "failure", run, text=self.STOP_LINE),
            stage_run(2, "unit", "failure", UNIT_FAILED, run),
            stage_run(3, "sim", "failure", "..." + self.STOP_LINE, run),
            stage_run(4, "sim-2", "failure", "....\nsim-2 stage stopped after its hang guard of 1800 s\n", run),
            stage_run(5, "sim-pipeline", "failure", "", run),
        ]
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.C))

    def test_an_older_slow_commit_stays_blameable_for_a_failure_in_a_stage_it_never_ran(self):
        slow = [
            push_run(5, "failure", "run-b", text=self.STOP_LINE),
            stage_run(6, "sim-pipeline", "failure", "", "run-b"),
        ]
        gh = FakeGuardGitHub(
            [self.C, self.B, self.A], {self.C: red(10, "run-c"), self.B: slow, self.A: green(1, "run-a")}
        )
        gh.changes[self.C] = (self.B, ["docs/user/x.md"])
        gh.changes[self.B] = (self.A, ["src/mapgen/sim/walk.py"])
        gh.inputs[self.B] = {"tests/sim/test_walk.py": ["tests/sim/test_walk.py", "src/mapgen/sim/walk.py"]}
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.B))

    def test_a_test_interrupted_by_the_time_limit_is_not_a_failing_test(self):
        run = "insurgency-mapgen-push-ttq7g"
        interrupted = "tests/sim/test_calibrate_fit.py::test_the_report_is_identical_for_any_report_chunk_size"
        text = f"E   KeyboardInterrupt\nFAILED {interrupted}\nsim-slow-2 stage stopped after its hang guard of 1800 s\n"
        runs = [push_run(1, "failure", run)]
        for i, name in enumerate(["unit", "sim", "sim-2", "sim-slow", "sim-slow-2"]):
            runs.append(stage_run(10 + i, name, "failure", text, run))
        self.assertEqual(s.master_guard.classify(runs)["kind"], "slow")

    LONG_ID = "tests/sim/test_level0_stage_rewards.py::test_each_badly_timed_gun_step_costs_the_bad_reload_weight"

    def test_a_hang_guard_stop_reports_to_ci_health_and_never_reverts_for_the_stopped_stage(self):
        run = "insurgency-mapgen-push-kwc54"
        failed = "tests/sim/test_walk.py::test_walk_table_is_symmetric"
        text = (
            f"....\nFAILED {failed} - assert 3 == 4\nFAILED {self.LONG_ID}\n"
            "sim stage stopped after its hang guard of 1800 s\n"
        )
        runs = [push_run(1, "failure", run), stage_run(2, "sim", "failure", text, run)]
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "slow")
        self.assertEqual(verdict["stages"][0]["tests"], [failed, self.LONG_ID])
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(gh)[0].step()
        self.assertEqual([w[0] for w in gh.writes], ["ci-health"])
        self.assertIn(self.LONG_ID, gh.writes[0][2])
        self.assertIn(failed, gh.writes[0][2])

    def test_a_real_failure_in_another_stage_still_reverts_when_a_stage_hit_its_hang_guard(self):
        run = "insurgency-mapgen-push-kwc54"
        stopped = f"....\nFAILED {self.LONG_ID}\nsim stage stopped after its hang guard of 1800 s\n"
        runs = [
            push_run(1, "failure", run),
            stage_run(2, "sim", "failure", stopped, run),
            stage_run(3, "unit", "failure", UNIT_FAILED, run),
        ]
        verdict = s.master_guard.classify(runs)
        self.assertEqual(verdict["kind"], "test")
        self.assertEqual([st["name"] for st in verdict["stages"]], ["unit"])

    def test_a_pytest_summary_without_a_named_test_is_reverted_also_when_another_stage_failed_with_it(self):
        summary = "====== 3 failed, 90 passed in 12.34s ======\nmake: *** Error 1\n"
        alone = FakeGuardGitHub([self.C], {self.C: red(10, "run-c", text=summary)})
        self.guard(alone)[0].step()
        self.assertEqual(alone.writes[0][:2], ("revert", self.C))
        runs = red(10, "run-c", text=summary)
        runs.append(stage_run(14, "sim", "failure", summary, "run-c"))
        for r in runs[1:]:
            r["completed_at"] = "2026-12-05T03:26:46Z" if r["conclusion"] == "failure" else "2026-12-05T03:20:00Z"
        runs[3]["completed_at"] = "2026-12-05T03:26:50Z"
        together = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(together)[0].step()
        self.assertEqual(together.writes[0][:2], ("revert", self.C))

    def test_a_pytest_summary_without_a_named_test_is_reverted_also_when_another_stage_was_time_stopped(self):
        summary = "....F.. [100%]\n====== 3 failed, 90 passed in 12.34s ======\nmake: *** Error 1\n"
        runs = red(10, "run-c", text=summary)
        runs.append(
            stage_run(14, "sim", "failure", "....\nsim stage stopped after its hang guard of 1800 s\n", "run-c")
        )
        for r in runs[1:]:
            r["completed_at"] = "2026-12-05T03:26:46Z" if r["conclusion"] == "failure" else "2026-12-05T03:20:00Z"
        runs[3]["completed_at"] = "2026-12-05T03:26:50Z"
        slow_sibling = FakeGuardGitHub([self.C], {self.C: runs})
        self.guard(slow_sibling)[0].step()
        self.assertEqual(slow_sibling.writes[0][:2], ("revert", self.C))

    def test_failing_tests_finds_a_long_node_id_in_the_last_230_characters_of_a_stage_report(self):
        node = "tests/sim/test_server.py::test_" + "x" * 59
        self.assertEqual(len(node), 90)
        tail = (
            "::: 164s  pytest\nmake: *** [Makefile:75: test-unit-py] Error 1\n"
            "::: peak memory of unit: 1718 MiB\n"
            f"FAILED {node}\n"
        )
        text = "a" * 400 + "\n[...]\n" + tail[-230:]
        self.assertEqual(s.master_guard.failing_tests(text), [node])

    def test_a_sidecar_oom_is_retried_once_and_never_reverted(self):
        runs = [push_run(10, "failure", "insurgency-mapgen-push-o1", text=SIDECAR_OOM)]
        gh = FakeGuardGitHub([self.C], {self.C: runs})
        guard, _ = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual(gh.writes, [("retest", self.C)])
        self.assertIn(("master_guard_retry", {"line": "retrying insurgency-mapgen-push-o1: SidecarOOM"}), self.lines)
        # The retried run fails the same way: no second retry, no revert, one bug issue with both runs.
        runs.append(push_run(11, "failure", "insurgency-mapgen-push-o2", text=SIDECAR_OOM))
        guard.step()
        guard.step()
        self.assertEqual(self.kinds(gh), ["retest", "issue"])
        title, body, labels = gh.writes[1][1:]
        self.assertEqual(labels, ("bug", "ci-health"))
        self.assertIn("insurgency-mapgen-push-o1", body)
        self.assertIn("insurgency-mapgen-push-o2", body)

    def decisions(self):
        return [f["line"] for kind, f in self.lines if kind == "master_guard" and "decision" in f]

    def test_the_retry_is_not_made_when_the_failed_commit_is_no_longer_the_head(self):
        gh = FakeGuardGitHub(
            [self.D, self.C],
            {
                self.D: [push_run(30, None, "run-d", status="in_progress")],
                self.C: [push_run(10, "failure", "run-c", text=SIDECAR_OOM)],
            },
        )
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(gh.writes, [])
        self.assertEqual(state["retried"], {})
        self.assertEqual(self.decisions(), ["run-c: no action: newer head"])

    def test_a_second_infrastructure_failure_files_the_bug_even_when_the_first_run_was_replaced(self):
        gh = FakeGuardGitHub([self.C], {self.C: [push_run(10, "failure", "run-1", text=SIDECAR_OOM)]})
        guard, _ = self.guard(gh)
        guard.step()
        gh.runs[self.C] = [push_run(20, "failure", "run-2", text=SIDECAR_OOM)]  # the retest replaced the check run
        guard.step()
        guard.step()
        self.assertEqual(self.kinds(gh), ["retest", "issue"])
        self.assertEqual(
            self.decisions(),
            [
                "run-1: infrastructure, retry once",
                "run-2: infrastructure twice, file the bug issue",
                "run-2: already handled",
            ],
        )

    def test_every_step_logs_the_newest_run_and_the_decision(self):
        gh = FakeGuardGitHub([self.C], {self.C: [push_run(10, "failure", "run-c", text=SIDECAR_OOM)]})
        guard, _ = self.guard(gh)
        guard.step()
        guard.step()
        gh.runs[self.C] = green(20, "run-g")
        guard.step()
        gh.runs[self.C] = [push_run(30, None, "run-p", status="in_progress")]
        guard.step()
        gh.runs[self.C] = [push_run(40, "cancelled", "run-x")]
        guard.step()
        self.assertEqual(
            self.decisions(),
            [
                "run-c: infrastructure, retry once",
                "run-c: already handled",
                "run-g: no action: success",
                f"{self.C[:10]} (pending): no action: pending",
                "run-x: no action: cancelled",
            ],
        )

    def test_a_test_failure_whose_merge_was_already_reverted_logs_already_handled(self):
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
        guard, _ = self.guard(gh)
        guard.step()
        guard.step()
        self.assertEqual(
            self.decisions(), [f"run-c: test failure, revert {self.C[:10]}", "run-c: no action: waiting for the revert"]
        )
        gh.merged[77] = self.R
        gh.master = [self.R, self.C, self.B]
        gh.runs[self.R] = red(20, "run-r")
        guard.step()  # the revert failed too: the guard stops
        guard.step()
        self.assertEqual(self.decisions()[-1], "-: no action: the guard is stopped")

    def test_the_dry_run_logs_a_decision_when_it_does_nothing(self):
        gh = FakeGuardGitHub([self.C], {self.C: green(10, "run-c")})
        guard, _ = self.guard(gh, dry_run=True)
        guard.step()
        self.assertEqual(self.decisions(), ["run-c: no action: success"])

    def test_a_cancelled_or_running_run_is_neither_retried_nor_reverted(self):
        gh = FakeGuardGitHub(
            [self.D, self.C],
            {self.D: [push_run(30, "cancelled", "run-d")], self.C: [push_run(10, None, "run-c", status="in_progress")]},
        )
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes, [])

    def test_a_red_run_after_a_revert_stops_the_guard_and_asks_the_operator(self):
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
        guard, state = self.guard(gh)
        guard.step()
        gh.merged[77] = self.R
        gh.master = [self.R, self.C, self.B]
        gh.runs[self.R] = red(20, "run-r")
        guard.step()
        issues = [w for w in gh.writes if w[0] == "issue"]
        self.assertEqual(len(issues), 1)
        self.assertIn("needs-human", issues[0][3])
        self.assertIn("run-c", issues[0][2])
        self.assertIn("run-r", issues[0][2])
        self.assertTrue(state["stopped"])
        before = len(gh.writes)
        guard.step()  # stopped: the red master is not reverted again
        self.assertEqual(len(gh.writes), before)
        self.assertEqual([w for w in gh.writes if w[0] == "revert"], [gh.writes[0]])

    OTHER_FAILED = "FAILED tests/sim/test_other.py::test_other - assert 1 == 2\n====== 1 failed in 1s ======\n"

    def reverted_then(self, judging, newer=None):
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
        guard, state = self.guard(gh)
        guard.step()
        gh.merged[77] = self.R
        gh.runs[self.R] = judging
        gh.master = [self.R, self.C, self.B]
        if newer:
            gh.master = [self.D, *gh.master]
            gh.runs[self.D] = newer
        guard.step()
        return gh, state

    def test_a_revert_whose_run_fails_only_other_tests_is_not_a_stop(self):
        gh, state = self.reverted_then(red(20, "run-r", text=self.OTHER_FAILED))
        self.assertNotIn("stopped", state)
        self.assertEqual([w for w in gh.writes if w[0] == "issue"], [])
        self.assertEqual([r["pr"] for r in state["history"]], [77])

    def test_a_revert_whose_run_fails_other_tests_is_handled_as_a_new_red_run(self):
        gh, state = self.reverted_then(red(20, "run-r", text=self.OTHER_FAILED))
        self.assertIn("run-r:", self.decisions()[-1])
        self.assertNotIn("stopped", state)

    def test_a_revert_whose_run_fails_the_same_test_again_but_a_newer_run_passed_is_not_a_stop(self):
        gh, state = self.reverted_then(red(20, "run-r"), green(30, "run-d"))
        self.assertNotIn("stopped", state)
        self.assertEqual([w for w in gh.writes if w[0] == "issue"], [])

    def test_a_revert_whose_run_fails_the_same_test_again_and_a_newer_run_failed_still_stops(self):
        gh, state = self.reverted_then(red(20, "run-r"), red(30, "run-d", text=self.OTHER_FAILED))
        self.assertTrue(state["stopped"])
        self.assertEqual(len([w for w in gh.writes if w[0] == "issue"]), 1)

    def superseded(self, n, run):
        return [
            push_run(n, "success", run),
            stage_run(n + 1, "unit", "skipped", "superseded: a newer commit took over", run),
        ]

    def reverted_with_superseded_run(self):
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: green(1, "run-b")})
        guard, state = self.guard(gh)
        guard.step()
        gh.merged[77] = self.R
        gh.master = [self.D, self.R, self.C, self.B]
        gh.runs[self.R] = self.superseded(20, "run-r")
        return gh, guard, state

    def test_a_revert_whose_run_was_superseded_is_judged_by_the_next_finished_master_run(self):
        gh, guard, state = self.reverted_with_superseded_run()
        gh.runs[self.D] = green(30, "run-d")
        guard.step()
        self.assertIsNone(state["revert"])
        self.assertEqual([r["pr"] for r in state["history"]], [77])
        self.assertNotIn("waiting for the revert", self.decisions()[-1])

    def test_a_failed_run_after_a_superseded_revert_run_stops_the_guard(self):
        gh, guard, state = self.reverted_with_superseded_run()
        gh.runs[self.D] = red(30, "run-d")
        guard.step()
        self.assertEqual([w[0] for w in gh.writes if w[0] == "issue"], ["issue"])
        self.assertTrue(state["stopped"])

    def test_a_superseded_revert_run_with_no_finished_newer_run_still_waits(self):
        gh, guard, state = self.reverted_with_superseded_run()
        gh.runs[self.D] = [push_run(30, None, "run-d", status="in_progress")]
        guard.step()
        self.assertTrue(state["revert"])

    def test_a_pending_revert_run_with_a_finished_newer_run_still_waits(self):
        gh, guard, state = self.reverted_with_superseded_run()
        gh.runs[self.R] = [push_run(20, None, "run-r", status="in_progress")]
        gh.runs[self.D] = green(30, "run-d")
        guard.step()
        self.assertTrue(state["revert"])

    def test_a_commit_with_no_run_between_the_revert_and_a_finished_run_does_not_block_the_wait(self):
        gh, guard, state = self.reverted_with_superseded_run()
        gh.master = [self.A, self.D, self.R, self.C, self.B]
        gh.runs[self.D] = []  # superseded before its push run existed
        gh.runs[self.A] = red(30, "run-a")
        guard.step()
        self.assertTrue(state["stopped"])

    def test_the_wait_for_a_revert_run_ends_after_the_time_limit_with_a_log_line(self):
        gh, guard, state = self.reverted_with_superseded_run()
        now = [1000.0]
        guard, _ = self.guard(gh, state, clock=lambda: now[0])
        gh.runs[self.D] = [push_run(30, None, "run-d", status="in_progress")]
        guard.step()
        self.assertTrue(state["revert"])
        now[0] += s.master_guard.REVERT_WAIT_SECONDS
        guard.step()
        self.assertTrue(state["revert"])  # exactly the limit still waits
        now[0] += 1
        guard.step()
        self.assertIsNone(state["revert"])
        self.assertTrue(any("gave up waiting" in f.get("action", "") for _, f in self.lines))

    def not_tied(self, parent_runs):
        """Master [C, B]: C fails a sim test, C changed only docs and a report module, and B's runs are
        `parent_runs`."""
        gh = FakeGuardGitHub([self.C, self.B], {self.C: red(10, "run-c"), self.B: parent_runs})
        gh.changes[self.C] = (self.B, ["docs/user/x.md", "src/mapgen/report/dashboard.py"])
        gh.changes[self.B] = (None, ["docs/user/z.md"])
        return gh

    def flaky_issues(self, gh):
        return [w for w in gh.writes if w[0] == "issue" and w[1].startswith("flaky test: ")]

    def infra_row(self, b_changed):
        """Master [C, B, A]: C fails a sim test, B died of infrastructure, A is green."""
        gh = FakeGuardGitHub(
            [self.C, self.B, self.A],
            {self.C: red(10, "run-c"), self.B: [push_run(5, "failure", "run-b")], self.A: green(1, "run-a")},
        )
        gh.changes[self.C] = (self.B, ["docs/user/x.md"])
        gh.changes[self.B] = (self.A, [b_changed])
        gh.inputs[self.B] = {"tests/sim/test_walk.py": ["tests/sim/test_walk.py", "src/mapgen/sim/walk.py"]}
        return gh

    def test_an_infrastructure_failed_commit_that_changed_a_test_input_is_the_culprit(self):
        gh = self.infra_row("src/mapgen/sim/walk.py")
        self.guard(gh)[0].step()
        self.assertEqual(gh.writes[0][:2], ("revert", self.B))
        self.assertEqual(self.flaky_issues(gh), [])

    def test_an_infrastructure_failed_commit_that_changed_no_test_input_is_passed_over_and_listed(self):
        gh = self.infra_row("docs/user/z.md")
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh), ["issue"])
        self.assertEqual(
            self.decisions(),
            [
                f"run-c: test failure not tied to {self.C[:10]}, no revert "
                f"(infrastructure-failed commits: {self.B[:10]})"
            ],
        )

    def test_a_failing_test_outside_the_merge_with_no_passing_parent_run_is_not_reverted(self):
        gh = self.not_tied([push_run(1, "cancelled", "run-b")])
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue"])
        self.assertEqual(
            self.decisions(),
            [f"run-c: test failure not tied to {self.C[:10]}, no revert (cancelled commits: {self.B[:10]})"],
        )
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue"])

    def test_a_failing_test_whose_import_closure_holds_a_changed_file_is_reverted(self):
        gh = self.not_tied(green(1, "run-b"))
        gh.inputs[self.C] = {"tests/sim/test_walk.py": ["tests/sim/test_walk.py", "src/mapgen/report/dashboard.py"]}
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh), ["revert", "arm", "reopen", "status"])
        self.assertIn((self.C, ("tests/sim/test_walk.py",)), gh.inputs_asked)

    def test_a_merge_that_deletes_a_module_the_test_imported_is_reverted(self):
        gh = self.not_tied(green(1, "run-b"))
        gh.inputs[self.B] = {"tests/sim/test_walk.py": ["tests/sim/test_walk.py", "src/mapgen/report/dashboard.py"]}
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh)[0], "revert")

    def test_a_changed_lock_file_or_named_data_file_ties_the_test(self):
        for changed in ("uv.lock", "tests/fixtures/walk/table.json"):
            gh = self.not_tied(green(1, "run-b"))
            gh.changes[self.C] = (self.B, [changed])
            gh.inputs[self.C] = {"tests/sim/test_walk.py": ["tests/sim/test_walk.py", changed]}
            self.guard(gh)[0].step()
            self.assertEqual(self.kinds(gh)[0], "revert", changed)

    def test_a_failing_test_that_passed_on_the_parent_run_but_imports_no_changed_file_files_a_flaky_issue(self):
        gh = self.not_tied(green(1, "run-b"))
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue"])
        _, title, body, labels = gh.writes[0]
        self.assertEqual(title, "flaky test: tests/sim/test_walk.py::test_walk_table_is_symmetric")
        self.assertEqual(labels, ("bug",))
        self.assertIn(self.C[:10], body)
        self.assertIn("stage: `unit`", body)
        self.assertIn(DASH + "run-c", body)
        self.assertEqual(state["handled"][self.C], "not-tied")

    def test_a_second_failure_of_the_same_unrelated_test_comments_on_its_open_issue(self):
        gh = self.not_tied(green(1, "run-b"))
        opened: dict = {}

        def file_or_update_issue(title, body, labels):
            gh.writes.append(("comment" if title in opened else "issue", title, body, tuple(labels)))
            opened.setdefault(title, len(opened) + 1)

        gh.file_or_update_issue = file_or_update_issue
        guard, state = self.guard(gh)
        guard.step()
        # C's run passes on a retry, then a later merge D fails the same test again.
        gh.runs[self.C] = green(10, "run-c2")
        gh.master = [self.D, self.C, self.B]
        gh.runs[self.D] = red(30, "run-d")
        gh.changes[self.D] = (self.C, ["docs/user/y.md"])
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue", "comment"])
        self.assertEqual(gh.writes[0][1], gh.writes[1][1])
        self.assertIn(self.D[:10], gh.writes[1][2])
        self.assertIn(DASH + "run-d", gh.writes[1][2])

    def memory_test_failure(self, changed):
        """A merge changes `changed`, then a memory test of the calibration package fails on master's run after
        passing on the parent's run. The closure is the real one at that merge: the calibration module imports
        the stock policy, which imports the scripted policy, which imports the motor model."""
        node = "tests/sim/test_calibrate_emd.py::test_large_grids_stay_within_a_memory_bound"
        report = f"FAILED {node} - AssertionError: peak 812 MiB\n====== 1 failed, 640 passed in 291.07s ======\n"
        gh = FakeGuardGitHub(
            [self.C, self.B],
            {
                self.C: red(10, "insurgency-mapgen-push-df779", stage="sim", text=report),
                self.B: green(1, "insurgency-mapgen-push-b1"),
            },
        )
        gh.prs[self.C] = {"number": 1746, "title": "feat(sim): the slide", "body": "Fixes #1742\n"}
        gh.changes[self.C] = (self.B, changed)
        closure = [
            "src/mapgen/__init__.py",
            "src/mapgen/sim/__init__.py",
            "src/mapgen/sim/calibrate.py",
            "src/mapgen/sim/jaxmotor.py",
            "src/mapgen/sim/jaxscripted.py",
            "src/mapgen/sim/jaxstock.py",
            "tests/conftest.py",
            "tests/sim/test_calibrate_emd.py",
            "uv.lock",
        ]
        gh.inputs = {sha: {"tests/sim/test_calibrate_emd.py": closure} for sha in (self.C, self.B)}
        return gh, node

    def test_a_flaky_failure_after_a_merge_outside_its_imports_is_not_reverted(self):
        slide = [
            "docs/dev/sim-trainer.md",
            "src/mapgen/sim/features.py",
            "src/mapgen/sim/level0env.py",
            "src/mapgen/sim/trainer.py",
            "tests/sim/test_slide.py",
        ]
        gh, node = self.memory_test_failure(slide)
        guard, state = self.guard(gh)
        guard.step()
        self.assertEqual(self.kinds(gh), ["issue"])
        self.assertEqual(gh.writes[0][1], f"flaky test: {node}")
        self.assertIn("stage: `sim`", gh.writes[0][2])
        self.assertIsNone(state.get("revert"))

    def test_a_merge_that_changed_a_module_the_failing_test_imports_indirectly_is_reverted(self):
        gh, _ = self.memory_test_failure(
            ["src/mapgen/sim/jaxmotor.py", "src/mapgen/sim/trainer.py", "tests/sim/test_slide.py"]
        )
        self.guard(gh)[0].step()
        self.assertEqual(self.kinds(gh), ["revert", "arm", "reopen", "status"])
        self.assertEqual(gh.writes[2][1], 1742)

    def test_dry_run_logs_the_revert_and_writes_nothing(self):
        gh = FakeGuardGitHub([self.C], {self.C: red(10, "run-c")})
        guard, _ = self.guard(gh, dry_run=True)
        guard.step()
        self.assertEqual(gh.writes, [])
        actions = [f["action"] for kind, f in self.lines if kind == "master_guard" and "action" in f]
        self.assertIn(f"open a revert PR for {self.C[:10]}", actions)
        self.assertIn("reopen #42", actions)


class QueueWatchTest(unittest.TestCase):
    """Master push runs that wait (check run `queued`) while one runs."""

    def watch(self, waiting, running=True):
        shas = [f"{i:040x}" for i in range(waiting + 1)]
        runs = {}
        for i in range(waiting):
            run = f"insurgency-mapgen-push-w{i}"
            runs[shas[i]] = [dict(push_run(1, None, run, status="queued"), started_at=f"2026-12-06T11:0{i}:00Z")]
        if running:
            runs[shas[waiting]] = [push_run(1, None, "insurgency-mapgen-push-run", status="in_progress")]
        self.gh = FakeGuardGitHub(shas, runs)
        self.filed = []
        self.gh.file_or_update_issue = lambda title, body, labels, milestone=None: self.filed.append(
            (title, body, labels, milestone)
        )
        self.state = {}
        return s.stage_watch.StageWatch(
            self.gh, self.state, {}, lambda kind, **f: None, lambda: ("Phase 4", 4), lambda: WATCH_NOW
        )

    def test_three_waiting_runs_are_reported_with_the_running_one(self):
        self.watch(3).step()
        self.assertEqual(len(self.filed), 1)
        title, body, labels, _ = self.filed[0]
        self.assertEqual(title, s.stage_watch.QUEUE_ISSUE_TITLE)
        self.assertIn("ci-health", labels)
        for i in range(3):
            self.assertIn(f"insurgency-mapgen-push-w{i}", body)
            self.assertIn(f"{i:040x}"[:10], body)
            self.assertIn(f"2026-12-06T11:0{i}:00Z", body)
        self.assertIn("insurgency-mapgen-push-run", body)

    def test_two_waiting_runs_report_nothing(self):
        self.watch(2).step()
        self.assertEqual(self.filed, [])

    def test_the_same_waiting_runs_are_reported_once(self):
        w = self.watch(3)
        w.step()
        w.step()
        self.assertEqual(len(self.filed), 1)

    def test_a_new_pile_up_is_reported_again_after_the_queue_drained(self):
        w = self.watch(3)
        piled = self.gh.runs
        w.step()
        self.gh.runs = {}
        w.step()
        self.gh.runs = piled
        w.step()
        self.assertEqual(len(self.filed), 2)


class RetestCommentTest(unittest.TestCase):
    def test_the_master_retry_names_no_run_because_a_named_run_starts_nothing(self):
        recorded = (Path(__file__).parent / "fixtures" / "pac_retest_names_a_pull_request_run.txt").read_text()
        self.assertIn("cannot find the targeted pipelinerun insurgency-mapgen-push in this repository", recorded)
        calls = []
        gh = s.GitHub({"repo": "o/r"})
        gh._gh = lambda *args, **kw: calls.append(args) or ""
        gh.retest_commit("c" * 40)
        self.assertEqual(
            calls, [("api", "-X", "POST", f"repos/o/r/commits/{'c' * 40}/comments", "-f", "body=/retest branch:master")]
        )


# Stage watch ----------------------------------------------------------------

WATCH_NOW = dt.datetime(2026, 12, 6, 12, 0, tzinfo=dt.timezone.utc)


def watch_run(sha_n, hours_ago, stages, text=""):
    """Check runs of one finished master push run; `stages` maps a stage to its seconds."""
    done = (WATCH_NOW - dt.timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    run = f"insurgency-mapgen-push-{sha_n}"
    runs = [dict(push_run(1, "success", run), completed_at=done)]
    for i, (name, secs) in enumerate(stages.items()):
        table = f"::: stage-table: {name} wall {secs} s, cpu 1.0 s, peak 700 MiB, queued 0 s\n"
        check = stage_run(10 + i, name, "success", text if name == "unit" else table, run)
        check["output"]["title"] = f"{name} passed in {secs}s"
        runs.append(check)
    return runs


class StageWatchTest(unittest.TestCase):
    def watch(self, times, state=None, dry_run=False, gap=12, **extra):
        """`times` lists (unit seconds, sim seconds) of master runs, newest first, `gap` hours apart (the newest 1 h old)."""
        shas = [f"{i:040x}" for i in range(len(times))]
        runs = {
            sha: watch_run(i, 1 + gap * i, {"unit": u, "sim": m}, **extra)
            for i, (sha, (u, m)) in enumerate(zip(shas, times))
        }
        self.gh = FakeGuardGitHub(shas, runs)
        self.filed = []
        self.gh.file_or_update_issue = lambda title, body, labels, milestone=None: self.filed.append(
            (title, body, labels, milestone)
        )
        self.lines = []
        state = {} if state is None else state
        w = s.stage_watch.StageWatch(
            self.gh,
            state,
            {},
            lambda kind, **f: self.lines.append(f.get("line")),
            lambda: ("Phase 4", 4),
            lambda: WATCH_NOW,
            dry_run=dry_run,
        )
        return w, state

    def test_superseded_runs_are_left_out_of_stage_times(self):
        runs = watch_run(0, 1, {"unit": 900})
        for r in runs[1:]:
            r["conclusion"] = "skipped"
            r["output"]["title"] = "unit skipped"
            r["output"]["text"] = "superseded: superseded by abc"
        self.assertIsNone(s.stage_watch.stage_times(runs))

    def test_slow_stage_is_found_when_the_newest_runs_are_superseded(self):
        w, _ = self.watch([(100, 1710)] * 5)
        shas = [f"{i:040x}" for i in range(10)]
        runs = {}
        for i, sha in enumerate(shas):
            full = watch_run(i, 1 + 12 * i, {"unit": 100, "sim": 1710})
            if i < 5:
                for r in full[1:]:
                    r["conclusion"] = "skipped"
                    r["output"]["title"] = r["name"].removeprefix(s.stage_watch.STAGE_PREFIX) + " skipped"
            runs[sha] = full
        self.gh.master, self.gh.runs = shas, runs
        w.step()
        self.assertEqual(len(self.filed), 1)
        self.assertIn("Stage `sim`: median 1710 s", self.filed[0][1])

    def test_a_selective_stage_is_not_compared_with_full_stage_times(self):
        w, _ = self.watch([(100, 1710)] * 5, text="")
        for sha in w.gh.master:
            for r in w.gh.runs[sha]:
                if r["name"] == "stage: sim":
                    r["output"]["text"] = "::: fast-lane: selective since abc"
        w.step()
        self.assertEqual(self.filed, [])

    def test_a_full_stage_over_the_limit_is_still_reported_beside_a_selective_one(self):
        w, _ = self.watch([(100, 1710)] * 5)
        w.step()
        self.assertEqual(len(self.filed), 1)

    def test_the_time_a_stage_waited_for_the_others_is_not_its_own_time(self):
        table = "::: stage-table: unit wall 900 s, cpu 350.5 s, peak 700 MiB, queued {} s\n"
        w, _ = self.watch([(902, 100)] * 5, text=table.format(602))
        w.step()
        self.assertEqual(self.filed, [])
        w, _ = self.watch([(902, 100)] * 5, text=table.format(601))
        w.step()
        self.assertIn("Stage `unit`: median 301 s (over 300 s)", self.filed[0][1])

    def test_a_stage_that_queues_is_left_out_while_its_wait_is_unknown(self):
        w, _ = self.watch([(100, 6000)] * 5)
        for runs in self.gh.runs.values():
            for check in runs:
                if check["name"] == "stage: sim":
                    check["output"]["text"] = ""
        w.step()
        self.assertEqual(self.filed, [])

    def test_a_simulator_stage_has_the_limit_of_a_stage_that_runs_every_90_minutes(self):
        w, _ = self.watch([(100, 1500)] * 5)
        w.step()
        self.assertEqual(self.filed, [])
        w, _ = self.watch([(100, 1501)] * 5)
        w.step()
        self.assertIn("Stage `sim`: median 1501 s (over 1500 s)", self.filed[0][1])

    def test_times_read_before_the_wait_was_taken_off_are_read_again(self):
        old = {f"{i:040x}": {"at": "2026-01-01T00:00:00Z", "stages": {"unit": 9000}} for i in range(5)}
        w, state = self.watch([(100, 100)] * 5, state={"runs": old})
        w.step()
        self.assertEqual(self.filed, [])
        self.assertNotIn("runs", state)

    def test_a_median_of_exactly_300_seconds_is_not_slow(self):
        w, _ = self.watch([(300, 100)] * 5)
        w.step()
        self.assertEqual(self.filed, [])

    def test_a_median_of_301_seconds_is_reported_with_its_times_and_labels(self):
        w, _ = self.watch([(301, 100), (500, 100), (301, 100), (100, 100), (400, 100)])
        w.step()
        self.assertEqual(len(self.filed), 1)
        title, body, labels, milestone = self.filed[0]
        self.assertEqual(title, s.stage_watch.ISSUE_TITLE)
        self.assertIn("Stage `unit`: median 301 s", body)
        self.assertIn("301 s, 500 s, 301 s, 100 s, 400 s", body)
        self.assertEqual(labels, ["ci-health", "health", "status:todo", "area:build", "phase:4"])
        self.assertEqual(milestone, "Phase 4")

    def test_the_median_not_one_slow_run_decides(self):
        w, _ = self.watch([(900, 100), (100, 100), (100, 100), (100, 100), (100, 100)])
        w.step()
        self.assertEqual(self.filed, [])

    def test_growth_of_20_percent_over_the_seven_day_baseline_is_reported(self):
        w, _ = self.watch([(120, 100)] * 5 + [(100, 100)] * 3)
        w.step()
        self.assertEqual(len(self.filed), 1)
        self.assertIn("baseline median: 100 s", self.filed[0][1])

    def test_growth_of_under_20_percent_is_not_reported(self):
        w, _ = self.watch([(119, 100)] * 5 + [(100, 100)] * 3)
        w.step()
        self.assertEqual(self.filed, [])

    def test_runs_older_than_seven_days_are_not_the_baseline(self):
        w, _ = self.watch([(120, 100)] * 5 + [(100, 100)] * 2 + [(50, 100)] * 3, gap=24)
        w.step()  # the baseline has 2 runs in range (the 50 s runs are 8+ days old): too few, no growth check
        self.assertEqual(self.filed, [])

    def test_fewer_than_five_runs_report_nothing(self):
        w, _ = self.watch([(900, 100)] * 4)
        w.step()
        self.assertEqual(self.filed, [])

    def test_a_run_is_checked_once(self):
        w, state = self.watch([(400, 100)] * 5)
        w.step()
        w.step()
        self.assertEqual(len(self.filed), 1)
        self.assertIn("already checked", self.lines[-1])

    def test_a_new_run_reports_again_to_the_same_issue_title(self):
        w, state = self.watch([(400, 100)] * 6)
        state["reported"] = f"{1:040x}"
        w.step()
        self.assertEqual([f[0] for f in self.filed], [s.stage_watch.ISSUE_TITLE])

    def test_the_slowest_tests_of_the_newest_run_are_listed(self):
        text = "slowest 10 durations\n8.62s call     tests/a/test_x.py::test_slow\n1.50s setup    tests/a/test_x.py::test_fast\n"
        w, _ = self.watch([(400, 100)] * 5, text=text)
        w.step()
        body = self.filed[0][1]
        self.assertLess(body.index("test_slow"), body.index("test_fast"))
        self.assertIn("8.62 s", body)

    def test_a_dry_run_logs_and_files_nothing(self):
        w, _ = self.watch([(400, 100)] * 5, dry_run=True)
        w.step()
        self.assertEqual(self.filed, [])
        self.assertIn("slow stage unit", self.lines[-1])

    def test_failed_stages_do_not_count_as_times(self):
        w, _ = self.watch([(400, 100)] * 5)
        for runs in self.gh.runs.values():
            for r in runs:
                if r["name"] == "stage: unit":
                    r["output"]["title"] = "unit failed in 400s"
        w.step()
        self.assertEqual(self.filed, [])


class StagePeakWatchTest(unittest.TestCase):
    """Peak memory growth of a stage and SidecarOOM runs."""

    def watch(self, peaks, oom_at=None):
        """`peaks` lists the unit stage peak in MiB of master runs, newest first, 12 hours apart."""
        shas = [f"{i:040x}" for i in range(len(peaks))]
        runs = {}
        for i, (sha, peak) in enumerate(zip(shas, peaks)):
            runs[sha] = watch_run(i, 1 + 12 * i, {"unit": 100}, text=f"::: peak memory of unit: {peak} MiB\n")
            if i == oom_at:
                runs[sha][0]["output"]["text"] = "sidecar-dind: SidecarOOM"
        self.gh = FakeGuardGitHub(shas, runs)
        self.filed = []
        self.gh.file_or_update_issue = lambda title, body, labels, milestone=None: self.filed.append(
            (title, body, labels, milestone)
        )
        self.state = {}
        return s.stage_watch.StageWatch(
            self.gh, self.state, {}, lambda kind, **f: None, lambda: ("Phase 4", 4), lambda: WATCH_NOW
        )

    def test_a_median_peak_20_percent_over_the_baseline_is_reported(self):
        self.watch([1200] * 5 + [1000] * 3).step()
        self.assertEqual(len(self.filed), 1)
        self.assertIn("Stage `unit`: median peak memory 1200 MiB", self.filed[0][1])
        self.assertIn("baseline median: 1000 MiB", self.filed[0][1])

    def test_a_median_peak_under_20_percent_over_the_baseline_is_not_reported(self):
        self.watch([1199] * 5 + [1000] * 3).step()
        self.assertEqual(self.filed, [])

    def test_a_run_killed_by_sidecar_oom_is_reported_once(self):
        w = self.watch([1000] * 3, oom_at=1)
        w.step()
        w.step()
        self.assertEqual([f[0] for f in self.filed], [s.stage_watch.OOM_ISSUE_TITLE])
        self.assertIn(f"{1:040x}"[:10], self.filed[0][1])


class SchedulerCodeChangeTest(unittest.TestCase):
    setUp = SchedulerTest.setUp
    tearDown = SchedulerTest.tearDown

    def test_only_a_change_to_a_loaded_file_asks_for_a_restart(self):
        code = self.repo / "code"
        shutil.copytree(s.SCRIPT.parent, code, ignore=shutil.ignore_patterns("__pycache__", "fixtures"))
        self.sched.code_dir = code
        self.assertFalse(self.sched.code_changed())
        for name in ("precheck.py", "speed-report.py", "master-sim_test.py", "new.py"):
            (code / name).write_text("a = 1\n")
        self.assertFalse(self.sched.code_changed())
        for name in ("scheduler.py", "master_guard.py", "master_push_runs.py", "master_sim_guard.py", "stage_watch.py"):
            before = (code / name).read_text()
            (code / name).write_text(before + "a = 1\n")
            self.assertTrue(self.sched.code_changed(), name)
            (code / name).write_text(before)
            self.assertFalse(self.sched.code_changed(), name)


class SchedulerMasterGuardTest(unittest.TestCase):
    setUp = SchedulerTest.setUp
    tearDown = SchedulerTest.tearDown

    def test_guard_resume_file_restarts_a_stopped_guard(self):
        (self.repo / ".pm").mkdir(exist_ok=True)
        flag = self.repo / ".pm" / "GUARD_RESUME"
        flag.touch()
        self.sched.state["master_guard"] = {"stopped": {"revert_pr": 5, "run": "r1"}, "handled": ["a"]}
        self.sched.resume_guard()
        self.assertNotIn("stopped", self.sched.state["master_guard"])
        self.assertEqual(self.sched.state["master_guard"]["handled"], ["a"])
        self.assertFalse(flag.exists())
        saved = json.loads(self.sched.state_path.read_text())
        self.assertNotIn("stopped", saved["master_guard"])
        self.assertEqual(self.sched.out.getvalue().count("guard resumed by .pm/GUARD_RESUME"), 1)

    def test_guard_resume_file_leaves_a_running_guard_alone(self):
        (self.repo / ".pm").mkdir(exist_ok=True)
        flag = self.repo / ".pm" / "GUARD_RESUME"
        flag.touch()
        self.sched.state["master_guard"] = {"handled": ["a"]}
        self.sched.resume_guard()
        self.assertEqual(self.sched.state["master_guard"], {"handled": ["a"]})
        self.assertFalse(flag.exists())
        self.assertNotIn("guard resumed", self.sched.out.getvalue())

    def test_a_simulator_failure_of_the_push_run_becomes_one_issue(self):
        filed = []

        class Guard:
            def __init__(self, runs, *_, **__):
                self.runs = runs

            def step(self):
                if isinstance(self.runs, s.master_push_runs.PushRuns):
                    self.runs.reports["r1"] = "text"

        def file(title, body, labels):
            filed.append((title, body))
            if len(filed) == 1:
                raise RuntimeError("GitHub is down")

        self.sched.once = True
        with (
            mock.patch.object(s.master_guard, "MasterGuard", Guard),
            mock.patch.object(self.sched.github, "file_or_update_issue", file, create=True),
        ):
            for _ in range(3):
                self.sched.guard_master()
        self.assertEqual(filed, [(s.master_push_runs.TITLE, "text")] * 2)

    def test_a_simulator_failure_below_what_the_guard_reads_is_still_reported(self):
        read = []

        class Port:
            def master_commits(self, count):
                return ["new", "old"][:count]

            def commit_check_runs(self, sha):
                read.append(sha)
                return []

        self.sched.once = True
        with (
            mock.patch.object(s, "GuardPort", lambda *_: Port()),
            mock.patch.object(s.master_guard, "MasterGuard", mock.Mock()),
        ):
            self.sched.guard_master()
            self.assertEqual(read, ["new", "old"])
            self.sched.guard_master()
            self.assertEqual(read, ["new", "old"])  # not again before SIM_SCAN_S

    def test_the_simulator_guard_steps_only_when_switched_on_and_never_beside_an_open_revert(self):
        stepped = []

        class Guard:
            name = "push"

            def __init__(self, _gh, state, *_, **__):
                self.state = state

            def step(self):
                stepped.append(self.name)
                handled = self.state.setdefault("handled", {})
                handled[self.name] = "reverted"
                handled[self.name + " failed"] = "revert-failed"
                handled[self.name + " flaky"] = "not-tied"
                handled[self.name + " infra"] = "infra-bug"

        class SimGuard(Guard):
            name = "sim"

            def __init__(self, _gh, _folder, _repo, state, *_, **__):
                self.state = state

        self.sched.once = True
        with (
            mock.patch.object(s.master_guard, "MasterGuard", Guard),
            mock.patch.object(s.master_sim_guard, "SimGuard", SimGuard),
        ):
            self.sched.guard_master()
            self.sched.cfg["master_sim"] = {**self.sched.cfg["master_sim"], "guard": True}
            self.sched.guard_master()
            self.assertEqual(stepped, ["push", "push", "sim"])
            self.sched.guard_master()
            for name, mine, other in (("master_guard", "push", "sim"), ("master_guard_sim", "sim", "push")):
                shared = {mine, f"{mine} failed", f"{mine} flaky", f"{mine} infra", other, f"{other} failed"}
                self.assertEqual(set(self.sched.state[name]["handled"]), shared)
            for owner, expected in (("master_guard", ["push"]), ("master_guard_sim", ["sim"])):
                stepped.clear()
                self.sched.state[owner]["revert"] = {"pr": 5}
                self.sched.guard_master()
                self.assertEqual(stepped, expected)
                self.sched.state[owner]["revert"] = None

    def test_the_simulator_guard_reads_the_results_of_the_step_that_starts_the_runs(self):
        results = self.sched.pm / "master-sim" / "results"
        results.mkdir(parents=True)
        (results / "abc.json").write_text('{"commit": "abc", "state": "success", "files": {}}')
        found = []
        self.sched.once = True
        self.sched.cfg["master_sim"] = {**self.sched.cfg["master_sim"], "guard": True}
        with (
            mock.patch.object(s.master_guard.MasterGuard, "step"),
            mock.patch.object(s.master_sim_guard.SimGuard, "step", lambda guard: found.append(guard._result("abc"))),
        ):
            self.sched.guard_master()
        self.assertEqual([r["commit"] for r in found], ["abc"])

    def test_the_resume_file_restarts_the_simulator_guard_too(self):
        (self.repo / ".pm").mkdir(exist_ok=True)
        (self.repo / ".pm" / "GUARD_RESUME").touch()
        self.sched.state["master_guard_sim"] = {"stopped": {"revert_pr": 5, "run": "r1"}}
        self.sched.resume_guard()
        self.assertNotIn("stopped", self.sched.state["master_guard_sim"])

    def test_a_stopped_guard_stays_stopped_without_the_resume_file(self):
        stopped = {"revert_pr": 5, "run": "r1"}
        self.sched.state["master_guard"] = {"stopped": stopped}
        self.sched.resume_guard()
        self.assertEqual(self.sched.state["master_guard"]["stopped"], stopped)

    def test_the_resume_file_is_read_on_every_poll(self):
        self.sched.state["master_guard"] = {"stopped": {"revert_pr": 5, "run": "r1"}}
        self.gh.snap = snap()
        (self.repo / ".pm").mkdir(exist_ok=True)
        (self.repo / ".pm" / "GUARD_RESUME").touch()
        self.sched.poll()
        self.assertNotIn("stopped", self.sched.state["master_guard"])

    def test_the_dry_run_flag_reverts_nothing_on_a_red_master(self):
        self.sched.master_guard_dry_run = True
        self.gh.snap = snap()
        self.gh.master = ["c" * 40]
        self.gh.check_runs = {"c" * 40: red(10, "insurgency-mapgen-push-x1")}
        self.sched.open_revert_pr = lambda *a: self.fail("dry run opened a revert PR")
        self.sched.test_inputs = lambda sha, tests: {t: [t] for t in tests}
        self.sched.poll()
        self.assertEqual(self.gh.writes, [])
        self.assertIn("open a revert PR for cccccccccc", self.sched.out.getvalue())

    def test_a_single_poll_runs_the_guard_even_when_it_ran_a_moment_ago(self):
        self.sched.master_guard_dry_run = True
        self.sched.once = True
        self.sched.state["housekeeping"]["master_guard"] = s.iso(s.now_utc())
        self.gh.snap = snap()
        self.gh.master = ["c" * 40]
        self.gh.check_runs = {"c" * 40: green(10, "insurgency-mapgen-push-g1")}
        self.sched.poll()
        self.assertIn("insurgency-mapgen-push-g1: no action: success", self.sched.out.getvalue())

    def test_the_revert_lands_on_a_branch_never_on_master(self):
        (self.repo / "x.txt").write_text("broken\n")
        git("add", "x.txt", cwd=self.repo)
        git("commit", "-q", "-m", "feat(x): break it", cwd=self.repo)
        git("push", "-q", "origin", "HEAD:master", cwd=self.repo)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, capture_output=True, text=True).stdout.strip()
        opened = []
        self.gh.create_pr = lambda branch, title, body: opened.append((branch, title)) or 77
        pr_n, head = self.sched.open_revert_pr(sha, "revert: feat(x): break it", "body")
        self.assertEqual((pr_n, opened), (77, [(f"revert/auto-{sha[:10]}-master", "revert: feat(x): break it")]))
        origin = self.repo.parent / "origin.git"
        master = subprocess.run(
            ["git", "rev-parse", "master"], cwd=origin, capture_output=True, text=True
        ).stdout.strip()
        self.assertEqual(master, sha)
        tree = subprocess.run(
            ["git", "ls-tree", "--name-only", head], cwd=origin, capture_output=True, text=True
        ).stdout
        self.assertNotIn("x.txt", tree)
        self.assertFalse((self.repo / ".claude" / "worktrees" / f"revert-{sha[:10]}").exists())

    def test_test_inputs_reads_the_import_closure_on_the_commit_not_the_working_tree(self):
        files = {
            "tests/__init__.py": "",
            "tests/conftest.py": "",
            "tests/helper.py": "VALUE = 1\n",
            "tests/test_a.py": "from tests.helper import VALUE\n\ndef test_a():\n    open('table.json')\n",
            "tests/table.json": "{}\n",
            "uv.lock": "lock\n",
        }
        for name, text in files.items():
            (self.repo / name).parent.mkdir(parents=True, exist_ok=True)
            (self.repo / name).write_text(text)
        git("add", *files, cwd=self.repo)
        git("commit", "-q", "-m", "feat(x): tests", cwd=self.repo)
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, capture_output=True, text=True).stdout.strip()
        (self.repo / "tests" / "test_a.py").write_text("def test_a():\n    pass\n")  # not committed
        found = self.sched.test_inputs(sha, ["tests/test_a.py", "tests/test_gone.py"])
        self.assertEqual(
            found,
            {
                "tests/test_a.py": [
                    "tests/__init__.py",
                    "tests/conftest.py",
                    "tests/helper.py",
                    "tests/table.json",
                    "tests/test_a.py",
                    "uv.lock",
                ]
            },
        )
        self.assertFalse((self.repo / ".claude" / "worktrees" / f"closure-{sha[:10]}").exists())

    PR_RUN = "insurgency-mapgen-pull-request-ab12c"
    GATE_RUN = "insurgency-mapgen-engine-check-cd34e"

    def ci_failed(self, contexts, logs):
        """Polls once with one PR whose head has these check runs: (name, conclusion, check id, run name)."""
        times = {"startedAt": "2026-12-22T01:48:12Z", "completedAt": "2026-12-22T02:15:00Z"}
        node = pr_node([check_run(n, conclusion=c, url=DASH + run, check_id=i) | times for n, c, i, run in contexts])
        node["headRefName"] = "feat/x-2"
        node["closingIssuesReferences"]["nodes"] = [{"number": 2}]
        self.gh.snap = snap([issue(2, status="status:in-review")], [s.parse_pr(node, CFG)])
        self.gh.logs = logs
        self.sched.poll()
        return [w[2] for w in self.gh.writes if w[0] == "retest"]

    def deleted(self, name="sim-2"):
        return report_text_of(pod_deleted_stage(0, name, self.PR_RUN))

    def test_a_pr_run_whose_pod_was_deleted_is_rerun_once_then_filed_as_a_bug(self):
        contexts = [
            (CFG["required_check"], "FAILURE", 5, self.PR_RUN),
            ("stage: lint", "SUCCESS", 6, self.PR_RUN),
            ("stage: sim-2", "CANCELLED", 7, self.PR_RUN),
            ("stage: sim-5", "CANCELLED", 8, self.PR_RUN),
        ]
        logs = {
            5: failed_run_report("insurgency-mapgen-pull-request-", "ci", "labels", "report-live"),
            7: self.deleted(),
            8: self.deleted("sim-5"),
        }
        self.assertEqual(self.ci_failed(contexts, logs), [self.PR_RUN])
        self.assertEqual(self.sched.state["infra_reruns"]["10"]["count"], 1)
        self.assertEqual(self.ci_failed(contexts, logs), [self.PR_RUN])  # the same head again: no second re-run
        self.assertEqual([w[3] for w in self.gh.writes if w[0] == "issue"], [("bug", "ci-health")])

    def test_a_pr_run_that_was_cancelled_on_purpose_is_not_rerun(self):
        contexts = [
            (CFG["required_check"], "CANCELLED", 5, self.PR_RUN),
            ("stage: sim-2", "CANCELLED", 7, self.PR_RUN),
        ]
        self.assertEqual(self.ci_failed(contexts, {5: "Cancelled", 7: self.deleted()}), [])

    def test_a_failed_stage_next_to_deleted_ones_goes_to_the_worker(self):
        contexts = [
            (CFG["required_check"], "FAILURE", 5, self.PR_RUN),
            ("stage: unit", "FAILURE", 6, self.PR_RUN),
            ("stage: sim-2", "CANCELLED", 7, self.PR_RUN),
        ]
        logs = {5: "Failed", 6: "unit failed in 60s\n" + UNIT_FAILED, 7: self.deleted()}
        self.assertEqual(self.ci_failed(contexts, logs), [])

    def test_a_pr_run_that_failed_before_any_stage_reported_is_rerun(self):
        contexts = [(CFG["required_check"], "FAILURE", 5, self.PR_RUN)]
        logs = {5: failed_run_report("insurgency-mapgen-pull-request-", "ci", "labels", "report-live")}
        self.assertEqual(self.ci_failed(contexts, logs), [self.PR_RUN])

    def test_a_pr_run_with_a_stage_check_is_not_an_early_stop(self):
        contexts = [
            (CFG["required_check"], "FAILURE", 5, self.PR_RUN),
            ("stage: lint", "FAILURE", 6, self.PR_RUN),
        ]
        self.assertEqual(self.ci_failed(contexts, {5: "Failed", 6: "lint failed in 67s"}), [])

    def test_a_run_that_only_started_is_not_an_early_stop(self):
        started = {"startedAt": "2026-12-22T01:48:12Z", "completedAt": "2026-12-22T01:48:12Z"}
        required = check_run(CFG["required_check"], conclusion="FAILURE", url=DASH + self.PR_RUN) | started
        self.assertFalse(s.parse_pr(pr_node([required]), CFG).failed_pipeline["no_stages"])

    def test_an_engine_check_whose_pod_was_stopped_is_rerun_and_a_failed_one_is_not(self):
        contexts = [
            (CFG["required_check"], "SUCCESS", 5, self.PR_RUN),
            ("Tekton CI / insurgency-mapgen-engine-check-", "FAILURE", 9, self.GATE_RUN),
        ]
        check = "insurgency-mapgen-engine-check-"
        real = failed_run_report(check, "engine-check", "clone", "run-gate")
        self.assertEqual(self.ci_failed(contexts, {9: real}), [])
        for stopped in (failed_run_report(check, "run-gate", "clone"), failed_run_report(check, "clone")):
            with self.subTest(report=stopped):
                self.sched.state["ci_logs"], self.sched.state["infra_reruns"], self.gh.writes = {}, {}, []
                self.assertEqual(self.ci_failed(contexts, {9: stopped}), [self.GATE_RUN])

    def test_a_failed_engine_check_next_to_an_early_stop_goes_to_the_worker(self):
        contexts = [
            (CFG["required_check"], "FAILURE", 5, self.PR_RUN),
            ("Tekton CI / insurgency-mapgen-engine-check-", "FAILURE", 9, self.GATE_RUN),
        ]
        real = failed_run_report("insurgency-mapgen-engine-check-", "engine-check", "clone", "run-gate")
        self.assertEqual(self.ci_failed(contexts, {5: "Failed", 9: real}), [])

    def test_a_sidecar_oom_on_a_pr_is_rerun_once_then_filed_as_a_bug(self):
        p = pr(10, 2, check="failure")
        p.failed_pipeline = {"check_id": 7, "run": "insurgency-mapgen-pull-request-ab12c", "url": DASH + "x"}
        self.gh.snap = snap([issue(2, status="status:in-review")], [p])
        self.gh.logs = {7: SIDECAR_OOM}
        self.sched.poll()
        self.assertEqual(self.gh.writes.count(("retest", 10, "insurgency-mapgen-pull-request-ab12c")), 1)
        self.sched.poll()
        self.assertEqual(self.gh.writes.count(("retest", 10, "insurgency-mapgen-pull-request-ab12c")), 1)
        issues = [w for w in self.gh.writes if w[0] == "issue"]
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0][3], ("bug", "ci-health"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
