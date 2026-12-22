#!/usr/bin/env python3
"""Tests for speed-report.py. Run: python3 scripts/agents/speed-report_test.py"""

import importlib.util
import json
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location("speed_report", Path(__file__).with_name("speed-report.py"))
assert SPEC and SPEC.loader
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)

T0 = report.ts("2026-12-21T10:00:00Z")


def at(minutes: float) -> str:
    return report.datetime.fromtimestamp((T0 + minutes) * 60, report.timezone.utc).isoformat()


def session(
    job: str,
    start: float,
    end: float,
    state: str = "pr-ready",
    issue: int = 7,
    pr: int | None = None,
    made: int | None = None,
    check: float | None = None,
) -> list[str]:
    who = {"job": job, "role": "issue-worker", "issue": issue, "pr": pr}
    events = [{"event": "launch", "ts": at(start), **who}]
    if check is not None:
        events.append({"event": "precheck_start", "ts": at(check), **who})
    events.append({"event": "exit", "ts": at(end), "handoff": {"state": state, "pr": made}, **who})
    return [json.dumps(e) for e in events]


def pull(number: int, created: float, merged: float, events: list[tuple[float, str]], issue: int = 7) -> dict:
    raw = {"number": number, "created": at(created), "merged": at(merged), "body": f"Fixes #{issue}", "ref": "fix/x"}
    texts = {"fail": "/pm Operator: review FAIL. A bug.", "pass": "Operator: review PASS"}
    return report.parse_pr(
        raw,
        [
            {"event": k if k not in texts else "commented", "at": at(t), "who": "owner", "body": texts.get(k, "")}
            for t, k in events
        ],
        "owner",
    )


class SplitTime(unittest.TestCase):
    def split(self, pr: dict, lines: list[str]) -> dict:
        sessions, _ = report.read_sessions(lines, T0 + 1000)
        return report.split_time(pr, report.sessions_of(pr, sessions, [(7, pr["merged"])]))

    def test_each_minute_goes_to_one_kind_and_they_add_up(self):
        pr = pull(
            1,
            5,
            100,
            [(25, "ready_for_review"), (35, "fail"), (36, "convert_to_draft"), (75, "ready_for_review"), (99, "pass")],
        )
        got = self.split(
            pr,
            session("a", 0, 25, made=1, check=20) + session("b", 40, 60, "question", pr=1) + session("c", 70, 75, pr=1),
        )
        self.assertEqual(got, {"session": 45, "precheck": 5, "review wait": 35, "after FAIL": 5, "after quest.": 10})
        self.assertEqual(sum(got.values()), 100)

    def test_sessions_of_an_earlier_pr_of_the_same_issue_do_not_count(self):
        sessions, _ = report.read_sessions(session("a", 0, 10, made=1) + session("b", 500, 510, made=2), T0 + 1000)
        second = pull(2, 505, 520, [])
        own = report.sessions_of(second, sessions, [(7, T0 + 20), (7, T0 + 520)])
        self.assertEqual([s["start"] for s in own], [T0 + 500])

    def test_an_issue_session_without_a_pr_counts_only_after_the_earlier_merge(self):
        sessions, _ = report.read_sessions(session("a", 0, 10) + session("b", 500, 510), T0 + 1000)
        own = report.sessions_of(pull(2, 505, 520, []), sessions, [(7, T0 + 20), (7, T0 + 520)])
        self.assertEqual([s["start"] for s in own], [T0 + 500])

    def test_a_pr_that_never_was_a_draft_waits_for_review_from_the_start(self):
        self.assertEqual(
            self.split(pull(1, 5, 30, []), session("a", 0, 10, made=1)), {"session": 10, "review wait": 20}
        )


class Report(unittest.TestCase):
    def test_a_pr_that_spans_a_pause_is_left_out(self):
        lines = session("a", 0, 10, made=1) + session("b", 300, 310, made=2, issue=8)
        sessions, spans = report.read_sessions(lines, T0 + 1000)
        self.assertEqual(report.find_pauses(spans), [(T0 + 10, T0 + 300)])
        prs = [pull(1, 5, 320, []), pull(2, 305, 330, [], issue=8)]
        text = report.report(prs, sessions, spans, [], T0 - 600, T0 + 700)
        self.assertIn("1 span a pause", text)
        row = next(line.split() for line in text.splitlines() if line.split()[:1] == ["12-21"])
        self.assertEqual(row[:5], ["12-21", "2", "1", "30.0", "30.0"])
        self.assertEqual(row[-2:], ["0.3", "6.0"])

    def test_a_launch_without_an_exit_counts_for_three_hours_at_most(self):
        sessions, _ = report.read_sessions(session("a", 0, 10)[:1], T0 + 1000)
        self.assertEqual(sessions[0]["end"], T0 + 180)

    def test_review_rounds(self):
        reviews = [{"ready": T0, "start": T0 + 4, "end": T0 + 10, "verdict": v} for v in ("PASS", "FAIL")]
        text = report.report([], [], [], reviews, T0 - 600, T0 + 700)
        self.assertEqual(text.splitlines()[-1].split(), ["12-21", "2", "4.0", "6.0", "50%"])


if __name__ == "__main__":
    unittest.main()
