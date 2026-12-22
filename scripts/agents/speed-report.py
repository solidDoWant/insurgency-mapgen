#!/usr/bin/env python3
"""Prints, per day, where the time of merged agent PRs went. Read-only.

    scripts/agents/speed-report.py --log scheduler.log --since 2026-12-14 [--until 2026-12-21T12:00] \
        [--reviews reviews/log.tsv]

Sources: the scheduler's event log (~/.pm-logs/scheduler.log on the agents' VM; elsewhere, pass a copy)
and GitHub over REST. The timeline of a merged PR is kept in --cache, so only new PRs cost a call.

Per PR, each minute from the start (the first session or the PR's creation) to the merge counts once, for the first that applies:
  session       a worker or merge-fixer session runs
  precheck      the scheduler's own `make precheck` after a session (logged since 2026-12-22; before, it is in session)
  review wait   the PR is ready and nobody works on it
  after FAIL    from a review FAIL to the next session
  after quest.  after a hand-back `question` or `blocked`
  other         after any other hand-back
A PR whose way to the merge spans a pause (3 hours without any session) is left out and counted.

--reviews reads the operator's review log (tab-separated: PR, head, ready, review start, review end, verdict)
and prints how a review round splits into waiting for the reviewer and reviewing.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROLES = ("issue-worker", "merge-fixer")
FAIL_RE = re.compile(r"\A(?:/pm )?[^\n]*\breview FAIL\b", re.I)
CLOSES_RE = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+#(\d+)", re.I)
PAUSE_MIN = 180
LOST_AFTER_MIN = 180  # a launch without an exit counts as running for this long at most
KINDS = ("session", "precheck", "review wait", "after FAIL", "after quest.", "other")
LEVELS = ((1, 2), (3, 4), (5, 7), (8, 99))


def ts(text: str) -> float:
    """Minutes since the epoch; a time without a zone is UTC."""
    t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=timezone.utc)).timestamp() / 60


def day(minutes: float) -> str:
    return datetime.fromtimestamp(minutes * 60, timezone.utc).strftime("%m-%d")


def read_sessions(lines, now: float) -> tuple[list[dict], list[tuple[float, float]]]:
    """The sessions of ROLES, and the (start, end) of the sessions of every role."""
    jobs: dict[str, dict] = {}
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        kind, job = e.get("event"), e.get("job")
        if kind == "launch":
            jobs[job] = {
                "start": ts(e["ts"]),
                "end": None,
                "check": None,
                "state": None,
                "role": e.get("role"),
                "issue": e.get("issue"),
                "prs": {e.get("pr")} - {None},
            }
        elif kind == "precheck_start" and job in jobs:
            jobs[job]["check"] = ts(e["ts"])
        elif kind == "exit" and job in jobs:
            handoff = e.get("handoff") or {}
            jobs[job].update(end=ts(e["ts"]), state=handoff.get("state") or e.get("outcome"))
            if handoff.get("pr"):
                jobs[job]["prs"].add(int(handoff["pr"]))
    for s in jobs.values():
        if s["end"] is None:
            s["end"] = min(now, s["start"] + LOST_AFTER_MIN)
        s["work_end"] = s["check"] or s["end"]
    return [s for s in jobs.values() if s["role"] in ROLES], sorted((s["start"], s["end"]) for s in jobs.values())


def find_pauses(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pauses, end = [], None
    for start, stop in spans:
        if end is not None and start - end >= PAUSE_MIN:
            pauses.append((end, start))
        end = max(end or stop, stop)
    return pauses


def sessions_of(pr: dict, sessions: list[dict], merges: list[tuple[int, float]]) -> list[dict]:
    """The sessions that worked on this PR. An issue can have several PRs: its sessions before the merge of an
    earlier one belong to that one."""
    earlier = max((m for i, m in merges if i == pr["issue"] and m < pr["merged"]), default=0)
    return [
        s
        for s in sessions
        if s["start"] < pr["merged"]
        and (
            pr["number"] in s["prs"]
            or (pr["issue"] is not None and s["issue"] == pr["issue"] and not s["prs"] and s["start"] >= earlier)
        )
    ]


def split_time(pr: dict, own: list[dict]) -> dict[str, float]:
    """Minutes per kind from the first session (or the PR's creation) to the merge."""
    merged = pr["merged"]
    points = [(s["start"], 1, "start", None) for s in own]
    points += [(min(s["work_end"], merged), 0, "end", s["state"]) for s in own]
    for s in own:
        if s["check"]:
            points += [(min(s["check"], merged), 1, "check", None), (min(s["end"], merged), 0, "checked", None)]
    points += [(t, 2, kind, None) for t, kind in pr["marks"] if t < merged] + [(merged, 3, "merge", None)]
    points.sort(key=lambda p: p[:2])
    out: Counter = Counter()
    active = checks = 0
    ready, failed, state = pr["ready_at_start"], False, None
    now = min([pr["created"]] + [s["start"] for s in own])
    for t, _, kind, value in points:
        if t > now:
            out[
                "session"
                if active
                else "precheck"
                if checks
                else "after FAIL"
                if failed
                else "review wait"
                if ready
                else "after quest."
                if state in ("question", "blocked")
                else "other"
            ] += t - now
            now = t
        if kind == "start":
            active, failed = active + 1, False
        elif kind == "end":
            active, state = active - 1, value
        elif kind in ("check", "checked"):
            checks += 1 if kind == "check" else -1
        elif kind == "fail":
            failed = True
        elif kind in ("ready", "draft"):
            ready = kind == "ready"
            failed = failed and not ready
    return dict(out)


def parse_pr(raw: dict, events: list[dict], owner: str) -> dict:
    marks = []
    for e in events:
        if e["event"] == "ready_for_review":
            marks.append((ts(e["at"]), "ready"))
        elif e["event"] == "convert_to_draft":
            marks.append((ts(e["at"]), "draft"))
        elif e["event"] == "commented" and e["who"] == owner and FAIL_RE.search(e["body"]):
            marks.append((ts(e["at"]), "fail"))
    marks.sort()
    first = next((kind for _, kind in marks if kind != "fail"), None)
    closes = CLOSES_RE.search(raw["body"] or "") or re.search(r"-(\d+)$", raw["ref"])
    return {
        "number": raw["number"],
        "created": ts(raw["created"]),
        "merged": ts(raw["merged"]),
        "marks": marks,
        "issue": int(closes.group(1)) if closes else None,
        "ready_at_start": first != "ready",
    }


def gh(path: str, jq: str) -> list:
    for wait in (2, 5, None):  # one lost connection must not end a run of hundreds of calls
        done = subprocess.run(["gh", "api", path, "--jq", jq], capture_output=True, text=True)
        if done.returncode == 0 or wait is None:
            break
        time.sleep(wait)
    if done.returncode:
        raise SystemExit(f"speed-report: gh api {path}: {done.stderr.strip()}")
    return json.loads(done.stdout or "[]")


def merged_prs(repo: str, since: float) -> list[dict]:
    out, page = [], 1
    while True:
        rows = gh(
            f"repos/{repo}/pulls?state=closed&sort=updated&direction=desc&per_page=100&page={page}",
            "[.[]|{number,title,who:.user.login,type:.user.type,ref:.head.ref,body,created:.created_at,"
            "merged:.merged_at,updated:.updated_at}]",
        )
        out += [r for r in rows if r["merged"]]
        if len(rows) < 100 or ts(rows[-1]["updated"]) < since:
            return list({r["number"]: r for r in out}.values())
        page += 1


def timeline(repo: str, number: int, cache: Path) -> list[dict]:
    file = cache / f"{repo.replace('/', '_')}-{number}.json"
    if file.exists():
        return json.loads(file.read_text())
    events, page = [], 1
    while True:
        rows = gh(
            f"repos/{repo}/issues/{number}/timeline?per_page=100&page={page}",
            '[.[]|{event,at:.created_at,who:(.actor.login // .user.login),body:((.body // "")[0:300])}]',
        )
        events += [r for r in rows if r["event"] in ("ready_for_review", "convert_to_draft", "commented")]
        if len(rows) < 100:
            break
        page += 1
    cache.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp")
    temporary.write_text(json.dumps(events))
    temporary.replace(file)
    return events


def table(head: list[str], rows: list[list]) -> str:
    cells = [head] + [[f"{c:.1f}" if isinstance(c, float) else str(c) for c in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(head))]
    return "\n".join("  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in cells)


def median(values: list[float]) -> float | str:
    return float(statistics.median(values)) if values else "-"


def mean(values: list[float]) -> float | str:
    return float(statistics.mean(values)) if values else "-"


def running_at(t: float, starts: list[float], ends: list[float]) -> int:
    return bisect.bisect_right(starts, t) - bisect.bisect_right(ends, t)


def report(prs: list[dict], sessions: list[dict], spans: list, reviews: list[dict], since: float, until: float) -> str:
    pauses = find_pauses(spans)
    merges = [(p["issue"], p["merged"]) for p in prs if p["issue"] is not None]
    starts, ends = sorted(s["start"] for s in sessions), sorted(s["end"] for s in sessions)
    days: dict[str, list] = defaultdict(list)
    merged_on: Counter = Counter()
    skipped: Counter = Counter()
    for p in prs:
        if not since <= p["merged"] < until:
            continue
        merged_on[day(p["merged"])] += 1
        own = sessions_of(p, sessions, merges)
        if not own:
            skipped["had no session in the log"] += 1
            continue
        start = min(p["created"], min(s["start"] for s in own))
        if any(start < b and p["merged"] > a for a, b in pauses):
            skipped["span a pause"] += 1
            continue
        days[day(p["merged"])].append((p, split_time(p, own), p["merged"] - start))
    names = []
    t = since
    while t < until:
        names.append(day(t))
        t += 24 * 60
    if (last := day(until - 1 / 60)) not in names:
        names.append(last)

    def worker_hours(lo: float, hi: float) -> float:
        return sum(max(0.0, min(s["end"], hi) - max(s["start"], lo)) for s in sessions) / 60

    rows = []
    midnight = (since // 1440) * 1440
    for i, name in enumerate(names + ["all"]):
        lo, hi = (
            (since, until)
            if name == "all"
            else (max(since, midnight + i * 1440), min(until, midnight + (i + 1) * 1440))
        )
        items = [x for d in days.values() for x in d] if name == "all" else days.get(name, [])
        merged = sum(merged_on.values()) if name == "all" else merged_on[name]
        hours = worker_hours(lo, hi)
        if not merged and not hours:
            continue
        failed = sum(any(k == "fail" for _, k in p["marks"]) for p, _, _ in items)
        rows.append(
            [name, merged, len(items), median([x[2] for x in items]), mean([x[2] for x in items])]
            + [mean([x[1].get(k, 0.0) for x in items]) for k in KINDS]
            + [f"{100 * failed / len(items):.0f}%" if items else "-", hours, merged / hours if hours else "-"]
        )
    text = [
        "Merged agent PRs, and the mean minutes per PR from the start to the merge:",
        table(["day", "merged", "timed", "p50", "mean", *KINDS, "FAILed", "worker h", "merges/h"], rows),
    ]
    if skipped:
        text.append("Not timed: " + ", ".join(f"{n} {why}" for why, n in skipped.items()) + ".")

    rows = []
    recent = [s for s in sessions if since <= s["start"] < until and s["state"]]
    for lo, hi in LEVELS:
        group = [s["end"] - s["start"] for s in recent if lo <= running_at(s["start"], starts, ends) <= hi]
        # Worker time and merges while this many workers ran, in steps of one minute.
        level_minutes = level_merges = 0
        for m in range(int(since), int(min(until, max(ends, default=since)))):
            running = running_at(m, starts, ends)
            level_minutes += running if lo <= running <= hi else 0
        level_merges = sum(
            lo <= running_at(p["merged"], starts, ends) <= hi for p in prs if since <= p["merged"] < until
        )
        rows.append(
            [
                f"{lo}-{hi}" if hi < 99 else f"{lo}+",
                len(group),
                median(group),
                mean(group),
                level_minutes / 60,
                level_merges / (level_minutes / 60) if level_minutes else "-",
            ]
        )
    text += [
        "",
        "By number of workers running (at the session's start; at the merge), minutes per session:",
        table(["workers", "sessions", "p50", "mean", "worker h", "merges/h"], rows),
    ]

    rounds = [r for r in reviews if since <= r["end"] < until]
    if rounds:
        rows = []
        for name in sorted({day(r["end"]) for r in rounds}):
            group = [r for r in rounds if day(r["end"]) == name]
            fails = sum(r["verdict"] == "FAIL" for r in group)
            rows.append(
                [
                    name,
                    len(group),
                    median([r["start"] - r["ready"] for r in group]),
                    median([r["end"] - r["start"] for r in group]),
                    f"{100 * fails / len(group):.0f}%",
                ]
            )
        text += [
            "",
            "Review rounds (review log), median minutes:",
            table(["day", "rounds", "ready to start", "review", "FAIL"], rows),
        ]
    return "\n".join(text)


def read_reviews(path: Path) -> list[dict]:
    out = []
    for line in path.read_text().splitlines():
        try:
            _, _, ready, start, end, verdict = line.split("\t")
            out.append({"ready": ts(ready), "start": ts(start), "end": ts(end), "verdict": verdict.strip()})
        except ValueError:
            continue  # a header, or a line with a missing time
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    now = datetime.now(timezone.utc)
    parser.add_argument("--log", type=Path, default=Path.home() / ".pm-logs/scheduler.log")
    parser.add_argument("--since", default=(now - timedelta(days=7)).strftime("%Y-%m-%d"))
    parser.add_argument("--until", default=now.isoformat())
    parser.add_argument("--reviews", type=Path, help="the operator's review log")
    parser.add_argument("--repo", default="solidDoWant/insurgency-mapgen")
    parser.add_argument("--author", default="ghgate[bot]", help="the login the agents open PRs with")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/mapgen-speed-report")
    args = parser.parse_args(argv)
    since, until = ts(args.since), ts(args.until)
    with args.log.open() as log:
        sessions, spans = read_sessions(log, ts(now.isoformat()))
    owner = args.repo.split("/")[0]
    raw = [
        r
        for r in merged_prs(args.repo, since)
        if r["who"] == args.author and not r["title"].lower().startswith("revert") and ts(r["merged"]) >= since
    ]
    with ThreadPoolExecutor(8) as pool:
        events = list(pool.map(lambda r: timeline(args.repo, r["number"], args.cache), raw))
    prs = [parse_pr(r, e, owner) for r, e in zip(raw, events)]
    reviews = []
    if args.reviews and args.reviews.exists():
        reviews = read_reviews(args.reviews)
    elif args.reviews:
        print(f"speed-report: no review log at {args.reviews}", file=sys.stderr)
    print(report(prs, sessions, spans, reviews, since, until))
    return 0


if __name__ == "__main__":
    sys.exit(main())
