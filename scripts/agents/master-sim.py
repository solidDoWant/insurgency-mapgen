#!/usr/bin/env python3
"""Keeps master's simulator tests running on the test runner, and posts the results on GitHub.

The scheduler starts it about once a minute (`master_sim` in its config). Each call is one short step:

1. It reads the state of the runner over ssh: whether a run goes on, and the newest results that master-sim-run.py wrote.
2. It posts the commit status `master-sim` for each master commit whose result changed: `pending` at the start,
   `failure` as soon as a file failed twice, and the end result. A red status counts the merges that can have broken it.
3. When no run goes on and master's newest commit has no result, it starts a run on it, as a systemd unit of the runner's
   user. The unit's fixed name allows one run at a time, and a newer merge never stops a run.

A red result covers all merges since the last result in which the failed files passed. Before the next run, the failed files run on commits in between,
half way each time, until it is known which merge broke them (`culprit` in the copy of the result).

The run and its results stay on the runner, so a restart of this machine or of the scheduler loses nothing. This machine
keeps a copy of each result (with every failing test) in .pm/master-sim/results/COMMIT.json, for the master guard.

A run that ended without a result is started again, at most ATTEMPTS times for one commit; then the status is `error`.
When the runner does not answer for DOWN_SECONDS, the newest commit gets the status `error` with "test runner down".

    master-sim.py [--dry-run]      prints what it does; --dry-run starts and posts nothing
"""

import argparse
import datetime
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = "solidDoWant/insurgency-mapgen"
CONTEXT = "master-sim"
UNIT = "master-sim"
ATTEMPTS = 3
DOWN_SECONDS = 600
RESULTS_READ = 5
HISTORY = 200  # commits searched for a result in which a failed file passed
KEEP_RESULTS = 200
SEARCH_FILES = 3  # failed files that the search for the culprit runs, the shortest ones
SSH = [
    "ssh",
    "-n",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=3",
]
# The memory limit of the whole run: 14 files at the 2.5 GB of the largest ones. The agents' runs have CPU weight 100, so
# they come first when the CPUs are full.
LIMITS = ["MemoryMax=36G", "MemorySwapMax=0", "OOMPolicy=continue", "RuntimeMaxSec=3h", "Nice=19", "CPUWeight=20"]

READ = f"""export XDG_RUNTIME_DIR=/run/user/$(id -u)
echo "unit $(systemctl --user is-active {UNIT}.service)"
cd ~/.cache/master-sim 2>/dev/null || exit 0
flock -n lock true || echo busy
cd results 2>/dev/null || exit 0
ls -t | grep -E '^[0-9a-f]+\\.json$' | head -{RESULTS_READ} | xargs -r cat"""

START = """set -e
export XDG_RUNTIME_DIR=/run/user/$(id -u)
tree=$HOME/master-sim/tree
[ -d "$tree" ] || git -C ~/mapgen worktree add -q --detach "$tree" {sha}
cd "$tree"
git checkout -q -f --detach {sha}
git clean -q -f -d
systemd-run --user -q --collect --unit={unit} --working-directory="$tree" {limits} \\
  bash -lc 'exec nix develop -c python3 scripts/agents/master-sim-run.py {what}'"""


class Unreachable(Exception):
    pass


def run(command, timeout=60):
    try:
        return subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(command, 255, "", f"no answer in {timeout} s")


def read_documents(text):
    """The JSON objects in a text, one after the other."""
    decoder, found, at = json.JSONDecoder(), [], 0
    while (at := text.find("{", at)) >= 0:
        document, at = decoder.raw_decode(text, at)
        found.append(document)
    return found


def by_state(result, *states):
    return sorted(f for f, outcome in result["files"].items() if outcome["state"] in states)


def failed_tests(result):
    found = []
    for name in by_state(result, "failed"):
        found += result["files"][name].get("tests") or [name]
    return found


def short(tests, room):
    """As many test names as fit, without their folder."""
    names, text = [t.rsplit("/", 1)[-1] for t in tests], ""
    for i, name in enumerate(names):
        rest = f" and {len(names) - i - 1} more" if i < len(names) - 1 else ""
        longer = f"{text}, {name}" if text else name
        if len(longer) + len(rest) > room:
            return f"{text} and {len(names) - i} more" if text else f"{name[: room - 12]}..." + rest
        text = longer
    return text


def status_of(result, since=""):
    """The commit status (state, description) of a result. GitHub takes 140 characters."""
    if failed := failed_tests(result):
        head = f"{len(failed)} failed{since}: "
        return "failure", head + short(failed, 140 - len(head))
    if result["state"] == "running":
        return "pending", "running on the test runner"
    if lost := by_state(result, "no-result"):
        head = f"{len(lost)} files without a result: "
        return "error", head + short(lost, 140 - len(head))
    if result["state"] != "success" or len(result["files"]) != result["total"] or not result["total"]:
        return "error", "the result of the run is not complete"
    proved, flaky = len(by_state(result, "proved")), len(by_state(result, "flaky"))
    text = f"{result['total']} files passed, {proved} of them earlier with the same inputs"
    return "success", text + (f"; {flaky} only at the second try" if flaky else "")


class Tick:
    def __init__(self, folder, host, run=run, clock=time.time, dry_run=False, say=print):
        self.folder, self.host, self.run, self.clock, self.dry_run, self.say = folder, host, run, clock, dry_run, say
        self.results = folder / "results"
        self.results.mkdir(parents=True, exist_ok=True)
        self.state_file = folder / "state.json"
        try:
            self.state = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            self.state = {}
        for table in ("posted", "started"):
            self.state.setdefault(table, {})

    def save(self):
        if self.dry_run:
            return
        for table in ("posted", "started"):
            self.state[table] = dict(list(self.state[table].items())[-KEEP_RESULTS:])
        temporary = self.state_file.with_suffix(".new")
        temporary.write_text(json.dumps(self.state, indent=1))
        temporary.replace(self.state_file)
        for old in sorted(self.results.glob("*.json"), key=lambda p: p.stat().st_mtime)[:-KEEP_RESULTS]:
            old.unlink()

    def ssh(self, script, timeout=60):
        done = self.run([*SSH, self.host, script], timeout)
        if done.returncode == 255:
            raise Unreachable(done.stderr.strip()[-200:])
        return done

    def git(self, *args):
        done = self.run(["git", *args])
        if done.returncode != 0:
            raise RuntimeError(f"git {args[0]}: {done.stderr.strip()[-300:]}")
        return done.stdout.split()

    def stored(self, sha):
        try:
            return json.loads((self.results / f"{sha}.json").read_text())
        except (OSError, ValueError):
            return None

    def post(self, sha, state, description):
        if self.state["posted"].get(sha) == [state, description]:
            return
        self.say(f"master-sim: {sha[:10]} {state}: {description}")
        if self.dry_run:
            return
        fields = {"state": state, "context": CONTEXT, "description": description}
        done = self.run(
            ["gh", "api", f"repos/{REPO}/statuses/{sha}", *(x for k, v in fields.items() for x in ("-f", f"{k}={v}"))]
        )
        if done.returncode != 0:
            raise RuntimeError(f"GitHub did not take the status: {done.stderr.strip()[-300:]}")
        self.state["posted"].pop(sha, None)
        self.state["posted"][sha] = [state, description]

    def add_range(self, result, line):
        """Notes which merges can have broken the newest failures: `base` is the newest older result in which these
        files (`new`) did not fail, and `merges` are the commits after it. A file that failed in the full result
        before this one is not among them, so an old failure never blames a new merge."""
        below = line[line.index(result["commit"]) + 1 :]
        bases = {}
        for name in by_state(result, "failed"):
            for i, sha in enumerate(below):
                older = self.full(sha)
                state = older["files"].get(name, {}).get("state") if older else None
                if state == "failed":
                    break
                if state in ("passed", "proved", "flaky"):
                    bases[name] = i
                    break
        if not bases:
            result.update(base=None, new=[], merges=[])
            return ""
        nearest = min(bases.values())
        merges = [result["commit"], *below[:nearest]]
        result.update(base=below[nearest], new=sorted(f for f, i in bases.items() if i == nearest), merges=merges)
        return f" in {len(merges)} merges since {result['base'][:8]}"

    def __call__(self):
        line = self.git("rev-list", "--first-parent", f"--max-count={HISTORY}", "origin/master")
        head = line[0]
        try:
            answer = self.ssh(READ)
            first, _, rest = answer.stdout.partition("\n")
            if not re.fullmatch(r"unit \S+", first):
                raise Unreachable(f"unexpected answer: {(first or answer.stderr)[-200:]}")
        except Unreachable as error:
            since = self.state.setdefault("down_since", self.clock())
            self.say(f"master-sim: the runner does not answer: {error}")
            known = self.full(head)
            red = known and status_of(known)[0] == "failure"
            if self.clock() - since >= DOWN_SECONDS and not red:
                when = datetime.datetime.fromtimestamp(since, datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")
                self.post(head, "error", f"test runner down: no answer since {when}")
            return
        self.state.pop("down_since", None)
        # A run that somebody started by hand has no unit, but holds the lock.
        active = first.split()[1] in ("active", "activating", "reloading", "deactivating") or rest.startswith("busy\n")
        finished = False
        for result in reversed(read_documents(rest)):  # oldest first
            sha = result["commit"]
            if sha not in line:
                continue
            if result.get("partial"):
                # Never over a full result: a search only runs commits without one.
                if not self.full(sha):
                    self.keep(result)
                continue
            state, _ = status_of(result)
            before = self.full(sha)
            if before and status_of(before)[0] == "failure" and state not in ("failure", "success"):
                continue  # a run that was started again: the failure stays until it has a verdict of its own
            since = self.add_range(result, line) if state == "failure" else ""
            if before and before.get("searched"):
                result.update({k: before[k] for k in ("searched", "culprit") if k in before})
            self.keep(result)
            if result["state"] == "running" and not active and state != "failure":
                continue  # it stopped before its end; the start below decides
            self.post(sha, *status_of(result, since))
            finished = finished or (sha == head and result["state"] in ("success", "failure"))
        if active or self.search(line) or finished:
            return
        self.start(head)

    def full(self, sha):
        result = self.stored(sha)
        return None if not result or result.get("partial") else result

    def search(self, line):
        """Starts one run of the search for the merge that broke the newest result. True when it started one."""
        red = next((r for sha in line if (r := self.full(sha)) and r["state"] in ("success", "failure")), None)
        if not red or red["state"] != "failure" or red.get("searched") or not red.get("base"):
            return False
        files = sorted(red["new"], key=lambda f: (red["files"][f].get("seconds", 0), f))[:SEARCH_FILES]
        red["searched"] = True
        bad, good = 0, len(red["merges"])  # places in `merges`, newest first; `good` starts at the base
        while good - bad > 1:
            middle = (bad + good) // 2
            sha = red["merges"][middle]
            present = [f for f in files if self.run(["git", "cat-file", "-e", f"{sha}:{f}"]).returncode == 0]
            result = self.stored(sha)
            tried = self.state["started"].get(sha, 0)
            if not present:
                good = middle  # the merge that added the files is above it
            elif result and set(present) <= set(result["files"]) and not by_state(result, "no-result"):
                if any(result["files"][f]["state"] == "failed" for f in present):
                    bad = middle
                else:
                    good = middle
            elif tried >= ATTEMPTS:
                self.say(f"master-sim: no result for {sha[:10]}, so nothing shows which merge broke {', '.join(files)}")
                self.keep(red)
                return False
            else:
                self.start(sha, present)
                return True
        red["culprit"] = red["merges"][bad]
        self.say(f"master-sim: {', '.join(files)}: broken by {red['culprit'][:10]}")
        self.keep(red)
        return False

    def keep(self, result):
        if not self.dry_run:
            (self.results / f"{result['commit']}.json").write_text(json.dumps(result, indent=1, sort_keys=True))

    def start(self, sha, files=()):
        """Starts a run of all files, or of the given ones for the search."""
        attempts = self.state["started"].get(sha, 0)
        result = self.full(sha)
        red = result and status_of(result)[0] == "failure"  # it stopped after a file had failed: that stays posted
        if attempts >= ATTEMPTS:
            if red:
                return
            state, text = status_of(result) if result and result["state"] == "error" else ("error", "")
            self.post(sha, state, text or f"the run ended {attempts} times without a result")
            return
        self.say(f"master-sim: starting {sha[:10]} {' '.join(files)} (attempt {attempts + 1})")
        if self.dry_run:
            return
        pushed = self.run(
            [
                "env",
                f"GIT_SSH_COMMAND={shlex.join(s for s in SSH if s != '-n')}",
                "git",
                "push",
                "-q",
                "--no-verify",
                "--force",
                f"{self.host}:mapgen",
                f"{sha}:refs/heads/master-sim",
            ],
            120,
        )
        if pushed.returncode != 0:
            raise RuntimeError(f"the runner did not take the commit: {pushed.stderr.strip()[-300:]}")
        limits = " ".join(f"-p {x}" for x in LIMITS)
        started = self.ssh(START.format(sha=sha, unit=UNIT, limits=limits, what=" ".join([sha, *files])), 120)
        self.state["started"].pop(sha, None)
        self.state["started"][sha] = attempts + 1
        if started.returncode != 0:
            raise RuntimeError(f"the run did not start: {started.stderr.strip()[-300:]}")
        if not red and not files:
            self.post(sha, "pending", "running on the test runner")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--folder", type=Path, default=ROOT / ".pm" / "master-sim")
    args = parser.parse_args()
    runner = Path(os.environ.get("PYTEST_REMOTE_FILE", Path.home() / ".config" / "mapgen" / "test-runner"))
    host = runner.read_text().split("\n", 1)[0].strip()
    args.folder.mkdir(parents=True, exist_ok=True)
    with open(args.folder / "lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("master-sim: another step is going")
        tick = Tick(args.folder, host, dry_run=args.dry_run)
        try:
            tick()
        except RuntimeError as error:
            sys.exit(f"master-sim: {error}")
        finally:
            tick.save()


if __name__ == "__main__":
    main()
