#!/usr/bin/env bash
# The push (master) run of a test stage. Most merges run only the stages whose tests reach what changed;
# every MASTER_FULL_EVERY-th commit (default 4) runs every stage in full, so a failure that a selective run
# skipped shows within 3 merges. The rule keeps no state: k = commits on master's first-parent line % N.
#   k == 0   full run.
#   k != 0   base = the newest commit on master's first-parent line, below HEAD and at most MASTER_LANE_LOOKBACK
#            (default 20) commits back, whose `stage: STAGE` check run passed. The stage runs only the tests that
#            reach the files changed since the base. A pass proves the stage at that commit: a full pass ran every
#            test, and a selective pass ran every test that its own base had not proved. So a green selective run
#            still covers every merge since the base, and one stage that fails does not send the other stages
#            back to a full run (with a red master they kept running in full, and no run finished).
# A run is full when it cannot tell: no full history, no answer from the GitHub API, or no passing run of the stage
# in the lookback (a cancelled, timed-out or superseded run posts no passing check run, so it is passed over).
# A change to the CI config, the dependency files or the pytest setup also runs in full (tests/ci/select_tests.py).
#
# A stage that ran only some of its tests, or none, prints `::: fast-lane: selective since <sha>` last; the red-master guard and the stage-time
# watcher read it (docs/dev/ci-guard.md). A full run prints nothing of the kind.
#
# Usage: scripts/ci/master-lane.sh STAGE FULL-COMMAND [ARGS...]
#   FULL-COMMAND runs the whole stage. A split stage with a test that reaches a change runs it in full, so it
#   counts as a full run and prints no marker; `unit` runs only the selected files through cached-tests.sh.
set -u

stage=$1
shift
every=${MASTER_FULL_EVERY:-4}
lookback=${MASTER_LANE_LOOKBACK:-20}
repo=${MASTER_LANE_REPO:-solidDoWant/insurgency-mapgen}

api=${MASTER_LANE_API:-https://api.github.com}
reason=
base=
decide() {
  # A daily stage that this run chose (tests/ci/sim_due.py) plays all its tests: it is there because it is due or red.
  if grep -qxF -- "$stage" "${CI_SHARED_DIR:-/nonexistent}/part-stages" 2>/dev/null; then reason="its turn of the daily stages"; return 1; fi
  if [ "$(git rev-parse --is-shallow-repository 2>/dev/null)" = true ]; then
    # Several stages fetch at once in one source tree; the lock lets one do it. The CI image has no flock(1)
    # or curl, so the lock and the API call come from Python.
    local err
    err=$(python3 -c '
import fcntl, subprocess, sys
with open(sys.argv[1], "a") as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    r = subprocess.run(["sh", sys.argv[2], "--quiet", "--unshallow", "origin", "master"], capture_output=True, text=True)
    if r.returncode != 0:
        shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], capture_output=True, text=True).stdout.strip()
        if shallow != "false":
            sys.exit((r.stderr.strip() or "git fetch failed") + "\n")
' .git/master-lane.lock "$(dirname "$0")/git-fetch-retry.sh" 2>&1) || { reason="no full history: ${err//$'\n'/ }"; return 1; }
  fi
  local count k
  count=$(git rev-list --count --first-parent HEAD) || { reason="cannot count commits"; return 1; }
  k=$((count % every))
  if [ "$k" -eq 0 ]; then reason="every ${every}th commit"; return 1; fi
  local commits
  commits=$(git rev-list --first-parent --max-count="$lookback" HEAD~1 2>/dev/null) || { reason="no commit below HEAD"; return 1; }
  # The check runs of each commit are read once per run: the stages share the source tree, so the first stage to
  # need a commit asks the API and saves the answer in .git/master-lane-checks for the others.
  local found
  found=$(printf '%s\n' "$commits" | python3 -c '
import fcntl, json, os, sys, urllib.request
api, repo, name = sys.argv[1], sys.argv[2], "stage: " + sys.argv[3]
cache = os.path.join(".git", "master-lane-checks")
os.makedirs(cache, exist_ok=True)
def runs(sha):
    path = os.path.join(cache, sha + ".json")
    with open(path + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        req = urllib.request.Request(f"{api}/repos/{repo}/commits/{sha}/check-runs?per_page=100")
        if os.environ.get("GITHUB_TOKEN"):
            req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
        try:
            found = json.load(urllib.request.urlopen(req, timeout=20)).get("check_runs", [])
        except Exception as e:
            sys.exit(f"GitHub API did not answer: {type(e).__name__}: {e}")
        with open(path + ".tmp", "w") as f:
            json.dump(found, f)
        os.replace(path + ".tmp", path)
        return found
for sha in sys.stdin.read().split():
    mine = [r for r in runs(sha) if r.get("name") == name]
    # A stage run again on the same commit posts another check run; the newest one counts.
    if mine and max(mine, key=lambda r: r.get("id") or 0).get("conclusion") == "success":
        print(sha)
        sys.exit(0)
' "$api" "$repo" "$stage" 2>&1) || { reason=${found//$'\n'/ }; return 1; }
  if [ -z "$found" ]; then
    reason="no run of $stage passed in the last $lookback commits"
    return 1
  fi
  base=$found
  return 0
}

# FULL_COMMAND is run with `exec`, so the shell function above must not touch the arguments.
if ! decide; then
  full_reason=$reason
  echo "master-lane: $stage runs in full ($full_reason)"
  exec "$@"
fi

selection=$(python3 -m tests.ci.select_tests --master "$stage" "$base") || { echo "master-lane: $stage runs in full (selection failed)"; exec "$@"; }
if [ "$(printf '%s\n' "$selection" | head -n 1)" = full ]; then
  echo "master-lane: $stage runs in full (a changed file forces a full run)"
  exec "$@"
fi
mapfile -t tests < <(printf '%s\n' "$selection" | tail -n +2)

if [ "$stage" = unit ]; then
  echo "master-lane: unit runs only the tests that reach the changes since ${base:0:12}:"
  printf '%s\n' "${tests[@]}"
  ./scripts/ci/cached-tests.sh "${tests[@]}"
  status=$?
elif [ "${#tests[@]}" -eq 0 ]; then
  echo "master-lane: $stage skipped: no test of it reaches the changes since ${base:0:12}"
  status=0
else
  echo "master-lane: $stage runs in full: ${#tests[@]} of its test files reach the changes since ${base:0:12}"
  exec "$@"
fi
echo "::: fast-lane: selective since $base"
exit "$status"
