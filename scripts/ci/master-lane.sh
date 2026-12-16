#!/usr/bin/env bash
# The push (master) run of a test stage. Most merges run only the stages whose tests reach what changed;
# every MASTER_FULL_EVERY-th commit (default 4) runs every stage in full, so a failure that a selective run
# skipped shows within 3 merges. The rule keeps no state: k = commits on master's first-parent line % N.
#   k == 0   full run.
#   k != 0   base = HEAD~k, the last full run's commit. The stage runs only the tests that reach the files
#            changed since the base. A green selective run then still covers every merge since the base.
# A run is full when it cannot tell: no full history, no answer from the GitHub API, or a base commit whose
# push run did not finish green or was superseded, so tested nothing (then the selective runs after it would not prove the merges before it).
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
repo=${MASTER_LANE_REPO:-solidDoWant/insurgency-mapgen}
push_check=${MASTER_LANE_CHECK:-Tekton CI / insurgency-mapgen-push-}

api=${MASTER_LANE_API:-https://api.github.com}
reason=
base=
decide() {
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
  base=$(git rev-parse "HEAD~$k") || { reason="no base commit"; return 1; }
  local checks
  checks=$(python3 -c '
import os, sys, urllib.request
req = urllib.request.Request(sys.argv[1])
if os.environ.get("GITHUB_TOKEN"):
    req.add_header("Authorization", "Bearer " + os.environ["GITHUB_TOKEN"])
try:
    sys.stdout.write(urllib.request.urlopen(req, timeout=20).read().decode())
except Exception as e:
    sys.exit(f"{type(e).__name__}: {e}")
' "$api/repos/$repo/commits/$base/check-runs?per_page=100" 2>&1) || { reason="GitHub API did not answer: ${checks//$'\n'/ }"; return 1; }
  local verdict
  verdict=$(printf '%s' "$checks" | python3 -c '
import json, sys
name = sys.argv[1]
runs = json.load(sys.stdin).get("check_runs", [])
if not any(r.get("name") == name and r.get("conclusion") == "success" for r in runs):
    print("red")
    sys.exit(0)
# A run the superseded check skipped also ends as success, with every stage skipped; it tested nothing.
# Same rule as all_stages_superseded in scripts/agents/master_guard.py.
def superseded(r):
    out = r.get("output") or {}
    text = "\n".join(str(out.get(k) or "") for k in ("title", "summary", "text")).lower()
    return (r.get("conclusion") or "").lower() == "skipped" and "superseded:" in text
stages = [r for r in runs if (r.get("name") or "").startswith("stage: ")]
print("superseded" if stages and all(superseded(r) for r in stages) else "green")
' "$push_check") || { reason="the run of ${base:0:12} cannot be read"; return 1; }
  case "$verdict" in
    green) ;;
    superseded) reason="the run of ${base:0:12} was superseded"; return 1 ;;
    *) reason="the run of ${base:0:12} is not green"; return 1 ;;
  esac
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
