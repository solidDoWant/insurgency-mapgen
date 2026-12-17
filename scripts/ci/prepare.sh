#!/usr/bin/env bash
# The CI run's prepare command (ci.yaml `prepare`). ci-tools runs it once, before any stage starts, with
# CI_SHARED_DIR writable; every stage then sees that folder read-only. It does, once, two things every
# stage used to do for itself:
#   - The Python environment: `$CI_SHARED_DIR/venv`, synced from uv.lock with its bytecode compiled
#     (the stages cannot write it), then `$CI_SHARED_DIR/venv.ready`. The Makefile uses it when that file
#     is there, and never syncs (UV_NO_SYNC).
#   - On a pull request, the fast lane's plan: every stage's test files (tests/ci/select_tests.py --plan)
#     in `$CI_SHARED_DIR/plan/<stage>`, which scripts/ci/fast-lane.sh reads, and a `skip` line for each
#     stage that has nothing to run, so ci-tools starts no container for it.
#   - On a push, a `skip` line for each split stage whose test files are all paused
#     (tests/paused_model_tests.txt), so it starts no container either. On a pull request the plan
#     already leaves such a stage empty.
# The two run side by side. A part that fails leaves nothing behind, and the stages then do it themselves
# as before; the command always exits 0.
#
# Usage: CI_SHARED_DIR=DIR CI_EVENT=pull_request|push scripts/ci/prepare.sh
set -u

shared=${CI_SHARED_DIR:?CI_SHARED_DIR must name the shared folder of the run}
cd "$(dirname "$0")/../.." || exit 0

environment() {
  local venv="$shared/venv"
  if ! UV_PROJECT_ENVIRONMENT=$venv UV_LINK_MODE=symlink ./scripts/ci/timed.sh "uv sync (shared venv)" ./scripts/ci/uv-sync.sh; then
    echo "prepare: the shared environment did not build; each stage syncs its own" >&2
    rm -rf "$venv" "$venv.uv-tmp"
    return 0
  fi
  # uv compiles only the files it copies, and a symlinked venv has none; Python would otherwise compile
  # every module again in each process, since it cannot write the read-only venv. Some packages ship
  # files that are not valid Python 3 (test data), so compileall's status is not the build's.
  # shellcheck disable=SC2016 # the inner shell expands $1 and $2
  ./scripts/ci/timed.sh "compile bytecode (shared venv)" sh -c '"$1" -m compileall -q -j 0 "$2" >/dev/null 2>&1 || true' sh "$venv/bin/python" "$venv/lib"
  rm -rf "$venv.uv-tmp"
  touch "$shared/venv.ready"
}

plan() {
  local dir="$shared/plan" file stage
  if ! ./scripts/ci/timed.sh "test plan" python3 -m tests.ci.select_tests --plan "$dir" origin/master; then
    echo "prepare: the test plan failed; each stage selects its own tests" >&2
    rm -rf "$dir"
    return 0
  fi
  {
    # scripts/ci/fast-lane.sh skips `scripts` on every pull request, and `perf` runs on master only (ci.yaml).
    echo "scripts fast-lane: scripts runs on master; skipped on a pull request"
    echo "perf perf runs on master only; a pull request does not gate its rates"
    for file in "$dir"/*; do
      stage=${file##*/}
      if [ "$stage" != unit ] && [ ! -s "$file" ]; then
        echo "$stage fast-lane: $stage skipped: no test of it reaches the changed files"
      fi
    done
  } >"$shared/skip"
  echo "prepare: the stages each run their files in $dir; skipped before they start:"
  cut -d' ' -f1 "$shared/skip" | xargs
}

paused() {
  local stages stage
  stages=$(python3 -m tests.ci.select_tests --empty-stages) || {
    echo "prepare: the paused stages are unknown; each runs and finds nothing to run" >&2
    return 0
  }
  [ -n "$stages" ] || return 0
  for stage in $stages; do
    echo "$stage fast-lane: $stage skipped: every test file of it is paused (tests/paused_model_tests.txt)"
  done >"$shared/skip"
  echo "prepare: skipped before they start, every test file paused: ${stages//$'\n'/ }"
}

environment &
env_pid=$!
if [ "${CI_EVENT:-}" = pull_request ]; then
  plan
else
  paused
fi
wait "$env_pid"
exit 0
