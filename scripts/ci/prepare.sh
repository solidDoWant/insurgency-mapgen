#!/usr/bin/env bash
# The CI run's prepare command (ci.yaml `prepare`). ci-tools runs it once, before any stage starts, with
# CI_SHARED_DIR writable; every stage then sees that folder read-only. It does, once, what every
# stage used to do for itself:
#   - The Python environment, synced from uv.lock with its bytecode compiled, kept on the cache volume from
#     run to run. `$CI_SHARED_DIR/venv` links to it, then `$CI_SHARED_DIR/venv.ready` says it is usable. The
#     Makefile uses it when that file is there, and never syncs (UV_NO_SYNC). No stage may change it.
#   - The compiled programs of the time when each stage had a cache folder of its own (jax/<stage>), moved into
#     the folder that all stages share (jax/shared).
#   - On a pull request, the fast lane's plan: every stage's test files (tests/ci/select_tests.py --plan)
#     in `$CI_SHARED_DIR/plan/<stage>`, which scripts/ci/fast-lane.sh reads, and a `skip` line for each
#     stage that has nothing to run, so ci-tools starts no container for it.
#   - On a push, a `skip` line for each split stage whose test files are all paused
#     (tests/paused_model_tests.txt), so it starts no container either. On a pull request the plan
#     already leaves such a stage empty.
#   - In a quick push run whose commit is no longer master's head (scripts/ci/run-superseded.sh), a `skip` line for every
#     stage and nothing else: the newer commit has a run of its own. A daily run is never skipped for that.
#   - In a daily run (CI_PUSH_RUN=daily), a `skip` line for each daily stage but the part that this run plays
#     (tests/ci/sim_due.py, off without SIM_STAGES_PERIODIC=1).
# The two run side by side. A part that fails leaves nothing behind, and the stages then do it themselves
# as before; the command always exits 0.
#
# Usage: CI_SHARED_DIR=DIR CI_EVENT=pull_request|push scripts/ci/prepare.sh
set -u

shared=${CI_SHARED_DIR:?CI_SHARED_DIR must name the shared folder of the run}
cd "$(dirname "$0")/../.." || exit 0

environment() {
  local venv="$shared/venv" all kept key
  # The environment stays on the cache volume, beside uv's cache, so the golden cache of the last good
  # master run carries it. The key holds what its compiled files depend on besides uv's own checks.
  all="$(uv cache dir)/run-venvs"
  key=$( { cat uv.lock; readlink -f "$(command -v python3)"; } | sha256sum | cut -c1-16)
  kept="$all/$key"
  if [ -f "$kept/compiled" ]; then
    echo "prepare: using the kept environment $kept"
  else
    echo "prepare: no kept environment for this uv.lock and Python; building $kept"
    rm -rf "$all"
  fi
  # Always sync: it installs this repository's own packages, and does nothing for what is already there.
  # UV_NO_SYNC (the Makefile sets it once an environment is ready) would make uv-sync.sh keep the old one as it is.
  if ! env -u UV_NO_SYNC UV_PROJECT_ENVIRONMENT="$kept" UV_LINK_MODE=hardlink ./scripts/ci/timed.sh "uv sync (shared venv)" ./scripts/ci/uv-sync.sh; then
    echo "prepare: the shared environment did not build; each stage syncs its own" >&2
    rm -rf "$all"
    return 0
  fi
  rm -rf "$kept.uv-tmp"
  if [ ! -f "$kept/compiled" ]; then
    # uv does not compile what it links. Python would otherwise compile every module again in each run.
    # Some packages ship files that are not valid Python 3 (test data): compile_dir reports them and goes on, and
    # that is fine. It fails only if it was stopped, or one of its workers was. Then this run uses what is there,
    # and without the marker the next run builds the environment again.
    if ./scripts/ci/timed.sh "compile bytecode (shared venv)" "$kept/bin/python" -c \
      'import compileall, sys; compileall.compile_dir(sys.argv[1], quiet=2, workers=0)' "$kept/lib"; then
      touch "$kept/compiled"
    else
      echo "prepare: compiling the bytecode did not finish; the next run builds the environment again" >&2
    fi
  fi
  ln -s "$kept" "$venv"
  touch "$shared/venv.ready"
}

share_programs() {
  local all shared_programs folder
  all="$(uv cache dir)/jax"
  shared_programs="$all/shared"
  mkdir -p "$shared_programs/compile-misses"
  for folder in "$all"/*/; do
    [ -d "$folder" ] && [ "$folder" != "$shared_programs/" ] || continue
    # A program has the same name in every folder that holds it. mv keeps the time of its last write, which decides what is dropped first.
    find "$folder" -maxdepth 1 -name '*-cache' -exec mv -n -t "$shared_programs" {} +
    [ ! -d "$folder/compile-misses" ] || find "$folder/compile-misses" -type f -exec mv -n -t "$shared_programs/compile-misses" {} +
    rm -rf "$folder"
    echo "prepare: moved the compiled programs of ${folder%/} to $shared_programs"
  done
}

plan() {
  local dir="$shared/plan" file stage
  if ! ./scripts/ci/timed.sh "test plan" python3 -m tests.ci.select_tests --plan "$dir" origin/master; then
    echo "prepare: the test plan failed; each stage selects its own tests" >&2
    rm -rf "$dir"
    return 0
  fi
  {
    # `perf` runs on master only (ci.yaml).
    echo "perf perf runs on master only; a pull request does not gate its rates"
    echo "quick quick sums up a push run only"
    echo "daily daily sums up a push run only"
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

periodic_sim() {
  local lines
  # The lines are added only when the command succeeds, so a failure leaves every stage to run.
  lines=$(python3 -m tests.ci.sim_due) || {
    echo "prepare: cannot tell which daily stages are due; every stage runs" >&2
    return 0
  }
  [ -z "$lines" ] || printf '%s\n' "$lines" >>"$shared/skip"
}

superseded() {
  local note stage
  # RUN_SUPERSEDED: another check, for the tests.
  # shellcheck disable=SC2086 # a command and its arguments
  note=$(${RUN_SUPERSEDED:-sh ./scripts/ci/run-superseded.sh} "$(git rev-parse HEAD)") || return 1
  # ci-tools ignores the names of stages that this run does not have.
  sed -n '/^stages:/,/^[a-z]/s/^  \([a-z0-9-]*\):$/\1/p' ci.yaml | while read -r stage; do
    echo "$stage superseded: $note"
  done >"$shared/skip"
  echo "prepare: $note; every stage is skipped"
}

if [ "${CI_EVENT:-}" = push ] && [ -z "${CI_PUSH_RUN:-}" ] && superseded; then
  exit 0
fi
share_programs
environment &
env_pid=$!
if [ "${CI_EVENT:-}" = pull_request ]; then
  plan
else
  paused
  [ "${CI_PUSH_RUN:-}" != daily ] || periodic_sim
fi
wait "$env_pid"
exit 0
