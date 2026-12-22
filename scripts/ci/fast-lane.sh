#!/usr/bin/env bash
# The pull request run of a test stage. A pull request gets the fast lane: the `unit` stage runs only
# the unit tests that reach a changed file (tests/ci/select_tests.py), minus the test files that already
# passed with the same inputs (scripts/ci/cached-tests.sh), and a split stage (sim,
# sim-2 to sim-40, sim-slow to sim-slow-3, sim-pipeline, solve) runs only its test files that changed or import a changed
# file, or is skipped when none does; the `scripts` stage runs only the test files select_tests.script_tests
# picks, with scripts/ci/run-script-tests.sh as on master, or is skipped. `master` runs
# every stage; no label gives a pull request a full run.
#
# A split stage's COMMAND is the memory gate around `make test-selected-py`; it starts, and waits for
# memory, only when the stage has files to run.
#
# The run's prepare command (scripts/ci/prepare.sh) works out every stage's selection once, before any stage
# starts, into $CI_SHARED_DIR/plan/<stage>; a stage reads its file there and only falls back to the selector
# when there is none.
#
# Usage: scripts/ci/fast-lane.sh STAGE COMMAND [ARGS...]
set -u

# The test files of STAGE: the run's plan when it has one, else the selector's answer.
plan=${CI_SHARED_DIR:+$CI_SHARED_DIR/plan}
select_tests() {
  if [ -n "$plan" ] && [ -f "$plan/$1" ]; then
    cat "$plan/$1"
  elif [ "$1" = unit ]; then
    python3 -m tests.ci.select_tests origin/master
  else
    python3 -m tests.ci.select_tests --stage "$1" origin/master
  fi
}

stage=$1
shift

if [ "$stage" = scripts ]; then
  selected=$(select_tests "$stage") || exit 1
  if [ -z "$selected" ]; then
    echo "fast-lane: $stage skipped: no test of it reaches the changed files"
    exit 0
  fi
  echo "fast-lane: $stage runs only the test files that reach the changed files:"
  echo "$selected"
  # shellcheck disable=SC2086  # one argument per file
  exec ./scripts/ci/run-script-tests.sh $selected
fi

if [ "$stage" != unit ]; then
  # A split stage runs only its test files that reach a changed file, and skips when none does. Its workers
  # stay within what the stage's pull request command sets (PYTEST_WORKERS), which is its memory plan.
  selected=$(select_tests "$stage") || exit 1
  if [ -z "$selected" ]; then
    echo "fast-lane: $stage skipped: no test of it reaches the changed files"
    exit 0
  fi
  count=$(printf '%s\n' "$selected" | wc -l)
  cap=${PYTEST_WORKERS:-1}
  [ "$count" -ge "$cap" ] || cap=$count
  echo "fast-lane: $stage runs only the test files that reach the changed files ($cap workers):"
  echo "$selected"
  # The memory gate plans the measured peaks of these files (tests/ci/file_peaks.py), not the stage's heaviest
  # file; with a file that has no measured peak it keeps the stage's own plan.
  if [ "${MEMORY_GATE_PLAN:-}" = pull-request ] && [ -z "${MEMORY_EXPECTED_MIB:-}" ]; then
    # shellcheck disable=SC2086  # one argument per file
    mib=$(python3 -m tests.ci.file_peaks plan $selected 2>/dev/null) || mib=
    if [ -n "$mib" ]; then
      echo "fast-lane: $stage plans $mib MiB, from the measured peaks of its files"
      export MEMORY_EXPECTED_MIB="$mib"
    fi
  fi
  # The rest of the command line (the memory gate and `make test-selected-py`) runs only now, so a
  # stage that is skipped never waits for memory.
  export PYTEST_WORKERS="$cap" PYTEST_DIST=loadgroup TESTS="${selected//$'\n'/ }"
  exec "$@"
fi

selected=$(select_tests unit) || exit 1
echo "fast-lane: unit runs only the tests that reach the changed files:"
echo "$selected"
# shellcheck disable=SC2086
exec ./scripts/ci/cached-tests.sh $selected
