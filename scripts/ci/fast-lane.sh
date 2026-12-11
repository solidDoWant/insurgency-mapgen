#!/usr/bin/env bash
# The pull request run of a test stage. A pull request gets the fast lane: the `unit` stage runs only
# the unit tests that reach a changed file (tests/ci/select_tests.py), minus the test files that already
# passed with the same inputs (scripts/ci/cached-tests.sh), and the stages that exist only for size (sim,
# sim-2, sim-3, sim-4, sim-5, sim-slow, sim-slow-2, sim-pipeline, solve, scripts) are skipped. `master` runs
# every stage; no label gives a pull request a full run.
#
# Usage: scripts/ci/fast-lane.sh STAGE FULL-COMMAND [ARGS...]
set -u

stage=$1
shift

if [ "$stage" != unit ]; then
  echo "fast-lane: $stage runs on master; skipped on a pull request"
  exit 0
fi

selected=$(python3 -m tests.ci.select_tests origin/master) || exit 1
echo "fast-lane: unit runs only the tests that reach the changed files:"
echo "$selected"
# shellcheck disable=SC2086
exec ./scripts/ci/cached-tests.sh $selected
