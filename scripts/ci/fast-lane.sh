#!/usr/bin/env bash
# The pull request run of a test stage. A pull request gets the fast lane: the `unit` stage runs only
# the unit tests that import a changed file (tests/ci/select_tests.py), and the stages that exist only for
# size (sim, sim-slow, solve, scripts) are skipped. The label `ci:full` (in TEST_GUARD_PR_LABELS, the
# variable test-guard reads) gives the full stage. If the label list is unavailable the full stage runs.
#
# Usage: scripts/ci/fast-lane.sh STAGE FULL-COMMAND [ARGS...]
set -u

stage=$1
shift

if [ "${TEST_GUARD_PR_LABELS+set}" != set ]; then
  echo "fast-lane: the pull request's labels are unknown; running the full $stage stage" >&2
  exec "$@"
fi
case ",${TEST_GUARD_PR_LABELS// /}," in
  *,ci:full,*)
    echo "fast-lane: the pull request has the ci:full label; running the full $stage stage"
    exec "$@"
    ;;
esac

if [ "$stage" != unit ]; then
  echo "fast-lane: $stage runs on master and on a pull request with the ci:full label; skipped"
  exit 0
fi

selected=$(python3 -m tests.ci.select_tests origin/master) || exit 1
if [ "$selected" = all ]; then
  echo "fast-lane: the change can alter any test; running the full unit stage"
  exec "$@"
fi
echo "fast-lane: unit runs only the tests that reach the changed files:"
echo "$selected"
exec make test-selected-py TESTS="${selected//$'\n'/ }"
