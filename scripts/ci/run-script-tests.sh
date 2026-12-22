#!/usr/bin/env bash
# Runs script tests, each as its own program: the slow ones at the same time as the rest, and the rest one
# after another. Prints the time of each. A file that fails, or runs past SCRIPT_TEST_TIMEOUT seconds (default
# 300; the slowest file takes about 100 s in CI), fails the run, and the others still run.
#
# `make test-scripts` passes every script test (SCRIPT_TESTS in the Makefile), and a pull request the ones its
# change reaches (scripts/ci/fast-lane.sh).
#
# Usage: scripts/ci/run-script-tests.sh TEST...    (paths from the repository root)
set -u

run() {
  ./scripts/ci/timed.sh "${1##*/}" timeout -s INT -k 10 "${SCRIPT_TEST_TIMEOUT:-300}" "./$1"
}

pids=()
rest=()
for test in "$@"; do
  case $test in
    scripts/agents/scheduler_test.py | scripts/agents/wait-ci_test.sh | scripts/ci/memory-gate_test.py)
      run "$test" &
      pids+=("$!")
      ;;
    *) rest+=("$test") ;;
  esac
done

status=0
for test in "${rest[@]}"; do
  run "$test" || status=1
done
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
