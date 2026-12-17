#!/usr/bin/env bash
# Runs unit test files, skipping the ones that already passed with the same inputs (tests/ci/result_cache.py).
# Usage: scripts/ci/cached-tests.sh [TEST-FILE-OR-FOLDER...]    (no argument: every test file of the unit stage)
#
# The saved keys live in `$(uv cache dir)/test-results`, which the golden cache of the last finished master
# run carries. Only a run with MAPGEN_SAVE_TEST_RESULTS=1 (master) saves keys: of every file it ran when all passed,
# and of the files with no failed test when pytest ran every test and some failed (a red master still fills the
# cache with the rest). An interrupted or killed run saves nothing.
# The workers follow the tests that run: PYTEST_WORKERS = min(4, max(ceil(tests / 100), ceil(measured seconds / 90))), and at most
# MAPGEN_MAX_PYTEST_WORKERS when it is set.
set -eu

store="$(uv cache dir)/test-results"
if [ "$#" -eq 0 ]; then
  mapfile -t all < <(python3 -m tests.ci.result_cache unit-tests)
  set -- "${all[@]}"
fi
entries=("$@")

mapfile -t run < <(python3 -m tests.ci.result_cache filter "$store" "${entries[@]}")
if [ "${#run[@]}" -eq 0 ]; then
  echo "cached-tests: every selected test file already passed with the same inputs; nothing to run"
  exit 0
fi
PYTEST_WORKERS=$(python3 -m tests.ci.result_cache workers "${run[@]}")
export PYTEST_WORKERS
echo "cached-tests: running ${#run[@]} test files with $PYTEST_WORKERS workers"

# pytest writes its exit status (tests/conftest.py) and its failed test IDs; the stage wrapper may already
# collect the failed IDs (scripts/ci/stage-memory.sh), and this reads the same file.
exit_file=$(mktemp)
if [ -z "${MAPGEN_FAILED_TESTS_FILE:-}" ]; then
  MAPGEN_FAILED_TESTS_FILE=$(mktemp)
  export MAPGEN_FAILED_TESTS_FILE
fi
status=0
MAPGEN_PYTEST_EXIT_FILE=$exit_file make test-selected-py TESTS="${run[*]}" || status=$?
pytest_status=$(cat "$exit_file" 2>/dev/null || true)
rm -f "$exit_file"

if [ "${MAPGEN_SAVE_TEST_RESULTS:-}" = 1 ]; then
  if [ "$status" -eq 0 ]; then
    python3 -m tests.ci.result_cache record "$store" "${run[@]}"
    echo "cached-tests: saved the results of the test files that passed"
  elif [ "$pytest_status" = 1 ]; then
    python3 -m tests.ci.result_cache record-passed "$store" "$MAPGEN_FAILED_TESTS_FILE" "${run[@]}"
  fi
fi
exit "$status"
