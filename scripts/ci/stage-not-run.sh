#!/usr/bin/env bash
# Print the test files that a stopped stage did not finish, as failures: `FAILED <file> - did not run: 3 of 12 tests`.
# A hang guard ends pytest early, and pytest names no test that never ran, so such a stage would look as if only its
# failed tests were wrong. scripts/agents/master_guard.py never counts a stopped stage as a test failure.
# The plan has the id of every test of the run, one per line; the times file has one "seconds node-id" line per setup,
# call or teardown report (tests/conftest.py writes both). A finished test has at least two reports: a skipped one
# has no call, and one that the guard interrupted has only its setup.
# Usage: stage-not-run.sh <plan-file> <times-file>
set -u
plan=${1:?usage: stage-not-run.sh <plan-file> <times-file>}
times=${2:?usage: stage-not-run.sh <plan-file> <times-file>}
if [ ! -s "$plan" ]; then
	echo "=== no test ran: the stage stopped before pytest had collected its tests ==="
	exit 0
fi
[ -r "$times" ] || times=/dev/null
awk '
	FILENAME == ARGV[1] { id = $0; sub(/^[^ ]+ /, "", id); reports[id]++; next }
	{ file = $0; sub(/::.*/, "", file); all[file]++; if (reports[$0] < 2) { missing[file]++; tests++ } }
	END {
		for (file in missing) files++
		if (!files) exit
		printf "=== %d tests in %d files did not run: the stage stopped first ===\n", tests, files
		for (file in missing) printf "FAILED %s - did not run: %d of %d tests\n", file, missing[file], all[file] | "LC_ALL=C sort"
	}' "$times" "$plan"
