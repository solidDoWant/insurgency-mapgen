#!/usr/bin/env bash
# Print the test files that a stopped or killed stage did not finish: `NOT RUN <file>: 3 of 12 tests`.
# A hang guard ends pytest early, and pytest names no test that never ran, so such a stage would look as if only its
# failed tests were wrong. The lines say NOT RUN and not FAILED: scripts/agents/master_guard.py takes a FAILED line of a
# stage that was killed (137, with no line of the hang guard) for a failed test, and would revert the commit.
# The plan has the id of every test of the run, one per line, and a line "done <id>" for each one that finished
# (tests/conftest.py writes both).
# Usage: stage-not-run.sh <plan-file>
set -u
plan=${1:?usage: stage-not-run.sh <plan-file>}
if [ ! -s "$plan" ]; then
	echo "=== no test ran: the stage stopped before pytest had collected its tests ==="
	exit 0
fi
awk '
	/^done / { finished[substr($0, 6)] = 1; next }
	{ planned[$0] = 1 }
	END {
		for (id in planned) {
			file = id; sub(/::.*/, "", file); all[file]++
			if (!(id in finished)) { missing[file]++; tests++ }
		}
		for (file in missing) files++
		if (!files) exit
		printf "=== %d tests in %d files did not run: the stage stopped first ===\n", tests, files
		for (file in missing) printf "NOT RUN %s: %d of %d tests\n", file, missing[file], all[file] | "LC_ALL=C sort"
	}' "$plan"
