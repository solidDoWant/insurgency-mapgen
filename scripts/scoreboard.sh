#!/usr/bin/env bash
# Runs every acceptance test (a pytest test named on a `Tests:` line of a
# checklist scenario, docs/acceptance/phase-N.md), corpus tests included, and
# prints the scoreboard for the phase's checklist,
# docs/acceptance/phase-$PHASE.md (default 1): one line per scenario (pass,
# fail, not run, no test, operator, manual) and the number passing out of the
# automated scenarios. A scenario with an empty `Tests:` line is `no test`:
# not passing.
#
# Corpus and service tests run only when MAPGEN_LIVE_TESTS=1 (a service test
# sends real builds to the live build service); without it their scenarios show
# `live: not run`. With it, corpus tests also need the corpus (MAPGEN_CORPUS,
# default /workspace/corpus) and skip otherwise, so their scenarios show `not run`.
#
# The scoreboard is also written to build/scoreboard/scoreboard.txt, with the
# test output in build/scoreboard/pytest.log (SCOREBOARD_OUT moves the directory).
# A pytest run killed by its timeout (SCOREBOARD_TIMEOUT, default 90m) prints
# `TIMED OUT` in place of the scoreboard and exits 1. A failing test does not stop the
# scoreboard: it shows as fail.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

phase="${PHASE:-1}"
checklist="docs/acceptance/phase-$phase.md"
[[ -f "$checklist" ]] || { echo "scoreboard: no checklist $checklist" >&2; exit 2; }

out="${SCOREBOARD_OUT:-build/scoreboard}"
results="$out/results"
rm -rf "$out"
mkdir -p "$results"

checklist_args=()
for file in docs/acceptance/phase-*.md; do checklist_args+=(--checklist "$file"); done
mapfile -t ids < <(./scripts/acceptance-scoreboard.py --pytest-ids "${checklist_args[@]}") || exit 1
if ((${#ids[@]} > 0)); then
	echo "scoreboard: running ${#ids[@]} acceptance tests (log: $out/pytest.log)" >&2
	# -p no:cacheprovider keeps the run from writing .pytest_cache. The run is memory-capped
	# (pytest-capped.sh), like every heavy command on the agents' VM. The time limit does not count its wait for a run slot.
	RUN_CAPPED_TIMEOUT="${SCOREBOARD_TIMEOUT:-90m}" ./scripts/agents/pytest-capped.sh -m "" -p no:cacheprovider --junitxml="$results/pytest.xml" "${ids[@]}" \
		>"$out/pytest.log" 2>&1
	status=$?
	if ((status == 124 || status == 137)); then
		# A killed pytest writes no results; scenarios would all read `not run`,
		# like a missing corpus. Say what happened instead.
		{
			echo "Phase $phase ($checklist)"
			echo "scoreboard: TIMED OUT: pytest was killed after ${SCOREBOARD_TIMEOUT:-90m}; no results."
			echo "See $out/pytest.log for the last test output."
		} | tee "$out/scoreboard.txt" >&2
		exit 1
	elif ((status != 0)); then
		echo "scoreboard: some acceptance tests failed or skipped; see $out/pytest.log" >&2
	fi
else
	echo "scoreboard: no acceptance tests to run" >&2
fi

{
	echo "Phase $phase ($checklist)"
	./scripts/acceptance-scoreboard.py --checklist "$checklist" --results "$results" --sources .
} | tee "$out/scoreboard.txt"
