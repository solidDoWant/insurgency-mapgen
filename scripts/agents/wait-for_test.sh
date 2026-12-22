#!/usr/bin/env bash
# Tests scripts/agents/wait-for.sh.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/wait-for.sh"
work=$(mktemp -d)
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$work"' EXIT
log=$work/run.log

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" >&2
	exit 1
}
# wait_for STATUS MIN MAX SECONDS WHAT: waits for `done` in the log; it must take MIN to MAX seconds.
wait_for() {
	local got=0 began=$SECONDS
	"$script" "$log" '^done' "$4" >"$work/out" 2>&1 || got=$?
	[[ $got -eq $1 ]] || fail "$5: exit $got, want $1"
	((SECONDS - began >= $2 && SECONDS - began <= $3)) || fail "$5: took $((SECONDS - began)) s, want $2 to $3"
}

(echo start; sleep 5; echo "done"; sleep 20) >"$log" &
run=$!
wait_for 0 3 9 30 "a match in a run that goes on"
grep -qx start "$work/out" || fail "the end of the log is not printed"
kill "$run"

(echo start; sleep 5; echo crashed) >"$log" &
wait_for 4 5 12 30 "a run that ends without a match"
grep -qx crashed "$work/out" || fail "the last output of a run that ended is not printed"
wait_for 4 1 6 30 "a run that ended before the call"

(sleep 30) >"$log" &
run=$!
tail -f "$log" >/dev/null &
reader=$!
wait_for 3 3 6 3 "a run that goes on"
grep -q 'last written' "$work/out" || fail "the age of the log is not printed"
kill "$run"
wait_for 4 1 6 30 "a log that somebody still reads"
kill "$reader"

(sleep 2; echo "done" >"$log.new"; mv "$log.new" "$log") &
rm "$log"
wait_for 0 1 6 30 "a log that does not exist yet"
echo "wait-for_test.sh: ok"
