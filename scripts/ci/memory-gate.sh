#!/usr/bin/env bash
# Starts a CI stage command only when its expected peak memory fits the budget
# left by the stages already running, then runs it. All stages of a push run
# start at once in one pod under the dind sidecar's memory limit, and their
# peaks add up; this queues the ones that do not fit. The exit status is the
# command's.
#
# The stages share the source tree, so they share the gate directory
# (MEMORY_GATE_DIR, default .ci-memory-gate in the working directory). Each
# running stage keeps a file `run.LABEL` with its expected MiB, touched every
# few seconds; each waiting stage keeps `wait.LABEL`. A file not touched for
# MEMORY_GATE_STALE seconds (default 60) belongs to a dead stage and is ignored.
# The stage named by MEMORY_GATE_FIRST, when set, goes before all others; then the waiting stage
# with the most expected MiB x seconds goes first (expected_seconds below): a simulation of the
# stages' plans and run times gave a shorter run with this order than with the biggest or the longest
# stage first. Then the bigger one; ties go to the label that sorts first. A smaller stage
# that fits beside the running stages does not wait for a bigger one that does not: the pod
# would sit idle. While a stage waits it logs one line a minute (MEMORY_GATE_LOG_EVERY seconds)
# with the budget and what runs now.
# A stage with no expected peak in the table below, or with no usable gate
# directory, runs at once.
#
# The budget is MEMORY_BUDGET_PERCENT (default 80) of the pod limit:
# MEMORY_POD_LIMIT_MIB (default 12288), or the cgroup's memory.max when that is lower.
#
# Usage: scripts/ci/memory-gate.sh LABEL COMMAND [ARGS...]
set -u

label=$1
shift

# Expected peak of each stage in MiB: the highest peak of the last two master runs that ran
# every stage, rounded up (a stage measured on one run only gets 10% more). Lower values let stages start together whose real peaks add up past
# the dind limit; the sidecar then stalls and every stage runs into its hang guard.
expected_mib() {
	case $1 in
	sim-pipeline) echo 4736 ;;
	sim-4) echo 6336 ;;
	sim) echo 2816 ;;
	sim-5) echo 2624 ;;
	# Measured on one master run with its own files (1,727 MiB), plus 10% until a second run confirms it. The 4,736 MiB copied from
	# sim-pipeline held that much budget idle and kept the stages behind it waiting.
	sim-10) echo 1920 ;;
	sim-3) echo 3136 ;;
	sim-7) echo 4224 ;;
	# A stage that was split off another, or took files from one, plans the highest peak of the stages its
	# files came from until a master run measures its own.
	sim-6) echo 2816 ;;
	sim-8) echo 3072 ;;
	sim-9) echo 2688 ;;
	sim-2) echo 2688 ;;
	# Measured on one master run (3,159 MiB), plus 10%.
	sim-slow) echo 3520 ;;
	unit) echo 2304 ;;
	# Measured on one master run with their own files (4,109 and 3,795 MiB), plus 10% until a second run confirms them.
	sim-slow-2) echo 4544 ;;
	sim-slow-3) echo 4224 ;;
	solve) echo 768 ;;
	*) echo 0 ;;
	esac
}

# Expected run time of each stage in seconds, not counting its wait at this gate: it orders the
# queue only. Measured on a master run where one was (wall minus queued seconds); sim, sim-2, sim-5,
# sim-6, sim-8, sim-9 and unit had not finished there and use the sum of their files' test times
# from an earlier run. sim-slow-2 takes off the hand-over tests' shared play and the curriculum run
# the command test now reads from sim-pipeline (about 586 s).
expected_seconds() {
	case $1 in
	sim-5) echo 1750 ;;
	sim-8) echo 1580 ;;
	sim) echo 1480 ;;
	sim-9) echo 1460 ;;
	sim-4) echo 1400 ;;
	sim-2) echo 1230 ;;
	sim-7) echo 1220 ;;
	sim-6) echo 1200 ;;
	sim-slow-3) echo 1130 ;;
	sim-3) echo 990 ;;
	sim-10) echo 920 ;;
	sim-slow-2) echo 600 ;;
	sim-pipeline) echo 910 ;;
	sim-slow) echo 720 ;;
	unit) echo 360 ;;
	solve) echo 160 ;;
	*) echo 0 ;;
	esac
}

# A pull request run (MEMORY_GATE_PLAN=pull-request) runs only a few files of a stage, one at a time, so its peak is
# far below the master peak above. A stage that ran in the pull request runs below plans the highest peak its
# `::: stage-table` line showed there, plus 10% (rounded up); any other stage keeps its master plan. `unit` is left
# out: it goes first and its pull request peak includes the stages that start beside it. The runs: 2026-12-12 17:00Z
# to 20:55Z, 36 pull request runs. docs/dev/ci-fast-lane.md says how to refresh this table.
pull_request_mib() {
	case $1 in
	sim) echo 3474 ;;
	sim-4) echo 4151 ;;
	sim-5) echo 1582 ;;
	sim-6) echo 2078 ;;
	sim-7) echo 4011 ;;
	sim-8) echo 3161 ;;
	sim-9) echo 1333 ;;
	sim-10) echo 2477 ;;
	sim-pipeline) echo 2775 ;;
	sim-slow) echo 1931 ;;
	sim-slow-2) echo 4152 ;;
	*) echo 0 ;;
	esac
}

mine=${MEMORY_EXPECTED_MIB:-$(expected_mib "$label")}
if [ -z "${MEMORY_EXPECTED_MIB:-}" ] && [ "${MEMORY_GATE_PLAN:-}" = pull-request ] && [ "$mine" -gt 0 ]; then
	pr=$(pull_request_mib "$label")
	[ "$pr" -le 0 ] || mine=$pr
fi
mysecs=${MEMORY_EXPECTED_SECONDS:-$(expected_seconds "$label")}
dir=${MEMORY_GATE_DIR:-.ci-memory-gate}
stale=${MEMORY_GATE_STALE:-60}
poll=${MEMORY_GATE_POLL:-2}
# A stage named here goes before the others (a pull request run sets it to `unit`, the one that always runs).
first=${MEMORY_GATE_FIRST:-}

limit=${MEMORY_POD_LIMIT_MIB:-12288}
max=$(cat "${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}/memory.max" 2>/dev/null || true)
if [ -n "$max" ] && [ "$max" -gt 0 ] 2>/dev/null && [ "$((max / 1048576))" -lt "$limit" ]; then
	limit=$((max / 1048576))
fi
budget=$((limit * ${MEMORY_BUDGET_PERCENT:-80} / 100))

if [ "$mine" -le 0 ] || ! mkdir -p "$dir" 2>/dev/null; then
	exec "$@"
fi

# The files of live stages whose name starts with $1, as "MiB label" lines.
live() {
	local f mtime
	for f in "$dir"/"$1".*; do
		[ -f "$f" ] || continue
		# A stage that ends now removes its file between the test above and here; without a time
		# the arithmetic below would fail and drop every stage listed after it.
		mtime=$(stat -c %Y "$f" 2>/dev/null) || continue
		if [ "$(($(date +%s) - mtime))" -gt "$stale" ]; then
			continue
		fi
		printf '%s %s\n' "$(cat "$f")" "${f#"$dir/$1."}"
	done
}

lock="$dir/lock"
take_lock() {
	until mkdir "$lock" 2>/dev/null; do
		# A lock held for over 10 s was left by a killed stage.
		if [ "$(($(date +%s) - $(stat -c %Y "$lock" 2>/dev/null || date +%s)))" -gt 10 ]; then
			rmdir "$lock" 2>/dev/null
		fi
		sleep 0.1
	done
}

# Give the other stages a moment to register, so the order really holds.
sleep "${MEMORY_GATE_SETTLE:-3}"
# A waiting stage's file holds its MiB and its expected seconds.
echo "$mine $mysecs" >"$dir/wait.$label"
started=$SECONDS
last_log=$SECONDS
log_every=${MEMORY_GATE_LOG_EVERY:-60}
while true; do
	take_lock
	running_list=$(live run)
	running=$(printf '%s\n' "$running_list" | awk '{ s += $1 } END { print s + 0 }')
	# Waiting stages that go before this one and are about to start (they fit now, or the pod is empty).
	ahead=$(live wait | awk -v m="$mine" -v s="$mysecs" -v l="$label" -v r="$running" -v b="$budget" -v first="$first" '
		function goes_before(om, os, ol) {
			if ((ol == first) != (l == first)) return ol == first
			if (om * os != m * s) return om * os > m * s
			if (om != m) return om > m
			return ol < l
		}
		goes_before($1 + 0, $2 + 0, $3) && (r == 0 || r + $1 <= b) { n++ }
		END { print n + 0 }')
	# An empty pod admits the first stage even when it is over the budget; otherwise any stage
	# that fits beside the running ones starts.
	if [ "$ahead" -eq 0 ] && { [ "$running" -eq 0 ] || [ "$((running + mine))" -le "$budget" ]; }; then
		echo "$mine" >"$dir/run.$label"
		rm -f "$dir/wait.$label"
		rmdir "$lock"
		break
	fi
	if [ "$((SECONDS - last_log))" -ge "$log_every" ]; then
		last_log=$SECONDS
		echo "::: memory gate: $label waits $((SECONDS - started)) s for memory: expected $mine MiB, running $running MiB ($(printf '%s\n' "$running_list" | awk 'NF { printf "%s=%s ", $2, $1 }')), budget $budget MiB" >&2
	fi
	touch "$dir/wait.$label"
	rmdir "$lock"
	sleep "$poll"
done
# The seconds spent waiting, for the stage's table line (MEMORY_GATE_WAITED_FILE), so a slow stage can be told from a queued one.
[ -z "${MEMORY_GATE_WAITED_FILE:-}" ] || echo "$((SECONDS - started))" >"$MEMORY_GATE_WAITED_FILE" 2>/dev/null || true
echo "::: memory plan of $label: expected $mine MiB, budget $budget MiB, running $running MiB, waited $((SECONDS - started)) s" >&2

(
	while true; do
		sleep 5
		touch "$dir/run.$label"
	done
) &
beat=$!
# shellcheck disable=SC2329  # runs from the EXIT trap
release() {
	kill "$beat" 2>/dev/null
	rm -f "$dir/run.$label" "$dir/wait.$label"
}
trap release EXIT
"$@"
status=$?
exit "$status"
