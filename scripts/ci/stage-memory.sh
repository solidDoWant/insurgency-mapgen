#!/usr/bin/env bash
# Runs a CI stage command and prints the memory it used, so the stage log shows
# how close the pod's dind sidecar gets to its limit. The exit status is the
# command's. Prints nothing it cannot read; it never fails the stage.
#
# While the command runs, `docker stats --no-stream` is sampled (see below)
# when a docker daemon answers, so the log has the memory of every stage
# container over time.
# At the end it prints the peak of the stage container's own cgroup
# (memory.peak; MEMORY_CGROUP_DIR overrides /sys/fs/cgroup for tests).
#
# When the command fails, the `FAILED`/`ERROR` test lines are repeated last.
#
# Usage: scripts/ci/stage-memory.sh LABEL COMMAND [ARGS...]
set -u

label=$1
shift
cgroup=${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}

# Every MEMORY_SAMPLE_EVERY seconds (default 10) one line is printed with the
# memory of each stage container and their sum, and the highest sum seen so
# far, so a log cut short by an out-of-memory kill still shows who peaked.
sampler=
if [ "${MEMORY_SAMPLE_EVERY:-10}" != 0 ] && command -v docker >/dev/null 2>&1; then
	(
		sleep "${MEMORY_SAMPLE_AFTER:-20}"
		best=0
		while true; do
			out=$(timeout 20 docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2>&1 | head -n 20)
			line=$(printf '%s\n' "$out" | awk '
				function mib(v) { n = v + 0; if (v ~ /GiB/) n *= 1024; else if (v ~ /KiB/) n /= 1024; else if (v ~ /MiB/) ; else n /= 1048576; return n }
				NF >= 2 { m = mib($2); sum += m; list = list sprintf(" %s=%d", $1, m) }
				END { printf "%d%s", sum, list }')
			total=${line%% *}
			if [ "${total:-0}" -gt "$best" ] 2>/dev/null; then best=$total; fi
			echo "::: memory during $label: total ${line%% *} MiB (peak so far $best MiB): ${line#* }"
			sleep "${MEMORY_SAMPLE_EVERY:-10}"
		done
	) &
	sampler=$!
fi

# The output is copied to a file so the failing test IDs can be repeated as the
# last lines: the check-run text keeps only the end of the log, and the lines
# printed after pytest's summary would otherwise push the IDs out of it.
log=$(mktemp)
"$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}

if [ -n "$sampler" ]; then
	kill "$sampler" 2>/dev/null
	wait "$sampler" 2>/dev/null
fi
if [ -r "$cgroup/memory.peak" ]; then
	printf '::: peak memory of %s: %s MiB\n' "$label" "$(($(cat "$cgroup/memory.peak") / 1048576))"
fi
if [ "$status" -ne 0 ]; then
	# Node IDs only (no message), at most 10, so they fit in the kept tail.
	failed=$(sed -n -E 's/^((FAILED|ERROR) [^ ]+\.py::[^ ]+).*/\1/p' "$log" | awk '!seen[$0]++' | head -n 10)
	[ -z "$failed" ] || printf '%s\n' "$failed"
fi
rm -f "$log"
exit "$status"
