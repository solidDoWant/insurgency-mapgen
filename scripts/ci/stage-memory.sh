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
# The command starts only when its expected peak fits the memory budget (memory-gate.sh).
#
# When the command fails, the `FAILED`/`ERROR` test lines pytest recorded are repeated last.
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

# pytest writes the IDs of its failing tests to this file (tests/conftest.py); they
# are repeated last because the check-run text keeps only the end of the log, and
# the lines printed after pytest's summary would otherwise push them out of it.
# No pipe: the command's output goes straight to the log, as it always did.
failed_file=$(mktemp)
rm -f "$failed_file"
MAPGEN_STAGE_LABEL=$label MAPGEN_FAILED_TESTS_FILE=$failed_file "$(dirname "$0")/memory-gate.sh" "$label" "$@"
status=$?

if [ -n "$sampler" ]; then
	kill "$sampler" 2>/dev/null
	wait "$sampler" 2>/dev/null
fi
if [ -r "$cgroup/memory.peak" ]; then
	printf '::: peak memory of %s: %s MiB\n' "$label" "$(($(cat "$cgroup/memory.peak") / 1048576))"
fi
# At most 10 lines, so they fit in the kept tail.
if [ "$status" -ne 0 ] && [ -r "$failed_file" ]; then
	head -n 10 "$failed_file" | cut -c 1-200
fi
rm -f "$failed_file"
exit "$status"
