#!/usr/bin/env bash
# Runs a CI stage command and prints the memory it used, so the stage log shows
# how close the pod's dind sidecar gets to its limit. The exit status is the
# command's. Prints nothing it cannot read; it never fails the stage.
#
# While the command runs, `docker stats --no-stream` is printed once after
# MEMORY_SAMPLE_AFTER seconds (default 45) when a docker daemon answers, so the
# log has the memory of every stage container at about the busiest time.
# At the end it prints the peak of the stage container's own cgroup
# (memory.peak; MEMORY_CGROUP_DIR overrides /sys/fs/cgroup for tests).
#
# Usage: scripts/ci/stage-memory.sh LABEL COMMAND [ARGS...]
set -u

label=$1
shift
cgroup=${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}

sampler=
if [ "${MEMORY_SAMPLE_AFTER:-45}" != 0 ] && command -v docker >/dev/null 2>&1; then
	(
		sleep "${MEMORY_SAMPLE_AFTER:-45}"
		echo "::: docker stats during $label"
		timeout 20 docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' 2>&1 | head -n 20
	) &
	sampler=$!
fi

"$@"
status=$?

if [ -n "$sampler" ]; then
	kill "$sampler" 2>/dev/null
	wait "$sampler" 2>/dev/null
fi
if [ -r "$cgroup/memory.peak" ]; then
	printf '::: peak memory of %s: %s MiB\n' "$label" "$(($(cat "$cgroup/memory.peak") / 1048576))"
fi
exit "$status"
