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
# Every stage shares the pod's cores, so each gets a thread budget: one thread per BLAS/OpenMP
# pool and a single-threaded XLA CPU backend (MAPGEN_STAGE_THREADS overrides the number).
# Values already set in the environment win. The end of the log also shows the CPU seconds the
# stage used (cgroup cpu.stat) beside its wall time; CPU seconds far under wall time times the
# cores granted mean the stage waited for cores.
#
# It also prints one `::: stage-table:` line (name, wall seconds, CPU seconds, peak
# memory), so a run stopped by a timeout still shows the finished stages' lines in their logs. When
# STAGE_TABLE_FILE is set, the line is also appended to that file. The wall time includes the seconds
# the stage queued at the memory gate (`queued`): a stage that waited is not a slower stage.
#
# No stage may use more than MEMORY_STAGE_BUDGET_MIB (default 6144) of the pod's memory. The sampler
# notes the first sample over it and the test pytest had last started (tests/conftest.py writes it to
# MAPGEN_CURRENT_TEST_FILE); when the command ends, a stage that went over fails and names that test.
# With several pytest workers the named test is one of those running at the time.
#
# On a push run it stamps the end of the stage on the cache volume, for tests/ci/sim_refill.py.
#
# When the command fails, the `FAILED`/`ERROR` test lines pytest recorded are repeated last.
#
# Usage: scripts/ci/stage-memory.sh LABEL COMMAND [ARGS...]
set -u

label=$1
shift
cgroup=${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}

threads=${MAPGEN_STAGE_THREADS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-$threads}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-$threads}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$threads}
case ${XLA_FLAGS:-} in
*xla_cpu_multi_thread_eigen*) ;;
*) export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$threads" ;;
esac

cpu_usec() {
	awk '$1 == "usage_usec" { print $2 }' "$cgroup/cpu.stat" 2>/dev/null
}
cpu_start=$(cpu_usec)
wall_start=$SECONDS

over_file=$(mktemp)
rm -f "$over_file"
current_test_file=$(mktemp)
export MAPGEN_CURRENT_TEST_FILE=$current_test_file
budget_mib=${MEMORY_STAGE_BUDGET_MIB:-6144}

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
			own=$(printf '%s\n' "${line#* }" | tr ' ' '\n' | sed -n "s/^stage-$label=//p" | head -n 1)
			if [ "${own:-0}" -gt "$budget_mib" ] 2>/dev/null && [ ! -e "$over_file" ]; then
				printf '%s MiB while running %s\n' "$own" "$(head -n 1 "$current_test_file" 2>/dev/null)" >"$over_file"
			fi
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
times_file=$(mktemp)
rm -f "$times_file"
cache_file=$(mktemp)
export MAPGEN_RESULT_CACHE_FILE=$cache_file
waited_file=$(mktemp)
MEMORY_GATE_WAITED_FILE=$waited_file MAPGEN_STAGE_LABEL=$label MAPGEN_FAILED_TESTS_FILE=$failed_file MAPGEN_TEST_TIMES_FILE=$times_file "$(dirname "$0")/memory-gate.sh" "$label" "$@"
status=$?
waited_s=$(cat "$waited_file" 2>/dev/null || true)
rm -f "$waited_file"
case $waited_s in '' | *[!0-9]*) waited_s=0 ;; esac

if [ -n "$sampler" ]; then
	kill "$sampler" 2>/dev/null
	wait "$sampler" 2>/dev/null
fi
cpu_end=$(cpu_usec)
cpu_s=-
peak_mib=-
if [ -n "$cpu_start" ] && [ -n "$cpu_end" ]; then
	cpu_s=$(((cpu_end - cpu_start) / 1000000))
fi
if [ -r "$cgroup/memory.peak" ]; then
	peak_mib=$(($(cat "$cgroup/memory.peak") / 1048576))
fi
table_line=$(printf '::: stage-table: %s wall %s s, cpu %s s, peak %s MiB, queued %s s' "$label" "$((SECONDS - wall_start))" "$cpu_s" "$peak_mib" "$waited_s")
if [ "$cpu_s" != - ] || [ "$peak_mib" != - ]; then
	printf '%s\n' "$table_line"
fi
if [ -n "${STAGE_TABLE_FILE:-}" ]; then
	printf '%s\n' "$table_line" >>"$STAGE_TABLE_FILE" 2>/dev/null || true
fi
# "0 of N" in run after run means that the result cache is dead (tests/ci/result_cache.py).
if [ -s "$cache_file" ]; then
	printf '::: result cache of %s: %s test files skipped\n' "$label" "$(cat "$cache_file")"
fi
rm -f "$cache_file"
if [ "$cpu_s" != - ]; then
	printf '::: cpu of %s: %s s of %s s wall\n' "$label" "$cpu_s" "$((SECONDS - wall_start))"
fi
if [ "$peak_mib" != - ]; then
	printf '::: peak memory of %s: %s MiB\n' "$label" "$peak_mib"
fi
if [ -s "$over_file" ]; then
	printf '::: stage %s went over its memory budget of %s MiB: %s\n' "$label" "$budget_mib" "$(cat "$over_file")"
	if [ "$status" -eq 0 ]; then status=1; fi
fi
rm -f "$over_file" "$current_test_file"
# A hang guard (timeout's 124, or 137 after its KILL) ends pytest before its own time tables.
if { [ "$status" -eq 124 ] || [ "$status" -eq 137 ]; } && [ -s "$times_file" ]; then
	"$(dirname "$0")/stage-times.sh" "$times_file"
fi
rm -f "$times_file"
# At most 10 lines, so they fit in the kept tail.
if [ "$status" -ne 0 ] && [ -r "$failed_file" ]; then
	head -n 10 "$failed_file" | cut -c 1-200
fi
rm -f "$failed_file"
# A failed stage counts too: what it compiled is in the cache.
if [ "${CI_EVENT:-}" = push ]; then
	stamps=$(uv cache dir 2>/dev/null)/sim-refill
	case $label in sim | sim-*) set -- "$stamps/any" "$stamps/$label" ;; *) set -- "$stamps/any" ;; esac
	{ [ "$stamps" != /sim-refill ] && mkdir -p "$stamps" && touch "$@"; } 2>/dev/null || echo "::: no refill stamp for $label" >&2
fi
exit "$status"
