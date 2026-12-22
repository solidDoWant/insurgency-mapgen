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
# A stage run with MEMORY_GATE_NOWAIT=1 starts at once, whatever runs, and its plan counts against the budget
# of the stages that start after it: on a pull request the stages every run has (`unit`, `lint`, `docs`) start
# together, and the split stages wait for the memory they leave.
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
# Cold plan: a `sim` stage whose JAX compile cache is cold (cold_reason below) compiles most of its
# programs again, which can take longer than the stage's own tests. At most MEMORY_GATE_COLD_MAX
# (default 2; 0 turns the limit off) such stages run at once, whatever the memory budget would admit,
# so they share the pod's cores with fewer others. A cold stage waiting for that limit does not hold
# back a stage that could start. The wait at this gate never counts against a stage's hang guard:
# ci.yaml starts the guard (`timeout`) inside the gate's command.
#
# The budget is MEMORY_BUDGET_PERCENT (default 80) of the pod limit:
# MEMORY_POD_LIMIT_MIB (default 8192, the push pod's dind limit in .tekton/push.yaml), or the cgroup's memory.max
# when that is lower.
#
# Usage: scripts/ci/memory-gate.sh LABEL COMMAND [ARGS...]
set -u

label=$1
shift

# Expected peak of each stage in MiB: the highest peak of its last five master runs that measured it,
# rounded up to a multiple of 64 MiB. Only runs with the stage's current test files count, so a stage that
# was split off another, or gave files to one, starts its window again; a stage no run has measured yet
# plans the highest peak of the stages its files came from. Lower values let stages start together whose
# real peaks add up past the dind limit; the sidecar then stalls and every stage runs into its hang guard.
# The runs: the last five master runs of each stage up to push-2sgvx (2026-12-16 22:22Z), from 2026-12-15 on.
# `sim-7` and `sim-5` plan their peak measured in one local process with the test-memory release of tests/conftest.py
# (1,770 and 2,170 MiB; the master runs before it peaked at 4,166 and 3,787 MiB) plus 256 MiB for the xdist
# controller and page cache; the next master runs replace them. `perf` plans the 1.6 GiB its stage showed
# in the run tables of the same runs. `lint` plans the 710 MiB of one local `make lint` (nearly all of it ty with two
# threads); the next master runs replace it. `sim-12` to `sim-15` have no master run yet; their files came
# from all the shards, so they plan the highest shard peak (`sim-4`). A master run measured `sim-5`, `sim-12`,
# `sim-13`, `sim-slow` and `sim-slow-3` at 2,111, 2,459, 1,829, 1,947 and 1,808 MiB; those five plan that peak rounded up to 64 MiB
# (the old plans of 2,432 to 3,968 MiB kept stages waiting for up to an hour), and `sim-14` and `sim-15`, still unmeasured, plan the `sim-12` peak.
# tests/ci/test_sim_groups.py checks that every
# `sim` shard's plan fits the pull request pod. docs/dev/ci-fast-lane.md says how to refresh this table.
expected_mib() {
	case $1 in
	sim) echo 2304 ;;
	sim-2) echo 2688 ;;
	sim-3) echo 2944 ;;
	sim-4) echo 3968 ;;
	sim-5) echo 2176 ;;
	sim-6) echo 2624 ;;
	sim-7) echo 2048 ;;
	sim-8) echo 2624 ;;
	sim-9) echo 2816 ;;
	sim-10) echo 3008 ;;
	sim-11) echo 3648 ;;
	sim-12) echo 2496 ;;
	sim-13) echo 1856 ;;
	sim-14) echo 2496 ;;
	sim-15) echo 2496 ;;
	sim-pipeline) echo 4544 ;;
	sim-slow) echo 2048 ;;
	sim-slow-2) echo 2944 ;;
	sim-slow-3) echo 1856 ;;
	unit) echo 2496 ;;
	solve) echo 576 ;;
	lint) echo 768 ;;
	perf) echo 1664 ;;
	*) echo 0 ;;
	esac
}

# Expected run time of each stage in seconds, not counting its wait at this gate: it orders the
# queue only. Measured on master runs (wall minus queued seconds; `sim-8` on push-bv6xh, the rest on push-5kkvj); a value stays when it is
# within 2 times of that measurement. `sim-5`, `sim-slow` and `sim-slow-2` hold the estimated times of their files after two
# files moved between them (measured on a slow node: wall minus queued seconds, then summed); a master run replaces them.
# `sim` and `sim-2` to `sim-15` are sharded from the file times (tests/ci/sim_groups.py), so each holds 1260 s, the bound the shards
# plan under (each plans about 935 s, the 45 s fixed cost included, which leaves about 25% for new files); tests/ci/test_sim_groups.py bounds the plan and this value.
# `sim-pipeline` holds the summed times of its files in tests/ci/file_seconds.json. `perf` holds about the
# time of its push runs (164 to 221 s). `lint` holds an estimate for a loaded pod: `make lint` takes 7 s on a free machine.
expected_seconds() {
	case $1 in
	sim-5) echo 1260 ;;
	sim-8) echo 1260 ;;
	sim) echo 1260 ;;
	sim-9) echo 1260 ;;
	sim-4) echo 1260 ;;
	sim-2) echo 1260 ;;
	sim-7) echo 1260 ;;
	sim-6) echo 1260 ;;
	sim-slow-3) echo 1130 ;;
	sim-3) echo 1260 ;;
	sim-10) echo 1260 ;;
	sim-11) echo 1260 ;;
	sim-12) echo 1260 ;;
	sim-13) echo 1260 ;;
	sim-14) echo 1260 ;;
	sim-15) echo 1260 ;;
	sim-slow-2) echo 830 ;;
	sim-pipeline) echo 974 ;;
	sim-slow) echo 1320 ;;
	unit) echo 135 ;;
	solve) echo 75 ;;
	lint) echo 60 ;;
	perf) echo 250 ;;
	*) echo 0 ;;
	esac
}

# A pull request run (MEMORY_GATE_PLAN=pull-request) runs only a few files of a stage, one at a time, so its peak is
# far below the master peak above. A split stage's pull request command plans the files it runs
# (MEMORY_EXPECTED_MIB from scripts/ci/fast-lane.sh and tests/ci/file_peaks.py); this table is its plan when one of
# them has no measured peak.
# A stage plans the highest peak its `::: stage-table` line showed in its last five
# pull request runs, plus 10% (rounded up); a stage with no such run keeps its master plan (`sim-8` and `solve` had none).
# `sim-12` to `sim-15` had none either; they plan the highest pull request plan of the other shards, since their master
# plan does not fit the pull request pod.
# `sim-3` and `sim-slow-2` had one run, `sim-10` three, `sim-pipeline` and `sim-slow-3` four. `unit` plans the 2,460 MiB
# the gate sampled for the `unit` stage alone in a run whose selection reached sim-adjacent unit tests, plus 10%; its
# stage-table line is not used, since it includes the stages that started beside it. The runs: the
# `insurgency-mapgen-pull-request-` runs from 2026-12-14 04:26Z to 10:05Z. `docs` plans the highest
# `stage-docs=` sample of the stage-memory lines in the 146 pull request runs from 2026-12-15 12:00Z
# to 2026-12-17 06:35Z (298 MiB), and `lint` the 710 MiB of one local `make lint`, each plus 10%, rounded up to 64 MiB;
# they start at once (MEMORY_GATE_NOWAIT).
# docs/dev/ci-fast-lane.md says how to refresh this table.
pull_request_mib() {
	case $1 in
	lint) echo 832 ;;
	docs) echo 384 ;;
	sim) echo 3161 ;;
	sim-4) echo 2823 ;;
	sim-5) echo 2823 ;;
	sim-6) echo 2823 ;;
	sim-7) echo 3161 ;;
	sim-8) echo 3161 ;;
	sim-9) echo 3161 ;;
	sim-10) echo 3161 ;;
	sim-11) echo 3161 ;;
	sim-12) echo 3161 ;;
	sim-13) echo 3161 ;;
	sim-14) echo 3161 ;;
	sim-15) echo 3161 ;;
	sim-pipeline) echo 2653 ;;
	sim-slow) echo 1719 ;;
	sim-slow-2) echo 2332 ;;
	sim-slow-3) echo 2382 ;;
	sim-2) echo 3161 ;;
	sim-3) echo 3161 ;;
	unit) echo 2706 ;;
	*) echo 0 ;;
	esac
}

mine=${MEMORY_EXPECTED_MIB:-$(expected_mib "$label")}
if [ -z "${MEMORY_EXPECTED_MIB:-}" ] && [ "${MEMORY_GATE_PLAN:-}" = pull-request ]; then
	pr=$(pull_request_mib "$label")
	[ "$pr" -le 0 ] || mine=$pr
fi
mysecs=${MEMORY_EXPECTED_SECONDS:-$(expected_seconds "$label")}
dir=${MEMORY_GATE_DIR:-.ci-memory-gate}
stale=${MEMORY_GATE_STALE:-60}
poll=${MEMORY_GATE_POLL:-2}
# A stage named here goes before the others (a pull request run sets it to `unit`, the one that always runs).
first=${MEMORY_GATE_FIRST:-}
cold_max=${MEMORY_GATE_COLD_MAX:-2}

# Why this stage's JAX compile cache is cold, or nothing (exit 1) when it is warm or not a JAX `sim` stage.
# The cache keeps the commit its last run saved and that run's cache hits and misses (tests/compile_budget.py
# writes compile-misses/STAGE.commit and STAGE.stats.json). JAX keys its cache per program, so a change to
# src/mapgen/sim recompiles only the programs it touches: it makes the cache cold only when the last run
# already missed more than MEMORY_GATE_COLD_MISS_PERCENT (default 25) of its programs, as a run on an empty
# or evicted cache does. A change to uv.lock (a new JAX or XLA) changes every key and always makes it cold.
# The check is cautious: no saved commit or no saved counts, or a commit git cannot compare (a shallow clone),
# counts as cold.
cold_reason() {
	local cache=${JAX_COMPILATION_CACHE_DIR:-} saved status hits misses
	case $label in sim | sim-*) ;; *) return 1 ;; esac
	[ -n "$cache" ] || return 1
	saved=$(head -n 1 "$cache/compile-misses/$label.commit" 2>/dev/null)
	if [ -z "$saved" ]; then
		echo "no commit saved in its compile cache"
		return 0
	fi
	git diff --quiet "$saved" HEAD -- uv.lock 2>/dev/null
	status=$?
	case $status in
	0) ;;
	1)
		echo "uv.lock changed since its cache's commit ${saved:0:12}"
		return 0
		;;
	*)
		echo "git cannot compare HEAD with its cache's commit ${saved:0:12}"
		return 0
		;;
	esac
	git diff --quiet "$saved" HEAD -- src/mapgen/sim 2>/dev/null
	status=$?
	case $status in
	0) return 1 ;;
	1) ;;
	*)
		echo "git cannot compare HEAD with its cache's commit ${saved:0:12}"
		return 0
		;;
	esac
	# src/mapgen/sim changed: judge the cache by its last run.
	hits=$(sed -n 's/.*"hits": *\([0-9][0-9]*\).*/\1/p' "$cache/compile-misses/$label.stats.json" 2>/dev/null | head -n 1)
	misses=$(sed -n 's/.*"misses": *\([0-9][0-9]*\).*/\1/p' "$cache/compile-misses/$label.stats.json" 2>/dev/null | head -n 1)
	if [ -z "$hits" ] || [ -z "$misses" ]; then
		echo "src/mapgen/sim changed since its cache's commit ${saved:0:12} and no cache counts are saved"
		return 0
	fi
	if [ "$((misses * 100))" -gt "$(((hits + misses) * ${MEMORY_GATE_COLD_MISS_PERCENT:-25}))" ]; then
		echo "src/mapgen/sim changed since its cache's commit ${saved:0:12} and its last run missed $misses of $((hits + misses)) programs"
		return 0
	fi
	return 1
}
cold=0
why_cold=
if [ "$cold_max" -gt 0 ] && why_cold=$(cold_reason); then
	cold=1
fi

limit=${MEMORY_POD_LIMIT_MIB:-8192}
max=$(cat "${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}/memory.max" 2>/dev/null || true)
if [ -n "$max" ] && [ "$max" -gt 0 ] 2>/dev/null && [ "$((max / 1048576))" -lt "$limit" ]; then
	limit=$((max / 1048576))
fi
budget=$((limit * ${MEMORY_BUDGET_PERCENT:-80} / 100))

if [ "$mine" -le 0 ] || ! mkdir -p "$dir" 2>/dev/null; then
	exec "$@"
fi

# The files of live stages whose name starts with $1, as "MiB label" lines (a waiting stage's line also
# has its expected seconds and its cold flag before the label).
live() {
	local f mtime mib
	for f in "$dir"/"$1".*; do
		[ -f "$f" ] || continue
		# A stage that ends now removes its file between the test above and here; without a time
		# the arithmetic below would fail and drop every stage listed after it.
		mtime=$(stat -c %Y "$f" 2>/dev/null) || continue
		if [ "$(($(date +%s) - mtime))" -gt "$stale" ]; then
			continue
		fi
		# The file can also go between the age check and the read.
		mib=$(cat "$f" 2>/dev/null) || continue
		printf '%s %s\n' "$mib" "${f#"$dir/$1."}"
	done
}

lock="$dir/lock"
# Fails when the gate directory is gone (the run's tree is being removed): no lock can ever be taken then.
take_lock() {
	until mkdir "$lock" 2>/dev/null; do
		[ -d "$dir" ] || return 1
		# A lock held for over 10 s was left by a killed stage.
		if [ "$(($(date +%s) - $(stat -c %Y "$lock" 2>/dev/null || date +%s)))" -gt 10 ]; then
			rmdir "$lock" 2>/dev/null
		fi
		sleep 0.1
	done
}

# Give the other stages a moment to register, so the order really holds.
[ "${MEMORY_GATE_NOWAIT:-}" = 1 ] || sleep "${MEMORY_GATE_SETTLE:-3}"
# A waiting stage's file holds its MiB, its expected seconds and 1 when its JAX cache is cold.
echo "$mine $mysecs $cold" >"$dir/wait.$label"
started=$SECONDS
last_log=$SECONDS
log_every=${MEMORY_GATE_LOG_EVERY:-60}
while true; do
	if ! take_lock; then
		echo "::: memory gate: $label starts ungated: the gate directory $dir is gone" >&2
		break
	fi
	running_list=$(live run)
	running=$(printf '%s\n' "$running_list" | awk '{ s += $1 } END { print s + 0 }')
	# Running stages on a cold JAX cache (their run file is live and they left a cold marker).
	cold_running=$(printf '%s\n' "$running_list" | while read -r _ l; do
		[ -n "$l" ] && [ -e "$dir/cold.$l" ] && echo "$l"
	done | wc -l)
	cold_full=0
	if [ "$cold_max" -gt 0 ] && [ "$cold_running" -ge "$cold_max" ]; then cold_full=1; fi
	# Waiting stages that go before this one and are about to start (they fit now, or the pod is empty,
	# and the cold limit lets them).
	ahead=$(live wait | awk -v m="$mine" -v s="$mysecs" -v l="$label" -v r="$running" -v b="$budget" -v first="$first" -v cf="$cold_full" '
		function goes_before(om, os, ol) {
			if ((ol == first) != (l == first)) return ol == first
			if (om * os != m * s) return om * os > m * s
			if (om != m) return om > m
			return ol < l
		}
		goes_before($1 + 0, $2 + 0, $NF) && (r == 0 || r + $1 <= b) && !(NF >= 4 && $3 == 1 && cf) { n++ }
		END { print n + 0 }')
	# An empty pod admits the first stage even when it is over the budget; otherwise any stage
	# that fits beside the running ones starts. A cold stage also waits while the cold limit is reached.
	# A MEMORY_GATE_NOWAIT stage starts at once.
	if [ "${MEMORY_GATE_NOWAIT:-}" = 1 ] || { [ "$ahead" -eq 0 ] && { [ "$cold" -eq 0 ] || [ "$cold_full" -eq 0 ]; } &&
		{ [ "$running" -eq 0 ] || [ "$((running + mine))" -le "$budget" ]; }; }; then
		[ "$cold" -eq 0 ] || : >"$dir/cold.$label"
		echo "$mine" >"$dir/run.$label"
		rm -f "$dir/wait.$label"
		rmdir "$lock"
		break
	fi
	if [ "$((SECONDS - last_log))" -ge "$log_every" ]; then
		last_log=$SECONDS
		echo "::: memory gate: $label waits $((SECONDS - started)) s for memory: expected $mine MiB, running $running MiB ($(printf '%s\n' "$running_list" | awk 'NF { printf "%s=%s ", $2, $1 }')), budget $budget MiB$([ "$cold" -eq 0 ] || echo ", cold JAX cache: $cold_running of at most $cold_max cold stages running")" >&2
	fi
	touch "$dir/wait.$label"
	rmdir "$lock"
	sleep "$poll"
done
# The seconds spent waiting, for the stage's table line (MEMORY_GATE_WAITED_FILE), so a slow stage can be told from a queued one.
[ -z "${MEMORY_GATE_WAITED_FILE:-}" ] || echo "$((SECONDS - started))" >"$MEMORY_GATE_WAITED_FILE" 2>/dev/null || true
echo "::: memory plan of $label: expected $mine MiB, budget $budget MiB, running ${running:-0} MiB, waited $((SECONDS - started)) s, planned run $mysecs s" >&2
[ "$cold" -eq 0 ] || echo "::: memory plan of $label: cold JAX cache ($why_cold): at most $cold_max cold sim stages run at once" >&2

# The heartbeat ends with the gate, even when the gate is killed without its EXIT trap, and holds none of
# the gate's output: a caller that reads the gate's output to its end would otherwise wait for it.
(
	while kill -0 "$$" 2>/dev/null; do
		sleep 5
		touch "$dir/run.$label" 2>/dev/null
	done
) </dev/null >/dev/null 2>&1 &
beat=$!
# shellcheck disable=SC2329  # runs from the EXIT trap
release() {
	kill "$beat" 2>/dev/null
	rm -f "$dir/run.$label" "$dir/wait.$label" "$dir/cold.$label"
}
trap release EXIT
"$@"
status=$?
exit "$status"
