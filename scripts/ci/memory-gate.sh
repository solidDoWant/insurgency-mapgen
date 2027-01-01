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
# The stage named by MEMORY_GATE_FIRST (`unit`) goes before all others; then the waiting stage
# with the most expected MiB x seconds goes first (expected_seconds below): a simulation of the
# stages' plans and run times gave a shorter run with this order than with the biggest or the longest
# stage first. Then the bigger one; ties go to the label that sorts first. A smaller stage
# that fits beside the running stages does not wait for a bigger one that does not: the pod
# would sit idle. While a stage waits it logs one line a minute (MEMORY_GATE_LOG_EVERY seconds)
# with the budget and what runs now.
# A stage with no expected peak in the table below, or with no usable gate
# directory, runs at once.
#
# On a push run each stage also gets its own memory limit when it starts: its plan plus MEMORY_STAGE_HEADROOM_MIB
# (default 1024), set on its container with `docker update`. The plans of the running stages add up to at most the
# budget, so one stage that grows to its limit still fits the pod, and past it that stage fails alone instead of
# the dind sidecar with every stage. It says so in its log ("killed or crashed"), which the red-master guard reads
# as an infrastructure failure, not as a failed test.
#
# The limits of the running stages can add up to more than the pod (two stages: up to the budget plus twice the
# headroom), and the plans can be under the real peaks. So the first stage with a limit of its own also caps the
# cgroup that holds every stage container, at the dind sidecar's limit minus MEMORY_RESERVE_MIB (default 640, for
# dockerd and its helpers). When the stages together reach it, the kernel kills a process inside one of them, never
# dockerd with every stage, and that stage says so.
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
# The runs: the last five master runs of each stage up to push-r4hg6 (2026-12-22 07:15Z), from 2026-12-21 on; for `sim` to
# `sim-40` the last three full ones that ended by 13:26Z (push-r4hg6, push-spbrf, push-dlkds), and at least 2048 and the
# peaks of their files in tests/ci/file_peaks.json, because many files are newer than those runs. `sim-slow-2`, whose
# files are paused, keeps the only peak it has. `perf` plans the 2967 MiB that its two processes and their parent took in a
# local run (2026-12-22), plus 10%. `lint` plans the 710 MiB of one local `make lint` (nearly all of it ty with two threads);
# the next master runs replace it.
# `sim` to `sim-5` plan their peaks in the first quick run with stages of their own (push-zcl97, 2026-12-23: 2533 MiB for
# test_parity_guard.py, at most 2029 for the files of the other three; `sim` has a third of the file that took 2629).
# Since then `sim-2` plans 2368, so that three of the quick stages fit together: in the last four quick runs no stage
# took over 2701 MiB, which its own limit (plan and headroom) leaves room for.
# `sim-29` is test_level2exam.py alone, which starts processes of its own: its workers reached the limit of 4288 MiB, so
# it plans 3968, the largest plan of a stage, and its own limit is above that.
# `make refresh-stage-tables` sets the rows of `sim` to `sim-101` for the files each has now.
# tests/ci/test_sim_groups.py checks that every
# `sim` shard's plan fits the pull request pod. docs/dev/ci-fast-lane.md says how to refresh this table.
expected_mib() {
	case $1 in
	sim) echo 2112 ;;
	sim-2) echo 2368 ;;
	sim-3) echo 2048 ;;
	sim-4) echo 2048 ;;
	sim-5) echo 2048 ;;
	sim-6) echo 2496 ;;
	sim-7) echo 2368 ;;
	sim-8) echo 3200 ;;
	sim-9) echo 2368 ;;
	sim-10) echo 2368 ;;
	sim-11) echo 2688 ;;
	sim-12) echo 2240 ;;
	sim-13) echo 1152 ;;
	sim-14) echo 3520 ;;
	sim-15) echo 3200 ;;
	sim-16) echo 2880 ;;
	sim-17) echo 3392 ;;
	sim-18) echo 2880 ;;
	sim-19) echo 2688 ;;
	sim-20) echo 2816 ;;
	sim-21) echo 3392 ;;
	sim-22) echo 2624 ;;
	sim-23) echo 2688 ;;
	sim-24) echo 2560 ;;
	sim-25) echo 3456 ;;
	sim-26) echo 3392 ;;
	sim-27) echo 2944 ;;
	sim-28) echo 3520 ;;
	sim-29) echo 3520 ;;
	sim-30) echo 2880 ;;
	sim-31) echo 3456 ;;
	sim-32) echo 3456 ;;
	sim-33) echo 2688 ;;
	sim-34) echo 2944 ;;
	sim-35) echo 2816 ;;
	sim-36) echo 3456 ;;
	sim-37) echo 3392 ;;
	sim-38) echo 3520 ;;
	sim-39) echo 2816 ;;
	sim-40) echo 3520 ;;
	sim-41) echo 3456 ;;
	sim-42) echo 3520 ;;
	sim-43) echo 2944 ;;
	sim-44) echo 3392 ;;
	sim-45) echo 3520 ;;
	sim-46) echo 2560 ;;
	sim-47) echo 2880 ;;
	sim-48) echo 3520 ;;
	sim-49) echo 3456 ;;
	sim-50) echo 2944 ;;
	sim-51) echo 2560 ;;
	sim-52) echo 3456 ;;
	sim-53) echo 2816 ;;
	sim-54) echo 3456 ;;
	sim-55) echo 3456 ;;
	sim-56) echo 3520 ;;
	sim-57) echo 2688 ;;
	sim-58) echo 3456 ;;
	sim-59) echo 2432 ;;
	sim-60) echo 2368 ;;
	sim-61) echo 2688 ;;
	sim-62) echo 2880 ;;
	sim-63) echo 3136 ;;
	sim-64) echo 2880 ;;
	sim-65) echo 3200 ;;
	sim-66) echo 3584 ;;
	sim-67) echo 3456 ;;
	sim-68) echo 3456 ;;
	sim-69) echo 2688 ;;
	sim-70) echo 3456 ;;
	sim-71) echo 3456 ;;
	sim-72) echo 2816 ;;
	sim-73) echo 2688 ;;
	sim-74) echo 2880 ;;
	sim-75) echo 2880 ;;
	sim-76) echo 3520 ;;
	sim-77) echo 2752 ;;
	sim-78) echo 3456 ;;
	sim-79) echo 2880 ;;
	sim-80) echo 3392 ;;
	sim-81) echo 2560 ;;
	sim-82) echo 3456 ;;
	sim-83) echo 2368 ;;
	sim-84) echo 3456 ;;
	sim-85) echo 3392 ;;
	sim-86) echo 2944 ;;
	sim-87) echo 3456 ;;
	sim-88) echo 3392 ;;
	sim-89) echo 3200 ;;
	sim-90) echo 3200 ;;
	sim-91) echo 3200 ;;
	sim-92) echo 3200 ;;
	sim-93) echo 3200 ;;
	sim-94) echo 3200 ;;
	sim-95) echo 3200 ;;
	sim-96) echo 3200 ;;
	sim-97) echo 3200 ;;
	sim-98) echo 3200 ;;
	sim-99) echo 3200 ;;
	sim-100) echo 3200 ;;
	sim-101) echo 3200 ;;
	sim-pipeline) echo 3968 ;;
	sim-slow) echo 3584 ;;
	sim-slow-2) echo 2944 ;;
	sim-slow-3) echo 3840 ;;
	sim-unit-a) echo 2688 ;;
	sim-unit-b) echo 2688 ;;
	sim-unit-c) echo 2688 ;;
	sim-unit-d) echo 2688 ;;
	sim-unit-e) echo 2688 ;;
	sim-unit-f) echo 2688 ;;
	sim-unit-g) echo 2688 ;;
	sim-unit-h) echo 2688 ;;
	sim-jit-smoke) echo 1664 ;;
	sim-jit-smoke-a) echo 1664 ;;
	sim-jit-smoke-b) echo 1664 ;;
	build-unit) echo 1408 ;;
	ci-tests) echo 768 ;;
	unit) echo 1152 ;;
	solve) echo 384 ;;
	lint) echo 768 ;;
	perf) echo 3264 ;;
	*) echo 0 ;;
	esac
}

# Expected run time of each stage in seconds, not counting its wait at this gate: it orders the
# queue only. Measured on master runs (wall minus queued seconds; `sim-8` on push-bv6xh, the rest on push-5kkvj); a value stays when it is
# within 2 times of that measurement. `sim-5` and `sim-slow` hold the estimated times of their files after two
# files moved between them (measured on a slow node: wall minus queued seconds, then summed), and `sim-slow-2` the summed
# times in tests/ci/file_seconds.json of the files it runs (not those of its paused ones). A master run replaces them.
# `sim` and `sim-2` to `sim-101` are sharded from the file times (tests/ci/sim_groups.py), so each holds 900 s, the bound the shards
# plan under; tests/ci/test_sim_groups.py bounds the plan and this value.
# `sim-pipeline` holds the summed times of its files in tests/ci/file_seconds.json. `perf` holds about the
# time of its push runs (164 to 221 s). `lint` holds an estimate for a loaded pod: `make lint` takes 7 s on a free machine.
expected_seconds() {
	case $1 in
	sim-5) echo 700 ;;
	sim-8) echo 900 ;;
	sim) echo 900 ;;
	sim-9) echo 900 ;;
	sim-4) echo 900 ;;
	sim-2) echo 900 ;;
	sim-7) echo 900 ;;
	sim-6) echo 900 ;;
	sim-slow-3) echo 1130 ;;
	sim-3) echo 900 ;;
	sim-10) echo 900 ;;
	sim-11) echo 900 ;;
	sim-12) echo 900 ;;
	sim-13) echo 900 ;;
	sim-14) echo 900 ;;
	sim-15) echo 900 ;;
	sim-16) echo 900 ;;
	sim-17) echo 900 ;;
	sim-18) echo 900 ;;
	sim-19) echo 900 ;;
	sim-20) echo 900 ;;
	sim-21) echo 900 ;;
	sim-22) echo 900 ;;
	sim-23) echo 900 ;;
	sim-24) echo 900 ;;
	sim-25) echo 900 ;;
	sim-26) echo 900 ;;
	sim-27) echo 900 ;;
	sim-28) echo 900 ;;
	sim-29) echo 900 ;;
	sim-30) echo 900 ;;
	sim-31) echo 900 ;;
	sim-32) echo 900 ;;
	sim-33) echo 900 ;;
	sim-34) echo 900 ;;
	sim-35) echo 900 ;;
	sim-36) echo 900 ;;
	sim-37) echo 900 ;;
	sim-38) echo 900 ;;
	sim-39) echo 900 ;;
	sim-40) echo 900 ;;
	sim-41) echo 900 ;;
	sim-42) echo 900 ;;
	sim-43) echo 900 ;;
	sim-44) echo 900 ;;
	sim-45) echo 900 ;;
	sim-46) echo 900 ;;
	sim-47) echo 900 ;;
	sim-48) echo 900 ;;
	sim-49) echo 900 ;;
	sim-50) echo 900 ;;
	sim-51) echo 900 ;;
	sim-52) echo 900 ;;
	sim-53) echo 900 ;;
	sim-54) echo 900 ;;
	sim-55) echo 900 ;;
	sim-56) echo 900 ;;
	sim-57) echo 900 ;;
	sim-58) echo 900 ;;
	sim-59) echo 900 ;;
	sim-60) echo 900 ;;
	sim-61) echo 900 ;;
	sim-62) echo 900 ;;
	sim-63) echo 900 ;;
	sim-64) echo 900 ;;
	sim-65) echo 900 ;;
	sim-66) echo 900 ;;
	sim-67) echo 900 ;;
	sim-68) echo 900 ;;
	sim-69) echo 900 ;;
	sim-70) echo 900 ;;
	sim-71) echo 900 ;;
	sim-72) echo 900 ;;
	sim-73) echo 900 ;;
	sim-74) echo 900 ;;
	sim-75) echo 900 ;;
	sim-76) echo 900 ;;
	sim-77) echo 900 ;;
	sim-78) echo 900 ;;
	sim-79) echo 900 ;;
	sim-80) echo 900 ;;
	sim-81) echo 900 ;;
	sim-82) echo 900 ;;
	sim-83) echo 900 ;;
	sim-84) echo 900 ;;
	sim-85) echo 900 ;;
	sim-86) echo 900 ;;
	sim-87) echo 900 ;;
	sim-88) echo 900 ;;
	sim-89) echo 900 ;;
	sim-90) echo 900 ;;
	sim-91) echo 900 ;;
	sim-92) echo 900 ;;
	sim-93) echo 900 ;;
	sim-94) echo 900 ;;
	sim-95) echo 900 ;;
	sim-96) echo 900 ;;
	sim-97) echo 900 ;;
	sim-98) echo 900 ;;
	sim-99) echo 900 ;;
	sim-100) echo 900 ;;
	sim-101) echo 900 ;;
	sim-slow-2) echo 1114 ;;
	sim-pipeline) echo 3340 ;;
	sim-slow) echo 1320 ;;
	sim-unit-a) echo 200 ;;
	sim-unit-b) echo 200 ;;
	sim-unit-c) echo 200 ;;
	sim-unit-d) echo 200 ;;
	sim-unit-e) echo 200 ;;
	sim-unit-f) echo 200 ;;
	sim-unit-g) echo 200 ;;
	sim-unit-h) echo 200 ;;
	sim-jit-smoke) echo 300 ;;
	sim-jit-smoke-a) echo 300 ;;
	sim-jit-smoke-b) echo 300 ;;
	build-unit) echo 240 ;;
	ci-tests) echo 180 ;;
	unit) echo 564 ;;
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
# `sim-12` to `sim-101` had none either; they plan the highest pull request plan of the other shards, since their master
# plan does not fit the pull request pod.
# `sim-3` and `sim-slow-2` had one run, `sim-10` three, `sim-pipeline` and `sim-slow-3` four. `unit` runs only
# non-JAX single-process core unit tests (`make test-unit-core`, measured 768 MiB peak RSS) and plans 1,088 MiB
# (+42% headroom, rounded up to 64 MiB), allowing it to overlap with `sim-jit-smoke-a`/`b` (1,664 MiB each), `build-unit`
# (1,408 MiB), or `ci-tests` (768 MiB) inside the 2,867 MiB PR budget while staying serialized with `sim-unit-a`/`b`/`c`
# (2,176 MiB each). The runs: the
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
	sim-16) echo 3161 ;;
	sim-17) echo 3161 ;;
	sim-18) echo 3161 ;;
	sim-19) echo 3161 ;;
	sim-20) echo 3161 ;;
	sim-21) echo 3161 ;;
	sim-22) echo 3161 ;;
	sim-23) echo 3161 ;;
	sim-24) echo 3161 ;;
	sim-25) echo 3161 ;;
	sim-26) echo 3161 ;;
	sim-27) echo 3161 ;;
	sim-28) echo 3161 ;;
	sim-29) echo 3161 ;;
	sim-30) echo 3161 ;;
	sim-31) echo 3161 ;;
	sim-32) echo 3161 ;;
	sim-33) echo 3161 ;;
	sim-34) echo 3161 ;;
	sim-35) echo 3161 ;;
	sim-36) echo 3161 ;;
	sim-37) echo 3161 ;;
	sim-38) echo 3161 ;;
	sim-39) echo 3161 ;;
	sim-40) echo 3161 ;;
	sim-41) echo 3161 ;;
	sim-42) echo 3161 ;;
	sim-43) echo 3161 ;;
	sim-44) echo 3161 ;;
	sim-45) echo 3161 ;;
	sim-46) echo 3161 ;;
	sim-47) echo 3161 ;;
	sim-48) echo 3161 ;;
	sim-49) echo 3161 ;;
	sim-50) echo 3161 ;;
	sim-51) echo 3161 ;;
	sim-52) echo 3161 ;;
	sim-53) echo 3161 ;;
	sim-54) echo 3161 ;;
	sim-55) echo 3161 ;;
	sim-56) echo 3161 ;;
	sim-57) echo 3161 ;;
	sim-58) echo 3161 ;;
	sim-59) echo 3161 ;;
	sim-60) echo 3161 ;;
	sim-61) echo 3161 ;;
	sim-62) echo 3161 ;;
	sim-63) echo 3161 ;;
	sim-64) echo 3161 ;;
	sim-65) echo 3161 ;;
	sim-66) echo 3161 ;;
	sim-67) echo 3161 ;;
	sim-68) echo 3161 ;;
	sim-69) echo 3161 ;;
	sim-70) echo 3161 ;;
	sim-71) echo 3161 ;;
	sim-72) echo 3161 ;;
	sim-73) echo 3161 ;;
	sim-74) echo 3161 ;;
	sim-75) echo 3161 ;;
	sim-76) echo 3161 ;;
	sim-77) echo 3161 ;;
	sim-78) echo 3161 ;;
	sim-79) echo 3161 ;;
	sim-80) echo 3161 ;;
	sim-81) echo 3161 ;;
	sim-82) echo 3161 ;;
	sim-83) echo 3161 ;;
	sim-84) echo 3161 ;;
	sim-85) echo 3161 ;;
	sim-86) echo 3161 ;;
	sim-87) echo 3161 ;;
	sim-88) echo 3161 ;;
	sim-89) echo 3161 ;;
	sim-90) echo 3161 ;;
	sim-91) echo 3161 ;;
	sim-92) echo 3161 ;;
	sim-93) echo 3161 ;;
	sim-94) echo 3161 ;;
	sim-95) echo 3161 ;;
	sim-96) echo 3161 ;;
	sim-97) echo 3161 ;;
	sim-98) echo 3161 ;;
	sim-99) echo 3161 ;;
	sim-100) echo 3161 ;;
	sim-101) echo 3161 ;;
	sim-pipeline) echo 2653 ;;
	sim-slow) echo 1719 ;;
	sim-slow-2) echo 2332 ;;
	sim-slow-3) echo 2382 ;;
	sim-2) echo 3161 ;;
	sim-3) echo 3161 ;;
	sim-unit-a) echo 2688 ;;
	sim-unit-b) echo 2688 ;;
	sim-unit-c) echo 2688 ;;
	sim-unit-d) echo 2688 ;;
	sim-unit-e) echo 2688 ;;
	sim-unit-f) echo 2688 ;;
	sim-unit-g) echo 2688 ;;
	sim-unit-h) echo 2688 ;;
	sim-jit-smoke) echo 1664 ;;
	sim-jit-smoke-a) echo 1664 ;;
	sim-jit-smoke-b) echo 1664 ;;
	build-unit) echo 1408 ;;
	ci-tests) echo 768 ;;
	unit) echo 1088 ;;
	*) echo 0 ;;
	esac
}

mine=${MEMORY_EXPECTED_MIB:-$(expected_mib "$label")}
if [ -z "${MEMORY_EXPECTED_MIB:-}" ] && [ "${MEMORY_GATE_PLAN:-}" = pull-request ]; then
	pr=$(pull_request_mib "$label")
	[ "$pr" -le 0 ] || mine=$pr
fi
mysecs=${MEMORY_EXPECTED_SECONDS:-$(expected_seconds "$label")}
# The daily stages of this run (tests/ci/sim_due.py names them) start only when no other stage waits, in the order of the
# file. PART_START_SECONDS after the first one did, none starts any more once master has a newer commit: its run waits
# for this one to end. None at all starts after PART_LIMIT_SECONDS. One that did not start is
# reported as skipped: ci-stages does that for a failed stage with a file `STAGE.ended-early` beside its table file.
part_file=${CI_SHARED_DIR:-/nonexistent}/part-stages
part_seconds=${PART_START_SECONDS:-4200}
part_limit=${PART_LIMIT_SECONDS:-9000}
in_part=
settle=${MEMORY_GATE_SETTLE:-3}
planned=$mysecs
place=$(grep -nxF -- "$label" "$part_file" 2>/dev/null | cut -d: -f1)
if [ -n "$place" ]; then
	in_part=1
	settle=${MEMORY_GATE_SETTLE:-30} # until the containers of the other stages have started
	mysecs=$((-place * 1000000 / mine)) # behind every other stage, which would wait for this one otherwise
fi
others_wait() {
	local name
	while read -r _ _ name; do
		[ -z "$name" ] || grep -qxF -- "$name" "$part_file" || return 0
	done < <(live wait)
	return 1
}
# Whether master has moved past the commit of this run. The waiting stages share one question a minute.
newer_commit() {
	local asked="$dir/newer-asked" head
	[ ! -f "$dir/newer" ] || return 0
	[ $(($(date +%s) - $(stat -c %Y "$asked" 2>/dev/null || echo 0))) -ge "${PART_ASK_SECONDS:-60}" ] || return 1
	touch "$asked"
	head=$(timeout 30 git ls-remote origin refs/heads/master 2>/dev/null | cut -f1)
	[ -n "$head" ] && [ "$head" != "$(git rev-parse HEAD 2>/dev/null)" ] || return 1
	touch "$dir/newer"
}
part_is_over() {
	local ran
	[ -f "$dir/part-started" ] || return 1
	ran=$(($(date +%s) - $(cat "$dir/part-started")))
	[ "$ran" -ge "$part_limit" ] || { [ "$ran" -ge "$part_seconds" ] && newer_commit; }
}
dir=${MEMORY_GATE_DIR:-.ci-memory-gate}
stale=${MEMORY_GATE_STALE:-60}
poll=${MEMORY_GATE_POLL:-2}
# The stage that goes before the others. `unit`: on a pull request it always runs, and in a quick run it is the longest
# stage that has to wait for memory, so the run ends with it.
first=${MEMORY_GATE_FIRST:-unit}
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
# has its expected seconds before the label).
live() {
	local f mtime mib now
	# One process each for the times and the clock, however many files there are: each of up to 60 waiting stages does
	# this every few seconds, and with three processes a file they took two processors from the running tests.
	now=$(date +%s)
	# A stage that ends now removes its file: stat then names the others only.
	while read -r mtime f; do
		[ "$((now - mtime))" -le "$stale" ] || continue
		# The file can also go before the read.
		{ mib=$(<"$f"); } 2>/dev/null || continue
		printf '%s %s\n' "$mib" "${f#"$dir/$1."}"
	done < <(stat -c '%Y %n' "$dir"/"$1".* 2>/dev/null)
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
[ "${MEMORY_GATE_NOWAIT:-}" = 1 ] || sleep "$settle"
# A waiting stage's file holds its MiB and its expected seconds.
echo "$mine $mysecs" >"$dir/wait.$label"
started=$SECONDS
last_log=$SECONDS
log_every=${MEMORY_GATE_LOG_EVERY:-60}
while true; do
	over=
	# Before the lock: the question to GitHub can take longer than a lock is held.
	[ -z "$in_part" ] || ! part_is_over || over=1
	if ! take_lock; then
		echo "::: memory gate: $label starts ungated: the gate directory $dir is gone" >&2
		break
	fi
	if [ -n "$in_part" ]; then
		if [ -n "$over" ]; then
			rmdir "$lock" 2>/dev/null
			rm -f "$dir/wait.$label"
			note="not started: the daily stages of this run had used their time; a later run plays it"
			echo "::: memory gate: $label $note" >&2
			[ -z "${STAGE_TABLE_FILE:-}" ] || echo "$note" >"${STAGE_TABLE_FILE%.table}.ended-early"
			exit 75
		fi
		if others_wait; then
			touch "$dir/wait.$label"
			rmdir "$lock" 2>/dev/null
			sleep "$poll"
			continue
		fi
	fi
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
		goes_before($1 + 0, $2 + 0, $NF) && (r == 0 || r + $1 <= b) { n++ }
		END { print n + 0 }')
	# An empty pod admits the first stage even when it is over the budget; otherwise any stage
	# that fits beside the running ones starts.
	# A MEMORY_GATE_NOWAIT stage starts at once.
	if [ "${MEMORY_GATE_NOWAIT:-}" = 1 ] || { [ "$ahead" -eq 0 ] &&
		{ [ "$running" -eq 0 ] || [ "$((running + mine))" -le "$budget" ]; }; }; then
		echo "$mine" >"$dir/run.$label"
		[ -z "$in_part" ] || [ -f "$dir/part-started" ] || date +%s >"$dir/part-started"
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
echo "::: memory plan of $label: expected $mine MiB, budget $budget MiB, running ${running:-0} MiB, waited $((SECONDS - started)) s, planned run $planned s" >&2

# Writes the cap of all stage containers together, from a privileged container of the stage's own image: the
# parent of its cgroup is the one that holds them all. $1 is the reserve and $2 the limit to take when the sidecar's
# cgroup names none, both in MiB.
# shellcheck disable=SC2016  # expanded by the container's shell
cap_script='
set -eu
root=${3:-/sys/fs/cgroup}
# Shell builtins only: the image of the stages has no sed, and the first push run set no cap for that.
own=
while IFS= read -r line; do
	case $line in "0::"*) own=${line#0::} ;; esac
done <"${4:-/proc/self/cgroup}"
parent=${own%/*}
case $parent in "" | /) echo "no cgroup above the containers"; exit 1 ;; esac
max=
read -r max 2>/dev/null <"$root/memory.max" || true
case $max in "" | *[!0-9]*) max=$(($2 * 1048576)) ;; esac
cap=$((max - $1 * 1048576))
echo "$cap" >"$root$parent/memory.max"
echo "$((cap / 1048576)) MiB on $parent"
'
# Once per run. A failure is logged and the stage runs: the next stage tries again.
cap_stages() {
	local image out
	[ ! -e "$dir/capped" ] || return 0
	if image=$(timeout 20 docker inspect -f '{{.Image}}' "stage-$label" 2>&1) &&
		out=$(timeout 60 docker run --rm --privileged --cgroupns=host --network=none --entrypoint sh "$image" \
			-c "$cap_script" sh "${MEMORY_RESERVE_MIB:-640}" "${MEMORY_POD_LIMIT_MIB:-8192}" 2>&1); then
		touch "$dir/capped"
		echo "::: memory cap of all stages together: $out" >&2
	else
		echo "::: memory cap of all stages together: not set: ${out:-$image}" >&2
	fi
}

# The stage's own limit. ci-stages names the container `stage-LABEL` and sets STAGE_TABLE_FILE to a file `LABEL.table`,
# so a gate that runs anywhere else touches no container. The name must match: every stage reaches the same dockerd, and
# the gate's own tests start fake stages called `sim` or `unit`, which would limit the real containers of those names. A pull request keeps its budget check in stage-memory.sh.
own_limit=
stage_table=${STAGE_TABLE_FILE:-}
if [ "${stage_table##*/}" = "$label.table" ] && [ "${MEMORY_GATE_PLAN:-}" != pull-request ]; then
	own_limit=$((mine + ${MEMORY_STAGE_HEADROOM_MIB:-1024}))
	if timeout 20 docker update --memory "${own_limit}m" --memory-swap "${own_limit}m" "stage-$label" >/dev/null 2>&1; then
		echo "::: memory limit of $label: $own_limit MiB" >&2
		cap_stages
	else
		echo "::: memory limit of $label: not set, docker update failed" >&2
		own_limit=
	fi
fi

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
	rm -f "$dir/run.$label" "$dir/wait.$label"
}
trap release EXIT
"$@"
status=$?
events=${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}/memory.events
killed=$(awk '$1 == "oom_kill" { print $2 }' "$events" 2>/dev/null)
# How often the stage's own limit ran out: a kill without that came from the cap of all stages together.
own_oom=$(awk '$1 == "oom" { print $2 }' "$events" 2>/dev/null)
if [ "$status" -ne 0 ] && [ -n "$own_limit" ] && [ "${killed:-0}" -gt 0 ]; then
	if [ "${own_oom:-1}" -ne 0 ]; then
		echo "::: memory limit of $label: a process was killed or crashed, out of memory at the stage's own limit of $own_limit MiB" >&2
	else
		echo "::: memory limit of $label: a process was killed or crashed, out of memory at the cap of all stages together, below the stage's own limit of $own_limit MiB" >&2
	fi
	limit_now=$(cat "${MEMORY_CGROUP_DIR:-/sys/fs/cgroup}/memory.max" 2>/dev/null)
	case $limit_now in
	'' | *[!0-9]*) ;;
	*) [ $((limit_now / 1048576)) -eq "$own_limit" ] || echo "::: memory limit of $label: something else changed it to $((limit_now / 1048576)) MiB" >&2 ;;
	esac
fi
exit "$status"
