#!/usr/bin/env bash
# Tests scripts/agents/run-capped.sh against a fake `sudo` and a fake command.
# The fake sudo logs its arguments and then runs the command after `--` in an
# empty environment plus the -E variables it was given, as the real one does.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run-capped.sh"
FAKE_REAL_ENV=$(command -v env)
export FAKE_REAL_ENV
work=$(mktemp -d)
trap 'if [[ -s $work/cmd.pid ]]; then kill -KILL "$(cat "$work/cmd.pid")" 2>/dev/null || true; fi; rm -rf "$work"' EXIT
mkdir "$work/bin" "$work/tmp"
export RUN_CAPPED_QUEUE=$work/queue
cat >"$work/bin/sudo" <<'INNER'
#!/usr/bin/env bash
if [[ $* == "-n true" ]]; then
	[[ -z ${FAKE_NO_SUDO:-} ]]
	exit
fi
if [[ $2 == systemctl ]]; then
	printf "%s\n" "${@:3}" >>"$FAKE_SUDO_LOG.systemctl"
	exit 0
fi
printf '%s\n' "$@" >"$FAKE_SUDO_LOG"
pairs=("PATH=$PATH")
while [[ $# -gt 0 && $1 != -- ]]; do
	if [[ $1 == -E ]]; then
		pairs+=("$2")
		[[ $2 == RUN_CAPPED_ENVFILE=* ]] && stat -c %a "${2#*=}" >"$FAKE_SUDO_LOG.mode"
		shift
	fi
	shift
done
shift
# Like the real sudo: run the command as a child and pass TERM on to it. The
# trap is set before the fork; a TERM that arrives earlier is passed on after it.
child=
pending=
trap 'pending=1; [[ -n $child ]] && kill -TERM "$child" 2>/dev/null' TERM INT HUP
"$FAKE_REAL_ENV" -i "${pairs[@]}" "$@" &
child=$!
[[ -n $pending ]] && kill -TERM "$child" 2>/dev/null
wait "$child"
status=$?
while kill -0 "$child" 2>/dev/null; do
	wait "$child"
	status=$?
done
exit "$status"
INNER
cat >"$work/bin/fakecmd" <<'INNER'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$FAKE_CMD_LOG"
if [[ -n ${FAKE_HANG:-} ]]; then
	echo $$ >"$FAKE_CMD_PID"
	exec sleep 1000
fi
exit "${FAKE_STATUS:-0}"
INNER
chmod +x "$work/bin/sudo" "$work/bin/fakecmd"
printf 'low 0\noom_kill 0\n' >"$work/events-clean"
printf 'low 0\nmax 3\noom 1\noom_kill 2\n' >"$work/events-killed"
printf 'low 0\nmax 0\noom 0\noom_kill 1\n' >"$work/events-slice-killed"

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" "$work/cmd.log" >&2 2>/dev/null || true
	exit 1
}

# run STATUS EVENTS_FILE ARGS...: runs the script, leaves its exit status in $got.
run() {
	got=0
	rm -f "$work/sudo.log" "$work/cmd.log" "$work/sudo.log.systemctl"
	FAKE_STATUS=$1 TMPDIR="$work/tmp" RUN_CAPPED_EVENTS="$work/$2" FAKE_SUDO_LOG="$work/sudo.log" \
		FAKE_CMD_LOG="$work/cmd.log" PATH="$work/bin:$PATH" "$script" "${@:3}" >"$work/out" 2>&1 || got=$?
}

has_line() { grep -qxF -- "$2" "$work/$1" || fail "$1: missing line: $2"; }

# Any command runs in the scope, with its arguments intact and the default cap.
run 0 events-clean fakecmd "two words" --flag -k x
grep -q "^--unit=run-capped-" "$work/sudo.log" || fail "scope is not named"
[[ $got -eq 0 ]] || fail "exit $got, want 0"
for line in -n systemd-run --scope MemoryMax=4G MemorySwapMax=0 OOMPolicy=continue; do
	has_line sudo.log "$line"
done
for line in "two words" --flag -k x; do has_line cmd.log "$line"; done

has_line sudo.log --slice=mapgen-capped.slice
has_line sudo.log.systemctl MemoryMax=10G
has_line sudo.log.systemctl mapgen-capped.slice

# A cap above the slice budget is refused, and a cap equal to it is not.
RUN_CAPPED_MEMORY_MAX=11G run 0 events-clean fakecmd
[[ $got -eq 2 ]] || fail "cap above budget: exit $got, want 2"
grep -qF 'shared budget of 10G' "$work/out" || fail "budget line missing"
[[ ! -e $work/sudo.log ]] || fail "refused cap started a scope"
RUN_CAPPED_MEMORY_MAX=10G run 0 events-clean fakecmd
[[ $got -eq 0 ]] || fail "cap equal to budget: exit $got, want 0"

RUN_CAPPED_MEMORY_MAX=2G run 0 events-clean fakecmd
has_line sudo.log MemoryMax=2G

# The command's exit status passes through.
run 7 events-clean fakecmd
[[ $got -eq 7 ]] || fail "exit $got, want 7"
! grep -q 'killed for memory' "$work/out" || fail "OOM message on a plain failure"

# A kill shows in memory.events whatever the command's own status was.
run 0 events-killed fakecmd
[[ $got -ne 0 ]] || fail "oom with status 0 exits 0"
run 137 events-killed fakecmd
[[ $got -eq 137 ]] || fail "oom: exit $got, want 137"
grep -qF 'run-capped: the run was killed for memory: it passed its own cap of 4G' "$work/out" || fail "own-cap message missing"
! grep -q 'shared slice' "$work/out" || fail "own-cap kill blamed the slice"

# A kill the scope's own limit did not cause came from the shared slice.
run 137 events-slice-killed fakecmd
[[ $got -eq 137 ]] || fail "slice kill: exit $got, want 137"
grep -qF 'not by its own cap of 4G: the shared slice of all capped runs (10G) was full. Re-run' "$work/out" || fail "slice message missing"
! grep -q 'passed its own cap' "$work/out" || fail "slice kill blamed the run's own cap"

# No command: usage error, no scope.
run 0 events-clean
[[ $got -eq 2 ]] || fail "no command: exit $got, want 2"
[[ ! -e $work/sudo.log ]] || fail "no command started a scope"

# Without sudo: a warning, no cap, the command still runs.
FAKE_NO_SUDO=1 run 5 events-killed fakecmd arg
[[ $got -eq 5 ]] || fail "fallback: exit $got, want 5"
grep -qF 'NO memory cap' "$work/out" || fail "fallback warning missing"
[[ ! -e $work/sudo.log ]] || fail "fallback called systemd-run"
has_line cmd.log arg

# A killed run takes the command with it, and leaves no environment file.
FAKE_HANG=1 TMPDIR="$work/tmp" FAKE_SUDO_LOG="$work/sudo.log" FAKE_CMD_LOG="$work/cmd.log" \
	FAKE_CMD_PID="$work/cmd.pid" PATH="$work/bin:$PATH" "$script" fakecmd >"$work/out" 2>&1 &
script_pid=$!
for _ in $(seq 100); do
	[[ -s $work/cmd.pid ]] && break
	sleep 0.1
done
cmd_pid=$(cat "$work/cmd.pid")
kill -TERM "$script_pid"
wait "$script_pid" || true
for _ in $(seq 50); do
	kill -0 "$cmd_pid" 2>/dev/null || break
	sleep 0.1
done
if kill -0 "$cmd_pid" 2>/dev/null; then
	kill -KILL "$cmd_pid"
	fail "command still running after the run was killed"
fi
[[ -z $(ls -A "$work/tmp") ]] || fail "environment file left behind after a kill"

# RUN_CAPPED_TIMEOUT stops the command, with and without a cap.
export FAKE_CMD_PID="$work/cmd.pid"
RUN_CAPPED_TIMEOUT=1 FAKE_HANG=1 run 0 events-clean fakecmd
[[ $got -eq 124 ]] || fail "time limit: exit $got, want 124"
grep -qF 'stopped after its time limit of 1' "$work/out" || fail "time limit message missing"
RUN_CAPPED_TIMEOUT=1 FAKE_HANG=1 FAKE_NO_SUDO=1 run 0 events-clean fakecmd
[[ $got -eq 124 ]] || fail "time limit without a cap: exit $got, want 124"

rm -f "$work/cmd.pid"

# The queue. start NAME: a run that notes its start and goes on until $work/end-NAME exists.
mkdir "$work/q"
cat >"$work/bin/queued" <<'INNER'
#!/usr/bin/env bash
echo "$1" >>"$FAKE_Q/order"
[[ $1 != nested ]] || "$FAKE_SCRIPT" queued inside
[[ $1 != daemon ]] || { sleep 300 & echo $! >"$FAKE_Q/daemon.pid"; }
while [[ $1 != inside && -d $FAKE_Q && ! -e $FAKE_Q/end-$1 ]]; do sleep 0.05; done
INNER
chmod +x "$work/bin/queued"
export FAKE_SCRIPT=$script
start() {
	FAKE_Q="$work/q" RUN_QUEUE_WAITS="$work/waits" MAPGEN_RUN_TIMES="$work/times" RUN_CAPPED_SLOTS=1 TMPDIR="$work/tmp" FAKE_SUDO_LOG="$work/sudo-$1.log" \
		PATH="$work/bin:$PATH" "$script" queued "$1" >"$work/q/$1.out" 2>&1 &
	pids[$1]=$!
}
declare -A pids
await() { # await WHAT COMMAND...
	local _
	for _ in $(seq 200); do
		"${@:2}" >/dev/null 2>&1 && return
		sleep 0.05
	done
	cat "$work"/q/*.out >&2
	fail "$1"
}
order() { [[ $(tr '\n' ' ' <"$work/q/order") == "$1 " ]]; }
start first
await "the first run did not start" order first
start killed
await "no queue position" grep -q 'position 1 in the queue' "$work/q/killed.out"
start nested
await "no queue position" grep -q 'position 2 in the queue' "$work/q/nested.out"
start last
await "no queue position" grep -q 'position 3 in the queue' "$work/q/last.out"
order first || fail "a run started without a free slot"
kill -KILL "${pids[killed]}"
await "the queue did not move up" grep -q 'position 1 in the queue' "$work/q/nested.out"
touch "$work/q/end-first"
await "a run inside a run waits for a slot, or the order is wrong" order "first nested inside"
touch "$work/q/end-nested"
await "the last run did not start" order "first nested inside last"
[[ $(awk -v pid="${pids[nested]}" 'NF == 3 && $1 == pid && $3 > $2' "$work/times" | wc -l) == 1 ]] || fail "the run is not in MAPGEN_RUN_TIMES: $(cat "$work/times")"
waited=$(awk -v pid="${pids[nested]}" 'NF == 3 && $1 == pid {print $3 - $2}' "$work/waits")
((waited >= 1)) || fail "the wait is not in RUN_QUEUE_WAITS: $(cat "$work/waits")"
[[ $(awk -v pid="${pids[killed]}" '$1 == pid {print NF}' "$work/waits") == 2 ]] || fail "a killed wait has an end"
# A holder that dies frees its slot, and a process that outlives its run does not keep it.
kill -KILL "${pids[last]}"
start daemon
await "a dead holder keeps its slot" order "first nested inside last daemon"
touch "$work/q/end-daemon" "$work/q/end-last"
wait "${pids[daemon]}"
kill -0 "$(cat "$work/q/daemon.pid")" || fail "the daemon of the test is gone"
start after
await "a process left behind keeps the slot" order "first nested inside last daemon after"
touch "$work/q/end-after"
wait "${pids[after]}" || fail "the last run failed"
kill "$(cat "$work/q/daemon.pid")"

# With real sudo and systemd: two runs whose caps add up to more than a small
# slice are killed inside the slice, and a process outside it is left alone.
if sudo -n true 2>/dev/null && [[ -d /run/systemd/system ]] && command -v systemd-run >/dev/null; then
	slice=mapgen-capped-test-$$.slice
	eater='b = b"a" * (140 << 20); import time; time.sleep(4)'
	sleep 30 &
	bystander=$!
	for i in 1 2; do
		RUN_CAPPED_SLICE=$slice RUN_CAPPED_SLICE_MAX=200M RUN_CAPPED_MEMORY_MAX=150M \
			"$script" python3 -c "$eater" >"$work/real$i" 2>&1 &
		eaters[i]=$!
	done
	killed=0
	for i in 1 2; do
		wait "${eaters[i]}" || true
		grep -qF 'not by its own cap of 150M: the shared slice of all capped runs (200M)' "$work/real$i" && killed=$((killed + 1))
	done
	kill -0 "$bystander" 2>/dev/null || fail "a process outside the slice was killed"
	kill "$bystander"
	sudo -n systemctl stop "$slice" 2>/dev/null || true
	[[ $killed -ge 1 ]] || fail "no run was killed when the slice was full"
fi
