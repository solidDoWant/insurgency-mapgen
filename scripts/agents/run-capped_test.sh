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
has_line sudo.log.systemctl MemoryMax=8G
has_line sudo.log.systemctl mapgen-capped.slice

# A cap above the slice budget is refused, and a cap equal to it is not.
RUN_CAPPED_MEMORY_MAX=9G run 0 events-clean fakecmd
[[ $got -eq 2 ]] || fail "cap above budget: exit $got, want 2"
grep -qF 'shared budget of 8G' "$work/out" || fail "budget line missing"
[[ ! -e $work/sudo.log ]] || fail "refused cap started a scope"
RUN_CAPPED_MEMORY_MAX=8G run 0 events-clean fakecmd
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
grep -qF 'not by its own cap of 4G: the shared slice of all capped runs (8G) was full. Re-run' "$work/out" || fail "slice message missing"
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

# With real sudo and systemd: two runs whose caps add up to more than a small
# slice are killed inside the slice, and a process outside it is left alone.
if sudo -n true 2>/dev/null && command -v systemd-run >/dev/null; then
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
