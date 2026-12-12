#!/usr/bin/env bash
# Tests scripts/agents/pytest-capped.sh against a fake `sudo` and a fake `uv`.
# The fake sudo logs its arguments and then runs the command after `--` in an
# empty environment plus the -E variables it was given, as the real one does.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pytest-capped.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/bin" "$work/tmp"
cat >"$work/bin/sudo" <<'INNER'
#!/usr/bin/env bash
if [[ $* == "-n true" ]]; then
	[[ -z ${FAKE_NO_SUDO:-} ]]
	exit
fi
printf '%s\n' "$@" >"$FAKE_SUDO_LOG"
pairs=("PATH=$PATH")
while [[ $1 != -- ]]; do
	if [[ $1 == -E ]]; then
		pairs+=("$2")
		[[ $2 == PYTEST_CAPPED_ENVFILE=* ]] && stat -c %a "${2#*=}" >"$FAKE_SUDO_LOG.mode"
		shift
	fi
	shift
done
shift
# Like the real sudo: run the command as a child and pass TERM on to it.
[[ -n ${FAKE_SUDO_DELAY:-} ]] && sleep "$FAKE_SUDO_DELAY"
env -i "${pairs[@]}" "$@" &
child=$!
trap 'kill -TERM "$child" 2>/dev/null' TERM INT HUP
wait "$child"
status=$?
while kill -0 "$child" 2>/dev/null; do
	wait "$child"
	status=$?
done
exit "$status"
INNER
cat >"$work/bin/uv" <<'INNER'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$FAKE_UV_LOG"
env >"$FAKE_UV_ENV"
if [[ -n ${FAKE_HANG:-} ]]; then
	echo $$ >"$FAKE_UV_PID"
	exec sleep 1000
fi
exit "${FAKE_STATUS:-0}"
INNER
chmod +x "$work/bin/sudo" "$work/bin/uv"
printf 'low 0\noom_kill 0\n' >"$work/events-clean"
printf 'low 0\noom_kill 2\n' >"$work/events-killed"

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" "$work/uv.log" >&2 2>/dev/null || true
	exit 1
}

# run STATUS EVENTS_FILE ARGS...: runs the script, leaves its exit status in $got.
run() {
	got=0
	rm -f "$work/sudo.log" "$work/uv.log" "$work/uv.env"
	FAKE_STATUS=$1 TMPDIR="$work/tmp" PYTEST_CAPPED_EVENTS="$work/$2" FAKE_SUDO_LOG="$work/sudo.log" \
		FAKE_UV_LOG="$work/uv.log" FAKE_UV_PID="$work/uv.pid" FAKE_UV_ENV="$work/uv.env" PATH="$work/bin:$PATH" \
		"$script" "${@:3}" >"$work/out" 2>&1 || got=$?
}

has_line() { grep -qxF -- "$2" "$work/$1" || fail "$1: missing line: $2"; }
oom_lines() { grep -c 'killed for memory' "$work/out" || true; }

run 0 events-clean tests/a_test.py -k one
[[ $got -eq 0 ]] || fail "exit $got, want 0"
for line in -n systemd-run --scope --unit=pytest-capped-$$ MemoryMax=4G MemorySwapMax=0 OOMPolicy=continue \
	"--uid=$(id -u)" "--gid=$(id -g)"; do
	[[ $line == --unit=* ]] || has_line sudo.log "$line"
done
grep -q '^--unit=pytest-capped-' "$work/sudo.log" || fail "scope is not named"
for line in run --locked pytest -p no:xdist tests/a_test.py -k one; do
	has_line uv.log "$line"
done
[[ $(oom_lines) -eq 0 ]] || fail "OOM message on success"

# The whole caller environment arrives, including values sudo would strip.
export LD_LIBRARY_PATH=/nix/lib UV_PYTHON=/nix/python JAX_PLATFORMS=cpu SECRET_TOKEN=s3cr3t-value
export SUDO_USER=somebody MULTI=$'two\nlines'
run 0 events-clean
for line in LD_LIBRARY_PATH=/nix/lib UV_PYTHON=/nix/python "TMPDIR=$work/tmp" JAX_PLATFORMS=cpu \
	"HOME=$HOME" "PATH=$work/bin:$PATH"; do
	has_line uv.env "$line"
done
grep -qx 'MULTI=two' "$work/uv.env" || fail "newline value lost"
grep -qx 'lines' "$work/uv.env" || fail "newline value cut short"
! grep -q '^SUDO_USER=' "$work/uv.env" || fail "SUDO_ variable forwarded"
# No value reaches sudo's command line, and the file that carried them is gone.
! grep -q 's3cr3t-value\|/nix/lib' "$work/sudo.log" || fail "environment value on the command line"
[[ $(cat "$work/sudo.log.mode") == 600 ]] || fail "environment file is not mode 600"
[[ -z $(ls -A "$work/tmp") ]] || fail "environment file left behind"
unset LD_LIBRARY_PATH UV_PYTHON JAX_PLATFORMS SECRET_TOKEN SUDO_USER MULTI

PYTEST_MEMORY_MAX=2G run 0 events-clean
has_line sudo.log MemoryMax=2G

run 1 events-clean tests/a_test.py
[[ $got -eq 1 ]] || fail "test failure: exit $got, want 1"
[[ $(oom_lines) -eq 0 ]] || fail "OOM message on a plain failure"

# A kill shows in memory.events whatever pytest's own exit status was.
run 0 events-killed tests/a_test.py
[[ $got -ne 0 ]] || fail "oom with status 0 exits 0"
run 137 events-killed tests/a_test.py
[[ $got -eq 137 ]] || fail "oom: exit $got, want 137"
grep -qF 'killed for memory (cap 4G)' "$work/out" || fail "OOM message missing"
[[ $(oom_lines) -eq 1 ]] || fail "OOM message not one line"

# Without sudo: a warning, no cap, plain pytest.
FAKE_NO_SUDO=1 run 0 events-killed tests/a_test.py
[[ $got -eq 0 ]] || fail "fallback: exit $got, want 0"
grep -qF 'NO memory cap' "$work/out" || fail "fallback warning missing"
[[ ! -e $work/sudo.log ]] || fail "fallback called systemd-run"
has_line uv.log --locked

# A killed run takes pytest with it, and leaves no environment file.
rm -f "$work/uv.pid"
FAKE_HANG=1 FAKE_STATUS=0 TMPDIR="$work/tmp" FAKE_SUDO_LOG="$work/sudo.log" FAKE_UV_LOG="$work/uv.log" \
	FAKE_UV_PID="$work/uv.pid" FAKE_UV_ENV="$work/uv.env" PATH="$work/bin:$PATH" \
	"$script" tests/a_test.py >"$work/out" 2>&1 &
script_pid=$!
for _ in $(seq 100); do
	[[ -s $work/uv.pid ]] && break
	sleep 0.1
done
uv_pid=$(cat "$work/uv.pid")
kill -TERM "$script_pid"
wait "$script_pid" || true
for _ in $(seq 50); do
	kill -0 "$uv_pid" 2>/dev/null || break
	sleep 0.1
done
if kill -0 "$uv_pid" 2>/dev/null; then
	kill -KILL "$uv_pid"
	fail "pytest still running after the run was killed"
fi
[[ -z $(ls -A "$work/tmp") ]] || fail "environment file left behind after a kill"

# A TERM right after the start, before the child exists, still stops the run.
# The windows are short, so try several delays.
for delay in 0 0.005 0.01 0.02 0.04 0.08; do
	rm -f "$work/uv.pid"
	FAKE_HANG=1 TMPDIR="$work/tmp" FAKE_SUDO_LOG="$work/sudo.log" FAKE_UV_LOG="$work/uv.log" \
		FAKE_UV_PID="$work/uv.pid" FAKE_UV_ENV="$work/uv.env" PATH="$work/bin:$PATH" \
		"$script" tests/a_test.py >"$work/out" 2>&1 &
	script_pid=$!
	sleep "$delay"
	kill -TERM "$script_pid"
	wait "$script_pid" || true
	sleep 0.3
	if [[ -s $work/uv.pid ]] && kill -0 "$(cat "$work/uv.pid")" 2>/dev/null; then
		kill -KILL "$(cat "$work/uv.pid")"
		fail "pytest still running after an early TERM (delay $delay)"
	fi
	[[ -z $(ls -A "$work/tmp") ]] || fail "environment file left behind after an early TERM (delay $delay)"
done

# With a terminal on stdin the child stays in the foreground process group;
# without one it gets its own group.
inner="$(dirname "$script")/pytest-capped-inner.sh"
: >"$work/envfile"
# shellcheck disable=SC2016 # the probe runs in another shell
probe='[ "$(ps -o pgid= -p $$)" = "$(ps -o pgid= -p $PPID)" ] && echo same || echo own'
if command -v script >/dev/null; then
	PYTEST_CAPPED_ENVFILE="$work/envfile" PYTEST_CAPPED_EVENTS="$work/events-clean" \
		timeout 20 script -qec "bash $inner bash -c '$probe'" /dev/null </dev/null >"$work/out" 2>&1 || true
	grep -q same "$work/out" || fail "child left the foreground group on a terminal"
fi
: >"$work/envfile"
PYTEST_CAPPED_ENVFILE="$work/envfile" PYTEST_CAPPED_EVENTS="$work/events-clean" \
	bash "$inner" bash -c "$probe" </dev/null >"$work/out" 2>&1
grep -q own "$work/out" || fail "child shares the group without a terminal"
