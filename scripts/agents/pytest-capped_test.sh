#!/usr/bin/env bash
# Tests scripts/agents/pytest-capped.sh against a fake `sudo` and a fake `uv`.
# The fake sudo logs its arguments and then runs the command after `--` in an
# empty environment plus the -E variables it was given, as the real one does.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pytest-capped.sh"
# The real env, found before the fake one is on PATH; the fakes call it by path.
FAKE_REAL_ENV=$(command -v env)
export FAKE_REAL_ENV
work=$(mktemp -d)
export RUN_CAPPED_QUEUE=$work/queue
trap '[[ -s $work/uv.pid ]] && kill -KILL "$(cat "$work/uv.pid")" 2>/dev/null; rm -rf "$work"' EXIT
mkdir "$work/bin" "$work/tmp" "$work/home"
# The script keeps a cache in the home folder.
export HOME=$work/home
unset JAX_COMPILATION_CACHE_DIR
cat >"$work/bin/sudo" <<'INNER'
#!/usr/bin/env bash
if [[ $* == "-n true" ]]; then
	[[ -z ${FAKE_NO_SUDO:-} ]]
	exit
fi
if [[ ${2:-} == systemctl ]]; then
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
# With FAKE_ENV_READY set, `env -0` (the script's environment dump) writes that
# file and then waits for FAKE_ENV_RELEASE, so a test can signal the script
# before it has started sudo. An exported function stands in for env, because
# a file named env on PATH breaks the `#!/usr/bin/env` lines of the scripts.
env() {
	if [[ -n ${FAKE_ENV_READY:-} && ${1:-} == -0 ]]; then
		: >"$FAKE_ENV_READY"
		for _ in $(seq 200); do
			[[ -e $FAKE_ENV_RELEASE ]] && break
			sleep 0.05
		done
	fi
	"$FAKE_REAL_ENV" "$@"
}
export -f env
chmod +x "$work/bin/sudo" "$work/bin/uv"
printf 'low 0\noom_kill 0\n' >"$work/events-clean"
printf 'low 0\nmax 3\noom 1\noom_kill 2\n' >"$work/events-killed"

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" "$work/uv.log" >&2 2>/dev/null || true
	exit 1
}

# run STATUS EVENTS_FILE ARGS...: runs the script, leaves its exit status in $got.
run() {
	got=0
	rm -f "$work/sudo.log" "$work/uv.log" "$work/uv.env"
	FAKE_STATUS=$1 TMPDIR="$work/tmp" RUN_CAPPED_EVENTS="$work/$2" FAKE_SUDO_LOG="$work/sudo.log" \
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

# Local runs share one JAX compile cache outside their TMPDIR, without old entries.
cache=$HOME/.cache/jax-tests
touch "$cache/new"
touch -d '4 days ago' "$cache/old"
run 0 events-clean
has_line uv.env "JAX_COMPILATION_CACHE_DIR=$cache"
[[ -e $cache/new && ! -e $cache/old ]] || fail "the JAX cache was not pruned by age"
JAX_COMPILATION_CACHE_DIR=$work/own run 0 events-clean
has_line uv.env "JAX_COMPILATION_CACHE_DIR=$work/own"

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
grep -qF 'killed for memory: it passed its own cap of 4G' "$work/out" || fail "OOM message missing"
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

# A TERM that arrives before the script has started sudo (while it dumps its
# environment) still stops the run. The fake env writes a ready file and waits
# for a release file; the TERM is sent in between.
rm -f "$work/uv.pid" "$work/ready" "$work/release"
FAKE_ENV_READY="$work/ready" FAKE_ENV_RELEASE="$work/release" FAKE_HANG=1 TMPDIR="$work/tmp" \
	FAKE_SUDO_LOG="$work/sudo.log" FAKE_UV_LOG="$work/uv.log" FAKE_UV_PID="$work/uv.pid" \
	FAKE_UV_ENV="$work/uv.env" PATH="$work/bin:$PATH" \
	"$script" tests/a_test.py >"$work/out" 2>&1 &
script_pid=$!
for _ in $(seq 100); do
	[[ -e $work/ready ]] && break
	sleep 0.05
done
if [[ ! -e $work/ready ]]; then
	kill -KILL "$script_pid" 2>/dev/null || true
	fail "the environment dump never started"
fi
kill -TERM "$script_pid"
: >"$work/release"
wait "$script_pid" || true
if [[ -s $work/uv.pid ]] && kill -0 "$(cat "$work/uv.pid")" 2>/dev/null; then
	kill -KILL "$(cat "$work/uv.pid")" 2>/dev/null || true
	fail "pytest still running after an early TERM"
fi
[[ -z $(ls -A "$work/tmp") ]] || fail "environment file left behind after an early TERM"

# With a test runner set up, a tests/sim run goes there and nothing runs here.
mkdir "$work/remote"
printf '#!/bin/sh\nexit 0\n' >"$work/remote/rsync"
cat >"$work/remote/git" <<INNER
#!/bin/sh
[ "\$1" = rev-parse ] && pwd -P
exit 0
INNER
cat >"$work/remote/ssh" <<'INNER'
#!/usr/bin/env bash
[[ ${*: -1} == *pytest-remote-inner.sh* ]] || exit 0
echo "on the runner: ${*: -1}"
exit 7
INNER
chmod +x "$work/remote/"*
echo runner@example >"$work/runner"
PATH="$work/remote:$PATH" PYTEST_REMOTE_FILE="$work/runner" run 0 events-clean tests/sim/a_test.py
[[ $got -eq 7 ]] || fail "remote run: exit $got, want the runner's 7"
grep -q '^on the runner: .*tests/sim/a_test.py' "$work/out" || fail "the run did not go to the runner"
[[ ! -e $work/uv.log ]] || fail "the remote run also ran here"
PATH="$work/remote:$PATH" PYTEST_REMOTE_FILE="$work/runner" PYTEST_REMOTE=0 run 0 events-clean tests/sim/a_test.py
[[ $got -eq 0 ]] || fail "PYTEST_REMOTE=0: exit $got, want 0"

# On a machine with the no-local-tests file nothing runs here, also when the
# runner hands the run back.
touch "$work/no-local-tests"
got=0
output=$(PATH="$work/bin:$PATH" PYTEST_REMOTE=0 PYTEST_NEVER_LOCAL_FILE="$work/no-local-tests" "$script" tests/sim/a_test.py 2>&1) || got=$?
[[ $got -eq 75 && $output == *"this machine runs no tests"* ]] || fail "no-local-tests: exit $got, output $output"
has_line uv.log tests/sim/a_test.py
