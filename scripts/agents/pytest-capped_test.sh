#!/usr/bin/env bash
# Tests scripts/agents/pytest-capped.sh against a fake `sudo` and a fake `uv`.
# The fake sudo logs its arguments and then runs the command after `--` in an
# empty environment plus the -E variables it was given, as the real one does.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pytest-capped.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/bin"
cat >"$work/bin/sudo" <<'INNER'
#!/usr/bin/env bash
if [[ $* == "-n true" ]]; then
	[[ -z ${FAKE_NO_SUDO:-} ]]
	exit
fi
printf '%s\n' "$@" >"$FAKE_SUDO_LOG"
pairs=()
while [[ $1 != -- ]]; do
	[[ $1 == -E ]] && pairs+=("$2") && shift
	shift
done
shift
exec env -i "${pairs[@]}" "$@"
INNER
cat >"$work/bin/uv" <<'INNER'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$FAKE_UV_LOG"
env >"$FAKE_UV_ENV"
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
	FAKE_STATUS=$1 PYTEST_CAPPED_EVENTS="$work/$2" FAKE_SUDO_LOG="$work/sudo.log" \
		FAKE_UV_LOG="$work/uv.log" FAKE_UV_ENV="$work/uv.env" PATH="$work/bin:$PATH" \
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
export LD_LIBRARY_PATH=/nix/lib UV_PYTHON=/nix/python TMPDIR=/tmp/job-1 JAX_PLATFORMS=cpu
export SUDO_USER=somebody MULTI=$'two\nlines'
run 0 events-clean
for line in LD_LIBRARY_PATH=/nix/lib UV_PYTHON=/nix/python TMPDIR=/tmp/job-1 JAX_PLATFORMS=cpu \
	"HOME=$HOME" "PATH=$work/bin:$PATH"; do
	has_line uv.env "$line"
done
grep -qx 'MULTI=two' "$work/uv.env" || fail "newline value lost"
grep -qx 'lines' "$work/uv.env" || fail "newline value cut short"
! grep -q '^SUDO_USER=' "$work/uv.env" || fail "SUDO_ variable forwarded"
unset LD_LIBRARY_PATH UV_PYTHON TMPDIR JAX_PLATFORMS SUDO_USER MULTI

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
