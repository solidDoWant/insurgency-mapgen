#!/usr/bin/env bash
# Tests scripts/agents/pytest-capped.sh against fake `sudo` and `nice` commands
# that log their arguments and exit with $FAKE_STATUS.
set -euo pipefail

script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pytest-capped.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/bin"
cat >"$work/bin/sudo" <<'INNER'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$FAKE_LOG"
exit "${FAKE_STATUS:-0}"
INNER
chmod +x "$work/bin/sudo"

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" "$work/log" >&2 || true
	exit 1
}

# run STATUS ARGS...: runs the script, leaves its exit status in $got.
run() {
	got=0
	FAKE_STATUS=$1 FAKE_LOG="$work/log" PATH="$work/bin:$PATH" \
		"$script" "${@:2}" >"$work/out" 2>&1 || got=$?
}

has_line() { grep -qxF -- "$1" "$work/log" || fail "argument missing: $1"; }

run 0 tests/a_test.py -k one
[[ $got -eq 0 ]] || fail "exit $got, want 0"
for line in -n systemd-run --scope MemoryMax=4G MemorySwapMax=0 "--uid=$(id -u)" "--gid=$(id -g)" \
	"HOME=$HOME" 19 uv pytest no:xdist tests/a_test.py one; do
	has_line "$line"
done
! grep -q 'killed for memory' "$work/out" || fail "OOM message on success"

PYTEST_MEMORY_MAX=2G run 0
has_line MemoryMax=2G

MAPGEN_CORPUS_MAPS="a_coop b_coop" run 0
has_line "MAPGEN_CORPUS_MAPS=a_coop b_coop"

run 1 tests/a_test.py
[[ $got -eq 1 ]] || fail "test failure: exit $got, want 1"
! grep -q 'killed for memory' "$work/out" || fail "OOM message on a plain failure"

run 137 tests/a_test.py
[[ $got -eq 137 ]] || fail "oom: exit $got, want 137"
grep -qF 'killed for memory (cap 4G)' "$work/out" || fail "OOM message missing"
[[ $(grep -c 'killed for memory' "$work/out") -eq 1 ]] || fail "OOM message not one line"
