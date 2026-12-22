#!/usr/bin/env bash
# Tests scripts/agents/pytest-remote.sh in a throwaway repository, with a fake
# pytest-capped.sh (the local run) and fake ssh, rsync and git push.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin" "$work/tmp" "$work/repo/scripts/agents"
cp "$here/pytest-remote.sh" "$here/run-queue.sh" "$work/repo/scripts/agents/"
cat >"$work/repo/scripts/agents/pytest-capped.sh" <<'INNER'
#!/bin/sh
echo "local PYTEST_REMOTE=$PYTEST_REMOTE $*"
INNER
cat >"$work/bin/rsync" <<'INNER'
#!/bin/sh
echo "$*" >"$FAKE_LOG.rsync"
exit "${FAKE_RSYNC:-0}"
INNER
cat >"$work/bin/git" <<INNER
#!/bin/sh
[ "\$1" = push ] && exit "\${FAKE_PUSH:-0}"
[ "\$1" = rev-parse ] && echo "$work/repo"
INNER
cat >"$work/bin/ssh" <<'INNER'
#!/usr/bin/env bash
last=${*: -1}
if [[ $last != *pytest-remote-inner.sh* ]]; then
	echo "$last" >"$FAKE_LOG.checkout"
	echo "${FAKE_WAITING:-0}"
	exit "${FAKE_CHECKOUT:-0}"
fi
echo "remote $last"
if [[ -n ${FAKE_HANG:-} ]]; then
	: >"$FAKE_HANG"
	cat >/dev/null # until the caller is gone
	: >"$FAKE_HANG.ended"
fi
exit "${FAKE_STATUS:-0}"
INNER
chmod +x "$work"/bin/* "$work"/repo/scripts/agents/*
echo runner@example >"$work/runner"
cd "$work/repo"
export FAKE_LOG="$work/log" PATH="$work/bin:$PATH" TMPDIR="$work/tmp" PYTEST_REMOTE_FILE="$work/runner"

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" >&2
	exit 1
}
# run ARGS...: runs the script, leaves its exit status in $got.
run() {
	got=0
	./scripts/agents/pytest-remote.sh "$@" >"$work/out" 2>&1 || got=$?
}
went() { grep -q "^$1 " "$work/out" || fail "$2: not a $1 run"; }

run tests/sim/test_a.py -k 'one or two'
went remote "a simulator test"
grep -qF 'one\\\ or\\\ two' "$work/out" || fail "the -k expression was split"
# The copy counts as used from the checkout on: the runner removes worktrees with an old time.
grep -q 'git checkout .* && touch \.' "$work/log.checkout" || fail "the checkout does not set the folder's time"
grep -qE -- '(^| )-O ' "$work/log.rsync" || fail "the copy sets the folder's time to that of the source"
run -q -p no:cacheprovider tests/sim/test_a.py::test_b
went remote "a run with a plugin option"
RUN_CAPPED_TIMEOUT=15m run tests/sim
grep -qF 'RUN_CAPPED_TIMEOUT=15m' "$work/out" || fail "the runner does not get the time limit"
MAPGEN_RUN_TIMES=$work/times run tests/sim
[[ $(cut -d' ' -f1,2 "$work/times" | uniq | wc -l) == 1 && $(tail -1 "$work/times" | wc -w) == 3 ]] || fail "the run is not in MAPGEN_RUN_TIMES"
FAKE_STATUS=1 run tests/sim
[[ $got -eq 1 ]] || fail "test failure: exit $got, want 1"
went remote "a failing run"

for args in "tests/ci" "tests/sim/a.py tests/report/b.py" "-q" "tests/sim/a.py --pdb" "/tmp/x.py" "tests/sim -m corpus" \
	"tests/sim/../ci"; do
	# shellcheck disable=SC2086 # a list of arguments
	run $args
	went local "$args"
	grep -qF "local PYTEST_REMOTE=0 $args" "$work/out" || fail "$args: the local run got other arguments"
done
PYTEST_REMOTE_FILE=$work/none run tests/sim
went local "no runner set up"
FAKE_CHECKOUT=1 run tests/sim
went local "a failed checkout"
FAKE_PUSH=1 run tests/sim
went local "the runner does not answer"
FAKE_RSYNC=1 run tests/sim
went local "a failed copy"
FAKE_STATUS=255 run tests/sim
went local "a lost connection"

# A short run stays here when the runner has a queue and this machine a free slot.
export PYTEST_REMOTE_SYSTEMD=$work RUN_CAPPED_QUEUE=$work/queue RUN_CAPPED_SLOTS=1
mkdir "$work/queue"
run tests/sim/test_a.py
went remote "no queue on the runner"
FAKE_WAITING=2 run tests/sim/test_a.py
went local "a short run with a queue on the runner"
for args in "tests/sim" "tests/sim/a.py tests/sim/b.py" "tests/sim/folder"; do
	# shellcheck disable=SC2086 # a list of arguments
	FAKE_WAITING=2 run $args
	went remote "$args with a queue on the runner"
done
FAKE_WAITING=2 PYTEST_REMOTE_SYSTEMD=$work/none run tests/sim/test_a.py
went remote "a machine that cannot cap a run"
exec 8>"$work/queue/run-1.1"
flock 8
FAKE_WAITING=2 run tests/sim/test_a.py 8>&-
went remote "no free slot here"
exec 8>&-

# A killed run ends the runner's input, which is what stops it there.
for signal in TERM KILL; do
	rm -f "$work"/hang*
	FAKE_HANG=$work/hang ./scripts/agents/pytest-remote.sh tests/sim >"$work/out" 2>&1 &
	pid=$!
	for _ in $(seq 100); do [[ -e $work/hang ]] && break; sleep 0.05; done
	kill "-$signal" "$pid"
	wait "$pid" 2>/dev/null || true
	if [[ $signal == KILL ]]; then
		for _ in $(seq 100); do [[ -e $work/hang.ended ]] && break; sleep 0.05; done
		[[ -e $work/hang.ended ]] || fail "$signal: the remote run goes on"
	fi
	! grep -q '^local' "$work/out" || fail "$signal: a killed run started again locally"
done
echo "pytest-remote_test.sh: ok"
