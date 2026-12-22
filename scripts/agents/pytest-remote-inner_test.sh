#!/usr/bin/env bash
# Tests scripts/agents/pytest-remote-inner.sh, the test runner's side, with fake
# systemd-run, systemctl, nix, uv and git.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
work=$(mktemp -d)
trap '[[ ! -s $work/uv.pid ]] || kill -KILL "$(cat "$work/uv.pid")" 2>/dev/null || true; rm -rf "$work"' EXIT
export FAKE=$work HOME=$work/home TMPDIR=$work/tmp
tree=$HOME/wt/current
mkdir -p "$work/bin" "$work/tmp" "$tree/scripts/agents"
cp "$here/pytest-remote-inner.sh" "$here/run-capped-inner.sh" "$here/run-queue.sh" "$tree/scripts/agents/"
cat >"$work/bin/systemd-run" <<'INNER'
#!/usr/bin/env bash
printf '%s\n' "$@" >"$FAKE/systemd-run.log"
while [[ $1 != -- ]]; do shift; done
shift
exec "$@"
INNER
cat >"$work/bin/systemctl" <<'INNER'
#!/usr/bin/env bash
echo "$*" >>"$FAKE/systemctl.log"
[[ ! -s $FAKE/uv.pid ]] || kill -TERM "$(cat "$FAKE/uv.pid")"
INNER
cat >"$work/bin/nix" <<'INNER'
#!/usr/bin/env bash
[[ "$1 $2" == "develop -c" ]] || exit 9
exec "${@:3}"
INNER
cat >"$work/bin/uv" <<'INNER'
#!/usr/bin/env bash
echo "$*" >"$FAKE/uv.log"
echo "${*: -1}" >>"$FAKE/order"
echo $$ >"$FAKE/uv.pid"
[[ -z ${FAKE_HANG:-} ]] || exec sleep 1000
rm "$FAKE/uv.pid"
exit "${FAKE_STATUS:-0}"
INNER
cat >"$work/bin/git" <<'INNER'
#!/usr/bin/env bash
[[ "$1 $2 $3" == "worktree remove --force" ]] && rm -rf "$4"
[[ $1 != write-tree ]] || echo 1234abcd
INNER
chmod +x "$work"/bin/*
export PATH="$work/bin:$PATH"
# A CI pod has less free memory than a run on the runner needs.
export PYTEST_REMOTE_SCOPES=$work/scopes PYTEST_REMOTE_MEMINFO=$work/meminfo PYTEST_REMOTE_SHORT=-1
echo "MemAvailable: 60000000 kB" >"$PYTEST_REMOTE_MEMINFO"
cd "$tree"

fail() {
	echo "FAIL: $1" >&2
	cat "$work/out" "$work/uv.log" >&2 2>/dev/null || true
	exit 1
}
# run ARGS...: runs the script with an input that stays open, as ssh gives it.
run() {
	got=0
	rm -f "$work"/*.log
	./scripts/agents/pytest-remote-inner.sh "$@" >"$work/out" 2>&1 < <(exec sleep 20) || got=$?
}
workers() { grep -qF -- "-n 3 --dist loadgroup" "$work/uv.log"; }

run -q tests/sim/test_a.py
[[ $got -eq 0 ]] || fail "exit $got, want 0"
grep -qF "run --locked pytest -n 3 --dist loadgroup -q tests/sim/test_a.py" "$work/uv.log" || fail "a file run has no workers"
grep -qx MemoryMax=16G "$work/systemd-run.log" || fail "no memory cap"
[[ -z $(ls -A "$work/tmp") ]] || fail "the environment file is left behind"
FAKE_STATUS=1 run tests/sim
[[ $got -eq 1 ]] || fail "test failure: exit $got, want 1"
[[ $(tail -1 "$HOME/.cache/mapgen-test-runs.tsv" | cut -f4-) == $'1\tcurrent\t1234abcd\ttests/sim' ]] || fail "the run is not in the log"
for args in "tests/sim/test_a.py::test_b" "-s tests/sim/test_a.py" "-sv tests/sim" "-xs tests/sim" \
	"--capture=no tests/sim" "--capture no tests/sim" "--capture=tee-sys tests/sim" "-p no:xdist tests/sim"; do
	# shellcheck disable=SC2086 # a list of arguments
	run $args
	! workers || fail "$args: runs in workers"
	grep -qF -- "$args" "$work/uv.log" || fail "$args: pytest got other arguments"
done
for args in "-rs tests/sim" "-x -q tests/sim" "--capture fd tests/sim" "-k slow tests/sim"; do
	# shellcheck disable=SC2086 # a list of arguments
	run $args
	workers || fail "$args: runs in one process"
done

# Only worktrees that no run used for a day go, and never one with a run in it.
mkdir "$HOME/wt/old" "$HOME/wt/recent" "$HOME/wt/busy"
mkdir -p "$HOME/.cache/jax-tests"
touch "$HOME/.cache/jax-tests/new"
touch -d '4 days ago' "$HOME/.cache/jax-tests/old"
touch -d '25 hours ago' "$HOME/wt/old" "$HOME/wt/busy" "$tree"
touch -d '23 hours ago' "$HOME/wt/recent"
exec 8<"$HOME/wt/busy"
flock -s 8
run tests/sim 8<&-
[[ ! -e $HOME/wt/old && -e $HOME/wt/recent && -e $HOME/wt/busy && -e $tree ]] || fail "the wrong worktrees were removed"
exec 8<&-
[[ ! -e $HOME/.cache/jax-tests/old && -e $HOME/.cache/jax-tests/new ]] || fail "the wrong cache entries were removed"

# With every slot taken runs wait. A short run then goes before a long one that came first.
exec 8>"$HOME/.cache/mapgen-test-queue/run-1.1"
flock -n 8
rm -f "$work"/*.log "$work/order"
queued() { # queued OUT ARGS...
	PYTEST_REMOTE_CPUS=1 ./scripts/agents/pytest-remote-inner.sh "${@:2}" >"$1" 2>&1 < <(exec 8>&-; exec sleep 20) 8>&- &
	for _ in $(seq 100); do grep -q waiting "$1" && return; sleep 0.05; done
	fail "a run without a slot does not say that it waits"
}
queued "$work/long" tests/sim/test_a.py tests/sim/test_b.py
long=$!
queued "$work/folder" tests/sim
folder=$!
queued "$work/short" tests/sim/test_c.py
short=$!
[[ ! -e $work/order ]] || fail "a run without a slot started"
# throwaway.py reads the message to leave the wait out of a time limit.
reads() { # reads PATTERN FILE
	PYTHONPATH=$here python3 -c 'import sys, throwaway
sys.exit(not getattr(throwaway, sys.argv[1]).search(open(sys.argv[2]).read()))' "$1" "$2"
}
reads RUNNER_WAITS "$work/long" || fail "throwaway.py does not know the message of a wait"
! reads RUNNER_WAIT_ENDS "$work/long" || fail "throwaway.py takes a wait for its end"
exec 8>&-
wait "$long" "$folder" "$short" || fail "a run that waited failed"
reads RUNNER_WAIT_ENDS "$work/long" || fail "throwaway.py does not see the end of a wait"
[[ $(tr '\n' ' ' <"$work/order") == "tests/sim/test_c.py tests/sim/test_b.py tests/sim " ]] || fail "order: $(cat "$work/order")"

# A run that ends leaves no ticket: pytest-remote.sh counts them.
[[ -z $(find "$HOME/.cache/mapgen-test-queue" -type f -name '*-*' ! -name run-1.1) ]] || fail "a ticket is left behind: $(ls "$HOME/.cache/mapgen-test-queue")"

# Admission by CPUs. Another run holds ticket run-1.1 with the given cost; starts and waits say what a run then does.
queue=$HOME/.cache/mapgen-test-queue
try() { # try COST CPUS ARGS...: sets $did to started or waited
	rm -f "$work"/*.log "$work/out" # an old `out` can say that the run before this one waited
	exec 8>"$queue/run-1.1"
	flock -n 8
	echo "$1 /elsewhere: tests/sim" >&8
	PYTEST_REMOTE_CPUS=$2 ./scripts/agents/pytest-remote-inner.sh "${@:3}" >"$work/out" 2>&1 < <(exec 8>&-; exec sleep 20) 8>&- &
	local pid=$!
	did=
	for _ in $(seq 100); do
		[[ ! -e $work/uv.log ]] || did=started
		! grep -q waiting "$work/out" || did=waited
		[[ -z $did ]] || break
		sleep 0.05
	done
	[[ $did != waited ]] || kill "$pid"
	wait "$pid" 2>/dev/null || true
	exec 8>&-
}
expect() { # expect DID COST CPUS ARGS...
	try "${@:2}"
	[[ $did == "$1" ]] || fail "cost $2 of $3 taken, ${*:4}: $did, want $1"
}
expect started 11 14 tests/sim
expect waited 12 14 tests/sim
expect started 12 14 tests/sim/test_a.py
expect waited 13 14 tests/sim/test_a.py
expect started 13 14 tests/sim/test_a.py::test_b tests/sim/test_a.py::test_c
expect started 13 14 -s tests/sim
expect waited 14 14 tests/sim/test_a.py::test_b
# An older script writes no cost: its run counts as 3. A run that locks an old slot does too.
expect started "" 6 tests/sim
expect waited "" 5 tests/sim
mkdir "$HOME/.cache/mapgen-test-slots"
exec 9>"$HOME/.cache/mapgen-test-slots/1"
flock -n 9
expect waited 1 6 tests/sim 9>&-
expect started 1 7 tests/sim 9>&-
exec 9>&-
expect started 1 6 tests/sim
# A run with one worker left takes one CPU. Before its workers start it takes its cost.
mkdir -p "$work/scopes/mapgen-pytest-1.scope"
echo $$ >"$work/scopes/mapgen-pytest-1.scope/cgroup.procs"
expect waited 3 5 tests/sim
# The fake worker is bash: in the CI image sleep is part of one coreutils program, which goes by its name.
mkfifo "$work/idle"
bash -c 'exec -a "import sys;exec(eval(sys.stdin.readline()))" bash -c "read -rt 60 <>\"$FAKE/idle\""' &
worker=$!
echo "$worker" >>"$work/scopes/mapgen-pytest-1.scope/cgroup.procs"
sleep 0.2
expect started 3 4 tests/sim
kill "$worker"
rm -r "$work/scopes"
# A run that needs 3 CPUs keeps its place: a later run that needs only 1 does not pass it.
exec 8>"$queue/run-1.1"
flock -n 8
echo "13 /elsewhere: tests/sim" >&8
PYTEST_REMOTE_CPUS=14 ./scripts/agents/pytest-remote-inner.sh tests/sim >"$work/big" 2>&1 < <(exec 8>&-; exec sleep 20) 8>&- &
big=$!
for _ in $(seq 100); do grep -q waiting "$work/big" && break; sleep 0.05; done
exec 8>&-
expect waited 13 14 -s tests/sim
wait "$big" || fail "the run at the head of the queue failed"
# Memory for the workers and a reserve must be free.
echo "MemAvailable: 17000000 kB" >"$PYTEST_REMOTE_MEMINFO"
expect waited 1 14 tests/sim
expect started 1 14 tests/sim/test_a.py
echo "MemAvailable: 60000000 kB" >"$PYTEST_REMOTE_MEMINFO"

# A run expected to be short has 4 places of its own, so it does not wait behind the others.
unset PYTEST_REMOTE_SHORT
log=$HOME/.cache/mapgen-test-runs.tsv
: >"$log"
mkdir -p tests/ci
echo '{"tests/sim/test_quick.py": 20, "tests/sim/test_slow.py": 500}' >tests/ci/file_seconds.json
expect started 14 14 tests/sim/test_quick.py
expect waited 14 14 tests/sim/test_slow.py
expect waited 14 14 tests/sim/test_quick.py tests/sim/test_slow.py
expect waited 14 14 tests/sim/test_quick.py tests/sim/test_unknown.py
expect waited 14 14 tests/sim
# The last run of the same tests counts more than the table.
printf 't\t0\t%s\t0\tw\th\t%s\n' 900 "-q tests/sim/test_quick.py" 30 "-q tests/sim/test_slow.py" >>"$log"
expect waited 14 14 tests/sim/test_quick.py
expect started 14 14 tests/sim/test_slow.py
for n in 1 2 3 4; do
	exec {fd}>"$queue-short/run-$n.$n"
	flock -n "$fd"
	echo "1 /elsewhere: x" >&"$fd"
done
expect waited 0 14 tests/sim/test_slow.py
rm "$queue-short"/run-*

# The end of the input stops the run.
rm -f "$work"/*.log
mkfifo "$work/input"
FAKE_HANG=1 ./scripts/agents/pytest-remote-inner.sh tests/sim >"$work/out" 2>&1 <"$work/input" &
pid=$!
exec 7>"$work/input"
for _ in $(seq 100); do [[ -s $work/uv.pid ]] && break; sleep 0.05; done
! flock -n "$tree" true || fail "a running run does not hold its worktree"
running=$(cat "$work/uv.pid")
exec 7>&-
for _ in $(seq 100); do kill -0 "$running" 2>/dev/null || break; sleep 0.05; done
! kill -0 "$running" 2>/dev/null || fail "the run goes on after its caller is gone"
grep -q '^--user stop mapgen-pytest-.*\.scope$' "$work/systemctl.log" || fail "the scope was not stopped"
wait "$pid" 2>/dev/null && fail "a stopped run reports success"
echo "pytest-remote-inner_test.sh: ok"
