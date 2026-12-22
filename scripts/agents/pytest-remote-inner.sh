#!/usr/bin/env bash
# The part of pytest-remote.sh that runs on the test runner, in the copied
# worktree. Usage: pytest-remote-inner.sh [pytest arguments...]
#
#  - It waits until enough of the 14 CPUs are free. A run in one process takes 1, a
#    run of one test file 2 and any other run 3 (measured: 1.2, 1.9 and 2.2 to 3.2).
#    When some of its workers have ended, a run takes only as many as are left: many
#    long runs end with one worker in one long test.
#  - A run expected to take at most 2 minutes has places of its own (4), beside the
#    14 CPUs: it never waits behind a long run. The expected time is that of the last
#    run of the same tests, else the sum of tests/ci/file_seconds.json.
#  - Of the others, a run of one test file or test goes first. Any other run queues as
#    if it had come 10 minutes later, so shorter runs pass it only for that long.
#  - It appends a line per run to ~/.cache/mapgen-test-runs.tsv: end time, seconds in
#    the queue, seconds of the run, exit status, worktree, hash of the files, arguments.
#  - It runs pytest in a memory-capped scope of the user's systemd, and stops
#    that scope when its own input ends (the caller is gone).
#  - It removes worktrees in which no run started for 24 hours and none waits or
#    runs, and entries of the JAX compile cache written over three days ago.
set -uo pipefail

cpus=${PYTEST_REMOTE_CPUS:-14}
workers=${PYTEST_REMOTE_WORKERS:-3}
short_seconds=${PYTEST_REMOTE_SHORT:-120}
short_places=4
cap=${PYTEST_REMOTE_MEMORY_MAX:-16G}
queue=$HOME/.cache/mapgen-test-queue
mkdir -p "$queue"
# shellcheck source=scripts/agents/run-queue.sh
source "$(dirname "$0")/run-queue.sh"
scopes=${PYTEST_REMOTE_SCOPES:-/sys/fs/cgroup/user.slice/user-$UID.slice/user@$UID.service/app.slice}
old_slots=$HOME/.cache/mapgen-test-slots

# The CPUs of a run: the cost in its ticket (3 from an older copy of this script), or fewer once it has fewer xdist
# workers. Before the workers start and in a run without them, it finds none. A worker that has ended is not listed.
run_queue_cost() {
	local pid part count=0
	read -r REPLY _ <"$1"
	[[ $REPLY =~ ^[0-9]+$ ]] || REPLY=3
	while read -r pid; do
		part=() # mapfile keeps the old value when the process has ended
		mapfile -d '' -t part <"/proc/$pid/cmdline"
		[[ ${part[*]} != *"exec(eval(sys.stdin.readline"* ]] || count=$((count + 1))
	done <"$scopes/mapgen-pytest-${1##*.}.scope/cgroup.procs"
	((count == 0 || count >= REPLY)) || REPLY=$count
} 2>/dev/null

# Worktrees from before the queue lock one of 4 slot files instead; each such run counts as 3 CPUs. No run starts
# when the memory for its workers (up to 2.5 GB each) and a reserve of 8 GB are not free.
run_queue_outside() {
	local slot key available
	while read -r key available _; do
		[[ $key != MemAvailable: ]] || break
	done <"${PYTEST_REMOTE_MEMINFO:-/proc/meminfo}"
	((available >= (8 + 3 * $1) * 1024 * 1024)) || return 1
	REPLY=0
	[[ -z ${short:-} ]] || return 0
	for slot in "$old_slots"/*; do
		[[ ! -e $slot ]] || flock -n "$slot" true || REPLY=$((REPLY + 3))
	done
}
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax-tests
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

touch .
# Held until this script ends, so that no other run removes the worktree.
exec {in_use}<.
flock -s "$in_use"
unit=mapgen-pytest-$$
# The watcher keeps the caller's input as fd 3; bash gives a background job
# /dev/null as its input otherwise.
exec 3<&0 </dev/null
(
	cat <&3 >/dev/null
	systemctl --user stop "$unit.scope" 2>/dev/null
	kill -TERM $$ 2>/dev/null
) >/dev/null 2>&1 &
watcher=$!
exec 3<&-
trap 'pkill -P "$watcher" 2>/dev/null; kill "$watcher" 2>/dev/null; rm -f "$queue"/*."$$"' EXIT
trap 'exit 143' TERM INT HUP

find "$HOME/wt" -mindepth 1 -maxdepth 1 -type d -mmin +1440 -print0 2>/dev/null |
	while IFS= read -r -d '' old; do flock -n "$old" git worktree remove --force "$old" 2>/dev/null; done
find "$JAX_COMPILATION_CACHE_DIR" -type f -mmin +4320 -delete 2>/dev/null

# What the run tests: two runs with the same hash and arguments do the same work.
index=$(mktemp)
cp "$(git rev-parse --git-path index)" "$index" 2>/dev/null
tree=$(GIT_INDEX_FILE=$index git -c core.fsmonitor=false add -A 2>/dev/null && GIT_INDEX_FILE=$index git write-tree 2>/dev/null)
rm -f "$index"

# A few single tests run in one process: starting the workers costs more than
# they save. loadgroup keeps an xdist_group's tests in one worker.
parallel=(-p no:xdist)
for arg in "$@"; do
	[[ $arg == tests/sim* || $arg == ./tests/sim* ]] && [[ $arg != *::* ]] && parallel=(-n "$workers" --dist loadgroup)
done
[[ " $* " == *no:xdist* ]] && parallel=()
# Workers hide what a test prints with -s, alone or after other flags that take no value (-xs, -sv).
previous=
for arg in "$@"; do
	[[ $previous == --capture ]] && arg=--capture=$arg
	[[ $arg =~ ^-[vqxlh]*s || $arg == --capture=no || $arg == --capture=tee-sys ]] && parallel=(-p no:xdist)
	previous=$arg
done

targets=0
delay=0
for arg in "$@"; do
	[[ $arg == tests/sim* || $arg == ./tests/sim* ]] && targets=$((targets + 1))
	[[ $arg != *.py && $arg != *::* && $arg == *tests/sim* ]] && delay=600
done
((targets > 1)) && delay=600
cost=1
[[ ${parallel[*]} != "-n "* ]] || cost=$((delay == 0 ? 2 : workers))
log=$HOME/.cache/mapgen-test-runs.tsv
# Prints the seconds this run is expected to take, or nothing when it names a folder or an unknown file.
expected() {
	python3 - "$log" "$@" <<-'PYTHON'
		import json, sys
		tests = lambda args: sorted(a.removeprefix("./") for a in args if a.removeprefix("./").startswith("tests/"))
		mine = tests(sys.argv[2:])
		try:
		    runs = [line.rstrip("\n").split("\t") for line in open(sys.argv[1], errors="replace").readlines()[-2000:]]
		except OSError:
		    runs = []
		past = [int(r[2]) for r in runs if len(r) > 6 and r[3] in "01" and tests(r[6].split()) == mine]
		try:
		    table = json.load(open("tests/ci/file_seconds.json"))
		except OSError:
		    table = {}
		if past:
		    print(past[-1])
		elif mine and all(t.split("::")[0] in table for t in mine):
		    print(int(30 + sum(table[t.split("::")[0]] for t in mine) / min(3, len(mine))))
	PYTHON
}
short=
seconds=$(expected "$@" 2>/dev/null)
if [[ -n $seconds ]] && ((seconds <= short_seconds)); then
	short=1 queue=$queue-short cpus=$short_places cost=1
	mkdir -p "$queue"
fi
came=$SECONDS
run_queue_enter "$queue" "$cpus" pytest-remote "$*" "$delay" "$cost" || exit 1
started=$SECONDS

envfile=$(mktemp)
echo "pytest-remote: running on the test runner." >&2
RUN_CAPPED_NAME=pytest-remote RUN_CAPPED_CAP=$cap RUN_CAPPED_BUDGET="the runner's memory" RUN_CAPPED_ENVFILE=$envfile \
	systemd-run --user --scope -q --expand-environment=no --unit="$unit" \
	-p "MemoryMax=$cap" -p MemorySwapMax=0 -p OOMPolicy=continue -- \
	bash scripts/agents/run-capped-inner.sh nix develop -c uv run --locked pytest "${parallel[@]}" "$@" {run_queue_fd}>&- {in_use}<&- &
wait $!
status=$?
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" $((started - came)) $((SECONDS - started)) "$status" \
	"${PWD##*/}" "$tree" "$*" >>"$log"
exit "$status"
