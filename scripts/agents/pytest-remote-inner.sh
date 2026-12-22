#!/usr/bin/env bash
# The part of pytest-remote.sh that runs on the test runner, in the copied
# worktree. Usage: pytest-remote-inner.sh [pytest arguments...]
#
#  - It waits for one of a few run slots, so that parallel runs fit the machine.
#  - It runs pytest in a memory-capped scope of the user's systemd, and stops
#    that scope when its own input ends (the caller is gone).
#  - It removes worktrees that no run has used for three days.
set -uo pipefail

slots=${PYTEST_REMOTE_SLOTS:-4}
workers=${PYTEST_REMOTE_WORKERS:-3}
cap=${PYTEST_REMOTE_MEMORY_MAX:-16G}
locks=$HOME/.cache/mapgen-test-slots
mkdir -p "$locks"
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax-tests
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

touch .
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
trap 'pkill -P "$watcher" 2>/dev/null; kill "$watcher" 2>/dev/null' EXIT
trap 'exit 143' TERM INT HUP

slot=
waited=0
while [[ -z $slot ]]; do
	for ((i = 1; i <= slots; i++)); do
		exec {fd}>"$locks/$i"
		if flock -n "$fd"; then
			slot=$i
			break
		fi
		exec {fd}>&-
	done
	[[ -n $slot ]] && break
	((waited == 0)) && echo "pytest-remote: all $slots run slots of the test runner are busy; waiting." >&2
	waited=1
	sleep 3 &
	wait $!
done

find "$HOME/wt" -mindepth 1 -maxdepth 1 -type d -mtime +3 -print0 2>/dev/null |
	while IFS= read -r -d '' old; do git worktree remove --force "$old" 2>/dev/null; done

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

envfile=$(mktemp)
echo "pytest-remote: running on the test runner." >&2
RUN_CAPPED_NAME=pytest-remote RUN_CAPPED_CAP=$cap RUN_CAPPED_BUDGET="the runner's memory" RUN_CAPPED_ENVFILE=$envfile \
	systemd-run --user --scope -q --expand-environment=no --unit="$unit" \
	-p "MemoryMax=$cap" -p MemorySwapMax=0 -p OOMPolicy=continue -- \
	bash scripts/agents/run-capped-inner.sh nix develop -c uv run --locked pytest "${parallel[@]}" "$@" &
wait $!
