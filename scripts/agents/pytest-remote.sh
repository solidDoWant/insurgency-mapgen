#!/usr/bin/env bash
# Runs a tests/sim pytest run on the test runner, a second machine, so that the
# simulator tests don't compete with the agents for the shared VM's CPUs.
# pytest-capped.sh starts it. Usage: pytest-remote.sh [pytest arguments...]
#
# It hands the run back to pytest-capped.sh, on this machine, when no runner is
# set up, when the runner does not answer, and when the run needs something only
# this machine has: only runs whose every target is under tests/sim go to the
# runner.
#
# A run goes where it starts first: a run of one test file or test stays here when
# runs wait on the runner and a slot is free here. Longer runs go to the runner,
# where they get several processes.
#
# The runner's ssh destination is the first line of ~/.config/mapgen/test-runner
# (PYTEST_REMOTE_FILE overrides the path); PYTEST_REMOTE=0 turns the runner off.
# The worktree, uncommitted and untracked files included, is copied to ~/wt/ there.
set -uo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
arguments=("$@")
lock=
run_locally() {
	[[ -n $lock ]] && exec {lock}>&-
	PYTEST_REMOTE=0 exec "$here/pytest-capped.sh" "${arguments[@]}"
}
local_instead() {
	echo "pytest-remote: warning: $1; running the tests on this machine." >&2
	run_locally
}

file=${PYTEST_REMOTE_FILE:-$HOME/.config/mapgen/test-runner}
[[ -r $file ]] || run_locally
read -r host <"$file"
[[ -n $host ]] || run_locally
root=$(git rev-parse --show-toplevel 2>/dev/null) || run_locally
[[ $root == "$(pwd -P)" ]] || run_locally

targets=0
for arg in "$@"; do
	case $arg in
	*..* | /* | *=/* | -m* | --pdb* | --trace | --basetemp* | --junit* | -n*) run_locally ;;
	tests/sim | ./tests/sim) targets=$((targets + 2)) ;;
	tests/sim/* | ./tests/sim/*)
		targets=$((targets + 1))
		[[ $arg == *.py || $arg == *::* ]] || targets=$((targets + 1))
		;;
	tests | tests/* | ./*) run_locally ;;
	esac
done
((targets > 0)) || run_locally

name="$(basename "$root")-$(cksum <<<"$root" | cut -d' ' -f1)"
# A second run would change the copied files under the first one.
exec {lock}>"${TMPDIR:-/tmp}/pytest-remote-$name.lock"
flock -n "$lock" || local_instead "another run of this worktree is on the runner"

ssh=(ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=4)
export GIT_SSH_COMMAND="${ssh[*]}"
git push -q --no-verify --force "$host:mapgen" "HEAD:refs/heads/wt/$name" ||
	local_instead "the runner does not take the commit"
waiting=$("${ssh[@]}" -n "$host" "cd mapgen && { [ -d ../wt/$name ] || git worktree add -q --detach ../wt/$name wt/$name; } && cd ../wt/$name && git checkout -q -f --detach wt/$name && touch . && { ls ~/.cache/mapgen-test-queue 2>/dev/null | grep -c ^wait-; :; }") ||
	local_instead "the runner cannot check out the commit"
# shellcheck source=scripts/agents/run-queue.sh
source "$here/run-queue.sh"
if ((targets == 1 && ${waiting:-0} > 0)) && [[ -d ${PYTEST_REMOTE_SYSTEMD:-/run/systemd/system} ]] &&
	run_queue_free "${RUN_CAPPED_QUEUE:-/tmp/mapgen-run-queue}" "${RUN_CAPPED_SLOTS:-4}"; then
	echo "pytest-remote: $waiting runs wait on the test runner and this machine has a free slot; running here." >&2
	run_locally
fi
# -O keeps the time that `touch` set: the runner removes worktrees with an old one.
rsync -a -O --delete --exclude=/.git --exclude=/.venv --exclude=/.claude/worktrees --filter=':- .gitignore' \
	-e "${ssh[*]}" ./ "$host:wt/$name/" ||
	local_instead "copying the worktree to the runner failed"

command="cd wt/$name || exit 255; exec ./scripts/agents/pytest-remote-inner.sh"
for setting in PYTEST_ADDOPTS XLA_FLAGS JAX_PLATFORMS HYPOTHESIS_PROFILE RUN_CAPPED_TIMEOUT; do
	[[ -n ${!setting:-} ]] && command="export $setting=$(printf %q "${!setting}"); $command"
done
command+=$(printf ' %q' "$@")

# Start and end of the run, its wait included, for time-box.py.
times=${MAPGEN_RUN_TIMES:-/dev/null}
began=$(date +%s)
echo "$$ $began" >>"$times"

# The runner stops the run when its input ends. tail ends with this script, so a
# killed run never goes on there. Neither may hold the lock.
ssh_pid=
stopped=
trap 'stopped=1; [[ -n $ssh_pid ]] && kill -TERM "$ssh_pid" 2>/dev/null' TERM INT HUP
"${ssh[@]}" "$host" "bash -lc $(printf %q "$command")" {lock}>&- < <(
	exec {lock}>&-
	exec tail -f --pid=$$ /dev/null
) &
ssh_pid=$!
wait "$ssh_pid"
status=$?
while kill -0 "$ssh_pid" 2>/dev/null; do
	wait "$ssh_pid"
	status=$?
done
echo "$$ $began $(date +%s)" >>"$times"
[[ -n $stopped ]] && exit 143
((status == 255)) && local_instead "the connection to the runner was lost"
exit "$status"
