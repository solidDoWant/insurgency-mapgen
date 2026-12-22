# shellcheck shell=bash
# A queue in front of N run slots, for scripts to source. run-capped.sh and
# pytest-remote-inner.sh use it.
#
#   run_queue_enter DIR SLOTS NAME WHAT [DELAY [COST]]
#
# returns once this process holds a slot, and keeps it until the process ends. NAME prefixes the messages and
# WHAT describes the run. Runs start in the order in which they came; a run with a DELAY queues as if it had
# come DELAY seconds later, so runs without one may pass it, but only those that come within that time.
#
# A run takes COST slots (default 1). The first in the queue waits until that many are free, and nobody passes it
# meanwhile, so a run with a high cost cannot starve. The ticket file starts with the cost. A script can replace
# the two functions below to count what runs really use.
#
# With RUN_QUEUE_WAITS=FILE it adds `PID START` to FILE when it begins to wait and `PID START END` when it has a
# slot (seconds since 1970), so that a caller with a time limit can leave the wait out (scheduler.py does).
#
# Every run has a ticket file in DIR, named wait-TIME.PID and later run-TIME.PID, and holds a lock on it. The kernel
# frees the lock when the process ends, however it ends, so a ticket that nobody locks is stale and is removed.
# Start children with {run_queue_fd}>&- so that one that outlives the run does not keep the slot.
run_queue_fd=

# Sets REPLY to the slots that the run with ticket $1 takes now.
run_queue_cost() {
	read -r REPLY _ <"$1"
	[[ $REPLY =~ ^[0-9]+$ ]] || REPLY=1 # written by an older copy of this file
}

# Sets REPLY to the slots taken outside this queue; fails when no run that takes $1 slots may start now.
run_queue_outside() {
	REPLY=0
}

# Succeeds when the owner of ticket $1 is gone, and removes the ticket.
_run_queue_stale() {
	local fd
	exec {fd}<"$1" || return 0
	if flock -n "$fd"; then
		rm -f "$1"
		exec {fd}<&-
		return 0
	fi
	exec {fd}<&-
	return 1
}

# Succeeds when ticket $2 is first and $4 of the $3 slots in $1 are free. The caller holds the lock of the folder.
_run_queue_turn() {
	local ticket used REPLY
	for ticket in "$1"/wait-*; do
		[[ $ticket == "$2" ]] && break
		[[ -e $ticket ]] || continue
		_run_queue_stale "$ticket" || return 1
	done
	run_queue_outside "$4" || return 1
	used=$REPLY
	for ticket in "$1"/run-*; do
		[[ -e $ticket ]] || continue
		_run_queue_stale "$ticket" && continue
		run_queue_cost "$ticket"
		used=$((used + REPLY))
	done
	((used == 0 || used + $4 <= $3))
}

run_queue_enter() {
	local dir=$1 slots=$2 name=$3 what=$4 delay=${5:-0} cost=${6:-1} lock ticket key ahead other shown="" said=0 turn came
	exec {lock}>"$dir/lock" || return 1
	flock "$lock"
	key=$(($(date +%s%N) + delay * 1000000000))
	came=$(date +%s)
	[[ -z ${RUN_QUEUE_WAITS:-} ]] || echo "$$ $came" >>"$RUN_QUEUE_WAITS"
	ticket=$dir/wait-$key.$$
	exec {run_queue_fd}>"$ticket"
	flock "$run_queue_fd"
	echo "$cost $PWD: $what" >"$ticket"
	flock -u "$lock"
	while :; do
		flock "$lock"
		turn=
		if _run_queue_turn "$dir" "$ticket" "$slots" "$cost"; then
			turn=1
			mv "$ticket" "$dir/run-$key.$$"
		fi
		flock -u "$lock"
		[[ -n $turn ]] && break
		ahead=0
		for other in "$dir"/wait-*; do
			[[ $other == "$ticket" ]] && break
			ahead=$((ahead + 1))
		done
		# A line now and then, so that nobody takes the wait for a hang.
		if [[ $ahead != "$shown" ]] || ((SECONDS - said >= 120)); then
			echo "$name: no free run slot; waiting, position $((ahead + 1)) in the queue." >&2
			shown=$ahead
			said=$SECONDS
		fi
		sleep 1 {run_queue_fd}>&- {lock}>&-
	done
	[[ -z ${RUN_QUEUE_WAITS:-} ]] || echo "$$ $came $(date +%s)" >>"$RUN_QUEUE_WAITS"
	exec {lock}>&-
}

# Succeeds when a run that came now would start at once.
run_queue_free() { # DIR SLOTS
	local lock free=1
	[[ -d $1 ]] || return 0
	exec {lock}>"$1/lock"
	flock "$lock"
	_run_queue_turn "$1" none "$2" 1 || free=
	exec {lock}>&-
	[[ -n $free ]]
}
