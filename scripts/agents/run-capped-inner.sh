#!/usr/bin/env bash
# The part of run-capped.sh that runs inside the memory-capped scope. Usage:
# run-capped-inner.sh COMMAND [ARGUMENTS...]. It is a file, not a `bash -c`
# string, because systemd-run expands `${...}` in its command line.
#
#  - It loads the environment file named by RUN_CAPPED_ENVFILE (skipping
#    SUDO_* and names that are not plain variable names, such as exported shell
#    functions) and deletes it.
#  - It runs the command in its own process group, and on TERM, INT or HUP stops
#    that whole group, so a killed run never leaves a process behind in the scope.
#  - RUN_CAPPED_TIMEOUT, when set, limits the command's time.
#  - It reads the scope's own memory.events before the scope goes away: oom_kill
#    counts kills of any process in the cgroup, including the command's children.
#    RUN_CAPPED_EVENTS names the events file in the shell tests. Its `oom`
#    counts the times the scope itself hit its own limit with nothing left to
#    reclaim; a kill with `oom` 0 came from the shared slice's limit.
while IFS= read -r -d '' entry; do
	name=${entry%%=*}
	case $name in
	SUDO_* | RUN_CAPPED_CAP | RUN_CAPPED_BUDGET | RUN_CAPPED_NAME | RUN_CAPPED_ENVFILE) continue ;;
	esac
	# shellcheck disable=SC2163 # export NAME=value is meant
	[[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && export "$entry"
done <"$RUN_CAPPED_ENVFILE"
rm -f "$RUN_CAPPED_ENVFILE"
# A signal that arrives before the child exists is remembered and passed on as
# soon as it does.
child=
pending=
# The child gets its own process group, so the kill reaches everything it
# started. Interactive runs (--pdb) need the plain command instead: a
# background job has no terminal input.
set -m
relay() { kill -TERM -- "-$child" 2>/dev/null; }
trap 'pending=TERM; [[ -n $child ]] && relay' TERM INT HUP
nice -n 19 ${RUN_CAPPED_TIMEOUT:+timeout -k 10 "$RUN_CAPPED_TIMEOUT"} "$@" &
child=$!
[[ -n $pending ]] && relay
wait "$child"
status=$?
# wait returns early when a trapped signal arrives; wait for the real exit.
while kill -0 "$child" 2>/dev/null; do
	wait "$child"
	status=$?
done
if [[ -n ${RUN_CAPPED_TIMEOUT:-} && $status -eq 124 ]]; then
	echo "$RUN_CAPPED_NAME: the run was stopped after its time limit of $RUN_CAPPED_TIMEOUT." >&2
fi
events=${RUN_CAPPED_EVENTS:-/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.events}
kills=$(awk '$1 == "oom_kill" {print $2}' "$events" 2>/dev/null)
if [ "${kills:-0}" -gt 0 ]; then
	own=$(awk '$1 == "oom" {print $2}' "$events" 2>/dev/null)
	if [ "${own:-0}" -gt 0 ]; then
		echo "$RUN_CAPPED_NAME: the run was killed for memory: it passed its own cap of $RUN_CAPPED_CAP. Run less per call (fewer files or tests, a smaller input), or ask on the issue." >&2
	else
		echo "$RUN_CAPPED_NAME: the run was killed for memory, but not by its own cap of $RUN_CAPPED_CAP: the shared slice of all capped runs (${RUN_CAPPED_BUDGET:-its budget}) was full. Re-run; this is not your test's size." >&2
	fi
	[ "$status" -eq 0 ] && status=1
fi
exit "$status"
