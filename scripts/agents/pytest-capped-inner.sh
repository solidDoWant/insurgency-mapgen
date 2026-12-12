#!/usr/bin/env bash
# The part of pytest-capped.sh that runs inside the memory-capped scope. Usage:
# pytest-capped-inner.sh COMMAND [ARGUMENTS...]. It is a file, not a `bash -c`
# string, because systemd-run expands `${...}` in its command line.
#
#  - It loads the environment file named by PYTEST_CAPPED_ENVFILE (skipping
#    SUDO_* and names that are not plain variable names, such as exported shell
#    functions) and deletes it.
#  - It runs the command in its own process group, and on TERM, INT or HUP stops
#    that whole group, so a killed run never leaves pytest behind in the scope.
#  - It reads the scope's own memory.events before the scope goes away: oom_kill
#    counts kills of any process in the cgroup, including pytest's children.
#    PYTEST_CAPPED_EVENTS names the events file in the shell test.
while IFS= read -r -d '' entry; do
	name=${entry%%=*}
	case $name in
	SUDO_* | PYTEST_CAPPED_CAP | PYTEST_CAPPED_ENVFILE) continue ;;
	esac
	# shellcheck disable=SC2163 # export NAME=value is meant
	[[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && export "$entry"
done <"$PYTEST_CAPPED_ENVFILE"
rm -f "$PYTEST_CAPPED_ENVFILE"
# A signal that arrives before the child exists is remembered and passed on as
# soon as it does.
child=
pending=
group=
# Without a terminal the child gets its own process group, so the kill reaches
# everything it started. With a terminal (interactive use) it stays in the
# foreground group, so a debugger can read stdin; then only the child is killed.
if [ ! -t 0 ]; then
	set -m
	group=-
fi
relay() { kill -TERM -- "${group}$child" 2>/dev/null; }
trap 'pending=TERM; [[ -n $child ]] && relay' TERM INT HUP
nice -n 19 "$@" &
child=$!
[[ -n $pending ]] && relay
wait "$child"
status=$?
# wait returns early when a trapped signal arrives; wait for the real exit.
while kill -0 "$child" 2>/dev/null; do
	wait "$child"
	status=$?
done
events=${PYTEST_CAPPED_EVENTS:-/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.events}
kills=$(awk '$1 == "oom_kill" {print $2}' "$events" 2>/dev/null)
if [ "${kills:-0}" -gt 0 ]; then
	echo "pytest-capped: the run was killed for memory (cap $PYTEST_CAPPED_CAP). Run fewer files or tests (use -k), or ask on the issue." >&2
	[ "$status" -eq 0 ] && status=1
fi
exit "$status"
