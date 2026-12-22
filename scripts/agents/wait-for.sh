#!/usr/bin/env bash
# Waits up to SECONDS (default 580) for REGEX to appear in FILE, the log of a
# run in the background, then prints the last 20 lines of FILE. It returns
# early when the run has ended: when no process has FILE open for writing any
# more. Exit status: 0 = found, 4 = the run ended without a match, 3 = not yet
# (call again), 2 = usage error.
#
# Give the Bash call a timeout of 600000 ms, its maximum. A subagent passes 230:
# its prompt cache expires after 5 minutes, and a resumed turn after a longer
# gap writes the whole context again. A main session's cache lasts longer.
#
#   ./scripts/agents/wait-for.sh /tmp/w42/sim.log '^(ok|FAIL)\s'
set -uo pipefail

if [ $# -lt 2 ]; then
  echo "usage: $0 FILE REGEX [SECONDS]" >&2
  exit 2
fi
file=$1 regex=$2 limit=${3:-580}
deadline=$(( $(date +%s) + limit ))

found() {
  if [ -f "$file" ] && grep -qE -- "$regex" "$file"; then
    tail -n 20 "$file"
    exit 0
  fi
}
# Whether some process has the file open for writing.
written() {
  [ -n "$(find /proc/[0-9]*/fd -lname "$(realpath "$file")" -perm -200 -print -quit 2>/dev/null)" ]
}

idle=0
while :; do
  found
  # Three checks in a row, so that `run >log; echo done >>log` is not cut off between its two parts.
  if [ ! -f "$file" ] || written; then idle=0; else idle=$((idle + 1)); fi
  if [ "$idle" -ge 3 ]; then
    found
    echo "wait-for: the run has ended (no process writes to $file) and /$regex/ is not in it; last output:" >&2
    tail -n 20 "$file" >&2
    exit 4
  fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "wait-for: no match for /$regex/ in $file after ${limit}s; last output:" >&2
    if [ -f "$file" ]; then
      tail -n 5 "$file" >&2
      echo "wait-for: $file last written $(( $(date +%s) - $(stat -c %Y "$file") ))s ago" >&2
    fi
    exit 3
  fi
  sleep 1
done
