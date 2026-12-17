#!/usr/bin/env bash
# Runs a command and prints its wall time, so a CI stage log accounts for its
# whole duration. The exit status is the command's.
#
# Usage: scripts/ci/timed.sh LABEL COMMAND [ARGS...]
set -u

label=$1
shift
start=$SECONDS
"$@"
status=$?
printf '::: %4ss  %s\n' "$((SECONDS - start))" "$label"
# 124 is timeout(1)'s status when it stopped the command (137 after its KILL).
case $status in 124 | 137) echo "::: $label was stopped by its time limit" >&2 ;; esac
exit "$status"
