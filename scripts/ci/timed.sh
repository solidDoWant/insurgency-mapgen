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
exit "$status"
