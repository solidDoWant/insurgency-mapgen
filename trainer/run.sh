#!/usr/bin/env bash
# Usage: run.sh RUN_DIR/config.yaml. The run folder is the folder of the config.
# The device comes from jax.default_backend(). SIGTERM stops with a resumable checkpoint; run again to resume.
#
# Exit codes of the trainer:
#   0          finished or stopped on request: the script exits 0.
#   2, 126, 127  a bad config or input, or a command that cannot run: running again fails the same way, so the script
#              exits with the code and does not restart.
#   130, 143   the trainer was stopped by SIGINT or SIGTERM: a deliberate stop, the script exits 0 and does not restart.
#              After a stop request, any other code is kept as the exit code, without a restart.
#   other      a crash (for example a GPU out-of-memory): the trainer is started again and resumes from its last
#              checkpoint, unless a limit below is reached. Then the script prints why and exits with the trainer's code.
# Limits (whole numbers): MAPGEN_RESTART_LIMIT restarts within MAPGEN_RESTART_WINDOW seconds (default 3 in 3600), and
# MAPGEN_RESTART_TOTAL restarts in the whole run of this script (default 5). MAPGEN_RESTART_DELAY seconds (default 10)
# pass before each restart. A value that is not a whole number is an error.
# SIGTERM or SIGINT to this script is passed to the trainer, and no new trainer starts after it.
set -uo pipefail
config="${1:?usage: run.sh RUN_DIR/config.yaml}"
limit="${MAPGEN_RESTART_LIMIT:-3}"
window="${MAPGEN_RESTART_WINDOW:-3600}"
total="${MAPGEN_RESTART_TOTAL:-5}"
delay="${MAPGEN_RESTART_DELAY:-10}"
for pair in "MAPGEN_RESTART_LIMIT=$limit" "MAPGEN_RESTART_WINDOW=$window" "MAPGEN_RESTART_TOTAL=$total" "MAPGEN_RESTART_DELAY=$delay"; do
  case "${pair#*=}" in
    '' | *[!0-9]*)
      echo "run.sh: ${pair%%=*} must be a whole number, not '${pair#*=}'" >&2
      exit 2
      ;;
  esac
done

stopping=0
child=0
# shellcheck disable=SC2329 # run by the trap
on_stop() {
  stopping=1
  if [ "$child" -ne 0 ]; then kill -TERM "$child" 2>/dev/null; fi
}
trap on_stop TERM INT

restarts=() # the times (seconds) of the restarts in the window
count=0     # the restarts of the whole run
while [ "$stopping" -eq 0 ]; do
  uv run mapgen sim train --config "$config" &
  child=$!
  # A stop that came before the trainer started reaches it now.
  if [ "$stopping" -eq 1 ]; then kill -TERM "$child" 2>/dev/null; fi
  # `wait` returns early (128 + signal) when a trapped signal arrives, with the trainer still there: wait again.
  # The code of the last wait, the one after which the trainer is gone, is the trainer's own.
  while true; do
    wait "$child"
    code=$?
    if ! kill -0 "$child" 2>/dev/null; then break; fi
  done
  # A signal can cut the last wait short (128 + signal) after the trainer exited but before `kill -0` ran: the
  # trainer is already reaped, and a final wait returns its real code (127 when there is nothing left to wait for).
  if [ "$stopping" -eq 1 ] && [ "$code" -gt 128 ]; then
    wait "$child"
    again=$?
    if [ "$again" -ne 127 ]; then code=$again; fi
  fi
  status=$code
  child=0
  if [ "$status" -eq 0 ] || [ "$status" -eq 130 ] || [ "$status" -eq 143 ]; then exit 0; fi
  # A stop keeps the trainer's code when it is a failure. Codes 2 (bad input), 126 and 127 (the command is not
  # runnable) fail the same way again, so they never restart.
  if [ "$stopping" -eq 1 ] || [ "$status" -eq 2 ] || [ "$status" -eq 126 ] || [ "$status" -eq 127 ]; then exit "$status"; fi
  now=$(date +%s)
  recent=()
  for t in "${restarts[@]+"${restarts[@]}"}"; do
    if [ $((now - t)) -lt "$window" ]; then recent+=("$t"); fi
  done
  restarts=("${recent[@]+"${recent[@]}"}")
  if [ "${#restarts[@]}" -ge "$limit" ]; then
    echo "run.sh: the trainer crashed (exit $status) and has restarted $limit times within $window seconds; not restarting again. Read the traceback above, fix the cause, then run this script again to resume." >&2
    exit "$status"
  fi
  if [ "$count" -ge "$total" ]; then
    echo "run.sh: the trainer crashed (exit $status) and has restarted $total times in this run; not restarting again. Read the traceback above, fix the cause, then run this script again to resume." >&2
    exit "$status"
  fi
  restarts+=("$now")
  count=$((count + 1))
  echo "run.sh: the trainer crashed (exit $status); restart $count of at most $total, resuming from the last checkpoint in $delay seconds" >&2
  sleep "$delay" &
  child=$!
  wait "$child"
  child=0
done
exit 0
