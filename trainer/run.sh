#!/usr/bin/env bash
# Usage: run.sh RUN_DIR/config.yaml. The run folder is the folder of the config.
# The device comes from jax.default_backend(). SIGTERM stops with a resumable checkpoint; run again to resume.
#
# A crash (the trainer exits non-zero, for example a GPU out-of-memory) restarts the trainer, which resumes from
# the last checkpoint. After MAPGEN_RESTART_LIMIT restarts (default 3) within MAPGEN_RESTART_WINDOW seconds
# (default 3600) the script stops with a message and the trainer's exit code, so a crash loop does not spin.
# MAPGEN_RESTART_DELAY seconds (default 10) pass before each restart.
set -uo pipefail
config="${1:?usage: run.sh RUN_DIR/config.yaml}"
limit="${MAPGEN_RESTART_LIMIT:-3}"
window="${MAPGEN_RESTART_WINDOW:-3600}"
delay="${MAPGEN_RESTART_DELAY:-10}"

stopping=0
child=0
on_term() {
  stopping=1
  if [ "$child" -ne 0 ]; then kill -TERM "$child" 2>/dev/null; fi
}
trap on_term TERM INT

restarts=() # the times (seconds) of the restarts in the window
while true; do
  uv run mapgen sim train --config "$config" &
  child=$!
  status=0
  # `wait` returns early when a trapped signal arrives; wait again for the trainer to finish its checkpoint.
  wait "$child" || status=$?
  while kill -0 "$child" 2>/dev/null; do wait "$child" || status=$?; done
  child=0
  if [ "$status" -eq 0 ] || [ "$stopping" -eq 1 ]; then exit "$status"; fi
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
  restarts+=("$now")
  echo "run.sh: the trainer crashed (exit $status); restart ${#restarts[@]} of $limit, resuming from the last checkpoint in $delay seconds" >&2
  sleep "$delay"
done
