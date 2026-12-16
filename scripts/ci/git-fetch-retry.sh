#!/bin/sh
# Usage: git-fetch-retry.sh FETCH-ARGS...
# Runs `git fetch FETCH-ARGS` so that a stalled connection costs about a minute, not the run:
# git aborts a transfer slower than 1000 bytes/s for 60 s, and the fetch is tried up to three
# times with a short pause. Exits with the status of the last try. GIT_FETCH_PAUSES (seconds,
# space separated, default "2 5") sets the pauses between tries. Plain POSIX sh.
set -u

pauses=${GIT_FETCH_PAUSES:-2 5}
tries=0
while :; do
  git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=60 fetch "$@" && exit 0
  status=$?
  tries=$((tries + 1))
  [ "$tries" -lt 3 ] || exit "$status"
  pause=$(echo "$pauses" | cut -d' ' -f"$tries")
  echo "git fetch failed (status $status); try $((tries + 1)) of 3 in ${pause:-0} s" >&2
  sleep "${pause:-0}"
done
