#!/usr/bin/env bash
# Print the time of every test and of every test file from the file tests/conftest.py appends to
# (MAPGEN_TEST_TIMES_FILE: one "seconds node-id" line per setup, call or teardown report). pytest prints
# its own tables only at the end of a session, which a hang guard stops; the stage wrapper calls this then.
# The per-file lines have the format of the `test file times` table.
# Usage: stage-times.sh <times-file>
set -u
file=${1:?usage: stage-times.sh <times-file>}
[ -s "$file" ] || exit 0
echo "=== test times of the tests that finished before the stage stopped (setup + call + teardown) ==="
# The node id is the rest of the line after the seconds, so an id with a space stays whole.
awk '{ s = $1; id = $0; sub(/^[^ ]+ /, "", id); t[id] += s } END { for (k in t) printf "%8.2fs %s\n", t[k], k }' \
  "$file" | LC_ALL=C sort -k1,1nr -k2,2
echo "=== test file times of the files that ran before the stage stopped (setup + call + teardown) ==="
awk '{ s = $1; f = $0; sub(/^[^ ]+ /, "", f); sub(/::.*/, "", f); t[f] += s } END {
  for (k in t) printf "%8.2fs %s\n", t[k], k }' "$file" | LC_ALL=C sort -k1,1nr -k2,2
