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
awk '{ t[$2] += $1 } END { for (k in t) printf "%8.2fs %s\n", t[k], k }' "$file" | LC_ALL=C sort -k1,1nr -k2,2
echo "=== test file times of the files that ran before the stage stopped (setup + call + teardown) ==="
awk '{ f = $2; sub(/::.*/, "", f); t[f] += $1 } END { for (k in t) printf "%8.2fs %s\n", t[k], k }' "$file" | LC_ALL=C sort -k1,1nr -k2,2
