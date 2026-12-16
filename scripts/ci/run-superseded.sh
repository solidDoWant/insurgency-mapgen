#!/bin/sh
# Usage: run-superseded.sh REV
# Exits 0 and prints "superseded by <sha12>" when origin/master has moved past REV: the newer
# push has its own full run, so this one proves nothing. Exits 1 (run as usual) when master did
# not move or the fetch fails. It needs only the git access the run already has. A shallow fetch
# keeps it to a few seconds. Plain POSIX sh.
set -u

rev=$1

sh "$(dirname "$0")/git-fetch-retry.sh" --quiet --depth=1 origin master 2>/dev/null || exit 1
head=$(git rev-parse FETCH_HEAD) || exit 1
[ "$head" != "$(git rev-parse "$rev")" ] || exit 1
echo "superseded by $(echo "$head" | cut -c1-12)"
