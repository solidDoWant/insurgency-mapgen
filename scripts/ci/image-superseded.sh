#!/bin/sh
# Usage: image-superseded.sh REV PATH...
# Exits 0 and prints "superseded by <sha>" when origin/master has moved past REV and the commit
# at its head differs from REV in one of the PATHs (the image's inputs): the newer push builds
# the image, so this run's build is useless. Exits 1 (build as usual) when master did not move,
# the newer commit leaves the inputs alone, or the fetch fails. A shallow fetch keeps it to
# a few seconds. Plain POSIX sh: the docker step images have no bash.
set -u


rev=$1
shift

sh "$(dirname "$0")/git-fetch-retry.sh" --quiet --depth=1 origin master 2>/dev/null || exit 1
head=$(git rev-parse FETCH_HEAD) || exit 1
[ "$head" != "$(git rev-parse "$rev")" ] || exit 1
# Exit status 1 means "differs"; anything else (such as an unknown commit) builds as usual.
git diff --quiet "$rev" "$head" -- "$@" 2>/dev/null
[ $? -eq 1 ] || exit 1
echo "superseded by $(echo "$head" | cut -c1-12)"
