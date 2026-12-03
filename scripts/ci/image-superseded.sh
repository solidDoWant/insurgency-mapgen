#!/usr/bin/env bash
# Usage: image-superseded.sh REV PATH...
# Exits 0 and prints "superseded by <sha>" when origin/master has moved past REV and the commit
# at its head differs from REV in one of the PATHs (the image's inputs): the newer push builds
# the image, so this run's build is useless. Exits 1 (build as usual) when master did not move,
# the newer commit leaves the inputs alone, or the fetch fails. A shallow fetch keeps it to
# a few seconds.
set -uo pipefail

# The docker step runs as another user than the clone step: without this git refuses the
# checkout as "dubious ownership", every command fails and the check quietly says "build".
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'

rev=$1
shift

git fetch --quiet --depth=1 origin master 2>/dev/null || exit 1
head=$(git rev-parse FETCH_HEAD) || exit 1
[ "$head" != "$(git rev-parse "$rev")" ] || exit 1
# Exit status 1 means "differs"; anything else (such as an unknown commit) builds as usual.
git diff --quiet "$rev" "$head" -- "$@" 2>/dev/null
[ $? -eq 1 ] || exit 1
echo "superseded by ${head:0:12}"
