#!/usr/bin/env bash
# Prints the tag (sha-<12 hex>) of the builder image that exists for REV (default HEAD): the image run
# builds it for the newest commit at or before REV that changed one of the builder's
# inputs. The list must match the path filter of .tekton/images/builder-push.yaml
# (a unit test compares them).
set -euo pipefail
cd "$(dirname "$0")/.."/..

INPUTS=(
  images/builder
  images/image.mk
  .tekton/images/builder-*.yaml
  .tekton/images/generate.py
  .dockerignore
  src
  packages
  pyproject.toml
  uv.lock
  images/compile/bin
)

# A shallow clone has no history to search.
if [ "$(git rev-parse --is-shallow-repository)" = true ]; then
  ./scripts/ci/git-fetch-retry.sh --quiet --unshallow origin
fi
rev=${1:-HEAD}
commit=$(git log -1 --format=%H "$rev" -- "${INPUTS[@]}")
[ -n "$commit" ] || { echo "no commit changed the builder image's inputs" >&2; exit 1; }
echo "sha-${commit:0:12}"
