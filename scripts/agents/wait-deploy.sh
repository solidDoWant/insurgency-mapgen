#!/usr/bin/env bash
# Waits up to SECONDS (default 230) until the deployed build service runs the
# builder image that exists for origin/master (what scripts/ci/builder-image-tag.sh
# prints for it), then exits. Exit status: 0 = the deployed tag matches, 3 = the
# deployed tag is older or unknown (call again), 2 = usage or setup error. Run it
# before a build that tests a merged builder change: the chart is published and
# the new pods start some minutes after the merge.
#
# The service URL is MAPGEN_BUILD_URL. WAIT_DEPLOY_EXPECTED_TAG replaces the tag
# worked out from origin/master; WAIT_DEPLOY_INTERVAL (default 15) is the poll gap.
#
#   ./scripts/agents/wait-deploy.sh
set -uo pipefail

if [ $# -gt 1 ]; then
  echo "usage: $0 [SECONDS]" >&2
  exit 2
fi
limit=${1:-230} interval=${WAIT_DEPLOY_INTERVAL:-15}
url=${MAPGEN_BUILD_URL:-}
[ -n "$url" ] || { echo "wait-deploy: set MAPGEN_BUILD_URL" >&2; exit 2; }
deadline=$(( $(date +%s) + limit ))

expected=${WAIT_DEPLOY_EXPECTED_TAG:-}
if [ -z "$expected" ]; then
  root=$(cd "$(dirname "$0")/../.." && pwd)
  git -C "$root" fetch --quiet origin master || { echo "wait-deploy: cannot fetch origin/master" >&2; exit 2; }
  expected=$("$root/scripts/ci/builder-image-tag.sh" origin/master) || exit 2
fi

while :; do
  left=$(( deadline - $(date +%s) ))
  cap=$(( left < 1 ? 1 : (left > 10 ? 10 : left) ))
  deployed=$(curl -fsS --max-time "$cap" "${url%/}/healthz" 2>/dev/null | jq -r '.builder_tag // empty' 2>/dev/null || true)
  if [ "$deployed" = "$expected" ]; then
    echo "wait-deploy: the service runs $expected"
    exit 0
  fi
  echo "wait-deploy: deployed ${deployed:-unknown}, want $expected (older: the chart is not deployed yet)"
  left=$(( deadline - $(date +%s) ))
  [ "$left" -gt 0 ] || exit 3
  sleep $(( left < interval ? left : interval ))
done
