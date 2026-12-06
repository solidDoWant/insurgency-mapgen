#!/usr/bin/env bash
# The pull request run of a test stage. A pull request gets the fast lane: the `unit` stage runs only
# the unit tests that import a changed file (tests/ci/select_tests.py), and the stages that exist only for
# size (sim, sim-2, sim-3, sim-4, sim-slow, sim-slow-2, sim-pipeline, solve, scripts) are skipped. The label `ci:full` (in TEST_GUARD_PR_LABELS, the
# variable test-guard reads, or else the GitHub API) gives the full stage. If the labels are unknown the full stage runs.
#
# Usage: scripts/ci/fast-lane.sh STAGE FULL-COMMAND [ARGS...]
set -u

stage=$1
shift

# The labels come from TEST_GUARD_PR_LABELS when the pipeline sets it (set and empty means a pull
# request without labels). The stage containers don't get it, so ask the GitHub API (public,
# read-only) for the open pull request of this commit. When neither works, the labels are unknown.
# The `ci` task of the shared Pipeline sets CI_PR_LABELS the same way; it is the second choice.
if [ "${TEST_GUARD_PR_LABELS+set}" != set ] && [ "${CI_PR_LABELS+set}" = set ]; then
  TEST_GUARD_PR_LABELS=$CI_PR_LABELS
fi
labels=${TEST_GUARD_PR_LABELS-}
if [ "${TEST_GUARD_PR_LABELS+set}" != set ]; then
  repo=${GITHUB_REPOSITORY:-solidDoWant/insurgency-mapgen}
  auth=()
  [ -z "${GITHUB_TOKEN:-}" ] || auth=(-H "Authorization: Bearer $GITHUB_TOKEN")
  # The checkout may be a merge commit that GitHub does not know (the API answers 422 for it), so
  # ask for HEAD and then for each of its parents: one of them is the pull request's head commit.
  labels=
  found=
  for rev in HEAD HEAD^2 HEAD^1; do
    sha=$(git rev-parse --verify --quiet "$rev^{commit}" 2>/dev/null) || continue
    if labels=$(curl -fsS --max-time 20 "${auth[@]}" -H "Accept: application/vnd.github+json" \
      "https://api.github.com/repos/$repo/commits/$sha/pulls" |
      jq -er 'map(select(.state == "open")) | if length == 0 then error("no open pull request") else [.[].labels[].name] | join(",") end'); then
      found=$sha
      break
    fi
    echo "fast-lane: the GitHub API has no open pull request for $rev ($sha)" >&2
  done
  if [ -n "$found" ]; then
    echo "fast-lane: labels of the pull request from the GitHub API (commit $found): ${labels:-none}"
  else
    echo "fast-lane: the pull request's labels are unknown; running the full $stage stage" >&2
    exec "$@"
  fi
fi
case ",${labels// /}," in
  *,ci:full,*)
    echo "fast-lane: the pull request has the ci:full label; running the full $stage stage"
    exec "$@"
    ;;
esac

if [ "$stage" != unit ]; then
  echo "fast-lane: $stage runs on master and on a pull request with the ci:full label; skipped"
  exit 0
fi

# The skipped stages leave their CPUs idle, so unit gets more workers than the six that fit beside
# them on master. This only applies here: master, ci:full and unknown labels keep the stage's count.
export PYTEST_WORKERS=${FAST_LANE_UNIT_WORKERS:-12}

selected=$(python3 -m tests.ci.select_tests origin/master) || exit 1
if [ "$selected" = all ]; then
  echo "fast-lane: the change can alter any test; running the full unit stage"
  exec "$@"
fi
echo "fast-lane: unit runs only the tests that reach the changed files:"
echo "$selected"
exec make test-selected-py TESTS="${selected//$'\n'/ }"
