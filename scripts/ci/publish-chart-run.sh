#!/usr/bin/env bash
# Publishes the chart from a CI run, with the newest builder image that exists for HEAD.
# Runs inside the shared docker task; the caller has installed bash, git and helm.
# Usage: publish-chart-run.sh REGISTRY CA_FILE (REGISTRY is the Harbor host and project).
#
# It never waits for the image: a run that rebuilds the image calls this after its build,
# and a run that does not rebuild it finds the image from an earlier commit.
set -euo pipefail
cd "$(dirname "$0")/../.."

IMAGE_REPOSITORY="$1/builder"
export IMAGE_REPOSITORY
CHART_REGISTRY="${IMAGE_REPOSITORY%%/*}"
export CHART_REGISTRY
# Trust registrygate's CA, which signs the certificate clients see for Harbor;
# verification stays on.
# shellcheck source=scripts/ci/harbor-trust.sh
. ./scripts/ci/harbor-trust.sh "$CHART_REGISTRY" "$2"
IMAGE_TAG=$(./scripts/ci/builder-image-tag.sh)
export IMAGE_TAG
IMAGE_DIGEST=$(docker buildx imagetools inspect "$IMAGE_REPOSITORY:$IMAGE_TAG" --format '{{.Manifest.Digest}}')
[ -n "$IMAGE_DIGEST" ] || { echo "ERROR: $IMAGE_REPOSITORY:$IMAGE_TAG does not exist" >&2; exit 1; }
export IMAGE_DIGEST
./scripts/ci/publish-chart.sh
