#!/usr/bin/env bash
# Fetches the chart's dependencies (the bjw-s common library) into
# <chart>/charts/ at the versions Chart.lock pins.
#
# `helm dependency build` only fetches from a registered repository, so this
# registers it in a throwaway Helm configuration and leaves the caller's alone.
# Usage: chart-deps.sh [chart directory, default deploy/chart]
set -euo pipefail
chart=${1:-"$(dirname "$0")/../../deploy/chart"}

helm_home=$(mktemp -d)
trap 'rm -rf "$helm_home"' EXIT
export HELM_REPOSITORY_CONFIG="$helm_home/repositories.yaml"
export HELM_REPOSITORY_CACHE="$helm_home/cache"

helm repo add bjw-s https://bjw-s-labs.github.io/helm-charts >/dev/null
helm dependency build "$chart"
