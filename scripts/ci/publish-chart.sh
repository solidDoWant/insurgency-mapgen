#!/usr/bin/env bash
# Packages deploy/chart for the commit being built and pushes it to Harbor.
#
# Inputs (environment): CHART_REGISTRY (the Harbor host, supplied by the CI run,
# never written in the chart), IMAGE_REPOSITORY (the builder image without a
# tag), IMAGE_TAG and IMAGE_DIGEST (that build's). The chart version is
# 0.1.<commits on master>. The caller has run `helm registry login`.
set -euo pipefail
cd "$(dirname "$0")/../.."

: "${CHART_REGISTRY:?}" "${IMAGE_REPOSITORY:?}" "${IMAGE_TAG:?}" "${IMAGE_DIGEST:?}"

# The commit count needs the full history; a shallow clone would count 1.
if [ "$(git rev-parse --is-shallow-repository)" = true ]; then
  ./scripts/ci/git-fetch-retry.sh --quiet --unshallow origin
fi
version="0.1.$(git rev-list --count HEAD)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -r deploy/chart "$work/insurgency-mapgen"
values="$work/insurgency-mapgen/values.yaml"

# Each placeholder is a line of the image block in values.yaml; replace exactly one.
set_value() {
  local key=$1 value=$2
  [ "$(grep -c "^  $key: \"\"\$" "$values")" = 1 ] || { echo "values.yaml has no single empty image $key" >&2; exit 1; }
  sed -i "s|^  $key: \"\"\$|  $key: \"$value\"|" "$values"
}
set_value repository "$IMAGE_REPOSITORY"
set_value tag "$IMAGE_TAG"
set_value digest "$IMAGE_DIGEST"

# The common library, at the version Chart.lock pins, goes into the package.
./scripts/ci/chart-deps.sh "$work/insurgency-mapgen"
helm package "$work/insurgency-mapgen" --version "$version" --app-version "$IMAGE_TAG" --destination "$work"
helm push "$work/insurgency-mapgen-$version.tgz" "oci://$CHART_REGISTRY/insurgency-mapgen/charts"
echo "chart: oci://$CHART_REGISTRY/insurgency-mapgen/charts/insurgency-mapgen:$version"
