#!/usr/bin/env bash
# The chart stage: fetches the common library, lints the chart, renders it with the defaults and with
# ci-values.yaml, validates the output against the Kubernetes and KEDA schemas
# and runs the image-reference check on the rendered output.
set -euo pipefail
cd "$(dirname "$0")/../.."

chart=deploy/chart
kube_version=1.37.0
# The datreeio CRDs catalogue, pinned to a commit so the schemas never change under us.
keda_schemas=https://raw.githubusercontent.com/datreeio/CRDs-catalog/b50f3fbc45169a14b6d2d3f767b32fd96ef4a3fa/'{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'

./scripts/ci/chart-deps.sh "$chart"

helm lint --strict "$chart"
helm lint --strict "$chart" -f "$chart/ci-values.yaml"

# The cluster serves the Gateway API at v1; offline, common would fall back to
# v1alpha2 for the HTTPRoute.
api_versions=(--api-versions gateway.networking.k8s.io/v1/HTTPRoute)

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
# The defaults plus only what the release and chart publishing set: the
# builder image (publishing fills in its tag), the tbot image and the audience.
helm template insurgency-mapgen "$chart" "${api_versions[@]}" \
  --set image.repository=ghcr.io/example/builder --set image.tag=sha-0123456789ab \
  --set tbot.image=quay.io/example/tbot@sha256:1111111111111111111111111111111111111111111111111111111111111111 \
  --set tbot.tokenAudience=teleport.example.test >"$out/defaults.yaml"
helm template insurgency-mapgen "$chart" "${api_versions[@]}" -f "$chart/ci-values.yaml" >"$out/ci.yaml"

for rendered in "$out/defaults.yaml" "$out/ci.yaml"; do
  kubeconform -strict -summary -kubernetes-version "$kube_version" \
    -schema-location default -schema-location "$keda_schemas" "$rendered"
done

# The defaults leave the image empty, so only the CI render can name one.
python3 scripts/check-images.py --rendered "$out/ci.yaml"
