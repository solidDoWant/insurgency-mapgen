#!/usr/bin/env bash
# The chart stage: lints the chart, renders it with the defaults and with
# ci-values.yaml, validates the output against the Kubernetes and KEDA schemas
# and runs the image-reference check on the rendered output.
set -euo pipefail
cd "$(dirname "$0")/../.."

chart=deploy/chart
kube_version=1.37.0
# The datreeio CRDs catalogue, pinned to a commit so the schemas never change under us.
keda_schemas=https://raw.githubusercontent.com/datreeio/CRDs-catalog/b50f3fbc45169a14b6d2d3f767b32fd96ef4a3fa/'{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'

helm lint --strict "$chart"
helm lint --strict "$chart" -f "$chart/ci-values.yaml"

out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
# The audience has no default, so the defaults render sets only that.
helm template insurgency-mapgen "$chart" --set tbot.tokenAudience=teleport.example.test >"$out/defaults.yaml"
helm template insurgency-mapgen "$chart" -f "$chart/ci-values.yaml" >"$out/ci.yaml"

for rendered in "$out/defaults.yaml" "$out/ci.yaml"; do
  kubeconform -strict -summary -kubernetes-version "$kube_version" \
    -schema-location default -schema-location "$keda_schemas" "$rendered"
done

# The defaults leave the image empty, so only the CI render can name one.
python3 scripts/check-images.py --rendered "$out/ci.yaml"
