# The build service chart

The chart in `deploy/chart` deploys the gateway and the workers on any Kubernetes cluster. The [chart page](../docs/admin/build-service-chart.md) lists every key.

## A minimal release

This values file deploys the gateway and one worker against a Temporal server in the same namespace. You need an image, a Secret `mapgen-build-token` with the key `token`, and the three volume claims `client-windows`, `dedicated-server` and `build-artifacts`.

```yaml
image:
  repository: registry.example.com/insurgency-mapgen/builder
  tag: sha-0123456789ab
config:
  temporal:
    address: temporal-frontend:7233
    namespace: default
```

Install it with `helm install insurgency-mapgen deploy/chart -f values.yaml`. Run `scripts/ci/chart-deps.sh` first to fetch the `common` library.
