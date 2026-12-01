# The build service chart

For: the operator. You deploy the build service with the Helm chart in `deploy/chart`.

The chart uses the bjw-s `common` library chart, version 5.0.0, from `https://bjw-s-labs.github.io/helm-charts`. `Chart.lock` pins that version. The library is not in git. `scripts/ci/chart-deps.sh` downloads it into `deploy/chart/charts/`. Run that script before you run `helm template` or `helm lint` on the chart yourself.

## What CI does

When a push to `master` changes the chart or the builder image, CI packages the chart. It pushes it to `oci://<harbor>/insurgency-mapgen/charts/insurgency-mapgen`. The version is `0.1.<number of commits on master>`. The package contains the `common` library and sets `image.tag` and `image.digest` to the image of that commit. The chart's files never name the Harbor host. Your HelmRelease gives the host and the image repository.

Follow the range `>=0.1.0 <1.0.0` in the OCIRepository. A merged change then deploys by itself.

## What the HelmRelease must set

Every key is in `deploy/chart/values.yaml`, and `values.schema.json` rejects other keys. Set these:

| Key | Value |
| --- | --- |
| `image.repository` | The builder image in Harbor, without a tag. |
| `tbot.image` | The tbot image, pinned by digest. The chart does not choose a Teleport version. |
| `tbot.tokenAudience` | The audience of the ServiceAccount token tbot joins with: `teleport.` and the cluster domain. It has no default. |
| `route.gateway.hostnames` | The host names of the gateway's HTTPRoute. |

The HTTPRoute attaches to the Gateway `internal-gateway` in the namespace `networking`. To attach it to a different Gateway, set `route.gateway.parentRefs`. The `route` key takes the `common` library's route values. They replace the values that the chart sets.

The other keys have the defaults that match the fixed names: release `insurgency-mapgen`, ServiceAccount `insurgency-mapgen`, controllers `gateway` and `worker`, Service `insurgency-mapgen-gateway` on port 8080, health on port 8081 and metrics on port 9090.

## What the chart expects in the namespace

- Secrets `harbor-pull`, `root-ca-pub-cert` (key `ca.pem`), `insurgency-mapgen-temporal-keda-auth` (key `jwt_svid`) and `mapgen-build-token` (key `token`).
- The ConfigMap `insurgency-mapgen-tbot-config` (key `tbot.yaml`). tbot writes the JWT to `/var/run/teleport/jwt`.
- The volumes `client-windows` (the workers mount it read-only), `dedicated-server` (each worker pod clones it into its own volume of class `ssd-replicated-3x`, 30 GiB) and `build-artifacts` (shared by the gateway and the workers).

tbot runs as a native sidecar (an init container that keeps running), so the app starts after the JWT exists. Both pods carry the labels `endpoints.netpols.home.arpa/temporal-frontend-client` and `endpoints.netpols.home.arpa/teleport-bot-client`, which the cluster's network policies use. Set `gateway.resources` and `worker.resources` (`cpu`, `memory`) to change the app containers' resources. The memory request equals the limit, and there is no CPU limit.

A PodMonitor named `insurgency-mapgen` collects the metrics from port 9090 of the gateway pod and the worker pods. The pods do not mount the ServiceAccount token of the Kubernetes API. tbot uses its own projected token.

The gateway mounts no game file. The Steam login stays on its own volume in the cluster. The chart never mounts it.

## Scaling

KEDA scales the workers from 0 to 2 on the backlog of the task queue `mapgen-build`, with a cooldown of 900 seconds. A worker has 6600 seconds to finish its job after SIGTERM. The gateway is always one pod.
