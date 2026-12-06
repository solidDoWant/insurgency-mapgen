# The build service chart

For: the operator. You deploy the build service with the Helm chart in `deploy/chart`.

The chart uses the bjw-s `common` library chart, version 5.3.0, from `https://bjw-s-labs.github.io/helm-charts`. `Chart.lock` pins that version. The library is not in git. `scripts/ci/chart-deps.sh` downloads it into `deploy/chart/charts/`. Run that script before you run `helm template` or `helm lint` on the chart yourself.

## What CI does

When a push to `master` changes the chart or the builder image, CI packages the chart. It pushes it to `oci://<harbor>/insurgency-mapgen/charts/insurgency-mapgen`. The version is `0.1.<number of commits on master>`. The package contains the `common` library and sets `image.tag` and `image.digest` to the image of that commit. The chart's files never name the Harbor host. Your HelmRelease gives the host and the image repository.

Follow the range `>=0.1.0 <1.0.0` in the OCIRepository. A merged change then deploys by itself.

## The values

Every key is in `deploy/chart/values.yaml`, and `values.schema.json` rejects other keys. The defaults work on any cluster. For a minimal example, see `deploy/README.md`. You must set `image.repository`. Chart publishing sets the tag and the digest.

| Key | Default | Meaning |
| --- | --- | --- |
| `imagePullSecrets` | none | Names of image pull Secrets for both pods. |
| `podLabels`, `podAnnotations` | none | Added to both pods. Use them, for example, for network policy labels. |
| `config.temporal.address`, `namespace`, `taskQueue` | `localhost:7233`, `default`, `mapgen-build` | The Temporal server and queue. |
| `config.temporal.apiKey.value` | empty | A plain API key, or a `file://` path that the apps read on every call. |
| `config.temporal.apiKey.secretKeyRef` | empty | A Secret (`name`, `key`) that holds the API key. Use it instead of `value`. |
| `config.temporal.tls.enabled` | `false` | Turns on TLS to Temporal. |
| `config.temporal.tls.caCert.secretKeyRef` | empty | A Secret (`name`, `key`) with the CA certificate. Without it, the system roots apply. |
| `config.temporal.keda.apiKey.secretKeyRef` | empty | The Secret that KEDA reads the API key from. |
| `tbot.enabled` | `false` | Adds tbot as a sidecar in both pods. It writes a Teleport JWT to `/var/run/teleport/jwt`. |
| `tbot.configMap`, `tbot.image`, `tbot.tokenAudience` | empty | Required when `tbot.enabled` is `true`. The ConfigMap has the key `tbot.yaml`. The image is pinned by digest. |
| `route.enabled` | `false` | Renders an HTTPRoute to the gateway Service. |
| `route.parentRefs`, `route.hostnames` | none | The Gateways to attach to and the host names. |
| `metrics.podMonitor.enabled` | `false` | Renders a PodMonitor for port 9090 of both pods. |
| `worker.keda.enabled` | `false` | Runs the worker as a KEDA ScaledJob. When `false`, the worker is a Deployment that never exits when idle. |
| `worker.keda.rolloutStrategy` | `gradual` | What KEDA does with running Jobs when the ScaledJob changes. `gradual` leaves them alone, and only new Jobs get the new spec, so a deploy does not kill a build. `default` deletes the running Jobs. |
| `worker.scalingStrategy` | `accurate` | The KEDA ScaledJob scaling strategy (`default`, `custom`, `accurate` or `eager`). A Job runs one activity and never polls again, so a running Job never takes queued work. Temporal's backlog already leaves out tasks in progress. With `accurate`, KEDA starts a new Job for each queued task even while other Jobs are busy. The `default` strategy subtracts running Jobs from the backlog, so queued tasks wait. |
| `worker.replicas` | `1` | The worker count when KEDA is off. |
| `worker.maxReplicas` | `2` | The most worker Jobs for playtest builds that run at the same time when KEDA is on. |
| `worker.baselineMaxReplicas` | `4` | The most baseline Jobs that run at the same time when KEDA is on. A baseline over this number waits in its queue. |
| `worker.engineCheckMaxReplicas` | `1` | The most engine-check Jobs that run at the same time when KEDA is on. Only engine checks use them. |
| `worker.calibrateMaxReplicas` | `1` | The most calibration Jobs that run at the same time when KEDA is on. |
| `worker.calibrateResources` | `cpu: "16"`, `memory: 16Gi` | The size of a calibration pod (see [Calibration pods](#calibration-pods)). The memory request equals the limit. There is no CPU limit. |
| `worker.baselineResources` | unset | The size of a baseline pod, which runs up to three round servers. Same shape as `worker.resources` (`cpu` and `memory`; the memory request equals the limit, no CPU limit). Unset keeps `worker.resources` for baseline pods. The baseline `summary.json` records the peak memory of each round server (`server_peak_rss_mib`) and of the pod (`pod_peak_rss_mib`); set this value from them plus a margin. |
| `volumes.corpus` | empty | A claim with the official-map corpus. The chart mounts it read-only at `/corpus` in the calibration pods and sets `MAPGEN_CORPUS` to it. Empty mounts nothing. |
| `volumes.simCache` | empty | A claim for the simulator maps. The chart mounts it read-write at `/sim-cache` in the calibration pods and sets `MAPGEN_SIM_CACHE` to it and `MAPGEN_JAX_CACHE` to its `jax` folder. Empty mounts nothing, and each job then builds all the maps again. |
| `worker.minReplicas`, `worker.baselineMinReplicas`, `worker.engineCheckMinReplicas`, `worker.calibrateMinReplicas` | `0` | The fewest Jobs KEDA keeps running for the default, baseline, engine-check and calibration groups, even with no backlog. `0` keeps none. A kept worker still exits after its idle time, so set the idle exit too. |
| `worker.idleExitSeconds`, `worker.baselineIdleExitSeconds`, `worker.engineCheckIdleExitSeconds`, `worker.calibrateIdleExitSeconds` | unset | Seconds a worker of that group waits for an activity before it exits, when KEDA is on. Unset leaves the worker's default (300). The chart sets `MAPGEN_WORKER_IDLE_EXIT_AFTER` from it. With KEDA off, the Deployment always gets `0`. |
| `traces.bucket` | empty | The bucket of the human traces. Empty turns the ingest off. When set, every worker pod gets `MAPGEN_TRACE_BUCKET`. See [Trace ingest](trace-ingest.md). |
| `traces.endpoint` | empty | The S3 endpoint URL of the bucket (`MAPGEN_TRACE_ENDPOINT`). |
| `traces.credentialsSecret` | empty | A Secret in the release namespace with the keys `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. The workers read both from it. |
| `traces.prefix`, `traces.ingestMinutes` | unset | Optional: `MAPGEN_TRACE_PREFIX` and `MAPGEN_TRACE_INGEST_MINUTES`. Unset keeps the worker's default. |
| `volumes.serverStorageClass` | empty | The storage class of the per-worker server and Windows client volumes (30 GiB each). Empty uses the cluster default. |

Set `gateway.resources` and `worker.resources` (`cpu`, `memory`) to change the resources of the app containers. The memory request equals the limit, and there is no CPU limit.

The object names are fixed: ServiceAccount `insurgency-mapgen`, controllers `gateway` and `worker`, Service `insurgency-mapgen-gateway` on port 8080, health on port 8081 and metrics on port 9090. Both pods serve Prometheus text on port 9090 at `/metrics`: the Temporal SDK metrics (task slots, schedule-to-start latency, activity failures), and from the gateway also `mapgen_gateway_requests` (by route, method and status), `mapgen_gateway_request_seconds` and `mapgen_gateway_builds_submitted` (by kind).

## What the chart expects in the namespace

- The Secret `mapgen-build-token` (key `token`), and every other Secret and ConfigMap that your values name.
- The volumes `client-windows` and `dedicated-server` (each worker pod clones both into its own volumes; the client clone is mounted read-only) and `build-artifacts` (shared by the gateway and the workers).

When tbot is on, it runs as a native sidecar (an init container that keeps running), so the app starts after the JWT exists. A startup probe on tbot's `/readyz` holds the app back until tbot has written its outputs. It allows five minutes. The pods do not mount the ServiceAccount token of the Kubernetes API.

The gateway mounts no game file. The Steam login stays on its own volume in the cluster. The chart never mounts it.

## Scaling

When `worker.keda.enabled` is `true`, the worker runs as a KEDA ScaledJob, not a Deployment. Every 30 seconds KEDA checks the backlog of four task queues: `mapgen-build` (playtest builds), `mapgen-build-baseline` (baselines) `mapgen-build-engine-check` (engine checks) and `mapgen-build-calibrate` (calibrations). Each queue has its own ScaledJob (`insurgency-mapgen-worker`, `-baseline`, `-engine-check` and `-calibrate`). While a queue has a backlog, its ScaledJob starts one Job per check, up to its own maximum (`worker.maxReplicas`, `worker.baselineMaxReplicas`, `worker.engineCheckMaxReplicas`, `worker.calibrateMaxReplicas`). A crowd of baselines can fill only the baseline group, so builds and engine checks always have a slot. With KEDA off, one Deployment serves every workflow on `mapgen-build`. The cluster's KEDA has no metrics API server, so a ScaledObject could not scale above one pod. A Job does not retry (`backoffLimit: 0`; Temporal retries activities), and Kubernetes deletes it 900 seconds after it ends. A worker takes one activity: it stops polling when the activity starts, finishes it and exits with status 0, so the next activity runs on a Job with the current image. A worker also exits with status 0 when it never gets an activity and none has run for `MAPGEN_WORKER_IDLE_EXIT_AFTER` seconds (default 300; `0` turns it off, and the chart sets `0` when KEDA is off). After SIGTERM, a worker has 6600 seconds to finish its activity. The gateway is always one pod.

When you update from a release that used a Deployment, the deploy removes the worker Deployment and the ScaledObject and creates the ScaledJob.

## Calibration pods

A calibration job runs `mapgen sim calibrate` on the stored baselines. It needs CPU cores and memory, and no game files and no GPU. The calibration ScaledJob has its own pod size (`worker.calibrateResources`). Its pod mounts the artifacts volume, and the corpus claim when `volumes.corpus` is set. It does not clone the server or the client volume. The worker sets JAX to the CPU and sets one thread for each core that the pod gets (the cgroup CPU quota).

Size of the pod: the default of 16 CPU and 16Gi is provisional. It is not yet measured on a full fit.

What was measured, on the agents' VM with a fit on the 26 baselines in `/workspace/ops-logs/1099/engine/` (`mapgen sim calibrate --max-iterations 1`, JAX on the CPU with 4 threads, the process pinned to 4 cores, `nice 19`): after 15 minutes of CPU time the first generation had not ended. The process used about 1 core (98% to 99% CPU, not 400%). Its resident memory grew from about 0.8 GiB to 1.1 GiB in that time. The run was stopped there. So the memory need is probably small, and the fit does not yet use more than one core. The real fit time and peak memory on 16 cores come from the first job on the cluster. The job summary records `fit_seconds`, `peak_rss_mib` and `cores`. After that run, the operator sets `worker.calibrateResources` from `peak_rss_mib` (plus a margin) and from the cores that the fit uses.

### The simulator-map cache and the progress log

Building the simulator maps from the BSPs takes a long time on one core. Without a cache, every calibration job builds all 13 maps and loses them when the pod ends. To keep them, set `volumes.simCache`. You create the claim yourself. Seed it from `/workspace/sim-cache` on the VM before the first job. A cached map is used only while the BSP and the nav file have the same SHA-256 digest as when it was built, so you do not need to clear the claim.

The same claim keeps JAX's compilation cache, in the `jax` folder (`/sim-cache/jax`). Without it, every job compiles the simulator programs again, which takes about 9 minutes before the first fit evaluation on a 4090. A program is reused only when its code, compile options, backend and JAX version are the same, so you do not need to clear the folder; delete it to free space. After the first fit evaluation, the `calibrate:` log shows how many compiles hit the cache and how many missed.

### A report without a fit

To see the simulator with no fitted values, send `POST /calibrations` with `"neutral": true`, for example `{"baselines": {"ministry_coop": {"a": "build-..."}}, "neutral": true}`. The job skips the fit and runs only the report. The parameters are 1.0 for `engagement_correction` and `defender_rate_scale`, and the simulator's own default for the others. You cannot send `neutral` together with `fit_from`: the answer is 400. The `fit` block of `calibration.json` has `search.kind` set to `neutral`, and the job writes no `calibration.fit.json`.

While the job runs, the worker copies the progress lines of `mapgen sim calibrate` (the `calibrate:` lines) to the pod log and to `calibrate.log` in the build folder on the artifacts volume. Read the file to see the phase of a running job.

## Activity timeouts

Every step of a build is a Temporal activity with a time limit. If an activity runs past its limit, or the worker stops reporting that it is alive for 2 minutes, Temporal stops it. It tries again, up to three times in all. Then the build fails with the reason `infrastructure`. You do not need to end a stuck build by hand. The limits are 60 minutes for the compile and `rounds × round minutes + 30` minutes for a playtest.

The service accepts compile-only builds (`rounds: 0`) and a full build that reuses their BSP and nav (`from_build`). Both are in [the build gateway](../dev/build-gateway.md). A reusing build reads the earlier build's folder on the artifacts volume, so it works only while that folder exists (14 days).

## Updates of the gateway

The gateway never answers 401 to a valid token while it starts or stops. Until it has read the token file, every call answers 503 and `/healthz` answers 503. The readiness probe calls `/healthz`, so the new pod gets traffic only after it has its token and can reach Temporal. When a pod stops, a `preStop` wait of 10 seconds lets requests in flight finish. The build client retries 503 with a growing wait; it does not retry 401.

After the next deploy, check that a merge to `master` during an aim check gives no 401 on the log fetches.
