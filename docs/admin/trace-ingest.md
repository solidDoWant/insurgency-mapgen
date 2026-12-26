# Trace ingest

For: the operator.

The build workers check the human traces that the tug2 server plugin uploads to a bucket. For each round, a worker writes a Parquet copy next to the JSON. The key layout is in [the trace format](../dev/human-trace.md#ingest-from-the-bucket).

## What the workers need

Set these environment variables on the worker pods in the `insurgency-mapgen` namespace:

- `MAPGEN_TRACE_BUCKET`: the bucket name. The ingest stays off while it is empty.
- `MAPGEN_TRACE_ENDPOINT`: the S3 endpoint URL of the bucket.
- `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`: read from a Secret in the `insurgency-mapgen` namespace. The key needs list, read and write access to the bucket. It does not need delete access.
- `MAPGEN_TRACE_PREFIX`: optional. The default is `v2/`.
- `MAPGEN_TRACE_INGEST_MINUTES`: optional. The default is 5.

## The schedule

When a worker starts with `MAPGEN_TRACE_BUCKET` set, it creates the Temporal schedule `trace-ingest` if it does not exist. The schedule runs the `IngestTraces` workflow every 5 minutes and skips a run if the last one is still running. The workflow runs on the normal task queue. Change the interval in Temporal. A worker never changes an existing schedule.

A pass converts one round at a time, smallest first. The worker sends a heartbeat every 15 seconds, also while a round converts. If a worker pod dies, the pass fails after 2 minutes without a heartbeat and the next run starts. A pass whose activity ended stops before its next round.

The worker reads the JSON of a round as a stream, so a large round does not need more memory than a small one. A round of 500 MB of JSON needs less than 512 MB of memory and some minutes.

Before a round converts, the worker writes `inprogress/<round>.json` with the number of starts. A round that was started twice and never finished killed its worker twice (for example the kernel killed it for memory). The next pass writes it to `rejected/` with the reason `worker died converting it` and goes on. The next builder release tries such a round again, because the cause can be the reader and not the round. The markers in `inprogress/` and `rejected/` name the `reader` (the builder image tag) that wrote them, and starts by an older reader do not count. The ingest has no delete rights, so the markers stay in the bucket (a few bytes each); a finished or rejected round's marker holds a count of zero. A round that runs out of memory or fails in an unexpected way is also written to `rejected/` with the error.

## Metrics and status

The gateway reports the gauges `mapgen_trace_ingested`, `mapgen_trace_pending` and `mapgen_trace_rejected`. It reads them every minute from the result of the newest completed pass. A worker cannot report them, because it exits after its pass.

The gauge `mapgen_trace_last_pass_timestamp_seconds` is the time when that pass ended. The counts stay when passes stop or fail, so use this gauge to find old counts. While Temporal holds no completed pass, the gauges are absent.

To read the counts by hand, run `mapgen trace ingest-status` with the same variables.

A rejected round is a real error: read `rejected/<round>.json` in the bucket. A pending round waits for the next builder release. The service never deletes anything.

A round with the reason `worker died converting it` counts as pending after a new builder release, until the next pass tries it again. You do not have to do anything for it. To try a round with another reason again after a reader fix ships, delete its `rejected/<round>.json` object with your own S3 rights (the ingest has none). The next pass reads the round again. Do this once, after the new builder is deployed.
