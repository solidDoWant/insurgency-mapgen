# Calibration smoke test

For: the operator. Run this test on the calibration pool before a full calibration run.

A full calibration run takes a long time. A problem such as a memory limit that is too low or a missing cache shows only late in the run. The smoke test runs the real `mapgen sim calibrate` command on one small fixture map, and it takes a few minutes.

## What the test does

1. It copies the fixture map `fixture_checkpoint` under three names. It writes engine telemetry for each map.
2. It runs `mapgen sim calibrate` with two maps to fit and one held-out map. It uses a population multiplier of 1, 1 generation and 2 rounds. It uses a new, empty sim-cache.
3. It runs the command again on the same cache, on two maps, with the smallest fit. This run must read the maps and the walk tables from the cache.
4. It compares the wall time and the peak memory of the whole run with the budgets.

The test uses no game files and no corpus.

## Run it

The fixture map is in `tests/fixtures/fixture_checkpoint/` of the repository. Get it from a checkout of the same commit that built the image. The builder image has no `tests/` folder. Copy that one folder to the pool, and pass its parent folder:

```
mapgen sim smoke --fixtures /path/to/tests/fixtures
```

In a checkout of the repository, run `mapgen sim smoke` without the option. Run it in a new process, because the peak memory is the peak of the process.

## Budgets

The wall-time budget is 240 seconds by default. The peak-memory budget is 2048 MiB by default. Set your own with the options `--wall-seconds` and `--peak-mib`, or with the variables `MAPGEN_SMOKE_WALL_SECONDS` and `MAPGEN_SMOKE_PEAK_MIB`. Set the memory budget to the memory limit of the pod, less the memory that other work in the pod uses.

The test checks the peak resident memory of the process. If JAX reports the peak memory of the device (a GPU does), the test checks that value against the same budget.

## A pass

The command prints one line and exits with 0:

```
smoke passed: 62.3 s of 240 s, peak 1210 MiB of 2048 MiB
```

On a failure, the command exits with 1 and prints one line for each failed check to stderr. A budget failure names the budget, the variable that sets it and the measured value. For example: `wall time budget 240 s (MAPGEN_SMOKE_WALL_SECONDS) exceeded: measured 181.4 s`. If the command exits with 2, it did not find the fixture map. Check the `--fixtures` path.

Send the printed line with your report. A pass on the pool means that a full calibration run can start.

## In CI

The CI stage `sim-pipeline` runs the same test after the whole-pipeline simulator tests, with a wall-time budget of 90 seconds. It is the last stage: it starts when every other stage has ended. It runs on pushes to `master` and on pull requests with the `ci:full` label. See [the CI fast lane](../dev/ci-fast-lane.md).
