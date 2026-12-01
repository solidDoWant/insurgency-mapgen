# Build worker

The build worker runs the `BuildMap` Temporal workflow and its activities. The code is in `src/mapgen/build/`. Start it with `python -m mapgen.build.worker worker`. The argument `gateway` starts the HTTP gateway instead (see [build-gateway.md](build-gateway.md)). Both read the `TEMPORAL_*` variables that the chart sets. A `TEMPORAL_API_KEY` that starts with `file://` names a file, and the process reads the key from it again every minute.

The worker runs one activity at a time. On SIGTERM, it stops polling and finishes the activity that runs. It answers on port 8081 when it is connected.

## Activities

The activities are in `activities.py`. Only files in `/artifacts/<build id>/` pass from one activity to the next.

- `compile` runs `compile-map` on `<map>.vmf` in the build folder. It writes `<map>.bsp`, `compile.log` and, on a leak, `<map>.lin`. `compile_log.py` reads the result.
- `playtest` cleans this map's files from the server clone (`/game/server`) and copies the BSP in. It starts Xvfb and the x64 server under Wine, and sends `sv_cheats 1` and `nav_generate` over RCON. It renames the saved nav to `<map>.nav`. Then it starts `srcds_linux` and sends the round recipe once, after the console prints `Setting breakpad`. It writes the `L` log lines to `server.log`.
- `write_summary` writes `summary.json`.

A map result raises a non-retryable `ApplicationError`. Its type is the status and its first detail is the result. The workflow turns it back into the result. Any other error retries, at most three attempts in total.

`playtest.py` holds the parts that need no game: commands, the recipe, the clone, the nav, bot counts and the artifact names. Its tests use small stand-in scripts for `compile-map` and `srcds_linux` (`tests/build/test_build_activities.py`). Real runs happen only on the cluster.
