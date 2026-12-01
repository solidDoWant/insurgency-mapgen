# Build worker

The build worker runs the `BuildMap` and `Baseline` Temporal workflows and their activities. `Baseline` runs only `baseline` and `write_summary`. The code is in `src/mapgen/build/`. Start it with `python -m mapgen.build.worker worker`. The argument `gateway` starts the HTTP gateway instead (see [build-gateway.md](build-gateway.md)). Both read the `TEMPORAL_*` variables that the chart sets. A `TEMPORAL_API_KEY` that starts with `file://` names a file, and the process reads the key from it again every minute.

The worker runs one activity at a time. On SIGTERM, it stops polling and finishes the activity that runs. It answers on port 8081 when it is connected.

## Activities

The activities are in `activities.py`. Only files in `/artifacts/<build id>/` pass from one activity to the next.

- `compile` runs `compile-map` on `<map>.vmf` in the build folder. It writes `<map>.bsp`, `compile.log` and, on a leak, `<map>.lin`. `compile_log.py` reads the result.
- `playtest` cleans this map's files from the server clone (`/game/server`) and copies the BSP in. It starts Xvfb and the x64 server under Wine, and sends `sv_cheats 1` and `nav_generate` over RCON. It renames the saved nav to `<map>.nav`. Then it starts `srcds_linux` and waits for the console to print `Setting breakpad` and then to go quiet (5 s of silence, 45 s at most), and sends the round recipe (`ins_bot_add_t2 N` and `ins_bot_add N` add both teams) one line at a time. Each sent command is written with a timestamp into `console-linux.log`. If bots of both teams (Security and Insurgent) have not joined 60 s later, it re-sends `mp_waitingforplayers_cancel 1` and `mp_restartround 1` (up to twice, and only until `GR_STATE_RND_RUNNING` shows). If a team has no bot 3 minutes after the recipe, the round fails as `bot_round_failed` that names the missing team, with the console tail. All these times are in `RoundTiming` (`playtest.py`), which tests replace with small values. Baselines use the same path. It writes the `L` log lines to `server.log` and every console line to `console-linux.log`. It starts the server with `-condebug` and first renames the x64 server's `console.log` in the clone. It copies the new `console.log` and the `logs/*.log` lines (`server-logs.log`) into the build folder. When the console has no `L` lines, it counts bots from `logs/*.log`.
- `baseline` plays a stock map with its shipped nav. It makes sure that `<map>.bsp` and `<map>.nav` are regular files in the maps folder of the clone, and otherwise fails with `unknown_map`. It does not change the clone. It plays the rounds as `playtest` does and writes only the Linux server files (`server.log`, the console files and `server-logs.log`) to the build folder.
- `write_summary` writes `summary.json`. The workflow adds the `stuck_rate` of each round before it writes the summary.

A map result raises a non-retryable `ApplicationError`. Its type is the status and its first detail is the result. The workflow turns it back into the result. Any other error retries, at most three attempts in total.

`playtest.py` holds the parts that need no game: commands, the recipe, the clone, the nav, bot counts and the artifact names. Its tests use small stand-in scripts for `compile-map` and `srcds_linux` (`tests/build/test_build_activities.py`). Real runs happen only on the cluster.
