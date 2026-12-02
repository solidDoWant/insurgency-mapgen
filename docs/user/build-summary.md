# The build summary

Every build of the build service ends with a file named `summary.json` in the build's folder, `/artifacts/<build id>/`. The build id is the Temporal workflow id, `build-<ULID>`. The file exists for every build, also when the build failed. A failed build keeps the logs it produced before it stopped.

A baseline also ends with `summary.json`. A baseline plays a stock map with its shipped nav, and has no compile step and no `nav_generate` step. Its folder holds only the Linux server files and telemetry files below and `summary.json`.

The build runs two steps. The `compile` step makes the BSP (the compiled map). The `playtest` step starts a fresh game server, runs `nav_generate` and then plays the requested rounds with bots.

## Files

A build folder can hold these files:

- `<map>.bsp`, `<map>.nav` and `<map>.lin`: the compiled map, its nav mesh and the leak line of a failed compile.
- `compile.log`: the output of the compile tools.
- `server-x64.log`: the console of the x64 server that runs `nav_generate`. The build keeps it also when the map does not load.
- `server-x64-output.log` and `xvfb-output.log`: what the x64 server (the Wine process) and Xvfb printed. They show why a server that exits at once wrote no console.
- `server.log`: the log lines (the ones that start with `L `) of round 1 on the Linux server. The rounds run at the same time, each on its own server, so round 2 writes `server-2.log` and round 3 writes `server-3.log`. Every other per-round file below follows the same rule: `console-linux-2.log`, `console-2.log` (the `console.log` copy), `server-logs-2.log` and so on.
- `console-linux.log`: every line that the Linux server printed. During a round, the worker sends `stats` to the console once a minute, so the reply (the server's frame rate) is in this file.
- `console.log`: the same console, as the server wrote it with `-condebug`.
- `telemetry-1.jsonl`, `telemetry-2.jsonl`, `telemetry-3.jsonl`: one file for each round played, with the bot positions that the `mapgen_telemetry` plugin logs every 5 game seconds. One JSON object per line with the keys `area`, `t`, `team`, `uid`, `x`, `y` and `z`, in this key order and sorted by `t`, then `uid`. `x`, `y` and `z` are whole units. `t` is game seconds from the round start. `area` is the nav area under the bot, found in `<map>.nav` (a build's own nav, or the nav that ships with a stock map). It is `null` when no area is under the point or the nav file cannot be read.
- `server-logs.log`: the lines from the server's own `logs` folder. The build reads bots from this file when the console shows no log lines. If both are empty, the build fails with an infrastructure error and not with `bot_round_failed`.
- `summary.json`: this summary.

## Fields

- `schema_version`: the version of this file format. It is `10` now.
- `build_id`: the build id.
- `map_name`: the full map name, for example `mg_first_coop`.
- `kind`: `build` for our map, or `baseline` for a stock map.
- `state`: one of `queued`, `running`, `succeeded` or `failed`. The file holds a final state, `succeeded` or `failed`.
- `failure`: `null` when the build succeeded. Otherwise one of the values in the next section.
- `errors`: the error lines of the failure. The list is empty when the build succeeded. After a compile error or a leak, a line `spec ID: NAME` follows for each spec element at fault: the `mapgen_id` of a leaked entity, or the visgroup of a brush that failed. A fault the VMF cannot place adds no such line.
- `compile_seconds`: the time of the compile step, or `null` if it did not finish.
- `nav_area_count`: the number of nav areas that `nav_generate` made, or `null`.
- `rounds_requested`: the number of rounds that the build asked for.
- `timescale`: the engine time scale that the rounds ran at (1 to 8, default 4). Compare a build only with a baseline that has the same value.
- `rounds`: one entry for each round played, with `minutes`, `wall_minutes`, `timescale`, `frame_time_min_ms`, `frame_time_avg_ms`, `frame_time_max_ms`, `end_reason`, `kills`, `stuck_events`, `stuck_episodes`, `bots`, `security_bots`, `insurgent_bots`, `stuck_rate`, `stuck_episode_rate`, `stages_reached`, `captures`, `telemetry_samples`, `telemetry_skipped`, `waves` and `caches`. The service counts a `killed` or `stuck` line in the round whose start and end time hold the line's timestamp. A line outside every round is in no round, so the rounds can add up to less than the whole game log. The service reads every game-log file the round server wrote. The `bots` value is the sum of the two team counts. The `stuck_rate` is the stuck events per bot per minute: `stuck_events / (bots × minutes)`. It is `null` for a round with no bots or no time. The game logs a `stuck` line many times while one bot tries to reach one spot, so `stuck_events` over-counts. A `stuck_episodes` value counts one episode for each bot: it starts at the bot's first `stuck` line. It ends when the bot is at least 64 units from the episode's first position (seen in a later `stuck` line or a `mapgen_telemetry pos` line), or when the bot dies. A later `stuck` line starts a new episode. The `stuck_episode_rate` is `stuck_episodes / (bots × minutes)`. The puppet leader `mapgen_leader` is in no count. The stuck-rate gate compares episodes only when the build and every baseline have `stuck_episodes`. Otherwise it compares `stuck_events`. To count a stock round's log, run `mapgen stuck-episodes server.log server-2.log server-3.log`. The `minutes` value is game time: `wall_minutes × timescale`. The game log's timestamps are wall-clock time, so the service works out game time this way. The `timescale` is the request's value (1 to 8, default 4). At 1, `wall_minutes` equals `minutes`. The three frame-time values are the server's best, average and worst frame time in milliseconds. They come from the `stats` replies that the server printed during the round. Each reply has a row with the server's frame rate (`FPS`). The first reply of each round is not used, because it can come from the idle server. A reply that does not parse, or has an `FPS` of 0 or less, is not used. The best time is `1000 / the highest FPS`. The average is `1000 / the average FPS`. The worst is `1000 / the lowest FPS`. All three are `null` when the round has no usable reply. The server sends `stats` once a minute, so a short round can have none.
- `stages_reached`: the most objectives that any round completed, or `null` when no round has plugin lines (the stock server does not log captures). A round's own `stages_reached` is the number of objectives completed in that round, from 0 to the number of stages. It counts across the game rounds inside the round: a game round starts at the plugin's `stage_start i=0`, and each stage counts once in each game round. A capture counts on the `captured` line and a cache on its `destroyed` line, also for the last stage. It is `null` for a round with no valid plugin line. `captures` lists `{stage, t}` for each completed objective, in log order: `stage` counts from 0 and `t` is the plugin's game seconds in its game round. `telemetry_samples` is the number of position samples in the round's file. `telemetry_skipped` counts plugin lines that did not parse (a missing or non-numeric value, a value out of range, an unknown event). The service skips them and goes on. `waves` is empty unless the round ran with the director (`--director`). The director respawns dead Security bots in waves. `waves` lists `{stage, waves, respawned}` for each stage that had a wave, sorted by `stage`: the number of waves in that stage and the number of bots they respawned. The counts add up over the game rounds inside the round. A `wave` line that does not parse counts in `telemetry_skipped`. `caches` lists `{stage, t, by}` for each destroyed cache that `captures` counts, in log order. `by` is `charge` when the director's planted charge destroyed the cache: a `mapgen_director cache_charge` line of the same stage came earlier in the same game round. `by` is `damage` for any other cause. A `cache_charge` line that does not parse counts in `telemetry_skipped`.
- `objective_check`: `null` unless the build asked for the objective check (`--objective-check`). Before the timed rounds, the service completes the objective of each stage in order with console commands. Then it reads whether the spawns moved to the next stage. The value has two fields:
  - `stages`: one entry for each stage that the check ran, in play order. Each entry has `stage` (the stage ID), `objective_done` and `spawns_moved`. For a capture stage, `objective_done` is `true` when the server logged the capture. For a cache stage, the service damages the cache with blast damage, and `objective_done` is `true` when the plugin logs the cache as destroyed. `spawns_moved` is `true` when the server turned off this stage's spawn zones and turned on the next stage's zones, for both teams. It is `null` for the last stage and for a stage whose objective was not done. A cache stage also has `attempt` (the attempt that destroyed the cache, or the last attempt when it did not, counting from 1) and `delay_seconds` (seconds after the stage started when that attempt was sent), and `developer_lines`: the console lines that name its cache, each starting with `attempt N: `. These lines show the cache's health before and after each attempt. The service damages the cache every 10 seconds for 90 seconds. The check stops at the first stage that fails.
  - `passed`: `true` only when every stage has `objective_done: true` and every stage before the last has `spawns_moved: true`.
- `push_candidates`: empty except for a push baseline. One entry for each setting that the build tried to make the round start, in the order tried: `cvar`, `value` and `started` (`true` when the round was running after it). The list ends at the first entry with `started: true`.
- `patch_version`: the `PatchVersion` of the game server, or `null`.
- `builder_tag`: the tag of the builder image that the worker ran, for example `sha-0123456789ab`, or `null` when the worker did not know it. Compare it with the tag that `scripts/ci/builder-image-tag.sh` prints for `origin/master`. `scripts/agents/wait-deploy.sh` waits until the service runs that tag.
- `files`: the names of the files that the build left in its folder.

## Failure values

- `unknown_map`: a baseline asked for a map that is not in the server copy with its `.bsp` and `.nav` files.
- `compile_error`: the compile tools reported an error.
- `leak`: the map has a hole to the void.
- `nav_failed`: `nav_generate` did not make a nav mesh.
- `map_load_failed`: two times, the server crashed while it loaded the map, or did not load the map in 5 minutes. The `errors` then hold the last 50 lines of the server console.
- `bot_round_failed`: a round did not run, for example because too few bots joined.
- `infrastructure`: a pod, Wine or the server failed on all three attempts.

## Retries

Only infrastructure failures retry, up to three attempts. A compile error, a leak, a failed `nav_generate` and a round with too few bots are results and do not retry. If the server crashes while it loads the map, or does not load the map in 5 minutes, the build tries once more on a fresh server copy. A second failure is the result `map_load_failed`.
