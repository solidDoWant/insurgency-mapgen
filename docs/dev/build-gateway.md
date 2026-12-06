# The build gateway

For: people who change the build service or call it. You know HTTP and the `BuildMap` workflow.

The build gateway is the HTTP interface of the build service. The agents' VM has no Temporal identity, so it sends builds through the gateway. The code is in `src/mapgen/build/gateway.py`. It uses aiohttp. `create_app(client, token, artifacts_root)` makes the app from a connected Temporal client, and `serve()` runs it on port 8080.

## Access

Every request needs the header `Authorization: Bearer <token>`. The only exception is `GET /healthz`. The token comes from a file that the chart mounts from the Secret `gateway.tokenSecret`. A request without the correct token gets 401.

`GET /healthz` returns 200 when the gateway can reach Temporal, and 503 when it cannot. The JSON body has `status` and `builder_tag`, the builder image tag of the gateway. `GET /builds/<id>` has `builder_tag` too: the tag of the worker that ran the build. The chart sets both from `image.tag` in the variable `MAPGEN_BUILDER_TAG`.

The gateway starts each kind of workflow on its own Temporal task queue: `mapgen-build` for builds, `mapgen-build-baseline` for baselines and `mapgen-build-engine-check` for engine checks and `mapgen-build-calibrate` for calibrations. Each queue has its own worker group, so a crowd of baselines cannot delay an engine check. `MAPGEN_SINGLE_QUEUE=1` puts every kind on `mapgen-build`; the chart sets it when KEDA is off.

## Start a build

`POST /builds` takes a tar archive as the request body. The archive can be compressed with gzip. The body is at most 50 MB, and a larger body gets 413. The archive holds exactly three regular files at its top level:

- `<map>.vmf`: the map.
- `<map>.txt`: the map script.
- `options.json`: the build options, as in the next list.

`options.json` holds these keys:

- `map_name`: the full map name, for example `mg_first_coop`. It uses lowercase letters, digits and `_` only. This key is required.
- `rounds`: from 0 to 3. The default is 1. With `0` the build is compile-only: it compiles the VMF and generates the nav, plays no rounds and has no objective check, so `objective_check: true` and `from_build` are refused with 400. It makes `<map>.bsp` and `<map>.nav`. The map script and `.ids.json` stay with the caller, who wrote them (`prepare_build` keeps them beside the downloaded files).
- `spec_sha256`: 64 lowercase hex digits. The caller's hash of what the build compiles. `mapgen generate` sends the SHA-256 of the VMF and the map script (`spec_sha256` in `submit.py`). `request.json` records it when it is set.
- `from_build`: the id of an earlier build of the same map. The build then copies that build's BSP and nav instead of compiling and generating the nav again, and goes straight to the objective check and the rounds. It needs `spec_sha256`. The gateway refuses it with 400 when the earlier build is unknown or is a baseline, built another map, has no BSP or no nav, or has a `spec_sha256` that differs from this one; the message names both hashes. `request.json` records it.
- `round_minutes`: from 5 to 30. The default is 15. The worker sends `mp_roundtime` with this value in seconds (`round_minutes × 60`) before the round starts, so the game ends the round on time. The game resets this clock at each capture, so `round_minutes` is the time for each objective, and a round can run longer. The worker's own cutoff is the number of stages in the map script times `round_minutes`, plus 60 s (one stage when there is no script). It only covers a game that never ends the round. For now `end_reason` is `time` only from that cutoff. A round that the game ends on its own clock is logged as a `Round_Win` and gets `round_win`, not `time`, until the game's line for it is known.
- `bots_per_team`: from 1 to 16. The default is 6.
- `objective_check`: `true` or `false`. The default is `false`. It turns on the scripted objective check (see [the build worker](build-worker.md)).
- `director`: `true` or `false`. The default is `false`. If it is `true`, the worker copies the `mapgen_director` plugin from SourceMod's `plugins/disabled` folder into `plugins`, so the round server loads it. With the objective check on, round 1 does not load it at start: the worker sends `sm plugins load disabled/mapgen_director.smx` after the check passes, because the check kicks and adds bots and that crashes the server while the director runs. If it is `false`, the worker removes the plugin from `plugins`, except in a puppet round. In a round with `puppets` above 0 and `director: false`, the worker loads the plugin in charge-only mode. It writes `mapgen_director_charge_only 1` to `cfg/sourcemod/mapgen_director.cfg`, with `director_cache_range` and `director_cache_seconds`. The plugin then makes no leader and sends no waves. It runs only the planted charge, which every Security bot can plant, the puppets too. Without it, nothing destroys a cache in a puppet round. The engine check never loads the plugin. `request.json` records `director` only when it is `true`.
- `director_wave_seconds`: a whole number from 5 to 300. The default is 30. The worker writes it to `cfg/sourcemod/mapgen_director.cfg` as the ConVar `mapgen_director_wave_seconds`: the game seconds between two waves that respawn dead Security bots. `request.json` records it when `director` is `true`.
- `director_cache_range`: a whole number from 50 to 2000. The default is 300. The worker writes it to the same file as the ConVar `mapgen_director_cache_range`: how many units a Security bot can be from the active cache when it plants a charge. `request.json` records it when `director` is `true`.
- `director_cache_seconds`: a whole number from 1 to 120. The default is 10. The worker writes it to the same file as the ConVar `mapgen_director_cache_seconds`: how many game seconds a Security bot must stay near the active cache, with sight of it, before its charge destroys the cache. `request.json` records it when `director` is `true`.
- `director_security_bots`: a whole number from 1 to 8. The default is 6. The most is 8 because the game's coop theater defines one squad role for each Security player, and a bot with no role cannot join the team. The tug2 server notes say the same of its own theater (`server config/main/.../cfg/server.cfg`, the `mp_coop_lobbysize` comment): the cap is structural, not a cvar, so no setting raises it. The service and the CLI refuse a larger value. It sets how many Security bots play a director round: the worker sends `ins_bot_add` with it, while the Insurgent bots stay at `bots_per_team`. Without `director` it has no effect. `request.json` records it when `director` is `true`.
- `puppets`: a whole number from 0 to 32. The default is 0. It sets how many Security puppet players the puppet brain drives (see [the puppet protocol](puppet-protocol.md)). With puppets, no Security bots play, and only the Insurgent bots must join for the round to start. `request.json` records it when it is above 0.
- `puppets_security`: the same as `puppets`. Send one of them. If you send both with different values, the gateway refuses the request.
- `puppets_insurgent`: a whole number from 0 to 32, and less than `bots_per_team`. The default is 0. It sets how many Insurgent puppet players the puppet brain drives. The Insurgent bots fill the other places, so the round has `bots_per_team` minus `puppets_insurgent` Insurgent bots. The puppet cfg sets `mapgen_puppet_insurgent_count` to it. `request.json` records it when it is above 0.
- `puppet_fire`: true or false. The default is true. With false, every command the puppet brain sends has `fire` off. The puppets still walk to each stage's objective. `request.json` records it when it is false.
- `puppet_hold`: true or false. The default is false. With true, every command the puppet brain sends is "stop, no aim, no fire": the puppets stay where they spawn, in the attackers' spawn, and never fire. It measures what the defenders do with no attacker in sight (see `mapgen spawn-stay`). `request.json` records it when it is true. The CLI flag is `--puppet-hold`.
- `puppet_rack`: true or false. The default is true. With true, each puppet racks its firearms after a spawn or a resupply before it moves out: it draws each firearm in turn and waits until it can fire (see [the rack line](puppet-protocol.md#rack-line)). With false, the puppets move out at once, so calibration can compare rounds with and without the rack. The puppet cfg sets `mapgen_puppet_rack` to it. `request.json` records it when it is false. The CLI flag is `--no-puppet-rack`.
- `puppet_intents`: true or false. The default is false. With true, the puppet brain plays the attackers with the layered skills (`mapgen.sim.layered`) and sends their level-0 intents. The `mapgen_puppet` plugin then runs each intent in every tick (see [the puppet protocol](puppet-protocol.md#intents)). `request.json` records it when it is true. The CLI flag is `--puppet-intents`.
- `puppet_strategy`: an object with one number for each parameter of an attackers' genome of `mapgen sim evolve`, inside its bounds. The default is none. The brain then plays the attackers with the layered skills and these parameters, and the option implies `puppet_intents`. The service refuses a genome with a missing, extra or out-of-bounds parameter. `request.json` records it. The CLI flag is `--puppet-strategy FILE`; see [engine confirmation](sim-confirm.md).
- `timescale`: from 1 to 16. The default is 4. It speeds up the bot rounds with the server's `host_timescale` (see [the build worker](build-worker.md)).
- `tickrate`: from 16 to 66. It is optional. If it is not set, the round server gets no `-tickrate` flag and runs at its own rate. If it is set, the server starts with `-tickrate <n>`. `request.json` records it only when it is set.

The gateway refuses any other archive with 400 and stores nothing. For example, it refuses links, folders, paths, extra files, unknown keys and files that are larger than 50 MB together.

If the archive is good, the gateway makes the build id `build-<ULID>`. A ULID is an id that starts with the time it was made. The gateway writes the files to `/artifacts/<build id>/`, starts the `BuildMap` workflow with the build id as its workflow id, and returns 202:

```json
{"build_id": "build-01M8QH25AYPCQ46S894VSE64K7", "schema_version": 1, "state": "queued"}
```

## Start a baseline

A baseline plays a stock map with the nav file that ships with the game. Scenario checks compare the stuck rate of our maps with it. A baseline has no compile step and no `nav_generate` step.

`POST /baselines` takes a JSON object as the request body. It uses the same token and the same 50 MB limit as `POST /builds`. The object holds these keys:

- `map`: the name of a stock map in the server copy, for example `ministry_coop`. It uses lowercase letters, digits and `_` only, and it cannot start with `mg_`. This key is required.
- `rounds`, `round_minutes`, `bots_per_team`, `timescale`, `tickrate`, `director`, `director_wave_seconds`, `director_cache_range`, `director_cache_seconds`, `director_security_bots`, `puppets`, `puppets_security`, `puppets_insurgent`, `puppet_fire`, `puppet_hold`, `puppet_rack`, `puppet_intents` and `puppet_strategy`: the same values and limits as in `options.json`.
- `mode`: `checkpoint` (the default) or `push`. `push` starts the stock map in its PvP Push mode, for example `{"map": "ministry", "mode": "push", "rounds": 1}` (send the non-coop name, because the server starts `<map> push`). Push is for stock maps only, so a generated map (`mg_` name) is refused with 400. The recipe is in [build-worker.md](build-worker.md).

The gateway refuses any other body with 400 and stores nothing. If the body is good, the gateway makes a build id, writes `request.json` with `"kind": "baseline"` to the build's folder and starts the `Baseline` workflow. It returns 202 with the same JSON as `POST /builds`. You read the baseline with `GET /builds/<build id>`.

The gateway cannot see the server copy. The worker makes sure that `<map>.bsp` and `<map>.nav` are regular files in the maps folder of the server copy. If they are not, the baseline fails with `unknown_map`.

## Start an engine check

An engine check plays the measurement map `fixture_measure` with the measurement puppet. [The engine check](engine-check.md) describes the runs and the results.

`POST /engine-checks` takes a tar, the same as `POST /builds`, with the same token and the same limits. The tar holds these files:

- `fixture_measure.vmf` and `fixture_measure.txt`: the files in `tests/fixtures/src/`.
- `options.json`: `{"map_name": "fixture_measure", "weapons": {...}}`. `weapons` is the `weapons` table of `tests/fixtures/engine_golden.json`: 1 to 8 weapon classnames, each with its weapon class.
- Optionally, the source of the puppet plugin, at most 24 files under `plugin/`: `plugin/NAME.sp`, `plugin/NAME.inc` and `plugin/NAME.games.txt`. `NAME` has only letters, digits and `_`. The files must include `plugin/mapgen_puppet.sp`. The check then compiles this source and runs it in place of the plugin in the builder image ([the engine check](engine-check.md#test-the-plugin-of-your-branch)).

The gateway refuses these uploads with 400 and stores nothing: another map name, a weapon table that the check cannot plan, any other key, any other file, a compiled plugin or extension (`.smx`, `.so`), and a plugin file that holds a zero byte. If the upload is good, the gateway writes `request.json` with `"kind": "engine_check"` (and `plugin_sha256` when the tar has plugin source), starts the `EngineCheck` workflow and returns 202 with the same JSON as `POST /builds`.

## Start a calibration

`POST /calibrations` takes a JSON object, with the same token and limit as `POST /baselines`. It runs `mapgen sim calibrate` on baselines that finished earlier and stores the report as `calibration.json` with the build's other results. The object holds these keys:

- `baselines` (required): an object from a stock map name to an object from a run name to the id of a baseline build. The service links each build folder as `<map>/<run>` in the engine folder that `calibrate` reads. Every id must be a baseline build that the service knows, or the answer is 400.
- `fit_from` (optional): the id of an earlier calibration build that has a `calibration.fit.json`. The fit is skipped and only the report runs, from that file's fitted parameters. The answer is 400 when the id is not a calibration build, or the build has no fit file. The service reads the file only inside that build's folder.
- `neutral` (optional, `true` or `false`): skip the fit and run only the report with the neutral parameters (`mapgen sim calibrate --neutral`). The answer is 400 when `fit_from` is set too.
- `options`: whole numbers for these flags of `mapgen sim calibrate`: `seed`, `split_seed`, `held_out`, `rounds`, `fit_rounds`, `max_iterations`, `population` and `fit_maps_at_once` (the maps the fit scores at once; at least 1). Any other name, or a `fit_maps_at_once` below 1, gets 400.

The answer is 202 with the build id. The summary has `kind` `calibrate` and the fit time (`fit_seconds`), the peak memory of the fit (`peak_rss_mib`) and the core count (`cores`). The fit is saved as `calibration.fit.json` when it ends, before the report starts, so a build whose report fails (for example from lack of memory) still lists it in its files. A fit that fails ends the build with the failure `calibrate_failed` and the last lines of the output in `errors`. The job runs on the calibration worker group ([the chart](../admin/build-service-chart.md#calibration-pods)).

## Read a build

`GET /builds/<build id>` returns the state of the build as JSON:

- `schema_version`: the version of this response format. It is `1` now.
- `build_id`: the build id.
- `state`: `queued` before the first step starts, then `running`, then `succeeded` or `failed`.
- `failure`: `null`, or the failure value of a failed build. The values are in [the build summary](../user/build-summary.md). If the workflow itself stopped, for example because somebody terminated it, the value is `infrastructure`.
- `files`: the files that the build produced and that you can download.
- `summary`: the contents of `summary.json` when the build finished, or `null`.

A failed build is still readable. It gives its failure and the files it produced before it stopped.

When Temporal no longer knows a build, the gateway reads the build's `summary.json` from its folder. If the build is unknown, the gateway returns 404.

## Cancel a queued build

`POST /builds/<build id>/cancel` (empty body, same token) stops a build that no worker has started. It returns 200. The build then reads as `failed` with the failure `infrastructure`. A build that is already running or finished is left alone: the answer is 409. An unknown build gets 404. The engine-check stage uses this when its build stays queued, so it does not hold a place in the queue.

## Download a file

`GET /builds/<build id>/<file>` returns one file. The gateway serves only these names, and only as regular files directly in the build's folder: `<map>.bsp`, `<map>.nav`, `<map>.lin`, `compile.log`, `server.log`, `console-linux.log`, `console.log`, `server-logs.log` (and the same four with `-2` and `-3` before `.log`), `telemetry-1.jsonl` to `telemetry-3.jsonl` and `summary.json`. For a baseline, it serves only those four server files and `summary.json`, because the map and its nav are game files. For an engine check, it serves `compile.log`, `plugin-compile.log`, `measure.json`, `aim.json`, `summary.json`, and for each run (`measure-1`, `measure-2`, `aim` and `fire-control`) `engine-<run>.log` and `engine-<run>-console.txt`. Any other name, a link or a path gets 404.

## Retention

At start and then every hour, the gateway deletes the build folders that are older than 14 days. It reads the age from the time in the build id's ULID.
