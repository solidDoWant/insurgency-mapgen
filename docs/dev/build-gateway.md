# The build gateway

For: people who change the build service or call it. You know HTTP and the `BuildMap` workflow.

The build gateway is the HTTP interface of the build service. The agents' VM has no Temporal identity, so it sends builds through the gateway. The code is in `src/mapgen/build/gateway.py`. It uses aiohttp. `create_app(client, token, artifacts_root)` makes the app from a connected Temporal client, and `serve()` runs it on port 8080.

## Access

Every request needs the header `Authorization: Bearer <token>`. The only exception is `GET /healthz`. The token comes from a file that the chart mounts from the Secret `gateway.tokenSecret`. A request without the correct token gets 401.

`GET /healthz` returns 200 when the gateway can reach Temporal, and 503 when it cannot. The JSON body has `status` and `builder_tag`, the builder image tag of the gateway. `GET /builds/<id>` has `builder_tag` too: the tag of the worker that ran the build. The chart sets both from `image.tag` in the variable `MAPGEN_BUILDER_TAG`.

The gateway starts each kind of workflow on its own Temporal task queue: `mapgen-build` for builds, `mapgen-build-baseline` for baselines and `mapgen-build-engine-check` for engine checks. Each queue has its own worker group, so a crowd of baselines cannot delay an engine check. `MAPGEN_SINGLE_QUEUE=1` puts every kind on `mapgen-build`; the chart sets it when KEDA is off.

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
- `insurgent_bots`: from 1 to 16. The default is `bots_per_team`. It is the size of the Insurgent team, with its puppets. `request.json` records a value that the request sends.
- `objective_check`: `true` or `false`. The default is `false`. It turns on the scripted objective check (see [the build worker](build-worker.md)).
- `director`: `true` or `false`. The default is `false`. If it is `true`, the worker copies the `mapgen_director` plugin from SourceMod's `plugins/disabled` folder into `plugins`, so the round server loads it. With the objective check on, round 1 does not load it at start: the worker sends `sm plugins load disabled/mapgen_director.smx` after the check passes, because the check kicks and adds bots and that crashes the server while the director runs. If it is `false`, the worker removes the plugin from `plugins`, except in a puppet round. In a round with `puppets` above 0 and `director: false`, the worker loads the plugin in charge-only mode. It writes `mapgen_director_charge_only 1` to `cfg/sourcemod/mapgen_director.cfg`, with `director_cache_range` and `director_cache_seconds`. The plugin then makes no leader and sends no waves. It runs only the planted charge, which every Security bot can plant, the puppets too. Without it, nothing destroys a cache in a puppet round. The engine check never loads the plugin. `request.json` records `director` only when it is `true`.
- `director_wave_seconds`: a whole number from 5 to 300. The default is 30. The worker writes it to `cfg/sourcemod/mapgen_director.cfg` as the ConVar `mapgen_director_wave_seconds`: the game seconds between two waves that respawn dead Security bots. `request.json` records it when `director` is `true`.
- `director_cache_range`: a whole number from 50 to 2000. The default is 300. The worker writes it to the same file as the ConVar `mapgen_director_cache_range`: how many units a Security bot can be from the active cache when it plants a charge. `request.json` records it when `director` is `true`.
- `director_cache_seconds`: a whole number from 1 to 120. The default is 10. The worker writes it to the same file as the ConVar `mapgen_director_cache_seconds`: how many game seconds a Security bot must stay near the active cache, with sight of it, before its charge destroys the cache. `request.json` records it when `director` is `true`.
- `director_security_bots`: a whole number from 1 to 8. The default is 6. The most is 8 because the game's coop theater defines one squad role for each Security player, and a bot with no role cannot join the team. The tug2 server notes say the same of its own theater (`server config/main/.../cfg/server.cfg`, the `mp_coop_lobbysize` comment): the cap is structural, not a cvar, so no setting raises it. The service and the CLI refuse a larger value. It sets how many Security bots play a director round: the worker sends `ins_bot_add` with it, while the Insurgent bots stay at `bots_per_team`. Without `director` it has no effect. `request.json` records it when `director` is `true`.
- `puppets`: a whole number from 0 to 32. The default is 0. It sets how many Security puppet players the puppet brain drives (see [the puppet protocol](puppet-protocol.md)). With puppets, no Security bots play, and only the Insurgent bots must join for the round to start. `request.json` records it when it is above 0.
- `puppets_security`: the same as `puppets`. Send one of them. If you send both with different values, the gateway refuses the request.
- `puppets_insurgent`: a whole number from 0 to 32, and less than the Insurgent count (`insurgent_bots`, else `bots_per_team`). The default is 0. It sets how many Insurgent puppet players the puppet brain drives. The Insurgent bots fill the other places, so the round has the Insurgent count minus `puppets_insurgent` Insurgent bots. The puppet cfg sets `mapgen_puppet_insurgent_count` to it. `request.json` records it when it is above 0.
- `puppet_fire`: true or false. The default is true. With false, every command the puppet brain sends has `fire` off. The puppets still walk to each stage's objective. `request.json` records it when it is false.
- `puppet_hold`: true or false. The default is false. With true, every command the puppet brain sends is "stop, no aim, no fire": the puppets stay where they spawn, in the attackers' spawn, and never fire. It measures what the defenders do with no attacker in sight (see `mapgen spawn-stay`). `request.json` records it when it is true. The CLI flag is `--puppet-hold`.
- `puppet_rack`: true or false. The default is true. With true, each puppet racks its firearms after a spawn or a resupply before it moves out: it draws each firearm in turn and waits until it can fire (see [the rack line](puppet-protocol.md#rack-line)). With false, the puppets move out at once, so calibration can compare rounds with and without the rack. The puppet cfg sets `mapgen_puppet_rack` to it. `request.json` records it when it is false. The CLI flag is `--no-puppet-rack`.
- `puppet_charges`: true or false. The default is true. A round with puppets and without `director` then loads the director plugin for the stand-in charge only. A Security bot that stays near the active cache gets a charge planted, and the charge destroys the cache. With false, the round loads no director, so only the explosives of the puppets damage a cache. Use false to test what a model can do on its own. It has no effect with `director`. If it is false, `request.json` records it. The CLI flag is `--no-puppet-charges`.
- `puppet_intents`: true or false. The default is false. With true, the puppet brain plays the attackers with the layered skills (`mapgen.sim.layered`) and sends their level-0 intents. The `mapgen_puppet` plugin then runs each intent in every tick (see [the puppet protocol](puppet-protocol.md#intents)). `request.json` records it when it is true. The CLI flag is `--puppet-intents`.
- `puppet_strategy`: an object with one number for each parameter of an attackers' genome of `mapgen sim evolve`, inside its bounds. The default is none. The brain then plays the attackers with the layered skills and these parameters, and the option implies `puppet_intents`. The service refuses a genome with a missing, extra or out-of-bounds parameter. `request.json` records it. The CLI flag is `--puppet-strategy FILE`; see [engine confirmation](sim-confirm.md).
- `puppet_model`: the name of a saved model of the simulator's core. The default is none. The model then plays the Security puppets (see [the puppet protocol](puppet-protocol.md#how-the-brain-plays-a-model)). The model is the folder `core-models/<name>` in the artifacts volume (see [its files](puppet-protocol.md#the-folder-of-a-model)). The gateway has no upload for it, so an operator copies it there. The option needs `puppets_security`. It excludes `puppets_insurgent`, `puppet_intents` and `puppet_strategy`. The gateway refuses a name without a folder. `request.json` records it. The CLI flag is `--puppet-model NAME`.
- `puppet_model_aim_spread`: from 0 to 10. The default is 0. It is the aim error of the model's puppets in degrees. The CLI flag is `--puppet-model-aim-spread`.
- `puppet_model_exam_order`: true or false. The default is false. It is for test matches. With true, a level 0 alone gets the order of the 8v8 exam (see [the order of the exam](puppet-protocol.md#the-order-of-the-exam)). The option needs `puppet_model`. The CLI flag is `--puppet-model-exam-order`.
- `puppet_loadout`: the items that the Security puppets buy, for each squad slot. The default is none, and each puppet keeps the default of its class. The option needs `puppets_security`. See [the loadout of the puppets](#the-loadout-of-the-puppets). It has no CLI flag.
- `timescale`: from 1 to 16. The default is 4. It speeds up the bot rounds with the server's `host_timescale` (see [the build worker](build-worker.md)).
- `tickrate`: from 16 to 66. It is optional. If it is not set, the round server gets no `-tickrate` flag and runs at its own rate. If it is set, the server starts with `-tickrate <n>`. `request.json` records it only when it is set.

The gateway refuses any other archive with 400 and stores nothing. For example, it refuses links, folders, paths, extra files, unknown keys and files that are larger than 50 MB together.

If the archive is good, the gateway makes the build id `build-<ULID>`. A ULID is an id that starts with the time it was made. The gateway writes the files to `/artifacts/<build id>/`, starts the `BuildMap` workflow with the build id as its workflow id, and returns 202:

```json
{"build_id": "build-01M8QH25AYPCQ46S894VSE64K7", "schema_version": 1, "state": "queued"}
```

### The loadout of the puppets

`puppet_loadout` is an object. Its keys are squad slots, `"0"` to `"7"`. A slot without a key keeps the default of its class. A slot with a key gets only the items that you list. So list the knife too. Each slot can have these three keys:

- `gear`: a list of theater names of gear, at most 7.
- `weapons`: a list of theater names of weapons, at most 8.
- `explosives`: an object from the theater name of an explosive to the number the puppet carries, from 1 to 8.

```json
{"puppets_security": 8,
 "puppet_loadout": {
   "2": {"gear": ["sec_heavy_armor", "sec_chest_carrier"],
         "weapons": ["weapon_kabar", "weapon_m16a4"],
         "explosives": {"weapon_m18": 1, "weapon_m67": 2}}}}
```

The gateway refuses these: a key that is not a slot, an empty slot, a name that appears two times in one slot, and a count outside its limits. The worker then compares the names with the theater of the server, before the rounds. These fail the run with `bad_loadout`: an unknown name, an item in the wrong list, and a count that the gear of the slot cannot give.

A count is the number carried, not the number of buys. Each buy takes an explosive place. The first buy of a kind takes the place after the kinds that the puppet holds. A further buy of that kind takes the place after all buys. This rule is measured on spawn readings, not read in the game's code. In the stock theater, a chest carrier holds one more explosive in its second place. So with a carrier, one explosive gives 1 and two buys of it give 3. To carry 2 M67, list one other explosive too, for example `{"weapon_m18": 1, "weapon_m67": 2}`. The plugin then buys the smoke first and one M67 into the second place. A chest rig has no extra place, so it gives 2 M67 with two buys. The worker takes the order of the buys from the `extra_ammo` of the gear.

The plugin buys the items as a player does, so the game checks class, slot and supply. An item that the game refuses does not stop the round. The round's summary has it in `puppet_loadout_refused`. An item carried in a greater number than asked, and a missing theater, are in `puppet_loadout_errors` (see [the build summary](../user/build-summary.md)). The option buys no weapon upgrades, so the weapons have no sights and no attachments. `request.json` records the option.

## Start a baseline

A baseline plays a stock map with the nav file that ships with the game. Scenario checks compare the stuck rate of our maps with it. A baseline has no compile step and no `nav_generate` step.

`POST /baselines` takes a JSON object as the request body. It uses the same token and the same 50 MB limit as `POST /builds`. The object holds these keys:

- `map`: the name of a stock map in the server copy, for example `ministry_coop`. It uses lowercase letters, digits and `_` only, and it cannot start with `mg_`. This key is required.
- `rounds`, `round_minutes`, `bots_per_team`, `insurgent_bots`, `timescale`, `tickrate`, `director`, `director_wave_seconds`, `director_cache_range`, `director_cache_seconds`, `director_security_bots`, `puppets`, `puppets_security`, `puppets_insurgent`, `puppet_fire`, `puppet_hold`, `puppet_rack`, `puppet_charges`, `puppet_intents`, `puppet_strategy`, `puppet_model`, `puppet_model_aim_spread`, `puppet_model_exam_order` and `puppet_loadout`: the same values and limits as in `options.json`.
- `mode`: `checkpoint` (the default) or `push`. `push` starts the stock map in its PvP Push mode, for example `{"map": "ministry", "mode": "push", "rounds": 1}` (send the non-coop name, because the server starts `<map> push`). Push is for stock maps only, so a generated map (`mg_` name) is refused with 400. The recipe is in [build-worker.md](build-worker.md).

The gateway refuses any other body with 400 and stores nothing. If the body is good, the gateway makes a build id, writes `request.json` with `"kind": "baseline"` to the build's folder and starts the `Baseline` workflow. It returns 202 with the same JSON as `POST /builds`. You read the baseline with `GET /builds/<build id>`.

The gateway cannot see the server copy. The worker makes sure that `<map>.bsp` and `<map>.nav` are regular files in the maps folder of the server copy. If they are not, the baseline fails with `unknown_map`.

## Start an engine check

An engine check plays the measurement map `fixture_measure` with the measurement puppet. [The engine check](engine-check.md) describes the runs and the results.

`POST /engine-checks` takes a tar, the same as `POST /builds`, with the same token and the same limits. The tar holds these files:

- `fixture_measure.vmf` and `fixture_measure.txt`: the files in `tests/fixtures/src/`.
- `options.json`: `{"map_name": "fixture_measure", "weapons": {...}}`. `weapons` is the `weapons` table of `tests/fixtures/engine_golden.json`: 1 to 8 weapon classnames, each with its weapon class.
- Optionally, the source of the puppet plugin, at most 32 files under `plugin/`: `plugin/NAME.sp`, `plugin/NAME.inc` and `plugin/NAME.games.txt`. `NAME` has only letters, digits and `_`. The files must include `plugin/mapgen_puppet.sp`. The check then compiles this source and runs it in place of the plugin in the builder image ([the engine check](engine-check.md#test-the-plugin-of-your-branch)).
- Optionally, `fixture_measure.nav` and `fixture_measure.vmf.sha256` together: the nav mesh of the fixture and the hash of the VMF that it was made from (`tests/fixtures/fixture_measure/`). A run with stock bots needs them (see [`puppet-protocol.md`](puppet-protocol.md), "Stock bots in a measurement run"). The gateway refuses an upload that holds only one of the two, or whose hash is not the SHA-256 of the uploaded VMF. The error names both hashes.

The gateway refuses these uploads with 400 and stores nothing: another map name, a weapon table that the check cannot plan, any other key, any other file, a compiled plugin or extension (`.smx`, `.so`), and a plugin file that holds a zero byte. If the upload is good, the gateway writes `request.json` with `"kind": "engine_check"` (and `plugin_sha256` when the tar has plugin source), starts the `EngineCheck` workflow and returns 202 with the same JSON as `POST /builds`.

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

## Record a gate timeout

`POST /builds/<build id>/gate-timeout` records that the engine check stage of a pull request stopped waiting for this engine check. The body is JSON: `{"pull_request": 4075, "commit": "<40 hex digits>"}`. The gateway writes it to `gate_timeout.json` in the build's folder, and a second record replaces the first. The build itself does not change. The gateway returns 200, 400 for another body, and 404 for a build that is unknown or is not an engine check.

`GET /gate-timeouts` returns the records of all builds that the service still keeps, in the order of their build ids:

```json
{"builds": [{"build_id": "build-01M8QH25AYPCQ46S894VSE64K7", "commit": "<40 hex digits>", "pull_request": 4075}], "schema_version": 1}
```

The scheduler of the agents reads this list to report a check that failed late ([ci-guard.md](ci-guard.md#engine-checks-that-fail-late)).

## Download a file

`GET /builds/<build id>/<file>` returns one file. The gateway serves only these names, and only as regular files directly in the build's folder: `<map>.bsp`, `<map>.nav`, `<map>.lin`, `compile.log`, `server.log`, `console-linux.log`, `console.log`, `server-logs.log` (and the same four with `-2` and `-3` before `.log`), `telemetry-1.jsonl` to `telemetry-3.jsonl` and `summary.json`. For a baseline, it serves only those four server files and `summary.json`, because the map and its nav are game files. For an engine check, it serves `compile.log`, `plugin-compile.log`, `measure.json`, `aim.json`, `summary.json`, and for each run (`measure-1`, `measure-2`, `aim` and `fire-control`) `engine-<run>.log` and `engine-<run>-console.txt`. Any other name, a link or a path gets 404.

## Retention

At start and then every hour, the gateway deletes the build folders that are older than 14 days. It reads the age from the time in the build id's ULID.

Every engine check uploads the same nav mesh of the fixture, so the gateway stores it once. The copy is in the folder `.shared`, and its name is its SHA-256. The folder of each engine check has a hard link to that copy. The build keeps its file for as long as its folder exists, and a retried run can read it again. Nothing writes into the file. The hourly pass also deletes the copies that no build folder links to.
