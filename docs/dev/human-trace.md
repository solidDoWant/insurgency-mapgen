# Human traces

For: developers of the simulator, and whoever writes traces from a live server (the tug2 stats plugins).

A human trace records one round played by people. The simulator and the calibration read it with `read_trace` from the `mapgen-trace` package (see [The mapgen-trace package](#the-mapgen-trace-package)). `mapgen.sim.trace` gives the same functions. The reader gives the same round record as engine telemetry, so `mapgen.sim.calibrate.distributions` compares it with engine and simulated rounds (occupancy and kill locations on 64-unit cells, lives, time per objective).

There are two versions. Version 1 holds positions, view angles, captures and kills. Version 2 adds movement state, kit, ammo, health, shots, damage, reloads, the objective timeline and the server settings, for training bots that play like people. A server should write version 2.

## Privacy

A trace holds no names, no SteamIDs, no IP addresses and nothing else that maps back to a person. Players get a random id for each connection. The reader refuses any key it doesn't know, at any depth, so an identifying field can't slip in.

Traces from live servers never go into git. The fixtures under `tests/fixtures/human_trace/` are synthetic.

## Conventions (both versions)

- Positions are Hammer units, within 65536 of the origin.
- Times are seconds from time zero, as floats. Time zero is the engine's round start, the start of the freeze. The `round_start` event is written when the freeze ends, about 7 to 15 seconds later, and a life may start before it. The calibration comparisons (objective times, lives) count from the `round_start` event, not from time zero.
- Yaw is from -180 to 180 degrees, pitch from -90 to 90 degrees (negative is up, as in the engine).
- Random ids are 32 lowercase hex digits.
- Teams are 2 (Security) and 3 (Insurgents).
- Every key listed is required unless it says *optional*. An optional key may be left out; it is never `null` unless that is listed as a value.

## Version 1

One JSON file for each round. Schema `human-trace`, version `1`.

| Key | Meaning |
| --- | --- |
| `schema`, `version` | `"human-trace"` and `1`. |
| `session` | Random id of the session. |
| `rate_hz` | Position rate, from 16 to 128. |
| `stages` | Number of objectives in the round (1 to 64). |
| `round_seconds` | Round length in seconds. |
| `players` | Up to 64 players: `id` (random, new for each session), `team`, `start` (seconds), and `samples`. |
| `events` | `{"type": "capture", "t": seconds}` and `{"type": "kill", "t": seconds, "victim": player id}`. |

`samples` holds one `[x, y, z, yaw, pitch]` for each tick at `rate_hz`, from `start` until the player dies or the round ends.

## Version 2

### Files

A server writes one file for each round: `<round>.trace.json.gz`, a gzip-compressed JSON object as described below. A converter (`mapgen trace convert`) writes a Parquet copy of the same round as three files (see [Parquet layout](#parquet-layout)). The reader accepts either.

### Top level

| Key | Type | Meaning |
| --- | --- | --- |
| `schema` | string | `"human-trace"` |
| `version` | int | `2` |
| `round` | id | Random id of this round. |
| `session` | id | Random id of the map run (the same for every round of one map). |
| `map` | string | Map name, for example `ministry_coop`. |
| `mode` | string | Game mode, for example `checkpoint`. |
| `started_at` | string | UTC time of the round start, ISO 8601 (`2026-12-04T06:30:00Z`). |
| `rate_hz` | int | Sample rate of human players, 16 to 128. |
| `bot_rate_hz` | int | Sample rate of bots, 0 to `rate_hz`. 0 means bots have no samples (their lives, kits and events are still written). |
| `round_seconds` | float | Round length. |
| `stages` | int | Number of objectives in the round, 1 to 64. |
| `settings` | object | The server settings in effect (below). |
| `players` | list | Up to 128 players (below). |
| `events` | list | Every event, in time order (below). |

### `settings`

The same object in every round of a map run.

| Key | Type | Meaning |
| --- | --- | --- |
| `tickrate` | int | Server tick rate. |
| `theater` | object | `name` (string) and `sha256` (64 hex digits) of the theater file in effect. Fire rates, magazines, damage and upgrades come from it. |
| `cvars` | object | Cvar name to value, both strings. Only cvars whose names start with one of these prefixes: `mp_cp_`, `mp_checkpoint_counterattack_`, `sm_respawn_`, `sm_botspawn`, `mp_supply_`, `mp_player_resupply_`, `ins_bot_`, `bot_`, `mp_friendlyfire`, `mp_friendly_fire_`, `mp_fire_support_`, `sm_firesupport_`, `mp_roundtime`, `mp_timer_`. Write every cvar with those prefixes. |

### `players`

| Key | Type | Meaning |
| --- | --- | --- |
| `id` | id | Random, new for each connection. |
| `bot` | bool | `true` for a bot. |
| `team` | int | 2 or 3. A player who changes team gets a new entry with a new id. |
| `lives` | list | One entry per life, in order. |

A life runs from a spawn to the death or the round end.

| Key | Type | Meaning |
| --- | --- | --- |
| `start` | float | Spawn time. |
| `end` | float | Death time, or the round end. |
| `died` | bool | `true` if the life ended in a death. |
| `kit` | object | The kit at this spawn (below). |
| `samples` | list | One sample per tick at the player's rate (`rate_hz` for people, `bot_rate_hz` for bots), from `start` to `end`. Empty for bots when `bot_rate_hz` is 0. |
| `mags` | list | Once per second: `[t, [rounds, ...]]`, the rounds in each magazine the player carries for the current primary weapon, not counting the one in the weapon. An empty list for weapons loaded round by round. |

`kit`:

| Key | Type | Meaning |
| --- | --- | --- |
| `class` | string | Class (player template) name. |
| `primary` | string | Primary weapon item name, for example `weapon_m4a1`, or `""`. |
| `primary_attachments` | list of strings | Attachment item names on the primary. |
| `secondary` | string | Secondary weapon item name, or `""`. |
| `explosives` | object | Item name to count, for example `{"weapon_m67": 2}`. |
| `armor` | string | Armour item name, or `""`. |

A sample is an array of 15 values, in this order:

| # | Field | Type | Meaning |
| --- | --- | --- | --- |
| 0–2 | `x`, `y`, `z` | float | Position (feet), rounded to 0.1. |
| 3, 4 | `yaw`, `pitch` | float | View angles, rounded to 0.1. |
| 5–7 | `vx`, `vy`, `vz` | float | Velocity in units per second, rounded to 0.1. |
| 8 | `stance` | int | 0 standing, 1 crouched, 2 prone, 3 sliding, 4 on a ladder. The plugin writes 4 while the player's move type is ladder, and 3 while the game reports a slide. If the game has no such state, the plugin writes 1 during the slide, and a reader may infer a slide from crouch plus high speed right after a sprint. The reader in this repo does not infer it yet. |
| 9 | `lean` | int | -1 left, 0 none, 1 right. |
| 10 | `sprint` | int | 1 while sprinting, else 0. |
| 11 | `buttons` | int | Bit flags of buttons held: 1 fire, 2 aim down sights, 4 reload, 8 use. |
| 12 | `weapon` | string | Item name of the weapon in hand, or `""`. |
| 13 | `clip` | int | Rounds in the weapon in hand, including a chambered round if the game counts it. -1 for a weapon with no magazine. |
| 14 | `health` | int | 0 to 100. |

### `events`

Every event has `t` (float) and `type` (string), plus the fields of its type. `player`, `attacker`, `victim` and `by` are player ids (`attacker` and `by` may be `null` for the world). Positions are `[x, y, z]`; directions are `[yaw, pitch]`.

| `type` | Fields | Meaning |
| --- | --- | --- |
| `round_start` | — | The freeze ends and play starts. Written about 7 to 15 s after time zero. |
| `round_timer` | `deadline` (float, seconds from time zero) | The round deadline changed. A writer writes it whenever the deadline changes. In checkpoint no cvar adds time for a capture: the game resets the clock to 900 s for each objective, with about 139 s for a counterattack. The reader checks and keeps it; it does not use it yet. |
| `round_end` | `reason` (string: `capture`, `wipe`, `time` or `other`) | The round ends. |
| `objective_active` | `stage` (int, from 0), `kind` (`capture` or `cache`) | The stage's objective becomes the active one. |
| `zone_enter`, `zone_leave` | `player`, `stage` | A player enters or leaves the active objective's capture zone. |
| `capture_start` | `stage`, `attackers_alive` (int) | Attackers start capturing. |
| `capture_interrupted` | `stage`, `attackers_alive` | The capture stops before it completes. |
| `capture_end` | `stage`, `attackers_alive` | The capture completes. |
| `cache_destroyed` | `stage`, `by`, `weapon` (string) | A cache is destroyed. `weapon` is what destroyed it. `by` can be a **defender**: caches take damage from either team's explosives and fire. |
| `cache_damage` | `stage`, `amount` (float), `weapon` (string, empty when the hit has no weapon); *optional* `attacker` (a player, or null), `health` (int, the cache health left after the hit) | A cache takes damage, from either team. A writer may skip it. |
| `counterattack_start`, `counterattack_end` | `stage` | A counterattack starts or ends. |
| `shot` | `player`, `weapon`, `origin`, `dir`, `spread` (float, degrees); *optional* `pellets` (list of `[yaw, pitch]`) | A shot is fired. `origin` and `dir` are where the bullet really starts and goes, as the game fires it: after free aim, sway, lean and recoil, not the view, but before the random spread of the gun. `spread` is the cone the game then applied. For a shotgun, `pellets` gives each pellet's direction when the server can read them. |
| `damage` | `attacker`, `victim`, `weapon` (string), `hitgroup` (int), `amount` (float) | A player takes damage. `weapon` also names explosive sources: `obj_weapon_cache` for a cache blast, and the grenade or rocket item name. `hitgroup` is the engine's hit group (0 generic, 1 head, 2 chest, 3 stomach, 4 left arm, 5 right arm, 6 left leg, 7 right leg). |
| `kill` | `attacker`, `victim`, `weapon` (string) | A player is killed. |
| `throw` | `player`, `weapon` (string, item name), `origin`; *optional* `dir`, `cooked` (float, seconds), `dropped` (bool) | A grenade is thrown, or a rocket or launcher round fired. The item is in `weapon` because `type` is already the event type. `cooked` is how many seconds the fuse had already burnt at release, from 0 to 10. It means 0 when absent, so traces written before it still read. `dropped` is `true` when an armed throwable (pin pulled, or molotov lit) fell because its holder died: it is not a real throw. It means `false` when absent. For a dropped throw, `origin` is the dead player's position and `dir` is left out. `dir` is required for any other throw. `cooked` still holds the fuse time already spent. |
| `rack` | `player`, `weapon` (string, item name) | A player racks a weapon: chambers a round before the first shot after a spawn, a resupply or a pickup. |
| `pin_pulled` | `player`, `weapon` (string, item name) | A grenade's pin is pulled, or a molotov is lit. |
| `throw_cancelled` | `player`, `weapon` (string, item name) | A prepared throwable is put away without going off (the pin goes back in). |
| `drop` | `player`, `item` (string, item name), `pos`; *optional* `clip` (int, rounds loaded) | A player drops an item, on death or otherwise. The field is `item`, not `weapon`, because these events also carry items that are not weapons. |
| `pickup` | `player`, `item` (string), `clip` (int, rounds loaded); *optional* `replaced` (string, the item given up) | A player picks an item up. |
| `door` | `entity` (int, the entity index), `state` (`open` or `closed`); *optional* `player`, `hammer` (int, the map's Hammer entity id) | A door opens or closes. `player` is who did it, if known. |
| `break` | `entity` (int, the entity index), `class` (string, the entity's class); *optional* `player`, `weapon`, `hammer` (int, the map's Hammer entity id) | Something breakable breaks. |
| `fire_support_call` | `player`, `kind` (string, the fire support type), `target` (position) | A player calls in fire support. The type is in `kind`, as for `objective_active` and `reload_start`, because `type` is already the event type. |
| `fire_support_impact` | `kind` (string), `pos` | Called fire support lands. |
| `fire_mode` | `player`, `weapon`, `mode` (`semi`, `burst` or `auto`) | A player changes a weapon's fire mode. A writer may skip it if the game does not expose it. The tug2 plugin skips the game's other modes. |
| `bipod` | `player`, `weapon`, `deployed` (bool) | A player deploys or folds a bipod. A writer may skip it if the game does not expose it. |
| `detonate` | `weapon` (string), `pos`; *optional* `player` | It goes off. |
| `reload_start` | `player`, `weapon`, `kind` (`tactical` or `empty`), `clip` (int) | A reload starts. `tactical` means rounds were left in the weapon. |
| `reload_end` | `player`, `weapon`, `clip` (int), `interrupted` (bool); *optional* `mag_out` (int), `mag_in` (int) | A reload ends. `mag_out` is the rounds left in the magazine taken out, `mag_in` the rounds in the magazine put in. `interrupted` is `true` if the player fired or switched before it finished. |
| `round_loaded` | `player`, `weapon`, `clip` (int) | One round is loaded into a weapon loaded round by round (pump shotguns, bolt-action rifles). |
| `jump` | `player`, `pos` (position at take-off) | A player jumps. With the samples after it, this shows jumps onto objects and ledges the nav mesh doesn't cover. |
| `light` | `player`, `weapon` (string, item name), `kind` (`flashlight` or `laser`), `on` (bool) | A player turns a weapon light or laser on or off. A lit light or laser can give a player's position away. |
| `nvg` | `player`, `on` (bool) | A player puts night-vision goggles on or takes them off (maps or modes that issue them). |
| `blinded` | `player`, `hold` (float, seconds), `fade` (float, seconds), `alpha` (int, 0 to 255); *optional* `source` (string) | A flash or similar effect blinds a player. The values are the game's own. A writer may skip this event. |
| `resupply` | `player` | The player resupplies. |
| `kit_change` | `player`, `kit` (as in a life) | The player's kit changes during a life. |

Unknown event types are refused.

### Parquet layout

The Parquet copy holds the same data in three tables. A Parquet file holds one table, so the copy is three files with a shared prefix: `<round>.samples.parquet`, `<round>.events.parquet` and `<round>.players.parquet`. The name `<round>.trace.parquet` stands for all three: the reader and the converter take it and use the three files. Each file's key-value metadata holds `trace` as JSON: every top-level key of the round except `players` and `events` (so `schema`, `version`, `round`, `settings` and the rest). The three files have the same `trace`.

- `samples`: one row per sample, in time order for each life. Columns `player` (string), `life` (int32, the life's index), `t` (float64), then the 15 sample fields under their names: `x` to `vz` float64, `stance`, `lean`, `sprint`, `buttons` and `health` int8, `weapon` a dictionary-encoded string, `clip` int16.
- `events`: one row per event, in time order. Columns `t` (float64), `type` (dictionary-encoded string), then one nullable column for every event field in the table above: `player`, `attacker`, `victim`, `by`, `kind` and `reason` strings; `weapon` a dictionary-encoded string; `origin`, `dir`, `pos` and `target` lists of float64; `pellets` a list of lists of float64; `spread` and `amount` float64; `hitgroup` and `stage` int8; `entity` int32; `clip`, `mag_out`, `mag_in` and `attackers_alive` int16; `cooked` float64; `dropped` and `deployed`, `on` booleans; `deadline`, `hold` and `fade` float64; `hammer` int32; `alpha` int16; `source` a string; `item`, `replaced`, `state`, `class` and `mode` strings; `interrupted` boolean; `kit` the kit object as a JSON string. A column is null when the event's type does not have that field, when an optional field is left out, and when `attacker` or `by` is `null`.
- `players`: one row per life, in the order of `players` and then of `lives`. Columns `player` (string), `bot` (boolean), `team` (int8), `life` (int32), `start` and `end` (float64), `died` (boolean), `class`, `primary`, `secondary` and `armor` (strings), `primary_attachments` (list of strings), `explosives` (JSON string of the kit's `explosives`) and `mags` (JSON string of the life's `mags` list). A player with no lives has one row with only `player`, `bot` and `team`; the other columns are null.

Times and floats are float64, not float32, so the copy holds the same values as the JSON and reads back into the same structures.

The reader checks each file before it reads the rows: at most 1 GiB, at most as many rows as the JSON limits allow, and exactly the columns and types above. Then it rebuilds the JSON document and checks it with the same rules as a JSON file. A column that the event's type does not have must be null.

### Index row

A server that stores traces in object storage also writes one database row per round, so traces can be found without listing the bucket. Suggested columns: `round`, `session`, `map`, `mode`, `started_at`, `round_seconds`, `stages`, `players` (count of people), `bots` (count), `version`, and `json_key` (the object key of the JSON file). The Parquet copy is next to the JSON: `<round>.samples.parquet`, `<round>.events.parquet` and `<round>.players.parquet`, in the same place as `<round>.trace.json.gz`. mapgen doesn't read this row.

## How the reader compares it

The engine logs one position every 5 seconds. The reader takes the same steps: at each multiple of 5 seconds while the player lives, it takes the position of that tick. A life is the number of those steps times 5 seconds. A kill location is the victim's position at the kill time. Both counts start at the `round_start` event: a life counts 5-second steps from there (a life that began in the freeze counts from `round_start`), and an objective's time is measured from `round_start` (or from the previous objective). Objective times come from the `capture` events (version 1) or the `capture_end` and `cache_destroyed` events (version 2), with the same censoring as the calibration.

Any error raises `TraceError` with the file and the field.

The tug2 plugin writes the damage event as `cache_damage` or as `cache_damaged`. The reader reads both as `cache_damage`. A `cache_damaged` event names the attacker in `by`; the reader reads it as `attacker`. The Parquet copy keeps the name and the field as written, and is read by the same rule. Any other unknown event type still fails.

`read_trace` reads version 1 and version 2 JSON, plain or gzip-compressed, and the Parquet copy of version 2. To read a Parquet copy, give the path of one of its three files or `<round>.trace.parquet`. `load_trace` reads all of a version 2 file into typed structures (`mapgen_trace.v2.HumanTrace`). The synthetic fixture `tests/fixtures/human_trace/round_v2.json.gz` has every event type. `tests/fixtures/src/build_human_trace.py` writes it.

## Measuring the limits of people

`mapgen trace measure SOURCE...` reads version 2 traces (files, or folders searched for `*.trace.json.gz`) and prints JSON (schema `human-limits`, version 5) with the distributions that the bots' knobs stand for. Only people count. Each value has its sample count `n`, mean, standard deviation and the 50th, 90th and 99th percentiles, for all weapons and for each weapon class (the bots' engagement classes of `mapgen.sim.loadout`: rifle, smg, machine_gun, marksman, sniper, shotgun; and pistol, melee, grenade, launcher and explosive for the other items a player carries, from `EXTRA_CLASS`, a table written by hand from the theater's item names that the `weapons` counts of a run on real traces check; `other` for a name in no table). With `--theater PATH` (a theater file, or a folder holding `default.theater`, read at run time from the server's theater) a name in neither table takes its class from the `weapon_class` key of its entry, after `import`s are merged: `rifle_automatic_fire` and `rifle_controlled_fire` are rifle, `smg` smg, `lmg` machine_gun, `sniper_rifle` sniper, `shotgun`, `pistol`, `melee` and `launcher` the same, `grenade_frag`, `grenade_smoke`, `grenade_incendiary` and `grenade_flash` grenade, `other_explosive` explosive. The theater is never committed. `theater_classes` says whether a theater was given. `round_samples` gives, for each round type (mode and number of stages), the rounds, the samples and the median samples per round. `weapons` counts the values of each quantity by weapon item name (names only), to check the classes. A round given twice counts once (`duplicate_rounds`). The output also holds the simulator's and the puppet's current values, so you can compare. The code is `mapgen.sim.human_limits`. A trace that fails the reader is skipped; the output counts the skipped rounds by reason under `skipped`.

`mapgen.sim.grenade_reaction.measure(traces)` measures how long people take to move off a grenade that lies on the ground near them. The trace holds the throw and the blast point, not the landing. The landing is the earliest the arc can reach the blast point (no bounce or roll), so the time is an upper bound. An observer is a person of the other team, alive and within 700 units of the blast point at the landing, who is not already moving away. The reaction is the time from the landing to the first sample that moves away at half the run speed. Someone who does not move off before the blast is counted as `unanswered`, not as a time. A trace has no map, so a person behind a wall counts. On 752 human rounds, 630 people answered, with a median of 1.02 s (25th percentile 0.57 s, 75th 1.86 s), and 1757 did not. `REACTION_SECONDS` in that module is the median. The level-0 grenade stage moves its target away from the grenade at the run speed after that time. The stage has no cost for the time on the ground: a grenade that lies too long misses.

- **Turn rate** (`turn_rate`, degrees per second): the speed of the faster view axis between two samples. Samples before `round_start` (the freeze) are skipped. `turn_kinds` is the share of samples that are a flick (over 180), a track (5 to 180) and still. The knob `turn_rate` is a limit on each axis, so compare it with the 99th percentile.
- **Aim error** (`aim_error_near`, `aim_error_far`, and the far hits by distance `aim_error_far_500_1000` and `aim_error_far_over_1000`, degrees): for each `damage` event, the nearest earlier `shot` of the same shooter and weapon within 0.25 s (each shot counts once for each victim). It is the angle between the shooter's view and the line from the shot's recorded `origin` to the victim's chest. The view and the victim's position are interpolated to the shot time, each at its own sample rate. The trace has no body model, so the chest height comes from the victim's stance (48 units standing). Near is up to 500 units, like the `aim_spread` knob. The error includes recoil and the player's own skill; it is an upper bound of the aim spread.
- **Shot miss** (`shot_side_c<cone>_<band>`, `shot_up_c<cone>_<band>` and the same with `hit_`, in units): for every shot of a person, hit or miss, the enemy nearest to the line of the bullet (the shot's `origin` and `dir`, so recoil and sway are in it) within `cone` degrees (10, 20 or 40) is the assumed target. `side` is the absolute sideways distance from the bullet line to that enemy's chest, `up` is the vertical distance (negative when the chest is below the line). `band` is the range: `near` (to 500 units), `mid` (to 1,000) or `far` (to 2,000, the sight range: an enemy farther away is never the target; `method.miss_bands` gives the three limits). The trace holds no aim target and no map, so the target is a guess and an enemy behind a wall counts. A cone cuts off the biggest misses, so compare the three cones: a spread that keeps growing with the cone is not yet measured. `hit_` pools hold the shots that also have a `damage` event. `shots_measured`, `shots_hit` and `shots_without_target` count the shots. An enemy can be a target only if it has samples (not a bot when `bot_rate_hz` is 0).
- **Reaction time** (`reaction_time`, seconds): from an enemy coming into sight (inside 45 degrees of the view, visible, and not so for 0.5 s before) to the first shot within 10 degrees of the enemy or the first turn of 5 degrees toward it, within 2 s. Fire already held at that moment is not a reaction (`reaction_fire_held` counts them). A trace has no map, so it needs a sight test from the map. The command does not measure it. `mapgen.sim.human_limits.measure` takes the sight test as its second argument. `reaction_unanswered` counts the enemies that got no answer in 2 s.
- **Tracking lag** is not measured by this command.

### With the map's geometry

`scripts/sim/measure-human-limits.py` adds the sight test that a trace lacks: it draws the line from the eyes of each player to each enemy on the collision mesh of the map export. It writes `tests/fixtures/human_limits.json`, which holds totals over all rounds and nothing about one player, round or map. Each number has the value over all rounds, the 95% range over 60 resamples of whole map runs, and the value in each of two halves of the map runs. A trace gives a person a new random id for each connection, so nobody can count the people behind these rounds: 752 rounds have 849 connections, and none is in more than one map run. The ranges and the halves are therefore over map runs, not over people. The same regular can be in many map runs and in both halves. If a few regulars play most of the rounds, the ranges are too narrow and the values are nearer to theirs. `turn_rate_by_connection` and `aim_model_by_connection` give each connection about the same weight, so that no long connection sets the value: 579 degrees per second and 1.47 degrees, inside the ranges of the pooled values (579 and 1.43). `tests/sim/test_measured_human_limits.py` compares the bots with it. Run it on the machine that holds the traces, and delete its work folder afterwards.

- **Turn rate** (`turn_rate`): the 99th percentile of the faster view axis is the default `turn_rate` (580).
- **Tracking lag** (`tracking_lag`): a player who stands still and shoots at a crossing enemy looks at where the enemy was `view` seconds ago on their server. When the server checks the hit, it moves the enemy back by `taken_back` seconds (the network delay and the delay of the picture), measured from the bullets that hit. The simulator has neither delay. The difference is `lag`, the default `tracking_lag` (0.05). A line through all samples and the middle of the ratios give two values. The default is between them.
- **Aim error** (`aim_miss`, `aim_model`): only the first round of a burst counts (no shot for 0.5 s before), because the simulator adds recoil by itself. The target is the enemy in sight nearest to the bullet line, moved back by the view's delay. The nearest enemy is not always the target, so the count in the ring from 10 to 20 degrees off gives the number of shots at something else, and that part is removed. The model of `aim_model` is a Student-t draw times `hypot(distance * tan(angle), offset)` units. The defaults no longer come from it, because it makes the error too small. It takes the nearest of several enemies as the target, and it removes the far misses at the target together with the shots at something else.
- **Aim error of the first round** (`tests/fixtures/human_first_aim.json`, by `scripts/sim/measure-human-first-aim.py`): the source of the default aim. It uses the same model on the first round of each burst, but only with no second enemy within 20 degrees of the bullet line. A round more than 20 degrees off (40 degrees within 150 units) counts as not aimed at the enemy. For the rounds inside that cone, the fit itself estimates the share that was not aimed, as rounds spread evenly over the cone. The fit sees only the misses and never the hits. The defaults are 1.42 degrees and 22 units sideways, 0.57 degrees and 13 units vertically, with 2.25 degrees of freedom. `model_12` and `model_8` are the same fit with a smaller cone: they move the sideways offset by 3% and 10%. `first_*` and `later_*` compare people with a bot at the same enemies, as they stood and as much of them as the shooter saw. `first` is the first round at a new enemy and `later` that of a later burst at the same one. In `halves`, each half of the map runs is compared with the fit of the other half. The bot hits 2 to 5 points more often than people up to 800 units. The error does not shrink with later bursts up to 800 units. Beyond, people come closer and a bot does not, so its later misses are 28% too wide there. People aim about 5 to 9 units below the chest (`below`), which the bot does not. The knob scales the whole error, so a spread of 0 is a perfect aim. The final error of every draw is clipped to 30 degrees either way (`AIM_MAX_ERROR_DEG`).
- **Time an aim error lasts** (`tests/fixtures/human_aim_hold.json`, by `scripts/sim/measure-human-aim-hold.py`): how much the sideways miss of a later round at the same enemy agrees with that of the first round, by the time between them. The agreement falls as `exp(-time / hold)`, and `hold_*` gives the hold for each range. It is 0.33 s up to 300 units and grows to 1.4 s at 1,565 units (`AIM_HOLD_SECONDS`). Later rounds of a burst hold recoil, which makes the measured agreement a little too low. `miss_*` holds the size of the miss below 150 units, `not_hit_*` the share of enemies that are not hit yet at a time after the first round, and `people` the `aim_spread` of the connections at the 5th and 95th percentile. That range (1.0 to 2.0) is what training samples (`MEASURED_AIM_RANGE`).
- **Reaction time** (`reaction`): not a value for the default. People turn toward the place where an enemy will appear before the enemy is in sight, so the first turn does not start with the sight. The first shot at an enemy that appears within 3 degrees of the view comes after `shot_p50` seconds, with the choice to shoot and the fine aim in it. The moment at which half the players are able to shoot (`able_0.75`, `able_1`) changes with the window of the fit and between the halves. It holds the reaction time to about 0.2 to 0.6 s. The default (0.3) stays.
- **Smoke** (`sight`, `hidden_aim`): the factor on the rate of first shots at an enemy that stays in sight, for bands of smoke on the line against no smoke, with range, angle, speed and other enemies held equal. The smoke is the simulator's own cloud. A bot that misses an enemy on a share of its looks acts on it less often by that share, so the factor gives the default `miss_per_depth` (0.003). Through more than 500 units of smoke, people act more often than the rule says. The first rounds through smoke miss by more than those with no smoke at the same range. That gives the default `per_depth` (0.15). 84% of the enemies behind smoke move, and `moving_scale` halves their depth.
- **Darkness** (`darkness_factor`, `lit`, `dark`): the light level of the enemy's area changes neither the rate of first shots nor the miss. This is no proof that darkness does nothing. The level says little about how dark a place looks: people have a flashlight on in 19% of the sightings in the darkest areas and in 13% in full light. So the defaults do not come from it.
- **Empty gun** (`empty_gun`): the share of people who pull the trigger again on an empty magazine. The share changes with the time after which a pull counts, so it gives no error for the count of rounds.

These traces cannot show what a player believes or hears: the position of an enemy in mind, a misread armour class, a callout, or an order. The stock bots are the opponents. A map export has no foliage.

## Converting to Parquet

`mapgen trace convert <round>.trace.json.gz OUT` checks a version 2 trace with the rules below and writes `OUT.samples.parquet`, `OUT.events.parquet` and `OUT.players.parquet`. It prints the three paths. `OUT` can also end in `.trace.parquet`: `mapgen trace convert r.trace.json.gz out/r.trace.parquet` writes `out/r.samples.parquet` and the other two. If the trace is not valid, the command prints the error, writes nothing and exits with status 1. The same input gives the same bytes. The command reads the JSON as a stream and writes the rows in groups, so its memory use does not grow with the number of samples and events. It reads the file twice, because an object can hold its keys in any order. A key that occurs twice in the trace object, a player or a life is an error. `mapgen-trace convert` does the same with only the `mapgen-trace` package installed.

## The mapgen-trace package

The reader, the checks and the Parquet converter are a separate Python package, `mapgen-trace`, in `packages/mapgen-trace`. It needs Python 3.12, `pyarrow` and `ijson` (a JSON parser that reads a stream), and nothing from `mapgen`. Another project, for example the CI of tug2, can install it alone to check the traces that its server writes. `mapgen` uses the same package, so there is one reader.

To install it, pin a commit of this repository:

```sh
pip install "git+https://github.com/solidDoWant/insurgency-mapgen@<commit>#subdirectory=packages/mapgen-trace"
```

The package installs one command:

- `mapgen-trace check FILE` reads a trace of either version, or one file of a Parquet copy. If the trace is valid, it prints `FILE: ok` and exits with status 0. If not, it prints the error and exits with status 1.
- `mapgen-trace convert SOURCE PREFIX` writes the Parquet copy of a version 2 trace, like `mapgen trace convert`.
- `mapgen-trace --help` lists the commands.

The `trace-package` stage of CI installs the package with `pip` in an empty virtual environment and runs both commands on the version 2 fixture.

## Limits the reader checks

A trace comes from a server, so the reader checks every value. If a value is wrong, the reader raises `TraceError`. The message gives the file and the path of the field, for example `players[0].lives[0].samples[3] health: outside 0 to 100`. The message never repeats the refused value.

- The file is plain JSON or gzip-compressed JSON (the reader looks at the first two bytes). The JSON text is at most 1 GiB.
- The reader refuses any key that the tables do not list.
- The reader refuses an identity key at any depth, also in `cvars` and `explosives`. An identity key is `name`, `nickname`, `steamid`, `steam_id`, `accountid`, `userid`, `ip`, `ip_address`, `email` and similar, or a key with one of these words between underscores (`player_name`). The one exception is `settings.theater.name`.
- The reader refuses any string that contains a SteamID (`STEAM_0:1:123`, `[U:1:123]`, or a 17-digit SteamID64 that starts with `7656119`) or an IPv4 address.
- A string is printable and at most 256 characters. A name (`class`, `weapon`, a cvar value) can be `""` only where the tables allow it.
- `map` and `mode` are 1 to 64 letters, digits, `_`, `.` or `-`. `started_at` has a UTC offset of zero.
- `round_seconds` is from 0 to 86400. `tickrate` is from 1 to 1000. Every `t` is from 0 to `round_seconds`.
- Each player has at most 1024 lives. A life starts at or after the end of the life before it, and ends at or before `round_seconds`. Sample `i` of a life is at `start + i / rate`, and the last sample is not later than `end`. The whole file has at most 8,000,000 samples and 2,000,000 events.
- Velocities are from -10000 to 10000. `buttons` is from 0 to 15. `clip`, `mag_out`, `mag_in` and magazine rounds are at most 1000. A life carries at most 64 magazines. A kit has at most 64 attachments and 64 explosive items, each with a count from 0 to 1000.
- `mags` entries are in time order, within the life.
- Events are in time order. A player field names a player in `players`. A `stage` is from 0 to `stages` - 1. `spread` is from 0 to 180. `pellets` has at most 64 directions. `amount` is 0 or more, with no upper limit: the engine reports raw damage before it clamps to health, and a headshot can log over 100000. `attackers_alive` is from 0 to 128.
- A kill needs a victim alive at its time. If the victim has no samples (a bot when `bot_rate_hz` is 0), the kill adds no kill location.

## Example

A short synthetic round: one person, one life of two samples at 16 samples a second, and three events.

```json
{
  "schema": "human-trace",
  "version": 2,
  "round": "0123456789abcdef0123456789abcdef",
  "session": "5c0ffee5c0ffee5c5c0ffee5c0ffee5c",
  "map": "ministry_coop",
  "mode": "checkpoint",
  "started_at": "2026-12-04T06:30:00Z",
  "rate_hz": 16,
  "bot_rate_hz": 8,
  "round_seconds": 1.0,
  "stages": 1,
  "settings": {
    "tickrate": 64,
    "theater": {"name": "default_checkpoint", "sha256": "abababababababababababababababababababababababababababababababab"},
    "cvars": {"mp_cp_capture_time": "30", "sm_respawn_delay_team_ins": "15"}
  },
  "players": [
    {
      "id": "a1b2c3d4e5f60718a1b2c3d4e5f60718",
      "bot": false,
      "team": 2,
      "lives": [
        {
          "start": 0.0,
          "end": 1.0,
          "died": false,
          "kit": {
            "class": "template_rifleman_security",
            "primary": "weapon_m4a1",
            "primary_attachments": ["optic_aimpoint"],
            "secondary": "weapon_m9",
            "explosives": {"weapon_m67": 2},
            "armor": ""
          },
          "samples": [
            [100.0, 200.0, 64.0, 0.0, -2.5, 40.0, 0.0, 0.0, 0, 0, 1, 2, "weapon_m4a1", 30, 100],
            [102.5, 200.0, 64.0, 0.5, -2.5, 40.0, 0.0, 0.0, 0, 0, 1, 3, "weapon_m4a1", 29, 100]
          ],
          "mags": [[0.0, [30, 30, 30]], [1.0, [30, 30, 30]]]
        }
      ]
    }
  ],
  "events": [
    {"t": 0.0, "type": "round_start"},
    {"t": 0.0625, "type": "shot", "player": "a1b2c3d4e5f60718a1b2c3d4e5f60718", "weapon": "weapon_m4a1",
     "origin": [102.5, 200.0, 128.0], "dir": [0.7, -2.1], "spread": 0.35},
    {"t": 1.0, "type": "round_end", "reason": "time"}
  ]
}
```

## Ingest from the bucket

The build service checks every round that a server uploads and writes its Parquet copy. The state lives in the bucket, so a worker keeps nothing between passes and the operator can read it with any S3 client. All keys sit next to the JSON, for example `v2/2026/12/04/<round>.trace.json.gz`:

| Key | Meaning |
| --- | --- |
| `<round>.samples.parquet`, `<round>.events.parquet`, `<round>.players.parquet` | The Parquet copy. A round with all three is ingested. |
| `rejected/<round>.json` | The reader refused the round. The file holds the error and the `reader` (the builder image tag) that refused it. The service does not try the round again, with one exception: if the error is `worker died converting it`, the next reader tries the round again. |
| `pending/<round>.json` | The round has an event type or a field the reader does not know yet. The file holds the error and the `reader` that refused it. |
| `inprogress/<round>.json` | How many times the `reader` started the round and did not finish it (`starts`). After two such starts, the service rejects the round. |

A pending round is tried again when the reader changes, that is, after each builder release. A field whose name looks like an identity key is rejected, never left pending. The service never deletes or moves the source JSON, and it sets no expiry on any object. It deletes nothing, not even a `pending/` marker. A round counts as ingested when it has its Parquet files, then as rejected when it has a `rejected/` file that the service does not try again, and as pending when it waits for a new reader or for its next try. A marker left behind is ignored.

`mapgen trace ingest-status` prints the counts of ingested, pending and rejected rounds. It reads the bucket from `MAPGEN_TRACE_BUCKET`, `MAPGEN_TRACE_ENDPOINT` and the `AWS_*` credentials. `--directory DIR` counts a folder laid out like the bucket.

## Reporting behaviour

`mapgen trace report FOLDER --out DIR` reads every round in `FOLDER` and its subfolders, in path order, skipping symlinks (the Parquet copy when one exists, otherwise the JSON) and writes `trace-report.json` and `trace-report.html`. For each map it measures:

- **Occupancy:** seconds per 128-unit cell, the share of living time spent in the objective zone, and the overlap of each group's cells with the human cells (1 means the same places).
- **Lifetimes:** seconds from spawn to death, and the share of the round alive.
- **Engagements:** the 3D distance at a kill, and shots per kill (shots fired by a group divided by its kills).
- **Movement:** median horizontal speed, and the share of samples that sprint, crouch or hold (speed at or below 10 units per second).

Every figure counts from the `round_start` event and weighs each sample by the seconds it covers (one over its rate), so 16 Hz and 8 Hz players count the same per second. A zone interval ends at the end of the life that holds its start. A kill of a player by themselves is not an engagement.

The groups are `human` and `bots` (the players of the traces, split by the `bot` flag). `--compare LABEL=FOLDER` adds the traces of another source, such as simulator or trained-bot runs written in this format, as one more group. The simulator has no writer for this format yet, so a sim group needs one first. Time from first sight to first shot is not measured: a trace has no sight events.

Each figure has its sample count and a 95% band from 200 seeded bootstrap resamples of whole rounds. The same files give the same bytes. A trace that fails the reader is skipped and listed under `skipped`. The report holds no player id.

`--jobs N` reads rounds with `N` worker processes (default 1). Rounds are merged in path order, so the report is the same bytes for any `N`. Each round is reduced and freed as it is read: the occupancy cells are added into one total per map and group, and only the per-round figures the bootstrap resamples (a few counts, a speed histogram of 61 bins and the life and kill-distance values) stay in memory.

## Floor check

For: the acceptance run of the simulator's maps, and whoever changes the map builder.

A recorded foot height of a player on the ground is a measurement of the game's floor. `scripts/sim/floor-check.py` compares it with ours, for every stock map that has recordings:

```
python scripts/sim/floor-check.py MAPS RECORDINGS [RECORDINGS...] [--map NAME] [--corpus CORPUS] [--save DIR] [--compare DIR]
```

`MAPS` is a folder of exported maps and `RECORDINGS` a folder of version 2 traces. Run it on a machine that holds the traces (about 2 GB of memory). Only totals are printed. `--corpus` builds each mesh from the game's BSP with the code of the tree, to measure a change of the builder before the maps are built again; with `--save` before the change and `--compare` after it, the script says how many samples changed, how many of them got better or worse, and how many of them rest on no displacement.

**What is measured** (`mapgen.sim.floorcheck`): samples of people and bots after `round_start`, not in the first second of a life, standing or crouched, with no vertical speed for a quarter second before and after. Left out: water, and a player on another player's head. One life counts a box of 8 x 8 x 4 units once. Our height is where a box of 32 by 32 comes to rest on the mesh when it is dropped from 40 units above the recorded feet: the highest floor surface inside its outline. "In our solid" means that a surface reaches from below that start to above it: our map has something solid where the player stood. "No floor" means none within 256 units.

**How to read it.** The check row "flat brush floor" tests the method itself: its median and nearly all of its samples must be within a few hundredths of a unit. A map is as good as its "all" row; the two lists below the table name the places that are not. A new cause shows there first: a prop without collision (no floor, or ours low), a clip that is missing or wrong, a door or lift that was open or moved in the recording (in our solid).

