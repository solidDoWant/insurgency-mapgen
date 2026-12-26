# Run the engine check with a named theater

For: the operator. The engine check plays the puppet measurement runs on the round server. By default, the server uses the stock theater (the file that sets the weapons, classes and rules of a round). This page tells you how to make the check use another theater, for example the TUG 3.9 theater.

## What the server needs

1. Put the theater file in `insurgency/scripts/theaters/` of the server folder on the worker. The name is `NAME.theater`. A name has 1 to 64 letters, digits or underscores.
2. Put every file that the theater names with `#base` in the same folder. A `#base` file that is not in that folder is read from `insurgency_misc_dir.vpk`.
3. Make sure that the game version of the server runs the theater. The server must start with the theater and must not print a theater error in its console file.

The check starts each round server with `+mp_theater_override NAME` before the map loads. Without a name, the command line has no such argument, and the stock theater runs.

## What the builder needs

The worker reads the same file to choose the Security class slot for each weapon. It looks in `insurgency/scripts/theaters/NAME.theater` first. It reads `#base` files and missing files from `insurgency_misc_dir.vpk`. If the theater file is not on the worker, the check fails at once with the error `theater file NAME.theater not found`, and Temporal does not retry it.

The builder image does not change. The theater file belongs to the server folder, not to the image, and it is never committed.

## Run the check

Add `"theater": "NAME"` to `options.json` in the upload, or run the gate with `--theater-name NAME`:

```text
python -m mapgen.build.engine_gate --out check-out --theater-name NAME
```

The service stores the name in `request.json` of the build. The golden values in `tests/fixtures/engine_golden.json` come from the stock theater. A named theater can give other values, so compare the results with the theater of that name.

## Measure the damage

Add `"damage": true` to `options.json` to measure the health lost per bullet, with or without `"theater"`. One request then does all the damage runs: the service chooses the weapons and the armour from the theater. It writes the rows to `measure.json` and the comparison with the theater to `theater_compare.json`. Download both from the build. The worker must have the theater, and the check fails at once if it does not. Add `"damage_armour": ["NAME"]` to use named armour items, up to 8, instead of the armour items of the theater. For example:

To measure the effect of the `maxrange` of a weapon on its bullets, name the weapons, the distances and the number of shots. Each weapon is written as `weapon=ammo`, with the ammo name of the theater. Use `"theater"` with the name of the installed TUG theater. `weapon_toz` has a `maxrange` of 1500 units. Add a second shotgun with a longer `maxrange`, for example `weapon_m590` (3000), as the control for spread:

```json
"damage": true,
"damage_weapons": ["weapon_toz=AMMO", "weapon_m590=AMMO"],
"damage_distances": [1400, 1600],
"damage_shots": 10
```

Replace each `AMMO` with the `ammo_type` of the weapon in the theater file. The theater must define the weapon, but its classes do not have to list it. The Security classes of `theater_tug_39_default_checkpoint` list only gear, so a damage check with that theater must name its weapons in `"damage_weapons"`. Without them, the check fails at once. Then download `measure.json` and return the `damage_shots` rows.

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME", "damage": true}
```

For the stock theater, leave out `"theater"`. `weapons` is the table of `tests/fixtures/engine_golden.json`.

## Measure the magazines after each reload

Add `"magazine_sequence"` to `options.json` to log the rounds of each magazine that the puppet carries after each reload. The puppet gets one weapon and plays a pattern of shots and reloads. It plays the pattern once with no upgrade, then once with each upgrade that you name. For example:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME",
 "magazine_sequence": {"weapon": "weapon_m4a1", "upgrades": ["perk_quick_reload"], "pattern": ["fire 5", "reload", "fire 10", "reload"]}}
```

- `weapon` is a weapon name of the theater.
- `upgrades` is a list of up to 7 upgrade names of the theater (the `weapon_upgrades` block). You can leave it out.
- `pattern` is a list of up to 16 entries. `fire N` fires N rounds, from 1 to 200. `reload` presses reload and waits for the end of the reload. You can leave it out. The default is the pattern of the example.

The worker reads the names from the theater that the server plays. If the weapon or an upgrade is not in that theater, the check stops at once with the error `unknown upgrade NAME`. Download `measure.json` from the build. Its `magazine_sequence` rows give, for each reload, the rounds of each carried magazine, the chambered round and the reload time. A weapon whose ammo uses no magazines, such as a revolver, has null in place of the magazine lists.

## Measure a throw after a sprint and the reload of an underbarrel launcher

Add `"measure_steps"` to `options.json` to run one or both of these measurement steps:

- `sprint_release_throw` sprints with a grenade in hand, lets go of sprint, waits from 0 to 0.5 seconds and presses fire one time. The rows tell how long after a sprint the game refuses a throw.
- `underbarrel_reload` fires and reloads the launcher under a rifle. The rows give the reload time of the launcher.

For example:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME",
 "measure_steps": ["sprint_release_throw", "underbarrel_reload"],
 "measure_grenades": ["weapon_m67", "weapon_m84", "weapon_molotov"],
 "measure_weapons": ["weapon_m4a1", "weapon_m16a4", "weapon_akm", "weapon_enfield"]}
```

- `measure_grenades` lists the grenades of the `sprint_release_throw` step, from 1 to 8. This step needs the list.
- `measure_weapons` lists the rifles of the `underbarrel_reload` step. This step needs the list. The four rifles of the example are the only ones that the step knows. They do not have to be in `weapons`.

The worker looks for each name in the theater that the server plays. If a name is not there, the check stops at once with the error `NAME: not in the theater the server plays`. A name in `measure_grenades` must also be a grenade there. If it is not, the error is `NAME: not a grenade in the theater the server plays`. The stock theater has no `weapon_enfield`. If you leave out `"theater"`, remove that rifle from the list.

The check does all its usual runs too. Each grenade adds one run: `sprint-throw-1`, `sprint-throw-2` and so on, in the order of the names. A run takes about 2 minutes for a frag or a stun grenade, and about 5 minutes for a fire grenade. The rifles add one run, `underbarrel`, of about 1 minute.

Download `measure.json` from the build. The results are in its `sprint_release_throw` and `underbarrel_reload` rows. If a try failed, the log of its run (for example `engine-underbarrel.log`) has a `measure_failed` line with the reason.

## Measure the ammunition

Add `"ammo": true` to `options.json` to measure how guns hold and load their rounds:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME", "ammo": true}
```

The weapons and the vest are fixed. The theater must have all of them, and the TUG checkpoint theater does. If a name is not in the theater that the server plays, the check stops at once with the error `the ammunition run needs NAME: not in the theater the server plays`.

The check does all its usual runs too. The option adds one run, `ammo`, of about 4 minutes. This time is an estimate.

Download `measure.json` from the build. Each number has the value of every try (`values`) and the median (`median`). The results are in these rows:

- `ammo_dry`: the number of shots (`shots`) that empty the clip and the chamber of a full gun.
- `ammo_reload`: the time of the reload of that empty gun (`seconds`). `clip_before` and `chambered_before` must be 0.
- `ammo_spares`: the rounds of a shotgun that the puppet buys with the default vest: the tube (`clip`), the chamber (`chambered`) and the reserve (`reserve`).
- `ammo_hold`: a load round by round with the trigger held. `last` is the time of the last round in, `shot` is the time of the first shot, and `after_last` is the time between them. In the rows with `press` = `start`, the puppet holds the trigger from the start of the load. In the rows with `press` = `full`, it holds the trigger from the time that the gun is full. `loaded` is the number of rounds that went in, with the round in the chamber. If the press stopped the load before a round was in, the gun is empty. Then `loaded` is 0, and `shot` is null.
- `ammo_pickup`: a gun that the puppet picks up while it carries only magazines of another gun (`carried`). `loaded` is 1 for a try in which the reload loaded a round, and 0 for the other tries.

If a try failed, `engine-ammo.log` has a `measure_failed` line with the reason. Return the line `measure_ammo_state` or `measure_pickup_no_drop` before it too, and the last `measure_pickup_death` line. They show the state of the gun.

## Measure the slow-down of a hit, the spawn protection and the bot damage

Three more steps of `"measure_steps"` measure combat rules of the game:

- `hit_slow` hits a player one time while it runs, sprints or crouches. The rows give how much the hit slows the player and for how long.
- `spawn_protection` shoots at a player 10 or 31 seconds after its spawn. The rows tell whether the bullet took health.
- `bot_damage` lets one stock Insurgent bot shoot at one Security player, with `bot_damage` at 1, 0.25 and 0. The rows give the health lost for each hit.

One check can do all three:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME",
 "measure_steps": ["hit_slow", "spawn_protection", "bot_damage"],
 "measure_armour": "ins_heavy_armor"}
```

- `weapons` is the table of `tests/fixtures/engine_golden.json`. For the stock theater, leave out `"theater"`.
- `measure_armour` is one `player_gear` name of the theater. The step `hit_slow` needs it, and the other steps do not take it. Use the heavy armor of the Insurgents, because the player that runs is an Insurgent.
- The upload must have the nav mesh of the fixture and its hash file, `fixture_measure.nav` and `fixture_measure.vmf.sha256`. The stock bot needs them.

The check does all its usual runs too. The steps add the runs `hit-slow`, `spawn-protection` and `bot-damage`. The plan gives each run about 1.5 minutes. This time is an estimate.

When the build is complete, download `measure.json` and return these sections:

1. Return `hit_slow`. `lowest` is the lowest speed after the hit as a share of the top speed, and `back` is the seconds until the speed is back.
2. Return `spawn_protection`. If the bullet took health, `hurt` is `yes`. A case with `tries` 0 has no result, because no bullet met the player.
3. Return `bot_damage`, `bot_damage_values` and `bot_damage_victim`. If `is_bot` is `yes`, the game counted the player as a bot and did not apply `bot_damage`. The rows then do not show what `bot_damage` does to a person.
4. Return the rows of the three steps in `steps`. If a step has the status `failed`, also return the `measure_failed` lines of the log of its run, for example `engine-hit-slow.log`.

## Measure the fire of a stock bot

Add `"stock_fire": true` to `options.json` to measure how a stock Insurgent bot aims and fires after it sees a player:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME", "stock_fire": true}
```

The upload must hold the nav mesh of `fixture_measure`, as for the `light` run. The bot plays with the bot settings of our servers. They are in `src/mapgen/build/bot_settings.py`.

The check does all its usual runs too. The option adds one run, `stock-fire`, of about 4 minutes. This time is an estimate. The run does 10 tries at 300, 1000 and 2500 units, in the dark room and in the bright room. The bot cannot walk in a try, so the distance does not change.

Download `measure.json` from the build. Its `stock_fire` section has one row for each room (`light`) and distance (`range`):

- `tries`, `seen` and `fired`: the number of all tries, of tries with a sight of the player, and of tries with a shot.
- `first_shot`: the median time in seconds from the first sight to the first shot.
- `seconds`: for each second after the first sight, the number of shots and hits, and the median `angle`. The angle is the degrees between the bullet and the chest of the player.
- `hits_per_second`: the hits in each second of the 10 seconds after the first sight.
- `burst_shots` and `burst_pause`: the median number of shots in a burst, and the median time in seconds between two bursts.
- `weapons`: the weapons that the bot held. The game chooses them.
- `muzzle_angles` and `lost_lines`: 0 in a good run. If `muzzle_angles` is above 0, that number of angles does not include the recoil. If `lost_lines` is above 0, the log does not have all the shots and hits.

The `stock_fire_settings` section has one row for each bot setting. `asked` is the value of our servers, and `value` is the value that the game had in the run. If `kept` is false in a row, the bot did not play with the value of our servers. The difficulty of the bots (`ins_bot_difficulty`) is 1, which is normal.

If a try failed, `engine-stock-fire.log` has a `measure_failed` line with the reason.

## Measure the movement

Add `"movement": true` to `options.json` to measure how the speed of a player follows the keys:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME", "movement": true}
```

The weapons are fixed: `weapon_m4a1` plays every case, and `weapon_m1014` plays only the stop. If one of them is not in the theater that the server plays, the check stops at once with the error `the movement run needs NAME: not in the theater the server plays`.

The check does all its usual runs too. The option adds one run, `movement`, of about 1 minute. This time is an estimate.

Download `measure.json` from the build. Its `movement` section has one row for each weapon, case and phase. A phase is a part of a case in which the puppet holds the same keys. Each number has the value of every try (`values`) and the median (`median`). Speeds are in units per second, and times are in game seconds from the start of the phase.

| Case and phase | What the puppet does | Numbers to read |
|---|---|---|
| `sights` / `sights` | Runs forward with the sights up | `end_speed` |
| `reload` / `reload` | Runs forward while it reloads | `end_speed` |
| `stop` / `release` | Lets go of forward at full run | `seconds`, `distance` |
| `reversal` / `right` | Steps left at full speed, then presses right | `turn_seconds`, `seconds` |
| `sprint_release` / `run` | Lets go of sprint and holds forward | `start_speed`, `end_speed`, `seconds` |
| `sprint_side` / `sprint_side` | Holds sprint and only a side key | `end_speed` |
| `sprint_back` / `sprint_back` | Holds sprint and only back | `end_speed` |
| `prone` / `prone` | Goes prone with forward held | `prone_seconds`, `distance`, `low_speed`, `end_speed` |
| `crawl_fire` / `fire` | Crawls, then holds fire too | `low_speed`, `shot_seconds`, `shot_speed` |
| `hit` / `leg` and `hit` / `chest` | Takes a bullet in the leg while it runs, then one in the chest | `low_speed`, `seconds`, `end_speed` |

- `end_speed` is the steady speed at the end of the phase, and `low_speed` is the lowest speed of the phase.
- `seconds` and `distance` are the time and the path until the speed is steady. If the speed still changed at the end of the phase, they are null.
- `turn_seconds` is the time until the puppet no longer moves in its old direction.
- If a state held to the end of the phase, its number (`sights` or `reload`) is 1. If `reload` is 0 in the case `reload`, do not use its `end_speed`, because the reload ended too early.

If a try failed, `engine-movement.log` has a `measure_failed` line with the reason. The log also has the position and the velocity of the player for each command (the `measure move` lines).

## Measure how suppression changes the fire of a bot

Suppression is a level from 0 to 100. Each bullet that passes near the head of a player raises it. To measure how it changes the fire of a stock bot, add `"bot_fire": true` to `options.json`:

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME", "bot_fire": true}
```

The bot needs the nav mesh of the fixture. Put `fixture_measure.nav` and `fixture_measure.vmf.sha256` from `tests/fixtures/fixture_measure/` in the upload, as for each check. The gun of the bot (`weapon_akm`) and its difficulty (1, normal) are fixed. The bot plays with the bot settings of our servers, but bot damage stays at the value of the game (1). You do not have to set them. If the theater of the server does not have the gun, the check stops at once. The error is `the bot-fire run needs weapon_akm: not in the theater the server plays`.

The check does all its usual runs too. The option adds one run, `bot-fire`, of about 7 minutes. This time is an estimate.

Download `measure.json` from the build. There is one `bot_fire` row for each distance (500, 1000 and 2000 units) and each suppression level (0, 50 and 100). Each row covers 2 tries of 60 game seconds:

- `per_second`: the shots for each second, with the reloads and the pauses.
- `burst`: the number of bursts (`count`) and their median length in seconds (`seconds`). `shots` and `most` are the median and the largest number of shots in one burst.
- `hit_share`: the share of the shots that hit the puppet.
- `first`: the seconds to the first shot of each try (`values`) and their median (`median`). A try without a shot has null.
- `stance`: the share of the time that the bot stood, crouched or lay prone.
- `difficulty`: the difficulty that the plugin read from the bot.

The `bot_fire_settings` rows give each bot setting: the value that the check asked for (`asked`) and the value that the game had (`value`). The two must be equal. If the game does not have a setting, `value` is null and every try fails with the reason `bot_settings`.

Two values show that the try was correct. `moved` is the farthest that the bot was from its place, in units, and must stay below about 20. `level_low` and `level_high` must stay within 1 of the level of the row.

If a try failed, `engine-bot-fire.log` has a `measure_failed` line with the reason.
