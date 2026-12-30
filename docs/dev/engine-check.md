# The engine check

For: developers who change the puppet plugin, the puppet brain, the measurement code or the builder image.

The engine check runs the measurement puppet and the aim test in the round server. Then it compares the results with the golden values in `tests/fixtures/engine_golden.json`. A golden value is a number (or a fire mode) that the operator confirmed in the engine, and a tolerance. The file holds only these numbers, never engine output.

The build service runs the check (`POST /engine-checks`, see [build-gateway.md](build-gateway.md)). A pull request runs it as a CI stage when the pull request changes what the check tests (see "The CI stage"). The check can run the plugin of your branch: the upload carries its source, and the service compiles it. You can also run the two readers and the comparator on the logs of a measurement run.

## The runs of one check

One round server takes too long to do every measurement. So `mapgen.build.engine_check` splits the check into runs on at most 5 round servers. The round servers play at the same time. With 4 round servers, the engine-check pod used at most about 1.06 GiB of its 2 GiB memory limit. Each round server adds about 215 MiB, so 5 round servers need about 1.3 GiB. These are the runs.

The check as the CI stage runs it has fixed lanes, set by the measured play times. `measure-1` and `measure-2` each have a lane. The other three lanes are `pickup` then `suppression`, `grenade` then `light`, and `aim`, `ladder`, `aim-range` then `fire-control`. The longest of these lanes takes about 320 s. A run that the options add goes to the lane with the least planned time.

- `measure-1` and `measure-2` do the measurement steps: the reloads, the slide and the rack of each weapon. They split the weapons, the jump try, the mantle try and the kit rack try between them, longest first, so each lane has about the same planned time (the cost table in `engine_check.py`). The log prints each step's game time (`phase step` lines).
- `aim` does the aim test: 5 standing rounds for each weapon at 8 views (the yaws 0, 90, 180 and 270, at the pitches 0 and -20). The bullets strike the aim wall, a wall of `fixture_measure` that takes bullet damage. The plugin logs where each bullet strikes it. After it, `aim-range` does the aim-distance test (next section). `fire-control` does the fire-control test, with 2 puppets, after `aim-range` on the same lane. The target of that test is a point on a wall, because coop keeps every puppet on Security.
- `grenade` does the grenade steps (`grenade`, `grenade_cancel` and `grenade_death`) for each throwable of the stock kits: `weapon_anm14`, `weapon_f1`, `weapon_m18`, `weapon_m67`, `weapon_m84` and `weapon_molotov` (`THROWABLES` in `engine_check.py`). It starts 2 puppets, because a death try needs a teammate next to the body. The puppet in the lowest squad slot measures, and the other puppet is the teammate. A one-puppet run uses the same slot, so every run measures with the same kit. Its planned time is the time that a run measured.
- `damage-1`, `damage-2` and so on play only when the options ask for the damage lane (`"damage": true`, see below). Each run sets `mapgen_puppet_measure_steps damage`, `mapgen_puppet_measure_damage` (at most 8 `weapon=ammo` pairs), `mapgen_puppet_measure_armour` and the squad slot of each weapon. The worker reads the pairs from the theater that the server plays: one weapon for each ammo type that has a `damage` curve, the first by name among the weapons that a Security class can carry. A grenade, a rocket or a charge fires no bullet, so its ammo has no `damage` curve and the lane leaves it out. The armour items are the `player_gear` items of the theater that set a hit group factor, or the items of `damage_armour`. A weapon with no positive `rounds_per_minute` in the theater cycles by hand, for example a bolt action or a pump shotgun. Its damage step takes about three times as long as the step of a rifle. The plan puts the pairs into the fewest runs that hold at most 8 pairs and at most `DAMAGE_RUN_SECONDS` (300) planned seconds each. This limit is half of the 600 s limit of a run. Each pair goes to the run with the least planned time, the longest pairs first, so the slow weapons go to different runs. A pair that is longer than the limit by itself gets its own run. The runs then go in turn to the lane with the least planned time. A check takes at most 8 damage runs, 32 pairs and 8 armour items. With `"damage_walls": true`, these runs also set `mapgen_puppet_measure_damage_walls 1` (see "Damage through a wall"). The `damage` and `damage_manual` costs in `STEP_COST_SECONDS` are the measured wall times for one weapon and one armour item, at both distances: `damage` for a weapon with a `rounds_per_minute`, `damage_manual` for a weapon that cycles by hand. Refresh them from the `step_seconds` of the damage runs in the build summary. Use the longest step of each kind.
- `magazine` plays only when the options have `magazine_sequence` (see below). It sets `mapgen_puppet_measure_steps magazine_sequence`, the weapon, the upgrades and the pattern (`mapgen.build.engine_check.MagazineSequence`). The run goes to the lane with the least planned time. Before any server starts, the worker reads the theater that the server plays. If the weapon or an upgrade name is not in that theater, the check stops at once with the error `unknown upgrade NAME`, and Temporal does not retry it. The `magazine_sequence` cost in `STEP_COST_SECONDS` is an estimate for one try.
- `sprint-throw-1`, `sprint-throw-2` and so on, and `underbarrel`, play only for a check with `measure_steps` (see below, `mapgen.build.engine_check.ReloadPressWork`). A sprint-throw run does the `sprint_release_throw` step of one grenade. The step of a fire grenade waits for each fire to burn out, and it can take more than 4 minutes. Two such steps in one run can pass the limit of 600 s. The `underbarrel` run does the `underbarrel_reload` step of every named rifle. The runs go last, each to the lane with the least planned time. Their costs in `STEP_COST_SECONDS` are the longest measured steps.
- With `"ammo": true` in the options (see below), the check also plays `ammo` (`mapgen.build.engine_check.ammo_run`). It does the steps `ammo_dry`, `ammo_hold`, `ammo_spares` and `ammo_pickup` (see `images/builder/sourcemod/README.md`, "Ammunition tries"). The weapons and the vest are the `AMMO_` constants of `engine_check.py`. A teammate drops the guns of the `ammo_pickup` step, so the run starts 2 puppets. The run goes last, to the lane with the least planned time. Its planned time, `AMMO_SECONDS`, is an estimate. No run measured it yet.
- `hit-slow`, `spawn-protection` and `bot-damage` play only for a check with their steps in `measure_steps` (see below, `mapgen.build.engine_check.CombatRuleWork`). Each run does one step (see `images/builder/sourcemod/README.md`, "Combat rule tries"). `hit-slow` starts 1 Security and 1 Insurgent puppet. `spawn-protection` starts 2 Security puppets and 1 Insurgent puppet. `bot-damage` starts 1 puppet and 1 stock Insurgent bot, and it uses the nav mesh of the fixture. The runs go last, each to the lane with the least planned time. Their costs in `STEP_COST_SECONDS` are estimates. No run measured them yet.
- With `"stock_fire": true` in the options (see below), the check also plays `stock-fire` (`mapgen.build.engine_check.stock_fire_run`). It does the `stock_fire` step (see `images/builder/sourcemod/README.md`, "Stock-fire tries") with 1 Insurgent bot and 1 puppet. The run writes the bot settings of our servers (`mapgen.build.bot_settings`) to `addons/sourcemod/data/mapgen_bot_settings.txt` on its round server. It goes after the other runs that a check can ask for, except `movement`, to the lane with the least planned time. Its planned time, `STOCK_FIRE_SECONDS`, is an estimate. No run measured it yet.
- `movement` plays only with the option `"movement": true` (see below, `mapgen.build.engine_check.movement_run`). It does the `movement` step (see `images/builder/sourcemod/README.md`, "Movement tries") with `MOVEMENT_WEAPONS`. A second puppet takes the bullets of the `hit` case, so the run starts 2 puppets. The run goes last, to the lane with the least planned time. Its planned time, `MOVEMENT_SECONDS`, is an estimate. No run measured it yet.
- With `"bot_fire": true` in the options (see below), the check also plays `bot-fire` (`mapgen.build.engine_check.bot_fire_run`). It has 1 stock Insurgent bot (`BOT_FIRE_BOTS`) and 1 puppet, and it does the `bot_fire` step (see `images/builder/sourcemod/README.md`, "Bot-fire tries"). The gun and the difficulty of the bot are `BOT_FIRE_WEAPON` and `BOT_FIRE_DIFFICULTY`. The run also writes the bot settings of our servers to the same file as the `stock-fire` run, without `bot_damage` and `ins_bot_difficulty` (`BOT_FIRE_LEFT_OUT`). The run goes last, to the lane with the least planned time. Its planned time, `BOT_FIRE_SECONDS`, is an estimate. No run measured it yet.
- With `"round_rules": true` in the options (see below), the check plays only `round-rules` (`mapgen.build.engine_check.round_rules_run`) and `counterattack` (`counterattack_run`), each with 6 Security and 2 Insurgent puppets. Its planned time, `ROUND_RULES_SECONDS`, is the sum of the longest tries.
- `ladder` plays after `aim` on the same lane, on a round server of its own. It does the ladder and crouch steps (`ladder`, `ladder_exit`, `crouch` and `crouch_gap`, see `images/builder/sourcemod/README.md`, "Ladder and crouch tries") the `lean` step ("Lean tries" in the same file) and the `hitgroup` step ("Hit-group tries" in the same file). It starts 1 puppet with the kit of the aim-distance weapon. Its planned time is the time that a run measured.
- `pickup` plays on its own round server. It also does the `grenade_bounce` step: `BOUNCE_THROWABLES` thrown onto each floor pad of the fixture and against its wall. A puppet that moves across the throw also throws each of them. The log has one line for each tick of the grenade. It does the pickup and drop steps (`pickup`, `pickup_load`, `drop_life` and `drop_limit`, see `images/builder/sourcemod/README.md`, "Pickup and drop tries"). The teammate drops `weapon_m4a1`, `weapon_ump45` and `weapon_m67` for the puppet, which holds `weapon_m4a1`. The load tries carry the magazines of `weapon_m4a1`, `weapon_m249` and `weapon_ump45`. The drop_life tries watch `weapon_m4a1` and `weapon_m67`. These are `PICKUP_ITEMS`, `PICKUP_HELD`, `PICKUP_CARRIED` and `PICKUP_LIFE` in `engine_check.py`. The run starts 2 puppets, because a teammate dies with each item. Then the run does the `flash` step: it sets off one `grenade_m84` (`FLASHBANG`) at the flashbang point of the fixture for each flash station and view angle, 24 tries (see `images/builder/sourcemod/README.md`, "Flash tries"). The flash step is in this run because this lane is the shortest. After `grenade`, it would make that lane the longest of the check. The planned time is the time that a run measured, plus `FLASH_SECONDS` for the flash step. No run measured the flash step yet.
- `light` plays after `grenade` on the same lane. It is the only run of the gate with a stock bot: 1 Insurgent bot (`LIGHT_BOTS`) and 1 puppet. It does the `light` step (see `images/builder/sourcemod/README.md`, "Light tries"). The gate packs the nav mesh of the fixture and the hash of its VMF from `tests/fixtures/fixture_measure/` into the upload, because the bot needs the nav mesh. The builder puts the nav mesh beside the map only while a run with a stock bot plays. The game adds its own Insurgent bots to every run, and with a nav mesh they hunt and kill the puppet of the other runs. The planned time is `LIGHT_SECONDS`, an estimate. No run measured it yet.
- `suppression` plays after `pickup` on the same lane. It starts 2 puppets and does the `suppression` step with `weapon_m4a1` (`SUPPRESSION_WEAPON`): the rise of the suppression level from one bullet at each miss distance and through a wall, the decay of the level, and the spread at the levels 0, 50 and 100 (see `images/builder/sourcemod/README.md`, "Suppression tries"). The run also holds a puppet at the levels 0, 50 and 100 and reads its sway angle. The planned time is `SUPPRESSION_SECONDS`, 58 s, which a build-service run measured.

A run can also play stock Insurgent bots. Such a run needs the nav mesh of the fixture in the upload, and the nav mesh must come from the same VMF. See [`puppet-protocol.md`](puppet-protocol.md), "Stock bots in a measurement run". A check without such a run does not use the nav mesh.

## The aim-distance test

The aim-distance test checks the aim rule of the puppet brain in the engine. The aim offset is the angle that the brain adds to the view on purpose, so that a puppet misses like a person. The `aim-range` run uses one weapon: the first rifle of the weapon table, or the first weapon if the table has no rifle.

1. The check draws 60 aim offsets for each wall distance: 250, 500, 1000, 2000 and 3000 units. It uses the seeded `AimErrors` of the brain, so the offsets follow `mapgen.sim.limits.aim_spread_at`. The plugin does not have its own copy of the rule. So, if the rule of the brain changes, the check sees it.
2. The run writes the offsets to `addons/sourcemod/data/mapgen_aim_range.txt` on its round server, one `distance yaw pitch` line for each shot.
3. The plugin stands the puppet at the `measure_aim_range` station of `fixture_measure`. For each wall, it turns the view from the centre of the wall by each offset, and fires one shot. It waits 0.5 game seconds between shots, so that the recoil of the last shot is gone. A wall takes more shots than one magazine holds. When the magazine is empty, the plugin fills it again at once and does not reload, because the round server has no call that refills the magazines of a weapon that the plugin gave. If the fill does not hold, the try of that wall fails at once with a `measure_failed` line with the reason `no_refill`. Each bullet on the wall gives one `aim_range` line (see [`puppet-protocol.md`](puppet-protocol.md), "Aim range line").

`aim_range.json` comes only from the `aim-range` run. The engine check runs only the default mode: standing, still, hip fire. For each distance, mode and axis, it holds the spread of the measured angles (`measured_std`), the spread of the measured angle less the drawn offset (`residual_std`), the shot count, and the spread of the offsets that the rule drew for these shots (`aim_std`). A wide offset can miss the wall, so only the offsets of the shots that struck count. If a shot has an offset that the rule did not draw, `aim_std` is the spread of all 60 offsets. It also lists the planned distances.

Each angle is the drawn offset plus the spread of the weapon. So `mapgen.build.aim_range_check` does two comparisons at each distance, on each axis:

- (a) `residual_std` is the spread of the weapon. A mode is a stance, a speed band, the sights and, if the try held one, a suppression level. The spread of a mode has two parts. The angle is the same at every distance. The offset is a distance in units off the line of the shot, so its angle falls as one over the distance. A moving puppet can show an offset when the plugin reads its eye one step away from where the bullet left. On each axis, the check fits `residual_std(d)² = angle² + degrees(offset / d)²` over the distances `d` of the mode. The fit is a least-squares fit, weighted by the shot count. Neither part is less than 0. A mode with one distance has no offset. The check expects the fitted value at each distance.
- (b) `measured_std` is `sqrt(aim_std² + spread²)`, with the spread of (a) at that distance.

The verdict lists the angle and the offset of each mode and axis under `spreads`. The angle is the spread of the mode. For a moving mode, `still_fraction` is its angle divided by the angle of the still mode (speed band 0) with the same weapon, stance, sights and suppression level. A mode with a suppression level also holds `suppression_level`. It is `null` for a still mode and for a moving mode without a still mode.

An `aim_range.json` from an older reader has no mode in its groups. The build service runs the deployed reader, so the check of a branch can get such a file. The check then takes all the shots of a weapon as one mode, and its rows have no stance, speed band or sights.

A comparison passes when the value is inside a chi-square bound for the shot count. This bound is the range that the standard deviation of that many normal shots falls in, 95% of the time. The 95% is for the whole check: the check splits it over its 20 comparisons. So a correct engine fails the check 5% of the time at most. With 60 shots, the bound is about 26% under to 29% over the expected value. A distance with fewer than 30 shots on its wall has no data.

Each `aim_range` line also holds the server tick of the trigger press and of the strike. `aim_range.json` gives the least and the most delay in ticks for each distance (`delay_ticks`). If the delay is the same at 250 and at 3000 units, bullets are hitscan. If it grows with the distance, bullets travel, and the delay and the distance give their speed.

Every run plays at `host_timescale 4`. The plugin measures in game time, so what the engine computes in every tick does not change with the timescale. What the game's own bots decide does change: the game marks the bots that may think once per host frame, and at this timescale a frame holds several ticks. There they think every 6 to 10 ticks, on a server in real time every 6.

Before the round starts, each run sends `log on` and `sv_logecho 1` to the server. The plugin writes its measurement lines only to the game log. Without `log on`, the server drops them. `sv_logecho 1` copies them to the console, which the run reads.

`measure.json` comes from the lines of all runs. `aim.json` comes only from the `aim` run, because the other runs do not fire at fixed views. `aim_range.json` comes only from the `aim-range` run.

The weapons that the check measures, and their weapon classes, are the `weapons` table of `tests/fixtures/engine_golden.json`. The table holds at most 8 weapons, because the `aim` run gives all of them to one round server.

The build service keeps the compiled `fixture_measure` map. It compiles the map again only when the VMF, the `compile-map` script or the patch version of the game client changes.

A run ends at the plugin's last line, `measure_done`. The fire-control test also writes it, after its `fire_control` line and its `step` line. If the test cannot start within 60 game seconds, or a station is missing, its `step` line has the status `failed` and the reason (`fire_control_wait` or `fire_control_stations`), and the run ends. A try that does not end in 180 game seconds fails with the reason `try_timeout`. The plugin then drops the other tries of its step, and the next step starts. If the round ends before the run is done, the next round starts again at the first try of the step that the round end stopped. The plugin does not do the steps that ended again. In measurement mode, the plugin sets the round time (`mp_roundtime`) to 3600 game seconds, so a round does not end on its timer during a run. A run times out when no step ends for 120 seconds (480 game seconds at the timescale of 4), or when the run takes more than 10 minutes in total. A `measure damage` line counts as progress, like a step line, because the damage step of a bolt-action weapon can take longer than 120 seconds. A `measure sprint_release_throw` line counts too, for the step of a fire grenade. The error of a `timeout` names the last step that ended and the last `mapgen_puppet` line of the run. If no step and no measurement puppet line ever came, look for `log on` in the console file of the run. If the plugin has no try to do, because the map has no station or `mapgen_puppet_measure_steps` names no step, it writes `measure_failed` with the reason `no_stations` and ends the run at once. A failed run fails the check, and the summary names it. A run also fails when a step that its `mapgen_puppet_measure_steps` names writes no `step` line. The error is `planned steps wrote no step line:` with the names of the steps. Such a step was not planned by the plugin, so no golden value can show that it is missing. A step with the status `failed` or `skipped` still wrote its line, so it does not fail the run. The other runs still play, and the service writes `measure.json` and `aim.json` from the runs that finished. `measure.json` also gets the measurement lines that a timed-out run wrote before it stopped. So one stalled step does not lose the rows of the steps before it. `aim.json` and `aim_range.json` come only from runs that finished. If the plugin did not kill the measuring puppet and the puppet dies, the plugin writes a `measure_died` line, respawns the puppet and ends the step with the reason `died`. This is also true in a death try, before the plugin kills the puppet. The run then goes on with the next step. A grenade try does not go to its station while a grenade or a fire is near it. It waits for at most 60 game seconds and writes a `measure_clear` line with the time it waited.

## Run the check on the build service

1. Make a tar of the fixture and the weapons table:

   ```text
   mkdir check
   cp tests/fixtures/src/fixture_measure.vmf tests/fixtures/src/fixture_measure.txt check/
   cp tests/fixtures/fixture_measure/fixture_measure.nav tests/fixtures/fixture_measure/fixture_measure.vmf.sha256 check/
   jq '{map_name: "fixture_measure", weapons: .weapons}' tests/fixtures/engine_golden.json > check/options.json
   tar -C check -czf check.tar.gz fixture_measure.vmf fixture_measure.txt fixture_measure.nav fixture_measure.vmf.sha256 options.json
   ```

   The check has a run with a stock bot (`light`, and the optional `bot-damage`, `stock-fire` and `bot-fire`). The service refuses the upload of such a check when the upload has no nav mesh (`fixture_measure.nav`) or no hash of its VMF (`fixture_measure.vmf.sha256`).

2. Send it to the build service. `MAPGEN_BUILD_URL` and `MAPGEN_BUILD_TOKEN` are the variables that `mapgen remote-build` reads:

   ```text
   curl -sS -H "Authorization: Bearer $MAPGEN_BUILD_TOKEN" --data-binary @check.tar.gz "$MAPGEN_BUILD_URL/engine-checks"
   ```

3. Read the build with `GET /builds/<build id>` until its state is `succeeded` or `failed`. Then download `measure.json` and `aim.json`, and compare them with the golden values as in step 3 below.

To play the check with a named theater, add `"theater": "NAME"` to `options.json`. See [the engine check theater page](../admin/engine-check-theater.md).

To measure the health lost per bullet, add `"damage": true` to `options.json`, with the theater that you want measured. The damage rows go into `measure.json`. The worker also reads the theater and writes `theater_compare.json`, the comparison of "The theater comparison" below. The comparison has only the damage rows, the fire cycle and the magazine rows, because the check measures nothing else of the theater. `"damage_armour": ["NAME", ...]` (8 names at most, with `damage`) replaces the armour items of the theater. The request can also choose what the damage lane shoots:

- `"damage_weapons": ["weapon=ammo", ...]` replaces the pairs that the worker takes from the theater. The theater must define each weapon and each ammo. A Security class does not have to list the weapon, because the plugin gives it to the puppet. If the Security classes list no weapon that fires bullets, the worker finds no pairs. The request must then set `damage_weapons`.
- `"damage_distances": [N, ...]` (at most 4, each 1 to 3000 units) replaces the distances 300 and 3000.
- `"damage_shots": N` (1 to 50) makes each try fire `N` shots at the chest, hit or miss. Without it, a try shoots each hit group until it hits it.

Each bullet writes a `damage_shot` line (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines"), and `measure.json` has them as `damage_shots`.

### Damage through a wall

To measure the health that a bullet takes after it goes through a wall, add `"damage_walls": true`. The damage runs then fire only at the three wall stations of `fixture_measure`: one with no wall, one with a wall 4 units thick and one with a wall 12 units thick. The walls have a wood texture, but the game gives them the default material (see [`bullet-penetration.md`](bullet-penetration.md)). The target stands behind the wall, 200 units from the shooter, and wears no armour. For this reason, the service refuses `damage_walls` together with `damage_armour` or `damage_distances`. Each weapon fires 10 shots at each station, or the number in `damage_shots`. This example measures the case "Wall use" of [`bullet-penetration.md`](bullet-penetration.md):

```json
{"map_name": "fixture_measure", "weapons": {...}, "theater": "NAME",
 "damage": true, "damage_walls": true, "damage_weapons": ["WEAPON=545x39"]}
```

Replace `NAME` with the name of the theater, and `WEAPON` with a weapon of that theater that fires `545x39`. When the build is complete, download `measure.json` and read the three rows of `damage_walls`:

- `wall` is the planned thickness of the wall: 0, 4 or 12.
- `thickness` is the thickness that the plugin measured in the map, along the line of the bullet. The line is not level, so the value is a little more than `wall`.
- `gap` is the distance from the eye of the shooter to the wall. It is about 26 units, because a player is 32 units wide and the wall stands 10 units in front of the body. With no wall, it is null.
- `lost` is the median health lost, without a cap. A bullet that the wall stopped counts as 0.
- `hits`, `misses` and `mismatches` count the bullets. A mismatch hit another part of the body than the chest, and `lost` leaves it out.

To get the share of the damage that comes through a wall, divide its `lost` by the `lost` of the row with `wall` 0. If that row has misses, the aim was bad and the other two rows do not show what the wall does. The target is a teammate of the shooter. If the `measure_damage_setup` line in the server log does not have `ff_through_walls=1`, the rows are not valid. The theater comparison does not use these rows, and the golden file has no value for them.

Each weapon then has one more try, at the station with no wall. It measures the shape of a player that a shooter sees from the side. The target lies prone with its left side toward the shooter, and each shot goes at its lower left leg. The body covers this point only in the side view. In the front view, the point is 40 units to the side of the body. Read the row in `damage_sides`:

- `turned` is the angle between the body of the target and the line to the shooter. It must be about 90.
- `hits` counts the shots that hit the target. If `hits` is 0, the side shape of the simulator is wrong or the aim was bad.
- `mismatches` counts the hits on another part of the body than the left leg.
- `lost` is the median health lost, as in `damage_walls`.

If the target does not lie down in 8 game seconds, the try fails with the reason `target_stance`.

To make the hit-group map that the sim loads, run the reader on the `measure.json` of a check with the `hitgroup` step:

```text
python -m mapgen.build.measure_hitgroup measure.json --out hit_groups.json
```

The file has the grid rows and the area of each hit group, for each stance (`stand`, `crouch`, `prone`) and view (`front`, `side`), and its schema version. The same `measure.json` gives the same bytes. The exit code is 1 when the document has no `hitgroup` rows.

To log the rounds of every carried magazine after each reload, add `"magazine_sequence": {"weapon": "weapon_m4a1", "upgrades": ["NAME", ...], "pattern": ["fire 5", "reload", "fire 10", "reload"]}` to `options.json`. `upgrades` (7 at most) and `pattern` (16 entries at most, `fire N` with N from 1 to 200, or `reload`, with at least one `reload`) are optional. The pattern above is the default. The rows go into `magazine_sequence` of `measure.json`.

To set the rounds of light tries, add `"light_rounds": N` to `options.json`, with N from 1 to 30. Each round tries every light room from the near bot station and then from the far one. Without the option, the plugin plays 3 rounds; the gate uses this. The full light measurement uses 30 rounds. One run plays at most 10 rounds (`LIGHT_ROUNDS_PER_RUN`), so that it ends inside the worker's limit of 600 s for a run and inside the plugin's measurement round. More rounds are split as evenly as possible into the runs `light`, `light-2` and `light-3`, each on the lane with the least planned time. Each light try counts as progress, so a run is not stopped when its light step takes longer than `STEP_SECONDS`. All the light rows go into `measure.json`.

To measure the weapon caches, add `"cache": true` to `options.json`. The check then adds one run, `cache-attacker`, with one Security puppet. Only the defending team has caches, and only the explosives and fire of the attackers damage them. Bullets do no damage to a cache. So the check has no run for the defenders and no bullet tries. The run goes on the lane with the least planned time, after the light runs. It does the `cache` step with the sources `CACHE_BLAST` and `CACHE_FIRE` of `engine_check.py`: a frag and an RPG-7 round as blasts, and a molotov and an incendiary as fires (see `images/builder/sourcemod/README.md`, "Cache tries"). The planned time of the run is `CACHE_SECONDS`. No run measured it yet. Without the option, the check has no cache runs.

To measure the spread of a held trigger, add `"burst": true` to `options.json` (see "The burst test"). The check then adds one run, `aim-burst`, on the lane with the least planned time. The run plans `AIM_BURST_SECONDS` (100) seconds for each weapon of `options.json`. A limit of 600 s applies to one run. So name 5 weapons or fewer. No run measured it yet. The option also adds the run `view-kick`, with the fixed weapons `VIEW_KICK_WEAPONS` (see "The view kick test"). The weapons of `options.json` do not change that run.

To measure a throw after a sprint, add `"measure_steps": ["sprint_release_throw"]` to `options.json`. To measure the reload of an underbarrel launcher, name the step `"underbarrel_reload"`. One check can do both. `"measure_grenades"` (1 to 8 throwables) goes with the first step and `"measure_weapons"` with the second. The gateway refuses a step without its list and a list without its step. It also refuses a rifle that is not in `UNDERBARREL_HOSTS`. The plugin skips such a rifle and logs nothing. The worker refuses a name that the theater of the server does not have. It also refuses a grenade name whose `weapon_class` in that theater is not a grenade class. If the explosive of a grenade has an `AreaDamageTime` in the theater, the grenade burns. The plan gives such a grenade more time. [The engine check theater page](../admin/engine-check-theater.md) has an example. The rows go into `sprint_release_throw` and `underbarrel_reload` of `measure.json`.

`"measure_steps"` also takes three combat rule steps:

- `"hit_slow"` measures how a hit in each hit group slows a moving player. It needs `"measure_armour"`, the `player_gear` name of the armor for the armored tries.
- `"spawn_protection"` measures how long a player takes no damage after its spawn.
- `"bot_damage"` measures the damage of a stock bot at the values 1, 0.25 and 0 of `bot_damage`.

A step can use the armor, `weapon_m4a1` or `weapon_m67`. If the theater does not have an item that a step uses, the worker refuses the check. The rows go into the sections with the names of the steps in `measure.json`. The golden file has no values for them. [The engine check theater page](../admin/engine-check-theater.md) has an example.

To measure the rounds and reloads of guns, add `"ammo": true` to `options.json`. If the theater of the server does not have one of the weapons or the vest, the worker refuses the check. The names come from the TUG checkpoint theater, so use the option with that theater. The rows go into `ammo_dry`, `ammo_reload`, `ammo_hold`, `ammo_spares` and `ammo_pickup` of `measure.json`. A document of a check without the option does not have these sections. [The engine check theater page](../admin/engine-check-theater.md) describes the rows.
To measure how the speed of a player follows the keys, add `"movement": true` to `options.json`. If the theater of the server does not have `weapon_m4a1` or `weapon_m1014`, the worker refuses the check. The stock theater does not have the `weapon_m1014`, so this check plays on `theater_tug_39_default_checkpoint`. The rows go into `movement` of `measure.json`. A document of a check without the option does not have this section. [The engine check theater page](../admin/engine-check-theater.md) describes the rows.

To measure how a stock bot aims and fires after it sees a player, add `"stock_fire": true` to `options.json`. The upload must have the nav mesh of the fixture. The rows go into `stock_fire` of `measure.json`, and the values of the bot settings into `stock_fire_settings`. A document of a check without the option does not have these sections. [The engine check theater page](../admin/engine-check-theater.md) describes the rows.
To measure how suppression changes the fire of a stock bot, add `"bot_fire": true` to `options.json`. If the theater of the server does not have the gun of the bot, the worker refuses the check. The rows go into `bot_fire` of `measure.json`, and the bot settings that the game had into `bot_fire_settings`. A document of a check without the option does not have these sections. [The engine check theater page](../admin/engine-check-theater.md) describes the rows.
To measure the capture, respawn and counterattack rules of checkpoint, add `"round_rules": true` to `options.json`. This check plays on another map: put `tests/fixtures/src/fixture_checkpoint.vmf` in the upload under the name `fixture_measure.vmf`, with the map script of the same folder under the name `fixture_measure.txt`. The Insurgents of this check need a nav mesh: add `tests/fixtures/fixture_checkpoint/fixture_checkpoint.nav` as `fixture_measure.nav`, and the output of `sha256sum fixture_measure.vmf` as `fixture_measure.vmf.sha256`. The check does no other run, so the service refuses the other options. The rows go into `round_rules.json`: for each case, one value for each try (see `mapgen.build.round_rules`).

The same request also plays the `counterattack` run. It writes `counterattack.json`: for each case, the number of captures and the number of them that started a counterattack. A run has at most 600 wall seconds, so it holds few tries of each case. For a long series, send `mapgen_counterattack.inc` with other numbers in `CA_TRIES` as part of the upload's plugin. To play the cache case, change the upload's map: replace the capture zone `cap1` of `fixture_checkpoint.vmf` with an `obj_weapon_cache` whose `ControlPoint` is `cp1`. The nav mesh stays valid, but `fixture_measure.vmf.sha256` must hold the hash of the changed file. On a map with a cache, the run plays only the cache case.

## The burst test

The aim-range test fires single shots 0.5 s apart. The burst test holds fire. So the later rounds of a burst show whether recoil widens them. For a puppet it does not: its bullets do not follow the aim punch (see [Who follows the aim punch](../design/game-mechanics.md#who-follows-the-aim-punch)). The test uses the walls of the aim-range test (250, 500, 1000, 2000 and 3000 units).

1. For each weapon and wall, the plugin plays 20 tries (`MEASURE_BURST_TRIES`). Each try settles for 2 game seconds. So the recoil of the try before is gone. Then the puppet stands still and aims at the centre of the wall with no offset. It fires 10 rounds (`MEASURE_BURST_SHOTS`). It presses the trigger each time the weapon is ready. So the rounds follow the weapon's own cycle. Each command has its own random seed, as in the aim-range test.
2. Each impact gives the `aim_range` lines of the aim-range test. Right before them, it gives an `aim_burst` line with the number of the round and the tick (see [`puppet-protocol.md`](puppet-protocol.md), "Burst line").
3. `mapgen.build.aim_burst` writes `aim_burst.json`. For each weapon and distance it holds the sets `burst_1` (round 1), `burst_1_3` (rounds 1 to 3), `burst_1_10` (rounds 1 to 10) and `single`. Each set has `shots`, `rms` and `radius`. `rms` is the root mean square of the angle from the view, in degrees. `radius` is the largest angle: the radius around the view that holds every impact. The `single` set takes the shots of the aim-range run that stand still and fire from the hip. The offset that the check drew is taken off. The service gives the reader the logs of both runs. So `aim_burst.json` of a check with `"burst": true` has all four sets.

To read logs by hand, give the reader the logs in order: `python -m mapgen.build.aim_burst burst.log aim_range.log --out aim_burst.json`.

## The view kick test

Each round that a player fires turns the view up and to the side. This turn is the view kick. The view kick test shows whether a puppet keeps the kick of its own rounds. The aim-burst run cannot show it, because the plugin turns the view back to the wall in each command.

1. The run `view-kick` uses `weapon_m249`, `weapon_m4a1` and `weapon_ump45`. Each weapon plays 20 tries of 10 rounds, as in the burst test, at one wall (`VIEW_KICK_DISTANCE`).
2. The puppet aims at the wall until round 1. After round 1, the plugin starts each command from the view that the game left, as it does for a puppet with no aim target.
3. The plugin logs the view on every tick from round 1 to 0.5 s after round 10 (see [`puppet-protocol.md`](puppet-protocol.md), "View kick lines").
4. `mapgen.build.view_kick` writes `view_kick.json`. The angles are in degrees.

Each entry of `weapons` in `view_kick.json` is for one weapon:

- `tries` and `rounds`: the finished tries and all their rounds. `cut_tries` is the number of tries that a round end stopped. The plugin plays those tries again.
- `climb_per_round`: the mean turn up for each round, without the last round of a try. `side_per_round` is the mean turn to the left. `ticks_between_rounds` is the median.
- `last_round_climb`: the mean turn up after the last round.
- `total_climb`: the mean turn up of a full try. `returned` is how far the view came down again before the end of the try. If the view does not come back, `returned` is 0.
- `ratio_to_vertical`: `climb_per_round` divided by `vertical_mean`. `vertical_mean` is the mean of `recoil_vertical_range` in the theater that the server plays.
- `ratio_to_kick`: `climb_per_round` divided by `kick_mean`. `kick_mean` is the part of `vertical_mean` that turns the view. The other part is the aim punch, which turns only bullets.
- `states`: each stance and each set of fitted upgrades (slot and number) that the tries had when they fired. If the log has no state lines, the list is empty.
- `fake_client`: if the game had the flag `FL_FAKECLIENT` set on the puppet in any tick, the value is `true`.

`missing` lists the weapons without a finished try. If the server has no theater, the two means and the two ratios are `null`.

The table gives the ratios for a puppet that keeps the full kick. They come from a static read of the game libraries and from the recoil values in `kit_values.json`. The stance and the carried weight multiply them, so a measured ratio can differ. If the plugin or the game removes the kick, the ratios are near 0. That was so for every puppet until the plugin turned off the weapon prediction of a puppet while its command runs (`HoldServerKick` in `mapgen_drive.inc`): with it on, the server leaves the kick to the player's client, and a puppet has none.

| Weapon | Ticks between rounds | `ratio_to_kick` | `ratio_to_vertical` |
|---|---|---|---|
| `weapon_m4a1` | 6 | 1.73 | 0.78 |
| `weapon_m249` | 5 | 1.44 | 0.36 |
| `weapon_ump45` | 7 | 1.85 | 0.83 |

## A result of "no effect"

A part, a stance or a flag can be lost before the shot. For example, a try takes the gun away and gives a new one, so an upgrade that was fitted before that is gone. The bare gun then looks like an upgrade without effect. So a result of "no effect" counts only if both points are true:

1. The log shows that the condition was on in the tick of each measured event. For the shots of the wall tries, the plugin writes the `measure_state` line (see [`puppet-protocol.md`](puppet-protocol.md), "Measured state line"). A new step logs the state that it depends on in the same way.
2. The same run has a control that changes the result, measured with the same method.

If one of the two is missing, the ledger row says "not measured".

## The bot flag of the puppets

The game turns the bullets of its own bots by the aim punch, but not the bullets of a puppet. It decides this with `CBasePlayer::IsBot`, which reads the flag `FL_FAKECLIENT` of the player. The simulator trains the bots for the rule of a puppet. So the flag must stay off.

In each round, the plugin asks the game for each living puppet and writes a `bot_flag` line (see [`puppet-protocol.md`](puppet-protocol.md#bot-flag-line)). The check fails, with the status `runs_failed`, in these cases:

- The game takes a puppet for a bot.
- The plugin cannot ask the game.

A log without the line does not fail, because an older plugin does not write it.

## Test the plugin of your branch

The builder image holds a compiled puppet plugin. To test the plugin of your branch instead, add its source to the tar under `plugin/`:

```text
mkdir check/plugin
cp images/builder/sourcemod/*.sp images/builder/sourcemod/*.inc images/builder/sourcemod/*.games.txt check/plugin/
cd check && tar -czf ../check.tar.gz fixture_measure.vmf fixture_measure.txt fixture_measure.nav fixture_measure.vmf.sha256 options.json plugin/*.* && cd ..
```

The tar must hold only files, not the `plugin/` folder entry, so name the files with `plugin/*.*`. The service compiles `plugin/mapgen_puppet.sp` with the `spcomp` of the builder image. Then every run of the check loads that plugin. The gamedata files go into the gamedata folder of SourceMod for this check only. The service does not take a compiled plugin (`.smx`) or an extension (`.so`).

`engine_failed_steps` in `summary.json` has one line for each step with a failed try: its name, how many of its tries failed, and the first reason. The check can still be `succeeded`, so read this list before you use the values.

In `summary.json`, `plugin` is `tar` and `plugin_sha256` is the hash of the source. Without plugin source, `plugin` is `baked`. If the source does not compile, the check fails with `engine_check_failed`. Its `errors` give the first error lines of spcomp, and `plugin-compile.log` holds the full output.

The check does not test a change to the builder image itself, for example a new SourceMod version or a new extension. The service always runs the deployed builder image. A change to the image shows in the check only after its merge and deploy.

## The CI stage

The CI stage is its own PipelineRun, `.tekton/engine-check.yaml`. Its check on the pull request is named `Tekton CI / insurgency-mapgen-engine-check-...`. The stage runs only when the pull request changes one of these files:

- The plugin source in `images/builder/sourcemod/`.
- The fixture: `tests/fixtures/src/fixture_measure.vmf` and `tests/fixtures/src/fixture_measure.txt`.
- The golden values: `tests/fixtures/engine_golden.json`.
- The gate and the modules that it imports: `src/mapgen/build/engine_gate.py`, `golden.py`, `theater_compare.py`, `plugin_source.py` and `remote.py`.
- The stage itself: `.tekton/engine-check.yaml`.

Other pull requests do not start the stage, so they do not wait for it. A pull request from Renovate does not start the stage either, so the token of the build service never goes to third-party code.

The stage runs `python -m mapgen.build.engine_gate` in a plain Python image. Only this step gets the `mapgen-build` secret (`MAPGEN_BUILD_URL` and `MAPGEN_BUILD_TOKEN`). The gate does these steps:

1. It makes the tar of the branch: the fixture, the `weapons` table of the golden file, and the plugin source, as in "Test the plugin of your branch".
2. It sends the tar to the build service and waits for the check, for 7 minutes at most.
3. It downloads `summary.json`, `measure.json` and `aim.json`, and compares them with the golden values of the branch.

The check runs on the build service, not on the CI VMs. It takes about 5 minutes. The stage runs at the same time as the other CI stages, so it adds about that time to a pull request that starts it. The owner's limit is 8 minutes.

The run has three tasks. `clone` gets the branch. `run-gate` runs the gate and saves its exit code, but does not fail with it. If that code is not 0, `engine-check` starts and fails. The log of the gate is in `run-gate`. GitHub shows only which task failed, so this split tells a failed check from a pod that the cluster stopped. If `run-gate` or `clone` fails, the scheduler runs the check again once ([`ci-guard.md`](ci-guard.md), "A deleted pod").

The gate exits with one of these codes:

- 0: the check passed. It is also 0 when the wait ended on a build that had left the queue but was not finished (it is still `running`). The gate then prints `gate timeout: BUILD ID still running after N s (neutral)` and does not read the results, so that run proves nothing either way. It also records the build on the service (see [A check that ends after the wait](#a-check-that-ends-after-the-wait)). Pipelines-as-Code can report a Pipeline only as a success or a failure, so the stage passes and this line is the record. A slow worker start does not send the pull request back to its worker. A build that finishes `failed` still exits 1.
- 1: the check failed, the service did not run the plugin of the branch, or a golden value failed.
- 2: the gate could not use the service (no token, no answer, a refused request).
- 3: the build stayed in the queue for the whole wait (7 minutes). The gate cancels the build and prints `INFRA: build queued: BUILD ID waited N s for a worker`. This is a busy service, not a problem in the branch. The scheduler re-runs the stage on this line once for one commit. If the second run also stays in the queue, the scheduler files or updates one `bug` issue and sends the pull request to its worker ([`ci-guard.md`](ci-guard.md)).
- 4: only with `--read-build`: the build is not finished.

The stage fails in these cases:

- The check failed, for example because the plugin source did not compile. The log gives the errors of the summary.
- The service did not run the plugin of the branch: `plugin` is not `tar`, or `plugin_sha256` is not the hash of the source in the branch.
- A golden value fails, as in "Read the report". The log gives one line for each value, and a line with `FAIL` for each one that fails.

The log shows the seconds after submit at each state change (queue time is the time before `running`). Then it shows the seconds of each phase from `summary.json`: the fixture compile, the plugin compile, and for each run the server start, the play and the total. The runs on different round servers play at the same time, so their times do not add up. For each run it also shows the seconds from the start commands to the plugin's first line and from the last step to the end of the run. The `stop` line gives the seconds from the end of the run until the server process is gone. Last, it shows the download time.

The log also gives the build id and the URL of its files. Download `report.json` and the run logs from there with the token (see [build-gateway.md](build-gateway.md)). The last log line gives the time of the stage.

The stage tests the plugin source, the fixture and the golden values of the branch. It does not test a change to the Python code of the build worker, for example `engine_check.py`, `measure.py` or `aim.py`, or to the builder image. The service always runs the deployed worker. Such a change shows in the check only after its merge and deploy.

### A check that ends after the wait

When the wait ends on a build that still runs, the gate sends the pull request and the commit to the build service. The call is in [build-gateway.md](build-gateway.md#record-a-gate-timeout). The scheduler of the agents reads that record. When the build ends and the check failed, the scheduler reports the failure in an issue ([ci-guard.md](ci-guard.md#engine-checks-that-fail-late)). If the gate cannot send the record, it prints `could not record the timeout` with the error, and the stage still passes. A late failure of that build is then not reported.

To judge a finished build by hand, check out the commit that was tested. Then run the gate in that checkout, with the variables of the build service set:

```text
PYTHONPATH=src python -m mapgen.build.engine_gate --read-build BUILD --out DIRECTORY
```

The gate sends no new check. It downloads the results of `BUILD` into `DIRECTORY`. Then it prints the same lines as the stage and uses the same exit codes.

## Where the time goes

One real check on a builder with these lines (total 404 s from submit to the end; the fixture was cached):

- The service started the work at once: the queue time was 0 s, the setup before the first server was 0.9 s and the finish after the last server was 0.2 s.
- Each run took 6 to 9 s from the server start to the start commands. Then the plugin wrote its first line at once, and its `measure_done` line came at once after the last step. So the lead and tail times are about 0 s. The steps do cover the play time.
- After the last line, the worker sends `quit` and waits. In 6 of 7 runs the server was still there after 30 s, and the worker stopped it. This took 60.5 s in each of the 6 runs. The seventh run took 12.7 s. This is the time that no step covers. The worker now waits 3 s for `quit` and 3 s for `terminate`, then kills the server (`ENGINE_STOP_SECONDS`), because the run is over at the last line and `log off` has closed the logs. The numbers in this list are from before that change.
- The lane with `fire-control` and `pickup` took 274 s: 78.6 s and 195.6 s. Of each run, 60.5 s was the stop. So 121 s of the 274 s is the wait for a server to go.
- The rest of the 404 s, about 130 s, is outside the activity. The summary cannot show it. It is the time between the submit and the start of the activity, and after the end of the activity until the service says `succeeded`. Only the state lines of the log with their times can show it.

## Run the check on a log

You need the game log of a measurement run on `fixture_measure` and the weapon class table that the operator returns with it (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `suppression_sway.WEAPON.LEVEL.median`, `.max` and `.speed`: the sway of a puppet at a held suppression level. `median` is the usual sway angle in degrees, `max` the largest sway angle, and `speed` the median speed of the sway in degrees per second. `median` and `max` are measured for `weapon_m4a1`. `speed` stays `pending`, because the speed changes from 0.1 to 2 degrees a second inside one 6-second try, so one try per level does not give a stable value.
- `sway_crouch.WEAPON.LEVEL.median`: the sway angle of a crouched puppet. The engine check does not measure it. The value is the standing angle times the theater's `sway_radius_crouch_frac`, and it stays `pending`. The simulator's sway is tested against it (`tests/sim/test_suppression.py`).

1. Read the measurement lines:

   ```text
   python -m mapgen.build.measure GAME.log classes.json --out measure.json
   ```

2. If the run held the views of the aim test, read the `wall_hit` lines (see [`puppet-protocol.md`](puppet-protocol.md), "Aim test"):

   ```text
   python -m mapgen.build.aim GAME.log --out aim.json
   ```

3. Compare both with the golden values:

   ```text
   python -m mapgen.build.golden measure.json --aim aim.json --golden tests/fixtures/engine_golden.json --out report.json
   ```

To compare the aim-distance test too, add `--aim-range aim_range.json`. If the check had no cache runs (`options.json` did not have `"cache": true`), add `--without-cache`. Use the `aim_range.json` of the build service: it holds the spread of the rule, which the log does not.

The comparator exits with 0 when the check passes, 1 when it fails, and 2 when it cannot read an input. For each failing value, it writes one line with the name, the result, the expected value and the value it got.

## Read the report

`report.json` has `schema_version` (1), `pass` and `values`. Each entry of `values` has `name`, `status`, `expected`, `tolerance`, `actual` and `result`. The name is a dotted path into `measure.json`:

- `jump_apex`
- `mantle.VARIANT.highest_cleared`
- `fire.WEAPON.cycle_seconds`, `fire.WEAPON.magazine` and `fire.WEAPON.mode`
- `reload.WEAPON.KIND.seconds` and `reload.WEAPON.KIND.clip_after`
- `reload_round.WEAPON.seconds`
- `round_by_round.WEAPON.first_round_seconds`, `round_by_round.WEAPON.round_seconds` and `round_by_round.WEAPON.chamber_seconds`
- `fire_control.shots_in_line`, `fire_control.teammate_hits` and `fire_control.fired_when_clear`: the fire-control test (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines"). The gate is right when the first two are 0 and the last is `yes`. These values count only if the teammate stood in the line of fire in at least one command of the blocked phase (`fire_control.in_line_commands` in `measure.json`).
- `slide.VARIANT.GROUND.WEAPON.distance`, `.seconds`, `.start_speed`, `.end_speed`, `.eye`, `.crouch_eye`, `.stance_end`, `.fires`, `.aims` and `.state`: the slide tries (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `slide_thresholds.sprint.shortest_slid`, `slide_thresholds.sprint.longest_failed`, `slide_thresholds.gap.shortest_slid` and `slide_thresholds.gap.longest_failed`: the shortest sprint and the shortest pause between slides that gave a slide, and the longest ones that did not.
- `rack.WEAPON.SOURCE.VARIANT.ready`, `.shot` and `.first_shot`, `rack_extra.WEAPON.SOURCE.draw_seconds` and `.fire_seconds`, and `rack_kit.SOURCE.KIT.weapons` and `.seconds`: the rack tries (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `grenade.WEAPON.MODE.COOK.from_pin`, `.from_release` and `.distance`, `grenade_fuse.WEAPON.MODE.fuse_seconds` and `.fuse_start`, `grenade_cancel.WEAPON.INPUT.detonated`, `.kept` and `.seconds`, and `grenade_death.WEAPON.dropped`, `.offset`, `.detonate`, `.from_pin`, `.fire` and `.teammate_damage`: the throwable tries. `COOK` is the planned cook in seconds, for example `0.0` (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `door.DOOR.INPUT.opened`, `.open_seconds`, `.pass_seconds`, `.closes` and `.close_seconds`, `door_shot.DOOR.bullets_pass`, and `breakable.TARGET.CAUSE.broke`, `.health` and `.damage`: the door and breakable tries. `DOOR` and `TARGET` are targetnames in `fixture_measure`, `INPUT` is `near`, `bump` or `use`, and `CAUSE` is `bullet` or `explosive` (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `pickup.WEAPON.HELD.picked`, `.longest_picked`, `.shortest_missed`, `.seconds`, `.swapped`, `.slot`, `.clip_kept`, `.reserve` and `.gained`, `pickup_load.WEAPON.CARRIED.loads`, `drop_life.WEAPON.removed` and `.lasted`, and `drop_limit.WEAPON.remaining` and `.capped`: the pickup and drop tries. `WEAPON` is the dropped item, `HELD` the weapon that the puppet held, and `CARRIED` the firearm whose magazines the puppet carried (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `ladder.DIRECTION.speed`, `.mount`, `.dismount`, `.eye_low`, `.eye_high`, `.fires` and `.aims`, `ladder_exit.INPUT.left` and `.speed`, `crouch_eye`, and `crouch_gap.STANCE.lowest_passed` and `.highest_blocked`: the ladder and crouch tries. `DIRECTION` is `up` or `down`, `INPUT` the input that the puppet pressed on the ladder, and `STANCE` the stance number (1 is crouched) (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `light.AREA.STATION.shot_share` (the share of tries with a shot) and `.first_shot`, and `flash.SIGHT.DISTANCE.ANGLE.duration` and `.alpha`: the light and flashbang tries. `AREA` is `dark`, `medium` or `bright`, `STATION` is `near` or `far` (the bot station), `SIGHT` is `clear` or `blocked`, and `DISTANCE` and `ANGLE` are the distance in units and the angle in degrees that the flash line logs, for example `600.0` and `45.0`. The plugin measures them at the blast and rounds them to whole numbers. So a planned angle can read 1 degree less: the golden rows name the angles 44 and 89 where the engine logs them (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `cache_health`, and `cache.TEAM.CAUSE.WEAPON.DISTANCE.lost` and `.destroyed`: the cache tries. `TEAM` is always `attacker`, `CAUSE` is `blast` or `fire`, and `DISTANCE` is the planned distance in units from the cache, for example `300.0` (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `suppression.WEAPON.PATH.DISTANCE.rise`, `suppression_decay.hold` and `.rate`, and `suppression_spread.WEAPON.LEVEL.median` and `.max`: the suppression tries. `PATH` is `open` or `wall`, `DISTANCE` is the miss distance in units, for example `16.0`, and `LEVEL` is the suppression level that the plugin held, for example `50.0` (see [`puppet-protocol.md`](puppet-protocol.md), "Measurement lines").
- `aim_range`: the aim-distance test. It is right when both comparisons pass at every distance and on both axes. If `aim_range.json` has a planned distance with fewer than 30 shots, the result is `no_data`. The report holds each comparison under `aim_range.rows`, and the gate writes a `FAIL aim_range` line for each comparison that failed.
- `aim`: the aim test. It is right when `aim.json` passes. The check plans one group for each weapon and each of the 8 views. If a planned group has no bullet on the aim wall, `aim.json` lists it in `missing` and the result is `no_data`.

The result is one of these:

- `ok`: the value is within the tolerance of the expected value. A fire mode must be equal.
- `mismatch`: the value is outside the tolerance. The check fails.
- `missing`: the results do not have the value. The check fails.
- `pending`: the value is not measured yet. The check does not fail.
- `not_run`: a `cache_health` or `cache.*` value of a check that had no cache runs. The check does not fail. The gate gives this result when the `engine_runs` of `summary.json` have no cache run.
- `not_observed`: a `light.AREA.STATION.first_shot` value has no number because the bot fired in none of the tries of that room and station. The check reports it and does not fail, because a check of 3 tries can have no shot by chance. A room with no light row, or a row with no tries, is `missing`.
- `known_failure`: the value is wrong for a known reason, and it is still wrong. The check does not fail.
- `no_data`: the results have no data for a `known_failure` value, or the aim test has no view. The check fails. A known failure must show its wrong value. Without data, the check cannot see the value become right.
- `teammate_never_in_line`: `measure.json` has a fire-control result, but `in_line_commands` is 0 or missing. Every `fire_control` value has this result, whatever its status, and the check fails. A gate that never holds a shot gives the same counts when the teammate is never in the line.
- `now_passes`: a known failure is now right. The check fails until the golden file marks the value `measured`. After that, the check guards the value.

## Change a golden value

Each entry of `values` in `tests/fixtures/engine_golden.json` has `name` and `status` (`measured`, `pending` or `known_failure`). A `measured` entry also has `expected`, and a number also has `tolerance`. Keep the entries sorted by name.

If your pull request changes the file, write one line in the description for each changed value that says why. For example: "measured for the first time on run X" or "the old value was wrong because Y". Take a new value only from a run that the operator confirmed. Do not take it from the output of the code that you changed.

If you add a weapon to the check, add it to the `weapons` table with its weapon class (`lmg`, `rifle`, `shotgun`, `smg` or `sniper`), and add its values as `pending`.

When a fix makes a known failure right, change its status to `measured` in the same pull request.

## The theater comparison

Where both the theater and the measurement give a value for a weapon, the two must agree. A wrong measurement or a wrong theater reading then shows up. `mapgen.build.theater_compare` does this. It reads a report of `mapgen theater-records` and `measure.json`:

- **Fire cycle.** The theater gives `rounds_per_minute`, so the cycle is `60 / rounds_per_minute` seconds. The measured `fire` cycle must be within 1/64 s of it. The engine rounds the cycle up to whole server ticks (64 per second), so the measured value can be up to one tick above the theater value. The measured cycles are multiples of 1/64 s. Example: 740 rounds per minute is 0.0811 s, and the engine measures 0.0937 s (6 ticks).
- **Magazine capacity.** The theater `ammo_clip/clip_max_rounds` and the measured `magazine` must be equal.
- **Health lost per bullet.** Each `damage` row gives the expected loss: the ammo `damage` curve at the distance (flat before the first point and after the last, linear between), times the ammo hit group factor, times the player hit group factor, times the armour item's hit group factor when the target wore armour. Armour also has a penetration loss (`penetration_power_loss`, 0 when unset). The engine adds it to the penetration value of the bullet, so the loss is also multiplied by the ammo `PenetrationDamage` curve at that value. An empty curve gives 1. If the ammo `PenetrationPower` curve at the distance is not more than the penetration loss, the plate stops the bullet, and the row is `reported`. The loss is capped at 100 health, the health that each spawn sets. The cap comes after all the factors. The engine reports the loss as a whole number: it adds 0.5 to the damage and drops the fraction. The comparison rounds the expected loss the same way, and the measured loss must be within 1 health point of that whole number. The theater does not settle how the hit group factors combine, and this comparison checks it. A row where the curve or a needed factor is unset, or that has no counted try, gets the result `reported`: it shows the measured value and neither passes nor fails. The check covers the rows with no armour for each hit group, and each armour item with the hit groups that it covers, at the near and the far distance. Other rows follow because they use the same curve and the same factors.

A weapon with only one of the two values is not compared for that quantity. The stock theater has no rate of fire for 21 weapons, such as the shotguns and the bolt-action rifles.

Run it on the files of a check:

```text
python -m mapgen.build.theater_compare measure.json theater_records.json --out theater_compare.json
```

The exit code is 1 when a value does not match, and each line names the weapon, the theater value and the measured value. The gate runs the same comparison when you give it `--theater theater_records.json`. CI has no theater report, because the theater is game content, so the CI stage does not run the comparison. The operator runs it on the stock report. The result for each weapon is in `docs/design/game-mechanics.md`.

The `grenade_death.WEAPON.offset` values are noisy: a dropped grenade rolls to a different place on each run. The `expected` value is the median of the offsets seen over several runs, and the `tolerance` is 1.5 times the largest distance from that median, rounded up, but never less than 30.

The `grenade.*.distance` values are not noisy. Every check from 2026-12-09 to 2026-12-17 gave the same distances, on many builders, so each `tolerance` is 0.1, the rounding of the logged value.

These distances depend on the outer size of `fixture_measure`. The compiled map stores its collision shape relative to the center of the outer box of the map. If the outer size changes, the engine rounds each contact in a different way. A grenade that bounces and rolls then stops up to 50 units from its golden distance, even when nothing near its lane changed. The `grenade_bounce.*` values change too: a change of the outer size moved the travel on the pads by up to 82 units, changed two `rebound` values and changed one `settled` value. A new lane must thus go inside the hall. Do not move the outer walls, the floor or the ceiling. A test in `tests/test_fixture_maps.py` fails when the outer size changes.

The `cache.*.lost` values are not noisy on one builder either. Each try gave the same loss in both of its tries, and in two checks on different builders (`sha-acab902eb68c` and `sha-37ec932365e4`), so each `tolerance` is 0.1, the rounding of the logged value. `cache.*.destroyed` and `cache_health` must be equal. The rows of a try whose damage never reached the cache (the probe line has `hits=0`, or the explosive never went off) stay `pending`, because a loss of 0 there is not a measurement. The gate does not ask for the cache runs, so its report gives these rows the result `not_run`. Only a manual check with `"cache": true` compares them.

The molotov lands at 461.8 units in all three modes. The throw lane is clear: the throws start at `measure_slide` and go along +x, and the floor, the ceiling (400 units up) and the walls (the nearest is 2784 units ahead) leave nothing in the way at 461.8. So the lane does not cap the distance. The molotov goes off on its first impact, so the distance is the distance of that impact.

The `suppression*` values come from one suppression run on builder `sha-26bb905762d8`. All three tries of each rise and of the decay gave the same value, so the rise and `rate` tolerances are 0.1. The `hold` tolerance is 0.016 s, one tick. The rises follow the falloff in [`game-mechanics.md`](../design/game-mechanics.md), "Suppression in the server library". The spread is 0.0342 degrees for every shot at the levels 0, 50 and 100, and its tolerance is 0.001. The spread does not change with the level because the spread code of the server does not read the level. Only the sway reads it.

The `light.*` values come from two 30-round light runs of the same builder (`sha-5a05a30b2528`), pooled to 60 tries per room and station. The second run swapped the nav light values of the dark and the bright room, and the order of the rooms stayed the same: light has no measured effect on the time of a stock bot to its first shot, so the rows are keyed by room. `first_shot` is the median over the tries with a shot. The check compares the median of its own 3 tries, so the tolerance covers that median and not one try: it is the smallest step of 0.5 s for which at most 0.2 % of the checks fail, found by enumerating every draw of 3 from the 60 pooled tries. A check plays 3 rounds, so a room has 3 tries and a share of 0 or 1 is possible: the `shot_share` tolerance reaches both. The `reason` of each row gives its setup. A check in which a room has no shot has no `first_shot` for it, and the check reports it as `not_observed` and does not fail on it.
