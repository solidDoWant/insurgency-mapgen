# Mechanics ledger

For: people who change the simulator. You know Python and this repository.

This page is made from `src/mapgen/sim/ledger.yaml` by `scripts/docs/generate-reference.sh`. Do not edit it by hand. `tests/sim/test_ledger.py` checks the rows.

Each row is one game rule. `source` says where the value comes from: `theater`, `engine`, `measured`, `human_trace`, `derived`, `model_choice`, `placeholder` or `not_modelled`. A row that is a placeholder, a model choice or not modelled names the issue or owner comment that settles it. A row that the simulator plays in more than one place is listed in `KNOWN_DUPLICATES` with the issue that removes the copy. `engine_check` is the test that compares the simulator with `tests/fixtures/engine_golden.json`. `parity_case` is the case of `tests/sim/test_parity_guard.py` that plays the rule at each level. A rule that more than one level plays names a case, or `unguarded`. Where the simulator disagrees with a measurement, the row holds the measured value, and `owner` is the issue that fixes it.

| Id | Rule | Source | Value | Implemented at | Engine check | Parity case | Used by | Owner |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `move.speed.run` | A standing player at the run gait goes at the theater run speed. | theater | 170 units/s (player `speed/speed_run`) | `mapgen.sim.movement.RUN_SPEED` | none | none | `movement`, `level0` | #50 |
| `move.speed.sprint` | A sprinting player goes at the theater sprint speed. It is the fastest speed a bot can ask for. | theater | 288 units/s (player `speed/speed_sprint`) | `mapgen.sim.limits.MAX_SPEED` | none | none | `movement`, `level0` | #50 |
| `move.speed.walk` | A player at the walk gait goes at the theater walk speed. | theater | 80 units/s (player `speed/speed_walk`) | `mapgen.sim.movement.WALK_SPEED` | none | none | `movement`, `level0` | #50 |
| `move.speed.crouch` | A crouched player runs at the theater crouch run speed. It cannot go faster. | theater | 108 units/s (player `speed/speed_crouch_run`) | `mapgen.sim.jaxmotor.limit_speed` | none | none | `movement`, `level0` | #50 |
| `move.speed.side_back` | A step to the side or backward is slower than a step forward, by a fraction of the speed. | measured | theater side 0.60 and back 0.65. The engine measured a different pair. | `mapgen.sim.jaxmotor.limit_speed` | none | none | `movement`, `level0` | #3923 |
| `move.weight` | Kit weight changes acceleration and friction a little. | placeholder | weight tables of the theater, played only behind the `weight_motion` switch, which is off | none | none | none | `level0` | #3921 |
| `stance.eye.stand` | The eye of a standing player is at a fixed height above the feet. | theater | 64 units | `mapgen.sim.jaxmotor.STAND_EYE_HEIGHT` | none | none | `sight`, `level0` | #50 |
| `stance.eye.crouch` | The eye of a crouched player, and of a player in a slide, is at the measured crouch height. | measured | 44 units | `mapgen.sim.jaxmotor.CROUCH_EYE_HEIGHT` | tests/sim/test_ladder_values.py::test_crouch_eye_height_is_the_measured_one | none | `sight`, `level0` | #50 |
| `stance.eye.change` | The eye moves between the standing and the crouched height in the measured number of ticks. | measured | ticks from `engine_golden.json` at 64 ticks/s | `mapgen.sim.jaxmotor.next_eye` | tests/sim/test_engine_value_checks.py::test_the_eye_takes_the_measured_ticks_to_lower_and_to_rise | none | `sight`, `level0` | #50 |
| `stance.lean.offset` | A lean moves the shot start and the head box by the measured offsets, by stance. | measured | shot start 14 left and 27 right standing | `mapgen.sim.jaxmotor.lean_shot_offset` | none | none | `level0` | #50 |
| `stance.lean.time` | A full lean takes the measured number of ticks. | measured | 17 ticks at 64 ticks/s | `mapgen.sim.jaxmotor.next_lean` | tests/sim/test_engine_value_checks.py::test_a_lean_reaches_full_in_the_measured_ticks_and_not_before | none | `level0` | #50 |
| `stance.slide` | A sprint followed by crouch slides a measured distance and cannot fire. | measured | 136.7 units in 0.531 s | `mapgen.sim.jaxmotor.slide_distance` | tests/sim/test_engine_value_checks.py::test_a_slide_covers_the_measured_distance_in_the_measured_seconds | none | `level0` | #50 |
| `fall.damage.speed` | A player that lands faster than the safe speed loses health in proportion. The fatal speed takes all of it. | engine | safe 560 units/s, fatal 720 units/s, gravity 800 units/s^2 | `mapgen.sim.hullfield.fall_damage` | tests/sim/test_hullfall.py::test_fall_damage_is_the_engines_share_of_a_full_health_above_the_safe_speed | none | `movement`, `level0` | #50 |
| `fall.damage.drop` | A drop of a stair step or less costs nothing. A higher drop costs the damage of its contact speed. | derived | step 18 units, contact speed sqrt(2 * gravity * drop) | `mapgen.sim.hullfield.drop_damage` | tests/sim/test_hullfall.py::test_a_drop_of_a_step_is_walked_without_falling | drop_damage | `movement`, `level0`, `level1` | #50 |
| `fall.time` | A fall takes the time its height takes under gravity, and the player lands at the contact speed. | derived | gravity 800 units/s^2 | `mapgen.sim.hullfield.fall_step` | tests/sim/test_hullfall.py::test_a_fall_lands_at_the_speed_of_contact_whatever_the_step | none | `movement`, `level0` | #50 |
| `ladder.climb_speed` | A player climbs a ladder at the engine climb speed, up and down. | measured | 120 units/s (119.95 up, 119.20 down) | `mapgen.sim.level0env.ladder_seconds` | tests/sim/test_ladder_values.py::test_ladder_values_are_the_measured_ones | none | `movement`, `level0` | #50 |
| `ladder.mount_dismount` | Getting on and off a ladder takes the measured time, by direction. | measured | mount 0.312 s up, 0.718 s down, dismount 0.281 s up, 0 s down | `mapgen.sim.level0env.ladder_steps`, `mapgen.sim.jaxbatch.JaxPolicies._walk` | tests/sim/test_ladder_values.py::test_a_climb_waits_for_the_measured_mount_time | ladder_climb_steps | `movement`, `level0`, `level2` | #3865 |
| `ladder.mount_angle` | If a standing player on the ground faces the ladder within 60 degrees, it can mount the ladder. Otherwise it cannot. | engine | ladder_mountdot 0.5 | `mapgen.sim.level0env.MOUNT_COSINE` | none | none | `movement`, `level0` | #50 |
| `ladder.eye_height` | The eye of a player on a ladder is 69 units above the feet for the whole climb. | measured | 69 units, but the simulator reads the stance eye height instead | `mapgen.sim.jaxmotor.next_eye` | none | none | `sight`, `level0` | #3922 |
| `ladder.fire` | A player on a ladder cannot fire. | measured | cannot fire, but the simulator allows it (`CAN_SHOOT` is true) | `mapgen.sim.ladders.CAN_SHOOT` | none | none | `level0` | #3922 |
| `view.pitch_clamp` | The game keeps the view pitch within 89 degrees up or down and wraps the yaw. | engine | +-89 degrees | `mapgen.sim.jaxmotor.clamp_view` | none | none | `level0` | #50 |
| `view.turn_limit` | The view turns at most a cap times a theater fraction per second, by state (sprint, lean, crawl). | model_choice | cap 180 degrees/s times the theater fraction (sprint 0.85, lean 0.95, crawl 0.5) | `mapgen.sim.jaxmotor.view_limit` | tests/sim/test_turning.py::test_a_state_with_a_fraction_gets_the_cap_times_the_fraction | none | `level0` | #3921 |
| `move.mantle` | The game has no mantle or vault. A jump clears a ledge of at most 48 units. | not_modelled | standing jump apex 49.75 units, highest ledge 48 units | none | none | none | none | #3921 |
| `view.turn_rate.human` | People turn the view no faster than a cap on each axis. The cap is the 99th percentile of the faster view axis. | human_trace | 580 degrees/s. It is the 99th percentile of 24.3 million samples of 752 rounds (rifle 566, machine gun 560). The 90th percentile is 106. Only `MAPGEN_HUMAN_LIMITS=turn` plays it. The default is 360. | `mapgen.sim.settings.MEASURED_TURN_RATE` | none | none | `level0` | #2995 |
| `aim.error.human` | The aim error of a shot is an angle plus a small offset in units at the target. It has a heavy tail and is cut off at 30 degrees. | human_trace | Sideways: angle 2.63 degrees, offset 17.5 units. Vertical: angle 0.57 times that, offset 10.75 units. The draw is Student-t with 3.25 degrees of freedom. It is fitted to the miss of all shots of 752 rounds. Rifle sideways p50 is 17.3, 28.7 and 50.1 units at 250, 750 and 1,500 units. The p90 is 44.0, 87.1 and 177 units. Only `MAPGEN_HUMAN_LIMITS=aim` plays it. The default angle is 1.5. | `mapgen.sim.limits.aim_spread_at` | none | none | `level0` | #2995 |
| `aim.reaction_time` | A bot turns toward a new aim target after a reaction time. | placeholder | 0.3 s, in the 0.15 to 0.6 s range that training samples. A trace has no map. So the time from an enemy coming into sight cannot be measured. | `mapgen.sim.limits.MIN_REACTION` | none | none | `level0` | #2995 |
| `aim.tracking_lag` | A bot aims at where a moving target was a short time ago. | placeholder | 0.1 s. A hit on a moving enemy cannot separate the lag from the aim error, so it is not measured. | `mapgen.sim.settings.Level0Knobs` | none | none | `level0` | #2995 |
| `sight.fog` | The chance to see a target falls with the fog on the line of sight, and a target at the fog end is never seen. The game's own bots ignore fog. | model_choice | chance 1 - max_density * ramp(distance) from the master `env_fog_controller`, 0 from its end. A map without a fog controller has no fog rule. | `mapgen.sim.fogsight.see_chance` | none | unguarded | `sight`, `level0`, `level1` | #3921 |
| `sight.fire_through_smoke` | A fire seen through a smoke cloud on the sight line is seen with a chance that falls with distance. | placeholder | 0.9 at 400 units or less, 0.5 at 1,000 units or more, a straight line between. It is from one capture at 720p on a night map. | `mapgen.sim.level1env.smoked_fire_seen_chance` | none | none | `level1` | #3921 |
| `sight.flames_block` | Flames between the viewer and a target block the line, as an opaque volume over the burn radius. | placeholder | volume 72 units tall (`FLAME_HEIGHT`). The height is not measured. | `mapgen.sim.firesight.FLAME_HEIGHT` | none | none | `sight`, `level1` | #3921 |
| `sight.concealment` | Smoke and foliage hide a target without blocking sight. They widen the position error and make a miss more likely, by the depth of the line inside them. | placeholder | 0.25 units of position error per unit of depth, miss rate 0.004 per unit of depth, a moving target hidden by 0.5 of the depth. All interim. Method: a person marks a target behind smoke at several depths. | `mapgen.sim.settings.Concealment` | none | none | `level1` | #3921 |
| `sight.position_noise` | A player's idea of where a seen enemy or a seen shot is has an error that grows with the range. A seen shot's time is also off a little. | placeholder | Standard deviation 4 units plus 0.02 units per unit of range. A seen shot's time is off by 0.1 s. Add 20 units per second since the enemy was last seen. Measurement, in an owner session: a person marks a bot at 200, 600, 1,200 and 2,400 units, 5 to 10 marks each. The person also marks seen impacts with a time key. Geometry: about 0.09 degrees per pixel at the screen centre at 1,280 px, with an assumed 90 degree field of view. | `mapgen.sim.settings.PositionNoise` | none | none | `level1` | #3921 |
| `sight.enemy_memory` | A bot remembers where it last saw an enemy for a limited time, then forgets it. | placeholder | 30 s | `mapgen.sim.sightings.KNOWN_ENEMY_MAX_AGE` | none | none | `level1` | #3921 |
| `sight.enemy_fov` | Sight of an enemy has no field of view. If the line is clear, a bot sees an enemy behind it. | not_modelled | the game's view cone is not played for enemy sight | none | none | none | `level1` | #3921 |
| `sight.darkness` | Darkness and night vision do not change what a bot sees. | not_modelled | no light level and no night vision | none | none | none | `level1` | #3921 |
| `sound.landing` | A grenade landing is heard inside a hearing range that depends on its sound level. | placeholder | 90 dB (`LANDING_DB`) for every landing | `mapgen.sim.grenadeperception.LANDING_DB` | none | none | `level1` | #3921 |
| `sound.footsteps` | A bot does not hear footsteps. | not_modelled | no footstep sound | none | none | none | `level1` | #3921 |
| `door.blocks` | A closed `func_door` and `prop_door_rotating` block players. A Starts-Open `func_door` stands moved along `movedir` by its size. | measured | found in the game (build `build-01M9EZNBFRP056K3G124SAVE1M`) | `mapgen.sim.doors.apply_doors` | none | unguarded | `level0`, `level1` | #3925 |
| `door.times` | A door opens and closes in a time, and a player opens it by touch or by use. | engine | touch: open 1.20 s, pass 1.46 s, closes after 3.63 s. Use: open 0.92 s, pass 1.31 s, closes after 3.91 s. Each crossing pays open plus pass, because the door closes again. | `mapgen.sim.doors.DOOR_TIMES` | none | none | `level1` | #3925 |
| `collision.breakable` | A `func_breakable` and `func_breakable_surf` block players until shots break them. Nothing breaks in the simulator, so they stay solid. | measured | found in the game: they break. The simulator keeps them solid. | `mapgen.geometry.collision.SOLID_BRUSH_ENTITIES` | none | none | `level0` | #3921 |
| `collision.wall_toggle` | A `func_wall_toggle` stays where it was compiled. | measured | found in the game | `mapgen.geometry.collision.SOLID_BRUSH_ENTITIES` | none | none | `level0` | #50 |
| `collision.clip` | A `func_clip_vphysics` lets players and bullets through. A player clip blocks players and lets bullets through. | measured | found in the game. The no-hull and player-clip path exists behind `MAPGEN_HONOUR_NO_HULL` and is off by default. | `mapgen.sim.hullfield.honour_no_hull_setting` | none | none | `level0` | #3921 |
| `collision.glass` | Intact glass is see-through in the game, and breaking it is loud. The simulator blocks sight, movement and shots with intact glass at level 0. At level 1 it does so with `glass_blocks`. | measured | the game: see-through until broken. The simulator: blocks, and nothing breaks. | `mapgen.sim.doors.DoorFeatures` | none | unguarded | `level0`, `level1` | #3921 |
| `collision.team_blockers` | Team blocker brushes do not stop a player of the other team. | not_modelled | no team blocker brush | none | none | none | `level0` | #3921 |
| `collision.destructible_cover` | Destructible cover does not break. | not_modelled | cover is solid for the whole round | none | none | none | `level0` | #3921 |
| `round.cache_destroy` | An attacker must stay at a cache for a fixed time to destroy it. With no attacker there, the time restarts. | model_choice | 5 s | `mapgen.sim.settings.GameSettings` | none | unguarded | `level0`, `level2` | #3921 |
| `round.counterattack` | A counterattack gives the defenders a clock after the point is taken, with its own capture speed. | model_choice | clock from `counterattack_clock`, capture speedup in `counterattack_capture_speedup` | `mapgen.sim.checkpoint.counterattack_clock` | none | none | `level2` | #3921 |
| `round.capture_progress` | A point is captured by the attackers on it, at a speed that rises with their number. | measured | progress holds with no attacker in the zone (mp_cp_deteriorate_time 0). The cache timer restarts. | `mapgen.sim.checkpoint.capture_seconds` | none | unguarded | `level0`, `level2` | #3925 |
| `round.preround` | The game freezes players for a time before the round starts. | not_modelled | the round starts after the freeze and the freeze is not played | none | none | none | `level2` | #3921 |
| `round.owner_respawn` | The owner plugin respawns defenders from a shared pool of lives, with its own placement retries. | not_modelled | details of the plugin are not all played | none | none | none | `level2` | #3921 |
| `settings.ranges` | Each game setting has a low, a centre and a high value, and the ends of the range are not all tied to a source. | placeholder | ends of `SETTING_RANGES` are model choices, except where a stock server value is cited | `mapgen.sim.settings.SETTING_RANGES` | none | unguarded | `level1`, `level2` | #3921 |
| `latency.order` | An order of level 1 reaches level 0 after a delay. | placeholder | 0.0625 s. It is called the measured live delay, but the source is not cited. | `mapgen.sim.level1env.Level1Env` | none | none | `level1` | #3921 |
| `perception.hit_flash` | A player that is hit sees a full-screen colour flash. It starts within 40 ms, fades in about 0.5 s and is the same size for 5 to 50 damage. | measured | 40 ms start, 0.5 s fade. The level-1 curriculum page still says this line is pending. | `mapgen.sim.settings.HealthNoise` | none | none | `level1` | #3953 |
| `perception.hit_marks` | Radial damage markers last a time, and the attack waypoint lasts longer. | measured | markers 15 s, attack waypoint 10 s | none | none | none | `level1` | #3921 |
| `perception.low_health` | A low-health cue is not shown, because none is measured. | not_modelled | no cue. The measurement is in the issue on the low-health cue. | `mapgen.sim.settings.HealthNoise` | none | none | `level1` | #3368 |
| `perception.team_channels` | A player learns of teammates only through channels, each with its own refresh, delay and noise. | placeholder | values in `CHANNELS`. All are interim until the in-game check. Unmeasured: the shooter's hit cue, the kill feed, the wave counter, a seen reload and teammate markers. Method: a server plugin logs `player_hurt` with the hitgroup. A second client tests `mp_friendlyfire`. Audio goes through a PulseAudio null sink. First re-apply the client pod from `spikes/k8s/client-pod.yaml`. | `mapgen.sim.teamchannels.CHANNELS` | none | none | `level1` | #3921 |
| `w1.fire_cycle` | A living agent with a round in its clip and no reload under way fires while it holds the trigger. Rounds follow one fire cycle apart, and several can leave in one 0.1 s tick. | placeholder | Theater: cycle = 60 / rounds per minute. Measured in the game for bolt, pump and round-by-round guns. The theater cycle of `weapon_doi2ins_m1897` is 0.06 s against 0.7794 s measured, so production, which feeds theater values, plays a wrong cycle for it. | `mapgen.sim.jaxguns.gun_tick` | none | unguarded | `level0`, `level1`, `level2` | #3703 |
| `w2.fire_modes` | A weapon fires semi, full or burst. With the fire-mode switch on, level 0 lets the learner choose burst on a weapon that has it. Levels 1 and 2 have no fire mode. The game fires one round per press for a semi-only weapon. | model_choice | level 0 switch `fire_mode` is off by default. A held trigger fires every cycle for a semi-only weapon today. One round per press is the game's rule. | `mapgen.sim.level0guns.tick`, `mapgen.sim.jaxbatch.JaxBatch` | none | unguarded | `level0`, `level1`, `level2` | #3927 |
| `w3.burst_fire` | A trigger pull starts a burst of rounds one cycle apart, then a wait before the next burst. | engine | 2 extra rounds and 0.1 s delay by default. Only level 0 fires bursts. Burst against single-shot impact spread is not measured. | `mapgen.sim.jaxguns._burst_trigger`, `mapgen.sim.level0guns.observe_burst` | none | unguarded | `level0`, `level1`, `level2` | #3927 |
| `w4.weapon_lowering` | The weapon is lowered while sprinting, sliding or with a wall within reach, and it cannot fire until it is raised. | measured | raise time 0.2 s. The game also lowers it on a jump, a prone change and a crawl. The simulator does not. | `mapgen.sim.jaxmotor.motor_step` | none | none | `level0` | #3921 |
| `w5.spread_cone` | Each round leaves the view by a random angle inside the weapon's spread cone. | theater | Level 0: a uniform disc with the theater spread of every weapon. Levels 1 and 2: a normal draw, with the default spread unless `weapon_spread` is on, and then only 6 measured weapons. | `mapgen.sim.level0recoil.spread_offset`, `mapgen.sim.jaxbullets.BulletHits` | none | unguarded | `level0`, `level1` | #3928 |
| `w6.spread_factor` | The spread factor, which the game scales by stance, speed, spray and sights, is 1. | engine | 1. The stock and TUG 3.9 theaters set none of the spread or spray keys or curves (static read of the game libraries). | `mapgen.sim.level0recoil.spread_factor` | none | none | `level0` | #3585 |
| `w6.client_sway` | Client-side sway and free aim widen a person's shots. Puppets have neither. | not_modelled | no sway or free-aim term in any bullet. Engine check: the burst-versus-single-shot measurement on #3585 (the checker takes only a test id, so the column says none). | none | none | none | `level0` | #3585 |
| `w7.recoil_view_kick` | Each round kicks the view up and sideways by a random draw from the weapon's ranges. | theater | theater recoil ranges. Level 0 only. Under the level 0 hook the motor gets no recoil punch. | `mapgen.sim.level0recoil.after_shots` | none | none | `level0` | #3928 |
| `w8.recoil_aim_punch` | Part of the vertical kick becomes an aim punch that moves the next bullets, not the view. It decays over time. | theater | theater recoil values. Level 0 only. | `mapgen.sim.level0recoil.after_shots` | none | none | `level0` | #3928 |
| `w9.recoil_scale` | Carried weight, stance, movement and lean scale each round's kick. | theater | theater `Recoil*FracByWeight` curves, played only behind `recoil_by_weight`. The learner has no bipod, sights, prone stance or stamina, so those parts are 1. | `mapgen.sim.level0recoil.recoil_scale` | none | none | `level0` | #3928 |
| `w10.view_return` | The view returns toward its start after the kick. | not_modelled | the view does not return. Level 0 only. | none | none | none | `level0` | #3921 |
| `w11.magazines` | A gun has a clip with a chambered round and a list of carried magazines with the rounds in each. | theater | theater clip size and defaults. The magazine choice is measured. | `mapgen.sim.jaxguns.gun_state` | none | unguarded | `level0`, `level1`, `level2` | #3921 |
| `w12.ammo_count_noise` | A player sees an estimate of its round count, not the true clip. Each round fired adds a random error, and a reload gives the true count. | placeholder | shot 0.1, under fire 0.2, per burst round 0.01, all interim until calibration fits them. Level 0 sets the under-fire part to 0 and the batch uses 0.2. | `mapgen.sim.jaxguns._estimate_after`, `mapgen.sim.level0guns._NOISE` | none | unguarded | `level0`, `level1`, `level2` | #3927 |
| `w13.reload_time` | A reload is empty or tactical, each with its own measured time, and the magazine swaps at its end. | placeholder | measured table of 76 weapons at 1/64 s. A weapon with no measurement takes the values of a stand-in weapon of its class (see `weapon_stats.INTERIM_STAND_INS`). 28 weapons have an empty reload equal to the tactical one. | `mapgen.sim.jaxguns.GunTables` | none | unguarded | `level0`, `level1`, `level2` | #3781 |
| `w14.reload_start` | An agent starts a reload by asking for it. In the game, a player with an empty magazine presses reload. Nothing reloads by itself. | model_choice | level 0: only the learner's own empty reload. Scripted teams in the batch (so level 2): own empty and own idle tactical reloads. The three settings disagree with each other and with the game. | `mapgen.sim.level0guns.tick`, `mapgen.sim.jaxbatch.JaxBatch` | none | unguarded | `level0`, `level1`, `level2` | #3927 |
| `w15.round_by_round_reload` | A tube or bolt gun loads a first round, then one round per interval, then a chamber time. A fire press ends the load after an interrupt time. | measured | measured in the game for the shotguns and bolt rifles. Unmeasured ones are left out of the level 0 draw. | `mapgen.sim.jaxguns.gun_tick` | tests/sim/test_engine_value_checks.py::test_a_round_by_round_gun_loads_its_rounds_at_the_measured_times | unguarded | `level0`, `level1`, `level2` | #3921 |
| `w16.reload_cancel` | A weapon switch, a throw or a pickup stops a reload. A throw loads no rounds. | model_choice | 35 rows of the level 0 order table. The measurement source of each row is not checked. | `mapgen.sim.level0order.ROW_RULES` | none | none | `level0` | #3921 |
| `w17.racking` | A gun waits its rack time before its first shot after a spawn, a respawn or a resupply. A switch to an unracked gun waits it too. | measured | measured rack times. Level 0 with the weapon draw (on in the trainer settings) plays it. Levels 1 and 2 never pass `racking`. | `mapgen.sim.jaxguns.racking_now`, `mapgen.sim.level0weapons.rack_seconds` | tests/sim/test_jax_racking.py::test_the_rack_times_of_the_golden_weapons_are_their_measured_ready_times_after_a_give_and_a_resupply | unguarded | `level0`, `level1`, `level2` | #3927 |
| `w18.weapon_switch` | A weapon switch waits the holster time of the old gun and the draw time of the new one, and stops a reload. | placeholder | measured draw and holster tables. A weapon with none takes `DRAW_SECONDS` 0.7187 s, the m4a1 draw, as a stand-in. | `mapgen.sim.jaxguns.switch_guns` | none | unguarded | `level0`, `level1` | #3703 |
| `w19.draw_after_throw` | After a throw the gun can fire again only once it is drawn. | placeholder | `DRAW_SECONDS` 0.7187 s, the m4a1 value, for every weapon. | `mapgen.sim.level0order.DRAW_SECONDS` | none | none | `level0` | #3703 |
| `w20.reload_in_sprint` | A reload pressed in a sprint is dropped and the sprint goes on, unless the game setting allows reload in a sprint. | engine | `allow_reload_sprint` is off, the engine default. No stock theater has the key. The module docstring says TUG allows it. This is unverified. | `mapgen.sim.level0order.RELOAD_SPRINT_SPEED` | none | none | `level0` | #3921 |
| `w21.order_conflicts` | Fire and throw: the throw wins. Sprint and throw: refused. Pickup and fire: the pickup wins within reach. Pickup and throw: the throw wins. | placeholder | the order conflict table. The delay between the end of a sprint and a throw is not measured. | `mapgen.sim.level0order.ROW_RULES` | none | none | `level0` | #3921 |
| `w22.reload_to_fire_gap` | After a magazine reload ends, the first shot follows a measured gap later. | placeholder | m4a1 1.03 s, ak74 0.92 s, mp5 0.86 s. Any other weapon has no gap and fires as its reload ends. | `mapgen.sim.jaxguns.GunTables` | none | unguarded | `level0`, `level1`, `level2` | #3703 |
| `w23.launcher_switch` | A launcher takes a measured time to take out and to put away. | measured | launcher table. The launcher mix is off in the committed trainer settings. | `mapgen.sim.level0guns.launcher_gun` | none | none | `level0` | #3921 |
| `w24.aimed_zoom` | A player with sights up sees farther, so its kill-rate half distance is larger. | theater | theater zoom factor. Only the calibration path passes it. Level 0 does not model it. | `mapgen.sim.aimed_zoom.zoom_factor` | none | none | `level1` | #3921 |
| `w25.optics` | An optic changes how well a player sees at range. | placeholder | carried as a name per agent and has no effect on any result. | `mapgen.sim.jaxbatch.JaxBatch` | none | none | `level1` | #3921 |
| `w26.bullet_origin` | A round leaves from the eye at the stance height, or from the lean offset for a leaning shooter. | measured | measured in the engine. | `mapgen.sim.jaxmotor.lean_shot_offset` | none | unguarded | `level0`, `level1` | #3921 |
| `w27.hit_silhouette` | With a hit model, view, aim error, recoil punch and spread must land on a cell of the target's hit-group silhouette for a hit. The same cell sets the damage. | model_choice | level 0 only. Level 1 uses the bullet model (normal spread, no recoil punch). | `mapgen.sim.jaxmotor.landing_damage`, `mapgen.sim.jaxbullets.BulletHits` | none | unguarded | `level0`, `level1` | #3928 |
| `w28.hit_disc` | Without a hit model, a round hits with an aim offset inside a disc at the target's distance. | model_choice | the switch `target_health` is off. The disc size is unverified. It differs from the silhouette by design. | `mapgen.sim.jaxmotor.hit_box_offset`, `mapgen.sim.jaxbullets.BulletHits` | none | unguarded | `level0`, `level1` | #3928 |
| `w29.hit_accounting` | A hit is a round fired with the target in sight. The target's health falls by the damage of the landing cell, and the reward pays health removed over 100. | model_choice | level 0 only. | `mapgen.sim.level0env.step` | none | none | `level0` | #3921 |
| `w30.kill_rate` | Level 2 kills by a chance per round. So does level 1 without a level 0 hook. The chance depends on distance, stance and weapon class. There is no hitbox and no health taken by a shot. | placeholder | rate = base x stance factors / (1 + (d / half distance)^2). Base rates rifle 0.9, smg 0.8, shotgun 1.2, sniper 0.6. Half distances 1200, 700, 350 and 3000 units. Reaction 0.3 s. All are for calibration to fit. | `mapgen.sim.settings.EngagementParams`, `mapgen.sim.jaxmotor.landing_damage` | none | unguarded | `level1`, `level2` | #3928 |
| `w31.bullet_damage_model` | With `bullet_damage` on, level 1 plays each round with an aim error and a spread, and takes health by the hit group. | model_choice | same hit-group map and damage function as level 0. Normal spread, no recoil punch, an optional heavy-tailed human aim error. | `mapgen.sim.jaxbullets.BulletHits`, `mapgen.sim.jaxmotor.landing_damage` | none | none | `level1` | #3928 |
| `w32.aim_error` | A shot has an aim error whose size grows with distance, in yaw and pitch. | model_choice | one set of functions shared by level 0 and the bullet model. The source of the curve is unchecked. | `mapgen.sim.jaxmotor.aim_spread_at` | none | unguarded | `level0`, `level1` | #2995 |
| `w33.damage_by_hit_group` | A round's damage is the weapon's damage curve at the distance times the factor of the hit group. Level 0 rounds it. | theater | theater damage curves and hit-group factors from `weapon_stats.json`. | `mapgen.sim.bullet_hits.round_damage` | none | shot_damage_no_armour | `level0`, `level1` | #3921 |
| `w34.shotgun_pellets` | A shotgun shot is several pellets, each with its own spread. The damage is the sum of the pellets that land. | theater | level 0 uses the theater pellet count. The batch scales by `MEASURED_PELLETS`, which holds one weapon (12 for the m590). | `mapgen.sim.level0recoil.pellets_off`, `mapgen.sim.jaxguns.stray_chances` | none | unguarded | `level0`, `level1` | #3928 |
| `w35.health` | A player has 100 health at spawn. Damage lowers it. At 0 it dies. It never regenerates, and a resupply restores it. | engine | 100. Three constants of the same value. | `mapgen.sim.bullet_damage.FULL_HEALTH` | none | unguarded | `level0`, `level1`, `level2` | #3921 |
| `w36.armour` | A hit does the damage times the armour factor of the hit group. | theater | light: chest 0.4, stomach 0.4, other groups 1. Heavy: chest 0.1, stomach 0.1. Level 2 has no armour. The calibration path uses the mean (light 0.8286, heavy 0.7429). | `mapgen.sim.jaxmotor.hit_model`, `mapgen.sim.jaxbullets.BulletHits` | none | shot_damage_with_armour | `level0`, `level1` | #3928 |
| `w37.penetration` | A round goes through thin walls and bodies and loses damage. | not_modelled | a wall stops every round. Both theaters have no penetration loss. | none | none | unguarded | `level0`, `level1` | #3921 |
| `w38.damage_falloff` | Damage falls with distance. The `maxrange` key can stop a bullet. | placeholder | level 0 and the bullet model read the damage curve. The kill-rate model uses 1 / (1 + (d / half)^2). `maxrange` is not measured and the cutoff is infinite. | `mapgen.sim.bullet_damage.curve_damage`, `mapgen.sim.jaxbatch.JaxBatch` | none | unguarded | `level0`, `level1`, `level2` | #3928 |
| `w39.bullet_friendly_fire` | A round that hits a teammate hurts it. | not_modelled | the factor is 0 for every gun. Explosives and fire do hurt teammates. What the game does for bullets is unverified. | `mapgen.sim.jaxguns.stray_chances` | none | none | `level1` | #3921 |
| `w40.target_shoots_back` | In the level 0 aim stage the target has an unlimited gun that never reloads. Its round lands on an exposed learner. | model_choice | damage capped by the learner's health. | `mapgen.sim.level0env.step` | none | none | `level0` | #3921 |
| `w41.weapon_draw_noise` | Each drawn weapon's damage curve and continuous values scale by a factor between 0.9 and 1.1. This is training noise, not a game rule. | model_choice | uniform 0.9 to 1.1. | `mapgen.sim.level0draw.apply_factors` | none | none | `level0` | #3921 |
| `w42.armour_misread` | A player reads an enemy's armour class wrongly with a chance that grows with range. | placeholder | 0 up to 300 units, 0.5 at 2,000 units. Interim until measured. | `mapgen.sim.level0loadout.misread_chance` | none | none | `level0` | #3921 |
| `w43.explosive_counts` | Each agent carries a count per kind of explosive. A use takes one. With none it cannot use one. | model_choice | level 2 kit: frag 1, smoke 1, launcher 1. | `mapgen.sim.explosive_use.Explosives` | none | unguarded | `level1`, `level2` | #3921 |
| `w44.throw_area_level` | A throw needs the throw table to reach the target area. The grenade goes off at the centre of that area after the fuse. | model_choice | throw reach comes from arcs cast against the map at the theater throw speed. Level 0's grenade stage flies the grenade through the mesh instead. | `mapgen.sim.jaxexplosives.JaxExplosives`, `mapgen.sim.grenadeenv.throw` | none | unguarded | `level1`, `level2` | #3929 |
| `w45.throw_flight` | A thrown grenade flies a ballistic arc and stops at its first contact. | placeholder | theater throw speed, roll speeds and fuse, and the map gravity. Bounce and roll after a touch are not measured. | `mapgen.sim.grenadeenv.throw`, `mapgen.sim.jaxexplosives.JaxExplosives` | none | unguarded | `level0`, `level1` | #3929 |
| `w45.grenade_bounce` | A grenade bounces and rolls after it touches something, and a bank throw uses it. | not_modelled | the grenade stops at first contact. | none | none | unguarded | `level0`, `level1` | #3921 |
| `w46.release_and_fuse` | A grenade leaves the hand a measured time after the press, and the fuse starts at a measured time. Cooking shortens the flight. | measured | release 1.81 s overhand and 1.48 s underhand. Fuse starts 1.39 s after the press, overhand, or at the release, underhand. Levels 1 and 2 set it off a fuse after the command, with no release or cook time. The molotov release time (2.14 s) is not in the table. | `mapgen.sim.grenadeenv.RELEASE`, `mapgen.sim.jaxexplosives.JaxExplosives` | none | unguarded | `level0`, `level1`, `level2` | #3929 |
| `w47.armed_grenade_at_death` | A player who dies with an armed grenade drops it, and it goes off on the rest of its fuse. A cancelled cookable grenade stays in the hand. | measured | measured rules, behind `fuse_timing`. | `mapgen.sim.jaxexplosives.JaxExplosives` | none | none | `level1` | #3921 |
| `w48.blast_damage` | A blast does its damage times one minus distance over radius, to living agents in areas the blast table reaches. | model_choice | m67: damage 160, radius 750 units. The linear falloff shape is the simulator's model. Two code comments disagree whether it is the engine's. A blast is decided per area, not per line. | `mapgen.sim.explosive_use.Explosives` | none | unguarded | `level0`, `level1`, `level2` | #3921 |
| `w49.smoke_grenade` | A smoke grenade makes a cloud at eye height above the target area for a fixed time. | placeholder | 18 s (the smoke time of the `gg2_bot_smoke_suppress` plugin, not read from the game) and 256 units radius (an estimate). Captures show dense smoke for about 20 s and gone by about 27 s. | `mapgen.sim.explosive_use.DEFAULT_SMOKE_SECONDS` | none | none | `level1` | #3921 |
| `w50.flashbang` | A flashbang blinds each living agent that sees the blast, by distance and angle. Its blast damages like a frag. | placeholder | measured strength and duration. The fade is an assumption: a straight line from the strength to 0 over the duration. The viewer's yaw is a stand-in. | `mapgen.sim.flash.flash_strength` | none | none | `level1` | #3921 |
| `w51.fire_area` | A molotov or incendiary fire burns for its lifetime. Its radius grows to a full radius, and each tick takes damage times one minus distance over radius. | placeholder | theater values and a measured linear rule. The height band of 64 units is an interim estimate. At most 4 fires per throw slot. | `mapgen.sim.fire.fire_values` | none | none | `level1` | #3921 |
| `w52.burning_players` | A fire hit adds a flame of 7 s to a player. Each flame takes 0.5 health per flame tick, also after leaving the fire. Going prone puts it out. | placeholder | read from the plugin source. The flame tick of 0.5 s is not measured. | `mapgen.sim.fire.FLAME_TICK_SECONDS` | none | none | `level1` | #3921 |
| `w53.grenade_reaction` | A target runs straight away from a grenade that has lain for the reaction time. | measured | 700 units, 1.02 s. Level 0 grenade stage only. | `mapgen.sim.grenadeenv.throw` | none | none | `level0` | #3921 |
| `w54.launcher_flight` | A launcher round leaves the eye toward the aim point with an aim error and spread. A rocket accelerates with no gravity. A grenade round falls. | placeholder | 13 measured rows for flight and timing. Spread is 0 for stand and move. The aimed spread is not measured and keeps 0. The rocket wobble is not modelled. No level turns launchers on. | `mapgen.sim.launcher_flight.fly`, `mapgen.sim.jaxexplosives.JaxExplosives` | none | none | `level1` | #3962 |
| `w55.launcher_level0` | In level 0 a launcher is a one-round gun with a cycle of its reload or 1 s and spread from the table. A shot is scored by the hit test. | placeholder | launcher table. Values a live run has not measured, and the spread, are interim. Off in the committed trainer settings. | `mapgen.sim.level0guns.launcher_gun`, `mapgen.sim.launcher_flight.fly` | none | none | `level0` | #3962 |
| `w56.cache_by_explosive` | An attacker's launcher round that stops on the active cache destroys it at once. | placeholder | no cache health. Frags, fire and C4 do nothing. The game's `ins_cache_health` is pending a measurement. | `mapgen.sim.explosive_use.Explosives` | none | unguarded | `level1`, `level2` | #3921 |
| `w57.suppression` | A round that passes close to a head raises its suppression, which holds and then decays. | measured | within 64 units of the head segment. Hold 1.1093 s and decay measured. Increment and resistance from the theater. Explosions, flashbangs and passing rockets also add suppression in the game, and the simulator does not. | `mapgen.sim.jaxsuppression.Suppression` | tests/sim/test_suppression.py::test_the_level_holds_then_falls_at_the_measured_rate | none | `level1` | #3921 |
| `w57.suppression_from_blasts` | Explosions, flashbangs and passing rockets raise suppression. Suppression changes bot aim. | not_modelled | no such source of suppression. | none | none | none | `level1` | #3921 |
| `w58.suppression_sway` | Suppression widens a player's sway by its stance. | measured | standing angle measured, crouch fraction from the theater, prone 0.2 from the design. No round reads the sway. The screen effect is not modelled. | `mapgen.sim.jaxsuppression.sway_degrees` | tests/sim/test_suppression.py::test_the_sway_radius_at_a_held_level_matches_the_engine_s_sway_angle | none | `level1` | #3921 |
| `w59.drop_on_death` | A dead player's held gun, with its loaded clip, and its grenades become items at its death position. | measured | engine measurements. Items do not move after the drop. | `mapgen.sim.jaxdrops.drop_on_death` | none | unguarded | `level1`, `level2` | #3921 |
| `w60.pickup_search` | A pickup finds an item by the game's use search: the view ray (96 units) hits its box, or it is within 74 units and 0.82 of the view. | placeholder | measured, fits all 54 aim cells. The near range and the box size are fitted, not read. | `mapgen.sim.jaxdrops.use_pick` | none | unguarded | `level0`, `level1`, `level2` | #3921 |
| `w61.pickup_rule` | A firearm pickup puts the item's gun in hand and drops the held one. The agent has only the rounds in the item. It takes 0.0312 s, stops a reload and blocks fire. A grenade pickup adds one grenade. | measured | measured. Ammo boxes and ammo-only pickups are not simulated. | `mapgen.sim.jaxdrops.pickup_tick` | tests/sim/test_engine_value_checks.py::test_a_firearm_pickup_swaps_the_guns_and_keeps_the_clips | unguarded | `level1`, `level2` | #3921 |
| `w62.item_limit` | Items never leave the world. A drop with no free slot is lost. | placeholder | capacity at least 20. The measurement gives only lower bounds: an item stayed over 120 s and 20 drops all stayed. | `mapgen.sim.jaxdrops.MIN_ITEM_LIMIT` | none | unguarded | `level1`, `level2` | #3921 |
| `w63.ordered_pickup` | In level 0 a bot picks up an item once its order asks for it. The item must be free, the time inside the search limit and the use search must find it. Nothing enters its inventory. | model_choice | search limit 10 s. Items that move after a drop wait behind `drop_settle`, which is off. | `mapgen.sim.level0env.step` | none | none | `level0` | #3921 |
| `w64.resupply` | An agent in its team's spawn zone gets health and ammunition back once per 15 s. Its grenade counts reset and a pending kit change applies. | engine | server cfg: delay base 15 s, max 15 s, penalty 0. Only the calibration path adds it. Levels 1 and 2 play no resupply. | `mapgen.sim.jaxresupply.JaxResupply` | none | none | `level1` | #3921 |
| `w65.class_kits` | A player carries a class kit. A new gun asked for is held until the next respawn or resupply, then replaces the old one with a full kit. | placeholder | stock class kits (22 classes, 25 weapons). The live bot supply budget and the kit-change timing are interim. | `mapgen.sim.kit_values.load` | none | unguarded | `level1`, `level2` | #3921 |
| `w66.weapon_draw_and_vector` | Each level 0 episode draws a weapon and an armour class, and the network sees the gun as a stat vector. | placeholder | 110 weapons from the TUG theater. Timings are measured, with interim stand-ins for the weapons that have none. Production feeds theater values, so a vector column that only a measurement fills is a gap. The ammo draw leaves out shotguns and bolt rifles. | `mapgen.sim.level0draw.draw` | none | none | `level0` | #3703 |
| `gun.sights_up` | Sights up is an action: it takes time to raise, slows movement and changes spread and recoil. | not_modelled | not an action. Only the zoom factor of the calibration path exists. | none | none | none | `level0` | #3921 |
| `damage.bot_scale` | The game scales damage taken by bots by 0.25. | not_modelled | no bot damage scale. | none | none | none | `level0` | #3921 |
| `damage.wounds_revive` | A player can be wounded, can die at once by a fatal chance, and a medic can revive it. | not_modelled | no wound, revive or medpack. | none | none | none | `level0` | #3921 |
| `armour.blasts` | Armour can change damage from a blast. | not_modelled | what the game does is not recorded. Armour applies to bullets only. | none | none | none | `level0` | #3921 |
| `gun.melee` | A player can attack with a knife or a bayonet. | not_modelled | no melee. | none | none | none | `level0` | #3921 |
| `gun.jams` | A gun can jam. | not_modelled | no jam. | none | none | none | `level0` | #3921 |
| `gun.bipod` | A bipod changes recoil and spread. | not_modelled | the learner has no bipod. | none | none | none | `level0` | #3921 |
| `resupply.ammo_caches` | An ammo cache and a supply gain give ammunition near the cache. An ammo pickup also gives it. | not_modelled | no ammo cache, supply gain or ammo-only pickup. | none | none | none | `level0` | #3921 |

## Measured, not checked

27 rows come from the engine or a measurement and have no engine check:

- `move.speed.side_back`
- `stance.lean.offset`
- `ladder.mount_angle`
- `ladder.eye_height`
- `ladder.fire`
- `view.pitch_clamp`
- `door.blocks`
- `door.times`
- `collision.breakable`
- `collision.wall_toggle`
- `collision.clip`
- `collision.glass`
- `round.capture_progress`
- `perception.hit_flash`
- `perception.hit_marks`
- `w3.burst_fire`
- `w4.weapon_lowering`
- `w6.spread_factor`
- `w20.reload_in_sprint`
- `w23.launcher_switch`
- `w26.bullet_origin`
- `w35.health`
- `w46.release_and_fuse`
- `w47.armed_grenade_at_death`
- `w53.grenade_reaction`
- `w59.drop_on_death`
- `w64.resupply`

## Shared rules with no parity case

39 rules that more than one level plays have no guard case:

- `sight.fog`
- `door.blocks`
- `collision.glass`
- `round.cache_destroy`
- `round.capture_progress`
- `settings.ranges`
- `w1.fire_cycle`
- `w2.fire_modes`
- `w3.burst_fire`
- `w5.spread_cone`
- `w11.magazines`
- `w12.ammo_count_noise`
- `w13.reload_time`
- `w14.reload_start`
- `w15.round_by_round_reload`
- `w17.racking`
- `w18.weapon_switch`
- `w22.reload_to_fire_gap`
- `w26.bullet_origin`
- `w27.hit_silhouette`
- `w28.hit_disc`
- `w30.kill_rate`
- `w32.aim_error`
- `w34.shotgun_pellets`
- `w35.health`
- `w37.penetration`
- `w38.damage_falloff`
- `w43.explosive_counts`
- `w44.throw_area_level`
- `w45.throw_flight`
- `w45.grenade_bounce`
- `w46.release_and_fuse`
- `w48.blast_damage`
- `w56.cache_by_explosive`
- `w59.drop_on_death`
- `w60.pickup_search`
- `w61.pickup_rule`
- `w62.item_limit`
- `w65.class_kits`

## Where the guard disagrees

The `DISAGREE` entries of the parity guard: a level that plays a rule differently from level 0.

- `drop_damage`, level2: level 2 charges no fall damage on a drop edge
- `drop_landing_steps`, level2: the fall lands in one tick instead of falling for the time the height takes
- `flat_walk_distance`, level2: level 2 walks the nav edges at fixed timings: no hull, no motor, no stairs
- `ladder_climb_steps`, level2: level 2 climbs on the edge's timing, not level 0's mount, climb and dismount times
- `shot_damage_no_armour`, level2: level 2 kills by a chance per round: no hitbox, no health taken by a shot
- `shot_damage_with_armour`, level2: level 2 kills by a chance per round: no hitbox, no health taken by a shot
- `stair_down_steps`, level2: level 2 walks the nav edges at fixed timings: no hull, no motor, no stairs
- `stair_up_steps`, level2: level 2 walks the nav edges at fixed timings: no hull, no motor, no stairs
