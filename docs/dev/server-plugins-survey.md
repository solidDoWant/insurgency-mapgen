# Gameplay plugins of the co-op servers

For: whoever builds these plugins into the simulator. You know the simulator and can read SourcePawn.

Source: the public repository [`solidDoWant/tug2`](https://github.com/solidDoWant/tug2) at commit `d876b49`. Plugin code is in `plugins/sourcemod/scripting/`. Server configs are in `server config/main/` and `server config/test/`. File and line numbers below are from that commit. A distance is in game units.

Marks: **(read)** means read in the source or a config. **(inferred)** means concluded from it, without an engine check. A statement without a mark is read. No live server was asked, so a running server can differ.

## Summary

"Impact" is how much the plugin changes what bots have to learn.

| Plugin | Servers | What it changes | Impact | Reason |
| --- | --- | --- | --- | --- |
| `bm2_respawn` | main, test | waves, reinforcements, revive, healing, extra lives, counterattacks, bot spawns | large | Kills and deaths stop being final, for both sides. |
| `FireSupport` | main, test | artillery called with a smoke grenade, by players and bots | large | A large area becomes deadly after a visible marker. |
| `gg2_bomber` | test | some bots charge and explode | large | A new enemy kind that must be shot early and in the head. |
| `gg2_damage` | main, test | bomber, explosive, melee, sniper and team damage | some | It changes which hits kill, not what a bot can do. |
| `gg2_burn` | main, test | fire sticks to the target and spreads | some | Bots must leave fire, go prone and keep apart. |
| `gg2_heavy_ammo` | test | splash rounds for one rifle | some | It adds area damage and suppression for one weapon. |
| `gg2_bot_smoke_suppress` | test | stock bots fire blind into smoke | some | Smoke stops being safe cover. |
| `gg2_cache_protect` | main, test | caches take no damage in a counterattack | little | It blocks an action that rarely comes up. |
| `gg2_weapon_spam` | main, test | a machine gun is dropped after 10 s of fire | little | Short bursts avoid it. |
| `d_dy_pull_rag` | main, test | players drag bodies | little | It moves the revive spot a short way. |
| `bot_flashlights` | main, test | 40% of bots use a flashlight | little | It only matters in the dark. |
| `gg2_supply` | main, test | supply tokens | little | It changes kit choice before the fight. |
| `restrictedarea` | main, test | restricted areas are removed | little | It opens places that the map closed. |
| `gg2_kill_entities` | main, test | some map entities are removed on some maps | little | Mostly effects. |

## Which server runs what

The `Dockerfile` builds two images. Stage `gameserver-main` copies the plugins at lines 1386 to 1427. Stage `gameserver-test` copies the same list, and adds these:

- `gg2_heavy_ammo`, `gg2_bomber`, `gg2_easter_eggs`, `gg2_bot_smoke_suppress`
- `gg2_fastdl`, which changes `mp_theater_override` to the test theater (read in the Dockerfile comments)

That "main" and "test" servers run these two images is inferred from the stage names. `gg2_map_changeups` and `gg2_playlist_hax` are built but not installed.

Versions are the `version` strings of the sources:

| Plugin | Version | Plugin | Version |
| --- | --- | --- | --- |
| `bm2_respawn` | 2.7.2 | `gg2_weapon_spam` | 0.0.1 |
| `FireSupport` | 1.4.0 | `gg2_cache_protect` | 0.0.1 |
| `gg2_damage` | 0.2 | `d_dy_pull_rag` | 0.0.1 |
| `gg2_burn` | 1.0.5.1 | `bot_flashlights` | 1.1 |
| `gg2_bomber` | 1.0.0 | `gg2_supply` | 0.1 |
| `gg2_heavy_ammo` | 1.0.0 | `restrictedarea` | 1.0.0 |
| `gg2_bot_smoke_suppress` | 0.1.0 | `gg2_kill_entities` | 2.3 |

Excluded as admin, HUD, chat, logging, loadout menus or map fixes:

- `DatabaseMigrator`, `LoadoutSaverSlots`, `punitive_persistence`, `gg2_admin_logger`, `gg2_stats2`, `gg2_trace`
- `gg2_discord`, `gg2_forceauthorize`, `gg2_forceretry`, `gg2_fuckyeah`, `gg2_hint`, `gg2_hostname_rounds`, `gg2_insurgency`
- `gg2_messages`, `gg2_show_health_simp`, `gg2_spectalk`, `gg2_spectator`, `gg2_teamflash`, `gg2_teamkill`, `gg2_votekick_immunity`
- `gg2_theater_items`, `gg2_easter_eggs`, `gg2_strip_entities`, `ca_countdown`, `bot_names`
- `marquis_fix` and `citadel_coop_spawn_fix`, each loaded on its own map only

## bm2_respawn

Run order at map start: the server cfgs, then the plugin's timer. The timer runs `exec betterbots.cfg` (line 1017) and starts the repeating timers (lines 1035 to 1052). The plugin's own cvars come from `cfg/sourcemod/plugin.respawn.cfg` (`AutoExecConfig`, line 744).

### Hooks

| Hook | Line | Used for |
| --- | --- | --- |
| `player_spawn` (pre and post) | 690, 691 | bot spawn placement, reset of wound state |
| `player_death` | 692, 693 | respawn or revive body, reinforcement pool, end of heal hold |
| `player_hurt` (pre) | 709 | fatal wound and wound class |
| `player_pick_squad` | 696 | class (medic), class change while dead |
| `controlpoint_captured`, `object_destroyed` | 697 to 701 | pool reset, counterattack roll |
| `round_start`, `round_end` | 694, 695, 710 | reset |
| `player_team`, connect, disconnect | 702, 703, 711 | free life, body removal |
| `grenade_thrown`, `OnEntityCreated` | 708, 4478 | thrown medkit, shouts |
| `OnPlayerRunCmd` | 3738 | heal hold keys |
| timer 0.1 s | 1046 | nearest dead body per player |
| timer 0.5 s | 1044 | healing by held item |
| timer 1 s | 1035 to 1052 | reinforcements, revive progress, idle bots, counterattack flag |

The plugin also hooks `round_level_advanced` (survival mode) and `game_end` (score only). Hunt and survival mode code is not covered here. Bot respawns run only in `checkpoint` mode (line 995).

### Cvar values

Values are from `plugin.respawn.cfg`, else the default in the source. Names without a prefix start with `sm_`. One value means both servers.

| Cvar | Value | Meaning |
| --- | --- | --- |
| `respawn_lives_team_ins_player_multiplier` | 5 (default) | bot pool per human on the player team |
| `respawn_reinforce_multiplier`, `_base` | 3, 18 (default) | low pool threshold |
| `respawn_reinforce_time`, `_subsequent` | 360, 300 (default) | reinforcement countdowns, seconds |
| `respawn_delay_team_ins` | 1.0 | bot respawn delay, seconds |
| `respawn_counter_chance` | 0.5 (default) | counterattack chance, not last objective |
| `respawn_counterattack_type` | main 1, test 2 | 2 means endless bots in a counterattack |
| `respawn_final_counterattack_type` | main 1 (default), test 2 | the same for the last objective |
| `respawn_min_counter_dur_sec`, `_max_` | 40, 150 | counterattack length |
| `respawn_final_counter_dur_sec` | 180 (default) | last counterattack length |
| `respawn_counterattack_vanilla` | 0 (default) | 1 leaves the stock logic |
| `respawn_check_static_enemy`, `_counter` | 25, 15 (default) | idle bot check, seconds |
| `botspawn_objmax`, `_next`, `_capped`, `_counterfix`, `_secdist` | 400, 0.25, 500, 400, 400 (default) | bot spawn placement |
| `revive_enabled` | 1 | revive on |
| `respawn_fatal_chance`, `_head_chance` | 0.10, 0.375 | fatal wound chances |
| `respawn_fatal_limb_dmg`, `_head_`, `_chest_stomach` | 180, 200, 170 (default) | damage thresholds |
| `respawn_fatal_burn_dmg`, `_explosive_dmg` | 80, 220 (default) | damage thresholds |
| `minor_wound_dmg`, `moderate_wound_dmg` | 100, 300 | wound classes |
| `minor_revive_time`, `moderate_`, `critical_` | 4, 6, 8 | medic revive, seconds |
| `non_medic_revive_time` | 10 | other players, seconds |
| `medic_minor_revive_hp`, `_moderate_`, `_critical_` | 70, 50, 35 (default) | health after a medic revive |
| `non_medic_revive_hp` | 25 | health after another revive |
| `heal_amount_medpack` | 10 | medic with healthkit, per 0.5 s |
| `heal_amount_paddles` | main 5, test 10 | medic with defib or knife, per 0.5 s |
| `non_medic_heal_amt` | 3 | other players, per 0.5 s |
| `medic_heal_self_max` | 80 (default) | medic self heal cap |
| `non_medic_heal_self_max`, `non_medic_max_heal_other` | 80, 80 | caps for other players |
| `medpack_health_amount` | 500 (default) | health in one thrown medkit |

The plugin sets these game cvars itself: `mp_checkpoint_counterattack_disable`, `_always`, `_duration` and `_duration_finale`.

### Dead config lines

No plugin creates these names, so they do nothing, on both servers. Do not model them.

- `sm_respawn_lives_team_ins_player_count_01` to `_20`, although they look like the bot pool
- `sm_respawn_delay_team_sec` and `_player_count_01` to `_20`, so there is **no timed wave respawn for players**
- `sm_respawn_type_team_sec`, `_ins`, `sm_respawn_lives_team_sec`, `sm_respawn_security_on_counter`, `sm_respawn_enabled`
- `sm_botspawns_min_player_distance`, `sm_botspawns_min_objective_distance`
- `sm_elite_counter_attacks`, `sm_finale_counter_spec_enabled`, `sm_heal_cap_for_bonus`, `sm_revive_cap_for_bonus`
- `sm_respawn_enable_donor_tag`, `sm_respawn_enable_track_ammo`

In the source, the delayed bomber respawn (`sm_respawn_delay_team_ins_special`, line 3178) is commented out. The ammo resupply timer (line 1048) is too.

### Player deaths and extra lives

Each human has 1 free life. It is set at connect (line 2018) and at each round end (line 2236). The stock game has no respawn inside an objective (inferred). `server.cfg` sets `mp_roundlives 2`, which was not checked.

On death of a player, while the round is live (lines 2743 to 2752):

1. After 5.0 s the stock ragdoll is replaced by a revivable body, unless the wound is fatal (line 2864).
2. If the player has a free life, it is used. The player respawns 5.25 s after death (line 5599).
3. That respawn gives 2 s without damage (line 5653). If a capture already happened in this round, it moves the player to the capture spot.

The capture spot is where the capper or destroyer stood (lines 2358 and 2435). Every 3rd revive by a player gives one more free life (line 5680).

A class change while dead removes the body and makes the death fatal (line 2475). The `fatal` command does the same. When a counterattack starts, all dead players with a class respawn after 5.25 s (line 5555).

### Fatal and wound classes

This runs in `player_hurt` for human victims. The test is `dmg_health >= health` (line 2573). `health` is what is left after the hit (inferred), so every lethal hit passes. A large hit that does not kill also passes. Its fatal mark stays until the next spawn.

One random number `r` in 0 to 1 is drawn per such hit. The hit is fatal by the first branch that fits:

| Hit | Fatal when |
| --- | --- |
| generic hitgroup, no attacker (fire, fall) | `r <= 0.25` |
| generic, fire grenade | damage at least 80 and `r <= 0.10` |
| generic, IED from a bot | `r <= 0.0625`, any damage |
| generic, IED from a player | damage at least 220 and `r <= 0.025` |
| generic, other explosive | damage at least 220 and `r <= 0.10` |
| head | damage at least 200, `r <= 0.375`, attacker not on the player team |
| chest or stomach | damage at least 170 and `r <= 0.10` |
| arm or leg | damage at least 180 and `r <= 0.10` |

A fatal death gives no body. A wound that is not fatal is minor up to 100 damage, moderate up to 300, else critical (line 2660).

### Revive

- Every 0.1 s each living player gets the nearest non-fatal teammate body (line 4158).
- Every 1 s, for that body: the reviver must be within 75 units and see it (line 3391).
- A medic (class name holds `medic`) needs a defib or knife. Others need the healthkit item (line 2922).
- The body has two counters: the medic time (4, 6 or 8) and the non-medic time (10).
- Each qualifying tick takes 1 off the counter. At 0, the next tick revives. So a revive takes time plus 1 ticks.
- Progress is never reset on interruption. Two revivers on one body count down twice as fast (inferred from the loop).
- On revive, the player stands where the body lies, in stance prone, with the health from the table (line 3200).
- A medic with a defib or knife within 65 units of the body also gets revive credit (line 4982).
- A non-medic revive uses up one healthkit (line 3508). A medic revive uses none.

State: per body a position, fatal flag, wound class and two counters. Per player a free life count and a revive count.

### Healing

Every 0.5 s, per living player with the item in hand (line 3747). The target is the teammate under the crosshair, within 80 units and in sight.

| Healer | Item | Target | Self, with no teammate targeted |
| --- | --- | --- | --- |
| medic | healthkit | +10 up to 100 | +10 up to 80 |
| medic | defib or knife | +5 (test +10) up to 100 | the same up to 80 |
| other | healthkit | +3 up to 80 | +3 up to 80 |
| other | knife | nothing | nothing |

Healing uses no item charge. A medic with a defib who holds crouch and sprint freezes the patient in place (line 3674).

A thrown healthkit is a heal source on the floor (lines 4481 and 4670). It holds 500 health, lasts 360 s and ticks every 0.5 s within 120 units. What each player gets depends on the player and on a medic nearby who holds a defib, knife or healthkit (line 4900):

| Player | Item needed in hand | Medic nearby | Gain per tick |
| --- | --- | --- | --- |
| medic | defib or knife | yes | paddle amount up to 100 |
| medic | defib or knife | no | paddle amount up to 80 |
| other | none | yes | paddle amount up to 100 |
| other | knife | no | 3 up to 80 |

Each gain is taken from the 500.

### Bot reinforcement pool

The pool size is `5 x humans on the player team` (line 750). The plugin keeps `remaining`, the respawns left.

| Time | Effect on the pool |
| --- | --- |
| bot death, `remaining > 0` | one respawn is scheduled |
| bot death in a counterattack of type 2 | `remaining = pool + 1`, then a respawn |
| bot respawn | `remaining` minus 1 |
| objective captured or destroyed | `remaining = pool`, countdown back to 360 (lines 2334, 2423) |
| capture of the last objective, before that | all bots are killed, `remaining = 0` (line 2281) |
| counterattack end | `remaining = pool`, countdown back to 360 (line 2440) |
| round start | `remaining = pool` |
| idle bot killed by the plugin | `remaining` plus 1 (line 1497) |

A bot respawn waits `1.0 + uniform(0, 1)` s (line 3172). Only **one bot respawns per second** of server time (line 3260). A later one waits 1.0 s more.

The countdown (line 1343) runs down by 1 each second while `remaining <= pool / 3 + 18`, with integer division. A rise of the pool does not stop or reset it. At 0, the test is `remaining < pool / 3 + 18`. On success, `pool / 4` is added and the countdown becomes 300. Then each dead bot adds 1 to `remaining` and gets a respawn.

For up to 5 humans the pool is below the threshold from the start (inferred by arithmetic). The stock game keeps 25 bots alive (`ins_bot_count_checkpoint 25`). No plugin changes that number.

### Counterattack

At a capture or destroy (lines 2264 and 2366), in this order:

1. The duration is set: `randint(40, 150)` s. At the last capture it is 180.
2. A number in 0 to 1 is drawn. Below 0.5, or always at the last objective, a counterattack is forced.
3. Else the counterattack is disabled.
4. With a counterattack, dead players respawn, and a timer of duration plus 1 s is set to reset the pool.

Read oddity: the destroy path tests `active + 1 == count` where the capture path tests `active == count` (lines 2281 and 2383). So a last objective that is a cache can get another duration. Not checked in the engine.

### Bot spawns

Outside a counterattack, each spawning bot is moved (lines 1668 and 1791):

- A human within 400 units of the active objective sends it to a spawn of the next objective.
- Chance 0.25 does the same. A bomber or tank also goes there with fewer than 10 bots alive.
- Else to a spawn of the active objective.
- A point within 1000 units of a human is rejected, and a next-objective spawn is taken without that test (line 1731).

Candidate points lie within 400 units of the objective, widened by 50 up to 750 until one fits. They are at least 500 from the captured objective, or 400 from the player start (lines 1594 to 1615). In a counterattack, a bot that spawns within 400 units of the previous objective moves to a next-objective spawn (line 1744). `launch_control_coop_ws` and `iron_express` have special rules at the end.

A bot that moved at most 150 units since the last check, and is over 1000 from the objective, is killed (line 1470). The check runs every 25 s, or 15 s in a counterattack.

### betterbots.cfg

This file of engine bot cvars is loaded only by this plugin, so it belongs to the plugin layer. It is the same on both servers. The main lines:

| Group | Values |
| --- | --- |
| damage and recoil | `bot_recoil_multiplier 0.3`, `bot_damage 0.25` |
| reaction | `bot_attackdelay_base .75`, difficulty fractions 0.5, 0.4, 0.2 |
| sight | `bot_vis_recognizetime_base 0.8`, fractions 0.7, 0.5, 0.4, `bot_silhouette_range_movement 4000` |
| aim | `bot_aim_aimtracking_base 0.4`, `bot_attack_aimpenalty_amt_close 25`, `_far 45` |
| suppression | `ins_bot_suppressing_fire_duration 5.0`, `ins_bot_suppress_visible_requirement 0.25` |
| teamwork | `ins_bot_radio_range 1500`, `ins_bot_enemy_seen_notify_distance 400` |
| explosives | `ins_bot_max_grenade_range 900`, `bot_rpg_spawn_attackdelay 30`, `ins_bot_rpg_minimum_firing_distance 256` |

All values of the file:

```text
bot_attack_burst_maxtime 3
bot_attack_burst_mintime 1
bot_attack_retarget_maxtime 0.75
bot_attack_retarget_mintime 0.4
ins_bot_rpg_minimum_player_cluster 5
ins_bot_max_grenade_range 900
bot_rpg_spawn_attackdelay 30
ins_bot_rpg_minimum_firing_distance 256
bot_attackdelay_base .75
bot_attackdelay_frac_desiredrange .3
bot_attackdelay_frac_difficulty_easy 0.5
bot_attackdelay_frac_difficulty_hard 0.4
bot_attackdelay_frac_difficulty_impossible 0.2
bot_attackdelay_frac_hipfirerange 0.75
bot_attackdelay_frac_maxrange 1
bot_attackdelay_frac_outofrange 0.5
bot_attackdelay_frac_outsidefov 0.5
bot_aim_aimtracking_base 0.4
bot_aim_aimtracking_frac_impossible 0.7
bot_aim_angularvelocity_frac_impossible 1.2
bot_aim_angularvelocity_frac_sprinting_target 1.6
bot_aim_attack_aimtolerance_frac_impossible 0.5
bot_aim_angularvelocity_frac_hard 1.3
bot_silhouette_range_movement 4000
bot_damage 0.25
ins_bot_retreat_to_cover_range 512
bot_recoil_multiplier 0.3
bot_attack_aimtolerance_newthreat_amt 1.5
ins_bot_attack_pistol_fire_rate 3
ins_bot_change_difficulty 1
ins_bot_enemy_seen_notify_distance 400
ins_bot_friendly_death_hearing_distance 200
ins_bot_radio_range 1500
bot_attack_aimpenalty_time_frac_dark 1.6
bot_attack_aimpenalty_amt_close 25
bot_attack_aimpenalty_amt_far 45
bot_attack_aimpenalty_time_close 0.85
bot_attack_aimpenalty_time_far 8
bot_hearing_silenced_weapon_sound_reduction 0.65
ins_bot_suppressing_fire_duration 5.0
ins_bot_suppress_visible_requirement 0.25
bot_vis_recognizetime_base 0.8
bot_vis_recognizetime_frac_easy 0.7
bot_vis_recognizetime_frac_hard 0.5
bot_vis_recognizetime_frac_impossible 0.4
nav_spawn_enemy_maximum_distance_conquer 5000
nav_spawn_enemy_minimum_distance_conquer 1000
nav_spawn_enemy_maximum_distance_hunt 20000
nav_spawn_enemy_minimum_distance_hunt 4000
ins_bot_arousal_frac_recognizetime_min 0.8
ins_bot_arousal_frac_recognizetime_med 0.85
ins_bot_arousal_frac_recognizetime_max 0.5
ins_bot_arousal_frac_angularvelocity_min 1.05
ins_bot_arousal_frac_angularvelocity_med 1.6
ins_bot_arousal_frac_angularvelocity_max 1.6
ins_bot_arousal_frac_aimtolerance_min 1.15
ins_bot_arousal_frac_aimtolerance_med 1.15
ins_bot_arousal_frac_aimtolerance_max 1.25
ins_bot_arousal_frac_aimtracking_min 1.9
ins_bot_arousal_frac_aimtracking_med 1.6
ins_bot_arousal_frac_aimtracking_max 0.85
ins_bot_arousal_frac_attackdelay_min 0.85
ins_bot_arousal_frac_attackdelay_med 0.7
ins_bot_arousal_frac_attackdelay_max 0.4
ins_bot_arousal_combat_max 10
ins_bot_arousal_firing_max 10
ins_bot_arousal_suppression_max 12
mp_conquer_last_man_standing_capture_speedup 2.5
mp_cp_proximity_distance 4500
mp_cp_proximity_distance_sabotage 2500
ins_bot_max_setup_gate_defend_range 1500
ins_bot_min_setup_gate_defend_range 550
sv_vote_issue_botcount_allowed 0
sv_vote_issue_botdifficulty_allowed 0
```

`ins_bot_rpg_minimum_player_cluster` is 5 here and 1 in `server_checkpoint.cfg`. Which one wins depends on engine order, which this survey did not check. An earlier static reading says 1 wins (inferred). An inference from the same reading: `bot_damage` is read only in single player. Check it before modelling it.

### What it overrides in the stock game

Respawn for both sides, counterattack odds and length, bot spawn places, healing and health. An extension needs:

- **State:** pool `remaining`, countdown, last bot respawn second, counterattack timer, idle check positions, and the revive state above.
- **Input:** hits with damage and hitgroup, deaths, captures, held item, crosshair target, class, positions, sight.
- **Random draws:** fatal `r`, respawn jitter, counterattack roll and length, spawn choice.

## FireSupport

Hooks: `weapon_fire`, `round_start`, `player_pick_squad`, `player_death`, `grenade_thrown`, `grenade_detonate` (lines 200 to 205). Also `OnTakeDamage` (lines 250, 344) and the shell's `Touch` (line 1433). Values are from `configs/firesupport.cfg`.

| Setting | `security_smoke` | `insurgent_smoke` | `security_wp` (test only) |
| --- | --- | --- | --- |
| marker grenade | `m18_us` | `m18_ins` | `m18_wp_us` |
| shell | `grenade_m777_us` | `grenade_m777_ins` | `grenade_m777_wp_us` |
| shells, spread | 27, 400 | 8, 200 | 6, 350 |
| delay, duration, jitter | 8.0, 13.33, 0.3 | 10.0, 20.0, 0.5 | 8.0, 0.1, 0.0 |
| calls per round, player team | 12 | no limit | 6 |
| calls per round, bot team | no limit | no limit | no limit |
| team wait after a call, player team | 0 | 0 | 0 |
| team wait after a call, bot team | 120 | 60 | 120 |
| player cooldown, seconds | `60 x calls^0.3` | `60 x calls^0.3` | 60 |

A count of 0 in the config means no limit (line 635). The waits are `security_delay` and `insurgent_delay` (line 727). `calls` counts that player's calls in the round, including this one.

Rules in order:

1. A player throws the marker. This is `weapon_fire` (line 580). Bots are never blocked by the class cvar (line 598).
2. The team limit, team wait and player cooldown are tested. The cooldown starts now (line 649).
3. When the grenade detonates, the target is its position plus 20 units up (line 697).
4. A ray goes up to the skybox. If it fails, 2 rings of 8 points within 256 units are tried (line 1666).
5. No sky means a refund. Else the team count drops and the team wait starts.
6. After `delay` s the first shell spawns (line 1364). Its offset is angle `uniform(0, 8 pi)` and distance `uniform(0, spread)`. So points cluster near the centre.
7. It flies straight down and explodes on impact. The next follows after `duration / (shells - 1)`, plus or minus `jitter` of that.

Team damage from these shells is multiplied by 0.5 (line 351). A hit shell also drops an `m18` smoke where it lands (line 1835).

Shell facts from the theater files:

| Shell | Damage, radius | Other |
| --- | --- | --- |
| HE, both teams | 230, 1000, penetration radius 200 | impact fuse, speed 3000 |
| white phosphorus | 50, 300 on impact | area 200 growing to 280, 17 per 0.44 s, for 20 s |

Bot classes `template_coop_specialist` can carry `m18_ins` (main checkpoint theater, line 44 and others). So **bots can call artillery** by throwing that smoke. How often they do was not checked. Player smoke is in the class `template_recon_security_coop`.

State: per team counts and ready times, per player call count and ready time, live barrages. Draws: shell angle, distance and interval.

## gg2_damage

Hooks: `OnTakeDamage` for every client (line 115) and `TraceAttack` on bots (line 119). `gg_defib_team_damage` 34, bomber values 500 and 35. IED falloff: factor 2.2 on both, distance 75 on main and 176 on test.

Rules in order:

1. Bullet hit on a bot bomber: head damage times 500, any other hit group exactly 35 (line 165). This applies before the engine's own scaling (inferred).
2. Blast from `grenade_ied`: `damage / 2.2^(distance / falloff distance)`, and nothing else applies (line 281).
3. Defib hit on a teammate: 34 (line 216).
4. Bullet or slash by a human player on the own team: damage divided by 2.2 (line 305).
5. Else a one-shot weapon sets damage to 1024 (line 258). This counts for bots too.

One-shot weapons: `defib`, `kabar`, `sandstorm_kabar`, `sandstorm_m24`, `sandstorm_mosin`, `vietnam_m40`, `enfield`, `kar98`, `springfield`, `remingtonmsr`, `m40a1`, `mosin`.

No state and no random draws.

## gg2_burn

Hooks: `player_hurt`, `player_death` (lines 51, 52), `OnTakeDamage` (line 63), `OnPlayerRunCmd` (line 66), timer 1 s (line 57). No cvars.

Fire weapons: `molotov`, `anm14`, `m203_incid`, `gp25_incid`, `m777_wp_us`.

- A hurt by a fire weapon ignites the victim for 7 s (line 130), either team.
- Each flame damage event is set to 0.5 (line 152). The engine's flame rate is not in the source.
- Every 1 s a burning player ignites others within 95 units who are not prone, for 7 s (line 156). Team does not matter.
- Going prone puts the fire out (line 66).

State: burn time left per player.

## gg2_bomber (test only)

Hooks: `player_pick_squad`, `player_spawn`, `player_hurt`, `player_death` (lines 176 to 179), `OnTakeDamage` (line 284), a repeating loop (line 271). The cfg sets only `gg_bomber_roam_interval 7`. The rest are defaults.

- A bot of a bomber class is armed with chance 1.0 and drops its guns. The stock melee behaviour then runs it at players.
- From 3.0 s after spawn, a visible player within 250 units makes it light the fuse.
- It explodes 1.0 s later as a real `grenade_ied`, so the falloff of `gg2_damage` applies.
- A hit before that can set it off: chest 0.5, limb 0.25, explosive 0.75, fire 0.15.
- A headshot or a melee kill never sets it off.

`gg2_damage` alone also runs on main, where the bomber keeps its pistol and knife.

State: armed, lit, fuse end. Draws: armed, panic.

## gg2_heavy_ammo (test only)

Hook: `weapon_fire` (line 110). Values from `configs/heavyammo.cfg`, for the M107 only. Cooldown 0.25 s, suppression radius 500 (arousal 12), self damage on.

| Round | Splash radius | Damage | Type | Burn |
| --- | --- | --- | --- | --- |
| Mk 211 | 260 | 150 | blast | 3 s within 130 |
| API | 180 | 45 | burn | 7 s within 180 |

On a shot (line 421), a ray from the shooter finds the impact point (line 467). Then, for each living player:

- An enemy within 500 units of the impact is suppressed, with or without cover (line 516).
- Beyond the splash radius, or without a clear line from the impact, nothing more happens (line 520).
- Damage is `max x (1 - distance / radius)`. A value under 1 is dropped (line 522).
- Within the burn radius, the victim is also ignited for the burn time (line 535).

Teammates are hit because `mp_friendlyfire` is 1. The shooter can hit himself.

## gg2_bot_smoke_suppress (test only)

Hooks: `weapon_fire`, `round_start` (lines 458, 459) and engine detours from `gamedata/tug2.games.txt`. It seeds a bot's vision so that the stock suppressing fire shoots into smoke.

Cfg: enabled 1. Chance 0.25 per 2.0 s, classes `grenade_m18,grenade_smoke`, radius 250, range 1500. Smoke life 18 s, arousal cap 6.5, reseed cooldown 8 s, no pursuit 6 s. A line of fire is required. Each sweep takes the players inside a smoke cloud and the bots in range (`gg2_bot_smoke_suppress.md`). It marks the player as glimpsed and then lost. The stock code aims and adds its own scatter. The engine gates, for example a minimum arousal, were **not** read in the code. Read them before building this one.

## Small plugins

| Plugin | Hooks | Rules and values |
| --- | --- | --- |
| `gg2_cache_protect` | `round_start` (31), cache `OnTakeDamage` (151) | In checkpoint, damage to `obj_weapon_cache` is 0 during a counterattack. |
| `gg2_weapon_spam` | `weapon_deploy`, `round_end`, `player_disconnect` (57 to 59), timer 0.1 s (88) | Human players only. Over 100 ticks (10 s) of held fire with a listed machine gun drops it, burning for 5 s. Releasing fire resets the count. |
| `d_dy_pull_rag` | `OnPlayerRunCmd` (376) | Crouch, not forward or firing, hold sprint, aim at a body within 80. The body stays 32 units ahead. The drag breaks past 300. |
| `bot_flashlights` | `player_spawn`, `weapon_deploy` (26, 27) | Each bot spawn draws 0.4 (default) for a flashlight that stays on. |
| `gg2_supply` | `round_start`, `player_team` (26, 29) | Raises tokens to 100 for players and 35 for bots. It never lowers them. Game cvars also set `mp_supply_token_base 120`. |
| `restrictedarea` | `server_spawn`, `game_init`, `game_start`, `game_newmap` (32 to 35) | Removes every `ins_blockzone`. |
| `gg2_kill_entities` | `round_freeze_end` (285) | Removes effects per map. It also removes break doors on `dedust1p2_aof` and sets fog far distance 8500 on some maps. |

The machine guns are the Galil SAR, M249, M240, RPK, XM8, MG42, MK46, M60 and Pecheneg names, plus the three `doi2ins` ones.

## Not checked

- No engine or server run. Every number is from the source, the configs or the theater files.
- The theater choice after map changes, and theater values that differ between main and test.
- The stock rules that the plugins rely on: player respawn, counterattack, flame damage rate.
- Hunt, conquer and survival modes.
