# Game mechanics inventory

This page lists every game mechanic that can change how a checkpoint round plays out. For each one it says what the mechanic does, where the numbers come from, whether it changes how we evaluate a map, and whether the simulator models it. It is the base for the simulator's settings profiles and the curriculum's feature switches.

## How to read this page

Sources use short names. File names are relative to the tug2 reference repository, commit `9a2b630`.

| Short name | Meaning |
|---|---|
| theater player | `theaters/vendor/tug-scripts-3.9/theater_tug_39_base_player.theater` |
| theater weapon | `theaters/vendor/tug-scripts-3.9/theater_tug_39_base_weapon.theater` |
| theater ammo | `theaters/vendor/tug-scripts-3.9/theater_tug_39_base_common_ammo.theater` |
| theater explosives | `theaters/vendor/tug-scripts-3.9/theater_tug_39_default_weapon.theater`, block `explosives` |
| theater gear | `theaters/vendor/tug-scripts-3.9/theater_tug_39_default_gear.theater` |
| theater checkpoint | `theaters/vendor/tug-scripts-3.9/theater_tug_39_default_checkpoint.theater` |
| server cfg | `server config/main/opt/insurgency-server/insurgency/cfg/server.cfg` |
| checkpoint cfg | `server config/main/opt/insurgency-server/insurgency/cfg/server_checkpoint.cfg` |
| bots cfg | `server config/main/opt/insurgency-server/insurgency/cfg/betterbots.cfg` |
| respawn cfg | `server config/main/opt/insurgency-server/insurgency/cfg/sourcemod/plugin.respawn.cfg` |
| bm2_respawn | `plugins/sourcemod/scripting/bm2_respawn.sp` (the cvar defaults in code) |

The theater files are the TUG scripts that the owner's servers load. The page gives a number and its key only. It never copies theater text. Theater keys are written as `block/key`.

Two rules about the numbers:

- A plugin default in code is not the value on the live server. If the respawn cfg or the bots cfg sets the cvar, that value wins, and the page gives that one.
- A value marked **pending operator** is not readable from the files that agents can see. The operator request for this page lists what to read.

The decision column uses three words. **In** means the simulator models it now or in the next simulator step. **Later** means the simulator does not model it yet, and the page says what would make us add it. **Out** means we do not plan to model it.

The column "Map evaluation" says **yes** if the mechanic can make one map play differently from another map. A mechanic that is the same on every map is **no**. It still can change the numbers, but it does not rank maps.

## Health and damage

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Damage by hit group | Each hit group multiplies the damage of a hit. Head 3, chest 3.00, stomach 2.50, arms 1.60 and 1.65, legs 0.70 and 0.75. | theater player: `damage/DamageHitgroups/*`. Each ammo type also has a table `DamageHitgroups` (all 1.00 in the base ammo). | no | **Later.** The engagement model gives a kill rate, not hits. Hit groups matter when weapon and armour choice is trained (loadout stage). |
| Bullet damage and range | Damage per bullet falls from 100 at distance 10 to 60 at distance 8000 (base ammo). | theater ammo: `default_m16a1/Damage`. | no | **Later.** The distance falloff of the kill rate is already fitted (`half_distance`). |
| Armour | Armour gear scales the hit group multipliers: light armour 0.40 on chest and stomach, heavy armour 0.10. Head and limbs stay 1.00. | theater gear: `sec_light_armor/DamageHitgroups`, `sec_heavy_armor/DamageHitgroups`. | no | **Later**, with loadouts. A fixed armour value goes into the observation (loadout item). |
| Wounds and fatal chance | A kill is "minor", "moderate" or "critical" by the damage taken: up to 100 is minor, up to 300 is moderate (live values). A kill is fatal (no revive) by chance 0.10, head 0.375. Fatal damage limits: chest 170, head 200, limb 180, burn 80, explosive 220. | respawn cfg: `sm_minor_wound_dmg`, `sm_moderate_wound_dmg`, `sm_respawn_fatal_chance`, `sm_respawn_fatal_head_chance`. Limits are code defaults in bm2_respawn: `sm_respawn_fatal_*_dmg`. | no | **Later**, together with revive (see plugins below). |
| Bleeding | There is no bleed cvar (`find bleed` on the round server finds none), and the theater player block has no bleed-out. | none found | no | **Out.** |
| Regeneration | The theater player block has an empty `health` key. Players do not regenerate. Only a medic, a medpack or a resupply restores health. | theater player: `health` (empty). | no | **In.** The simulator has no regeneration today, which matches. |
| Bot damage scale | Bots deal 0.25 of normal damage on the owner's servers. | bots cfg: `bot_damage`. | no | **Later.** Needed when puppets and stock bots are compared with calibration. |
| Penetration | Bullets pass through materials with a power per material (for example wood 30, concrete 50). Maximum distance 300. | theater player: `damage/BulletPenetrationPower/*`, `damage/max_penetration_distance`. | yes (thin walls) | **Later.** Sight lines already ignore it. Add it only if the engine confirmation shows kills through walls. |

## Weapons

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Recoil | Recoil grows by 2.5 per shot for up to 5 shots, and resets after 0.3 s. Stance and weight scale it (`Recoil*FracByWeight`). | theater weapon: `recoil/recoil_additional_rest_per_shot`, `recoil_rest_max_shots`, `recoil_shot_reset_time`. | no | **Later.** The kill rate folds recoil in. Per-weapon recoil comes with the loadout stage. |
| Sway | The aim wanders. The radius is 0.2 in prone, 0.4 crouched and 1.0 standing, and it grows with low stamina, speed and suppression. Suppression multiplies the radius by 1 + 0.02 × level (1.0 at level 0, 3.0 at level 100) and the sway speed by 1 + 0.005 × level (see [Suppression in the server library](#suppression-in-the-server-library)). | theater weapon: `sway/sway_radius_*_frac`, `SwayRadiusByStamina`, `SwayRadiusFracBySpeed`, `SwayRadiusBySuppression`, `SwaySpeedBySuppression`. Server library: `CINSPlayer::SimulateBreathing`. | no | **Later** for stamina and speed. Stance factors in the engagement model stand in for them. **In before policy training** for the suppression part (owner, 2026-12-04). |
| Accuracy by stance and movement | Same keys as sway and recoil. Moving makes the aim worse. | theater weapon: see above. | slightly | **In** for stance (the model has stand and crouch). **Later** for movement. |
| Suppression | Incoming fire raises a suppression level from 0 to 100. An enemy bullet counts when its path passes within 64 units of the player's head (a near miss or a hit). It adds `SuppressionIncrement` (60 in the base ammo) × (1 − resistance) × (1 − d²/4096), where d is that distance. A player resists by 0.15 and recovers at 25 per second. Bots get suppression by the same rule as players. The level worsens sway (radius up to 3 times at 100). Humans also see a screen effect. | theater player: `suppression/suppression_resistance`, `suppression_recovery_rate`. theater ammo: `default_m16a1/SuppressionIncrement`. Server library: see [Suppression in the server library](#suppression-in-the-server-library). | yes (long open lanes) | **In before policy training** (owner, 2026-12-04). It stays later for the ranking test. The screen effect is a perception effect for humans: **not modeled**. |
| Weapon classes | Rate of fire, range and magazine size differ by weapon. | Weapon blocks in `theater_tug_39_default_weapon.theater` and the ammo types in theater ammo. | no | **In** as four classes (rifle, SMG, shotgun, sniper) in the engagement model. Real per-weapon values come with loadouts. |
| Bot aim and reaction | Bots recognise a target after 0.8 s (normal), retarget in 0.4 to 0.75 s and fire bursts of 1 to 3 s. | bots cfg: `bot_vis_recognizetime_base`, `bot_attack_retarget_*`, `bot_attack_burst_*`. | no | **In.** `reaction_time` is fitted. These values are the prior for the stock-bot comparison. |

### Suppression in the server library

These facts come from static analysis of the server library `server_srv.so` in `/workspace/game-libs/server/insurgency/bin/`. Its sha256 is `5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483` (from `MANIFEST.sha256`). An offset is the address of the symbol or the instruction in that file. The tug2 reference repository has no code or offsets for how a player gets suppressed. Its suppression notes (`gamedata/tug2.games.txt`, `gg2_bot_smoke_suppress`) are about when bots fire to suppress. The `player_suppressed` event that `gg2_stats2.sp` counts comes from `CINSPlayer::IncrementSuppression`.

The suppression level is a number from 0 to 100 on each player. A value marked **needs measurement** is not settled by static analysis. The engine measurement that follows this inventory settles it.

| Fact | Value | Source (symbol, offset) |
|---|---|---|
| Switch | The cvar `sv_allow_suppression` turns suppression on. Its default is `1`. With `0`, no fire adds suppression. | `sv_allow_suppression` (registered at `0x128696`). Read at the start of `CINSPlayer::IncrementSuppression` (`0x286b20`). |
| Who is tested | For each bullet, the server tests every connected, live player who is not the shooter and not on the shooter's team. There is no suppression of teammates. | `TraceBullet` (`0x212210`), player loop from `0x214dcb` to `0x21502e`. |
| Shape of the near-miss test | The server takes a vertical segment from the player's eye position down 24 units. It takes the point on that segment that is closest to the bullet's path. It measures the distance d from that point to the bullet's segment, from the shot's start to the end of the trace. | `IntersectRayWithRay` call at `0x214f51` (segment length 24 at `0x214ebb`), `CalcDistanceSqrToLineSegment` call at `0x214fb0`, `CINSPlayer::EyePosition` through the call at `0x214e91`. |
| Near-miss radius | A bullet counts when d is less than 64 units (d² less than 4096). A hit counts too, because a bullet that hits the head region has d near 0. | `CINSPlayer::IncrementSuppression`, test at `0x286b99` (4096.0). |
| Amount per bullet | The bullet adds `SuppressionIncrement` × (1 − resistance) × (1 − d²/4096). The falloff is linear in d², so a bullet at 32 units gives 0.75 of the full amount. With the base ammo (60) and resistance 0.15, a bullet through the head adds 51. | Increment read from the ammo definition at `0x21500f`. Formula from `0x286ba2` to `0x286bd2` (factor 1/4096 at `0x286ba2`, resistance read at `0x286bb9`). |
| Cap | The level never goes above 100. When the level is already 100, a bullet adds nothing. | `0x286c00` to `0x286c24` (100.0). |
| Walls and cover | The server does no extra trace between the bullet path and the player. The bullet's segment ends where the bullet trace stops. A bullet that hits cover in front of a player counts when its path up to the impact passes within 64 units of the head. A bullet that stops at cover farther than 64 units from the head does not count. | No trace call in the loop from `0x214dcb` to `0x21502e`. |
| Bullets that pass through | **Needs measurement.** The test uses the segment of the current trace. Static analysis did not settle whether a bullet that passes through a wall is tested again on its segment after the wall. | `TraceBullet` (`0x212210`). |
| Recovery | The server updates the level every 0.1 s. A hold time must first run out (bullets add no hold time, other sources add up to 20 s). Then each update subtracts `suppression_recovery_rate` × the frame time. **Needs measurement:** the real decay per second. The update subtracts one frame time per 0.1 s, so the decay can be slower than 25 per second. | `CINSPlayer::UpdateSuppression` (`0x285820`): 0.1 s interval at `0x28590b`, hold time at `0x285923`, decay at `0x28594e` to `0x285966`. Hold time cap 20.0 in `IncrementSuppression` at `0x286bf0`. |
| Other sources | Explosions, the flashbang and a passing rocket also add suppression, through `CINSPlayer::IncrementSuppressionServer`. The inventory does not list their amounts. | Calls from `CINSRules::RadiusDamage` (`0x2319ba`), `CFlashBangGrenade::RadiusFlash` (`0x658dd0`, `0x658e30`) and `CRocketSuppressTrigger` (`0x65d589`, `0x65da86`, `0x65e136`). |
| Bots | Bots get suppression by the same rule as players. The loop and `IncrementSuppression` do not test `IsBot`. They test only that the player is alive and set up to play. A bot counts as suppressed when its level is more than 35. Bot aim and bot stance also read the level. **Needs measurement:** how much the level changes bot aim. | `CINSPlayer::IncrementSuppression` (vtable calls `IsAlive` at `0x286b69` and `IsPlayerSetupToPlay` at `0x286b85`). `CINSNextBot::IsSuppressed` (`0x74b860`, level × 0.01 compared with 0.35). `CINSNextBot::FireWeaponAtEnemy` (`0x74ae70`) and `CINSBotBody::DetermineCurrentStance` (`0x746de0`) call `CINSPlayer::GetSuppressionFrac`. |
| Sway curve | When the level is above 0, the sway radius is multiplied by the curve `SwayRadiusBySuppression` at the level. The sway speed is multiplied by `SwaySpeedBySuppression` the same way. A curve is a list of points (level, factor). Between two points the factor is linear in the level. Past the last point it keeps the last factor. The theater gives radius 1.0 at 0 and 3.0 at 100, so the radius factor is 1 + 0.02 × level. The speed curve is 1.0 at 0 and 1.5 at 100, so the speed factor is 1 + 0.005 × level. | `CINSPlayer::SimulateBreathing` (`0x2941d0`): level test at `0x294514`, radius curve read at `0x294555`, interpolation at `0x294e50`, speed curve read at `0x294611`. The curves are read into the weapon definition by `weaponDefinition_t::InitFromKV` at `0x2d3636` and `0x2d364d`. Points: theater weapon `SwayRadiusBySuppression`, `SwaySpeedBySuppression`. |
| How sway moves a shot | **Needs measurement:** how far a sway radius moves the point of aim in degrees, so that the simulator can turn the factor into a hit chance. | `CINSPlayer::SimulateBreathing` (`0x2941d0`). |
| Screen effect | A suppressed human sees a screen effect, which the library names `screen_suppression_bullet`. The client draws it. Static analysis of the server cannot say if it blurs or darkens the screen. It changes what a human sees, not the aim. It is a perception effect and is **not modeled**. | String `screen_suppression_bullet` in `server_srv.so`. The client library was not analyzed. |

## Inventory

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Ammo and magazines | A player carries a count of magazines. The base ammo carries 12 magazines of 20 to 30 rounds. | theater ammo: `<ammo type>/carry`, `<ammo type>/magsize`, flag `AMMO_USE_MAGAZINES`. | yes (long fights drain ammo far from resupply) | **In**, with resupply (decision 72). The kit gives magazine count and size. |
| Reload | A reload takes a fixed time per weapon and can be blocked in sprint, jump or crawl. | theater weapon: `player_restrictions/allow_reload_*`. The theaters carry only a multiplier, `reload_speed` (1.25 to 2.0 by weapon), on the length of the reload animation. Base seconds: **measured** for five weapons, see "Measured weapon values". | no | **In**, a fixed time per weapon class. |
| Racking | A weapon racks (chambers a round) on its first draw after the game gives it, and on its first draw after a resupply. The rack makes that draw longer: the m4a1 can fire 2.25 s after the draw instead of 0.72 s. A press of fire does not start the rack and does not make it shorter. The first shot comes when the rack ends. A weapon that fired, then was dropped and picked up again, needs no rack. Measured values for five weapons: see "Racking" under "Measured weapon values". | The owner. Engine measurement by the measurement puppet (the `rack` and `rack_kit` lines, see `docs/dev/puppet-protocol.md`), values in `tests/fixtures/engine_golden.json`. tug2 has no rack, chamber or deploy code. | no | **In** for the simulator and the policies: a delay on the first shot of each weapon until it is racked, and a habit to rack all weapons after a spawn, which a policy can learn or a script can do. |
| Explosives carried | Frag 4, smoke grenade 3, M84 flash 4, molotov 2, incendiary 2, RPG 1, C4 1, 40 mm launcher rounds 3 to 5. | theater ammo: `grenade_*/carry`, `rocket_rpg7/carry`. | no | **In**, as a limited count (decision 72). |
| Supply points | A player spends supply points on the kit. A class has a budget, and each item has a cost. The checkpoint cfg sets 120 for players and 120 for bots, so the plugin defaults (100 for players, 35 for bots) do not apply to the bot value. The class templates list the allowed items. | checkpoint cfg: `mp_supply_token_base`, `mp_supply_token_bot_base`. supply plugin: `plugins/sourcemod/scripting/gg2_supply.sp`, cvars `sm_supply_player_tokens`, `sm_supply_bot_tokens` (code defaults). Item cost: `weapon_cost` and `gear_cost` per item. The main config sets `mp_supply_token_base 120`. `sm_supply_player_tokens` is not set in any main `.cfg`, so the plugin default applies; the live value is **pending operator** (rcon). | no | **In** for the loadout stage (bot chooses the kit within the budget). |
| Kits and classes | The security squads are two fireteams of 6 with a fixed list of class templates per slot. The insurgents have six cells of 8. | theater checkpoint: `teams/security/squads/*`, `teams/insurgents/squads/*`. Allowed items: `allowed_items` in `theater_tug_39_default.theater`. | no | **In** for the loadout stage. The team policy picks the class mix within these slots. |
| Medpacks | A medpack gives 3 uses. | theater ammo: `healthkit/carry`. | no | **Later**, with revive and heal. |

## Resupply

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Resupply zones | A player in a resupply zone gets health and ammo back and pending kit changes. The zones are map entities. The generator makes them too. | Map entities (the corpus). The cooldown is below. | **yes** (where the zones are, how far they are from the fight) | **In.** |
| Resupply delay, penalty and grace | The engine uses a delay, a penalty and a grace period, not a flat cooldown. Engine defaults: co-op delay base 20 s, max 40 s, penalty 10 s per resupply, grace 15 s, initial grace 30 s, penalty reset after 45 s. The checkpoint cfg sets the co-op delay base to 15, the max to 15 and the penalty to 0, and these win. With penalty 0 the delay is a flat 15 s. The grace values (15, 30) and the penalty reset (45) stay at the engine defaults; they have no effect while the penalty is 0. | Engine cvars: `mp_player_resupply_coop_delay_base` 20, `_coop_delay_max` 40, `_coop_delay_penalty` 10, `_coop_grace` 15, `_coop_grace_initial` 30, `_coop_penalty_reset` 45. Checkpoint cfg: `mp_player_resupply_coop_delay_base`, `_coop_delay_max`, `_coop_delay_penalty` (and the non-co-op `mp_player_resupply_delay_base`, `_max`, all 15). | no | **In**, as a flat 15 s delay. |
| Supply gain | Supply points a player earns: 1 per `mp_supply_gain`, and 1 each for an objective capture, a destroyed objective and a regroup. A kill assist gives 1 after 5 assists. The checkpoint cfg sets the four `mp_supply_rate_*` values to 0. | Engine cvars: `mp_supply_gain` 1, `mp_supply_kill_assist_threshold` 5, `_kill_assist_amount` 1, `_obj_cap` 1, `_obj_destroyed` 1, `_regroup` 1. Checkpoint cfg: `mp_supply_rate_*`. | no | **Later.** Add it with the loadout stage, when kit changes cost points. |
| Ammo caches | A cache gives ammo to players within 80 units. A loop runs every 8 s. | bm2_respawn: `sm_ammo_resupply_range`, `sm_resupply_delay` (code defaults). Live override: none found in the cfg files. | yes | **Later.** Only the zones are in at first. |
| Pending kit change | A kit change applies at the next respawn or resupply. | Game behaviour. Confirmed by the owner (decision 72, addendum). | no | **In.** |

## Movement

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Speeds | Prone 54, crouch walk 46, crouch run 108, walk 80, run 170, sprint 288 units per second. Side step 0.60, back step 0.65. Weight changes acceleration and friction a little. | theater player: `speed/speed_prone`, `speed_crouch_walk`, `speed_crouch_run`, `speed_walk`, `speed_run`, `speed_sprint`, `frac_side_move`, `frac_back_move`, `*ByWeight`. | **yes** | **In** (the movement speeds are a fixed human limit). |
| Sprint stamina | Stamina is 120 for a light kit and 40 for the heaviest, between by weight. Sprint takes 2.5 per second, regain is 2.5 per second, a jump takes 15, damage takes 0.25 per point. | theater player: `stamina/StaminaMaxByWeight`, `stamina_sprint_take`, `stamina_regain`, `stamina_jump_take`, `stamina_dmg_take`. | yes (long open runs) | **Later.** Add it with the kit weight, because weight sets the stamina. |
| Lean | Lean offsets are 14, 11 and 8 (left) and 27, 25 and 8 (right) by stance. Lean speed is 3.8. | theater player: `lean/lean_left_offset_stance`, `lean_right_offset_stance`, `LeanSpeedByWeight`. | yes (peeking) | **Out** for now (design part 8). The "peek" primitive covers it. |
| Crouch and prone | Speeds above. Prone limits the turn. Crouch gives the target factor 0.7 in the model. In a crouch-only nav area (attribute `CROUCH`), the simulator takes every player as crouched: its eye is at `exposure.CROUCH_EYE_HEIGHT` (40 units) for sight, and it gets the crouched target factor. | theater player: `turning/*`. | yes (cover height) | **In** for stand and crouch. **Later** for prone. |
| Slide | A sprint, then crouch, ends in a slide (the "baseball slide"). Sprint forward, then let go of sprint and press crouch in the same command. Measured in the engine: the slide is the same for all five weapons. On flat ground and down a 15° slope it covers 136.7 units in 0.531 s. The speed is 236 units per second at the press, 270 for the next 0.4 s (faster than the sprint speed the puppet reached), then 204, and the slide ends at 108 (the crouch run speed). The eye is at crouch height (44 units) for the whole slide, and the player ends crouched (stance 1). The player can aim while sliding but cannot fire. The player does not slide up a 15° slope. A sprint of 1.5 s slid. A second slide 1.5 s after the end of the first one slid, so any pause between slides is shorter than that. | The owner. theater player: `slide/min_sprint_time` (1.2 s), `slide/DistanceByWeight`, `slide/SpeedByWeight`. Engine measurement by the measurement puppet on `fixture_measure` (builder `sha-d611202fbfdf`, #1097): 1 to 10 tries per weapon, variant and ground; the values are in `tests/fixtures/engine_golden.json`. The game state that shows a slide is bit `0x40` of `m_iPlayerFlags` (the netprop dump of #1097 has no separate slide netprop). Sprint threshold: more than 1.2 s and at most 1.5 s, measured. Of the short flat sprints tried (0.6, 0.9, 1.2 and 1.5 s), only the 1.5 s try slid; these three are the three flat tries that did not slide. The `slide_thresholds.sprint.longest_failed` value of 2.0 s comes from the uphill tries (a 2.0 s sprint that does not slide because of the slope), not from a sprint that was too short. | yes (open gaps) | **Later** for the simulator core. **In** for the curriculum's L0 movement skills. |
| Ladders, jump height, mantling | Climb speed is 120 units per second. Jump height is an engine constant with no cvar. The game has no mantle. | Engine cvars: `ladder_climb_speed` 120, `ladder_mountdot` 0.5, `ladder_horizon` -0.3. Standing jump apex: **49.75 units, measured in the engine** by the measurement puppet on `fixture_measure` (builder `sha-fb647cef20d6`, 5 tries, #749). The game has no mantle or vault: the `hold` and `double` mantle inputs clear exactly the ledges a standing jump clears. The highest ledge a standing jump clears is **48 units** (ledges at 32, 36, 40, 44 and 48 cleared; 52 to 88 not), measured by the measurement puppet on `fixture_measure` (builder `sha-91b5397`, #749). A crouch-jump clears **48 units**, the same as a standing jump: the `hold`, `double` and `crouch` inputs all clear 48 and none clears 52 or more (builder `sha-4b8bc62`, #749). **Ledge rule for the generator:** the maximum climbable ledge is 48 units. Cover, steps and ledges a player must climb are at most 48 units high, or clearly unclimbable (64 units or more); heights from 49 to 63 are not allowed on a route. | yes (some maps use ladders) | **In.** The nav graph and the simulator use a climb speed of 120 units per second (`navgraph.LADDER_SPEED`) and a highest climbable rise of 48 units (`navgraph.JUMP_HEIGHT`). |

## Explosives (decision 72)

All numbers are in the theater explosives block, key `<entity>/<key>`. Keys: `DetonateDamage` (damage), `DetonateDamageRadius` (radius), `FuseTime` (seconds).

| Item (entity) | Damage | Radius | Fuse | Notes |
|---|---|---|---|---|
| Frag (`grenade_m67`, `grenade_f1`) | 160 | 750 | 4 | Penetration radius 40. |
| 40 mm HE (`grenade_m203_he`) | 170 | 600 | 0 (impact) | |
| RPG-7 (`rocket_rpg7`) | 230 | 1000 | impact | Top speed 2600. |
| AT4 (`rocket_at4`) | 230 | 1000 | impact | Top speed 3500. |
| C4 and IED (`grenade_c4`, `grenade_ied`) | 380 | 1200 | 0.5 | Penetration radius 240. |
| Flash (`grenade_m84`) | 6 | 1500 | 1.8 | Flash lasts 12 s (`DetonateFlashDuration`). |
| Smoke (`grenade_m18`) | none | n/a | 3.5 | Smoke cloud duration has no cvar; it is in the particle or effect definition: **pending operator**. The `gg2_bot_smoke_suppress` default is 18 s (cvar `sm_bot_smoke_suppress_smoke_life`, not the game value). |
| Molotov (`grenade_molotov`) | 100 | 240 | 0 | Fire area radius 240 to 260 (`AreaDamageMinRadius`, `AreaDamageMaxRadius`). |
| Incendiary (`grenade_anm14`) | 100 | 240 | 1.8 | Fire area radius 120 to 160. |
| 40 mm incendiary (`grenade_m203_incid`) | 100 | 300 | 0 | |
| Friendly fire | Explosives hurt teammates (`mp_friendlyfire_explosives 1`). | server cfg | | |

What the map changes: whether a blast reaches around a corner, and where a thrown grenade can land. Map evaluation is **yes**. Decision: **in** (decision 72). Frags, launchers, C4 and IEDs, smoke, flash and fire are all modelled. The radius and damage above are fixed facts. Calibration fits only the usage parameters. The bomber-class IED bot (below) is **later**.

### Throwables: cooking, cancelling and death while armed

Cooking means that a player holds an armed grenade before the throw, so the grenade detonates sooner after the throw. Cancelling means that a player puts an armed grenade away without a throw. These two things and a death while the grenade is armed change how soon a grenade detonates and where.

The table lists each throwable in the stock kits. A kit has the throwable when the throwable is in `allowed_items` or `buy_order` of a stock player template in the theater report (`/workspace/ops-logs/1004/theater_records.json`, see "Weapon numbers from the theater report"). The theater values come from that report. Key `theater/explosives/<entity>/fusetime` gives the fuse, and `theater/explosives/<entity>/cookable` gives the cook flag. All six thrown grenades have the same throw speeds: `explosives/grenadethrowspeed` 1000 (620 when prone), `explosives/grenaderollspeed` 425 (350 when prone) and `explosives/grenaderollupspeed` 250 (200 when prone), keys under `theater/weapons/<weapon>/`.

The engine measurement checks each theater value and measures the values that the theater does not hold. The measurement puppet writes the `grenade`, `grenade_cancel` and `grenade_death` lines (see `docs/dev/puppet-protocol.md`). The values are `pending` in `tests/fixtures/engine_golden.json` until the operator's run.

| Throwable (weapon, entity) | Kits | Fuse (theater) | Cook (theater) | Cancel | Death while armed | Decision |
|---|---|---|---|---|---|---|
| Frag (`weapon_m67`, `grenade_m67`) | Security | 4 s | not set: **pending measurement** | **pending measurement** | **pending measurement**: where it falls, the time to detonation, the damage to a teammate next to the body | **In.** Cooking changes the time that enemies have to escape the blast. |
| Frag (`weapon_f1`, `grenade_f1`) | Insurgents | 4 s | not set: **pending measurement** | **pending measurement** | **pending measurement** | **In**, the same as `weapon_m67`. |
| Flash (`weapon_m84`, `grenade_m84`) | both | 1.8 s | not set: **pending measurement** | **pending measurement** | **pending measurement** | **Later.** Add it with the flash effect. |
| Smoke (`weapon_m18`, `grenade_m18`) | both | 3.5 s | not set: **pending measurement** | **pending measurement** | **pending measurement** | **Later.** A cooked smoke only moves the start of the cloud a little. |
| Molotov (`weapon_molotov`, `grenade_molotov`) | Insurgents | 0 s (on impact) | 0 (no) | **pending measurement** | **pending measurement**, also whether it burns where it lands | **Later.** Add it with the fire area. |
| Incendiary (`weapon_anm14`, `grenade_anm14`) | Security | 1.8 s | 1 (yes) | **pending measurement** | **pending measurement**, also whether it burns where it lands | **Later.** Add it with the fire area. |
| C4 and IED (`weapon_c4_clicker`, `weapon_c4_ied`) | Security (C4), insurgents (IED) | 0.5 s after the remote trigger | not set | not measured | not measured | **Later.** A remote trigger sets them off (`explosives/remotedetonation` 1), so they have no pin, no cook and no throw fuse. The measurement does not cover them. |

The measurement gives these values for each thrown grenade:

- The fuse from the pin pull to the detonation for an uncooked throw and for a throw after a known cook, and whether the fuse starts at the pin pull or at the release (`grenade_fuse`).
- The distance of each throw mode (overhand and underhand) on flat ground (`grenade`).
- Whether a switch to another weapon puts the armed grenade away without a detonation, the time until the next weapon can fire, and whether the player keeps the grenade (`grenade_cancel`).
- For a holder that dies with the grenade armed: whether the grenade falls live, how far from the body it detonates, the time from the death to the detonation, whether the time held before the death counts, whether a fire grenade burns where it lands, and the damage to a teammate next to the body (`grenade_death`).

## Objectives and the round

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Capture time | One attacker needs 30 s. Progress does not decay (`deteriorate` 0). More attackers speed it up: rate 0.25 per extra attacker, up to 5. Players count for a capture within 3500 units. | checkpoint cfg: `mp_cp_capture_time` 30, `mp_cp_deteriorate_time` 0. Engine defaults on the round server: `mp_cp_speedup_rate` 0.25, `mp_cp_speedup_max` 5, `mp_cp_proximity_distance` 3500. The simulator defaults in `src/mapgen/sim/settings.py` (capture time 30) match; the cfg does not set the speed-up values. | yes | **In.** |
| Contested capture | Defenders inside the zone stop the capture. | Game rule. The simulator checkpoint rules. | yes | **In.** |
| Cache rules | A cache is destroyed by an attacker who stays at it (5 s in the model). Caches are frozen during a counterattack. | Cache freeze: `plugins/sourcemod/scripting/gg2_cache_protect.sp`. The 5 s is a model choice, not a game value. | yes | **In.** Ranged destroy with a launcher is **in** with explosives. |
| Counterattack | After a capture, the defenders push back for a limited time. The owner's servers allow it. The round server turns it off. Durations: 40 to 150 s on the owner's servers (`sm_respawn_min_counter_dur_sec`, `sm_respawn_max_counter_dur_sec`), final counterattack 180 s (code default `sm_respawn_final_counter_dur_sec`). | respawn cfg: `sm_respawn_counterattack_type`, `sm_respawn_min_counter_dur_sec`, `sm_respawn_max_counter_dur_sec`. | yes | **In** as a switch. Engine defaults on the round server: `mp_checkpoint_counterattack_duration` 65 and `_duration_finale` 120, `_delay` 12 and `_delay_finale` 20, `_capture_speedup` 2.0, `_wave_finale` 60. The simulator settings (durations 65 and 120, delays 12 and 20, speed-up 2.0) match. |
| Reinforcement waves | The defenders get lives by player count (15 per player on the owner's servers). Below a threshold, a reinforcement timer starts (360 s first, 300 s later; code defaults). | respawn cfg: `sm_respawn_lives_team_ins_player_count_NN`. bm2_respawn: `sm_respawn_reinforce_time`, `sm_respawn_reinforce_time_subsequent`, `sm_respawn_reinforce_multiplier`, `sm_respawn_reinforce_multiplier_base`. | yes | **In.** |
| Player lives and respawn | Security has 1 life (`sm_respawn_lives_team_sec`). A downed player waits 25 s for a respawn. Defenders respawn after 1 s. | respawn cfg: `sm_respawn_lives_team_sec`, `sm_respawn_delay_team_sec`, `sm_respawn_delay_team_ins`. Round setting: `mp_roundlives 2` in server cfg. | yes | **In.** |
| Round time | 900 s for each objective: the game resets the clock at each capture. | checkpoint cfg: `mp_roundtime`; the reset was confirmed by the operator. | no | **In.** |
| Time added per capture | None found. | No cvar adds time per capture in the stock checkpoint cfg or in tug2 (the trace's cvar list holds `mp_roundtime` and `mp_timer_` only). The owner's servers are not yet confirmed. | no | **Out** until a cvar is found. |
| Bot count | 10 to 24 bots, scaled by player count (live range). | checkpoint cfg: `ins_bot_count_checkpoint_min`, `_max`. | no | **In** as the defender counts. |

## Doors and breakable objects

The `doors` analyzer lists them for each map (`mapgen analyze doors`). Flag meanings come from the Source SDK FGD for each class, not from the game files; the operator confirms them in game.

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Doors | `prop_door_rotating`, `func_door` and `func_door_rotating`. A player opens one by touch, by use, or not at all (a trigger or script opens it). It may close by itself after a delay, may start locked or open, and swings or slides at a set speed. Sight is blocked while it is closed. | `doors` analyzer output: `opening_modes`, `auto_close_delay`, `locked`, `speed`, `open_angle`. | yes (a closed door blocks sight and costs time) | **In**, for the simulator map and the puppets. The map gets a state per door, closed or open. Sight is blocked while it is closed. A closed door costs time to pass, by its opening mode. |
| Breakable glass and thin breakables | `func_breakable_surf` and `func_breakable` with glass or a thin material. Bullets or explosives break them, by health and material. | `doors` analyzer output: `breakables`, `broken_by`, `material`, `health`. | yes (sight and cover) | **In** with sight going **through** them, as today. A flag makes them block sight until broken. |
| Destructible cover | Breakable props and brushes that explosives destroy. | `doors` analyzer output: `breakables`. | yes | **Later.** |

Open question for the owner: should generated maps place doors or breakable objects at all? No decision yet. The generator places none today.

## Lights, lasers and night vision

Lights and lasers change who sees whom. The simulator's sight has no lighting today. The decisions in the last column come from the operator.

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Flashlight attachment | A weapon upgrade in the `siderail` slot with the ability `flashlight`. The theater has one upgrade per weapon group: rail, band, shotgun, pistol, and one for a black Glock 33 pistol. Insurgent kits in the default and the 10, 12 and 14 player medic-bomber theaters use the upgrade `ins_flashlight`. | theater weapon upgrades: `base_flashlight`, `base_flashlight_pistol`, `siderail_flashlight_*`. Insurgent kits: `weapon_upgrade` `ins_flashlight`. | yes, only on dark maps | **In** for the simulator, as a light level (see below), and **in** for the traces (`light` event). |
| Laser sight attachment | A `siderail` upgrade with the ability `lasersights`. One per weapon group: rail, band, security shotgun, insurgent shotgun, pistol, black Glock 33 pistol. The base weapon file also names `attachment_laserpointer` as `laser`. | theater weapon upgrades: `base_lasersight`, `base_lasersight_pistol`, `siderail_lasersight_*`. theater weapon: `attachment_laserpointer`. | yes, only on dark maps | **In** for the traces; **in** for the simulator as a lit target (below). |
| Combined light and laser | A weapon upgrade with both abilities (`flashlight, lasersights`) exists in the theater, but it is commented out. | theater weapon upgrades: `base_laserflashlight`, `base_laserforegrip` (both commented out). | no | **Out.** Not loaded. |
| Do others see a beam or a dot, and how far | **Unknown.** The theater names a particle (`particle_attach` `Laser`) and a world model, but no range, colour or width. | none in the files agents can read. | yes | Fit from engine rounds (**pending operator**). |
| Does a light blind | **Unknown.** The theater has no blind or flash value for a flashlight. | none | yes | The simulator models it as a harder aim for a viewer who faces a lit light (below); the strength is fitted. |
| Round server rule | `mp_flashlight` is 0 on the round server. Whether it also turns off the weapon flashlight is **unknown**. | checkpoint cfg: `mp_flashlight`. | yes | **Pending operator.** |
| Bot flashlights | A cvar sets the share of bots that carry a flashlight; the live value is **pending operator**. | `plugins/sourcemod/scripting/bot_flashlights.sp`. | yes, only on dark maps | **Later**, with lighting. |
| Night-vision goggles, kit | A gear item in the `accessory` slot, cost 0, weight 0, one for security (`sec_nightvision`) and one for insurgents (`ins_nightvision`). They are in the theater under the condition `?nightmap`, so the game offers them only on maps it flags as night maps. How a map gets that flag is **unknown**. A gear slot holds one item, so the goggles take the slot of a sling. | theater gear: `sec_nightvision`, `ins_nightvision`, block `?nightmap`; keys `gear_slot`, `gear_cost`, `gear_weight`, `entity` `nvg`. | yes, only on night maps | **Out for now, revisit** when map-run data shows how often night maps are played. |
| Night-vision goggles, test server | The test server's theaters (`theater_tug_nvg_default*.theater`) let every security class buy `sec_nightvision` on any map. The insurgent goggles stay out, because insurgents are bots in Checkpoint. | `theaters/src/theater_tug_nvg_default.theater`. | no (same on every map) | **Out.** |
| Night-vision effect | A screen material, a fade in of 0.3 s and out of 0.5 s, a tone-map value of 170, dust power 1.2, and on and off sounds. Whether lights or lasers interact with the goggles (for example a laser that only the goggles show) is **unknown**. | theater gear, block `settings`: `fade_in_time`, `fade_out_time`, `fade_in_tonemap`, `dust_power`. | yes, only on dark maps | **Out for now.** If it is modelled later, the goggles swap the darkness penalty for a narrower field of view. The human traces already carry `nvg` on and off. |

### Lighting in the simulator (decision)

Lighting is **in** for the simulator:

- The simulator map gets a light level for each area.
- Detection and aim get one multiplier on the detection range and on the reaction time.
- The multiplier is best at medium light, worse in darkness, and much worse when the viewer faces a bright source: a strong light near the line of sight, or an enemy's lit flashlight pointed at them.
- A target's own lit light or laser makes the target easier to see in the dark.
- The strength is fitted from engine rounds. It is not set from the files.

## Dark maps

Everything here comes from the 13 stock maps in the corpus (names, numbers and key names only). The "Night key" column is the map script key `nightlighting`. The brightness columns are the fourth number of the BSP's `light_environment` keys `_light` (sun) and `_ambient` (sky light). The `light` column counts the point lights in the BSP.

| Map | `nightlighting` | Sun brightness | Sky ambient brightness | `light` entities | Dark? | Issues night vision? |
|---|---|---|---|---|---|---|
| `buhriz_coop` | not set | 350 | 80 | 41 | unknown | unknown |
| `contact_coop` | not set | 600 | 200 | 247 | unknown | unknown |
| `district_coop` | not set | 300 | 300 | 231 | unknown | unknown |
| `drycanal_coop` | not set | 250 | 200 | 352 | unknown | unknown |
| `embassy_coop` | not set | 500 | 300 | 682 | unknown | unknown |
| `heights_coop` | not set | 360 | 255 | 80 | unknown | unknown |
| `market_coop` | not set | 600 | 225 | 187 | unknown | unknown |
| `ministry_coop` | not set | 700 | 225 | 383 | unknown | unknown |
| `revolt_coop` | not set | 200 | 85 | 420 | unknown | unknown |
| `siege_coop` | not set | 600 | 200 | 152 | unknown | unknown |
| `sinjar_coop` | not set | 300 | 80 | 102 | unknown | unknown |
| `tell_coop` | not set | 600 | 160 | 112 | unknown | unknown |
| `verticality_coop` | `0` | 300 | 200 | 186 | unknown | unknown |

What the files decide:

- **Night variants:** the corpus has no map with a night name or variant. All 13 are the `_coop` Checkpoint maps.
- **The map script key:** only `verticality_coop` sets `nightlighting`, and it sets it to `0` (off). The other 12 do not set it. No map script turns it on.
- **Sun and sky light:** every map has one `light_environment` with a sun brightness of 200 to 700 and a visible sky ambient. No map is set to a night sun value. A low value (`buhriz_coop`, `revolt_coop`, `sinjar_coop` have a sky ambient of 80 to 85) is the nearest sign of a dim map, but it does not decide the question.
- **Night-vision issue:** the goggles are gated by the theater condition `?nightmap`. No map script key that sets it is known. So no map is **known** to issue them. The `?nightmap` flag may come from `nightlighting` or from the engine.
- The `grid_dark` key in the `overview.txt` files is a map-overview drawing option, not a lighting setting. It is not evidence of a dark map.

Facts the corpus does not decide, for the operator: which maps look dark in game; whether a map is a night map and gets the goggles; what `?nightmap` tests; whether `nightlighting` `1` is what turns it on; whether `mp_flashlight` 0 turns off weapon flashlights; and the range, colour and blinding effect of a flashlight beam and a laser.

## Fire support

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Artillery and air strikes | A smoke or marker call brings shells on a point. Types set a spread, a shell count, a delay, a duration and a player cooldown (`player_cooldown` 60.0 s). Friendly damage is scaled by 0.5. The strike needs open sky above the target. Security smoke (`security_smoke`, `grenade_m777_us`): spread 400, 27 shells, delay 8.0 s, duration 13.33 s, jitter 0.3, `security_count` 12, with a polynomial cooldown scaling of exponent 0.3. Insurgent smoke (`insurgent_smoke`, `grenade_m777_ins`): spread 200, 8 shells, delay 10.0 s, duration 20.0 s, jitter 0.5, both counts 0, so it is effectively off. | Plugin `plugins/sourcemod/scripting/FireSupport.sp`, doc `FireSupport.md`, cvar `sm_firesupport_team_damage_scale`. Type values: the owner's main `addons/sourcemod/configs/firesupport.cfg` (read by the operator; the copy in the repository is empty). | yes (open sky points, dug-in objectives) | **Later.** Add it after explosives. |

## Owner server plugins

| Plugin | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| `bm2_respawn` placement | Reinforcements appear near the active objective, at least 800 from players and from the objective, not in the stage spawn zone. A retry step widens the search. | respawn cfg: `sm_botspawns_min_player_distance`, `sm_botspawns_min_objective_distance`. bm2_respawn: `sm_botspawn_objmax` 400, `sm_botspawn_next`, `sm_botspawn_capped` 500. | **yes** (nav layout around the objective) | **In** (the `bm2_respawn` setting, owner profile). |
| Revive | A medic revives a downed player. Time 4 s (minor), 6 s (moderate), 8 s (critical). Revive health 70, 50, 35. A non-medic needs 10 s and a medpack, and gives 25 health. | respawn cfg: `sm_minor_revive_time`, `sm_moderate_revive_time`, `sm_critical_revive_time`, `sm_non_medic_revive_time`, `sm_non_medic_revive_hp`. bm2_respawn: `sm_medic_*_revive_hp`. | slightly | **Later.** Needed for the owner-server profile only. |
| Heal | A medic heals 10 per 0.5 s with a medpack and 5 with paddles. A non-medic heals 3. Self-heal limit 80. | respawn cfg: `sm_heal_amount_medpack`, `sm_heal_amount_paddles`, `sm_non_medic_heal_amt`, `sm_non_medic_heal_self_max`. | no | **Later**, with revive. |
| `sm_respawn_*` waves | See reinforcement waves above. | respawn cfg. | yes | **In.** |
| Smoke-suppress AI | Bots fire into a smoke cloud with a chance (0.25 per check, every 2 s, range 1500, radius 250). Shipped disabled. The main `.cfg` does not set `sm_bot_smoke_suppress_enabled`, so the plugin default applies; the live value is **pending operator** (rcon). | `plugins/sourcemod/scripting/gg2_bot_smoke_suppress.sp` and `.md`. | slightly | **Later.** Add it with smoke, only if the live server enables it. |
| Bomber bots | A bomber bot runs at players and blows an IED within 250 units. Fuse 1 s. | `plugins/sourcemod/scripting/gg2_bomber.sp`: `gg_bomber_trigger_range`, `gg_bomber_fuse`. | no | **Out** at first. |
| Heavy ammo | Special M107 rounds add blast and fire (radius 260 and 180). | `plugins/sourcemod/scripting/gg2_heavy_ammo.md`. | no | **Out.** |
| Damage and burn plugins | Adjust one-shot weapons and ignite on fire damage. | `gg2_damage.sp`, `gg2_burn.sp`. | no | **Out.** |

## Sound, night and flashlights

| Mechanic | What it does | Source | Map evaluation | Decision |
|---|---|---|---|---|
| Footsteps and gunshots | Footsteps can be heard (`sv_footsteps 1` in the server cfg, `mp_footsteps` 1 on the round server). Bots hear a spotted enemy notice within 400. Bot hearing, engine default and bots cfg value (the cfg wins on the owner's servers): friendly death 100 (cfg 200, wins), silenced weapon sound reduction 0.35 (cfg 0.65, wins). Engine only (the cfg does not set them): grenade hearing range 3000, radio range 2000, flashbang effect max distance 750 and max time 10 s. Player hearing has no distance cvar: it is the sound levels in the soundscripts, **pending operator**. | server cfg: `sv_footsteps`. Engine cvars: `ins_bot_friendly_death_hearing_distance`, `bot_hearing_silenced_weapon_sound_reduction`, `bot_hearing_grenade_hearing_range`, `ins_bot_radio_range`, `bot_hearing_flashbang_effect_max_distance`, `_max_time`. bots cfg: `ins_bot_friendly_death_hearing_distance`, `ins_bot_enemy_seen_notify_distance`, `bot_hearing_silenced_weapon_sound_reduction`. | yes (it gives positions away) | **Out** at first (design part 8). Add it if the ranking test fails without it. |
| Night and flashlights | The test server loads night-vision theaters (`theaters/src/theater_tug_nvg_default*.theater`). A cvar sets the share of bots that carry a flashlight; the main `.cfg` does not set it (plugin default), and the live value is **pending operator** (rcon). `mp_flashlight` is 0 on the round server. Lights, lasers, night vision and the dark maps have their own sections above. | `plugins/sourcemod/scripting/bot_flashlights.sp`. | yes, only on dark maps | **Out** for night vision (see above). Lighting is in. |

## Settings profiles

The simulator reads a profile of `GameSettings`. There are two.

| Setting | `round-server` | `owner-server` | Why |
|---|---|---|---|
| Counterattacks | off | on | Our round servers turn them off. The owner's servers use `sm_respawn_counterattack_type 1`. |
| `bm2_respawn` placement | off | on | Only the owner's servers run the plugin. |
| Revive and heal | off | on, when the simulator models them | Same reason. |
| Defender lives and waves | game defaults | respawn cfg values | The owner's servers set lives by player count. |

All other mechanics are the same in both profiles.

### Rule differences: round server against the live cfgs

Each row is a rule where the round-server profile (`src/mapgen/build/rules.py` and `round_recipe` in `src/mapgen/build/playtest.py`) differs from the owner's live cfgs. The live values come from the tug2 reference repository, server config, `main` tree: `cfg/server_checkpoint.cfg` (checkpoint), `cfg/server.cfg` (main) and `cfg/sourcemod/plugin.respawn.cfg` (respawn plugin). "Not set" means the build sends nothing, so the game default applies. Rows 1 to 7 are the rule names the baselines record.

| Rule | Key (round server) | Round server | Key (live cfg) | Live cfg | Live source |
|---|---|---|---|---|---|
| `counterattack_disabled` | `mp_checkpoint_counterattack_disable` | 1 (`true`) | `sm_respawn_counterattack_type` | 1: counterattacks are on, and use lives instead of endless bot spawns | respawn cfg |
| `counterattack_seconds` | none | not set | `sm_respawn_min_counter_dur_sec`, `sm_respawn_max_counter_dur_sec` | 40 and 150 | respawn cfg |
| `reinforcement_waves` | the director plugin, only when it runs | `true` with the director, else `false` | `sm_respawn_enabled`, `sm_respawn_type_team_ins` | 1 and 2 (the respawn plugin runs for Insurgents) | respawn cfg |
| `wave_seconds` | director setting | set with the director, else not set | `sm_respawn_delay_team_ins` | 1.0 | respawn cfg |
| `bots_per_team` | `ins_bot_add_t2`, `ins_bot_add` | the same count on both teams (default `security_bots` can differ) | `ins_bot_count_checkpoint`, `_min`, `_max` | 25, 10 and 24 | checkpoint cfg |
| `bots_scale_with_players` | `ins_bot_count_checkpoint` | `false`: fixed at 4 | `ins_bot_count_checkpoint_default` | 0: scales between min and max with player count | checkpoint cfg |
| `round_seconds` | `mp_roundtime` | `round_minutes` times 60 (900 for 15) | `mp_roundtime` | 900 | checkpoint cfg |

More differences that the baselines do not record:

| Rule | Round server | Live cfg | Live key and source |
|---|---|---|---|
| Insurgent lives | game default | 15 per player, so 15 for 1 player up to 300 for 20 | `sm_respawn_lives_team_ins_player_count_01` to `_20`, respawn cfg |
| Security lives | game default | 1 per person | `sm_respawn_lives_team_sec`, respawn cfg |
| Security respawn delay | not set | 25 s at every player count | `sm_respawn_delay_team_sec`, respawn cfg |
| Rounds per map and per game | not set | 5 and 1 | `mp_maxrounds`, `mp_maxgames`, checkpoint cfg |
| Lives per round | not set | 2 | `mp_roundlives`, main cfg |
| Capture time | not set | 30 s | `mp_cp_capture_time`, checkpoint cfg |
| Capture deterioration | not set | 0 | `mp_cp_deteriorate_time`, checkpoint cfg |
| Supply points | not set | 120 for players and bots | `mp_supply_token_base`, `mp_supply_token_bot_base`, checkpoint cfg |
| Resupply delay | not set | 15 s, with no penalty | `mp_player_resupply_coop_delay_base`, `_max`, `_penalty` (0), checkpoint cfg |
| Friendly fire | not set | 1, also for explosives | `mp_friendlyfire`, `mp_friendlyfire_explosives`, main cfg |
| Co-op bot count | AI teammates 1, teammate count 0 | min and max 25 | `mp_coop_min_bots`, `mp_coop_max_bots`, main cfg |
| Revive and heal | not set (no plugin) | on, with revive times 4, 6, 8 and 10 s and fatal chances 0.10 (body) and 0.375 (head) | `sm_revive_enabled`, `sm_*_revive_time`, `sm_respawn_fatal_chance`, `sm_respawn_fatal_head_chance`, respawn cfg |
| Elite counterattacks | not set | on | `sm_elite_counter_attacks`, respawn cfg |

## Curriculum feature switches

The switches of the curriculum stages come from the rows above. Each stage turns on only what it teaches.

| Switch | Mechanics behind it | State |
|---|---|---|
| explosives by type | frag, launcher, C4 and IED, smoke, flash, fire | in |
| ammo and reload | magazines, reload time, explosives count | in |
| resupply | zones, cooldown, pending kit change | in |
| loadout variety | class mix, kit within the supply budget, armour, optics | in (later stage) |
| respawns and counterattacks | waves, lives, counterattack | in |
| objectives | none, capture, cache | in |
| smoke and flash | smoke cloud, flash blind | in |
| teammates | squad, friendly fire | in |
| revive and heal | wounds, medic rules | later |
| stamina | sprint stamina by weight | later |
| slide | the slide (L0 movement skill) | in |
| suppression | near-miss suppression, sway by suppression | in (before policy training) |
| sound, lean | see the rows above | later or out |

## Measured weapon values

The measurement puppet measured these values in the running game on the map `fixture_measure`. They come from the operator run `measure12` (builder `sha-8e2485e`) for the fire cycle, the reload times and the round-by-round values, and from the run `measure14` (builder `sha-807b311`) for the magazine layout and the choice rule. The logs are `measure.json` and `game.log` in `/workspace/ops-logs/measure12/` and `/workspace/ops-logs/measure14/` on the VM. They are not in git. The `measure14` run gives the same times as `measure12` for every value below that both runs measured. The values are the measurement only. The simulator does not use them yet.

| Weapon | Fire cycle (s) | Magazine (rounds) | Empty reload (s) | Tactical reload (s) | Chambered +1 after a tactical reload |
|---|---|---|---|---|---|
| `weapon_m4a1` | 0.0937 | 30 | 2.843 | 2.843 | no |
| `weapon_ump45` | 0.1093 | 25 | 2.546 | 2.546 | no |
| `weapon_m249` | 0.0781 | 200 | 9.281 | 7.187 | no |
| `weapon_m590` | 0.9201 | 8 | 5.859 | 2.187 | round by round, see below |
| `weapon_m40a1` | 1.7677 | 5 | 4.953 | 3.328 | round by round, see below |

- The m4a1 and the ump45 have a tactical reload time that equals the empty reload time to the millisecond, in both runs. We record it as measured. The `measure14` run shows that the tactical try did start with rounds in the clip (17 for the m4a1, 12 for the ump45, 188 for the m249), so the two times are not one span that the plugin timed twice. The game does not reload these two weapons faster when the clip is not empty. The m249 reload is faster when the clip is not empty.
- A tactical reload gives no chambered +1 for the m4a1, the ump45 and the m249: the clip after the reload is the magazine size (30, 25 and 200), not the magazine size plus 1. The `measure14` run shows `chambered_round` is `no` for these three weapons.
- The first try of each magazine weapon fails in `measure14` with the reason `no_loaded_magazine`; the later tries give the values above.

### Round-by-round weapons

The m590 and the m40a1 load one round at a time. Their ammo has no magazine object in the game.

| Weapon | First round (s) | Each next round (s) | Interrupt: time from the press to the shot (s) | Chamber result |
|---|---|---|---|---|
| `weapon_m590` | 1.125 | 0.7343 | 0.953 (3 of 3 tries stopped) | no value: the measured time was negative |
| `weapon_m40a1` | 1.25 | 0.8125 | 1.515 (3 of 3 tries stopped) | 0.0 s |

The interrupt time is how long after the fire press the shot comes, when the press stops a reload. The source is the `round_by_round` entry in `measure.json` of `measure14` (the same numbers are in `measure12`).

### Racking

The seventh rack run of the operator (builder `sha-b09c88812625`) measured racking on `fixture_measure`. The puppet got each weapon in three ways. `give`: the plugin removed the weapons of the puppet and gave it this one. `resupply`: the puppet bought the weapon, fired it once and resupplied in a spawn zone. `pickup`: the puppet fired the weapon once, dropped it and picked it up. A redraw of a weapon that already fired is the time without a rack.

| Weapon | Redraw: ready (s) | Give or resupply: ready (s) | Give or resupply: first shot when the player holds fire from the draw (s) | Extra time of the rack (s) | Pickup: ready (s) |
|---|---|---|---|---|---|
| `weapon_m4a1` | 0.7187 | 2.25 | 2.2656 | 1.5313 | 0.7187 |
| `weapon_ump45` | 0.6562 | 1.1718 | 1.1718 | 0.5156 | 0.6562 |
| `weapon_m249` | 0.9062 | 2.6093 | 2.6093 | 1.7031 | 0.9062 |
| `weapon_m590` | 0.7187 | 2.1718 | 2.1718 | 1.4531 | 0.7187 |
| `weapon_m40a1` | 0.7187 | 2.9687 | 2.9843 | 2.25 | 0.7187 |

- "Ready" is the time from the draw until the weapon can fire. The extra time of the rack is the ready time after a give, less the ready time of a redraw (`rack_extra` `draw_seconds`).
- The draw starts the rack. When the player holds fire from the draw, the shot comes in the tick in which the rack ends, or one tick later. So the press of fire does not start the rack, and it does not make the rack shorter. The time from the press to the shot over a redraw (`rack_extra` `fire_seconds`) is the extra time of the rack, less one tick.
- A give and a resupply give the same times for every weapon. A picked-up weapon has the times of a redraw: its extra time is 0.0.
- The kit try bought a class kit that held two firearms, `weapon_mp5` and `weapon_model10`. After a respawn and after a resupply, the puppet drew each one in turn. The second one could fire 1.1875 s after the respawn or the resupply. These two weapons are not among the five weapons above, so the kit time does not show the rack time of the five.
- The fire-cycle and reload values above contain no rack. Before its first shot, and before it presses reload, the plugin waits until the weapon can fire, and the rack ends before that time. The fire-cycle step taps its first shot because a bolt-action or pump-action weapon fires only when the trigger is let go. This tap is not a rack.

### Magazine layout and the choice rule

For a weapon with magazines, the game keeps one list of round counts, one number for each magazine that the player carries. A tactical reload takes the **fullest** magazine from this list and puts the old clip back in the list as a magazine. The evidence is `measure.json` of `measure14`: `next_magazine` has `rule` `fullest`. For the m4a1 the plugin wrote magazines of 29, 30 and 28 rounds. After the tactical reload the clip held 30 rounds, and the list held 29, 28 and the old clip of 17. The ump45 and the m249 show the same result. An empty reload takes one magazine and keeps none: the number of magazines goes down by one.

### Sources

| Value | Run | Builder | File |
|---|---|---|---|
| Fire cycle, magazine, empty and tactical reload, round-by-round, interrupt, chamber | `measure12` | `sha-8e2485e` | `measure.json`, `game.log` |
| Same values, magazine layout, `fullest` rule, `chambered_round` | `measure14` | `sha-807b311` | `measure.json`, `game.log` |
| Racking | seventh rack run | `sha-b09c88812625` | `measure.json`, `engine-measure-1.log`, `engine-measure-2.log` in `/workspace/ops-logs/997/run7/` |

## Pending values

Values that are still open. The operator reads the first group from the running game or its files. The second group waits for a measurement in the engine.

Pending operator:

- Smoke cloud duration (particle or effect definition).
- Footstep and gunshot sound levels (soundscripts).
- Which supply value the live server uses for players (rcon).
- The live values of `sm_bot_smoke_suppress_enabled` and the flashlight-bot cvar (rcon).
- Whether any map is dark.

Pending engine measurement:

- Base reload seconds for the weapon classes that the measurement did not cover (the five weapons above are measured).
- The exact shortest sprint that slides (more than 1.2 s, at most 1.5 s), and any pause between slides shorter than 1.5 s.
- Throwables: the fuse, cooking, cancelling, the throw distances and a death while armed, for the six thrown grenades (see [Throwables](#throwables-cooking-cancelling-and-death-while-armed)).
- Suppression: the decay per second, whether a bullet that passes through a wall is tested again after the wall, how much the level changes bot aim, and how far a sway radius moves the point of aim (see [Suppression in the server library](#suppression-in-the-server-library)).

## Weapon numbers from the theater report

The theater defines every weapon (decision of the owner). These numbers come from the report of the theater reader (`mapgen theater-records`), which the operator ran on the stock theater. The report is `theater_records.json` in `/workspace/ops-logs/1004/` on the VM, builder `sha-cf4080091d81`, theater `sha256` `20a058fc...2749`, 46 weapons. It is not in git. Only numbers and key paths are here.

How to read the table:

- **Key.** Each value has a source key in the report. For a weapon `<w>`, the key is `theater/weapons/<w>/<field>`, with the fields named in the column heads: `rounds_per_minute`, `ammo_clip/clip_max_rounds`, `ammo_clip/clip_default`, `ammo_clip/clip_max`, `ballistics/bulletcount`, `ballistics/maxrange`, `ammo_clip/ammo_type`. The report names the file and the exact key of every value, so a value that a weapon inherits shows the key of its parent block. For the firearms below, every key is the one in the template.
- **Ammo values.** The ammo type of a weapon gives its damage and penetration. The key is `theater/ammo/<block>/damage/<distance>` and `theater/ammo/<block>/penetrationpower/<distance>`. The reader merges an ammo type with its parent blocks, so the points of one curve can come from different blocks (for example `default`, `556x45` and `556x45_car`). The report gives the block of each point. A curve is written `distance:value`, in game units. Damage is per bullet before the hit group factor. A shotgun has no `bulletcount` in the report, so the pellet count is not in the theater values here.
- **Mags carried** is `clip_default` / `clip_max`: the magazines a player starts with, and the most the ammo box fills.
- **In kit** says whether the weapon is in the `allowed_items` of any stock player template (`theater/player_templates/*/allowed_items/weapon`).
- **Spread.** The report holds no `ballistics/spread` for any of the 46 weapons, and no `ballistics/firemodes/*`. Spread is not set in the theater files that the reader reads. The aim of a shot comes from the recoil and sway keys (see Weapons above), which the report holds for every weapon (`recoil/*`) and the upgrades (`recoil/*`, `sway/*`).
- **Rate of fire.** 21 weapons have no `rounds_per_minute` in the report, among them the shotguns `weapon_m590` and `weapon_toz` and the bolt-action rifles `weapon_m40a1` and `weapon_mosin`. The theater does not set their cycle time. Take it from the measurement (below).

| Weapon | In kit | Rounds per minute | Rounds per mag | Mags carried | Bullets per shot | Max range | Ammo type | Damage by distance | Penetration power by distance |
|---|---|---|---|---|---|---|---|---|---|
| `weapon_m9` | no | 600 | 15 | 2 / 10 | 1 | 6000 | `9x19mm` | 1:60, 10:100, 100:60, 5000:32, 8000:60 | 10:200, 8000:135 |
| `weapon_model10` | no | 380 | 6 | 6 / 6 | 1 | 6000 | `38special` | 1:70, 10:100, 100:70, 5000:24, 8000:60 | 10:125, 8000:75 |
| `weapon_m45` | no | 600 | 7 | 2 / 10 | 1 | 6000 | `45acp_pistol` | 1:76, 10:76, 100:76, 5000:32, 8000:32 | 10:200, 8000:135 |
| `weapon_makarov` | no | 700 | 8 | 2 / 10 | 1 | 6000 | `9x18mm` | 1:60, 10:100, 100:60, 5000:32, 8000:60 | 10:200, 8000:135 |
| `weapon_m1911` | no | 600 | 7 | 2 / 10 | 1 | 6000 | `45acp_pistol` | 1:76, 10:76, 100:76, 5000:32, 8000:32 | 10:200, 8000:135 |
| `weapon_m16a4` | yes | 780 | 30 | 3 / 12 | 1 | 10000 | `556_stanag` | 10:110, 2700:80, 8000:60, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_mk18` | yes | 740 | 30 | 3 / 12 | 1 | 10000 | `556_stanag_m4` | 10:110, 450:80, 2700:80, 8000:60, 10000:46, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_m4a1` | yes | 740 | 30 | 3 / 12 | 1 | 10000 | `556_stanag_m4` | 10:110, 450:80, 2700:80, 8000:60, 10000:46, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_galil` | yes | 650 | 30 | 3 / 12 | 1 | 10000 | `556_35box` | 10:110, 450:80, 2700:80, 8000:60, 10000:46, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_galil_sar` | yes | 650 | 30 | 3 / 12 | 1 | 10000 | `556_35box` | 10:110, 450:80, 2700:80, 8000:60, 10000:46, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_akm` | yes | 600 | 30 | 3 / 12 | 1 | 10000 | `762x38_box` | 10:100, 8000:60, 12000:80 | 10:750, 8000:135, 12000:350 |
| `weapon_ak74` | yes | 650 | 30 | 3 / 12 | 1 | 10000 | `545x39` | 10:82, 8000:50 | 10:150, 8000:90 |
| `weapon_fal` | yes | 620 | 20 | 3 / 12 | 1 | 10000 | `762x51_box_20rnd` | 10:160, 8000:60, 20000:100 | 10:1100, 8000:135, 20000:600 |
| `weapon_l1a1` | yes | 620 | 20 | 3 / 12 | 1 | 10000 | `762x51_box_20rnd` | 10:160, 8000:60, 20000:100 | 10:1100, 8000:135, 20000:600 |
| `weapon_mini14` | yes | 720 | 20 | 3 / 12 | 1 | 10000 | `556_box` | 10:110, 2700:80, 8000:60, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_m14` | yes | 710 | 20 | 3 / 12 | 1 | 10000 | `762x51_mag` | 10:160, 8000:60, 20000:100 | 10:1100, 8000:135, 20000:600 |
| `weapon_m1a1` | yes | 600 | 15 | 3 / 12 | 1 | 10000 | `30_carbine` | 10:100, 8000:60, 12000:80 | 10:600, 8000:135, 12000:175 |
| `weapon_sks` | yes | 600 | 20 | 3 / 12 | 1 | 12000 | `762x38mm_clip` | 10:100, 8000:60, 12000:80 | 10:750, 8000:135, 12000:350 |
| `weapon_mp5` | yes | 900 | 30 | 3 / 12 | 1 | 8000 | `9x19mm_smg` | 1:60, 10:60, 100:60, 5000:32, 8000:60, 16000:32 | 10:200, 8000:135 |
| `weapon_mp40` | yes | 500 | 32 | 3 / 12 | 1 | 8000 | `9x19mm_smg` | 1:60, 10:60, 100:60, 5000:32, 8000:60, 16000:32 | 10:200, 8000:135 |
| `weapon_sterling` | yes | 600 | 34 | 3 / 12 | 1 | 8000 | `9x19mm_smg` | 1:60, 10:60, 100:60, 5000:32, 8000:60, 16000:32 | 10:200, 8000:135 |
| `weapon_ump45` | yes | 600 | 25 | 3 / 12 | 1 | 8000 | `45acp` | 10:76, 8000:32 | 10:200, 8000:135 |
| `weapon_aks74u` | yes | 700 | 30 | 3 / 12 | 1 | 8000 | `545x39` | 10:82, 8000:50 | 10:150, 8000:90 |
| `weapon_m590` | yes | - | 8 | 24 / 48 | - | 3000 | `buckshot` | 10:100, 800:27, 2000:14, 7000:4, 8000:60 | 10:200, 1000:100, 8000:10 |
| `weapon_toz` | yes | - | 6 | 18 / 48 | - | 5000 | `buckshot` | 10:100, 800:27, 2000:14, 7000:4, 8000:60 | 10:200, 1000:100, 8000:10 |
| `weapon_m249` | yes | 775 | 200 | 1 / 4 | 1 | 8000 | `556_m27` | 10:110, 2700:80, 8000:60, 12000:46 | 10:600, 8000:135, 12000:175 |
| `weapon_rpk` | yes | 600 | 75 | 1 / 4 | 1 | 10000 | `762x38_drum` | 10:100, 8000:60, 12000:80 | 10:750, 8000:135, 12000:350 |
| `weapon_m40a1` | yes | - | 5 | 15 / 60 | 1 | 40000 | `762x51mm` | 10:160, 8000:60, 20000:100 | 10:1100, 8000:135, 20000:600 |
| `weapon_mosin` | yes | - | 5 | 15 / 60 | 1 | 20000 | `762x54mm` | 10:160, 8000:60, 20000:100 | 10:1100, 8000:135, 20000:600 |

The explosives (grenades, rockets, C4) are not in this table. Their numbers are in the explosives table above.

### Upgrades

The report holds 106 weapon upgrades, each with a cost (`upgrade_cost`), the weapons it fits (`allowed_weapons`, a list of `weapon:<name>`) and, depending on the upgrade, an ammo type (`ammo_type_override`), a magazine size (`magsize_override`), recoil factors (`recoil/*`) and sway factors (`sway/*`). The key is `theater/weapon_upgrades/<upgrade>/<field>`. The values of a weapon with an upgrade are the weapon values above with these fields applied. For example, the upgrade `ammo_slugs` sets `ammo_type_override` to `slugs` for `weapon_m590` and `weapon_toz`, at `upgrade_cost` 2.

### Measured and theater values side by side

The five weapons of "Measured weapon values" are the ones the engine measured. The theater value of the fire cycle is `60 / rounds_per_minute`. The last column is the result of the engine check comparison (`mapgen.build.theater_compare`, see `docs/dev/engine-check.md`): the cycle must be within 1/64 s (one server tick) and the capacity must be equal. The engine rounds a cycle up to whole ticks, so a measured cycle is a little above the theater value.

| Weapon | Fire cycle, measured (s) | Fire cycle, theater (s) | Rounds per mag, measured | Rounds per mag, theater | Comparison |
|---|---|---|---|---|---|
| `weapon_m4a1` | 0.0937 | 0.0811 (740 rpm) | 30 | 30 | cycle pass (+0.0126 s), capacity pass |
| `weapon_ump45` | 0.1093 | 0.1000 (600 rpm) | 25 | 25 | cycle pass (+0.0093 s), capacity pass |
| `weapon_m249` | 0.0781 | 0.0774 (775 rpm) | 200 | 200 | cycle pass (+0.0007 s), capacity pass |
| `weapon_m590` | 0.9201 | none in the report | 8 | 8 | capacity pass; no cycle to compare |
| `weapon_m40a1` | 1.7677 | none in the report | 5 | 5 | capacity pass; no cycle to compare |

The reload times and the tactical reload rule have no theater value (the theater holds only a multiplier on the animation), so they stay as measured.

### Numbers the simulator uses now

The engagement model (`mapgen.sim.settings.EngagementParams`) does not read the theater yet. It has four weapon classes, with these values:

| Class | `base_rate` (kills per second at point blank) | `half_distance` (units) |
|---|---|---|
| rifle | 0.9 | 1200 |
| smg | 0.8 | 700 |
| shotgun | 1.2 | 350 |
| sniper | 0.6 | 3000 |

These are fitted values. The theater has no field with these names. Switching the simulator to the per-weapon values in the table above is the loadout work.
