# Simulator rules: engagement and checkpoint

For: developers of the simulator.

Two tick hooks plug into the simulator core (`mapgen.sim.jaxbatch.JaxBatch`). Pass the engagement model first and the checkpoint rules second in `hooks`, and pass `ends_on_arrival=False` to the batch. Then a round ends on the objectives or at the time limit, not when every agent arrived.

## Settings

`mapgen.sim.settings.GameSettings` holds every game value. The comment on each field names its cvar. A profile is a named set of values: `round-server` (the default, our round servers: counterattacks off, 900 seconds for each objective) and `owner-server` (counterattacks on, `bm2_respawn` placement). Movement speeds are not here. The simulator reads them from the stock theater values (`mapgen.sim.movement`).

One field is a model choice, not a game value: `cache_destroy_time`. Calibration or the owner can change it.

## Engagement model

This is the kill-rate model of the calibration. Levels 1 and 2 play each bullet with its flight, hit group, armour and damage instead (`mapgen.sim.jaxbullets`): level 1 with `Level1Config.combat`, which is on by default, and level 2 always. The rows of the [mechanics ledger](mechanics-ledger.md) name the values.

`mapgen.sim.jaxbatch.JaxEngagement` needs one weapon class for each agent: `rifle`, `smg`, `shotgun` or `sniper`. Each living agent shoots at the nearest enemy that it has seen for `reaction_time` seconds. In one tick the chance to kill is `1 - exp(-rate * 0.1)`. The rate is the weapon's base rate, times the stance factors of the shooter and the target, times the exposure of the target (1 unless you pass an exposure function), divided by `1 + (distance / half_distance) ** 2`. Stance is `crouch` for a crouching agent and `stand` for the others. All parameters are in `EngagementParams`, one structure for calibration to fit. Kills of one tick use the state at the start of the tick, so two agents can kill each other. Each round draws from its own generator, so its kills do not depend on the batch size.

## Checkpoint rules

`mapgen.sim.jaxbatch.JaxCheckpointRules` follows these rules. The attackers are the team `SimMap.attacking_team`.

- Capture zone: the team with more living players in the zone moves the progress. With d players more, the speed is `1 + mp_cp_speedup_rate * min(d - 1, mp_cp_speedup_max)`. At speed 1, a capture takes `mp_cp_capture_time` seconds. Each defender in the zone takes `mp_cp_speedup_rate` off the speed of a larger attack team, and at 0 the progress stops. If the defenders are more, they push the progress back twice as fast (`mp_checkpoint_counterattack_capture_speedup`). More of them push faster only when no attacker is in the zone. With equal numbers or an empty zone, the progress stays. The capture completes only when no defender is in the zone.
- Cache: an attacker in the cache areas destroys it after `cache_destroy_time` seconds. Defenders do not stop it.
- Stages: when an objective is taken, the next stage becomes active and its spawn zones take over. The last objective ends the round with an attacker win.
- Round clock: as in the game, the clock resets at each capture. Each objective gets a full `mp_roundtime` (`round_time`). A capture that starts a counterattack sets the clock to the counterattack duration plus `counterattack_clock_extra` (10 seconds, seen in the game). So the counterattack ends before its clock does, and the next objective then gets a full clock. When the clock runs out, the round ends with the outcome `time_limit`. `CheckpointRules.time_limit` is the longest round that the clock allows: a full clock and the longest counterattack for each stage. Pass it to the batch as its time limit.
- Elimination: the round ends with the outcome `defenders_win` when no attacker is alive. This is the game's checkpoint rule. If the last attacker dies in the tick in which a counterattack ends, the defenders win. Defenders that are all dead do not end the round.
- Counterattack: if on, the capture of a zone may start one, at once. `mp_checkpoint_counterattack_always` makes it certain. Otherwise the game draws a whole number from 1 to 1.25 times the attackers, rounded down, and starts one if the number is not above the attackers alive. With one attacker alive of several there is none. A single attacker has a chance of 50%. `counterattack_chance` replaces the draw, for a map that sets its own chance. A cache has no counterattack.
  - It lasts `mp_checkpoint_counterattack_duration` seconds from the capture (65 s, and 120 s on the last stage).
  - The defenders can take the zone back from the first second, by the rule of the capture zone with the teams the other way round. If they do, they win.
  - Dead defenders come back in a wave at 12 s (`mp_checkpoint_counterattack_delay`). On the last stage there are two waves, at 20 s and 80 s. A wave has the size of the team times `0.45 + 0.55 * (share of the attackers alive)`, rounded down, and is never larger than the number of dead defenders.
  - It ends early when no defender is alive, all waves are out and 10 s have passed since the last one: from 22 s, or from 90 s on the last stage.
  - Dead attackers come back when it ends. On the last stage they come back when it starts.
- Respawns: checkpoint has no reinforcement waves, and the `mp_wave_*` cvars do nothing in this mode. When a stage is taken and the round goes on, all dead agents of both teams respawn in the spawn zones of the next stage. Living agents stay where they are. If the capture starts a counterattack, the dead wait until the counterattack ends and the attackers still hold the zone. The capture that ends the round brings nobody back. The curriculum switch `respawns` turns this rule off (`GameSettings.capture_respawns`).
- Heal: at each capture, each living attacker gets half of its missing health, rounded down to a whole point. A bot at 40 health then has 70. The heal does not wait for a counterattack to end. The game skips stock bots here, but it does not skip our puppets.
- Training waves: `TrainingWaves` in `mapgen.sim.settings` adds reinforcement waves. They are a training aid, not a game setting. The switch `Features.training_waves` turns them on for the last two stages of level 1, where there is nothing to capture. When the dead share of a team reaches its ratio, the team calls a wave if it has one left. All its dead agents then respawn in the spawn zone of the active stage.
- `bm2_respawn`: if on, defenders respawn at the spawn points that the plugin picks: any team's spawn point within `sm_botspawn_objmax` of the active objective (the radius grows by 50 until found, by 350 at most) and, from the second stage on, at least `sm_botspawn_capped` from the previous objective.
- Lives: if `respawn_mode` is `"lives"`, the defenders respawn as the `bm2_respawn` plugin of our servers has them. A capture then brings back the attackers only. The default is `"game"`: the respawn rule above for both teams.
  - The defenders share a pool of lives. Its size is `lives_per_player` (`sm_respawn_lives_team_ins_player_count_NN`, 15) for each attacker.
  - A defender that dies while the pool has lives respawns alone `respawn_delay` seconds later (`sm_respawn_delay_team_ins`, 1 s). The pool loses one life at the respawn, and never goes below zero.
  - The pool is low when it holds at most `pool size // reinforce_multiplier + reinforce_multiplier_base` lives (`sm_respawn_reinforce_multiplier` 3, `_base` 18). While the pool is low, a reinforcement countdown runs: `reinforce_time` (360 s) the first time, `reinforce_time_subsequent` (300 s) after that.
  - At the end of the countdown, if the pool is below that line, the pool gains a quarter of its size. Each dead defender also gets one more life and a respawn.
  - A capture and the end of a counterattack fill the pool again and start the countdown again at `reinforce_time`.
  - The simulator does not model the random 0 s to 1 s that the plugin adds to each respawn delay, the limit of one bot respawn each second, or the countdown hints.
  - If `counterattack_infinite_pool` is on (the plugin's `sm_respawn_counterattack_type 2` and `sm_respawn_final_counterattack_type 2`; off by default), the pool is unbounded while the game's counterattack flag is set, from the capture to the end of the counterattack (`Timer_CheckIfCounter` copies `m_bCounterAttack`). Each defender death then refills the pool to its size plus one (`Event_PlayerDeath`), and the respawn takes one life off as usual (`RespawnBot`). The plugin shows "infinite" for the enemies left in that time. The plugin has one type setting for the last stage and one for the others; the simulator has one setting for both.
  - `respawn_state(batch)` on both rule copies gives, for each round, the agents alive on each team. In lives mode it also gives the lives left in the pool, the seconds left on the countdown, if the countdown runs, and `defenders_pool_infinite` (the pool is unbounded now: the "infinite" hint).

`CheckpointRules.document_bytes(batch)` gives the results as JSON (schema `sim_checkpoint`, version 1): for each round the outcome (`attackers_win`, `defenders_win`, `time_limit`), the end time, the time each stage was taken, and the training waves called (`waves`, empty without the training switch).
