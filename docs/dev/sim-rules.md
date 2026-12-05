# Simulator rules: engagement and checkpoint

For: developers of the simulator.

Two tick hooks plug into the simulator core (`mapgen.sim.core.Batch`). Pass the engagement model first and the checkpoint rules second in `hooks`, and pass `ends_on_arrival=False` to the batch. Then a round ends on the objectives or at the time limit, not when every agent arrived.

## Settings

`mapgen.sim.settings.GameSettings` holds every game value. The comment on each field names its cvar. A profile is a named set of values: `round-server` (the default, our round servers: counterattacks off, 900 seconds for each objective) and `owner-server` (counterattacks on, `bm2_respawn` placement). Movement speeds are not here. The simulator reads them from the stock theater values (`mapgen.sim.movement`).

Two fields are model choices, not game values: `cache_destroy_time` and `counterattack_chance` (used when `mp_checkpoint_counterattack_always` is 0). Calibration or the owner can change them.

## Engagement model

`mapgen.sim.engagement.Engagement` needs one weapon class for each agent: `rifle`, `smg`, `shotgun` or `sniper`. Each living agent shoots at the nearest enemy that it has seen for `reaction_time` seconds. In one tick the chance to kill is `1 - exp(-rate * 0.1)`. The rate is the weapon's base rate, times the stance factors of the shooter and the target, times the exposure of the target (1 unless you pass an exposure function), divided by `1 + (distance / half_distance) ** 2`. Stance is `crouch` for a crouching agent and `stand` for the others. All parameters are in `EngagementParams`, one structure for calibration to fit. Kills of one tick use the state at the start of the tick, so two agents can kill each other. Each round draws from its own generator, so its kills do not depend on the batch size.

## Checkpoint rules

`mapgen.sim.checkpoint.CheckpointRules` follows these rules. The attackers are the team `SimMap.attacking_team`.

- Capture zone: with n attackers in the zone, the capture takes `mp_cp_capture_time / (1 + mp_cp_speedup_rate * (min(n, mp_cp_speedup_max) - 1))` seconds. A living defender in the zone holds the progress. With no attacker in the zone, the progress goes back to zero.
- Cache: an attacker in the cache areas destroys it after `cache_destroy_time` seconds. Defenders do not stop it.
- Stages: when an objective is taken, the next stage becomes active and its spawn zones take over. The last objective ends the round with an attacker win.
- Round clock: as in the game, the clock resets at each capture. Each objective gets a full `mp_roundtime` (`round_time`). A capture that starts a counterattack sets the clock to the counterattack delay plus its duration plus `counterattack_clock_extra` (10 seconds, seen in the game). So the counterattack ends before its clock does, and the next objective then gets a full clock. When the clock runs out, the round ends with the outcome `time_limit`. `CheckpointRules.time_limit` is the longest round that the clock allows: a full clock and the longest counterattack for each stage. Pass it to the batch as its time limit.
- Elimination: the round ends with the outcome `defenders_win` when no attacker is alive after the wave check of a tick. This is the game's checkpoint rule. Defenders that are all dead with no waves left do not end the round.
- Counterattack: if on, a capture of a zone starts a counterattack after `mp_checkpoint_counterattack_delay` seconds (the finale values on the last stage). Defenders in the zone, with no attacker there, retake it `mp_checkpoint_counterattack_capture_speedup` times faster. If they finish, the defenders win. If the duration ends first, the stage advances. A cache has no counterattack.
- Waves: when the dead share of a team reaches its `mp_wave_dpr_*` ratio and waves remain, all dead agents of the team respawn in the active stage's spawn zone. The counts are `mp_wave_count_attackers`, `mp_wave_count_defenders` and `mp_wave_count_defenders_per_obj` (per stage). A capture adds `mp_wave_capture_increment` attacker waves.
- `bm2_respawn`: if on, defenders respawn at the spawn points that the plugin picks: any team's spawn point within `sm_botspawn_objmax` of the active objective (the radius grows by 50 until found, by 350 at most) and, from the second stage on, at least `sm_botspawn_capped` from the previous objective.

`CheckpointRules.document_bytes(batch)` gives the results as JSON (schema `sim_checkpoint`, version 1): for each round the outcome (`attackers_win`, `defenders_win`, `time_limit`), the end time, the time each stage was taken, and the waves called.
