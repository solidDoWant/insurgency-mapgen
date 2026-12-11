# The trainer

`mapgen sim train --config RUN_DIR/config.yaml` (or `trainer/run.sh RUN_DIR/config.yaml`) trains the level-0 policy in the level-0 environment (below). Training has two parts on one step axis. Steps 1 to `bc_steps` are behaviour cloning of the scripted level-0 controller. The checkpoint at `bc_steps` is the warm start (`bc_steps: 0` skips cloning and starts PPO from the random policy; the cloning data is freed at the switch to PPO). `bc_policy_rounds` (default 2) splits `bc_steps` into equal parts. Each part after the first also clones from episodes the policy itself plays, labelled with the scripted controller's action in each state, so the policy learns to recover when it drifts off the scripted states. Each later step is one PPO iteration: `rollout_episodes` whole episodes on the device, then `ppo_epochs` updates. JAX picks the device (`jax.default_backend()`).

The policy is a small Flax MLP that reads only the current observation. The observation holds the target's position and its velocity relative to the bot, as the bot saw them `tracking_lag` seconds ago, how many seconds ago it last had the target in sight (`target_age`), a flag that it has never had it in sight (`target_never_seen`), and the yaw and pitch rates of the view. The bot knows only what it sees: the memory of the target changes only while the target is in sight, and the bot's own aim turns toward the last seen place, and not at all before the first sight. A bot also cannot leave the walkable ground (a strip along each link and a disc at each area centre, the ground the replay player draws). Runs from before this layout must train again. The policy gives a move offset and a view change (both Gaussian), and four yes or no choices: fire, peek, pie corner and side. It has no aim choice: it aims by turning its view, within the motor's limits (the operator's decision in `docs/design/phase-4.md`, the aim command). A separate head gives the value. Behaviour cloning learns the scripted controller, with its aim given as the teacher's view change (`level0env.teacher_view`). A checkpoint of the older layout (with the aim choice) fails with a `TrainerError` that names the layout. It never loads into the wrong places. Level-0 runs from before the view change must train again. Each later stage starts from the whole network of the stage before it, because the layout is the same. Optax (Adam) is the optimiser, and rlax gives the PPO loss and the advantage estimate. The policy has about 11,000 parameters. On 2 CPU threads, one greedy step for 16 bots takes about 0.1 ms at the 99th percentile.

Three configurations ship in `trainer/`. `smoke.yaml` is the CPU smoke run of the single stage: on the VM it takes about 40 seconds and plays about 38,000 episodes per minute. `gpu-smoke.yaml` is the GPU smoke run of the level-0 curriculum: movement, then aim, a few minutes on an RTX 4090, with at least two checkpoints and an exam for each stage, and replay records. It sets `continue_after_cap`, so aim starts even when movement does not pass its exam: it checks that the run works, not that the stages pass. `config.yaml` is the full level-0 curriculum run for the RTX 4090. Its comment gives the expected length. `trainer/run.sh` runs any of them.

Five settings keep PPO stable late in a long run. `max_grad_norm` is 0.5 by default. The others are off by default, and `trainer/config.yaml` turns on the learning-rate decay and the KL target:

- `ppo_lr_decay_iterations`: the PPO learning rate falls in a straight line from `ppo_learning_rate` to `ppo_lr_final_fraction` times it over this many PPO iterations, and then stays there. The value 0 keeps the rate constant. Each level-0 stage counts its own iterations: it starts at the full rate and decays over the same length. A stage can set its own length with `aim_lr_decay_iterations`, `shoot_lr_decay_iterations`, `positional_lr_decay_iterations` or `grenade_lr_decay_iterations`; unset, it uses `ppo_lr_decay_iterations`.
- `target_kl`: in each PPO iteration, an epoch first measures the approximate KL divergence (how far the policy moved) from the policy that played the episodes. If it is over `target_kl`, that epoch and the later epochs of the iteration make no update.
- `max_grad_norm`: the gradient is scaled down to this global norm before Adam uses it.
- `min_log_std`: a floor on the log standard deviation of the move noise (off by default). It keeps the policy exploring when the noise would otherwise shrink for the whole stage. `entropy_coef` adds an entropy bonus in the same way.
- `value_clip`: the value loss uses the larger of the plain error and the error of a value prediction kept within `value_clip` of the value at play time. The unit is the value head's unit, the return times `return_scale`.

The PPO lines of `metrics.jsonl` show the guards: `learning_rate` is the rate of that iteration, `epochs` is the number of epochs that made an update, and `kl` is the KL divergence at the start of the last epoch.

A config that has `curriculum: level0` runs the level-0 sub-stages in order through the curriculum trainer (see the next section) instead of one stage. Movement takes at most `bc_steps + ppo_iterations` steps, aim takes at most `aim_iterations`, move-and-shoot takes at most `shoot_iterations`, positional `positional_iterations` and grenades `grenade_iterations`; `checkpoint_every` counts steps of one stage. A stage must pass its exam to hand its best checkpoint to the next one, unless `continue_after_cap` is set. The grenade stage needs `corpus` or `region_files`, because it throws on regions with a collision mesh; it loads the positional checkpoint into its trunk and adds a new throw head. The run stops before the first sub-stage that has no environment yet, and says so. `corpus` (or the region files) reaches all five environments. The command prints its process number and writes it to `train.pid` in the run folder. Stop a run with `kill PID`, never with a pattern match on command lines. SIGTERM stops at the next checkpoint.

Run the same command again to continue. The folder holds `stages.json` and `exams.json`, so finished stages are kept and a stage that was stopped continues from its last checkpoint. The movement checkpoint holds the optimiser too, so a resumed movement stage gives the same bytes as one run. The aim, move-and-shoot and positional checkpoints hold the optimiser state and the stage's iteration too, so a resumed stage continues its learning-rate schedule and gives the same bytes as one run. The grenade and level-2 checkpoints hold them too. A later stage that starts from such a checkpoint takes the weights only and starts its own schedule at iteration 0. A sub-stage that gets its environment later is trained by running the command again on the same folder: the run continues from the stage that had no environment, starting from the best checkpoint of the stage before it.

The run folder is the folder of the config, or `--run-dir`. The trainer writes nothing outside it:

| Path | Content |
|---|---|
| `config.yaml` | The configuration of the run. Unknown keys are an error. |
| `checkpoints/step-N.msgpack` | Parameters, optimiser state and step. |
| `metrics.jsonl` | One line per `log_every` steps, and at the warm start: `step`, `stage`, `phase` (`bc` or `ppo`) (on a stage that clones the scripted controller, the first `bc_steps` steps of the stage are `bc`) and the losses. PPO lines also have the mean episode `return`, and the total `episodes` and `env_steps`. |
| `exams.json` | Schema `trainer_exams`. At each checkpoint: the greedy policy and the scripted controller on fixed episodes of the training maps and of the hold-out maps (path error, hit rate, return). `improved_over_warm_start` says if the return on the training maps beats the warm start. | The dashboard shows one row for each exam in it.
| `replays/step-N.json` | Schema `trainer_replay`. The exam episodes on the training maps at that checkpoint. `bot`, `route_points`, `target_track` and `hits` hold the whole episode in Hammer units. `positions`, `targets` and `time_step` are what `mapgen sim exam-replays` draws. The target is drawn at the point where it ends the episode. |
| `replays/step-N.episode-K.light.json` | Schema `episode-light/1` (`mapgen.report.episode_schema`). One light record for each exam episode K of the training maps at that checkpoint: the exam seed, the episode index, the checkpoint step, the code commit, the action code of each bot at each tick, and the positions of both bots about every second, plus the height of both bots at every tick (`heights`) and `end`: the frame the episode ended at and why (`goal`: the bot reached its goal reward and both bots are frozen from there; `time`: the time limit). A record without `end` still loads. |

The trainer prints the episodes per minute to standard error. The rate depends on the machine, so it is not in the run folder.

A run is a function of the seed and the step. Run the command again to resume from the last checkpoint: the result is the same as an uninterrupted run. SIGTERM stops with a checkpoint first. A different config in an existing run folder is refused.

## The curriculum and its stages

The curriculum definition is `mapgen.sim.curriculum`. Each stage declares its name and level, its switches, its exam metrics, its pass rules, and the stage whose checkpoint it starts from (`starts_from`). It also declares two limits:

- `plateau_window`: the number of last checkpoints that the hold-out exam must stay inside its spread for (default 4).
- `step_cap`: the most training steps that the stage can take (default 1,000).

Level 0 is five ordered sub-stages: `level0-1-movement`, `level0-2-aim`, `level0-3-move-and-shoot`, `level0-4-positional-primitives` and `level0-5-grenades`. Each one starts from the best checkpoint of the one before it. The pass rules of movement, aim and move-and-shoot use the path error and the hit rate against the scripted controller, and the return against the warm start. Positional primitives have their own exam (see their sub-stage page). The grenade sub-stage has its own exam (see "The grenade sub-stage").

`mapgen.sim.curriculum_trainer.CurriculumTrainer` runs the stages in order in one run folder. Each stage trains in an environment, which you give to the trainer by the stage name. No level-0 sub-stage has an environment yet, so a run stops before the first one and says so. A run can start at a named stage from a given checkpoint (`run(start=..., checkpoint=...)`). The step count continues from the step in the checkpoint file name.

The trainer examines a stage at each checkpoint. The stage ends by one of these rules:

1. If the best checkpoint passes every pass rule and the stage plateaued, the stage passed. A rule that compares a rate with the scripted benchmark (for example the fall rate on drops) treats a shortfall inside the exam's spread as a tie, and never uses a tie band smaller than one episode (1 divided by the rule's episode count), because a rate over n episodes moves in steps of 1/n. A plateau means that over the last `plateau_window` checkpoints, each declared metric on the hold-out maps stayed within the exam's own spread, or within 5% of its own value if that is larger.
2. If the stage reaches `step_cap` and its best checkpoint passes, the stage passed with "capped, not plateaued".
3. If the stage reaches `step_cap` and its best checkpoint does not pass, the stage failed and the run stops.
4. If the last 3 exams are each clearly below the best exam, the stage collapsed. For a stage with a main metric, "clearly below" means the hold-out main metric is worse than at the best exam by more than the exam's noise band. The band is the largest of 5% of the best value, twice the exam's seed spread, and (for a rate) twice the binomial standard error of its episode count. The dashboard's stall alerts use the same function (`mapgen.sim.curriculum.noise_band`). A stage without a main metric compares the margin instead, with a drop limit of 0.1. This rule is off while the stage is still cloning the scripted controller (the first `bc_steps` steps of the movement, positional and grenade stages), and it is off until the best exam's margin is above 0. A stage that never got there is still learning, not collapsed. It stops at once. If its best checkpoint passes, the stage passed with "passed, stopped at best checkpoint after collapse" and the next stage starts from that best checkpoint. Otherwise it failed.

If the config sets `run_to_cap: true`, rules 1 and 4 do not end a stage. Each stage trains to its `step_cap`, and `stages.json` still records whether it plateaued or collapsed. Use it for a comparison run that must show the whole training curve. The next stage still starts from the best checkpoint.

The best checkpoint is the one with the largest rank. A failed exam ranks by its smallest margin, which is below 0, so it ranks below every passed exam. On a passed exam a rule with a margin of exactly 0 (a tie with the benchmark, or a rate that cannot get better) measures no distance, so it stays out of the minimum. The rank is then the smallest margin over the rules that do measure a distance. If no rule does, the rank comes from the stage's main metric on the held-out exam, signed so that higher is better and mapped into the range 0 to 1. The sweep scores a trial with this same rank. A rule with no value in an exam (for example a terrain kind that no episode reached) does not hide that exam from the ranking. The next stage starts from the best checkpoint, not from the last one.

The curriculum trainer writes these files to the run folder. The dashboard (`mapgen sim dashboard`) reads them.

| Path | Content |
|---|---|
| `curriculum.json` | The curriculum definition, with `starts_from`, `plateau_window` and `step_cap` for each stage. |
| `stages.json` | For each stage that started: `state`, `passed`, `plateaued`, `plateau_from` and `plateau_to` (the first and last step of the plateau), `plateau_flat` and `plateau_window` (how many of the latest `plateau_window` exams stay inside the plateau band together, and the window), `rule_results` (the verdict of each rule on the best checkpoint, from the code that decides `passed`: `status`, `achieved`, `tie`, `ok`), `capped`, `collapsed`, `best_checkpoint`, `margin`, `checkpoints`, `starts_from_checkpoint`, `result`, and `retention` and `forgot` (see below). |
| `exams.json` | Schema `trainer_exams`. Each exam with its `stage` and `step`. The hold-out part has a `spread` for each metric. |
| `checkpoints/step-N.msgpack` | The checkpoint that the stage environment saves. |

The files do not contain clock times, so two runs with the same environments give the same bytes.

## Reload and throw orders in the batch core

`TeamOrders` has three optional fields: `reload`, `throw_kind` (an index into `KINDS`, or -1) and `throw_area` (a nav area id, or -1). A policy that sets them is a learned policy. `mapgen.sim.jaxmotor.command(intents, requests=True)` fills them from the level-0 intents. A policy that leaves them `None` is scripted: its guns keep the automatic tactical reload, and its throws come from the explosive command table.

`JaxPolicies` publishes the requests of the last decision step in the core state. `JaxEngagement` passes a reload request to the gun, which starts the reload only if the gun is idle and a reload can add rounds. `JaxExplosives(..., policy_throws=True)` gives each agent one command slot for its throws. A throw does nothing if the agent holds none of that kind, if the area is not on the map, or if the agent's last throw is still in the air. Put `JaxPolicies` before `JaxExplosives` in the hook list.

## The level-0 training environment

`mapgen.sim.level0env` is the environment of the level-0 curriculum stage. The stage teaches movement and aim. The trainer and the exam use the same pair of functions. `reset(key, config)` starts a batch of episodes. `step(state, action)` plays one step of 0.1 game seconds. `scripted_policy(obs, key)` is the scripted level-0 controller, with the same signature as a learned policy. `rollout` plays whole episodes, and `scores` gives the mean path error and the hit rate.

An episode lasts `episode_seconds` (5 by default). It has two bots on a micro-map:

- The learner (id 0) follows a route, a seeded walk over the areas of the map. Its path error is its distance, in units, from the point where the route says it must be at that time, at `MAX_SPEED`.
- The target (id 1) walks its own seeded walk at `MAX_SPEED`. It never turns back unless it is at a dead end, and it never shoots.
- A hit is a step where the learner fires and its view is on the target. The hit rate counts only the steps after the learner's reaction time.

Both bots move and aim through `jaxmotor.motor_step`. The played rounds do not change.

`mapgen.sim.micromaps` makes the micro-maps in memory. A micro-map is a small graph of areas in the shape of a corridor, a corner or three rooms in a row. The shape, the size and the seed name the map, for example `rooms-3-5`. A hash of the name puts one map in five in the hold-out set. Training never plays a hold-out map. An exam sets `holdout: True` in the configuration.

`Level0Config` holds every value of the stage:

| Field | Default | Meaning |
|---|---|---|
| `episode_seconds`, `dt` | 5.0, 0.1 | Episode length and step, in game seconds. |
| `map_sizes`, `map_seeds` | corridor and corner 4, 8, 16; rooms 2, 3; 4 seeds | The micro-maps. |
| `knob_ranges` | reaction time 0.15 to 0.6 s; aim spread 0.5 to 4 degrees; tracking lag 0.05 to 0.3 s; decision noise 0 to 0.2 s | The ranges of the knobs, sampled per episode. |
| `reward_weights` | `path_error` 0.01, `hit` 1.0 | Reward per step: minus the weight times the path error, plus the weight for a hit. It may also name `goal` (plus, on the step the bot first reaches the goal), `time` (minus, per second before it has) and `fall` (minus, per step the bot is far below the route). They default to 0. |
| `stage` | `LEVEL0_STAGE` | The feature switches: no respawns, counterattacks, objectives or teammates. |

The policy sees its own knobs in `Observation.knobs`. Decision noise holds the policy's intent back by 0 to `decision_noise` seconds, with a new draw at each step. The applied intent never goes back to an older one. An intent with no view change (the scripted aim) is held back too: the motor aims at the target as it was at the decision that the noise picked. The stage removes the level-0 primitives (pie corner, peek, strafe and shoot) and nav-area moves from every intent, because it does not teach them.

### The view change

The intent field `view_change` (yaw and pitch, in degrees, for one tick) lets a policy turn its own view. It is `None` by default. Then the motor aims at the target itself, within the same `view_limit` as a view change. With it set, the motor clips the change to `view_limit`: the smaller of the `turn_rate` knob and the theater's turn limit for the bot's state (`mapgen.sim.turning`). It holds the change at zero for `reaction_time` seconds after a new aim target appears. It adds the target's aim error to where the bullets go. `jaxmotor.teacher_view_change` gives the scripted aim at the target as a view change within the same limit, for behaviour cloning. The teacher's view change (`level0env.teacher_view`) is the turn decided at this step, from the current view. Decision noise does not hold it back, because `step` holds back the view change when the teacher's round plays it. The design rule is in `docs/design/phase-4.md` (knobs at level 0, the aim command).

### The slide switch

The `slide` feature switch (`mapgen.sim.features.Features`, off by default) gives a level-0 bot the slide. With it off, the stage drops every slide intent, and the action and observation layout does not change, so existing checkpoints load and a run gives the same bytes as before. The level-0 stages and the GPU run keep it off.

With it on (`Level0Config(stage=CurriculumStage(name, Features(..., slide=True)))`), the intent field `slide` of the policy takes effect. `mapgen.sim.trainer.to_intent` reads it from one extra action column after the `ACTION` columns. A bot that has moved at full run speed for at least 1.5 s then slides: 136.7 units in 0.531 s along its last move, at 270 units per second for the first 0.4 s, and it cannot fire while it slides. A second slide needs 1.5 s after the end of the first. The game measured both 1.5 s values as sliding. Shorter sprints and pauses between 1.2 and 1.5 s are not measured, so the simulator uses the 1.5 s bound. The numbers are in `mapgen.sim.jaxmotor`.

## The level-2 training environment

`mapgen.sim.level1env` is the environment of the level-1 stages: a batch of rounds on one region of a stock map (cut by `region_sim_map`), on the JAX core. `Level1Env.step(action)` gives each learner one goal (`Action`: kind, area, watch point, route areas) and plays one decision step (0.1 game seconds) of the level-1 skills and level 0. Goals and spawns are nav areas of the region. Opponents are passive, or shoot what they see. Level 0 is frozen (`scripted_level0`, or `frozen_level0` for a checkpoint: no gradient reaches it). The environment gives no reward, only what happened in the step (`StepInfo`). `level1_envs` builds environments from sampled regions and never plays held-out maps unless asked. With `combat` on (the default) every bot has the gun of its class kit, so `Observation.ammo` and `Observation.magazines` fall as it fires and rise when it reloads. Each episode samples, from the seed, every bot's level-0 knobs (`KNOB_RANGES`) and the server settings (`sample_settings`). Both are in the observation (`knobs`, `settings`). The reaction time changes the engagement; the other knobs are inputs for a learned level 0. With the stage's `respawns` switch on, the region gets one synthetic stage whose spawn zones are the areas the bots spawn in, and the reinforcement waves of the checkpoint rules (the sampled wave counts and dead ratios) bring dead bots back there. With the switch off nobody respawns.

`mapgen.sim.level2env` is a batch of rounds on one stock map, on the JAX core. The attackers' team commander is the learner. About once a game second (its `replan_interval` knob) it gets a `CommanderObs` and returns one order per attacker. The level-1 skills and level 0 play the orders in between. The defenders are the scripted layered policy, the fixed benchmark.

- **Orders.** An order is one row per attacker: a group, a goal area, a route (or none), a posture (aggressive, cautious, hold or overwatch), a start delay, an optional group to sync with, a utility and a utility area. The utility is one explosive kind (`frag`, `smoke` or `launcher`) thrown at the utility area, once per order. It is masked off when the stage's `Features.explosives` switch for that kind is off, when the bot carries none of it (every agent has the same fixed kit, `Level2Config.kit`), or when the area is not on the map. A stage with an explosive on needs the map's explosive tables (`Level2Env(..., explosive_tables=...)`) and adds the explosives hook; a stage with none plays as before. `flash` is a switch of `Features` that the simulator does not act on yet. `loadout_variety` acts only on the rounds that `mapgen.sim.jaxplay` plays ([sampled class kits](sim-policy.md)). This environment keeps one fixed kit. `goals_of` is the only function that knows this encoding. It maps each posture to a level-1 goal by a fixed table. Bots of one group that hold the same area spread over the areas within 600 units of it, nearest first. `depart_times` sets start times: a synced group leaves so that it arrives with the group it names, by the walk table's travel times, give or take the `sync_jitter` knob. A bot whose order does not change keeps its start time. No order names a tactic. Groups, flanks and splits come from what a policy does with the orders of several bots.
- **Reward.** `step` returns the attackers' and defenders' reward for one second: objectives taken, objectives kept through their counterattack, the round won, enemy lives taken and own lives lost (`RewardWeights`). The defenders get the opposite. No term names an order or a place.
- **The stages** are `LEVEL2_STAGES`. Each one sets its feature switches (`mapgen.sim.features`). A new switch, `stages`, keeps the first N stages of the map.
- **Per-episode inputs.** `sample_episode(config, seed)` draws each bot's skill (used as its reaction time), the team skill composition, the server settings (`settings.sample_settings`; the stage decides whether counterattacks happen) and the commander knobs. All of them are in `CommanderObs`. Today the re-plan interval, the group limit and the number of routes considered change play. The other commander knobs are inputs only.
- **Either side.** `Level2Config.learner` is `attack` or `defend`. The learner commands that side. `step(commander, opponent)` takes the other side's commander from the caller, one per episode, so the trainer can play self-play, a hall-of-fame checkpoint or a benchmark (the scripted attack commander). The attackers are always commanded. The defenders are commanded when the learner defends or `opponent_commanded` is on; otherwise they are the scripted layered policy (the scripted-defenders benchmark). Both sides use the same order encoding. `observation(side)`, `set_orders(..., side=)`, `standing_orders(side)` and `move_areas(side)` take the side, and `CommanderObs.side` (0 attack, 1 defend) is a model input. Both sides share the episode's knobs. The side changes nothing else: the same orders give the same rounds. `StepReward.of(side)` is a side's own reward; the sides are zero-sum.
- **Credit per group.** `member_credit()` gives, for each agent and the last step, the enemy lives its gunfire took, its own life lost and the objectives it took (it stood in the objective's zone when it fell; an objective that a launcher destroys from outside the zone has no taker). `group_credit(side)` sums them over each group of the standing orders (`MAX_GROUPS` columns): lives taken and lost at the life weight, and the objective weight once for each group with a taker. A group is credited with its own members only. `spirit_credit(tau, side)` blends the team's reward and the group's credit per bot: `tau` times the team plus `1 - tau` times the group.
- **Mid-round starts.** `Level2Env.save()` gives a `RoundState`: the state of every round and the environment's own bookkeeping, at a step boundary. `RoundState.to_bytes()` is the same bytes for the same state. `Level2Env.from_state(sim_map, config, state)` starts from it, and runs on exactly as the run that saved it (the same map, stage, seed, rounds and episode, or it refuses). `saved_scripted_round(...)` saves the state of the scripted rounds after a number of game seconds, and refuses a map that is not in the training maps it is given. `start_time(seed, limit)` samples the time.
- **The scripted commander** is `scripted_commander(sim_map)`. It has the same interface as a learned policy.

The exam and training are not part of it yet.

## Regions of the stock maps

A micro-map has no height, no stairs, no ladders and no cover. `mapgen.sim.regions` samples regions of the stock maps instead. A region is the nav areas within 600 units of walking from one anchor area (at most 24 areas, nearest first), taken from the simulator map as played. `sample_long_regions` draws a second set for the long range: 3000 units of walking and at most 256 areas, so the farthest two areas of a region can be over 3000 units apart. It keeps:

The simulator map takes heights from the collision mesh, not the nav: `mapgen.sim.ground.snap_to_ground` moves each area's centre and corners to the first mesh surface below, when that surface is more than 4 units away and within 128 units. The nav file can come from another compile of the map and sit tens of units off the floor the game uses, so the nav only supplies the links. An area with no surface within 128 units below it keeps its place but loses every edge, so nobody walks there. Changing this changes eye heights and so the sight tables: rebuild them after a change.

- the height of every area centre, so a route climbs and drops;
- the stairs, drops, jumps and ladders as the edges between areas;
- `visible`, which areas see each other. Sight is traced through the collision mesh of the map, which includes the collision models of static props. A target behind a prop is out of sight.

`sample_regions(sources, count, seed, holdout=...)` is a function of its seed. A training sample never uses a held-out map. A hold-out sample uses nothing else. The held-out maps are the four that the calibration keeps out of its fit (`calibrate.split` with its seed). `min_height_span` asks for regions that span at least that many units of height. `load_sources(corpus)` reads the thirteen stock maps. `export_sources(corpus, out)` writes the derived files of the same sources into one folder: the simulator map files and the collision mesh with the static props applied (`<map>.simmesh.npz`, with a schema name and version). It writes no game file. `load_exported_sources(folder)` reads that folder alone, with no BSP, nav or models, and gives the same regions, byte for byte. Level 1 uses the same sampler.

On a region with a collision mesh, a level-0 bot moves as the player's hull, not on the nav ground. `mapgen.sim.hullfield` builds a height field once for each region. The field is an 8-unit grid. Each cell of the grid holds up to four floors and the free height over each floor. A floor with less free height than the prone hull is not kept. Each step, the hull may climb 18 units (a stair step) and falls down any drop. It stands on the highest floor under it, and it must fit under the roof at its stance height (75 standing, 49 crouched, 24 prone). If the whole move does not fit, the bot slides along x, then along y, then takes half, a quarter or an eighth of the move. When that first move does not reach its target, the step is moved again as two moves of half each, the second from where the first ended (`hullfield.hull_move_substeps`). Short moves get round a corner or up steep stairs where one long move stops, as in the engine. Each step, every bot of the batch computes the whole move and the two half moves, and keeps the half moves only when the whole move did not reach its target (`hullfield.hull_moves`). The first half move tests 4 of its 7 points at the same places as the whole move. Each of these 4 is tested once, so a bot tests 17 footprints in a step, not 21. The level-0 state keeps each region's field packed in 16-bit integers (`hullfield.pack_fields`): each floor and each roof over it is a count of eighths of a unit above a base height for the map. A move then reads half the bytes. A height on the eighth-unit grid stays exact, and any other height is at most 1/16 unit off. A region whose floors span more than about 7,890 units of height is refused, because the codes cannot hold it. `tests/sim/test_hull_packed_field.py` compares moves on a packed field with moves on the float field. So a bot ends a step at the same place, whatever the other bots of the batch do. The batch runs no loop on the device. On a GPU, a loop sends its condition to the host on every pass, and in a GPU profile of level-0 training about a fifth of the bots were blocked in each step. A bot reads the field of its map in place, by the map's index. If the code takes a slice of the field for each bot first, XLA can copy the whole field for each bot. `tests/sim/test_hull_mover_cost.py` fails if the mover gets a loop or if its memory grows with the field. A batch in which no episode has a target (the movement stage) moves only the learners as hulls, and traces no eye line to the target. The parked target stays at the point where reset put it, so it does not drop onto the floor under it. `tests/sim/test_level0_parked_target_cost.py` counts both. Only the bots' new places and whether each learner sees its target come out of that branch. On a GPU, a branch that returns the whole state copies every array of it on every step. `tests/sim/test_level0_branch_outputs.py` fails if a branch of the step returns more than 32 bytes for each episode. A bot that the walls stop within 8 units of a waypoint has reached it. A route takes only the nav links that a standing hull can walk or fall along on the field (`hullfield.link_passable`). A fall of 324 units or more kills a player in the engine (landing speed 720 units per second under gravity 800), so such a drop is left out. The motor cannot jump or climb a ladder, so a link that needs one is left out. The log gives the number of links left out for each region. A setup whose route finds no link out of an area is drawn again (`route_whole`), and `Setups.rejected` counts it for its map. A bot on a micro-map stays on the nav ground. `mapgen.sim.clipcheck` tells for each bot position whether a surface is inside the hull of its stance, or whether no floor is under it. A hull that rests on a ledge with only its edge over the ledge, and its centre over a drop, is supported: the check looks for a floor under the whole footprint (34 units wide), as the mover does, not only under the centre.

Levels 1 and 2 and the puppets do not move with the motor. They walk nav links. So that their bots also never walk into solid space, every route takes only the links that a hull can pass. `mapgen.sim.hullroutes` runs the same link rule over the whole map. It builds one field for each tile of 1024 by 1024 units and each band of 256 units of height, by the start of each link. Each field covers only the heights of its links, as for a region. The mesh is not closed everywhere (the exporter leaves out the sky sides of brushes), so a surface far above would make the floor under it look solid. It does not keep only the strongly connected parts there. These routes are shortest walks to a target, so a walk goes into a part that it cannot leave only when its target is there. An objective at the bottom of a drop that the hull cannot climb stays reachable. The result is `SimMap.blocked_links`, and `SimMap.usable_edges` leaves those links out for every movement class. So the graph, the walk tables and every consumer of them get the change. `load_sources`, `load_exported_sources` and the level-2 map loader set it. The links are kept beside the map files as `<map>.simhull.json`, with the hashes of the nav, the links and the mesh. `export_sources` writes this file. If the file is missing or its hashes do not match, the links are built again and written back to the folder. Each such map gets one warning line that says what differs (for example `version`). When several maps need building on the CPU, `load_sources` and `load_exported_sources` build them in separate processes (`with_hull_links_many`). The pool has at most one process for each physical core and one for each 2.75 GiB of free memory, within the limits of the container. Each worker uses one thread. Each worker builds one map and then stops, and a new worker takes the next map. So the memory of one map never adds to the next. After each map, the build also drops the programs that JAX compiled for it. If JAX uses a GPU, one process builds every map on the GPU, and there is no pool. On a GPU, the build sorts the hits of several tiles (up to about 8 million hits) and fills their floors in a few calls. Each tile gets the same field that it gets alone. On the CPU, it fills one field at a time, so that a worker stays in its memory budget. Then it walks all their links in one call for each field shape and stride count, with the fields stacked in one array. Each retry round (the shifted grids, then each point on the border) is also one call for the walk, over the failed links of all those tiles. The fields of one batch are at most 64 MiB on the CPU and 256 MiB on a GPU. This keeps the build small next to a training run on the same GPU. The vertical hits and the floors of each field are computed with JAX in 64-bit floats, by the same code on the CPU and the GPU. The heights of the hits are rounded to a millionth of a unit, so the last bit of a device's arithmetic does not change the field. An export from an older version always triggers a build, so write the export again after a change of the hull rule. The log gives the number of links left out for each map. A map built in code has no blocked links.

The environment plays regions when `Level0Config.region_sources` is set. A hit needs the target in sight in the region's `visible` matrix. With `vertical_targets`, the target starts at least 48 units above or below the bot when the region has such an area.

In the trainer, set `corpus` in `config.yaml` to the corpus folder (and `region_count`, default 64; `region_maps` limits the stock maps, at least one held-out and one training map). The behaviour-cloning warm-up (steps 1 to `bc_steps`) plays micro-maps. The PPO steps play training regions. The exams play training regions and held-out regions. On a host with no game files, set `region_files` to a folder that `mapgen sim export-regions` wrote instead. Set one of the two keys, not both. Without either key, every step plays micro-maps. The run steps do not change, except that the config names the corpus.

### Region export check

`export_sources` (and `mapgen sim export-regions`) checks each map that it writes, with `mapgen.sim.export_check`. It writes the report beside the map's files as `<map>.simcheck.json`, with a schema name and version. The report counts nav areas in four checks:

- `no_floor`: the mesh has no surface from 24 units above the area centre down to 72 units below it. 72 units is the height of a standing player.
- `in_solid`: the point 18 units above the centre is inside closed geometry. This point is the middle of a crouching player, who is 36 units tall.
- `off_by_step`: the first floor under the centre is more than 18 units (one step) from the height of the area. The report shows this count, but no limit applies to it.
- `off_by_reach`: the first floor is more than 64 units from the height of the area. 64 units is the distance at which the region sampler stops using the floor of the mesh.

The report also lists `unknown_classes`. These are the brush entity classes that the exporter does not keep as solid and does not know to leave out (`SOLID_BRUSH_ENTITIES` and `LEFT_OUT_BRUSH_ENTITIES` in `mapgen.geometry.collision`).

The export fails if a check counts a larger share of the map's nav areas than its limit, or if the map has an unknown class. The command writes every map first. Then it exits with status 1 and prints one line for each reason. Do not train on a folder from an export that failed.

Each limit is twice the worst share among the thirteen stock maps, and at least 1 %. The table shows the shares of the stock maps after the exporter keeps `func_lod`, class names in any case and bounding-box props:

| Map | Nav areas | `no_floor` | `in_solid` | `off_by_step` | `off_by_reach` |
|---|---|---|---|---|---|
| buhriz_coop | 10501 | 0.02 % | 0.56 % | 0.03 % | 0.02 % |
| contact_coop | 3856 | 0 % | 2.57 % | 0.03 % | 0 % |
| district_coop | 4596 | 0 % | 0.39 % | 0 % | 0 % |
| drycanal_coop | 7972 | 0 % | 4.55 % | 0 % | 0 % |
| embassy_coop | 2965 | 0 % | 0.13 % | 0 % | 0 % |
| heights_coop | 7616 | 0.16 % | 5.30 % | 0.16 % | 0.16 % |
| market_coop | 4859 | 0.08 % | 4.12 % | 0.08 % | 0.08 % |
| ministry_coop | 3128 | 0 % | 0.19 % | 0.10 % | 0 % |
| revolt_coop | 5576 | 0 % | 3.73 % | 0.05 % | 0 % |
| siege_coop | 3205 | 0.03 % | 1.78 % | 0.03 % | 0.03 % |
| sinjar_coop | 9016 | 0.01 % | 1.77 % | 0.01 % | 0.01 % |
| tell_coop | 4458 | 0.02 % | 3.12 % | 0.04 % | 0.02 % |
| verticality_coop | 4467 | 0.07 % | 9.04 % | 0.07 % | 0.07 % |
| Limit | | 1 % | 18 % | none | 1 % |

The `in_solid` count is too high. In a sample of verticality_coop, each area that the check counted stands in the open, with no surface over it. `CollisionMesh.inside_solid` needs a closed mesh, but the region mesh is not closed (for example, the exporter leaves out the sky sides of brushes). Because of this, the limit catches only large faults.

## The level-0 exam

`mapgen.sim.level0exam.run(policy, benchmark=..., warm_start=..., inference_p99_ms=...)` runs the exam of the level-0 stage. Any policy with the environment's signature can sit it. The exam plays the hold-out micro-maps only (or, when the training configuration has `region_sources`, regions of the held-out stock maps that span at least 64 units of height, with the target above or below the bot), with the feature switches of the stage's training configuration. It plays four skill settings. Low, mid and high set every knob to the worst end, the middle and the best end of its training range. Mixed samples the whole range for each agent. Each setting gives the hit rate and the mean path error.

The stage passes when all of these are true:

- At every setting, the policy has a higher hit rate and a lower path error than the warm-start checkpoint.
- At every setting, the policy is at least as good as the frozen scripted benchmark on both measures.
- From low to mid to high, the hit rate never falls and the path error never rises.
- `inference_p99_ms`, from `mapgen sim infer-bench` on the checkpoint, is under 2 ms.

The results are deterministic JSON (`level0_exam`, with a schema version). `write` puts them in the run folder as `level0_exam.json`. `card_lines` gives the progress card lines, for example "aim: hits 62% of moving targets at human reaction times, was 31%".

## The movement sub-stage and its exam

The first level-0 sub-stage trains movement alone. Set `stage: movement` in `config.yaml`, or run it in the curriculum with `mapgen.sim.movementstage.MovementEnvironment` (the `StageEnvironment` of this stage). The reward counts four outcomes and no hit (`curriculum.MOVEMENT_REWARD`): minus 0.01 for each unit from the route's point of that moment (path progress), plus 5 on the step the bot first reaches the goal, minus 0.5 for each second before it has, and minus 2 for each step it is fallen. The weights are config keys with these defaults: `reward_goal` 5, `reward_fall` 2, `reward_path_error` 0.01 and `reward_time` 0.5. The aim, move-and-shoot and positional stages read `reward_hit` (default 1); the move-and-shoot path weight stays 0.01. A sweep trial sets them (`docs/dev/sim-sweep.md`). The exam spread of each metric is the change in the hold-out score when the same policy sits the exam with another seed. The warm-up steps play flat micro-maps. The PPO steps play regions of the stock maps, so the bot meets stairs, slopes, ladders and drops.

At each checkpoint the exam adds the numbers of `mapgen.sim.movementexam` to `exams.json`, for the policy and for the scripted mover. It plays regions of the held-out maps, with every skill knob at the middle of its range. Each episode has a goal, the point of the route that the scripted mover reaches after 80% of the episode. The episode reaches the goal when the bot comes within 48 units of it. Its time is the first such moment, or the whole episode if it never gets there. A fall is a step where the bot is more than 96 units below the route.

Each episode has a terrain kind: the hardest kind on its route, in the order ladder, drop, stairs, slope, flat. A walk edge is flat if it rises less than 4 units, a slope if it rises less than half a unit per unit walked, and stairs above that. Jump edges count as stairs. Episodes are stratified by kind: `Level0Config.terrain_shares` (15% each for slope, stairs and drop) of them start on an edge of that kind, and every 6th sampled region is anchored at a drop edge (a ladder edge too, when a map has one), so training and the exam both play these kinds. A kind the maps lack is played as drawn, so its share goes to the walk.

Each episode also has a range bucket, drawn first: `Level0Config.range_shares` (a third each by default) names the share of episodes whose target starts in `close` (under 300 units from the bot's start), `mid` (300 to 1000) or `long` (1000 to 3000). The edges are in `mapgen.sim.ranges`; they follow the engine's aim-range lane, which measures 250 to 3000 units. The target start is drawn among the areas in that bucket. A map with no area in the bucket draws from any area, and `range_fallbacks` in the setup counts these episodes. The target never starts within `MIN_START_SEPARATION` (100 units, about three hull widths) of the bot, in the bucket, in the fallback and under the vertical rule; when a map has no area that far away, the setup is drawn again and `separation_redraws` counts these draws. The sight rule below runs inside the bucket: a redrawn setup keeps its bucket. The scripted benchmark and all stages use the same sampler.

The 13 stock maps have no ladder in their nav or BSP, and the generator places none. By the operator's decision on the issue about ladder episodes, the ladder rules (`reach_rate_ladder`, `time_ladder`, `fall_rate_ladder`) do not gate the movement stage: `ExamRule.unused` is true for them, `movementexam.passes` has no entry for ladder, and the stage page lists them apart, greyed, as "not used at level 0 (no ladders on the stock maps)" and leaves them out of the count of rules that pass. That is not "not measured": a rule that should be measured and has no episodes still shows as not measured. A ladder stage comes back when maps can have ladders.  The exam reports `reach_rate_<kind>`, `time_<kind>`, `fall_rate_<kind>` and `episodes_<kind>` for each kind. It also reports how near the bot stopped to its goal: `final_distance_<kind>` (median distance at the end of the episode), `final_distance_p90_<kind>` and `closest_distance_<kind>`, and `reach_radius`. `goal_distance_p90_<kind>` is the route length to the goal (units). The movement stage plays 9-second episodes unless `episode_seconds` is set, so the goal is about 1200 units along the route; the other stages play 5 seconds. The stage page draws them per checkpoint with the radius as a line, so the radius can be judged from data.

The stage passes (`level0-1-movement` in `mapgen.sim.curriculum`) when, for each of the five kinds, on the hold-out regions:

- the reach rate is at least the scripted mover's;
- the mean time is at most the scripted mover's;
- the fall rate is at most the scripted mover's;
- the return on the training regions beats the warm start.

A kind that has no episodes in the exam does not pass. `movementexam.passes` also needs at least 4 episodes of a kind. `Level0Config.fixed_maps` runs an exam on regions you give.

## The aim sub-stage

`mapgen.sim.aimexam` and `mapgen.sim.aimstage` are the second level-0 sub-stage. `aimstage.AimEnvironment(train_config)` is its `StageEnvironment` for the curriculum trainer. It trains the level-0 network with PPO on the level-0 environment. One episode in four has each target kind:

| Kind | The target |
|---|---|
| `static` | Stands still where it starts. |
| `moving` | Walks its seeded walk at `MAX_SPEED`. |
| `above`, `below` | Stands still on a floor at least 48 units above or below the bot. A bot with no such floor on its map starts at the end of a pair of areas that has the height difference. |

The reward counts outcomes only: a step with a hit pays the hit weight, and there is no path term. More hits and an earlier first hit pay more. The stage uses the same motor as the played rounds, so the reaction time, aim spread, tracking lag and speed limits (`mapgen.sim.limits`) apply to every action. It starts from the checkpoint of the movement sub-stage, or from a new network. Its checkpoint holds the weights only.

The exam of the trainer plays the greedy policy and the scripted controller on the training and hold-out maps, and gives the hit rate of each kind and the return. `aimexam.run(policy, benchmark=..., warm_start=...)` is the full exam, on the hold-out maps, with the skill sweep (low, mid, high, mixed). It gives the hit rate and the time to first hit (the episode length when there is no hit) for each kind and setting. The stage passes when all of these are true:

- For every kind and setting, the hit rate is no more than 0.05 below the scripted benchmark's, and the time to first hit is no more than 0.5 s above it.
- For every kind, the hit rate at the mixed setting is higher than the warm start's.
- For every kind, the hit rate does not fall from low to mid to high skill.

The lead angle (`aimexam.lead_angle`) is the mean signed angle, in degrees, between the bot's view (yaw and pitch) and the line to the target's current position, measured along the direction the target moves across the view. It uses only the steps that count for the hit rate where the target's bearing changes by 0.05 to 45 degrees in a step, the target is in sight and the view is within 10 degrees of the target (a view still turning toward it, or a bot and target passing through each other, say nothing about lead). Bullets are hitscan (`game-mechanics.md`), so the right aim is on the target and no lead is needed. The lead is reported only and never decides the pass; `leads_moving_target` says whether the mixed-setting lead is above zero. A view on the current position gives 0, and a view that lags behind gives a negative angle. The exam records the view of every step of the `moving` episodes and reports the lead of the policy and the benchmark at each setting under `results.lead` (`null` when no step qualifies). The report is `aim_exam` schema version 4. It also reports the hit rate of the `moving` kind for each target movement style under `style_hit_rates` (`null` for a style that never played), for the policy and the benchmark.

The trainer's exam (`AimEnvironment.exam`) reports the same lead for the policy and the scripted controller on both splits, as `lead` (degrees) with `lead_measured` (1, or 0 when no step qualifies and `lead` is missing). It takes the lead from the same `moving` rollout that gives the hit rate, so it adds no episodes. The lead has no rule: it stays an observation. The stage has a rule on the aim offset at the moment of each shot instead. `aimexam.fire_offsets` gives, for each step where the bot held the trigger after its reaction time with the target in sight, the angle between the view and the line to the target's aim point, divided by the angle that a hit box of `HIT_BOX_RADIUS` (16 units) subtends at that distance. So an offset means the same at 5 m and at 50 m, and 1 is the edge of the hit box. The exam takes the view and the positions at the end of the step that fired. `fire_on_target` is the share of those shots with an offset of 1 or less, on the `moving` rollout, with `fire_measured` (1, or 0 when no step qualifies). The rule: the policy's share is at least the scripted controller's, or within the exam's spread of it (a tie), or `not measured`. The simulator's own hit test is an instant check (the bot's view against the target's position at the end of the step), like the bullet, so it adds no travel time.

The moving target draws a movement style for each episode and may switch style every 2 seconds (`mapgen.sim.target_styles`): steady running, strafe jiggle (period 0.2 to 1.0 s), stop-and-go, crouching mid-move, sudden reversals and sprint bursts. The motor cuts every request to the theater's speed limits, so no style is faster than a player. The motor has no jump and there is no stamina model, so a sprint burst alternates the run speed with a walk. A target that does not move stays still. The style of each step is in `StepInfo.style`. No reward goes to the target and it never reacts to the bot.

The curriculum declares the hit rate of each kind (at least the scripted benchmark's, on the hold-out maps) and the return (above the warm start, on the training maps) as the rules the trainer checks. The results are deterministic JSON (`aim_exam`, with a schema version).

### Episodes need the target in sight

The aim and move-and-shoot stages and their exams draw a setup again when the target is in sight for less than `MIN_SIGHT_SHARE` (0.3) of the steps. The check walks the agent and the target along their routes at `MAX_SPEED` and uses the sight test of the environment (`level0env.sight_share`). A setup is drawn at most 8 times. `Level0Config.min_sight_share` turns the rule on (0 is off); the exam configuration of every stage turns it on, so the held-out set follows the same rule as training. The positional stage keeps its hidden start. Its setup must have an opening that the target's eye sees, at least 100 units away, so a peek can show the target (`positionalexam.peekable`). The scripted positional controller reads only the sight-limited memory of the target. Before it has seen the target it guesses the line to it from the way to the opening and tries the two sides of a pie corner in turn. The line is snapped to 8 directions, because a primitive restarts when its point changes. This costs the controller some accuracy on openings at other angles.

Every exam reports the hit measures of the steps with the target in sight: `hit_rate_in_sight` (hits divided by the counted steps in sight), `hits_per_visible_second` and `sight_share`, next to the plain `hit_rate`. The pass rules of the aim, move-and-shoot and positional stages compare `hit_rate_in_sight`. The exams also report `setups_kept`, `setups_rejected` and `setups_unmet` (setups still invalid after the last draw). The stage page shows `setups_rejected`.

## The move-and-shoot sub-stage

The third level-0 sub-stage trains a bot to follow its route and fire at a walking target (`mapgen.sim.shootstage.MoveAndShootEnvironment`). It may keep walking while it fires (strafe-shooting) or stop and fire (stop-to-shoot). It chooses which, because only the primitives are programmed. The reward counts outcomes only: the hit weight (1) for each hit, minus 0.01 for each unit from the route's point of that moment. The stage uses the same motor as the played rounds, so the speed limit, reaction time, aim spread and tracking lag apply to every action. The simulator has no speed-dependent spread yet, because the game's formula is not measured. The stage starts from the checkpoint of the aim sub-stage, or from a new network. The cap is `shoot_iterations` steps. The target never fires, so the reward has no damage-taken term yet.

The exam of the trainer gives the path error, the hit rate and the return on the training and hold-out maps, with the `spread` of each. `shootexam.run(policy, benchmark=..., warm_start=...)` is the full exam on the hold-out maps at the four skill settings. The stage passes when all of these hold:

- At every setting, the hit rate is no more than 0.05 below the scripted benchmark's, and the path error is no more than 5 units above it.
- The mixed-setting return beats the warm start's.
- The hit rate never falls from low to mid to high skill.

## The positional sub-stage

`mapgen.sim.positionalexam` and `mapgen.sim.positionalstage` are the fourth level-0 sub-stage: peeking and corner slicing around the cover of a stock-map region. `positionalstage.PositionalEnvironment(train_config)` is its `StageEnvironment`. In this stage, and only in this stage, the intents of the network can carry a primitive (`Level0Config.primitives`); the earlier stages drop it. The network has four choice bits: fire, peek, pie corner and side. A peek goes sideways about where the bot saw the target. A pie corner sweeps around the move point of the action.

Each episode is one of two scenarios. The target stands still in an area that the bot's start cannot see. The route of the bot is the opening: an area that sees the target, given to the network as the waypoint.

| Kind | The start |
|---|---|
| `peek` | 40 units to the side of the opening. A peek toward it puts the bot in the opening for 0.4 s, then back. |
| `corner` | 60 units from the opening, a quarter turn from the target's line. A pie corner around the opening ends on the line. |

The scenario picks, from 256 random pairs of areas, one whose start is hidden. A region with no such pair gives the best pair it has. A micro-map has no cover, so there it is only a warm-up.

The reward counts outcomes only: a hit pays 1, and each step in the target's sight costs 0.2. It names no primitive: the network may peek, slice, walk or stand. The target never fires, so the time in its sight (`exposed_seconds`) stands for the damage taken. The stage starts from the checkpoint of the move-and-shoot sub-stage, clones `scripted_positional` for `bc_steps` steps, then trains with PPO. Its checkpoint holds the weights only.

The full exam, `positionalexam.run(policy, benchmark=..., warm_start=...)`, plays both kinds on the hold-out maps at the four skill settings. The stage passes when all of these are true:

- For every kind and setting, the hit rate is no more than 0.05 below the scripted controller's, and the exposed seconds are no more than 0.25 above it.
- For every kind, the hit rate at the mixed setting is higher than the warm start's.
- For every kind, the hit rate does not fall from low to mid to high skill.

The curriculum declares the same hit-rate and exposure rules for the trainer. The results are deterministic JSON (`positional_exam`, with a schema version).

## The grenade sub-stage

`mapgen.sim.grenadeenv`, `mapgen.sim.grenadeexam` and `mapgen.sim.grenadestage` are the fifth level-0 sub-stage. `grenadestage.GrenadeEnvironment(train_config)` is its `StageEnvironment`. One episode is one grenade, a frag or a smoke, thrown from one area of a stock-map region to the centre of another, 250 to 1100 units away. The stage needs the region sources with their collision meshes (a run with a corpus has them). The policy gives the yaw, the pitch, the throw mode (overhand or underhand) and the cook time. The geometry is a fact of the map, found by casting the aimed arcs against the collision mesh, as `mapgen.sim.explosives.throw_reach` does:

| Geometry | The way to the target |
|---|---|
| `open` | The low arc to the target is clear. |
| `over` | The low arc is blocked and the high arc is clear. The grenade must go over the cover. |

The exam reports each thrown kind and geometry (`frag_open`, `frag_over`, `smoke_open`, `smoke_over`), because the fuses differ (4 s and 3.5 s, from the theater). A bank shot off a wall is left out: nobody has measured the bounce.

The flight uses only read or measured numbers: the theater's throw speeds and fuses, the navigation gravity and the collision mesh. An overhand throw leaves the hand 1.81 s after the press and its fuse starts 1.39 s after the press. An underhand throw leaves after 1.48 s and its fuse starts then. A cook longer than the release time holds the grenade, so it goes off sooner after it leaves the hand. The game has not measured what a grenade does after it touches something. So the model stops a grenade at its first contact with the mesh, puts the blast there, and counts the time from the contact to the blast as time on the ground.

The network is the level-0 network with throw outputs added. The throw is written into the input of the level-0 actor, whose first two layers are frozen. A new throw head reads their hidden layer and the throw, and gives the four outputs. A checkpoint of an earlier sub-stage loads for every weight it has, and the head starts from the seed, so a run continues from the checkpoint of the positional sub-stage. This stage's own checkpoint holds the level-0 weights and the head, and resumes as the other stages do. The weights of the earlier sub-stages never change here.

The reward counts outcomes only: the share of the blast's damage that reaches the target (the frag's linear falloff over its radius, for both kinds), less 0.1 for each second the grenade lies on the ground before it goes off. A new head first clones the scripted throwers (`bc_steps` steps), then trains with a policy gradient (`grenade_iterations` steps at most). The scripted throwers are this project's own design: a low arc in the open and a high arc over cover, thrown overhand with no cook.

The stage passes (`level0-5-grenades` in `mapgen.sim.curriculum`) when, for each thrown kind and geometry on the hold-out maps:

- the share of throws that go off within 150 units of the target is at least the scripted thrower's;
- the mean distance of the blast to the target is at most the scripted thrower's;
- the mean seconds on the ground before the blast are at most the scripted thrower's;

and the return on the training maps beats the warm start. `grenadeexam.run(policy, benchmark=..., warm_start=...)` is the full exam on the hold-out maps. Its results are deterministic JSON (`grenade_exam`, with a schema version).

## Light replay records and re-simulation

The trainer records nothing per tick while it trains. At each checkpoint it writes one light record for each exam episode (above). The exam plays the greedy policy with its move offset snapped to a grid of 1/256 of an area spacing (and clipped to plus or minus 2 spacings). `mapgen.sim.episode_record` packs one action into one integer, so the record holds the exact action. A bot with no chosen action (the passive target) records 0.

On a checkpoint with 32 exam episodes of 5 seconds, a record is about 3.2 KB and a checkpoint holds about 100 KB of records. Writing them takes about 25 ms, against about 0.7 s for the exam itself on the CPU. A checkpoint file is kept for every checkpoint: the trainer deletes none, so every record has its checkpoint.

`mapgen.sim.resim.resimulate(run_dir, step, episode)` rebuilds one episode. It resets the exam batch from the recorded seed, plays the episode with the recorded actions forced, and writes the fields the curriculum stage declares for each tick and bot (`episode-full/1`). The policy value, the top action probabilities and the entropy are recomputed from the checkpoint at that step. It compares the positions with the keyframes. When a position is more than `TOLERANCE` (2 units) from a keyframe, the status is `drifted`. With the checkpoint missing, the status is `cannot-rebuild`. The result is cached as `replays/step-N.episode-K.full.json`, tied to the hash of the light record. `mapgen sim exam-replays` still draws its GIFs from `replays/step-N.json`.

## Watching a run live

Open a second WSL terminal while the trainer runs, and go to the repository. Run this with the same run folder that `sim train` writes:

```
mapgen sim dashboard RUN_DIR --serve
```

Then open `http://127.0.0.1:8000/` in the browser. Use `--port 8001` if port 8000 is busy. Press Ctrl-C in that terminal to stop the server. It reads the run folder only, listens on 127.0.0.1 only and adds no dependency.

The pages update by themselves every 3 seconds, with no reload. They stay correct while the trainer writes, after the run ends and after a resume. The overview and run info pages show the phase (behaviour cloning or PPO), the step and the total, the time left, episodes per minute, the wall time, the device, and whether the run is training, paused or finished. The metrics page draws every number in `metrics.jsonl` as a curve, with a smoothing control.

The trainer writes these extra metrics: `grad_norm`, `learning_rate`, `kl`, `clip_fraction`, `explained_variance` and `episode_length`. `timing.jsonl` holds the wall-clock time of each logged step (the rate and the time left come from it). A line after PPO steps also holds `samples_per_second`: the environment steps per second since the line before. In a curriculum run, only the movement stage reports its samples. When the device reports them, a line also holds `device_memory_peak_bytes` (from JAX) and `device_use_percent` (from `nvidia-smi`, on an NVIDIA GPU). `run.json` holds the device and its memory when JAX reports them. These two files depend on the machine, so a resumed run matches an uninterrupted one in every other file. A page says "not recorded" for anything the folder lacks.

In a curriculum run, each stage start or resume also adds a line with `"phase": "setup"`, the `stage`, the `step` and `setup_seconds` (the time `start` took) to `timing.jsonl`. The readers of the logged steps skip it. Each part of the setup (for example `hull_links_build` for one map) is also a `setup` line, with `part`, `seconds` and `map`. The trainer writes this line when the part ends, so a setup that is stopped still shows the maps it finished. The curriculum run saves the regions it samples in `regions/` of the run folder (`region_cache` in the config). The file name is a hash of the sources (areas, edges, sight data), the region count, the seed, the split and the limits, so a start with the same inputs loads the regions and a start with other inputs samples again. Within one process, the exams reuse the regions the same way. The grenade stage saves its batches of throws (`throws-*.npz`) in the same folder, keyed by the regions, their sources, the seed and the asked geometries and kinds. Set `region_cache` to a folder outside the run to share both between runs and tuning trials on the same regions; the files are written atomically and named from the hash alone.

A curriculum run writes `heartbeat.json` in the run folder every 5 seconds (time, process id, phase, step). When the trainer stops, it writes a final `stopped` state with a reason: `finished` when every stage ran, `interrupted` after SIGTERM, the stop message, or `error: ...`. The dashboard shows `training` while the heartbeat is less than 60 seconds old. It shows `paused` when the trainer stopped for any reason other than finishing, or when the heartbeat is older than that. A paused run lists when it stopped, why, and the checkpoint it resumes from, and a stage that said `training` shows `paused`. Each start adds a line to `starts.jsonl`; the later ones are the resumes, listed on the page. A run folder with no `heartbeat.json` keeps the older rule (a log that stopped growing is `stopped`).

`mapgen sim pause RUN_DIR --reason "GPU measurement"` writes `paused.json`, and the dashboard shows the reason while the run is paused. It does not stop the trainer. Starting the trainer again removes the note; `--clear` removes it by hand.

The JSON endpoints are `/api/progress`, `/api/metrics` and `/api/stages`.

## Retention exams

When a stage ends on a checkpoint that passed, the trainer runs the exam of every earlier stage on that checkpoint (`examine` of the earlier stage's environment). The stage's `retention` entry lists one row per earlier stage: whether it still passes its rules, whether its main metric is within the noise band (`curriculum.noise_band`) of the stage's own best exam, and so `retained`. If any earlier stage is not retained, the stage fails with the result `failed, forgot <stages>` and the run stops. The last stage's best checkpoint is the final level-0 checkpoint, so it is examined on every earlier stage. The stage page shows the rows. A stage environment without `examine` is skipped.

### Rehearsal

So that later training keeps the earlier skills, every stage after the first trains on a mix. `rehearsal_share` (default 0.25, from 0 up to but not including 1) is the share of each training batch that comes from the earlier stages that passed, split evenly between them. The count per stage is fixed for a batch (the share times the batch, divided by the number of stages, rounded down), not drawn at random. The batch keeps its size, so a rehearsed episode costs the same as an own one. Each rehearsed episode keeps the scenarios, the feature switches and the reward of the stage it comes from, so it is scored with that stage's reward. One rollout plays the whole batch. When the stages have different episode lengths (movement plays longer episodes than the others), every episode in the batch gets the longest route length, the rollout runs the longest length, and PPO counts only the first steps of each episode. A stage that did not pass is not rehearsed, and a stage whose environment has no `draw_episodes` (the grenade stage, which throws instead of rolling out) is not rehearsed and does not rehearse. With `rehearsal_share: 0` the run writes the same files as a run without rehearsal. `stages.json` gives, for a stage that rehearses, a `rehearsal` entry with the `share`, the `stages` and the `episodes` per batch from each. The stage page shows it. The exam of the stage and its retention exams do not change.

## Inference latency

`mapgen sim net-latency [--hidden 64 128 256] [--bots 50] [--repetitions N] [--cpu]` prints one JSON line per width with the p50 and p99, in milliseconds, of one jitted forward pass of the level-0 network for a batch of bots. The time includes the copies to and from the device. `--cpu` pins JAX to the CPU with 2 threads. Nothing is written to a file.

## How the trainer runs its steps

The trainer runs several steps in one call of one compiled JAX function (`Trainer.train_steps`). The call covers each step's key, the reset of its episodes, the rollout, the advantages and every PPO epoch. The host copies the logged numbers only at a `log_every` step. `mapgen sim train` runs to the next logged or checkpoint step in one call. The curriculum trainer runs to the next logged or checkpoint step in one call when the stage environment has a `steps` method. The movement stage has one. The results are the same as one step per call.

`mapgen sim train-profile --config CONFIG --steps N --rollout-episodes A B ...` times one PPO iteration on the device that JAX picks. For each `rollout_episodes` value, it prints one JSON line with these values:

- The seconds of each part: reset, rollout, advantages and updates, the copy of the logged numbers, and the checkpoint bytes.
- The steps and samples per second of N steps in one call, and the steps per second of one call per step.
- The peak memory and the use of the device, when the device reports them.

It writes no file. The peak memory is the peak of the whole process, so the command runs the values from smallest to largest. PPO updates use the whole batch, so `rollout_episodes` is the only batch size to sweep.

`--trace-fused N --trace-dir DIR` writes a device trace and does not time anything. For each `rollout_episodes` value, the command first runs the warm-up that compiles the call, outside the trace. Then it traces only N iterations in one call (`Trainer.train_steps`, the way the trainer runs them) into `DIR/<episodes>/`. No other part of the profile runs, so the trace holds only the rollout and update kernels. The Python tracer is off. The command refuses more than 256 rollout episodes (`TRACE_MAX_EPISODES`), because a trace of a full batch once used up the host's memory. It prints one JSON line per value with the traced seconds and the folder.


## The level-1 exam

`mapgen.sim.level1exam.run(policy, warm_start=..., regions=..., inference_p99_ms=...)` runs the exam of a level-1 stage on hold-out regions (maps cut by `region_sim_map`) with the stage's switches. A policy is given as a factory, `(Level1Env, Task) -> Level1Policy`, so it can read the region and the goal. The benchmark is the frozen scripted level-1 policy (`scripted_benchmark`); it only moves to the goal's area. An episode gives each side one goal on one area (take against hold, move to against hold, leave against take, each with the policy on either side). A win is the policy's goal done and the other's not; a draw counts half. The pass rules are in the module docstring, with their numbers. Skill settings (low, mid, high, mixed) set the policy's knobs; the benchmark stays at mid. Sweeps play the low end, centre and high end of each setting on the design's list (friendly fire for explosives, `bot_damage`, the respawn delay, the resupply delay and penalty) that has a range in `settings.py` and whose feature the stage turns on. Any other listed setting is written under `sweeps.not_swept` with the reason (no range yet, or off in this stage), never as a pass; with nothing swept, the sweep rule holds over no points. The exchange ratio counts kills, because the cores keep no damage yet (`exchange_ratio_counts` says so in the JSON). Elo is a Bradley-Terry fit over every pair of the pool (benchmark, warm start, earlier checkpoints, checkpoint), the benchmark fixed at 1000. `write` puts the result in the run folder as `exams/level1_exam.json` (`level1_exam`, with a schema version). The exam also writes `observations` (schema version 2): for each skill setting, the counts of `mapgen.sim.level1observations` over the policy's rounds (engage, take cover, reload timing, grenades, suppression response, clear a room, hold an angle, peeks). They are information only: no pass rule, reward or goal reads them, and the pass result is the same without them. A count comes from a per-step recording of the rounds (sight is the area visibility, a window is 2 game seconds). An observation that needs a field the cores lack, damage below a kill or suppression, is `{"not_measured": <field>}`, never 0; the dashboard shows it as "not measured". The stage page of a level-1 stage shows the table when the run folder holds `exams/level1_exam.json`. A caller builds the region maps with `regions.sample_regions` on the held-out maps (`holdout=True`, see `micromaps.is_holdout`) and `regionmap.region_sim_map`.

## The level-2 exam

`mapgen.sim.level2exam.run(commander, maps=..., inference_p99_ms=...)` runs the exam of a level-2 stage (`stage_index` picks it from `LEVEL2_STAGES`). Any commander policy can sit it. The exam plays the hold-out maps you pass in, with the stage's switches, against the fixed defender benchmark: the scripted defenders at mid skill. It compares the commander with a benchmark commander, which is the scripted commander unless you pass `benchmark=`.

Each commander plays two kinds of cell, with the same seed as the benchmark:

- Cross cells. Commander tier (weak, mid, strong) times the skill of the attackers (low, mid, high, mixed). A tier sets every commander knob to the worst end, the middle or the best end of its range.
- Sweep cells. At the strong tier and mid skill, each numeric server setting (capture time, counterattack delay and duration, the wave counts) at the low end, the centre and the high end of its range, and each switch on and off.

A cell gives the objective success (the share of the map's objectives the attackers take) and the win rate. The stage passes when all of these are true:

- The mean objective success over the cross cells is at least 0.05 above the benchmark's.
- No cross cell is more than 0.15 under the benchmark's.
- Success does not fall by more than 0.1 when the skill or the commander tier goes up.
- At the ends of each range and with each switch either way, success stays at least half of the success at the centre.
- `inference_p99_ms` is under 2 ms.

Tactic style is not part of the pass. The dashboard reports it as information. The results are deterministic JSON (`level2_exam`, with a schema version). `write` puts them in the run folder as `exams/level2_exam.json`. A stage with no objective on a map cannot be scored and is refused.

## The level-2 stages

A config with `curriculum: level2` trains the attack commander (`mapgen.sim.level2stage`) through the curriculum trainer. The stages are the five of `mapgen.sim.level2env.LEVEL2_STAGES`, in order. Each starts from the best checkpoint of the one before it. Levels 0 and 1 stay frozen: the commander plays over the scripted skills of the environment.

The network (`mapgen.sim.level2policy`) reads one token for each attacker and a context vector. One attention layer over the live attackers lets each token see the team. Each token has one choice for each part of an order: group, goal area, route, posture, start delay, sync, utility and utility area. The goal and utility areas are slots in the areas of the active objective. A slot or route that does not exist is masked. No part of the vocabulary names a tactic.

- **Warm start.** Before the first stage, the network copies the scripted commander of each side (the scripted defenders hold the objective in one group) on scripted rounds of the training maps (`bc_episodes` environments, `bc_steps` steps at most). It stops when the loss on a held-back tenth of the decisions stops falling, and logs that loss in `metrics.jsonl` (`phase` is `clone`). It then plays the cloned commander and the scripted commander against the scripted defenders on the training maps, logs the ratio of the two measures (`warm_start_ratio`: objectives per round, or the lives ratio on a stage with no objective), and stops the run when the ratio is under `level2_warm_start_floor` (0.9).
- **PPO.** One model plays both sides: the side is an input, and the episodes alternate sides (both teams must have the same size). Each step plays `rollout_episodes` environments, then runs `ppo_epochs` updates. `target_kl` and `value_clip` guard these updates as at level 0 (the value clip is in the units of the level-2 value head), and each `metrics.jsonl` line carries `clip_fraction`, `grad_norm` and `epochs` (the epochs that updated). The opponent of an episode is drawn by the seed: 50% the current model, 20% a checkpoint from the hall of fame (one joins every 50 updates), 30% a fixed benchmark: for the attackers' opponent, half the scripted defenders and half the stock-defender policy at its calibration values (`Level2Config.stock_defenders`); for the defenders' opponent, the scripted attack commander. Half the episodes start mid-round from a scripted round of a training map. The reward is outcomes only: objectives, the round, and lives. Each bot learns from `tau` times the team's reward plus `1 - tau` times the credit of its group (the lives its members took and lost, and the objectives they took). `tau` is 0.2 at the start of the first stage, 1.0 at the end of the second, and 1.0 after that. A round cut by the time limit is valued by the network's value of its last state.
- **Exam.** At each checkpoint, `mapgen.sim.level2exam` runs on the hold-out maps and writes `exams/level2_exam.json`. A stage with an objective is scored on objectives taken. The first stage has no objective, so it is scored on the lives ratio: enemy lives taken per own life lost. A stage with an objective also writes `exams/level2_defend_exam.json`: the objectives the scripted attackers take against the policy's defenders and against the scripted defenders (lower is better; the policy passes at 0.9 times the scripted value or less). The inference time in the exam is the commander's own call, as milliseconds per tick; `mapgen sim infer-bench` measures the whole stack.
- **Maps.** Set `level2_train_maps` and `level2_holdout_maps` (compiled map files, never the same map in both), or set `corpus` to use the calibration's split of the stock maps. A map in both lists is an error.
- **Other keys.** `level2_attackers`, `level2_defenders`, `level2_rounds` (rounds in one environment), `level2_seconds` (the time limit of a training round), `level2_exam_rounds`, `level2_exam_seconds` and `level2_iterations` (the step cap of each stage) and `level2_warm_start_floor`.

`metrics.jsonl` has one line per PPO step: the return, objectives and win rate per round, `team_spirit`, `entropy`, `approx_kl`, `value_loss`, `groups_mean`, `sync_share` and `utility_share`. A checkpoint holds the network weights only, and the same seed gives the same checkpoints.

## What a stage must show to pass

A level-0 stage rule compares the policy with the scripted benchmark with no allowance: the policy must be at least as good. A shortfall that is no larger than the exam's own run-to-run spread (`holdout.spread` of that metric) counts as a tie, so noise does not fail a stage. The stage also has a main metric (`main_metric` of its declaration) that must beat the stage's own warm start (its first exam) by more than that spread. A stage whose exams equal its warm start does not pass. A stage cannot plateau before `min_exams` exams. `stages.json` records `learning` for each stage (the main metric at the warm start, at the best checkpoint and for the scripted benchmark), and the stage page shows it.
