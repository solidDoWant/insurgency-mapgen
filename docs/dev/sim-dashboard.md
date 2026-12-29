# Training dashboard page

`mapgen sim dashboard RUN_DIR [--out FILE]` writes one HTML file from a training run folder. The default file is `RUN_DIR/dashboard.html`. The page needs no server, no script and no network. It opens as a plain file. Links to checkpoints and replays are relative to the page, so keep the page in the run folder or give `--out` a path from which the links still resolve.

## Run folder

Every part is optional, because a run is read while it is still going.

| Path | Content |
| --- | --- |
| `config.yaml` | The run configuration. The page shows it. `name` is the page title. `stage` is the stage when the metrics have none. |
| `metrics.jsonl` | One JSON object per line with a numeric `step`. `stage`, `rounds_per_minute` and `workers` are shown as the summary. Every other numeric field is drawn as a learning curve. |
| `checkpoints/` | One file or folder for each checkpoint. Each is listed with a link. |
| `exams/level1_exam.json` | The level-1 exam. The stage page of a level-1 stage shows its `observations` (counts by skill setting, information only) in a table (its `blast_damage` row shows the share of blast damage from grenades the bot was told of at an earlier decision, and the friendly blast damage per throw, so both can be watched over training); a value that is `not_measured` names the missing field. The stage page also plots the damage concentration over training: one chart for each ratio of alive counts, with the share of a side's damage that went into enemies who died, for the learner's side and the opponents' side, read from the `concentration_<side>_<ratio>` fields of the PPO rows of `metrics.jsonl` (a run without them shows no chart). It also shows `setup_balance`: for each region and goal pair, the scripted bot played against itself, with the share of rounds each side won, the draws and the rounds played. A share far from an even split marks a lopsided setup. Such setups are shown, never filtered out. |
| `exams/league.json` | The level-1 league record (`mapgen.sim.league`). The stage page of a level-1 stage shows the win rate against each pool member by step. |
| `exams/*.json` | One object per exam: `checkpoint`, `stage`, `summary` (text), `scores` (name to number) and `elo` (player to number). `mapgen.sim.elo` writes the file: it rates a checkpoint against the pool of frozen checkpoints and the scripted benchmark, which is fixed at 1000. |
| `run.json` | Optional. Its `level1` and `level0` records (the checkpoints a level-1 or level-2 run pinned, as the pins write them) add rows to the summary: the first 12 characters of the sha256, the fingerprint, and when present the `fields` that differ (a layout refusal) or the `models_changed` (a model change), the `reason` and the `failing` exam rules. The badge is `[stale]` when `check` is `retrain` or `reexamine-failed` (the pin refused the checkpoint), `[re-examined]` when `check` is `reexamined` (a model differed and the exams passed), and none for `ok`. The live site shows the same rows in a "Pinned lower-level checkpoint" section at the top of every stage page, with the same badges, read from the same `run.json` records. |
| `replays/` | The `.mp4`, `.gif` and `.npz` files. Each is linked. A checkpoint `checkpoints/step-N.*` that has `replays/step-N.mp4` or `step-N.gif` shows a "replay video" link next to its name. |

A run folder whose `config.yaml` says `curriculum: level1` is read through `mapgen.report.level1_run`. Its `metrics.jsonl` rows carry a `phase` (`ppo`) and a `step` that counts the updates. The mapping gives update `u` the step `u + 1`. Each row gets the stage `level1-1-one-v-one` and keeps its own number in `phase_step`, which is not drawn. The single page and the site both read the rows through this mapping. While the trainer runs, it writes `phase.json` (`setup` while the run starts, then `training` with the number of finished updates), so the live view shows what it does now. `mapgen sim train` also writes `stages.json` for the run's one stage: `training` while it runs, `passed` when the run finished, `failed` when the run raised a training error. A refused configuration or resume request raises `Level1InputError` and leaves the state as it was. A stopped run stays `training` at the step it reached, and a resumed run writes that step at once, not step 0. The site shows `paused` when the heartbeat stops.

The page is the same bytes for the same folder. All text from the folder is escaped. A malformed `metrics.jsonl` line or exam file is an error that names the file.

## Replay videos of the exam

`mapgen sim exam-replays RUN_DIR` draws each `replays/step-N.json` (the exam trajectories the trainer writes) as `replays/step-N.gif`. It shows the first four exam scenarios one after the other, top-down: the agent, its aim direction, the target, and the aim line while the agent is on the target (a hit). It uses the renderer of `mapgen sim render`. It reads only the run folder and writes only its `replays/` folder. The video is a GIF because Pillow writes the same bytes for the same trajectories; run the command again after new checkpoints, then write the page again.

## The curriculum site

`mapgen sim dashboard RUN_DIR --site --out SITE_DIR` writes a static site of several pages instead of the single page. It needs no server, no CDN and no network. The script `site.js` applies the saved theme (the header button cycles auto, light and dark), draws every chart as SVG from the `Values` table under it, and drives the checkpoint compare mode and the copy buttons. Without the script, the tables still show. The colours and fonts are CSS variables in `site.css`. The same folder gives the same bytes. Build the preview from the synthetic run:

```
mapgen sim dashboard tests/fixtures/synthetic_run --site --out /tmp/preview
```

`tests/fixtures/synthetic_run/make.py` writes that folder (made-up numbers, no game content). Run it again after a change to the formats, and commit the result.

| Page | Question it answers |
| --- | --- |
| `index.html` | Where is the run? Stages in order, grouped by level, with state, start, duration, passing checkpoint and margin. Stage k of n (between a passed stage and the next, "Setting up stage k of n" with the next stage's name), the step, the ETA ("unknown" until it has a rate), and under the timeline an Alerts box: at most one regression line for the training stage (its main metrics, PPO exams only, below the best at each of the last three exams by more than the exam noise) and a stalled-metric line. A stage page lists every drop. |
| `stage-NAME.html` | Is it still learning? Did this stage pass, and by how much? Is the hold-out score close to the training score? Which skill settings are weak? Links to the replays. |
| `checkpoints.html` | Which checkpoint is good? All exams on training and hold-out maps, one table for each stage, regressions marked, compare two or more: each ticked checkpoint gets a card with all its scores. On a window 1100 px wide or more, the stage, the step and the column names stay in view while you scroll. |
| `episode-STEP-K.html` | A redirect to the replay player with that episode open. |
| `player.html` | The replay player (see below). Open it with `?a=STEP`, and `&b=STEP` to compare two checkpoints. |
| `run.html` | Config, commit, device, rate history, resume command. |

### Core training runs

The schema `core_train_run` in `run.json` alone makes a folder a core run. The site does not read a `curriculum.json` or `phase.json` in such a folder. The pages are the overview, the checkpoints and the run info (`mapgen.report.core_site`). The overview shows the stages, how well the model plays and the exams. The curves of the training algorithm (PPO), from `metrics.jsonl`, are in the closed part "Optimizer and PPO health" at the end. For a folder with several core runs, such as `l0`, `l1` and `l2`, give the folder above them. Its top page lists the state of each run.

A stage shows as passed only with an exam result in `exams.json`. That result also wins over a "passed" in `stages.json`. The exam table shows the model beside the scripted and the random baseline. It lists every pass condition (`pass.*`) and names the failed ones. Without one, a stage with all its iterations done reads "finished, no exam". The site reads `stages.json` and `heartbeat.json` for the state. Both files are optional. A cut line in `metrics.jsonl` is left out and counted on the page. NaN and Infinity values are not drawn.

"How well it plays" reads `scores` in `exams.json`. Each stage has its own part, so a 1v1 exam and an 8v8 exam are never on one line. A part has four things:

- Cards with the latest exam, the change since the exam before it and the best value so far. A change has a `+` or `-` sign, the word "better" or "worse" and a colour. Lower is better for deaths, damage taken, aim error and time looking far up or down. Higher is better for the rest, also for the reload score: it is the share of the time with an empty magazine in which the bot orders a reload.
- A table of the exams side by side, with the pass conditions, the verdict and the change from the exam before the latest one.
- One chart over the training step for each score that the exams record.
- A table of each map, from the keys `MAP_kills` and `MAP_obj`.

Some scores have a card and a table row in every stage: round win rate, Elo, gate score, kills, team kills, objectives, progress to the objective, walking but stuck, reload and aim error. A score that an exam does not record reads "not measured", never zero. Lower is also better for team kills and for walking but stuck. Elo and gate score are read from the result or from `scores`. `aim_yaw_error_deg` and `aim_pitch_error_deg` count as `aim_yaw_deg` and `aim_pitch_deg`. `kills`, `team_kills` and `objectives` count as the names per episode or per round.

A baseline line shows only where an exam has a `scripted_`, `random_` or `idle_` value (or `baseline.scripted.` and so on) for that score. An exam whose checkpoint is not `step_NNNNNN`, such as `latest`, is not on the charts. The page says so.

The overview starts with alerts (`mapgen.report.core_alerts`). There are three kinds.

- Regression. A tracked score is worse than its best earlier value at each of the last three exams. The drop must be more than 5 % of the best value. Each stage is checked on its own, and it needs four measured exams with a step. A missing score is left out. If an exam script has no value for walking but stuck or progress to the objective, it writes zero. The check leaves such a zero out.
- Stalled. `mean_reward`, `her_mean_reward`, `value_loss`, `policy_loss` or another of `WATCHED_METRICS` is the same in the last three rows of `metrics.jsonl`.
- Clip or Freeze. The findings of the collision check, from `collision_audit.json` in the level folder. Ticks in a row of one bot are one finding. Five are shown and the others are in a closed list.

A level folder with `exams_raw.json` and no `exams.json` is checked from that file. When the file cannot be read, a note takes the place of the regression alerts.

To write that file for the replays of a run, use `scripts/sim/fuzz-collision.py MAPS_DIR --replay RUN/replays/step-00000000.json --json-out RUN/collision_audit.json`. Give `--replay` once for each file. If all four values are known and the step has a replay, a finding links to `player.html?a=<step>&episode=<k>&tick=<t>&bot=<b>`. The player opens at that tick with that bot picked. A finding of the movement test (no `--replay`) has no step and no link. A missing or broken file shows nothing.

### Replays of a core run

`python -m mapgen.sim.core_replays RUN_DIR MAPS_DIR` plays the exam's held-out maps again from a saved checkpoint. RUN_DIR is a level folder or the folder above `l0` and `l1`. It plays the whole exam batch and records the first lanes. The options `--held-out`, `--episodes`, `--max-ticks` and `--seed` must match the exam.

Each level folder gets the files of the player in `replays/`. The core pages then include `player.html`. Level 2 is refused. The core exam cannot play a commander.

The player draws every player of the `players` list in `step-N.json`. Attackers are blue and defenders red. A white ring marks each player that the model plays. The model plays one whole team. A dead player is a cross. A crouched player is a smaller disc with a ring, and a prone player is a long disc. The short line shows the view, and a yellow line shows a shot. The active objective is a yellow circle with its capture progress. The side panel gives the outcome, the objective and who is alive. The 3D view shows the same players on the map of the chosen replay. A replay without `players` looks as before. A click on a player opens a card (see the layout below). The card names the weapon in the player's hands and gives its basic stats from the weapon table. An older replay has no weapon names, so its card shows none. Paths, in the Layers menu, says whose paths both views show: none, the picked player, the model team, the attackers, the defenders or all. With no pick, Selected shows the path of A0. One path alone runs from dark to light. Of several paths, each has its own colour, and the roster underlines the name in that colour. The picked player's path is thicker. The card has a button for the spread cone of the picked player. The 3D layer list has the same switch. It is off at first. The cone takes the weapon's spread from the replay. It does not show the effect of stance, sights or recoil. An older replay has no spread, so it shows no cone. The Events tab beside the views shows what happened, in order of time. It holds kills, deaths, hits, shots, reloads, weapon switches and captures. You can filter it by type and by player. Shots are off at first. The list marks the latest moment as the replay plays. A click on a line jumps to that moment. A hit line names the player that did the damage, not the victim. An older replay records no reloads or switches. The 3D view needs the live server with `--maps`.

### Where the stages come from

`src/mapgen/sim/curriculum.py` holds the curriculum definition. Each stage declares its `level`, its `metrics` (key, label and which direction is better), its pass `rules` and the inspector `fields` it carries. A rule compares one metric of the policy with the scripted benchmark, the warm start (the first exam of the stage) or a fixed value, with a margin; the stage passes when every rule holds. The trainer writes the definition to `curriculum.json` in the run folder; without that file the page uses the code. A new stage appears on the site with no dashboard change, and a stage page shows only the metrics that stage declares.

Other files the site reads, all optional:

| Path | Content |
| --- | --- |
| `curriculum.json` | The stages as above. |
| `stages.json` | `current`, `step`, `stopped_unbuilt` (the stage the run stopped before because it has no environment yet), `eta_seconds` and, per stage, `state` (`training`, `exam pending`, `passed`, `failed`; the site shows a failed stage of a run with `continue_after_cap` as `capped`; a failed stage that the run went on past (`advance_on_fail`) has `continued: true`; the site shows it as `failed (continued)`, never as `capped`, and the overview lists these stages in a note; a stage that started after a failed one shows its own state and the note `started after X failed`, on its page and in the overview timeline; a stage not listed has not started), `started`, `duration_seconds`, `checkpoint` and `margin`. |
| `exams.json` | The trainer's exams. Each entry may add `stage`, `elo` and `skills` (the main metric for each skill setting). |
| `metrics.jsonl`, `timing.jsonl` | One line per logged step on the run's step axis, tagged with the stage. The level-0 curriculum trainer writes a line every `log_every` steps and at every checkpoint (where it also holds the exam's training-split score of each declared metric under `exam_<key>`, never under the training key, so the `return` curve stays the training rollout's (the whole batch, rehearsed episodes included; `own_return` is the stage's own episodes only). The stage page draws the training return from `own_return`, titled "training: own-stage episodes, sampled actions", beside the exam's return; a run with no `own_return` draws the whole-batch `return`, titled as such. The `return` pass rule reads the exam (training split against the scripted controller), so rehearsal does not change it; the stage page draws the exam scores from `exams.json` as a separate "Exam, greedy policy" series). `timing.jsonl` gives the rate and the time left on the overview and the run page. |
| `run.json` | `commit`, `device` and `resume_command`. A level-1 run also has `level0`: `source` (`scripted` or `checkpoint`) and, for a checkpoint, `path`, `sha256`, `fingerprint`, `check` (`ok` or `reexamined`) and, after a re-examination, `models_changed`. |

A metric of a stage regressed at a checkpoint when its training-split exam value is more than 5 % worse than the best earlier exam of the same stage. Worse means lower for a "better ↑" metric and higher for a "better ↓" one (path error, fall rate). A mark is drawn only on the chart of the metric and the stage that regressed, only inside that chart's step range. Its tooltip says what regressed, by how much and against which best checkpoint. Every chart says its better direction on the plot. A trend whose whole range is inside 5 % of its largest value reads "has levelled off", and the y axis spans at least 10 % of the largest value, so exam noise is not zoomed into a trend. A metric has stalled when its last three values in the stage are equal. Only metrics meant to improve are watched: the return, the losses (`WATCHED_METRICS` in `mapgen.report.site`) and the metrics the stage declares. Settings, schedules and quantities a stage fixes (`epochs`, `learning_rate`, `episode_length`) and any new logged field are never watched.

A level folder without `exams.json` is read from `exams_raw.json`. It gives the scores, the baselines, the Elo and the gate score, but no pass verdict. `best_checkpoint.json` shows in the comparison of runs only.

### Exam metric labels

The table is generated from code. Under the layering rule (`SPEC.md`, principle 6) a run with the level-0 order input has no reward term that grades a tactic (`exposed`, `bad_reload`, `miss_extra` and the grenade dwell cost). The metrics `bad_reload_seconds`, `exposed_seconds` and `dwell` stay as diagnostics until their exam rules are removed. The level-1 exam reports these tactics as observations (`exposure`, `misses`, `grenade_landing`, and `reload_timing`), `exposure` and `reload_timing` are always measured, and `misses`, `grenade_landing` and `intent_error` are `not_measured` when a round's recording lacks the field (the live exam fills them when a level 0 plays through the motor). `reload_timing` is a count of reloads begun with an enemy in sight, unlike level 0's `bad_reload_seconds`, which is seconds. It also reports the intent error (the path error in units and the aim error in degrees of level 0 against the order) with an alert (`mapgen.sim.level1intent`). The alert is on when a measure is over the limit that `level1exam.run` gets as `intent_limits` (by skill setting: the scripted controller's `path_error` on the hold-out maps in the last exam of `exams.json` in the run of the pinned level-0 checkpoint, the same for every setting because that exam has one; a run with no such exam has no limit, and `aim_error` has none). The intent error measures the distance to a route point that moves from where the bot stood when the order's end point last changed towards that point at the ordered pace, as level 0's own route point moves. `misses` counts rounds only with `combat` on; without it the observation is `not_measured`. `grenade_landing` scores 1 for a grenade that goes off at the area of its throw request and 0 for one dropped at its holder's death outside that area, or more than 25% over the earlier checkpoint's (`previous_observations`). No reward reads it, and it is shown beside the exams, never in a pass rule. `level2pin.examine_level1` plays the run's level 0 behind the learners and writes the report to `exams/level1_exam.json`. The next checkpoint's exam reads this report as the earlier one. The level 0 is the scripted one, or the pinned level-0 checkpoint that the run recorded in `run.json` (`level1pin.played_level0`). The exam stops if that file no longer has the recorded sha256. Without a level 0 behind the learners (`level1exam.run(level0=...)`) the environment records no hits, throw detail or intent trace, so `misses`, `grenade_landing` and `intent_error` say `not_measured`.

Every exam metric has a plain label, a one-line description and a better direction. They live in one table in code, `FAMILIES` in `mapgen.sim.metric_help`; the stage page shows them (the description under the group heading and on hover) and this table is the same text. The per-kind variants of a metric (flat, slope, stairs, drop, ...) are grouped under one heading with the key of the family.

| Key | Label | Better | What it measures |
| --- | --- | --- | --- |
| `reach_rate` | Reach rate | ↑ | Share of exam episodes where the bot reached its goal (per kind: `KIND regions only`) |
| `time` | Time to goal | ↓ | Mean seconds the bot took to reach its goal (per kind: `KIND regions only`) |
| `fall_rate` | Fall rate | ↓ | Share of exam episodes where a fall cost the bot health (per kind: `KIND regions only`) |
| `fall_health` | Health lost to falls | ↓ | Mean health (of 100) that falls cost the bot in an exam episode (per kind: `KIND regions only`) |
| `speed_held` | Ordered speed held | ↑ | Share of the steps toward the goal at which the bot's ground speed was within 15% of the speed it was ordered (walk, run or the crouch gait), on flat, slope and stairs episodes (per kind: `KIND orders only`) |
| `stance_held` | Ordered stance held | ↑ | Share of the steps toward the goal at which the bot stood or crouched as it was ordered (per kind: `KIND orders only`) |
| `ordered_reach_rate` | Reach rate under orders | ↑ | Share of the episodes with an order where the bot reached its goal, the episodes the time ratio is taken over (per kind: `KIND orders only`) |
| `time_ratio` | Time over the ordered path time | ↓ | Mean, over the episodes that reached the goal, of the time taken over the time the ordered stance and gait take to come within the reach radius of it (the path less the radius, over the speed); 1 is as ordered, under 1 is faster (per kind: `KIND orders only`) |
| `final_distance` | Final distance to goal | ↓ | Median distance in units from the goal at the end of an exam episode (per kind: `KIND regions only`) |
| `final_distance_p90` | Final distance to goal, worst tenth | ↓ | Distance in units from the goal at the end of an exam episode that 90% of episodes stay within (per kind: `KIND regions only`) |
| `closest_distance` | Closest distance to goal | ↓ | Median of the closest distance in units the bot came to its goal in an exam episode (per kind: `KIND regions only`) |
| `hit_rate` | Hit rate | ↑ | Share of shots that hit the target (per kind: `KIND targets only`) |
| `hit_rate_in_sight` | Hit rate in sight | ↑ | Share of the steps with the target in sight, and fire ordered, in which a shot hit it (per kind: `KIND targets only`) |
| `carried_out_rate` | Orders carried out | ↑ | Share of the ordered peeks and pie corners that were carried out: the watch point in sight for the ordered hold, and after a peek the bot back in cover (per kind: `KIND orders only`) |
| `health_removed` | Health removed | ↑ | Mean health (of 100) that the bot's rounds took from its target in an exam episode with an order to fire (per kind: `KIND episodes only`) |
| `health_lost` | Health lost | ↓ | Mean health (of 100) that the target's rounds took from the bot in an exam episode (per kind: `KIND episodes only`) |
| `fired_against_order_rate` | Hold-fire orders broken | ↓ | Share of the exam episodes with an order not to fire in which the bot fired against it (per kind: `KIND episodes only`) |
| `time_to_first_hit` | Time to first hit | ↓ | Mean seconds from the start of an exam episode to the first hit ordered (the whole episode when none) (per kind: `KIND targets only`) |
| `on_point_rate` | Turns onto the ordered point | ↑ | Share of exam episodes with an order to turn in which the bot's view came onto the ordered point (per kind: `KIND points only`) |
| `time_to_point` | Time to the ordered point | ↓ | Mean seconds until the bot's view was on the ordered point (the whole episode when it never was) (per kind: `KIND points only`) |
| `kill_rate` | Targets killed | ↑ | Share of the exam episodes with an order to fire in which the bot killed its target (per kind: `KIND episodes only`) |
| `time_to_kill` | Time to kill | ↓ | Mean seconds from the start of an exam episode until the target was dead (the whole episode when it lived) (per kind: `KIND episodes only`) |
| `health_per_second_in_sight` | Health removed per second in sight | ↑ | Mean health (of 100) that the bot's rounds took from its target for each second the living target was in sight (per kind: `KIND episodes only`) |
| `time_to_goal` | Time to goal, late or never counted | ↓ | Mean seconds the bot took to reach its goal (the whole episode when it did not) (per kind: `KIND episodes only`) |
| `reload_seconds` | Seconds an ordered reload takes | ↓ | Mean seconds from an order to reload until the reload was done (per kind: `KIND episodes only`) |
| `episodes` | Episodes | ↑ | Number of exam episodes behind the other values (per kind: `KIND only`) |
| `setups_rejected` | Setups rejected | ↓ | Exam setups redrawn because the target was in sight for too little of the route (per kind: `KIND targets only`) |
| `fire_on_target` | Shots on target at fire time | ↑ | Share of the rounds fired in sight at the moving target that the simulator scored as hits |
| `fire_on_target_run` | Shots on target at run speed | ↑ | Share of the rounds fired in sight at a ground speed of at least 125 units per second that the simulator scored as hits, in a run with orders |
| `ordered_fire_rate` | Fire rate under a fire order | ↑ | Rounds per second in the steps in sight where the order says fire = yes, leaving out the steps with the weapon lowered, in a run with orders |
| `rounds_against_order` | Rounds against the order | ↓ | Mean rounds per episode fired while the order says fire = no, in a run with orders |
| `bad_reload_seconds` | Badly timed gun seconds in sight | ↓ | Mean seconds per episode of avoidable bad gun timing with the enemy in sight: the firing time of the rounds a reload begun with rounds still in the clip threw away, and the time empty with no reload begun. Move-and-shoot only, on the full gun model |
| `lead` | Lead on moving targets | ↑ | Degrees the view is ahead of the moving target, mean over the steps where it moved (observed only: bullets are hitscan) |
| `exposed_seconds` | Seconds in sight | ↓ | Mean seconds the bot stood in the target's line of sight (per kind: `KIND scenario only`) |
| `success` | Throws on target | ↑ | Share of grenade throws that went off close to the target (per kind: `KIND throws only`) |
| `error` | Landing error | ↓ | Mean distance in map units from where the grenade went off to the target (per kind: `KIND throws only`) |
| `dwell` | Seconds on the ground | ↓ | Mean seconds the grenade lay on the ground before it went off (per kind: `KIND throws only`) |
| `path_error` | Path error | ↓ | Mean distance in map units from the bot to its route |
| `return` | Return | ↑ | Mean total reward of an exam episode |
| `lives_ratio` | Lives ratio | ↑ | Enemy lives the bots took for each life they lost |
| `exchange_ratio` | Exchange ratio | ↑ | Enemies the bots killed for each death of their own |
| `objective_success` | Objectives taken | ↑ | Share of exam rounds where the bots took the objective |
| `attack_lead` | Attack, lead over the bar | ↑ | How far the attack measure is above 1.1 times the scripted commander's, at the mid tier and mid skill |
| `attack_lead_stock` | Attack on stock bots, lead over the bar | ↑ | How far the attack measure against the game's stock bots is above 1.1 times the scripted commander's |
| `defend_lead` | Defence, lead over the bar | ↑ | How far the share of objectives lost stays below 0.9 times what the scripted defenders lose |
| `exam_rules_held` | Exam rules that hold | ↑ | Share of the pass rules of the attack and defend exams that hold |
| `win_rate` | Round win rate | ↑ | Share of exam rounds the bots won |

### Training metric labels

A unified-core training run logs these values for each iteration. They come from the same table in code. Some values are settings or counts. Others are good or bad only in context. Such a value has no better direction.

| Key | Label | Better | What it measures |
| --- | --- | --- | --- |
| `mean_reward` | Mean reward per step | ↑ | Reward per rollout step as the environment paid it, before HER relabelling |
| `explained_variance` | Explained variance | ↑ | Share of the return variance that the value network predicted, 1 is exact |
| `value_loss` | Value loss | none | Loss of the value network, small also with little reward to predict |
| `policy_loss` | Policy loss | none | PPO clipped surrogate loss, not a measure of how well the policy plays |
| `entropy` | Entropy | none | Randomness of the action distribution, summed over the action dimensions |
| `approx_kl` | Policy change (KL) | none | Approximate KL divergence of the policy update, a high value ends the epochs early |
| `clip_fraction` | Clip fraction | none | Share of samples whose probability ratio left the PPO clip range |
| `epochs_run` | Epochs run | none | PPO epochs that ran in the iteration |
| `her_mean_reward` | Reward after HER relabelling | none | Reward per step after HER, a relabelled step pays 1 for a met goal, else 0 |
| `her_relabeled_frac` | Steps relabelled by HER | none | Share of rollout steps whose goal HER replaced with a later one |
| `pickup_completion_rate` | Pickup orders completed, share | ↑ | Completed over given pickup orders since the process started, 0 with none given |
| `pickup_ordered` | Pickup orders given | none | Pickup orders given in the iteration |
| `pickup_completed` | Pickup orders completed | none | Pickup orders completed in the iteration |
| `pickup_ordered_total` | Pickup orders given, total | none | Pickup orders given since the process started |
| `pickup_completed_total` | Pickup orders completed, total | none | Pickup orders completed since the process started |
| `pfsp_opponent_win_rate` | Win rate against the opponent | none | Running win rate against this iteration's opponent, which changes between iterations |
| `pfsp_opponent_idx` | Opponent slot | none | Pool slot of the opponent, slot 0 is the scripted one |
| `pfsp_pool_size` | Opponents in the pool | none | Number of opponents in the pool |
| `pfsp_episodes` | Finished episodes | none | Episodes that ended in the iteration and count for the win rate |
| `pfsp_use_learned` | Learned opponent | none | 1 for an earlier snapshot of the policy as opponent, 0 for the scripted one |

The exams of the aim, move-and-shoot, positional and movement stages also report their results for each range bucket (`mapgen.sim.ranges`): `close` under 300 units, `mid` 300 to 1000, `long` 1000 to 3000. The range of an episode is the distance from the bot to its target at the start (for movement, to its goal). The keys are `hit_rate_<bucket>`, `time_to_first_hit_<bucket>`, `reach_rate_<bucket>` and `episodes_<bucket>`, where they apply. The aim exam also reports `range_episodes_drawn_<bucket>` and `range_fallbacks_<bucket>`: the setups drawn for each bucket and those that found no area in it and took another range. The range table shows both as the Drawn and Fell back columns; a bucket with fallbacks reads "N of M fell back to another range", so a share that cannot be met is never silent. A bucket with no episode has a count of 0 and no rates, and the stage page shows "not measured" for them, not 0. The stage page lists the buckets with their counts in a section after the replays.

### Light episode records and re-simulation

Training records no per-tick state. For each exam episode the trainer writes a light record, `replays/step-N.episode-K.light.json` (`episode-light/1`): the seed, the checkpoint step, the commit, the tick length, the action each bot chose at each tick, and a keyframe of positions about every second. The schema is in `mapgen.report.episode_schema`. A record of 60 ticks and 4 bots is about 1.5 KB, so 8 episodes are about 12 KB for each checkpoint. Writing it adds no measurable time to an exam. The exam GIFs stay drawn from this data.

To inspect an episode, the dashboard re-runs it with the recorded actions forced, so the path is the one that happened even when the re-run is on CPU and training was on GPU. Full instrumentation is on. The result is `replays/step-N.episode-K.full.json` (`episode-full/1`), cached for each (checkpoint, episode). It holds, for each tick and bot, exactly the fields the stage declares (names in `INSPECTOR_FIELDS`: state, the three hierarchy levels, the policy value, top actions and entropy, and key observation fields), plus the events (shots, hits, kills, deaths, reloads, captures). The re-run compares its positions with the keyframes. If it is off by more than `resim.tolerance`, the page says the re-run drifted and shows no replay. If the checkpoint is no longer in `checkpoints/`, the page says the replay can't be rebuilt, so the checkpoints that recorded episodes reference must be kept.

The replay player (`mapgen.report.player`, `player.html` and `player.js`) draws `replays/step-N.json` top-down on a canvas: the bot, its target, its route, the aim line (from the light record: the ticks where the bot fires) and the hits. It has play and pause, a scrub bar, a speed, frame stepping and an episode picker, and it shows the episode's score (hits and the first hit). Compare mode plays two checkpoints on the same episode side by side with one clock; it warns when their seeds differ. When the light record has an `end`, the player marks that frame ("goal reached, episode over at frame N" or "time limit"), stops playback on it, greys the frozen frames on a strip under the timeline, and plays them only when "Play past the end" is ticked. A header names the run, stage, checkpoint and episode, says the episode's task in words (`STAGE_TASKS` in `mapgen.report.copy`) and gives its result: goal reached (the simulator's own flag in `goal_reached`, read at the episode's step limit; a replay without it falls back to the bot ending within `GOAL_RADIUS` of the goal in `goals`, or of the end of the drawn route when it has none), hits, time and return (the `returns` list of `step-N.json`, the summed reward of each episode, which the trainer writes). The map shows the real walls: `step-N.json` keeps, for each region, slices of the collision mesh at the eye heights of its areas (`mapgen.sim.walls`), and the player draws the slice nearest to the bot's eye in amber (it keeps the slice in use until another is more than 24 units nearer, draws the slices above and below faintly, labels the map "walls at z = … · bot eye …", and a Walls choice in the Layers menu pins one slice height instead of following the bot), apart from the grey ground of the nav areas, so a gap between areas is not read as a wall. `step-N.json` also keeps the map's other walkable areas near the region (`outside`, rectangles from `mapgen.sim.walls.outside_areas`) and the rectangles of the region's own areas (`outline`). The player draws the first faintly, labelled "walkable, outside this episode's region", and the second as a cyan outline, so empty space means only that nothing is walkable there. A replay file without them still loads. The route is drawn only up to the goal point, and the goal diamond sits on it; a replay without `goals` draws the whole route and its diamond (labelled "end of the drawn route (goal not recorded)") at the route's end. It also marks drops (red dashed arrows, high to low), and labels the aim line with the bot's and the target's height. The 3D view sits beside the map (see the layout below). `step-N.json` and each light record also name the stock map an episode was played on and its anchor area (`map_name`, `anchor`, and the region's `area_ids` in `area_maps`); older records lack them and the header says "map unknown". The header shows "MAP, region around area N", the episode picker lists the map of each episode, and a map filter narrows it. The 3D view opens that map and outlines the region, which it frames at once (the roof cut to the region's height band; a switch hides the ground outside it), and the camera follows the bot once play starts. The Focus region button, here and in the standalone map viewer, frames the region again. The slices come from game geometry, so `replays/` stays local, like the 3D viewer. A legend names every mark of the map, and each legend line and each mark has a tooltip. The inspector shows an empty state until you click a bot (a bot shows a pointer and a ring on hover) or pick it in the list. Click a bot, or pick it in the list, to open the inspector: the fields the stage declares at the current frame (grouped by level), and a timeline strip with health, ammo and the events as marks. A mark jumps to the tick of its event. Every exam row, checkpoint card and regression alert links to `player.html?a=STEP`. The static site embeds the data in the page as JSON, so it needs no fetch. The live player page embeds no replay (see the live server below). A file is read only when its real path is inside `replays/` of the run folder, and a checkpoint whose replay file is outside it is neither shown nor linked. The script writes run-folder text with `textContent` only.

The page is one screen, and on a window wider than 1000 px it does not scroll. The style sheet makes it a column:

- **The strip** at the top has the checkpoint, compare, episode and map pickers. In the middle it says how the match stands. At the right it has the view switch (2D, 3D or both, which is the default) and the button that hides the side panel.
- **The views** take all the room that is left. The 2D map and the 3D viewer lie side by side. The 2D canvas takes the pixels of its box and draws again when the box changes its size. A checkpoint that loads shows a note on the views.
- **The side panel** has three tabs. "Match & Roster" has the players, the task and the result. "Events" has the event log (see below). "Inspector" has the fields of the picked bot.
- **The dock** at the bottom has the timeline and one row of controls: play, step, speed, the camera buttons, Layers, Legend and the list of keys (`?`). Layers has the paths and the Walls choice. The menus open over the views. Escape closes them.
- **The list of keys** is a window with a group for each kind of key. `?` opens it, also while the 3D view has the focus. `?`, Escape or a click beside it closes it, and the focus goes back to where it was.

The texts of the player, the 3D map, the overview of runs and the pages of a core run are in `mapgen.report.copy`. The page holds the texts of each browser script as one JSON block, and `ui.js` reads it. `{name}` in a text is a placeholder. The keys are in the same file, in `SHORTCUTS`. The window, the player and the 3D map all use that list. The pages of a curriculum run and of a sweep still have their texts in `site.py` and `sweep_site.py`. The texts of `site.js` (tooltips of charts, theme button) are in the script.

The event log shows a kill and its death as one row, such as `A0 killed D1`. The damage that the killer did in the same tick is part of that row. If one of the two events names the other player, they are joined. Else both stay, as `A2 killed a player` and `D1 died, killer unknown`. A kill of a team mate has a pink `TK` badge. A suicide has none. The filters are All, Combat, Objectives, Selected (the picked player), Model team and TK only. The boxes below them switch damage, shots, reloads and weapon switches on or off. Shots start switched off. The shots of one player without a pause of more than two frames are one row, such as `A3 fired ×25`.

A replay names no weapon for a kill, so the log gives none. `mapgen.sim.core_replays` writes a team kill as a `kill` event with a killer and a victim of one team. If the kill counts of the tick allow more than one answer, the name stays out. A team kill with neither player known has no `kill` event. "TK only" says how many deaths name no killer. A core replay written before this change has a team kill only as such a death.

The address holds what is on show: `player.html?a=STEP&b=STEP&episode=K&tick=T&bot=B`. `tick` is a frame of the replay. `bot` is the player's place in the list of the replay, from 0. With `side=b`, it is a player of the second checkpoint. All parts can be left out. While the match is paused, the page keeps the address up to date. A tick past the end opens the last frame. An unknown player picks nobody. A checkpoint or episode that is not there opens the first one at its start, with a note.

The marks below the timeline are the kills, deaths and captures of the log. A kill is a triangle in the killer's team colour above a cross in the other one's. A team kill has a pink frame. Each mark has its share of the frames as `--at`, and the style sheet places it. The box of the marks ends where the middle of the slider's thumb ends, so a mark lies at its frame at every width. A click on a mark jumps to it.

In a replay with every player, a picked player has a card on the views. The card shows its team, health, ammunition, stance, lean, speed and weapon. Point at the weapon, or give it the focus, to see its stats. The buttons follow the player, show its view, show the paths, show the spread cone and open the inspector. The cross clears the pick. The card keeps its height when the values change.

In such a replay, no name covers another one. A name that has to move gets a line to its player. In 3D, a name tag also gives the stance (S, C or P) and the lean (L or R). A yellow name means that the player reloads or has no round. The picked player has a larger tag and a ring. In 2D, a white wedge shows the side a player leans to. In 3D, the body, the shoulders and the weapon tilt.

The active objective is a clear yellow column in 3D. A fuller column in it rises with the capture. Its tag gives the share, such as `A · 42%`. A taken objective has a tick, `A ✓`.

"1P Eye" adds an overlay with a cross at the aim, the circle of the spread and the player's state. "Behind aim" turns the camera of "Follow 3P" with the player's aim. A drag with the mouse switches it off. The key `O` goes to the active objective, `M` picks the next living player of the model, and `R` resets the 3D view.

Below 1000 px the parts lie below each other and the page scrolls. The dock then stays at the bottom of the window. The 3D viewer has a one-row toolbar with its own Layers menu. The keys work like a video player's, also when the timeline or the 3D frame has the focus. Dragging on the timeline seeks. In 3D the camera follows the bot from behind and above (orbit and zoom still work); "Bot's eye" shows the bot's view; "Focus bot" and "Focus target" move the camera (`window.followBot(true)` does the same as follow). The bot and the target are large, blue and red like the 2D map, with a halo that shows through walls; the scripted path is drawn in grey and the roof is cut away above the bot.

An episode without `.full.json` is built on demand by the live server: the player asks `/api/resim?step=N&episode=K`, which calls `mapgen.sim.resim.resimulate` and caches the result in the run folder. The static site plays the recorded light replay (positions and actions) with no re-simulation. It has no re-simulate button: where an episode has no `.full.json`, the inspector says that the static site cannot build it and that `--serve` can, and the timeline stays hidden. The `episode-STEP-K.html` pages only redirect to the player.

The exam replay `replays/step-N.json` also records the trainer's `stage`, and the walkable ground of its rounds: `area_maps` (area centres and the links between them) and `episode_map` (the map of each episode). The player draws the ground as light tiles, shaded by height, on a dark background where there is no area. A movement stage has no target, so its episodes show the goal and the time, with no hits.

## Screenshots and browser tests

The dev shell has no browser. The flake offers one as a package, nixpkgs' `chromium` pinned by `flake.lock`, so the CI image does not carry it. The first use downloads it.

```
make dashboard-shots                 # a demo run, into /tmp/dashboard-shots
make dashboard-shots RUN=path/to/run OUT=/tmp/my-shots
make dashboard-shots RUN=sweep       # a demo sweep; RUN=path/to/sweep-folder takes a real one
```

The command builds the site, opens each page with JavaScript running, and writes `OUT/{index,stage,checkpoints,player}-{1920,1440}.png`: full-page PNGs at 1920×1080 and 1440×900. Without `RUN`, it builds a demo run from the synthetic fixture plus 300 exam replays. Open the PNGs with your image reader. Before you mark a dashboard PR ready, look at all eight and check that the page you changed looks right, including the map on the player page. For a sweep folder it writes `OUT/sweep-{overview,trials,charts,compare,run}-{1920,1440}.png` instead (`run` is one trial's own overview). Keep `OUT` outside the repository: screenshots are build output and never go into git.

Tests that need a browser carry the `browser` marker and use `Browser` from `mapgen.report.headless_browser`: it opens a page, runs its script, clicks an element and reads the DOM (`tests/report/test_dashboard_in_browser.py` is the example). They skip with a message when there is no browser, and CI has none. To run them:

```
MAPGEN_BROWSER="$(scripts/dashboard-browser.sh)" ./scripts/agents/pytest-capped.sh -m browser
```

## The live server

`mapgen sim dashboard RUN_DIR --serve [--port 8000] [--host ADDRESS] [--allow-host HOST] [--allow-all-hosts]` serves the same pages from a local server (`mapgen.report.live`) instead of writing files. See `docs/dev/sim-trainer.md` for the commands. The server builds all pages once at start. A background thread checks the folder every second and builds the pages again only when it changed. A request only reads the latest build, so it stays fast on a folder with thousands of replay files. `live.js` polls `/api/progress` every 3 seconds. When the folder changed (the `revision` in that answer), it swaps the page body in place. The checkpoints page keeps its ticked checkpoints, and the metrics page draws itself from `/api/metrics` with the chart code of `site.js`. Each chart shows its minimum and maximum, its plateaus as shaded bands and a table of its values. Only the live server adds the progress panel, the stage facts and `live.js`. The next good poll removes the failure note.

Pages ask for their scripts and style sheet as `name?v=VERSION` (`mapgen.report.assets`). The version is a hash of those files and of the page code. It also goes into the `asset_version` field of `/api/progress`. A new version makes the server build the pages and the 3D viewer again. An open page then shows a note with a Reload button.

One command serves every run:

```sh
mapgen sim dashboard ~/cal --serve --maps EXPORT_DIR
```

The folder holds one folder for each run, and each run holds its levels (`l0/`, `l1/`, `l2/`). The parent of one training, with the level folders directly in it, works the same way. The code is `mapgen.report.runs`.

- The first page compares the runs, the highest name first. Each run has one column for each level, and `L0`, `L1` and `L2` are always there. The three first runs are open and the others are folded. A score is never compared across levels.
- A level without readable exams reads "not checked". So does a level without a collision audit, in the collision row.
- A bar below the header switches the run and the level. It keeps the page. A level that lacks the page shows its overview.
- A new run or level appears at the next request, without a restart. A folder that vanished is no longer listed. A request reaches a run only by its listed name.
- One set of map data serves every run.
- The eight levels opened last are kept built. The server reads a level's column again after a file or the heartbeat of that level changes.
- A folder that holds a sweep is served by the sweep dashboard. So does a folder that holds old runs and core runs, none of them with levels.

A folder with levels also shows the results in its own `exams.json`. The first page polls `/api/levels`. After a change of the list or a result, it draws itself again.

The live player asks `/api/replays/index.json` for the checkpoints and their episodes. After you choose a checkpoint, it asks `/api/replays/step-N.json` for it. The server keeps what it read of each replay file. It reads a file again after that file changes. A new line in `metrics.jsonl` parses no replay. An open player asks for the list every 3 seconds. A new checkpoint appears in the pickers. The player loads a shown checkpoint again after the trainer writes it again.

After a change, a view draws again. Without a change, it draws nothing. The 2D view draws the ground once, on a canvas of its own, and copies it for each frame. The 3D view draws after an input, a message from the player, a new map or a new window size.

`stages.json` may hold these optional fields for each stage. A page says "not recorded" when one is missing: `plateaued` (true or false), `plateau_from` and `plateau_to` (steps, drawn as a band on the metric curves) `best_checkpoint` (a step), `plateau_flat` and `plateau_window` (the stage page says "passed: training until it plateaus (k of N checkpoints flat)" for a passed stage that has not plateaued; it says no count when `plateau_flat` is missing) and `rule_results` (the stage page shows these verdicts and does not decide them again; a run without them shows the page's own reading of the rule). On a stage page's replay list and on the checkpoints page, the `best_checkpoint` row gets a badge ("best so far" while the stage trains, "handed on" or "failed at best" once it has finished), a border, a tooltip with the main metric against the first exam, and a jump link at the top of the replays section. The live server rebuilds the pages when `stages.json` changes, so the badge moves without a reload. Together with `state`, they give "passed", "plateaued" and "best checkpoint" for each stage.

The server answers GET and HEAD only, and refuses a `Host` header it does not know (see below). It serves a file only from `replays/` and `checkpoints/`, after it resolves the path (so `..` and links that leave the run folder give 404). A `metrics.jsonl` last line that is not yet whole is skipped. Any other malformed line gives a 503 that names the line.

### Reach the server from another machine

By default the server listens on 127.0.0.1 and answers only a `Host` header of `127.0.0.1` or `localhost`. Two separate things decide whether another machine gets a page.

| Flag | What it changes |
| --- | --- |
| `--host ADDRESS` | The address the server listens on. That address is also accepted in the `Host` header. |
| `--allow-host HOST` | One more name or address accepted in the `Host` header. Repeat it for more. |
| `--allow-all-hosts` | Every `Host` header is accepted. |

`--allow-host` and `--allow-all-hosts` do not change where the server listens. A browser on the LAN cannot connect to 127.0.0.1, so it needs both flags:

```sh
mapgen sim dashboard RUN_DIR --serve --host 0.0.0.0 --allow-host gpu-box --allow-host 192.168.1.20
```

Is there a reverse proxy or a forwarder on the same machine that passes requests to 127.0.0.1 and keeps the name? Then `--allow-host` alone is enough. Is the server in WSL and the browser in Windows? Then try `http://localhost:8000/` first: WSL normally forwards it to the loopback address, and it needs no flag. If that fails, use `--host` with the WSL address.

A name matches only as a whole, in any case and with any port. Give it without a port. An IPv6 address works with or without brackets.

The server has no login. With `--host` on a network address, everyone who can reach it can read the run folder's pages, replays and checkpoints. The `Host` check does not stop that, because a program other than a browser can send any name.

The check protects your browser against DNS rebinding: a web page that points its own domain name at the server and then reads it. `--allow-all-hosts` gives that protection up. Then any web page you have open can read the dashboard, also one that listens on 127.0.0.1 only. Prefer `--allow-host`.

## The sweep dashboard

A sweep is the level above a run: sweep, then trial, then that trial's run pages, unchanged. `mapgen sim dashboard SWEEP_DIR --site --out SITE_DIR` (or `--serve`) works on a sweep folder, one that holds a `status.json` of schema `sweep_status` (`docs/dev/sim-sweep.md`). The code is `mapgen.report.sweep_site`, with the charts in `sweep_charts`. The same command on a folder that holds sweeps and run folders writes a top page that lists them, one site for each, and every run page gets an "All runs" link.

Pages, all drawn from `status.json` and the seed run folders:

| Page | Content |
| --- | --- |
| `index.html` | Trials done, running, pruned and failed; the chosen trial with its seed spread, why it was chosen, and for each size setting the larger value against the smaller one (score, noise band, and whether the larger won or tied); elapsed time and an estimate of the time left; the GPU state; the best score over trials. |
| `trials.html` | Every trial: its settings, score, mean ± spread over its seeds, status, why it was pruned, and links to the run pages of each seed. Click a column name to sort. Tick trials to compare. |
| `charts.html` | Parameter importance (Optuna PED-ANOVA, stored in `status.json`) and the score against each setting. |
| `compare.html` | Pick two or more trials (`?t=1,3,6` or the ticks of the trials page): the exam numbers on the hold-out maps (mean over seeds) and the learning curves side by side. |
| `trial-NNNN/seed-S/` | The ordinary run site of that seed folder, with a breadcrumb back to the sweep overview. |

The y-axis gutter of every chart grows with its widest tick label, charts fill their card, and the trials table keeps each cell on one line and scrolls sideways with the trial, status and score columns pinned. A finished sweep (every planned trial ended, none running) shows "finished" and its end time (the modification time of `status.json`) in place of the time left.

At most one alert shows: the search is not improving, when the last 6 finished trials each fail to beat the best earlier trial by more than that trial's seed spread. A trial appears once, by its number, so a stopped and resumed sweep shows no duplicate. A `run` path in `status.json` that leaves the sweep folder is not followed.

`--serve` on a sweep folder (`SweepServer`) builds the site into a temporary folder and builds it again when `status.json` or a run's `exams.json` or `metrics.jsonl` changes; `sweep.js` reloads the page when the revision from `/api/revision` changes. Only the served site polls: the server sets `LIVE` in its copy of `sweep.js`, so a static site never asks for the revision. It keeps the same host rules as the run server. The trial run pages of a served sweep are the static ones: replay videos are linked only in a site written with `--site`. Without `sweep.js` (no JavaScript) the pages still show: the table and the comparison list every trial.

Tests: `tests/report/test_sweep_site.py` and, with a browser, `tests/report/test_sweep_in_browser.py`. They build a sweep folder from `tests/report/sweep_fixture.py` (made-up trials; each seed is a copy of the synthetic run).

## The 3D map viewer

`mapgen sim map3d EXPORT_DIR --out VIEWER_DIR` writes a page that draws the space the simulator plays, in 3D, with three.js. `EXPORT_DIR` is a folder that `mapgen sim export-regions` wrote. Open `VIEWER_DIR/map3d.html` as a plain file; it needs no server and no network.

The page shows the collision mesh (the rays hit this mesh), the areas as quads coloured by height, and the connections by kind (walk, stairs, drop, jump, ladder), each with a switch. The export marks the faces that come from static props, and the page has a `props` switch that hides them (the ray check in the browser still hits them). Exports made before the marks existed show no prop faces. The map picker lists every exported map. The page loads only the data file of the map that is picked (it adds a script tag when you pick the map), so a folder of many maps opens fast. Each map is drawn in a few calls: one for the world, one for the props, one for the areas, one for each connection kind and three for each region. `window.map3d.drawCalls()` gives the count of the last frame.

- Drag to orbit, right drag or Shift+drag to pan, the wheel to zoom, W A S D Q E to fly.
- Click an area: it turns yellow, every area it sees turns green and the rest go dark. Sight is the ray matrix of the map, or the nav matrix when the map has no ray matrix. The line under the view says how many areas it sees.
- Alt+click a second area: a line is drawn, green when a ray cast against the mesh in the browser reaches, red when it does not. The viewer casts the same rays as the matrix builder: from the centre of each area and the points halfway to its corners, at the area's eye height, and the pair counts as seen when any of the 25 rays is clear and the areas are within the sight range (`max_range` of the export). The line drawn is the first clear ray, else the centre-to-centre one. The line under the view also gives what the matrix says and warns when the two disagree.

- Add `--region [LEVEL:]MAP@ANCHOR` (repeat it for more) to outline an episode's region. `MAP@ANCHOR` is the name an episode gives its region; `LEVEL` is 0 or 1 and is 0 when left out. The viewer cuts the region around the anchor area with the sampler's default radius and size, outlines its areas (magenta for level 0, cyan for level 1) and marks the anchor with a pole and a diamond. The "regions" switch hides them.

For the browser the mesh is reduced (`mapgen.report.map3d.reduce_marked_mesh`): vertices closer than 0.5 units merge, degenerate and repeated faces go, and past 400,000 faces only the largest stay. The ray matrix still comes from the exact mesh.

Most areas are inside buildings, so roofs hide them. Three controls help:

- **Height cut** (on by default): geometry above the slider height is hidden. The slider starts at the top of the map. When you pick an area, the cut moves to 72 units above that area's centre, so you look into the room. Move the slider to cut higher or lower. Only the mesh is cut; the area overlay, the rays and the bots stay.
- **Areas on top**: draws the area overlay and the sight ray without a depth test, so they show through the mesh.
- **Picking an area** moves the camera target to that area.

The data files under `map3d-data/` come from game content. Write the viewer to a local folder, never to git or a published page. The copy of three.js (`three.min.js`, MIT licence) is kept as it was published.

The dashboard opens the viewer too. Add `--maps EXPORT_DIR` to `mapgen sim dashboard RUN_DIR --site --out SITE_DIR` or to `--serve`, and the nav gets a `3D map` link; the viewer has a link back. With `--site` the viewer files are written into `SITE_DIR`, so keep that folder on this machine. With `--serve` the data of a map is made when the page first opens it, which takes some seconds. The server keeps it in `mapgen/map3d` in your cache folder, or in the folder of `--map-cache DIR`. A changed map or changed code makes it anew. The kept files hold data derived from game content. Without `--maps`, neither the site nor the server has the viewer. `--maps` does not work for a sweep folder.
### The 3D replay

The player page has a "3D" button. A page without maps has neither `--maps` nor `viewer=`. It shows the 2D view only and turns the 3D buttons off. It asks for no viewer file. A map file that fails to load shows a Retry button. It opens the 3D viewer in a frame beside the 2D map and plays the same episode there, one tick for one frame of the 2D player. Give the viewer's address with `player.html?viewer=ADDRESS` (a relative path or a `file:` address; the default is `map3d.html`, next to the player page, where the dashboard site and the live server put the viewer; a site or server made with `--maps` needs no `viewer=`) and, when the viewer has several maps, `&map=NAME`. The viewer holds game content, so the player does not copy it: you write the viewer to a local folder and point the player at it.

The player sends the episode to the frame once, and the frame number on each draw. The viewer draws each bot's body from the floor to its eye (`eye_heights` of the player data: stand 64, crouch 44, prone 16 units; the stance comes from the `stance` field of a re-simulated episode, else standing), its view direction (the `aim` field, else towards the other bot), the sight line from the bot to the target (green when a ray cast against the mesh in the browser reaches, red when it does not), a tracer on a tick that the bot fires, and a ring on the target on a hit. The bot picked in the inspector has a ring on the floor. The viewer posts what it shows back to the player (`window.view3dState`: frame, sight, eye points, yaw, turn, shot, hit). The line under the 3D view gives the same in words.
