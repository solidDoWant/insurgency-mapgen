# Level-2 curriculum: the team commander

**Status: approved by the owner on 2026-12-06** (review #1570, /pm 7453179659), with the changes listed under "Decisions from the owner's review" at the end. The source is `docs/design/phase-4.md`: Part 9 (the policy hierarchy), Part 10 items 5 (the curriculum table), 6 (exams), 10 (skill and commander knobs) and 11 (server settings), and items A, B and D. This page adds the details that Part 10 leaves open. It changes no `SPEC.md` principle and no scenario of the acceptance checklist. The cases that the review decided are listed at the end.

The fields that pass between level 2 and level 1 are on [`level-contract.md`](level-contract.md).

**What the code does today.** This page is the design. The code has less of it, and `docs/dev/sim-trainer.md` ("The level-2 stages", "The level-2 exam") describes what is built:

- There are six stages (`level2env.LEVEL2_STAGES`), L2-a to L2-f. In the last one, `level2-kits`, the commander picks the class and also the kit of each bot ([the operator's decision](https://github.com/solidDoWant/insurgency-mapgen/issues/50#issuecomment-7960985928), [section 3.3 of the level contract](level-contract.md)). No run has trained it yet.
- The lower levels are the scripted skills of the environment. No trained checkpoint of level 0 or 1 plugs in under level 2 yet.
- Doors, and glass that stops a walk, are on in every stage, and so are dropped items. Climbs are off.
- L2-d, L2-e and L2-f turn the explosives on.
- The training starts from the initialized network. There is no warm start.
- The exam plays weak, mid and strong commander tiers against low, mid, high and mixed skill, and a sweep of the server settings. It has no sweep of each commander knob. It has rule 1 of the pass rules below; the margins of the other rules are those of `mapgen.sim.level2exam`.

## The owner rule

Tactics are learned, not programmed. Only primitives are programmed: the level-0 controllers, the level-1 skills, the order vocabulary below and the game rules. The commander learns how to combine them. Rewards, scenarios and exams reward outcomes only: objectives, the round result, lives taken and lives kept. Nothing rewards, scores or names a manoeuvre. Scripted behaviour stays only as an opponent for training and exams. This design adds no scripted tactic.

## What level 2 is

The commander is one policy per team. It decides about once a game second (the re-plan interval is a knob, below). It reads the team's state and gives orders to groups of bots. Level 1 turns each bot's order into level-0 intents at about 10 Hz.

- **Both sides.** One model plays both sides. The side (attack or defend) is an input. Attack is the side that the engine checks with puppets. Defend is the side that bots play in live co-op. One model halves the training and lets each side train against the other.
- **Levels below are frozen.** Level 2 trains, and levels 0 and 1 do not change (Part 10 item 5). Level 1 is the frozen level-1 checkpoint that passed its exam (`docs/design/level-1-curriculum.md`, under review). Until that checkpoint exists, level 1 is the scripted skills (`mapgen.sim.skills`, `mapgen.sim.jaxskills`). Level 0 is the frozen level-0 checkpoint that passed its exam, or the scripted motor until then. `config.yaml` of each run names the source of each lower level: `scripted`, or the sha256 of the checkpoint.
- **A new lower level.** When a level-1 or level-0 checkpoint passes its exam later, level 2 is fine-tuned from its last checkpoint on top of it. It is never trained again from scratch. The fine-tune sits the exam of its stage again.

### When a lower level goes stale

Each level-1 checkpoint has a fingerprint file beside it, and the level-1 fingerprint holds the level-0 fingerprint as one of its models. The same rule as in `level-1-curriculum.md` applies one level up. If a layout field of level 1 differs, level 1 needs a new checkpoint. If only model versions differ (level 0 or the level-1 exam rules), run the level-1 exams on the checkpoint first. Keep it if it passes. Otherwise fine-tune it. Level 2 is never trained again from scratch.

## The stages

Each stage starts from the result of the stage before it (see "When a stage ends"). The first stage starts from the initialized network. Each stage turns on only what it teaches (item A). The switches are those of `mapgen.sim.features.Features`. The switches that `Features` does not have yet are marked *new* and listed under "What the simulator lacks".

| Stage | Teaches | `objectives` | `respawns` | `counterattacks` | Explosives and smoke (*new*) | Episode |
|---|---|---|---|---|---|---|
| **L2-a respawns** | Groups and roles in a fight, with no objective | `none` | on, with no effect | off | off | 120 game s from the stage start |
| **L2-b one checkpoint** | Take or hold one capture zone | `capture`, first stage only (*new* stage limit) | on | off | off | one objective clock, cut at 300 game s |
| **L2-c several checkpoints** | Carry the team from one capture to the next | `capture` | on | off | off | up to 3 stages from a sampled start stage, cut at 900 game s |
| **L2-d caches** | Destroy or guard caches, ranged destroy with launchers | `cache` | on | off | on | up to 3 stages, cut at 900 game s |
| **L2-e counterattacks** | Hold a taken objective against a counterattack, then go on | `all` | on | on | on | full round |
| **L2-f class mix** | Choose the class of each bot (item D) and its kit | `all` | on | on | on | full round |

**Respawns.** Level 2 plays the game's rule in every stage: there are no reinforcement waves. When a point is taken and the round goes on, the dead of both teams respawn at the spawns of the next stage. If a counterattack starts, they wait until it ends. Only the counterattack brings back dead defenders earlier, in its waves, and on the last point the dead attackers come back when it starts. A capture also gives each living attacker half of its missing health. A stage with one objective or with none (L2-a and L2-b) therefore brings nobody back.

Every stage has `teammates` on. `doors` is on in every stage with the measured opening times, and intact glass stops a walk but not the sight. `climbs` stays off. Loadout variety (*new*) is off in L2-a to L2-e, where every agent has the one fixed kit. It is on in L2-f only, the stage that teaches the class mix.

- **Maps.** Training uses the stock maps of the calibration's fit set (`mapgen.sim.calibrate.split`, which holds out the pinned four, `regions.CALIBRATION_HELD_OUT_MAPS`: heights, revolt, siege and verticality). `buhriz_coop` stays out, as in calibration (`LEFT_OUT_MAPS`). The exams use the calibration's 4 held-out maps, so no level-2 episode ever plays a map that calibration held out. A stage marked `unreachable` in the simulator map is never sampled as a start stage. A map with no stage of a stage's kind is skipped for that stage. Generated maps and the Workshop corpus join later, as Part 10 says.
- **Episode starts.** Half of the episodes start at the start of a sampled stage. The other half start in the middle of a round, from a state saved from scripted rounds at a sampled time (Part 10 item 5, "episodes that start in the middle of a round"). The saved states come from the training maps only.
- **Episode cuts.** The cut in the table is a training time limit, not a game rule. The game's clock still runs as the sampled settings say. At a cut, training treats the episode as unfinished and uses the value estimate of the last state. An episode ends early when the round ends: an objective falls in L2-b, elimination of the attackers (`phase-4.md` Part 2), or the clock.
- **Team sizes.** A round has 6 attackers and 5 to 25 defenders, a count that each round draws for itself and keeps. The owner's server runs 25, so half of the rounds draw 25 (`level2_most_defenders_share`) and the others evenly 5 to 24. The exams play every cell with 15 defenders, what the engine sets against six players, and again with 25 (`level2_exam_defenders`); a stage passes only when both pass. A team has at most `max_team_bots` bots (25).
- **Opponents.** In each episode the other side is one of these, with the stated share:
  - 50%: the current model, on the other side (self-play).
  - 20%: a past checkpoint from the hall of fame (as `mapgen.sim.evolve` does with `HALL_SHARE`). A checkpoint joins the hall of fame every 50 updates.
  - 30%: a fixed benchmark. For the attackers' opponent: the scripted defenders or the stock-defender policy at its fitted values, half each. The stock bots' settings are drawn for each round between the game's default and our servers' value. For the defenders' opponent: the scripted attack commander.

  The benchmarks of the exam are in the training mix, but never on the exam's maps.
- **Knobs and settings.** Every episode samples the skill knobs per agent, the team skill composition (item 10), the commander knobs of each side and the server settings (item 11). All of them are model inputs.
- **Flagged rounds.** A round that a sanity flag marks (`mapgen.sim.sanity`) is left out of training, as `phase-4.md` Part 2 says.

## The action space: composable orders

The commander gives orders to groups. It never picks a named tactic (item 10). One decision holds these parts. Each part is one head of the model, decided in this order:

1. **Keep or change.** Keep every current order, or give new ones. Most decisions keep. A kept decision costs nothing more.
2. **Groups.** Put each living bot into one of up to *N* groups. *N* is at most the `max_groups` knob, and never more than 8. A bot that respawns keeps its group.
3. **Per group:**
   - **Goal area *X*.** One area from a candidate list (below).
   - **Route *R*.** One of the stage's approaches (Phase 1 `approaches`), up to the `routes_considered` knob, or the shortest walk.
   - **Goal kind and urgency.** One of move, take, hold or leave, and an urgency of 0, 0.5 or 1. Push or hold is this choice.
   - **Watch (optional).** None, a group, or an area of the candidate list. There is no default.
   - **Start time *T*.** Now, or after 5, 10, 20 or 40 game seconds.
   - **Sync with group *G*** (optional, only when the `sync` knob allows it). The group leaves so that it arrives at its area when group *G* arrives at its own. The arrival times come from the walk table of the simulator map. The `coordination_jitter` knob adds a random offset to each synced start.
4. **Utility (optional).** One group uses smoke or an explosive at a candidate area. This head is masked off when the stage's explosives switch is off, or when no member of the group carries one. With the contract on, the mask reads the last delivered `kit` report of each member.
5. **Class mix (L2-f only).** At each respawn, the class of each bot that respawns, within the game's class and squad slot limits. The change applies at the respawn, as in the game (item D). This head is masked off in every other stage, and when loadout variety is off.

**Candidate areas.** The goal area is picked from a list of places of the stage: the areas of the active objective, the hold positions within `hold_radius` of it (at most 320 places in total; the stock maps have up to 229 at a stage, 74 at the median one), the place for a new kit, the place away from a charge at the cache, and the area that the bot stands in. The list holds every area that a scripted commander orders. The model points at one entry, and scores each from its features. The list is a primitive: it names places, not plans. The utility area and the watched area are areas of the active objective.

Not built: the waypoints of the routes, the last known positions of enemies, and the spawn areas as candidates.

**What level 2 tells level 1.** Level 2 gives each bot an order with these fields: a goal kind (none, move, take, hold or leave), a goal area, an urgency (0, 0.5 or 1), a route and an optional watch. The field tables are in [`level-contract.md`](level-contract.md). No order names a room-clearing tactic, and no watch default exists. Level 1 reports a goal status and sighting events back to level 2 (see the contract page).

**Masks.** The knobs limit what the commander can say. A commander with `max_groups` 1 and no `sync` cannot split the team, so it cannot flank. "Fewer tactics" at a low tier follows from these limits, as item 10 says.

## What a policy may observe

Standing owner rule: a level-1 or level-2 policy sees only what its bots know, or knew. It never sees ground truth. Every observation field names one source:

- the bot's own state (health, ammo, weapon, stance, position);
- its current perception, through the same sight, hearing and noise model as level 0;
- its memory of earlier perception: last-seen position and time, last heard, aged, with noise that grows with time;
- team information a player really gets (callouts, markers, the objective on the HUD, the scoreboard). Each one is a modelled channel with its own delay and noise, never a teammate's raw state;
- map knowledge a player has before the round: the layout, objectives, spawns and server settings.

Not allowed: an enemy's position, health, ammo, armour or intent that the bot did not perceive; the exact state of an unseen teammate; the simulator's internal fields; future events.

A player never sees an enemy's health or ammo, so no observation carries them, not even as a noisy estimate. The policy gets the observable events instead and infers for itself: hits it landed on that enemy (when, if noticed), that enemy's shots it saw or heard, a reload it saw start, and deaths it saw.

These events are detected with a probability, not always. A hit the bot landed is noticed with a chance that falls with distance and partial cover; the curve comes from what the game shows (hit sound, blood puff, flinch), which is to be measured first. The event gives no body part. Revisit that only if a clear cue exists, such as the distinct effect of a head shot. A death counts only for an enemy the bot saw go down, detected like a hit; there is no kill feed unless the game mode shows one. A seen reload is detected with a probability by distance, like a hit. There is no per-enemy respawn event. Team-level reinforcement or wave information appears only if the HUD shows it, as a modelled team channel.

The sources are in code, in `mapgen.sim.observation_sources`. `tests/sim/test_observation_sources.py` fails when an observation field has no source, and a leak test changes world state that the bot cannot see and checks that the observation does not change. The fields that still read ground truth are listed there as `UNMODELLED`. That list may only shrink. Each observation is built by an `observe` function that takes only a knowledge structure: the bot's own state, its perception, its memory, its team channels and its map knowledge, each a separate part. The environment fills that structure. It is the one place that reads the world for an observation, so a builder that reads the world directly does not type-check. `tests/sim/test_observation_knowledge.py` makes sure that each field comes from the part that matches its declared source.

## The observation

The commander sees only what its bots report (item 10, information knobs). One decision reads:

- **Its own bots,** one token each: position, nav area, health, alive or dead, the time to respawn, the current group and order, the skill knobs of the bot (the level-0 knobs and the level-1 inputs), the kit block of its gun (only the columns the simulator plays; `Level2Config.kit_stats`), the ammo estimate and the number of magazines (the bot's own estimate, never the true count).
- **Known enemies,** one token each: the last reported position and the time since that report. A report arrives after the `report_delay` knob, and is lost with the chance `report_drop`. The network reads the place, the offset from the reporting bot and the age (`level2policy.ENEMY_TOKEN`).
- **The objective:** the active stage, its kind, the capture progress, whether a counterattack runs, the time left on the clock, and the stages left.
- **Counts:** own bots alive, and the number of enemies reported in the last 10 seconds. The true enemy count is not an input, because a player does not see it.
- **The candidate areas,** one token each: position relative to the objective, walk time from each group's center, light level, and whether the area sees the objective.
- **The routes,** one token each: the length and the walk time.
- **Kits** (behind `Level2Config.kit_stats`, off by default): the kit block of each of the commander's own bots, added to its token. Each bot plays a gun of its own (attackers by slot, defenders by their share of kills) with that gun's cycle, magazine and reloads, and its rounds hit by hit group. The block holds only the columns the simulator plays (the cycle, magazine, spare magazines, both reloads, the chambered round and the drop-partial flag; a round-by-round gun's spares stay 0), and every other column is 0. The level-2 fingerprint records the token width and the played columns, so an older checkpoint reads `retrain`.
- **Recent fire,** one token for each of the 16 loudest nav areas (`Level2Config.recent_fire`, on by default): the place of the area and how much fire, bullet passes and footsteps the team's own bots perceived there (`mapgen.sim.soundreport`). Fire counts at the area where it was heard (the noisy bearing and distance), seen (the impact point) or seen to hit a teammate (the teammate's area), and fades out over 5 game seconds. Shots of teammates count too, because a player hears them. Fire that none of the bots perceived is not in it. The bots call it out like their other reports, so it arrives after `report_delay`, and the call of an area is lost with the chance `report_drop`. The simulator has no bullet passes and footsteps here yet, so these two amounts are 0. Nothing here is a rule or a reward about avoiding fire. The level-2 fingerprint records the slots and the kinds, so an older checkpoint reads `retrain`.
- **The rolling event history,** one token per event, the newest `history_window` events: sightings, contacts (shots given or taken), own losses, enemy losses, objective events (capture started, objective taken, cache destroyed, counterattack started) and the team's own orders. Each token holds the event type, the time since it, its position and its group. With the `adapts` knob off, the history keeps only the events of the current stage.
- **Inputs that are not state:** the side, the commander knobs, the server settings (item 11) and the team skill composition.

**Model.** An attention model (a transformer encoder) over all tokens, with the heads above. It has at most 5 million parameters (Part 10 item 2). At 1 Hz it is a small part of the inference budget. `mapgen sim infer-bench` measures it with the levels below.

## Commander knobs

Each knob is sampled per episode and per side from its training range. Each knob is an input. Changing one inside the range needs no retraining (decision 73). For the exams, the weak and strong tiers pin each knob at the stated end.

| Knob | Training range | Weak tier | Strong tier |
|---|---|---|---|
| `replan_interval` (game s) | 1 to 30, log-uniform | 30 | 1 |
| `decision_latency` (game s, orders arrive late) | 0 to 3 | 3 | 0 |
| `report_delay` (game s) | 0 to 5 | 5 | 0 |
| `report_drop` (chance) | 0 to 0.5 | 0.5 | 0 |
| `history_window` (events) | 16 to 256 | 16 | 256 |
| `adapts` (keep history across stages) | on or off | off | on |
| `temperature` (sampling) | 0.5 to 2.0 | 2.0 | 0.5 |
| `coordination_jitter` (game s, standard deviation) | 0 to 10 | 10 | 0 |
| `max_groups` | 1 to 8 | 1 | 8 |
| `sync` | on or off | off | on |
| `routes_considered` | 1 to 4 | 1 | 4 |

The mid tier pins each numeric knob at the middle of its range, `adapts` and `sync` on.

## Start of the training

There is no warm start by behaviour cloning. The first stage starts from the initialized network. The scripted commanders (`mapgen.sim.commander`) are benchmarks of the exams and the opponents of some training rounds, not teachers.

## Rewards

Rewards are outcomes only. The two sides are zero-sum: each term that one side gets, the other side gets with the opposite sign.

| Outcome | Attackers | Stages |
|---|---|---|
| An objective taken (captured or destroyed) | +1 | L2-b to L2-e |
| An objective kept through its counterattack | +1 | L2-e |
| Round won | +3 | L2-b to L2-e |
| An enemy life taken | +0.05 | all |
| An own life lost, from any cause | −0.05 | all |

In L2-a there is no objective, so the life terms are the whole reward. A friendly kill is an own life lost and nothing more: friendly fire is normal play (`phase-4.md`, Friendly fire). No term rewards an order, a route, a formation or a time spent anywhere. The discount is 0.995 per game second, so an outcome that comes sooner is worth more. Training uses PPO in JAX on the GPU, as Part 10 item 2 says.

**Team spirit.** A single commander already gets the team's reward. So the ramp of OpenAI Five applies to the credit of each group. Each group's heads learn from a blend: τ times the team reward plus (1 − τ) times the reward of the group's own members (their lives taken and lost, and an objective that one of them takes). τ starts at 0.2 at the start of L2-a, rises in a straight line to 1.0 at the end of L2-b, and stays at 1.0 after that.

## The exams

Each stage has one exam. It runs with the stage's switches (item A) on the 4 held-out maps only, with fixed seeds, so the same checkpoint gives the same bytes. Each cell of the exam plays 200 rounds per map. A comparison uses the mean over the rounds and a bootstrap interval (2,000 resamples, fixed seed, 95%). "At least as good" means the difference is not below zero by more than the interval allows.

**The measure.** The attack measure is the objectives per round (`phase-4.md` Part 6, ranking metrics). In L2-a, which has no objective, it is the lives ratio: enemy lives taken divided by own lives lost. The defend measure is the objectives that the attackers take per round, where lower is better.

**The benchmarks.**

- Attack: the checkpoint and the scripted attack commander each play against the scripted defenders and against the stock-defender policy with our servers' settings. A second result, with the game's default settings, stands beside it and is not a pass rule.
- Defend: the checkpoint and the scripted defend commander each play against the scripted attack commander.

Both benchmarks and the checkpoint use the same frozen levels 0 and 1.

**Pass rules.** A stage passes when all of these hold:

1. **Learning.** At the mid tier and mid skill, the attack measure is at least 1.10 times the scripted attack commander's against each defender benchmark, and the lower end of the interval of the difference is above 0. The defend measure is at most 0.90 times the scripted defend commander's, with the interval of the difference below 0.
2. **Skill settings.** At low, mid, high and mixed skill (decision 73), the measure is monotone: mid at least as good as low, and high at least as good as mid.
3. **Commander knobs.** For each knob, the measure at its weak, mid and strong values (the others at mid) is monotone in the same sense.
4. **Tiers crossed with skill.** Weak commander with strong bots, strong commander with weak bots, both weak and both strong all play. Both strong is at least as good as each mixed pair, and each mixed pair is at least as good as both weak.
5. **Server settings sweeps** (decision 74). Each numeric setting of item 11 plays at its low end, centre and high end, and each switch plays on and off, with the others at the centre. In every cell, the checkpoint is at least as good as the scripted commander of its side in the same cell. Only the settings that the simulator models are swept. Fire support, revive and heal, and the supply rules join the sweeps when the simulator models them, and the exams then run again.
6. **No broken rounds.** No exam run is `suspect` (`mapgen.sim.sanity`: no flag above 2% of the rounds).
7. **Inference budget.** `mapgen sim infer-bench` on the checkpoint, 16 bots, 2 CPU threads, with levels 0 and 1 as the run uses them: p99 under 2 ms per tick.

**Reported, not pass rules.** Elo against the hall of fame is computed and shown: Part 10 item 6 gates level 2 on objective success. Tactic style is shown on the dashboard as information. With `max_groups` 1 and `sync` off, the tactic classifier (item 10) is expected to tag no flank and no split pattern. The exam reports the share of rounds where it does, once the classifier exists.

## When a stage ends

The pass rules are a minimum, not the stop (the owner's stage-completion rule, the same for every level):

- A stage keeps training until its hold-out exam plateaus. A plateau is no improvement beyond a noise band over the last K checkpoints. The band is the exam's own run-to-run spread. K is 4 unless the stage declares another value.
- A stage advances when it has passed and plateaued, or when it reaches its step cap. A capped stage records "capped, not plateaued". A stage that plateaus without passing does not advance.
- The result of a stage is its best hold-out checkpoint, not its last one. The next stage starts from that checkpoint.
- The run folder records for each stage: passed or not, plateaued or not, the plateau window (its first and last checkpoint), whether the step cap was reached, and the best checkpoint. The mechanism is the shared curriculum definition of the level-0 work (#1595), and level 2 declares its stages in it.


## Fields each stage declares for the dashboard

Each stage writes these fields. The dashboard page (`docs/dev/sim-dashboard.md`) reads them.

**`metrics.jsonl`, one line per update:** `step`, `stage`, `rounds_per_minute`, `workers`, `episode_return` (per side), `objectives_per_round`, `win_rate`, `lives_ratio`, `team_spirit` (τ), `entropy`, `approx_kl`, `value_loss`, `groups_mean` (groups in use per decision), `sync_share` (orders with a sync), `utility_share` (orders with smoke or an explosive), `change_share` (decisions that changed an order), `flagged_share` (rounds left out by the sanity flags), and one `tactic_<label>` share per classifier label, `tactic_novel` included, once the classifier exists.

**`exams/<checkpoint>.json`:** `checkpoint`, `stage`, `summary` (the progress card line), `scores` and `elo`. `scores` holds the measure of every cell, named `<side>.<benchmark>.<tier>.<skill>` and `sweep.<setting>.<value>`, and one `pass.<rule>` entry per pass rule (1 for pass, 0 for fail). The progress card line is plain words, for example "attack: takes 1.8 objectives per round against the stock defenders, the scripted commander takes 1.4".

**Replays:** for each exam at the mid tier, the best, worst, median and one random round by the measure (decision 76). Each replay draws the commander's orders over the map: each group's goal area, route, urgency and watch, and the time of each order.

## What the simulator lacks

These are the inputs that the stages need and that are not in the simulator or the trainer yet:

- Levels 0 and 1 as trained checkpoints under level 2.
- The tactic classifier of item 10.
- The exam's sweep of each commander knob.

## Decisions from the owner's review

The owner approved this design on 2026-12-06 (#1570). The cases that were open:

1. **Team spirit.** The ramp applies to the credit of each group, as proposed.
2. **Sides.** One model plays both sides, with the side as an input.
3. **The class mix.** It is a sixth stage, L2-f, after the counterattacks.
4. **Team size.** Training uses at most 16 bots per team. Raising it to 25 is #1591.
5. **Doors and climbs.** Off for now. On in the last stage once the simulator models them fully. Since then the door times are measured, and doors are on in every stage.
6. **Postures.** Replaced by the order fields of [`level-contract.md`](level-contract.md): goal kind, urgency and watch.
7. **Tactic style.** Changed from the proposal: style is information on the dashboard, not a pass rule. No stage waits for the tactic classifier.
8. **Settings the simulator does not model.** The sweeps leave them out until the simulator models them.
9. **Hold-out maps.** The 4 held-out maps of calibration, with generated maps joining later.

The owner's stage-completion rule (/pm 7453088536) applies too: see "When a stage ends".
