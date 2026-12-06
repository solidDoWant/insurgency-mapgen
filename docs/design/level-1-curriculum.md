# Level-1 curriculum design: the skills stages

Status: proposal for the owner's review. The owner answered the first part of the review (2026-12-06), and this page follows that answer. The rest of the review is open. Nothing here changes a `SPEC.md` principle or the acceptance checklist.

This page gives the detail of Order of work step 19 of [`phase-4.md`](phase-4.md). Part 10 of that design sets the level-1 stages only as rows of a table (item 5). This page decides the stages, the level-1 policy, the rewards, the warm start, the exams and the fields each stage declares for the dashboard. It also names each field that the simulator does not have yet.

Level 1 is the skills level of the policy hierarchy (Part 9). A level-1 policy runs once for each bot at about 10 Hz. It gets a goal from level 2 and sends level-0 intents and primitives down. A primitive is a named level-0 move: pie a corner, peek, or strafe and shoot (`mapgen.sim.intent`).

## The owner's rule: tactics are learned

Only primitives are programmed. The uses of the skills, and the coordination between bots, are learned. This page follows the rule in four ways:

1. The action space holds primitives and intents only. No action is named after a manoeuvre, for example "take cover" or "clear the room by the left wall".
2. Rewards count outcomes only: damage, deaths, the goal's result and time. No reward term reads a stance, a primitive, a reload, a throw or a position relative to cover.
3. Scenarios set the map, the goals, the opponents and the switches. They never place a bot in a tactical posture.
4. Scripted behaviour is used only as the source of the warm start and as the exam opponent. This design adds no scripted tactic.

The skills of the issue (engage, take cover, reload timing, grenades, suppression response, clear a room, hold an angle) are not separate programs. They are the behaviours that the exams measure. A bot "takes cover" when it learns that a crouch behind a wall costs it less damage. Nothing tells it to.

## What level 1 builds on

| Part | State on `master` | Used for |
|---|---|---|
| Guns, magazines and reloads (`jaxguns.py`, `guns.py`) | merged | Fire, ammo estimate, reloads |
| Explosives: frag, smoke, launcher (`explosive_use.py`, `jaxexplosives.py`) | merged | Grenade use |
| Curriculum switches (`features.py`) | merged | The switches of each stage |
| Level-0 stage, trainer, exam (`level0env.py`, `trainer.py`, `level0exam.py`) | merged | The frozen level 0 and the training loop |
| Scripted level-1 skills (`jaxskills.py`, `team_skills.py`) | merged | Warm start and exam opponent |
| Region sampler over the stock maps' simulator maps | open issue #1583 (level 0) | Training and hold-out regions |
| Level-0 primitives and grenade throws, trained at level 0 | open issue #1584 | The frozen level 0 under level 1 |
| Resupply zones and the cooldown | open issue (resupply and magazine tests) | The respawn stage |
| Class kits and the loadout sampler | open issue, open PR | Kits in the observation |
| Loadouts in the observation and the engagement model | open issue | Kits in the observation, loadout variety |
| The level-1 training environment | open issue | The environment that this design fills in |

### Fields the simulator lacks

Level 1 needs these. Each one is a separate implementation issue. A stage that needs a missing field does not start before the field exists.

| Missing field | Where | Why level 1 needs it | Stages | Issue |
|---|---|---|---|---|
| Health below 100, and damage per hit | the NumPy and JAX cores | Today a hit either kills or does nothing ("the cores keep no health below 100"). The rewards count damage. Without health, damage reduces to kills, and the rewards still work. | all, with kills as the stand-in | #1585 |
| `health` | `TeamObservations` | The array observation has no health. The scripted fall-back on low health is missing for this reason too (`jaxskills.py`). | all | #1585 |
| Suppression level and its effect on sway | the cores, and `suppression` in `TeamObservations` | Suppression response is a skill to learn. The mechanics inventory marks suppression "in before policy training". | all | #1188 |
| Flash grenade | `explosive_use.py`, `jaxexplosives.py` | Room clearing has frags and flashes (item A). The inventory marks flash as later. | all, with the flash switch off until it exists | #1040 |
| Event history arrays | `TeamObservations` | Only the one-round `Observation` has events. Level 1 reads part of the event history (item 2). | all | #1586 |
| `reload` | `IntentArrays` and `Intent` | Reload timing is a skill. Today the tactical reload is a fixed rule. | all | #1587 |
| `throw_kind` and `throw_area` | `IntentArrays` and `Intent` | Grenade use. Level 0 turns them into an `ExplosiveCommand`. | all | #1587 |
| Explosive counts by kind | `TeamObservations` | The bot must know what it holds (item B). The loadout issue (#1460) adds the rest of the loadout. | all | #1588 |
| Server-settings ranges and a sampler | `settings.py` | Item 11 samples the server settings per episode. No range table exists. | all | #1589 |
| Elo pool and rating fit | new module | The exam's Elo. Nothing in the code rates checkpoints. | all | #1590 |

## The stages

There are three stages, the three level-1 rows of the Part 10 table. Each stage starts from the checkpoint that passed the stage before it. The first stage starts from the warm start.

| Stage | Name in the curriculum definition | Bots | Episode | Goals come from |
|---|---|---|---|---|
| L1 1v1 | `level1-1v1` | 1 learner against 1 scripted bot | 10 to 20 game seconds | the goal sampler of the stage |
| L1 many-v-many | `level1-many` | 2 v 2 to 6 v 6, sampled per episode | 20 to 40 game seconds | the scripted level-2 commander, frozen |
| L1 many-v-many with respawns | `level1-many-respawns` | 4 v 4 to 8 v 8 | 90 to 180 game seconds | the scripted level-2 commander, frozen |

An episode ends early when one side has no bot alive, or when the goal of every learner is done.

The learner plays both sides. Half the episodes give it the attacking goal and half give it the defending goal. In the many-v-many stages, every bot of the learner's team runs the learned policy. The other team runs the scripted skills.

### Goals

A goal is one of the level-1 goals that the scripted skills already play (`jaxskills.py`): move to an area, follow a route, hold an angle, clear a room and fall back. The goal says what to reach. It never says how.

- A move or a route is done when the bot is in the target area.
- A room is clear when no enemy is alive in the room's areas and the bot is alive in the room.
- A held angle succeeds when no enemy reaches the held area before the episode ends.
- A fall back is done when the bot is in the target area.

In the 1v1 stage, the goal sampler gives the two bots goals that meet. One bot gets "clear room R" or "move to X", and the other gets "hold an angle on R" or "hold X". The goal sampler picks the rooms and areas inside the episode's region (below). A room is the set of nav areas within a sampled radius of one area of the region.

### Skills per stage, and the switches

All three stages teach all seven skills. The later stages add teammates, respawns and kit choices around the same skills.

| Switch (`Features` and item A) | L1 1v1 | L1 many-v-many | L1 many-v-many with respawns |
|---|---|---|---|
| guns, ammo and reload | on | on | on |
| explosives: frag | on | on | on |
| explosives: smoke | on | on | on |
| explosives: flash | on when it exists | on when it exists | on when it exists |
| explosives: launcher, C4 and IED, fire | off | off | off |
| suppression | on when it exists | on when it exists | on when it exists |
| teammates (and friendly fire) | off | on | on |
| respawns | off | off | on |
| counterattacks | off | off | off |
| objectives | `none` | `none` | `none` |
| resupply | off | off | on |
| loadout variety | off: one fixed kit per side | on | on |
| doors and climbs | off | off | off |

Skills and the outcome that teaches each:

| Skill | What the bot can do | The outcome that rewards it |
|---|---|---|
| Engage | aim, fire, strafe and shoot | damage dealt |
| Take cover | move, crouch | damage avoided |
| Reload timing | `reload` | damage dealt and avoided (a dry gun in a fight costs both) |
| Grenades | `throw_kind`, `throw_area` | damage dealt, goal done |
| Suppression response | all the above, with the suppression level in the observation | damage avoided |
| Clear a room | move, pie a corner, peek, throw | goal done, damage avoided |
| Hold an angle | aim at a point, crouch, peek | goal held, damage dealt |

Launchers, C4 and IEDs belong with caches, which are level-2 stages. Fire (molotov and incendiary) is not in the simulator yet. Counterattacks are a level-2 stage of the table. Objectives stay `none` because a level-1 goal is an area, and the objective rules belong to level 2.

### Maps: regions of the stock maps

The level-1 stages train on regions of the simulator maps of the 13 stock maps. These maps have 3D heights, stairs, ladders, and sight lines that are ray-traced through the collision models of static props. Level 1 reuses the region sampler of the level-0 stages (#1583). The sampler picks an area, takes the nav areas within a radius, and places the bots in sampled areas of that region. It is seeded and deterministic.

The region radius grows with the stage:

- L1 1v1: regions of 1 to 2 rooms or corridor sections.
- L1 many-v-many: larger regions that hold both teams' spawn areas apart.
- L1 many-v-many with respawns: larger regions again, with the respawn areas and the resupply zones of the map inside them.

The held-out calibration maps (the 4 maps that `calibrate.split` holds out) are never sampled for training. The exams play regions of those maps only. The in-memory micro-maps of `micromaps.py` are used at most for the first warm-up steps of the 1v1 stage. Generated maps join the training set later.

## The level-1 policy

### Level 0 below it: frozen

Level 0 is frozen in every level-1 stage. Level-1 training never sends a gradient to it. These are the reasons:

- The level-0 exam proved level 0 against human limits. A gradient from level 1 can move level 0 out of those limits without a new level-0 exam.
- The puppet plugin runs the same level 0 in the engine. One frozen level-0 checkpoint keeps the simulator and the engine the same.
- The credit for a result stays at one level.

Level 0 under level 1 is the level-0 checkpoint that passed its exams. Level 0 is trained on the primitives and the grenade throws before level 1 depends on them (#1584). Level 1 starts only when a level-0 checkpoint has passed the exams for moves, aim, fire, the primitives and the throws.

Fine-tuning is not needed now. The level-1 exam measures how well level 0 carries out the intents in the level-1 scenarios (the "intent error" metric below). If that error is over the level-0 exam's own limits, the fix is a new level-0 stage run on the level-1 regions. It is not a joint fine-tune.

### Observation

The observation of one bot at one decision step has fixed-size parts. Positions are relative to the bot and divided by 128 units, the spacing that the level-0 trainer uses.

| Part | Content | Size |
|---|---|---|
| Self | velocity, view yaw and pitch, stance, health, suppression level, alive time | 9 |
| Gun | ammo estimate as a fraction of the magazine, carried magazines with rounds, reload in progress, time until the gun can fire | 4 |
| Loadout | weapon class (one-hot), rate of fire, accuracy class, effective range, magazine size, optics, armour, explosives held by kind | 18 |
| Knobs | the bot's own level-0 skill knobs (item 10) | 4 |
| Server settings | the sampled settings of item 11 that change level 1 (friendly fire, `bot_damage`, respawn delay, resupply delay and penalty) | 6 |
| Goal | kind (one-hot), target point, the next 3 waypoints, the held point, time since the goal started | 20 |
| Nearby areas | the 8 nearest areas: relative centre, seen from the last known enemy position (from the sight table), and whether a throw reaches it | 8 x 5 |
| Enemies | up to 4: relative position, seen now, time since last seen | 4 x 5 |
| Allies | up to 5: relative position, alive, health, goal kind | 5 x 6 |
| Event history | the last 16 events (below) | 16 x 8 |

The event history is a list of the bot's last 16 events, newest first, padded with empty rows. Each row has the kind (one-hot over 6 kinds), the time since the event and its relative position. The kinds are:

1. An enemy seen or lost.
2. Damage taken.
3. Damage dealt.
4. An ally hit or killed.
5. A grenade or blast near the bot.
6. A gun that clicked empty.

A teammate's sighting reaches the bot after `SHARE_DELAY`, as in the scripted skills.

The model reads the event rows with one attention layer (64 wide, 4 heads) and pools them. A two-layer MLP of 128 units reads the pooled history and the other parts. The size is about 150,000 parameters. That is inside "a few million parameters at most" (item 2).

### Action space

The action is factored into heads. Each head is a categorical choice. A mask removes only choices that are impossible, never choices that are poor tactics.

| Head | Choices | Mask |
|---|---|---|
| Move | stop, follow the goal's path, one of the 8 nearby areas | areas not connected |
| Speed | walk, run | |
| Stance | stand, crouch | |
| Aim | none, one of the 4 enemy slots (the last known position if not seen), the goal point, the move direction | empty slots |
| Fire | no, yes | |
| Primitive | none, pie a corner, peek, strafe and shoot, each to the left or the right, at the aim point | no aim point |
| Reload | no, yes | gun full, or no magazine with rounds |
| Throw | none, frag, smoke, flash, each at an enemy slot's area or a nearby area | none held, throw table refuses, or switch off |

Prone is not in `IntentArrays`, so it is not a choice. It can join later as a third stance.

Level 1 decides every 0.1 game seconds (`DECISION_STEP`). Level 0 holds the last intent between decisions. The decision noise knob (item 10) delays each new intent, as it does at level 0.

The automatic tactical reload rule stays for the scripted skills. A learned level 1 sends `reload` instead, and the rule is off for its bots. The empty reload still starts when an empty gun clicks, as in the game.

## Rewards

Each bot gets a reward at each decision step. Every term is an outcome.

| Term | Weight at the start | Meaning |
|---|---|---|
| Damage dealt to enemies | +1.0 per 100 health | A kill counts 100 while the cores have no health below 100. |
| Damage taken | -1.0 per 100 health | A death counts 100. |
| Goal done | +2.0, once | The goal rule above. A held angle pays at the episode end. |
| Time | -0.01 per game second | Until the goal is done. |
| Damage to teammates | -1.0 per 100 health | The same as damage taken by the own team. |

The weights are values in the run configuration. A change of weight is logged with the run. Friendly fire is a cost in the reward, the same as other damage. It is not a zero target, and no exam sets a limit on it.

In the many-v-many stages, each bot gets its own terms plus a share of its team's terms. The share is a fixed configuration value, 0.5 at the start. The OpenAI Five "team spirit" ramp of Part 10 is for level 2, so level 1 does not ramp it.

In the respawn stage, each life is a part of the episode. A death ends the life's terms, and the respawned bot starts a new life with the same goal.

No reward term counts cover, stance, primitives, reloads, throws, shots fired or sight lines.

## Warm start

The warm start is behaviour cloning of the scripted skills (`jaxskills.py`) in the same stage. The steps are:

1. Play episodes of the stage with the scripted skills on both sides.
2. Write each scripted intent in the action heads above. A scripted move to an area is the nearby area on its path. A tactical reload by the rule is `reload`.
3. Train each head with cross-entropy, and the value head on the scripted returns, as the level-0 trainer does.

The scripted skills never throw, so the throw head learns "none" from the clones. Throws must come from training. The training keeps an entropy floor on the throw head for this reason. This design adds no scripted grenade use as a demonstration, because of the owner's rule.

The warm start is good enough when its win rate against the scripted skills, on the training maps, is within 5 points of 50%. Then PPO training starts, with the trainer's loop.

## Exams

Each stage has one exam. It runs with the stage's switches, on hold-out maps only.

### The opponent and the win

The benchmark is the scripted skills with the default `SkillParams`, on the same frozen level 0. The benchmark is frozen for the whole curriculum.

A side wins an episode when its goal is done and the other side's goal is not. A held angle that the other side never reaches is a win for the holder at the end. An episode where both or neither goal is done is a draw. A draw counts as half a win.

### Pass rules

A stage passes when all of these are true:

1. At every skill setting, the win rate against the benchmark is at least 55%, and the lower end of its 95% Wilson interval is over 50%. Each setting plays at least 2,000 episodes, with the learner on each side in half.
2. At every skill setting, the win rate is at least 5 points above the warm start's.
3. The Elo of the checkpoint is at least 100 over the warm start, and not more than 25 under the best earlier checkpoint of the stage.
4. From low to mid to high skill, the win rate never falls by more than 2 points.
5. At every server-settings sweep point, the win rate is at least 50%, and not more than 10 points under the win rate at the centre of the ranges.
6. `mapgen sim infer-bench` on the checkpoint, for 16 bots with level 0, level 1 and the scripted level 2, on 2 CPU threads, gives a p99 under 2 ms per tick.

### Skill settings

The settings are low, mid, high and mixed, as in the level-0 exam. Low, mid and high set every knob of the learner's bots to the worst end, the middle and the best end of the training range. Mixed samples each knob for each bot. The benchmark's bots stay at mid.

The exam also reports two style measures at each setting. They are reports, not reward terms:

- The peek rate per minute. It must not rise from high to low skill (slow or inaccurate bots peek less).
- The time in enemy sight per episode.

### Server-settings sweeps

The exam sweeps the item-11 settings that level 1 sees: friendly fire for explosives, `bot_damage`, the respawn delay and the resupply delay and penalty. The respawn and resupply settings apply to the respawn stage only. Each numeric setting plays the low end, the centre and the high end of its range. Each switch plays on and off. The other settings stay at the centre.

Two rule checks apply at the sweep points:

- With a longer resupply delay, resupplies per life do not rise.
- With friendly fire for explosives on, the teammate damage is reported. It is not a pass rule, because friendly fire is not a zero target.

### Elo

Each stage keeps a pool: the warm start, the scripted benchmark and the last 8 checkpoints of the stage. Each new checkpoint plays 200 episodes against each pool member on the hold-out maps. A Bradley-Terry fit gives the ratings, with the scripted benchmark fixed at 1000. The fit comes from a maintained library, chosen in the implementation issue. The episodes are seeded, so the ratings are deterministic.

## Dashboard fields

Each `CurriculumStage` declares its metrics and its replay fields, so the dashboard shows a new stage with no change.

### Metrics

All three stages declare these:

- The win rate against the benchmark, by side and by skill setting.
- Elo.
- The return per episode.
- The goal success rate, by goal kind.
- Damage dealt and taken per episode, and kills per death.
- Time to the goal.
- Rounds fired per kill.
- Reloads started with an enemy in sight, as a fraction of reloads.
- Throws per episode, and damage per throw.
- Time spent suppressed.
- The peek rate and the time in enemy sight.
- The intent error: the path error and the aim error of level 0 under level-1 intents.

The many-v-many stages add teammate damage by cause (`weapon`, `explosive`) and the team size. The respawn stage adds lives per episode, resupplies per life and the kit chosen at each respawn.

### Replay fields

The replay fields are a subset of the re-simulation list of the dashboard design.

| Field | L1 1v1 | L1 many-v-many | With respawns |
|---|---|---|---|
| position, stance, speed, view | yes | yes | yes |
| health, alive or dead | yes | yes | yes |
| weapon, magazine, ammo estimate, grenades by kind | yes | yes | yes |
| suppression | when it exists | when it exists | when it exists |
| the level-1 goal | yes | yes | yes |
| the level-1 action heads | yes | yes | yes |
| the level-0 intent | yes | yes | yes |
| value, top action choices, entropy | yes | yes | yes |
| visible enemies and last known positions | yes | yes | yes |
| events: shots, hits, kills, deaths, reloads, throws, blasts, smoke | yes | yes | yes |
| allies, and the level-2 order | no | yes | yes |
| class, kit and armour | no | yes | yes |
| respawns and resupplies | no | no | yes |

## Limits

- A team has at most 16 bots in training and in the inference budget (Part 9). The owner's servers allow up to 25. Raising the cap is backlog issue #1591.

## Owner decisions

The owner answered these cases in the first part of the review (2026-12-06):

1. Primitives and grenade throws are trained at level 0 (#1584) before level 1 depends on them. Level 0 stays frozen under level 1. The scripted level 0 does not stand in for them.
2. Suppression follows the mechanics inventory: it comes in before policy training, and suppression response needs the suppression model first (#1188). Accepted as proposed.
3. Training uses regions of the 13 stock maps' simulator maps, not flat micro-maps. The held-out calibration maps stay out of training. Micro-maps are used at most for the first warm-up steps. Generated maps join later.
4. `reload` is a primitive whose timing is learned. The automatic tactical reload stays only for scripted bots. Accepted as proposed.
5. The reward weights, the team share of 0.5 and the pass numbers (55%, 5 points, 100 Elo, 2 and 10 points) are starting values. They are not from the corpus. Accepted as proposed.

The rest of the review is open.
