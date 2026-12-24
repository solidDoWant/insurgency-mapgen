# Level-1 curriculum design

Status: approved by the owner (2026-12-08), with the changes of the two parts of the review applied. Nothing here changes a `SPEC.md` principle or the acceptance checklist.

**The stage design on this page is to be redone.** Level 1 comes after the new level-0 stages, and its stages will follow the same rules as [`level-0-curriculum.md`](level-0-curriculum.md). Until then, the facts below agree with the code. The stage table, the pass numbers and the sweeps are the old design. `docs/dev/sim-trainer.md` describes the trainer and the exam as they are built.

This page gives the detail of Order of work step 19 of [`phase-4.md`](phase-4.md). Part 10 of that design sets the level-1 stages only as rows of a table (item 5). This page decides the stages, the level-1 policy, the rewards, the exams and the fields each stage declares for the dashboard. It also names each field that the simulator does not have yet.

Level 1 is the level that Part 9 calls "skills". The name belongs to the level only: no stage, goal, action or reward names a skill. A level-1 policy runs once for each bot at about 10 Hz. It gets a goal from level 2 and sends level-0 intents and primitives down. A primitive is a named level-0 move: pie a corner, peek, or strafe and shoot (`mapgen.sim.intent`).

## The owner's rule: tactics are learned

Only primitives are programmed. How a bot reaches its goal, and the coordination between bots, are learned. This page follows the rule in five ways:

1. The action space holds primitives and intents only. No action is named after a manoeuvre, for example "take cover" or "clear the room by the left wall".
2. Rewards count outcomes only: damage, deaths, the goal's result and time. No reward term reads a stance, a primitive, a reload, a throw or a position relative to cover.
3. Goals are area outcomes only: move to, take, hold or leave an area. A goal never says how to reach the outcome.
4. Scenarios set the map, the goals, the opponents and the switches. They never place a bot in a tactical posture.
5. Scripted behaviour is used only as the exam opponent and as the opponent of some training rounds. This design adds no scripted tactic.

Names such as "engage", "take cover", "reload timing", "grenades", "suppression response", "clear a room" and "hold an angle" appear only as exam observations on the dashboard (below). They are information. None of them is stage content, a goal, an action, a reward term or a pass rule. Whether a bot waits, flanks, clears or throws its way into an area is up to training.

## What a policy may observe

Standing owner rule: a level-1 or level-2 policy sees only what its bots know, or knew. It never sees ground truth. Every observation field names one source:

- the bot's own state (health, ammo, weapon, stance, position);
- its current perception, through the same sight, hearing and noise model as level 0;
- its memory of earlier perception: last-seen position and time, last heard, aged, with noise that grows with time;
- team information a player really gets (callouts, markers, the objective on the HUD, the scoreboard). Each one is a modelled channel with its own delay and noise, never a teammate's raw state;
- map knowledge a player has before the round: the layout, objectives, spawns and server settings.

Not allowed: an enemy's position, health, ammo, armour or intent that the bot did not perceive; the exact state of an unseen teammate; the simulator's internal fields; future events.

A player never sees an enemy's health or ammo, so no observation carries them, not even as a noisy estimate. The policy gets the observable events instead and infers for itself: hits it landed on that enemy (when, if noticed), that enemy's shots it saw or heard, a reload it saw start, and deaths it saw.

The simulator gives them in `mapgen.sim.enemyevents`, per enemy slot, as `enemy_event_ago` and `enemy_event_known` (a hit it landed, a shot it saw, a reload it saw start, a death it saw) and `enemy_shot_count` (roughly how many rounds the latest seen burst had). Heard shots stay in the heard-fire fields, which never name the shooter. The chances are interim values (the table is `CHANNELS` in `mapgen.sim.teamchannels`) until the in-game measurement is done: a hit or a reload is noticed with 0.9 up to 10 m, falling linearly to 0.3 at 60 m and held there, and half of that behind partial cover; a shot in sight is noticed with 0.95 up to 10 m, falling to 0.6 at 60 m, and half of that behind partial cover; a death in sight is always noticed. There is no enemy count and no wave information, because the HUD shows neither.

These events are detected with a probability, not always. A hit the bot landed is noticed with a chance that falls with distance and partial cover; the curve comes from what the game shows (hit sound, blood puff, flinch), which is to be measured first. The event gives no body part. Revisit that only if a clear cue exists, such as the distinct effect of a head shot. A death counts only for an enemy the bot saw go down, detected like a hit; there is no kill feed unless the game mode shows one. A seen reload is detected with a probability by distance, like a hit. There is no per-enemy respawn event. Team-level reinforcement or wave information appears only if the HUD shows it, as a modelled team channel.

The sources are in code, in `mapgen.sim.observation_sources`. `tests/sim/test_observation_sources.py` fails when an observation field has no source, and a leak test changes world state that the bot cannot see and checks that the observation does not change. The team alive counts (`Level1Config.team_counts`) are team channels: the own count is the scoreboard, live; the enemy count is the kill feed, `CHANNELS.kill_feed_delay` late. With `Level1Config.respawn_lives` on, the enemy count is instead the server plugin's 30 s "Total enemies alive" hint (alive plus the pool of lives), with its age, the kill-feed deaths since it, and the reinforcement countdown and arrival messages, all from the operator's in-game check of the servers (`mapgen.sim.level1hints`). The fields that still read ground truth are listed there as `UNMODELLED`. That list may only shrink. Each observation is built by an `observe` function that takes only a knowledge structure: the bot's own state, its perception, its memory, its team channels and its map knowledge, each a separate part. The environment fills that structure. It is the one place that reads the world for an observation, so a builder that reads the world directly does not type-check. `tests/sim/test_observation_knowledge.py` makes sure that each field comes from the part that matches its declared source.

## What level 1 builds on

| Part | State on `master` | Used for |
|---|---|---|
| Guns, magazines and reloads (`jaxguns.py`, `guns.py`) | merged | Fire, ammo estimate, reloads |
| Explosives: frag, smoke, launcher (`explosive_use.py`, `jaxexplosives.py`) | merged | Throws |
| Curriculum switches (`features.py`) | merged | The switches of each stage |
| Level-0 stage, trainer, exam (`level0env.py`, `trainer.py`, `level0exam.py`) | merged | The frozen level 0 and the training loop |
| Scripted level-1 policy (`jaxskills.py`, `team_skills.py`) | merged | Warm start and exam opponent |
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
| Suppression level and its effect on sway | the cores, and `suppression` in `TeamObservations` | The bot must see its suppression level, because suppression changes its aim. The mechanics inventory marks suppression "in before policy training". | all | #1188 |
| Flash grenade | `explosive_use.py`, `jaxexplosives.py` | Item A lists flash among the explosives of a stage. The inventory marks flash as later. | all, with the flash switch off until it exists | #1040 |
| Event history arrays | `TeamObservations` | Only the one-round `Observation` has events. Level 1 reads part of the event history (item 2). | all | #1586 |
| `reload` | `IntentArrays` and `Intent` | The bot decides when to reload. Today the tactical reload is a fixed rule. | all | #1587 |
| `throw_kind` and `throw_area` | `IntentArrays` and `Intent` | The bot decides when and where to throw. Level 0 turns them into an `ExplosiveCommand`. | all | #1587 |
| Explosive counts by kind | `TeamObservations` | The bot must know what it holds (item B). The loadout issue (#1460) adds the rest of the loadout. | all | #1588 |
| Server-settings ranges and a sampler | `settings.py` | Item 11 samples the server settings per episode. No range table exists. | all | #1589 |
| Elo pool and rating fit | new module | The exam's Elo. Nothing in the code rates checkpoints. | all | #1590 |

## The stages

There are three stages in the Part 10 table, a fourth that turns fire on, and a fifth about weapon caches. Each stage starts from the result of the stage before it (see "When a stage ends"). The first stage starts from the initialized network.

| Stage | Name in the curriculum definition | Bots | Episode | Goals come from |
|---|---|---|---|---|
| L1 1v1 | `level1-1-one-v-one` | 1 learner against 1 scripted bot | `episode_seconds`, 30 game seconds by default | the goal sampler of the stage |
| L1 many-v-many | `level1-2-many-v-many` | `learners` against `opponents_count`, 3 v 3 by default, the same for every episode of a run | the same | the goal sampler (design: the scripted level-2 commander, frozen) |
| L1 many-v-many with respawns | `level1-3-many-v-many-respawns` | as the stage above | the same | the goal sampler (design: the scripted level-2 commander, frozen) |
| L1 many-v-many with fire | `level1-4-many-v-many-fire` | as the stage with respawns | as the stage with respawns | as the stage with respawns, and a molotov and an incendiary in the kit, thrown by a scripted opponent |
| L1 weapon cache | `level1-5-weapon-cache` | as the stage with fire | the same, or until the cache falls | a weapon cache in every round: one team destroys it, the other keeps it |
| L1 charges | `level1-6-charges` | as the weapon cache stage, but every kit holds one charge (C4) and no other explosive | the same | half of the rounds a weapon cache; the others an order to use the charge at area X, which the other team holds |

The number of bots and the length of an episode are values of `Level1Config`. No stage sets its own. Level 2 is not in the loop yet: the goal sampler of the exam (`level1exam`) gives the goals in every stage.

The learner plays both sides: each setup is played twice, with the two policies in each other's seats. In the many-v-many stages, every bot of the learner's team runs the learned policy. The league picks the policy of the other team ("Training opponents: the league").

### Goals

A goal names one nav area X and one outcome. In the design, level 2 gives the goals in the many-v-many stages and the goal sampler gives them in the 1v1 stage. Today the sampler gives all of them. There are four goals, and each is done by an outcome:

| Goal | Done when |
|---|---|
| Move to X | The bot is alive in X. |
| Take X | The bot's team controls X: no enemy is alive in X, and a learner is alive in X. |
| Hold X | At the end of the episode, the other side never took X, and a bot of the team is alive. |
| Leave X | The bot is alive and not in X. |

The level-2 objective rules join these goals later, at level 2. A route that level 2 gives with a goal is an input to the bot, not a rule: the bot can leave the route.

In the 1v1 stage, the goal sampler gives the two bots goals on the same area X, picked inside the episode's region (below). The pairs are "take X" against "hold X", "move to X" against "hold X", and "leave X" against "take X".

### The switches of each stage

The later stages add teammates, respawns and kit choices.

| Switch (`Features` and item A) | L1 1v1 | L1 many-v-many | L1 many-v-many with respawns |
|---|---|---|---|
| guns, ammo and reload | on | on | on |
| explosives: frag | on | on | on |
| explosives: smoke | on | on | on |
| explosives: flash | on | on | on |
| explosives: launcher | off | off | off, on in the fire stage |
| explosives: C4 and IED | on | on | on |
| explosives: fire (molotov) | off | off | off, on in the fire stage |
| suppression | on | on | on |
| teammates (and friendly fire) | off | on | on |
| respawns | off | off | on |
| training waves (reinforcement waves, which the game does not have in checkpoint) | off | off | on |
| counterattacks | off | off | off |
| objectives | `none` | `none` | `none` |
| resupply | off | off | on |
| loadout variety | off: one fixed kit | off: one fixed kit | on |
| dropped items | on | on | on |
| doors, glass that stops a walk (sight goes through), ladders and climb surfaces | on | on | on |

Dropped items are on from the first stage, so that a bot also meets grenades that lie and never go off; a stage without combat plays none. C4 is on in every level-1 stage, also where nothing calls for it: the network has one input width, so a learned level 1 fits every level-2 stage. An IED cannot be planted. Launchers (the RPG-7's rocket) are on in the fire stage: in each round the first opponent whose kit holds one fires it once (`Level1Config.scripted_launcher`), so the learners see, hear and avoid rockets. The learners order shots too, and their level 0 carries them out. Fire (molotov and incendiary, both kinds) is in the simulator behind `ExplosiveFeatures.fire`, off in the first three stages and on in the fire stage (`mapgen.sim.fire`). The lifetime, spread, damage per tick and tick spacing are the server theater's `areadamage*` values; the sound level is 75 dB. The distance a player sees a fire from is still an interim value. Counterattacks are a level-2 stage of the table. Objectives stay `none` in the stage because a level-1 goal is an area, and the rules of captures belong to level 2.

**Rounds with a weapon cache.** A quarter of the training setups (`cache_share` of the trainer) have a weapon cache as the goal in every stage, so that a bot learns to destroy one before level 2 orders it (`mapgen.sim.level1cache`). The goal "take" then means to destroy the cache, and "hold" to keep it. The cache stands in an area that an attacker sees from a throwing distance; a region without one plays an ordinary goal. The attackers start in the third of the region furthest from it, the defenders in the nearest third. Each attacker also carries a launcher round. The attackers have the game's spawn protection there. A bot that comes back to its starting third gets a new kit, at most every 15 seconds. The round ends when the cache falls, and the attackers lose when it still stands at the end. The scripted opponent attacks as in level 2: it throws from a distance, the launcher first.

**The stage with a weapon cache.** The last stage is the stage with fire, with a cache in every setup and a launcher round in the kit. It plays only the regions that have a place for one. In a quarter of its setups (`unguarded_share` of the trainer) nobody guards the cache while the learner attacks, so that a bot learns to destroy it before it learns to do so under fire; the other team then stands still. These setups are always played against the current policy itself, so they do not count for a member of the league. Only explosives and fires damage a cache, as in the game: a policy that shoots at it gets nothing. The side that wins gets the goal reward.

The exam of this stage plays its win-rate and Elo games on caches. It also has a cell of its own (`mapgen.sim.level1cacheexam`), with three cases on the same setups: attack an unguarded cache, attack one that the scripted benchmark defends, and defend one that the scripted benchmark attacks. The rules: the policy destroys the cache at least as often as the benchmark in both attacks, and loses its own at most as often. The time to the fall is reported, not graded. The cells about urgency, routes, utility orders and drops still play rounds whose goal is an area.

**Rounds with a supply place.** In a tenth of the other training setups (`supply_share` of the trainer, a choice) each side has a zone where its bots get their whole kit again, by the rule of level 2 (`mapgen.sim.level1supply`). Half of the bots start with the rounds in their guns and no spare magazine or explosive. The first side has the order "move" to an area of its zone, which is how level 2 sends a bot back for a new kit, and the other side must keep it out. In a stage with respawns the bots come back to life in their zone. The exams of level 1 have no such round yet.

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

Fine-tuning is not needed now. The level-1 exam measures how well level 0 carries out the intents in the level-1 scenarios (the "intent error" metric below). The intent error is a diagnostic, never a reward or a pass rule. It raises an alert when it is over the level-0 exam's own limits or up by more than 25% between checkpoints. The fix is a new level-0 stage run on the level-1 regions. It is not a joint fine-tune.

### When the frozen level 0 goes stale

Each level-0 checkpoint has a fingerprint file beside it (`step-N.fingerprint.json`, from `mapgen.sim.fingerprint`). The fingerprint lists the layout of the network (observation, rays, order interface, action heads) and the version of each simulator model that level 0 depends on (movement, gun, recoil, turn and aim limits, aim model, hit model, ladders, weapon lowering and the level-0 exam rules). `compare` checks it against the current code and gives one of three answers:

| Change | Answer |
|---|---|
| A layout field differs | Retrain. The old checkpoint cannot be used, and the answer names the field. |
| Only model versions differ | Run the level-0 exams on the existing checkpoint. Keep it if it passes. If it fails, fine-tune from it. Retrain from scratch only if the fine-tune fails. |
| Nothing else (maps, level-1 or level-2 code, dashboards) | Nothing. |

When you change a model, bump its version in `mapgen/sim/model_versions.py`. A test fails if the source of a model changes and its version does not.

### Observation

The observation of one bot at one decision step has fixed-size parts. Positions are relative to the bot and divided by 128 units, the spacing that the level-0 trainer uses.

| Part | Content | Size |
|---|---|---|
| Self | velocity, view yaw and pitch, stance, health, suppression level, alive time | 9 |
| Gun | ammo estimate as a fraction of the magazine, carried magazines with rounds, reload in progress, time until the gun can fire | 4 |
| Loadout | weapon class (one-hot), rate of fire, accuracy class, effective range, magazine size, optics, armour, explosives held by kind | 18 |
| Level 0 state | the bot's own, all known to it: ground speed / 170; stance (crouched, prone), and whether a change is under way; weapon raised or lowered, and seconds until raised; reloading, and its own estimate of the seconds left; primitive kind, under way or done, and seconds of hold left; throw under way; `pickup_status` (none, under way, done, not found); the conflict flag (kept, changed, dropped) and the 36-wide row one-hot (35 rows, sized for the launcher rows level 1 will add; the last five are held and change nothing yet). The rows are those of `level0order.py`, and the masks are those of `level1heads.head_masks`. None of these reads an enemy or the true ammo count; each is listed in `observation_sources`, so the leak test covers it. | reserved: set when the observation is built; the row one-hot alone is 36 wide |
| Knobs | the bot's own level-0 skill knobs (item 10) | 4 |
| Server settings | the sampled settings of item 11 that change level 1 (friendly fire, respawn delay, resupply delay and penalty) | 6 |
| Goal | kind (one-hot over the four goals), the centre of X, the urgency, the next 3 waypoints of the route (the route of the order, else the shortest nav path to X), the watch point and its flag, time since the order started | 17; with `Level1Config.contract`: + urgency, watch and flag (reserved) |
| Utility order | kind (one-hot), the relative centre of Y, the age of the order | with `Level1Config.contract` |
| Kit and items | resupply-zone flag, seconds until the resupply is ready, the budget, a kit-change flag, the allowed-item summary of the class, up to 4 known dropped items (position, seconds since seen, in sight, kind, class, fill, grenade kind and count, not found). Never an item id. | reserved |
| Nearby areas | the 16 nearest areas by path length: the per-area features of the next section, as one set read by attention | 16 x 15 |
| Enemies | up to 4: relative position, seen now, time since last seen | 4 x 5 |
| Allies | up to 5: relative position (where the bot sees the ally now, else the newest of its last callout and the last look at the tactical map), whether it is in sight, whether a place is known, its age and its error, alive, health, goal kind, velocity, goal area or next waypoint, class and reported kit | 5 x 6; with `Level1Config.contract`: + velocity, goal area or next waypoint, class and reported kit (reserved) |
| Event history | the last 16 events (below) | 16 x 8 |
| Heard fire | the last 4 gunshots heard (`heard_time`, `heard_yaw`, `heard_distance` in `TeamObservations`): the time, a noisy bearing and a noisy distance. A shot is heard out to the hearing radius of its sound level (`docs/design/game-mechanics.md`). The bot never learns the shooter. | 4 x 3 |
| Seen impacts | the last 4 bullet impacts seen (`seen_fire_*`): the seconds since, the noisy place relative to the bot and the kind. An impact is seen in front of the bot, when the shared sight test leaves the line to it open. The shooter is never given |
| Own suppression | 0 to 100, where a hook plays suppression |
| Spawn protection | whether no other player can hurt the bot now (`own_protected`). Never true on a region: it has no real spawn zone |
| Seen fire | the last 4 impacts, near misses and tracers in view with a line of sight (`seen_fire_time`, `seen_fire_kind`, `seen_fire_position`). In the batch, a round ends at its target. A near miss is a round that passes within 200 units; it holds a rough bearing of the shooter, and only the newest one keeps a row. | 4 x 5 |
| Live grenades | with `Level1Config.live_grenades` (off by default, so a checkpoint keeps its input width): up to 8 explosives the bot **remembers** (`level1known`), nearest first: every grenade and charge that lies somewhere is the same kind of row, whether it was thrown and is still live, dropped at a death (row `explosive.memory`), a launcher dud or a laid charge, pressed or not. A row holds the last seen position relative to the bot, the seconds since this bot first saw it and since it last saw it, whether it sees it now and its kind. It ends only by what a player can know: a blast of that kind heard at that place, the place seen with nothing there, or 60 seconds without sight. A launcher round in flight and its blast are rows while in sight. Learning to wait near a grenade, or to walk past a dropped one, is left to training: no rule, mask or reward keeps a bot away. Dropped grenades are not among the item slots. Also up to 4 landings **heard** in the last 5 seconds, newest first, never the thrower's own: seconds since, a noisy bearing and a noisy distance (the noise of heard fire), no kind; and a flag per teammate that called "grenade!" after it saw one, `CHANNELS.sighting_delay` seconds late (the call gives no place and no kind). **Never the fuse time left**: a player cannot see it. A smoke cloud between the eye and the grenade hides it, and a flash blinds the bot to it by the same chance as it blinds the bot to a player; the callouts follow from what the teammates saw. A sound plays once: a bot hears a landing only if it is alive and in range when the grenade lands. The bearing, the distance and their error are fixed at that moment, as for heard gunfire. After that, only the age of the row grows. A bot that walks into range or respawns later gets no row. The sounds of launcher rounds and shouts follow the same rule. A grenade in a live hand (a cooked one) is not on any row; one that a dead holder dropped lies where the holder fell, from the drop. The simulator has no flight, so a grenade lands in the tick it leaves the hand. The sound level of a landing is an interim 90 dB (the level of the physics and footstep sounds), until the grenade sound scripts are read. The sources are in `observation_sources.py`. | 52 + L inputs |
| Flames | with `fire_rows` on, up to 2 burning fires seen or told of by a teammate (`flame_seen_*`: position relative to the bot, seconds since this bot first saw or heard of it, known) and up to 2 heard (`flame_heard_*`: a noisy bearing and distance drawn once for each fire, known). Never the time the fire has left or who threw it. A fire seen through a cloud between the eye and the fire, or seen while blind, is not seen. A cloud that landed on the fire never hides it. A cloud on the sight line hides it with a chance that grows with range: seen with chance 0.9 at 400 units or less and 0.5 at 1,000 units or more, straight in between (values from one 720p capture; refine if a later capture disagrees). | 2 x 5 and 2 x 3 |
| Guns | with `kit_stats` on (off by default, needs combat; a training config with combat and no `kit_stats` does not load): one row for each gun that the bot carries (`gun_rows`, `gun_mask`, up to `weapon_slots.MAX_GUNS`), and one row for each enemy slot (`enemy_gun`). `mapgen.sim.level1guns` holds the layout. An own row holds the stats of the gun, the rounds that the bot believes are in it, its magazines, its draw time and a flag for the gun in hand. The flag follows a switch, a pickup and a respawn. No row says which slot a gun is in. The order of the rows means nothing: each bot gets another order in each life, and the network reads every row with the same weights. Only the stats that the simulator plays are filled: the fire cycle, magazine, spares, reloads, chamber and drop flag always, the damage of one bullet or pellet without armour, the spread and the pellet count. Every other stat is 0. An enemy row is the gun that the bot itself last saw in the hand of that enemy, and it is all 0 before that. A teammate's callout gives a place, not a gun. No row holds a weapon name or index. | `ROWS` rows of `FIELDS` with their mask, and E rows of `ENEMY_FIELDS` |
| Reserved contract columns | with `Level1Config.contract` on (on by default, and a checkpoint saved with it off cannot resume): for each ally, its velocity, next waypoint, class and reported kit with a known flag and a report age (a team-channel value arrives late or not at all); on each area row, a resupply-zone flag and an ally-goal flag (a teammate's goal is this area, as `mate_here`); and for the bot, seconds until the resupply is ready, the supply budget, a kit-change flag and the allowed-item summary of the class. They have their final width and are all 0 until the parts that fill them are built (`mapgen.sim.level1contract`). | 5 x (3 + 1 + 1 + 3 + 5 + 13), 2 per area row, 8 |
| Teammates under fire | for each teammate in sight, its suppression level now (`teammate_suppression` in `TeamObservations`), and the last 4 hits that the bot saw it take in the last 5 seconds (`teammate_hit_time`). "In sight" is the test that gives the enemies in sight. A bot gets nothing of a teammate that it does not see. The fields exist only when suppression is on. | 5 x 5 |

The event history is a list of the bot's last 16 events, newest first, padded with empty rows. Each row has the kind (one-hot over 6 kinds), the time since the event and its relative position. The kinds are:

1. An enemy seen or lost.
2. Damage taken.
3. Damage dealt.
4. An ally hit or killed.
5. A grenade or blast near the bot.
6. A gun that clicked empty.

The fields of the goal, utility, kit and item rows are in [`level-contract.md`](level-contract.md).

A teammate's sighting reaches the bot after `SHARE_DELAY` in the scripted level-1 policy. In the environment it is a callout that can be missed or come late (`Teammates`, below). The enemy slot of the bot holds the sighting only from the moment the callout arrives.

The model reads the event rows with one attention layer (64 wide, 4 heads) and pools them. A two-layer MLP of 128 units reads the pooled history and the other parts. The size is about 150,000 parameters. That is inside "a few million parameters at most" (item 2).

### The input as a set of areas and a set of entities

This part answers the owner's question on the level-1 input. It replaces the "Nearby areas" row above and adds to the other rows. The rule for every field: the bot gets only what a player could see, hear or be told by a teammate, and noise where a player's knowledge is fuzzy.

**No area ids.** An id is a label with no meaning on a map the bot has not seen. The policy never reads one. The Move head picks a row of the area set (by slot), not an id, and the host maps the slot back to the area. The region's "goal area" is a row too.

**Layout.** Two sets and a flat part:

- The flat part: self, gun, loadout, knobs, settings, goal, objective and time (the table above, with the changes below).
- The area set: the 16 areas nearest the bot by path length, plus the goal area and the areas on the next 3 waypoints, with duplicates removed (at most 20 rows). Each row has the features below. One attention layer (64 wide, 4 heads) lets each area read the others. This is the graph reading: the rows carry the path length from the bot and the path length to the goal, and an attention bias holds the nav link (two areas that touch attend to each other more). A full graph network is not needed for the first training.
- The entity set: up to 4 enemy slots, up to 5 ally slots and the 16 event rows, with one attention layer. The table keeps their sizes.

Both sets are padded and masked. Rows are sorted by path length from the bot, ties by the area's centre, so the order is the same on every run.

**Per-area features** (all from the nav mesh and the sight table, never from an id): path length from the bot and from the goal (divided by 128 units); height relative to the bot; neighbour count (choke-ness); how many areas see this one and how many it sees (counts from the sight table, divided by the region's largest count); cover (the share of the areas within two links that cannot see it, so a low value means a standing bot is exposed; `mapgen.sim.areafeatures`); seen from the last known enemy position (yes or no); a throw reaches it (yes or no); the area-under-fire estimate (below); whether a teammate is in it; whether an enemy was last seen in it. The first 7 are map structure and are cached once per region. The rest change each step. The size is 14 with the relative centre (3 values: x, y, z in units of 128).

**Enemies.** Each enemy slot holds the last-seen position, the time since it was seen and whether it is in sight now. A slot is filled only after the bot or a teammate saw that enemy (a teammate's callout can be missed or late, and its places are off by 128 units of noise on each axis, one error for each sighting). The position is the last seen, never the true one. The slots keep the agent order out of the input: they sort by time since last seen, newest first. The game shows no enemy count on the HUD or the scoreboard, so the observation has none.

**Teammates.** Each ally slot holds the relative position, alive, and whether it sees an enemy. The game has no channel for a teammate's goal, so the slot has none. The position is the last callout (every 2 s, arriving `SHARE_DELAY` later, with 128 units of noise); the sighting is called out with a chance of 0.5 and arrives after 0 to 3 s (`TeamSkills` in `mapgen.sim.skillknobs`, operator picks). The other values are interim, in one table (`CHANNELS` in `mapgen.sim.teamchannels`), until the in-game check replaces them. An ally's health shows as one of three bands (full, hurt, down), as the squad HUD does, not the number.

**Health.** The game shows no health, so the bot does not read it (see "Health reading" below). It knows that each life starts at full health. A hit gives it one flash, the same for every size of hit. The input holds the health (`Observation.health`, full while alive) and the seconds since the last hit while the flash lasts (`Observation.health_age`). The engagement hook keeps the true health of the last tick and the seconds since the last hit (`health_prev` and `health_age`).

**Position reading (the switch `position_noise` of the policies hook, off by default).** With it on (`PositionNoise` in `src/mapgen/sim/settings.py`), the policies and the scripted bots get the same noisy positions. An enemy in sight is observed off its true position by an error with a standard deviation of `near + per_range * distance`, where the distance is from the nearest player of the team that sees it: tight when close, wider with range. The squared distances to it follow the noisy position. A seen shot (impact, near miss or hit) gets the same position error from the distance to the player, and its time is off by `fire_time` seconds, never later than now. Heard fire keeps its own bearing and distance noise. The errors come from random streams of their own. All values are interim until measured in game. An enemy out of sight keeps its last seen position and the seconds since it was seen (`JaxSightMemory`). In the level-1 observation (`Level1Config.position_noise`), the remembered position of an enemy is off by `near + per_range * distance + per_second_unseen * seconds since it was seen`, so it is tight in sight and grows until the enemy is seen again. The errors are drawn again at every observation, from the seed and the tick. The batch view turns by the rule in the phase-4 design (nearest seen enemy, else the newer of the last seen and last heard place, else the move) at the motor's turn limit; the flash blind and the fire perception read it.

**Concealment (`PositionNoise.concealment`, the position error is off by default).** Cover that hides a target without blocking is a rule of our bots' sight (`mapgen.sim.sight`): a target that it hides is not seen, not remembered and not shot at. Shots and hits do not read it. The cover is a set of balls: the smoke clouds the grenade model keeps (`smoke_center`, `smoke_until`, the batch's `smoke_radius`, density 1 while the cloud is up) and the foliage volumes of `Concealment.foliage` (x, y, z, radius, density; empty unless a caller sets it). The plants of a map hide by the same depth rule. They come from a file beside its export (`mapgen.sim.foliage`), hide with the switch off too, and add nothing to the position error. The depth of a line of sight is the length of the line from the observer's eye to the target's body inside each ball, times the ball's density, summed (`mapgen.sim.concealment.depth_through`); so a target in or behind cover is hidden by more the deeper the line runs through it, and the longer a line is the more cover it can cross. A target that is holding still is hidden by the full depth, a moving one by `moving_scale` of it. The depth adds `per_depth * depth` to the standard deviation of the seen enemy's position, and the enemy is missed with probability `1 - exp(-miss_per_depth * depth)`. One draw for each viewer and target decides about all that hides the target (smoke, foliage, fog, darkness, glare), and it holds for 2 seconds. Smoke hides by these values also with the switch off. To the game's own bots a cloud is a solid ball, and a plant hides a target from 250 units on. The scripted bots and the policies read the same observation, so they get the same treatment. The sizes (`per_depth`, `miss_per_depth`, `moving_scale`) are interim values until measured in game. The batch has no stance, so the stance of the target is not a factor yet. In the level-1 observation, the remembered position of each enemy slot gets the same cover: the depth from the player's eye to the remembered place (at the full, holding-still depth, as the enemy's stance then is not known) adds `per_depth * depth` to the error. **Darkness (`PositionNoise.darkness`, off by default).** A target in a dark area is hidden by the share of missing light there. The share is `max(0, 1 - light / full_light)`. Here `light` is the light level of the target's area (`SimArea.light`, a map fact). `full_light` is the level with no effect (`Darkness.full_light`, 300). The share adds `per_dark * share` to the standard deviation of the seen enemy's position. It also misses the enemy with probability `miss_dark * share`, by the same held draw. At full light the share is 0, and the observation is the same as with the switch off. The sizes are placeholders until a trace or a measurement gives them. Stock bots do not change. The remembered position of an enemy slot does not get darkness yet. **The policy sees its uncertainty:** with the switch on, `Observation.enemy_uncertainty` gives the standard deviation of the error of each enemy slot's position (`near + per_range * range + per_second_unseen * seconds since seen`, plus `per_depth * depth` of cover), so the policy can learn when to look again. The scripted bots read the same observation. With the switch off the field is None and the flat input of the learned policy keeps its width.

**View direction (with `position_noise` on).** Level 1 chooses where to go, never where to look. The view is the one that level 0 turns (`state["view"]`): seen impacts, grenades, glare, the side of a hit and the flash all use it. Only a bot without a motor gets a view from the batch, which turns by itself: toward the nearest enemy it sees, else where it last saw one while that is inside its memory, else its direction of movement, at the level-0 motor's turn limit. A flash from behind is weaker, as in game. If training later shows that bots must choose a watch direction, it comes as a watch area on the order, not as a free turn action. Details and the interim memory time are in `docs/design/phase-4.md` (flash). Heard fire does not steer the view yet.

**Health reading, the one model of the health above (the switch `health_noise`, on by default at level 1).** The game shows no health: no number and no bar, for the player or for others (measured in the live client). With the switch on, the health in the observation, for the policies and the scripted bots alike, is full health while alive (`HealthNoise` in `src/mapgen/sim/settings.py`). A hit gives one event: the full-screen flash, the same for every size of hit. It lasts `flash` seconds (0.5), and `Observation.health_age` is the seconds since the hit while it lasts, else 0. The direction mark is `Observation.hit_direction` and `hit_ago`, for a blast and for gunfire alike. With the switch on, the engagement hook records where the shooter stood when its round hit (the lowest-numbered shooter when several hit in one tick) in the place a blast's source goes, and the mark shows for `mark` seconds (1, the client's `cl_hud_damageindicator_time`), then reads none. Who shot is never given. A low-health cue is not modelled until one is measured.

**Hit direction.** After damage, the quarter of the view (front, left, right, behind) that the mark showed, turned into the map frame at the hit, and the time since. The mark lasts 1 s and ends with the life. It is part of the event history (the "damage taken" event keeps the relative position of the source as a direction only, not a distance).

**Sound.** The heard-fire rows hold a noisy bearing and a noisy distance. Footsteps use the same rows with a kind flag (shot or step). A sound is audible out to the hearing radius of its level (`docs/design/game-mechanics.md`). Gunshots are in the simulator. Footsteps are out of the simulator for now (the mechanics inventory says "Out at first"). The row has the flag, so footsteps need no change to the network when they come in.

**Area under fire.** For each area in the set, a decayed count of shots heard that came from or toward it, and of seen impacts in it, estimated from the heard bearing and distance. The bot is told only what it heard. It lets the bot know an area is under fire before it enters (the owner's case for gunfire). The estimate decays with a half time of 5 seconds, a starting value.

**Suppression.** Own suppression is already in the self part (0 to 100, divided by 100). The input holds the true level: a player feels it as the screen effect and the sway, so it is not noisy. It is sent from the cores when the suppression model is in.

**Ammo.** The input holds the noisy round estimate (`ammo_estimate`) as a fraction of the magazine, never the true count. The carried magazines are exact: a player counts them on the HUD.

**Objective.** Cache or point status (intact, destroyed, held, contested, for the current stage), capture progress (0 to 1) and time left in the round, in the flat part. They are public in the game.

**Smoke and foliage.** A sighting through smoke or foliage gets position noise in proportion to the share of the line of sight that the cover blocks, and a delay to the "seen" flag. This is part of the perception-noise work. The sighting rows keep one more value, the noise level, so the network can tell a clear sighting from a poor one. The first training does not use it, and the value is 0.

**Order of work.** In the first level-1 training: the area set without ids, enemy last-seen, teammates, objective and time, the noisy ammo estimate, health (with its noise), hit direction and heard fire. These fields exist now or are in the open issues of the fields table. They wait on mechanics: own suppression and the area-under-fire estimate (the suppression model), footsteps (hearing of steps), and smoke and foliage noise (perception noise). Each has a reserved slot in the input that is zero until its field exists, so a checkpoint keeps its shape when the field arrives. The network is trained again from the start when a waiting field joins, because a zero input teaches nothing.

**Cost per step.** The area set is 20 rows of 15 values. One attention layer over 20 rows is about 20 x 20 x 64 multiply-adds for the scores and the same for the values, so near 100,000 per bot per decision. The entity set is 25 rows, about the same. The MLP stays at 128 units. In total the network grows from about 150,000 to about 250,000 parameters, still far inside "a few million", and the work per decision is about 1 million multiply-adds, below the budget of the 16-bot inference measurement. The static area features come from a cache built once per region. Only the dynamic features are computed each step.

### Action space

The action is factored into heads. Each head is a categorical choice. A mask removes only choices that are impossible, never choices that are poor tactics.

| Head | Choices | Mask |
|---|---|---|
| Move | stop, follow the goal's path, one of the 8 nearby areas | areas not connected |
| Speed | walk, run, sprint | sprint, with no stamina left (and always, until the environment reports stamina) |
| Stance | stand, crouch, prone. A bot that lies down crawls, whatever speed is chosen | prone: a sprint chosen, or no plugged level 0 |
| Aim | none, one of the 4 enemy slots (the last known position if not seen), the goal point, the move direction, the weapon cache of the stage | empty slots, no standing cache |
| Fire | no, yes | round not in play; a `func_weapon_lower` zone (defined, never set until the simulator has such zones); and, as a pair mask with the heads chosen in order, a sprint chosen (`allow_sprint_shoot` is 0) |
| Primitive | none, pie a corner, peek, each to the left or the right, at the aim point. There is no strafe-and-shoot order: level 0 chooses its own path at every step, so it can sidestep without one | no aim point, or prone chosen (a prone player cannot lean) |
| Primitive hold | 0.4, 1, 2, 4 seconds (part of the "same primitive" test, so a repeated order does not reset it) | no primitive |
| Reload | no, yes | gun full, or no magazine with rounds. The simulator plays TUG, whose weapons set `allow_reload_sprint 1`: a reload pressed in a sprint runs, at 216 units per second (0.75 of the sprint speed, as in every reload). Under the stock theaters (no such key) it is dropped and the sprint goes on. |
| Throw | none, frag, smoke, flash, a launcher round, a charge (C4, IED), a molotov, an AN-M14, each at an enemy slot's area, a nearby area or the weapon cache of the stage. With `Level1Config.contract` on, it also carries out the utility order of level 2. | none held, throw table refuses, or switch off. With the contract on, there is no reserve mask. |
| Fire mode (contract switch) | the weapon's own, semi, burst. Level 1 picks it, because it is an order field that level 0 reads and trains with; level 0 has no output for it. Fully automatic is no choice: a gun that has it fires so in its own mode | a mode the gun does not have, or has as its only one; everything but the weapon's own without a plugged level 0 |
| Bipod (contract switch) | fold it, or put it down and keep it down. While the order stands, the bot stays where the bipod is down or can go down | no bipod weapon in hand, or no plugged level 0 |
| Charge (contract switch) | nothing, set off the own charge (C4, IED), plant a C4 on the surface close by, or take the lying charge back. One head, because each needs the hands; to plant and to take back win over the move, the aim, the fire and the throw. A bot in training waits while the blast would reach it (`Level1Config.charge_hold`) | set off and take back: no own charge lies. Plant: no C4 in the kit, or no surface within reach. All: charges are off |
| Pickup (contract switch, reserved) | none, or one of the 4 known-item slots | empty slots |
| Kit (contract switch, reserved; asked at the first spawn, at a death and at a ready resupply, not at 10 Hz) | a pointer over candidate item rows for one slot kind at a time | items the class does not allow, items that cost more than the budget left |

**Urgency (owner rule).** With `Level1Config.urgency` on and the contract off, level 1's action includes an urgency for each order it gives (an Urgency head: 0, 0.5 or 1, no mask, no reward term). The value does not reach level 0 (`IntentArrays.urgency` stays None), with the contract on or off: level 0 grades nothing on urgency. The scripted level-1 policy sends 0.5 for every order. No exam has a pass rule for it. With both switches off, the action and every output are as without the head. With `Level1Config.contract` on, the Urgency head is gone: level 2 sets the urgency of each order (0, 0.5 or 1) as an input to level 1, and it sets the price of time in the reward (below). Level 1 does not send it to level 0. The field tables are in [`level-contract.md`](level-contract.md).

**Level 0 carries out the order (layering rule, `SPEC.md` principle 6).** Level 0 gets the order of each head as its input: move point, speed, stance, aim, fire, primitive with its hold (0.4, 1, 2 or 4 seconds), reload, throw and pickup. Each level-0 term grades one of them, and level 1 is scored on outcomes only (damage, deaths, time, objective). Where two heads of the order conflict, or an action is still under way when a new order arrives, level 0 applies one fixed rule for each case. Level 1 sees the rule that was applied as a flag (kept, changed, dropped) and as a one-hot row id in its observation. Level 0's learned output reaches the game through the same motor as at level 0 (`jaxmotor`), so the frozen policy plays the same in training, under level 1 and in the engine. Level 0 decides once per 0.1 s for each bot (staggered over the engine ticks live), and the motor applies the held output on every engine tick, synchronously. Levels 1 and 2 run asynchronously and do not share the tick budget. An order takes effect at the first level-0 step at or after the order latency (`Level1Config.order_latency`, 0.0625 s by default). A 64 Hz level 0 is a separate measured issue. With `Level1Config.contract` on, level 0 gets no urgency from level 1. The simulator sprint is built: the sprint test is above 170, `MAX_SPEED` is 288 and reachable only on a sprint order, and a crouch after a sprint gives the slide. **Built** behind `Level1Config.heads`: the masks (fire, hold, pickup) and the `primitive_hold` head. **Built** behind `Level1Config.level0_state`: level 0's state in level 1's observation (the pickup status and the throw under way stay constant until the pickup order and a learned level 0 exist). **Pending:** the order input, the interface with `order_latency`, and level 1's sprint choice (masked until stamina is modelled) are not built yet. The level-0 trainer with `orders` on trains on exactly this input and decode: `level0io.level0_features` (one builder, called by the trainer and by the level-0 hook) and `level0io.action_intents`; the route, the target's fields, the knobs and the switches that add them are not in it.

Level 1 decides every 0.1 game seconds (`DECISION_STEP`). Level 0 holds the last intent between decisions. The decision noise knob (item 10) delays each new intent, as it does at level 0.

The automatic tactical reload rule stays for the scripted level-1 policy. A learned level 1 sends `reload` instead, and the rule is off for its bots. The empty reload still starts when an empty gun clicks, as in the game.

## Rewards

Each bot gets a reward at each decision step. Every term is an outcome.

| Term | Weight at the start | Meaning |
|---|---|---|
| Damage dealt to enemies | +1.0 per 100 health | A kill counts 100 while the cores have no health below 100. |
| Damage taken | -1.0 per 100 health | A death counts the health the bot had left, so a bot hit for 60 and then killed loses 100 in all. |
| Goal done | +2.0, once | The goal table above. A hold pays at the episode end. |
| Time | -0.01 per game second. With `Level1Config.contract` on: -0.01 * (1 + 9u), with u the urgency of the order (0, 0.5 or 1) | Until the goal is done. With the contract on, a death with the goal undone adds the discounted time cost once, up to the respawn in the respawn stage and up to the episode cut otherwise. |
| Utility done (only with `Level1Config.contract` on) | +0.5, once | The ordered item lands in nav area Y before the 10 s deadline. A charge: its blast kills in Y, before 30 s. |
| Damage to teammates | -1.0 per 100 health | The same as damage taken by the own team. |

The weights are values in the run configuration. A change of weight is logged with the run. Friendly fire is a cost in the reward, the same as other damage. It is not a zero target, and no exam sets a limit on it.

In the many-v-many stages, each bot gets its own terms plus a share of its team's damage terms. The share is a fixed configuration value, 0.5 at the start. It is the mean of the damage terms of the bot's living teammates (not the bot itself, not dead teammates). `Rewards.share_mode` can limit it to teammates in the bot's own fight (`local`): a living teammate within `share_radius` (1500 units at the start), or one that sees or is seen by the bot, or one that sees an enemy the bot sees, from the simulator's true positions and sight. `none` shares nothing. The default is `local`, by the operator's decision; `team` and `none` stay as options. `mapgen.sim.level1team` is that measurement: a seat-swapped team exam of a policy trained under one mode, with three metrics: the win rate; the trade share (the share of the team's deaths to an enemy after which that enemy dies to a teammate within a window, 5 s at the start); and the hang-back share (the share of the time a bot is behind its teammates, relative to the enemies in contact, while a teammate is in contact and it is not). The time term and the goal bonus are each bot's own and are not shared. The OpenAI Five "team spirit" ramp of Part 10 is for level 2, so level 1 does not ramp it.

These are starting values. Section 5 of [`level-contract.md`](level-contract.md) gives the reasons for the time term and the death charge.

In the respawn stage, each life is a part of the episode. A death ends the life's terms, and the respawned bot starts a new life with the same goal.

No reward term counts cover, stance, primitives, reloads, throws, shots fired or sight lines.

The value head reads when the training round ends (`Observation.round_left`), because the goal is paid at that moment. No policy head reads it: a player sees only the clock of the stage, and a training round is a cut out of a longer one. With `Level1Config.team_critic` on, the value head may also read `Observation.team_truth` in training: the true alive flag, health and position of both teams. The policy heads never get it, and `team_truth` is a host-only field. Play and the exams run the network with zeros in its place, so a saved policy plays without the input. The one exception is the setup-value measurement (`level1setupvalue.step_zero_value`), which reads the value at step 0 with the true team state on purpose, so its setup advantage is the critic's, not a deployable value's. This is a training aid for the value, not a reward term, and nothing in it reads the round result.

## Start of the training

There is no warm start. The first stage starts from the initialized network, and each later stage starts from the result of the stage before it. The scripted level-1 policy is a benchmark of the exams and the opponent of some training rounds, not a teacher. The run refuses the configuration keys of the old warm start by name. The training keeps an entropy floor on the throw head, so that the head does not settle on "none".

The throw head also holds the launcher shot, as its last kind after frag, smoke and flash. A launcher choice names a target (an enemy slot, a nearby area or the weapon cache) and is a shot at that area, not a throw: it flies with the launcher's own spread and drop, so it needs no throw table. The order also aims at its target and fires, whatever the aim and fire heads chose. A learned level 0 carries it out itself: it takes the launcher out, aims with its own view, fires and puts it away (`mapgen.sim.level0launcher`). An order that ends before the shot puts the launcher away unfired. It is open only when the bot holds a round and the target exists and is known. Range, cover and the worth of a scarce round with a slow reload are not masked: the policy learns them from damage and kills, and nothing pays for the choice itself. The head has no launcher choices open when the stage's `launcher` switch is off, because no kit then holds a round.

## Exams

Each stage has one exam. It runs with the stage's switches, on hold-out maps only.

### The opponent and the win

The benchmark is the scripted level-1 policy with the default `SkillParams`, on the same frozen level 0. It only moves to the area of its goal. The benchmark is frozen for the whole curriculum. The field tables of the order that level 1 gets are in [`level-contract.md`](level-contract.md).

A side wins an episode when its goal is done and the other side's goal is not, by the goal table above. An episode where both or neither goal is done is a draw. A draw counts as half a win.

### Pass rules

A stage passes when all of these are true:

1. At every skill setting, the win rate against the benchmark is at least 55%, and the lower end of its 95% Wilson interval is over 50%. Each setting plays at least 2,000 episodes, with the learner on each side in half.
2. At every skill setting, the win rate is at least 5 points above that of the initialized policy.
3. The Elo of the checkpoint is at least 100 over the initialized policy, and not more than 25 under the best earlier checkpoint of the stage.
4. From low to mid to high skill, the win rate never falls by more than 2 points.
5. At every skill setting, the exchange ratio (damage dealt over damage taken) is at least the benchmark's at the same setting. This outcome rule is the "sensible style" check of Part 10 item 6.
6. At every server-settings sweep point, the win rate is at least 50%, and not more than 10 points under the win rate at the centre of the ranges.
7. `mapgen sim infer-bench` on the checkpoint, for 16 bots with the three loops running together on 2 CPU threads, gives a level-0 p99 under 2 ms per tick, a level-1 p99 within 100 ms and a level-2 p99 within 1 s.
8. With `Level1Config.contract` on, in the progress-under-fire cell: the path progress at u = 1 is higher than at u = 0, and the lower end of the 95% bootstrap interval of the difference (2,000 resamples, fixed seed) is above 0. Also, at u = 1 the goal-done rate is at least the benchmark's. The damage for each urgency is reported, not graded.

### Seat-swapped pairs

Every setup (region, starts, goals, seed) is played twice, with the two policies swapping seats and goals. Win rates, Elo and the league's record count the pair, so a lopsided setup gives neither policy an edge. A policy keeps its skill setting in both games.

### Skill settings

The settings are low, mid, high and mixed, as in the level-0 exam. Low, mid and high set every knob of the learner's bots to the worst end, the middle and the best end of the training range. Mixed samples each knob for each bot. The benchmark's bots stay at mid.

The exam also reports the exam observations (below) at each setting. They are information, not pass rules.

### Server-settings sweeps

The exam sweeps the item-11 settings that level 1 sees: the damage factor for teammates (`mp_friendlyfire_damage`), the respawn delay and the resupply delay and penalty. The respawn and resupply settings apply to the respawn stage only. Each numeric setting plays the low end, the centre and the high end of its range. Each switch plays on and off. The other settings stay at the centre.

Two rule checks apply at the sweep points:

- With a longer resupply delay, resupplies per life do not rise.
- The teammate damage is reported. It is not a pass rule, because friendly fire is not a zero target.

### Elo

Each stage keeps a pool: the initialized policy, the scripted benchmark and the last 8 checkpoints of the stage. Each new checkpoint plays 200 episodes against each pool member on the hold-out maps. A Bradley-Terry fit gives the ratings, with the scripted benchmark fixed at 1000. The fit comes from a maintained library, chosen in the implementation issue. The episodes are seeded, so the ratings are deterministic.

### Training opponents: the league

The exam above never changes. Training uses the same pool as the exam's Elo (the initialized policy, the scripted benchmark and the last 8 checkpoints of the stage) as a league of opponents. Each training episode draws one opponent:

| Opponent | Share (config values, tunable by the sweep) |
|---|---|
| The current policy (self-play) | 50% |
| A past checkpoint of the stage | 30% |
| The scripted benchmark | 20% |

A past checkpoint is drawn with a weight of `(1 - win rate)` squared, plus a small floor: the checkpoints that the current policy beats least play most (prioritised fictitious self-play). The initialized policy stays in the pool for the whole stage and is a past opponent like the checkpoints; with no checkpoint yet, it takes the whole past share. Both sides of a self-play episode learn only from their own outcomes: damage, deaths, the goal's result and time. The league adds no reward term and no tactic reward. A bot that avoids fire does so because being hit costs it.

The league cannot move the goalposts: a stage passes only on the exam rules, against the frozen scripted benchmark and the Elo rule "not more than 25 under the best earlier checkpoint". The dashboard shows the win rate of the current policy against each pool member over time, so cycling is visible.

The parameters of the pool stay on the GPU for opponent play. `mapgen.sim.league.fits_budget` checks that the pool's parameters (the initialized policy, 8 checkpoints, the latest and the learner's copy) fit a set budget.

## When a stage ends

The pass rules are a minimum, not the stop. This is the owner's stage-completion rule, the same for every level:

- A stage keeps training until its hold-out exam plateaus. A plateau is no improvement beyond a noise band over the last K checkpoints. The band is the exam's own run-to-run spread. K is 4 unless the stage declares another value.
- A stage advances when it has passed and plateaued, or when it reaches its step cap. A capped stage records "capped, not plateaued". A stage that plateaus without passing does not advance.
- The result of a stage is its best hold-out checkpoint, not its last one. The next stage starts from that checkpoint.
- The run folder records for each stage: passed or not, plateaued or not, the plateau window (its first and last checkpoint), whether the step cap was reached, and the best checkpoint.

The mechanism is the shared curriculum definition of the level-0 work (#1595). The level-1 stages are declared in it with their switches, replay fields, two metrics (win rate and exchange ratio against the scripted benchmark, `level1exam.stage_exam`) and a rule on each: a win rate of at least 0.55 and an exchange ratio at least the benchmark's (pass rules 1 and 5 at mid skill). The level-1 trainer runs each stage to its number of iterations (`mapgen.sim.level1run`) and starts the next one from its last checkpoint (`mapgen.sim.level1handover`). It has no plateau rule and no exam between the stages yet, so it cannot choose the best checkpoint.

## Dashboard fields

Each stage declares its metrics and its replay fields, so the dashboard shows a new stage with no change. The level-1 stages declare their replay fields, the win rate and the exchange ratio; the other metrics below are not declared yet, and the dashboard does not show level-1 runs.

### Metrics

All stages will declare these:

- The win rate against the benchmark, by side and by skill setting.
- Elo.
- The return per episode.
- The goal success rate, by goal (move to, take, hold, leave).
- Damage dealt and taken per episode, the exchange ratio, and kills per death.
- Time to the goal.
- Rounds fired per kill.
- The intent error: the path error and the aim error of level 0 under level-1 intents. A diagnostic with an alert (over the level-0 exam limits, or up more than 25% between checkpoints), never a reward or a pass rule.
- The stage state: passed, plateaued, capped, and the best checkpoint.

The many-v-many stages add teammate damage by cause (`weapon`, `explosive`) and the team size. The respawn stage adds lives per episode, resupplies per life and the kit chosen at each spawn and resupply.

### Exam observations

The exam observations put names on what the bots did. They are information only. They are never a pass rule, a reward term, an action name or a goal name. Each one is counted from the exam episodes:

| Observation | What the exam counts |
|---|---|
| Engage | The share of seen enemies that the bot fired at within 2 game seconds. |
| Take cover | How often the bot left the shooter's sight within 2 game seconds of taking damage. |
| Reload timing | The share of reloads started with an enemy in sight. |
| Grenades | Throws per episode, and damage per throw. |
| Suppression response | Time spent suppressed, and how often the bot left the shooter's sight while suppressed. |
| Clear a room | For take goals: enemies killed in X before X was taken, and damage taken on the way. |
| Hold an angle | For hold goals: the share of enemies that entered the bot's sight that it saw before they saw it. |
| Peeks | The peek rate per minute, and the time in enemy sight per episode. |
| Exposure | Seconds in enemy sight per episode, and their share of the bot's living seconds. |
| Misses | Rounds fired (from the shot counter) and rounds that hit; the share that missed. |
| Grenade landing | Per throw: the share of the blast at the target and the seconds the grenade lay before the blast. |
| Intent error | The distance of the bot from level 0's route point and the angle of its view from the ordered aim point, with an alert (over the level-0 exam limits, or more than 25% over the earlier checkpoint). |
| Progress under fire (contract switch, reserved) | A take or move route crosses the sight line of one shooting opponent, at u = 0 and u = 1. The path progress in the first 10 s, the goal-done rate and the damage taken. Rule 8 grades the first two. |
| Utility orders (contract switch) | A take goal on X with a utility order on X, of each kind that the stage turns on, against a scripted holder. The share of utility orders done, the mean and median time to done, and the count of failed orders: no item of the kind when the order arrived, or done too late. No pass rule reads it. |
| Explosive share (contract switch, reserved) | The share of kits with explosives, for each class. |
| Repeated pickup (contract switch, reserved) | Pickup orders within the search radius of the same bot's `not found` spot in the last 30 s with no sighting since. |

### Replay fields

The replay fields are a subset of the re-simulation list of the dashboard design.

| Field | L1 1v1 | L1 many-v-many | With respawns |
|---|---|---|---|
| position, stance, speed, view | yes | yes | yes |
| health, alive or dead | yes | yes | yes |
| weapon, magazine, ammo estimate, grenades by kind | yes | yes | yes |
| suppression | yes | yes | yes |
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
2. Suppression follows the mechanics inventory: it comes in before policy training, and the level-1 stages need the suppression model first (#1188). Accepted as proposed.
3. Training uses regions of the 13 stock maps' simulator maps, not flat micro-maps. The held-out calibration maps stay out of training. Micro-maps are used at most for the first warm-up steps. Generated maps join later.
4. `reload` is a primitive whose timing is learned. The automatic tactical reload stays only for scripted bots. Accepted as proposed.
5. The reward weights, the team share of 0.5 and the pass numbers (55%, 5 points, 100 Elo, 2 and 10 points) are starting values. They are not from the corpus. Accepted as proposed.

The owner answered these cases in the second part of the review (2026-12-08):

6. Goals are area outcomes only: move to, take, hold or leave an area. There is no "clear room" goal, and no room is defined as a radius of nav areas. "Hold an angle" became the goal "hold X".
7. The seven named skills are not stage content. They appear only as exam observations on the dashboard, as information.
8. The same slip is fixed in the scenario setup (the 1v1 goal pairs), the warm start (it had no `CLEAR_ROOM` in its episodes; there is no warm start now), the exam's win rule and pass rules (the peek-rate style rule became an exam observation, and the exchange-ratio rule replaced it), the missing-fields table and the dashboard fields.

The owner approved the rest of the design as written (2026-12-08).

## Second gun

The `secondary_gun` switch is off by default. It needs combat. Each pistol needs a damage curve and a penetration power in the theater values. If a pistol has no such rows, the switch is refused, and the error names the pistol. With it on, each bot carries a second gun beside its primary: the pistol that the buy order of its class kit names (`kits.secondary_of`). The pistol has its own magazines and ammunition. A bot whose kit has no secondary cannot switch.

A bot carries a list of guns, in the order of the slots. A switch puts the gun in hand back in the list and takes another one. The order of level 1 is yes or no, and yes takes the next gun of the list. A reload under way stops, and each gun keeps its rounds. The new gun waits before it fires. The wait is the holster time of the gun put away plus the draw time of the gun taken. A gun not yet racked takes its rack time as the draw. A spawn, a respawn and a resupply fill every gun and put the first gun of the list in hand.

The holster time of each gun is the length of the holster sequence of its view model. For the eight guns with a measured holster, the two are equal: 0.5588 s for `weapon_m4a1`, `weapon_akm`, `weapon_mp5`, `weapon_m14` and `weapon_m590`, 0.6875 s for `weapon_rpk`, and 0.4571 s for `weapon_m9` and `weapon_makarov`. A weapon with no holster time takes that of its `STAND_INS` weapon, and the calibration report marks it `stand-in` in `kits.holsters`. No gun of the kits needs this today. The pistols `weapon_m9` and `weapon_makarov` play with their own measured reload, rack and draw times. The engagement reads the request from `switch_weapon` in the core state.

With `heads` on, the switch head of level 1 asks for another gun (`level1heads`, head `switch`). The head points at a row of `Observation.gun_rows`, or says "keep". The mask removes the empty rows and the gun in hand. If `heads` and `secondary_gun` are both on, the network has the head. Otherwise it has no switch head. The order goes to level 0 as `HeadOrders.switch_to`, the place of the gun in the bot's gun list (-1 keeps the gun). Level 0 passes it on, and the engagement reads it as a request for one tick.
