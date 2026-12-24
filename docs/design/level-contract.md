# The level-2 to level-1 contract

**Status: approved design (2026-12-13). Built so far: the level-2 order (section 1: goal kind, urgency, route, watch and utility heads), the order input of level 1 (section 1, the goal row and the utility row in the observation of level 1), the reserved columns, the level-1 network that reads them (the goal, utility and reserved rows, and the goal and waypoint areas in the area set), the goal and utility status that level 2 gets, the `kit` report event with level 2's utility mask on it (section 2), the sighting events of section 2 with the known-enemy tokens of level 2, and the informative-death diagnostic of the level-2 exam (section 6), the urgency price with the death time charge (section 5) and the progress-under-fire cell (section 6), behind `Level1Config.contract`.** Each part is added behind the switches below, in the order of the split. The test file in section 7 is planned. Tests 2 and 3 of section 7 are in `tests/sim/test_level2_status.py` for now, on the fixture map.

This page lists the fields that pass between level 2 (the team commander) and level 1 (the bot policy). It also lists the loadout and dropped-item fields of level 1. The other design pages cite it: [`level-2-curriculum.md`](level-2-curriculum.md) and [`level-1-curriculum.md`](level-1-curriculum.md). `SPEC.md` does not change.

Level 2 always follows this contract. The part of level 1 is behind `Level1Config.contract`, which is on by default. The drop movement of section 4 is also behind `Features.drop_settle`, which is off by default.

## What the code does today

The first item is a change that the contract already made. The others are facts that the sections below build on:

- The posture path of level 2 is gone. Level 2 has no other order encoding.
- Nothing from level 2 sets the urgency of level 1.
- `sees_enemy` is a latch. `seen_enemy` is set at the first sight in the round and never cleared. It holds no position.
- `_allowed_utility` checks the true item count of each bot.
- `jaxdrops.py` turns the held gun and the grenades of a dead bot into items at the death position. A pickup takes the item the use search finds from the eye and view. A grenade item has a count and a kind. With `Features.drops` on, the engagement hook (`JaxEngagement`) plays the drops and the pickups: the use press is `use_press` in the core state, the view is level 0's view after the turn limits, and an item hidden from the eye by the area sight test is not found. The level-1 respawn stage and every level-2 stage turn `drops` on in their tables, but an environment plays drops only with its `contract` switch, so every config without it gives the same output as before. Level 1 feeds each bot's item memory with the items it sees by the area sight table of the explosives hook, the eye's line through smoke and flash blindness included (`Level1Env._sees_points`); a stage without explosives uses the area table alone.

## 1. The order: level 2 to level 1

Level 2 gives one order to each bot.

| Field | Type | Source in level 2 | Meaning to level 1 |
|---|---|---|---|
| `goal_kind` | none, move, take, hold, leave | The goal-kind head. It replaces the posture head. | The four goals of `level-1-curriculum.md`. |
| `goal_area` | nav area | The candidate-area pointer (`level-2-curriculum.md`, Candidate areas). | The area X. Level 1 sees a row of the area set, never an id. |
| `urgency` | 0, 0.5 or 1 | The urgency head. | The price of time against the bot's own safety (section 5). It is an input and a time price of level 1 only. Level 1 does not pass it to level 0. |
| `route` | `ROUTE_WIDTH` areas, padded with -1 | The route head: the waypoints of R. With no R, the shortest nav path to X. | Level 1 sees the next 3 waypoints (section 1.2). It is an input, not a rule. |
| `watch` and `has_watch` | a point (3 values) and a flag | The watch head: none, a group (the centre of the goal area of that group), or an area of the candidate set (its centre). The mask allows only groups with an order and areas of the map. | An input that level 1 may use. There is no default. With "none", `has_watch` is 0 and nothing fills the point. No reward or exam rule reads it. |
| `utility_kind` and `utility_area` | none, frag, smoke, launcher, flash, c4, fire (a molotov), incendiary (an AN-M14); nav area Y | The utility head. | A goal-like order row (section 1.3). |
| `class` | the stats of what the class allows | The class-mix head in the last stage. Before it, `scripted_mix`. | It applies at the next spawn of the bot (section 3.1). |
| `order_age` | seconds | The time since the order reached level 1. | A value in the goal row. |

The start time and the sync stay in level 2 (`depart_times`). Level 1 gets an order at its start time, after the `latency` knob. This holds for each goal kind and for the utility of the order. Until then the bot goes on with its last order, or stays if it has none, and it fights what it sees.

### 1.1 Ally rows in the observation of level 1

These rows are fixed now so that the shape of the input does not change later.

| Field | Source | Delivery |
|---|---|---|
| Ally velocity (3 values, divided by run speed; 0 when the ally died or came back to life between the two places it is taken from) | The own motion of the ally. | In sight: now. Otherwise from its last callout. 0 when its last place came from the tactical map, which shows no motion. |
| Ally goal area (a row pointer into the area set) or, with no goal, its next waypoint (relative) | The order of the ally, from this contract. | The team channel, with the share delay. |
| Ally class (stats) and the reported kit summary | The `kit` report event (section 2). | The team channel, with the share delay. |

Level 1's network reads places divided by 4,096 units. It reads the age of a kit report up to 120 s, divided by 120.

### 1.2 Routes

The route R of level 2 fills `route`. With no R, `route` is the shortest nav path from the area of the bot to X when the order arrives (`jaxskills`). Level 1 sees the next 3 waypoints ahead of its nearest point on the route. If the bot is more than `ROUTE_REJOIN` (512 units, a starting value) off the route, the 3 waypoints come from the shortest path to the next waypoint of the route. The route is never a reward term.

### 1.3 Utility as an order

The order is one goal-like row in the observation of level 1: the kind (one-hot), the relative centre of Y and the age of the order. The throw head of level 1 carries it out, that is, it chooses when and from where. With the switch on, `_commanded_attack` no longer writes the throw intent of level 0. The scripted stand-in keeps today's behaviour (throw at the next decision), so it stays a fair benchmark.

- Level 1 may throw anything that its kit holds. There is no reserve mask. If a bot throws its only smoke elsewhere, the order fails, and level 1 learns that from the outcome.
- Level 1 gets the reward `utility_done` (section 5).
- Level 2 sees `utility_status`. It is never graded on it.

### 1.4 The scripted stand-ins

- **Level 1:** move is `MOVE_TO`. Take is `FOLLOW_ROUTE` on the route of the order. Hold is `HOLD_ANGLE` at X, looking at `watch` when `has_watch` is 1, else the default look of the stage. Leave is `FALL_BACK`. It never uses `CLEAR_ROOM`. It ignores urgency.
- **Level 2:** `AttackCommander` gives take X, urgency 1, its `spread` route and watch none. `DefendCommander` gives hold X with urgency 0.5. In a counterattack, it gives take X with urgency 1. A scripted overwatch maps to the watch head only when it names a synced group. Otherwise watch is none.

### 1.5 Postures go

The posture table of level 2 is deleted. Room clearing, "engage every enemy", the 600-unit spread, "nearest first" and the "nearest other group" watch fallback are removed.

## 2. Status up: level 1 to level 2

Level 1 reports these fields for each bot.

| Field | Type | Set by | Delivery |
|---|---|---|---|
| `goal_status` | none, in progress, done, blocked | A fixed function of what the bot knows. It is a callout, not a choice. | It joins the `_snapshot` tuple. `report_delay` and `report_drop` apply as they do for `alive`, `area` and `position`. |
| `utility_status` | none, pending, done, failed | The same. | The same. |
| Sighting events | time, reporter, enemy position as the bot saw it | Each tick in which the bot first sees an enemy, or sees it again after it lost it. | A queue for each side. |
| `kit` report event | kit stats: explosives by kind (frag, smoke, launcher, flash, molotov, incendiary), engagement class, night vision goggles, armour | Each spawn, each resupply and each pickup that changes the kit. | One event and one loss draw, with two readers. Level 2 reads its kit view after `report_delay`. The level-1 ally rows of the teammates read it after the share delay of the team channel. |

**Status rules.** `goal_status` is the callout of the bot. It does not decide the reward.

- Move is done when the bot is in X.
- Take is done when the bot is in X and knows of no living enemy in X.
- Leave is done when the bot is not in X.
- Hold is never done. It stays in progress while the bot lives.
- Blocked means only "no nav path from the area of the bot to X on the map that the bot knows". It stays until level 2 gives another order.
- `alive` already reports a death.
- For a utility order, done means that the ordered item lands in nav area Y. Failed means that the bot holds no such item, or that `UTILITY_DEADLINE` (10 s, a starting value) passes.
- An order for a charge (`c4`) is done by its blast alone. A charge of the bot must explode where it would kill a standing player at the nearest point of Y or at its middle: within the killing distance of the theater's damage and with a line that the blast gets through. A charge that destroys the cache of Y does the order too. Laying or throwing a charge counts for nothing. The deadline is `CHARGE_DEADLINE` (30 s, a starting value), because the bot lays the charge, gets out of its blast and only then sets it off.

How the code applies these rules (planner decisions on the issue, which can change):

- Every bot knows the map before the round in full. So blocked means that the human walk graph has no path from the area of the bot to X. The check is made when the order arrives.
- An item lands where it goes off: the target area of the throw, or the area of the holder for a cooked grenade that goes off in the hand. The throw counts whoever asked for it. Until level 1 carries out utility orders, the commanded throw of level 2 stands in for level 1.

Operator decision: a bot knows of an enemy in X when it saw that enemy alive in X, and it has not seen that enemy die since. The sight is the sight that the simulator finds on each tick. A bot that sees an enemy die forgets it. The bot does not know of an enemy that it has not seen, even when that enemy is in X.

Implementation choices:

- A utility order that the stage or the map does not allow (the kind is off, or Y is not an area of the map) fails at once, like an order for an item that the bot does not hold.
- A bot calls out the kind of its utility order when it throws the item (`CommanderObs.thrown`), because a `kit` report does not tell a spent item. The callout ends when the bot gets its full kit again. It is delayed and lost like the status.
- A new order changes the status from the next tick. The commander gets that status `report_delay` seconds later.

**Sighting events replace the latch** when the switch is on. The bot queues each event at the tick it happens, with the position that the bot saw. The event arrives at `time + report_delay`. `report_drop` can lose it, with one draw for each event, seeded by seed, side and event index. Delivery reads nothing of the later state of the reporter, so a death after the sighting does not cancel the event. A queue also keeps a sighting that starts and ends between two decisions. The tokens "sees an enemy now" and "known enemy" of level 2 come from this queue. With the switch off, the latch stays.

**The utility mask of level 2** reads only the reported kit when the switch is on. `_allowed_utility` uses the last delivered `kit` report of the bot, never its true item count. A bot whose report was lost keeps its older report.

## 3. Loadouts

### 3.1 Game facts and their sources

| Fact | Value | Source | State |
|---|---|---|---|
| Squad slots and class templates | per team, in slot order | `class_limits.json`, `squads` (stock theater) | In code. The theater of the owner's servers is open (see below). |
| Item costs | per item | `class_limits.json`, `costs` | In code. |
| Supply budget | 120 for players, 35 for bots (the `gg2_supply` plugin overrides the engine's 120) | `server_checkpoint.cfg` and the plugin cvar `sm_supply_bot_tokens` (`class_limits.SUPPLY_BUDGET`, `BOT_PLUGIN_BUDGET`) | Interim. |
| Items that a class may buy | `allowed_items` per template | The theater report (`theater.TEMPLATE_FIELDS`) | Not yet in `class_limits.json`. |
| Resupply delay | 15 s | The checkpoint configuration (`jaxresupply.RESUPPLY_DELAY`) | In code. |
| A kit change waits for a respawn or a resupply | | `KitState` | In code. |
| Supply gain in a round | 0 | `game-mechanics.md` | Later. |

Three facts are open and need the operator: the live bot budget (which of `sm_supply_bot_tokens` and `mp_supply_token_bot_base` sets it), the theater that the checkpoint servers load, and when a kit change made in the zone applies. The values above stay interim until the operator answers.

### 3.2 Class handoff

Level 2 sets the class of each bot at each respawn, within `SquadLimits` (`clamp_mix`). It also chooses the kit (section 3.3). Level 1 sees the class as the stats of what it allows, never as a template id. A class change for a living bot waits for its respawn. A "carry" hint on the class order is decided later, from the explosive shares for each class that the level-1 exam reports.

### 3.3 The kit head

The kit head belongs to level 2. The page first gave the kit to level 1. The operator moved it on 2026-12-22 ([the decision](https://github.com/solidDoWant/insurgency-mapgen/issues/50#issuecomment-7960985928)), and the owner can move it back. It is a network of its own beside the commander's (`mapgen.sim.level2kits`), with its weights in every level-2 checkpoint. Only the last stage, `level2-kits`, asks and trains it. In the stages before it every kit is drawn.

- **Asked at:** the first spawn of the round. The death of the bot, for its next life. An order that sends the bot to the place where its side resupplies. The bot wears the kit at its next spawn or resupply, and keeps it in later lives until it is asked again.
- **Sees:** the bot's token, the mean of its living teammates' tokens (with their kit blocks when `kit_stats` is on), the mean of the known enemies, the context of the commander, and the supply points of the round. It never sees the kit of an enemy beyond the sighting events.
- **Class:** a pointer over the classes of its side, each the mean of what it may buy. A class with no free squad slot is masked. The bots choose one after the other, so two of them never take the last slot.
- **Slots:** one row for each weapon slot of the theater, with its capacity, how many places are filled and what goes there. No input says "primary" or "secondary". Gear changes the capacities, so a kit can have no primary slot, or two.
- **Budget:** the supply points of the round and the points left. The budget differs from round to round.
- **Output:** a pointer over items, or "done". Each item has its kind, its cost, its stats and the slot row that it fills, never an item id. The first choices are the gear that changes slots. After "done" the capacities are fixed, and the head fills them with guns, explosives, other gear and upgrades. A second "done" ends the kit.
- **Masks:** items that the class does not allow, items that find no free place in their slot, items that cost more than the points left, and explosives that the stage does not play (`mapgen.sim.kit_items`). `kit_draw.problems` checks each kit behind the mask.
- **Value:** its own. One decision lasts until the bot's next one, and its return is the reward of that time.

### 3.4 Resupply, rewards and reserved inputs

- Resupply is a choice of level 1 inside a goal. Level 1 needs a resupply-zone flag on each area row, and "seconds until my resupply is ready". Level 2 can still order a move to the zone. There is no new status.
- Rewards are outcomes only. No term counts a class, a kit, an item, a resupply or a kit change. The decision of the kit head is paid by the reward until the bot's next decision.
- These inputs are reserved when the contract is built. They are zero until each part is built: the resupply-zone flag, the resupply-ready seconds, the budget, a "kit change pending" flag, the allowed-item summary of the class, the ally kit fields of section 1.1, and the `kit` report event.

## 4. Dropped items and pickup

### 4.1 Known items in the observation of level 1

Level 1 sees up to 4 item slots, newest first and then nearest. Empty slots are padded and masked.

| Field | Source (`observation_sources`) | Meaning |
|---|---|---|
| `item_position` (relative, divided by 128) | `PERCEPTION` in sight, else `MEMORY` | Where the bot last saw the item. For an item that it saw fall, this is where it saw the owner die or swap, not where the item came to rest. |
| `item_seen_ago` | `MEMORY` | Seconds since the bot last saw the item. |
| `item_in_sight` | `PERCEPTION` | The sight test from the eye to the item. Concealment and smoke apply. |
| `item_kind` | `PERCEPTION` or `MEMORY` | Firearm or grenade. |
| `item_class` | `PERCEPTION` or `MEMORY` | For a firearm: the engagement class (one-hot) and the `LoadoutView` numbers. Never an item id. |
| `item_fill` | `MEMORY` | For a firearm: the estimated loaded share. It is exact for the own drop of the bot. For any other drop, it is the prior (the mean fill at death) less the rounds that the bot saw the owner fire since the last reload that it saw. It is clipped to [0, 1]. |
| `item_grenade_kind` and `item_count` | `PERCEPTION` or `MEMORY` | The grenade kind (one-hot). The count is exact for the own drop of the bot, else 1. |
| `item_not_found` | `MEMORY` | Set when level 0 reports "not found" for this slot. |

`item_known` marks a used slot. It is the mask of the padded slots. `observation_sources` gives one source for each field: `item_in_sight` is `PERCEPTION`, and every other item field is `MEMORY`, because a slot is a memory of the bot's own sightings. A grenade kind shows only for a grenade item, so a seen firearm has no grenade kind. Until the mean fill at death is measured from played rounds, the prior is 0.5 (`level1items.FILL_PRIOR`, a starting value).

With `live_grenades` the slots hold firearms alone: a dropped grenade is a row of the remembered explosives (`level1known`), alike to a live one. A slot is made only when the bot sees an item, or sees an agent die or swap a weapon. Teammates do not share item sightings, because no game channel carries them. This needs `grenade_kind` in `ItemTables` (one item for each kind held).

Two leak tests apply. If the test changes an item that the bot cannot see (kind, fill, count or settled position), the observation stays the same. If it moves an item that the bot sees, the observation changes. `UNMODELLED` does not grow.

### 4.2 The pickup head

Level 1 has a `pickup` head with the choices none, or one of the 4 slots. The mask removes empty slots, and a slot marked `not found`, because the decision that reads the mark removes that slot (section 4.3). The head chooses only which item. Through the order input of level 0, level 0 carries out "pick up the item at Y". It moves within `PICKUP_RANGE`, turns the view onto the item under the human turn limits, and presses use when the game's use search finds the item (`jaxdrops`: the view ray hits its box, or it is near and in front).

The use search is measured (`docs/design/game-mechanics.md`, "Drops and pickups"). A wall blocks it, and the simulator takes the wall mask from the caller.

`pickup_status` (none, under way, done, not found) is the own state of level 0 in the observation of level 1. It has no delay. Level 0 is graded with `pickup_done`. Its exam reports the time to pick up and the share of orders that end within the search limit. The conflict rules for a pickup are part of the single conflict table of the level-0 order design, with a pickup and throw row.

### 4.3 Items that move

This is behind `Features.drop_settle`. With it off, items stay at the death position, as now. With it on, the item rests at the drop point plus a displacement. The direction is downhill on the slope of the area, plus a spread (uniform on flat ground). The distance comes from the measured distribution for the kind and the slope. The item walks along the nav mesh and stops at its edge. Each drop has one seeded stream (seed, round, tick, agent, item).

The distribution is not measured yet. The switch stays off until it is, and no placeholder is trained on.

- The observation keeps the place where the bot saw the item fall, until the bot sees the item again.
- If the item is not in range at Y, level 0 sweeps its view over `SEARCH_RADIUS` around Y for at most `SEARCH_SECONDS` (2 s, a starting value). It picks up an item of the ordered kind if it finds one. Otherwise it ends the order with `not found`. `SEARCH_RADIUS` is the 95th percentile of the measured settle distance. Until then it is `PICKUP_RANGE`.
- `not found` marks the slot in the memory of level 1. The slot is removed at the next decision, unless the bot saw the item again. A sighting elsewhere updates the slot.
- "Repeated pickup at an empty spot" is a unit test and an exam observation. It is not a pass rule. The unit test: after `not found` with no new sighting, the slot is gone and the pickup mask has no slot at that point. The exam counts the pickup orders within `SEARCH_RADIUS` of the same bot's `not found` spot in the last 30 s with no sighting since.

### 4.4 Rewards and stages

- Level 1 gets no reward for a pickup. Level 0 is graded only on carrying out the order.
- With the contract on, the exam of a stage with drops reports `repeated_pickups` (`mapgen.sim.level1pickup`): `orders` is the number of pickup orders the learner's bots gave, and `repeated` is how many were within the search radius of the same bot's `not found` spot, at most 30 s after it, with no sighting of an item there since. No pass rule reads it. A stage with drops off reports only `not_measured`.
- `drops` is off in L1 1v1 and L1 many-v-many. It is on in L1 many-v-many with respawns, and `drop_settle` joins there once it is measured. Level 0 passes the exam of its pickup order first, in a level-0 stage with `drops` on. `drops` is on in every level-2 stage from L2-a, to match the frozen level 1.

## 5. Rewards and urgency

- Level 1 gets its goal reward, its team share (today the share in `level-1-curriculum.md`; the local share is pending) and `utility_done`. The round result is for level 2 only. The reward of level 2 does not change.
- `utility_done` is +0.5, paid once, when the utility order is done (the status rules above) within its deadline. No term grades when or from where the bot throws.
- Urgency is the price of time. The time term is `w_time(u) = -0.01 * (1 + 9u)` per game second: -0.01 at u = 0, -0.055 at 0.5 and -0.1 at 1. At u = 1, 10 s saved is worth 100 health. The damage and goal weights do not change with urgency. These are starting values.
- Death does not stop the clock. A death with the goal undone adds, once, the discounted time cost from the death to the end of the time that the bot would have paid for. The cost is `w_time(u)` times the sum of `gamma^k` over those steps. Without respawns, the end is the episode cut. In the respawn stage, the end is the respawn of the bot, because the new life pays the time itself and a charge to the cut would count that time twice. So a death is never cheaper than living without progress.
- The two tables use different units. Level 2 values an objective as 20 lives (+1 against 0.05). Level 1 values a goal as 2 lives of health. Goals are smaller than objectives, so the tables do not conflict. Urgency is the link, and no weight of one table reads the other.

## 6. Exam rules

**Progress under fire (level 1).** A take or move goal has a route that crosses the sight line of one shooting scripted opponent. In the built cell (`mapgen.sim.level1progress`), the opponent holds X and shoots on sight. The route ends in X, so it enters the sight line of the opponent. The cell plays at u = 0 and u = 1 with the same seeds and seat swaps. A bot that dies counts its progress from the area where it died. It measures the path progress toward X in the first 10 s (divided by the path length), the goal-done rate and the damage taken.

- U1: the progress at u = 1 is higher than at u = 0. The lower end of the 95% bootstrap interval of the difference (2,000 resamples, fixed seed) is above 0.
- U2 (no refusal): at u = 1, the goal-done rate is at least that of the scripted benchmark.
- The damage for each urgency is reported, not graded.

**Utility orders (level 1).** The exam reports the share of utility orders that are done and the time to done. No pass rule uses them.

**Loadout (level 1).** The exam reports the explosive share for each class. The exam of the pickup reports the repeated-pickup count of section 4.3.

**Deaths and reports (level 2).** For each own death at time `t_d`, the death is informative when a sighting event of the dead bot from `[t_d - 3 s, t_d]` reached the commander after `t_d`. The exam reports both death counts, and the chance of an objective within 60 s after each, with bootstrap intervals. This is a diagnostic and not a rule. If informative deaths never appear, or never come before more objectives, check in this order:

1. Zero events arrive after a death. The report path is broken (see the test in section 7).
2. U2 fails. Level 1 refuses high urgency.
3. The team-spirit value is below 1, or the value error is high at the decisions just after a sighting.

**Credit numbers.** These checks only make the trade possible. No reward, order or scripted behaviour pays for scouting. The discount is 0.995 per game second, with a half-life of about 138 s. An objective 60 s later is worth 0.74 at the decision, and one 120 s later is worth 0.55. At a team-spirit value of 1, spending a life (0.05) pays when it raises the chance of an objective 60 s later by more than 6.8 points (9.1 at 120 s). At 0.2, the break-even is about 34 points. GAE (lambda 0.95, 1 s re-plan) halves the eligibility in about 12 decisions. A gap of 60 s is carried by the value function, which needs the sighting in the observation.

## 7. Contract test

`tests/sim/test_level_contract.py` uses a micro-map built in code, both switches on, and the scripted stand-in for level 1:

1. For each goal kind, u in {0, 1}, with and without a route, with and without a watch: the observation of level 1 holds exactly the kind, the area row, the urgency, the next 3 waypoints and the watch point. With watch none, `has_watch` is 0. The order of level 0 holds no urgency.
2. `goal_status` reaches the commander as in progress and then done (move, take, leave) after exactly `report_delay`. A hold stays in progress. An order to an area with no known path reports blocked.
3. A utility order reaches the observation of level 1, the bot throws, and `utility_status` done comes back when the item lands in Y. With no item held, it is failed.
4. The utility mask reads the reported kit. A bot whose true kit holds a smoke but whose delivered report says none gets no smoke order, and the reverse.
5. A report survives death. Bot A sees an enemy at t0 and dies at t0 + 0.5 s, with `report_delay` 2 s and `report_drop` 0. At the first decision at or after t0 + 2 s, the known-enemy tokens of the commander hold that enemy at the seen position, with an age of about 2 s. With `report_drop` 1, nothing arrives.
6. Two runs with the same seed give the same bytes (a digest of orders, goals and rewards).
