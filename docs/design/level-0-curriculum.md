# The level-0 curriculum

This page says how level 0 is trained and judged. It names the skills, their order, what each stage pays for, what its exam checks, who the reference is and what a pass means. It is the design that the trainer, the stage environments and the exams follow. `docs/dev/sim-trainer.md` says how the code works. The contract between the levels is in [`level-contract.md`](level-contract.md), and the order input is in [`phase-4.md`](phase-4.md).

The owner decided the points below on the decision log (answers 1 to 13, 2026-12-17, with the stage split in answer 9). If a stage in the code differs from this page, the page is the target and the code is behind.

## What level 0 is graded on

Level 0 carries out an order from level 1. It sees its own state and the order, and nothing of level 1 or level 2. So each stage grades one thing: how well the order was carried out. A stage never grades a tactic.

Three rules follow from that.

1. **A stage is rewarded on what its exam gates.** Reward and exam grade the same outcome. A stage does not pay a term that its exam ignores. Its exam does not gate an outcome that the stage does not pay. The old setting paid hits alone to stages that gated reach. It is removed.
2. **Rewards are outcomes only.** The terms are the ones in the `OUTCOME_TERMS` tuple of `mapgen.sim.curriculum`. No stage pays a process term (path error, shots, exposure, dwell time).
3. **Carrying out an order can be rewarded.** An order can end with no hit and no arrival. A turn onto a point, a peek that was held and ended in cover, and a reload that finished are outcomes of an order. The reward pays each one once, at the step it happens.

## Skills, sources and aggregates

A **skill** is one thing that level 0 does for an order. A **skill source** is the unit that the trainer works with. It has four parts:

- an **episode sampler**, which draws the setup and the orders of one episode,
- the **outcome rewards** the episode pays,
- an **exam**, which plays held-out episodes and gives rule values,
- a **reference**, the scripted bot that the exam compares the learner with.

Each source gives **one verdict**: it passes or it does not. There is no verdict that pools many unrelated skills, because one failing rule among sixteen hides what the learner can do and what it cannot.

An **aggregate** is a stage that mixes the sources of its group. It trains on the pooled episodes and uses pooled rules. After it trains, the exams of the sources in its group run again on its best checkpoint (the retention check).

A stage trains one source, or one aggregate. While it trains, the trainer also **rehearses**: 0.25 of each batch comes from finished sources. These are the finished aggregates and the finished skills of the current group, at most about five sources.  The trainer already tracks the source of each episode in a batch and standardises the advantage for each source.

## The stages

Level 0 has ten stages. They run in this order, and each starts from the best checkpoint of the one before it.

| Stage | Kind | Setup | Reward | Exam rules |
|---|---|---|---|---|
| **M1** walk to an ordered point | skill | No gun and no target. Flat, slope, stairs and drop-edge routes in equal shares. The ordered gait. A follow-up order in 0.25 of the episodes. | Reaching the goal, the time (against the time the ordered gait needs), and the health lost to a fall. | For each terrain kind: reach rate, time and health lost. At least 1,024 episodes for each kind. |
| **M2** ladders | skill | Ladder routes only, on map regions and on ladder micro-maps. | As M1. | Reach rate, time and health lost on ladders. |
| **MA** movement | aggregate | Today's movement mix: routes with several terrain kinds, and follow-up orders. | As M1. | The pooled rules of M1 and M2. The exams of M1 and M2 run again. |
| **A1** turn onto an ordered point | skill | The bot holds its position. An aim order, fire off. The start view is drawn over the whole circle. The point is level, above or below. | Once, at the step the view first comes within the hit-box angle of the point, and the time to get there. | The share on the point within a time limit, and the time to get there. |
| **A2** fire on a static target | skill | An aim order and a fire order. A static target at full health, at every range. One magazine, no reload. Some episodes order hold fire. | The health removed. | Kill rate, time to first hit, by range and by weapon class. Rounds fired against a hold-fire order: none. |
| **A3** track a moving target and control recoil | skill | A moving target that needs several hits, at mid and long range. The target as the bot sees it (its position in sight, and an in-sight flag) and the bot's own recoil state. | The health removed. | Health removed for each second in sight, and the time to kill, by weapon class. |
| **AA** aim | aggregate | Every target kind, range and drawn weapon. Reload orders at a dry clip, and some tactical ones. Switch orders. Launchers stay a 0.25 mix. | The health removed. | Health removed per episode. An ordered reload done within the weapon's reload time. The exams of A1 to A3 run again. |
| **MS** move and shoot | aggregate of both groups | Movement and a target together. The move point follows the route, as in MA. | The health removed, reaching the goal and the time. | Reach rate, time and health removed. The exams of MA and AA run again. |
| **Positional** | single stage | A target hidden from the start, and an opening that sees it. Peek and pie-corner orders with a hold. The target fires back (`target_fires`). | The health removed, the health lost to the target's fire, the order carried out (once) and the first round fired against the order. | The order carried out, the health removed and the health lost. A peek is carried out: the watch point was in sight during the hold, and the bot was back in cover after it. A pie corner has no way back: it is carried out once the watch point was in sight for the hold. At most 1% of the orders not to fire are broken. |
| **Grenades** | single stage | One frag or smoke thrown from one area of a stock-map region to another. | The share of the blast's damage that reaches the target. | For each kind and geometry: the share of throws that go off near the target, and the mean distance of the blast. Both against the reference. |

Positional and grenades stay single stages (owner answer 9). Their exams are corrected so that they gate on the order carried out and on the outcome, not on a process measure. A stage page can show a measure that is not a rule. It does not gate and it does not rank.

### Falls

A fall is counted as **health lost** (owner answer 6). The simulator already takes the health that a fall costs (`falling: true`). Both the movement reward and the exam's fall rule read that number. The old rule called a bot fallen at a set depth below the route's point of the moment. It also charged a bot that walked down stairs faster than the route point. It is removed. A drop that costs 20 health costs 20. Stairs that cost no health cost nothing.

## References

The exam compares the learner with a scripted **reference**. Its arguments are the input types of level 0, `Level0Input` and `Order`, so the two have the same information by construction. The reference reads only what the learner reads: its own state, the ray ring and the order (`Level0Input` and `Order`). It never reads the whole route. It never reads the target's position out of the learner's sight. It never reads a visibility flag or any other field that the learner is not given. Suppose a reference needs one more input to reach its bar. Then the missing input is a finding about the contract. Report it. Do not add the input to the reference alone.

The test of this rule changes every other observation field and checks that the reference's actions do not change.

The movement reference is chosen by measurement (owner answer 7). Since the move point follows the route point by point, the route-walking bot and the order-walking bot are expected to agree. Agreement on each terrain kind, inside the noise of the exam, makes the order-walker the movement reference, because it reads only the order. A difference by kind is information that the order lacks. Then the order is fixed.

## The pass rule

A rule passes for a learner **not significantly worse than the reference** (owner answer 5):

`learner − reference ≥ −z × SE`

- **SE** is the standard error of the difference, from per-episode values. The difference is paired for the same episodes.
- **z** is set for each stage from its number of rules, so that a stage fails by noise alone in 5% of exams. Examples: 2.73 for 16 rules, 2.13 for 3 rules.
- Each rule declares a **resolution**, the smallest difference that matters (0.01 for a reach rate). A rule that cannot tell a difference of that size with the episodes it has is **not measured**. It neither passes nor fails, and a stage with a required rule that is not measured does not pass. For example, with 77 episodes and a reference that scores 1.0, one or two misses give "not measured": the exam cannot separate a real loss from noise.
- The same rule replaces the tolerance of the retention check. A finished source still passes on the new best checkpoint: its rules hold. There is no separate percentage.

In code, a shortfall inside the resolution passes. A shortfall above the resolution and inside `z` standard errors is "not measured". When an exam has no paired standard error, the code uses the binomial error of the two rates, moved half an episode toward the middle. A rule with a reference at 0 or 1 has a standard error of 0 under a plain binomial. The rule uses the declared resolution as a floor for the band, so the band is never 0.

A reference that scores below 0.05 or above 0.95 on a rate rule is a flaw in the reference, and the stage page says so.

### Advancing

A stage advances on **two passes in a row** (answer 5, with the trainer's plateau rule replaced). Every rule passes on two exams in a row, and the two exams use different seeds. A plateau that needs ten or more exams is no longer the way to leave a stage. A stage that reaches its step cap without two passes failed. The trainer's collapse rule still ends a collapsed stage.

## Hand-over between stages

| Item | Rule |
|---|---|
| Actor | Carried whole to the next stage. |
| Critic | New at every stage start. It reads a critic-only input that names the source: the episode's reward weights, which weigh the value of each reward term. It trains alone on rollouts of the carried actor until its explained variance stops rising. Only then does the actor update. A carried critic predicted a return that the new stage did not pay. |
| `log_std` | Reset at the first stage of each group (M1, A1). Carried within the group. This is a first rule with low confidence, and the hand-over test records what it does. |
| Reload output | Gone. The reload is applied from the order, so no stage resets it. |
| Rehearsal | 0.25 of the batch, drawn from the aggregates of finished groups and the finished skills of the current group, so at most about five sources. The advantage is standardised for each source. |
| Retention | The exam of the earlier skill, with the pass rule above. |
| Repairing one skill | Any skill stage can run from the final checkpoint with every other skill as rehearsal, followed by all exams. |
| Layout changes | For added input columns and removed outputs, a checkpoint loads with the new columns at zero. |
| Pinned checkpoint | Level 1 pins a checkpoint that passes every skill exam and every aggregate in one exam run. |

Each stage starts from the best checkpoint of the stage before it. The best checkpoint is the one with the largest rank (`docs/dev/sim-trainer.md`). When an aggregate ends, the exams of its group run again on its best checkpoint, and the aggregate passes only with them. The checkpoint file and the fingerprint beside it are the hand-over files.

## Later stages

Each of these joins once its mechanic or contract exists: carrying out a pickup order, launchers (the decided 0.25 mix stays inside aim and move-and-shoot until the aim group passes), crouch, sprint, jump and prone. Falls are not a stage. Whether to take a drop is a route choice, which belongs to level 1. At level 0 a fall is an outcome of walking and climbing, so M1 and M2 count the health it costs.

## What the page does not decide

These values are first values: the z values, the resolution of rules other than reach rates, the time limit of A1 and the share of follow-up orders. The first runs measure them. Change the page with each value that changes.
