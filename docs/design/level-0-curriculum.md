# The level-0 curriculum

This page says how level 0 is trained and judged: which skills it learns, in what order, what each stage pays for, what its exam checks, who the reference is, and when a stage has passed. It is the design that the trainer, the stage environments and the exams follow. `docs/dev/sim-trainer.md` says how the code works. The contract between the levels is in [`level-contract.md`](level-contract.md), and the order input is in [`phase-4.md`](phase-4.md).

The owner decided the points below on the decision log (answers 2, 5, 6, 7 and 9, 2026-12-17). Where a stage in the code differs from this page, the page is the target and the code is behind.

## What level 0 is graded on

Level 0 carries out an order from level 1. It sees its own state and the order, and nothing of level 1 or level 2. So each stage grades one thing: how well the order was carried out. A stage never grades a tactic.

Three rules follow from that.

1. **A stage is rewarded on what its exam gates.** A reward term and an exam rule that grade the same outcome are one thing seen twice. A stage does not pay a term that its exam ignores, and its exam does not gate an outcome that the stage does not pay. The old setting that paid hits alone to stages whose exam gated reach is removed.
2. **Rewards are outcomes only.** The terms are the ones in `curriculum.OUTCOME_TERMS`. No stage pays a process term (path error, shots, exposure, dwell time).
3. **An order with no hit and no arrival may be rewarded on being carried out.** A turn onto a point, a peek that was held and ended in cover, and a reload that finished are outcomes of an order. The reward pays them once, when they happen.

## Skills, sources and aggregates

A **skill** is one thing level 0 does when an order asks for it. A **skill source** is the unit that the trainer works with. It is four parts together:

- an **episode sampler**, which draws the setup and the orders of one episode;
- the **outcome rewards** the episode pays;
- an **exam**, which plays held-out episodes and gives rule values;
- a **reference**, the scripted bot that the exam compares the learner with.

Each source gives **one verdict**: it passes or it does not. There is no verdict that pools many unrelated skills, because one failing rule among sixteen hides what the learner can do and what it cannot.

An **aggregate** is a stage that mixes the sources of its group. It trains on the pooled episodes and has pooled rules. After it trains, the exams of the sources in its group run again on its best checkpoint (the retention check).

A stage trains one source, or one aggregate. While it trains, the trainer also **rehearses**: 0.25 of each batch comes from finished sources, drawn from the finished aggregates and the finished skills of the current group (at most about five sources at one time). The trainer already tracks the source of each episode in a batch and standardises the advantage for each source.

## The stages

Level 0 has ten stages. They run in this order, and each starts from the best checkpoint of the one before it.

| Stage | Kind | Setup | Reward | Exam rules |
|---|---|---|---|---|
| **M1** walk to an ordered point | skill | No gun and no target. Flat, slope, stairs and drop-edge routes in equal shares. The ordered gait. A follow-up order in 0.25 of the episodes. | Reaching the goal, the time (against the time the ordered gait needs), and the health lost to a fall. | For each terrain kind: reach rate, time and health lost. At least 1,024 episodes for each kind. |
| **M2** ladders | skill | Ladder routes only, on map regions and on ladder micro-maps. | As M1. | Reach rate, time and health lost on ladders. |
| **MA** movement | aggregate | The mix of M1 and M2. | As M1. | The pooled rules of M1 and M2. The exams of M1 and M2 run again. |
| **A1** turn onto an ordered point | skill | The bot holds its position. An aim order, fire off. The start view is drawn over the whole circle. The point is level, above or below. | Once, when the view first comes within the hit-box angle of the point, and the time to get there. | The share on the point within a time limit, and the time to get there. |
| **A2** fire on a static target | skill | An aim order and a fire order. A static target at full health, at every range. One magazine, no reload. Some episodes order hold fire. | The health removed. | Kill rate, time to first hit, by range and by weapon class. Rounds fired against a hold-fire order: none. |
| **A3** track a moving target and control recoil | skill | A moving target that needs several hits, at mid and long range. The target as the bot sees it, and the recoil state. | The health removed. | Health removed for each second in sight, and the time to kill, by weapon class. |
| **AA** aim | aggregate | Every target kind, range and drawn weapon. Reload orders when the clip is dry and some tactical ones. Switch orders. Launchers stay a 0.25 mix. | The health removed. | Health removed per episode. An ordered reload done within the weapon's reload time. The exams of A1 to A3 run again. |
| **MS** move and shoot | aggregate | Movement and a target together. The move point follows the route, as in MA. | The health removed, reaching the goal and the time. | Reach rate, time and health removed. The exams of MA and AA run again. |
| **Positional** | single stage | A target hidden from the start, and an opening that sees it. Peek and pie-corner orders with a hold. With `target_fires` on, the target fires back. | The health removed, and the health lost when the target fires back. | The order carried out (the watch point was in sight during the hold, and the bot was back in cover after it), the health removed, and the health lost. |
| **Grenades** | single stage | One frag or smoke thrown from one area of a stock-map region to another. | The share of the blast's damage that reaches the target. | For each kind and geometry: the share of throws that go off near the target, and the mean distance of the blast. Both against the reference. |

Positional and grenades stay single stages (owner answer 9). Their exams are corrected so that they gate on the order carried out and on the outcome, not on a process measure. A stage page may show a measure that is not a rule, but it does not gate and it does not rank.

### Falls

A fall is counted as **health lost** (owner answer 6). The simulator already takes the health that a fall costs (`falling: true`). Both the movement reward and the exam's fall rule read that number. The old rule counted a bot as fallen when it was a set depth below the route's point of the moment. It also charged a bot that walked down stairs faster than the route point. It is removed. A drop that costs 20 health costs 20. Stairs that cost no health cost nothing.

## References

The exam compares the learner with a scripted **reference**. The reference reads only what the learner reads: its own state, the ray ring and the order (`Level0Input` and `Order`). It never reads the whole route, the position of the target when the learner cannot see it, a visibility flag that the learner lacks, or any other field of the observation that the learner is not given. If a reference needs an input to reach its bar, the missing input is a finding about the contract, and it is reported. It is not added to the reference alone.

The test of this rule changes every other observation field and checks that the reference's actions do not change.

The movement reference is chosen by measurement (owner answer 7). Since the move point follows the route point by point, the route-walking bot and the order-walking bot should agree. When they agree on each terrain kind inside the noise of the exam, the order-walker becomes the movement reference, because it reads only the order. When they do not agree, the difference by kind is information that the order lacks, and the order is fixed.

## The pass rule

A rule passes when the learner is **not significantly worse than the reference** (owner answer 5):

`learner − reference ≥ −z × SE`

- **SE** is the standard error of the difference, from per-episode values. It is paired when the learner and the reference play the same episodes.
- **z** is set for each stage from its number of rules, so that the chance that a stage fails by noise alone is 5%. Examples: 2.73 for 16 rules, 2.13 for 3 rules.
- Each rule declares a **resolution**, the smallest difference that matters (0.01 for a reach rate). A rule that cannot tell a difference of that size with the episodes it has is **not measured**. It neither passes nor fails, and a stage with a required rule that is not measured does not pass. For example, with 77 episodes and a reference that scores 1.0, one or two misses give "not measured": the exam cannot separate a real loss from noise.
- The same rule replaces the tolerance of the retention check. A finished source passes again when its rules pass on the new best checkpoint, with no separate percentage.

A rule with a reference at 0 or 1 has a standard error of 0 under a plain binomial. The rule uses the declared resolution as a floor for the band, so the band is never 0.

A reference that scores below 0.05 or above 0.95 on a rate rule is a flaw in the reference, and the stage page says so.

### Advancing

A stage advances on a **confirmed pass** (answer 5, with the trainer's plateau rule replaced): every rule passes on two exams in a row, and the two exams use different seeds. A plateau that needs ten or more exams is no longer the way to leave a stage. The stage still ends as failed when it reaches its step cap, and as collapsed under the collapse rule of the trainer.

## Hand-over between stages

- Each stage starts from the best checkpoint of the stage before it. The best checkpoint is the one with the largest rank (`docs/dev/sim-trainer.md`).
- The first stage of a group (M1, A1) starts from the last stage of the group before it, or from a new network.
- When an aggregate ends, the exams of its group run again on its best checkpoint. If a skill no longer passes, the aggregate does not pass.
- The last checkpoint of level 0 is examined on all ten stages. The gate counts only after that check passes.
- Rehearsal runs during every stage, as above.
- The checkpoint file and the fingerprint beside it are the hand-over files. A stage's environment saves them and the next stage reads them.

## What the page does not decide

The values that the page marks as examples (the z values, the resolution of rules other than reach rates, the time limit of A1, the share of follow-up orders) are first values. The first runs measure them, and the page is changed when a value changes.
