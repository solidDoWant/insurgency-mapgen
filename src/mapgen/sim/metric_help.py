"""The plain-English label, description and better direction of every metric, in one table.

The dashboard and `docs/dev/sim-dashboard.md` read this table, so they say the same thing. A metric key is a
family name, optionally followed by the kind of exam episode it was measured on (`reach_rate_flat`,
`hit_rate_static`); the per-kind variants of one family are shown together under the family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from mapgen.sim.ranges import RANGE_BUCKETS

# How each range bucket reads in a description, for example "300 to 1000".
RANGE_SPANS: Final = {
    name: f"under {high:g}" if low == 0 else f"{low:g} to {high:g}" for name, low, high in RANGE_BUCKETS
}
ARROW: Final = {"higher": "↑", "lower": "↓", "": ""}  # "": neither direction is better


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    description: str  # one line; `{scope}` is replaced by the scope of the variant, or removed
    better: str
    scope: str = ""  # how a kind reads, for example "on {kind} ground"


FAMILIES: Final[tuple[Family, ...]] = (
    Family(
        "reach_rate",
        "Reach rate",
        "Share of exam episodes where the bot reached its goal{scope}",
        "higher",
        ", {kind} regions only",
    ),
    Family(
        "time",
        "Time to goal",
        "Mean seconds the bot took to reach its goal{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "fall_rate",
        "Fall rate",
        "Share of exam episodes where a fall cost the bot health{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "fall_health",
        "Health lost to falls",
        "Mean health (of 100) that falls cost the bot in an exam episode{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "speed_held",
        "Ordered speed held",
        "Share of the steps toward the goal at which the bot's ground speed was within 15% of the speed it was ordered"
        " (walk, run or the crouch gait), on flat, slope and stairs episodes{scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "stance_held",
        "Ordered stance held",
        "Share of the steps toward the goal at which the bot stood or crouched as it was ordered{scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "ordered_reach_rate",
        "Reach rate under orders",
        "Share of the episodes with an order where the bot reached its goal, the episodes the time ratio is taken"
        " over{scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "time_ratio",
        "Time over the ordered path time",
        "Mean, over the episodes that reached the goal, of the time taken over the time the ordered stance and gait"
        " take to come within the reach radius of it (the path less the radius, over the speed); 1 is as ordered,"
        " under 1 is faster{scope}",
        "lower",
        ", {kind} orders only",
    ),
    Family(
        "final_distance",
        "Final distance to goal",
        "Median distance in units from the goal at the end of an exam episode{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "final_distance_p90",
        "Final distance to goal, worst tenth",
        "Distance in units from the goal at the end of an exam episode that 90% of episodes stay within{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "closest_distance",
        "Closest distance to goal",
        "Median of the closest distance in units the bot came to its goal in an exam episode{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "hit_rate",
        "Hit rate",
        "Share of shots that hit the target{scope}",
        "higher",
        ", {kind} targets only",
    ),
    Family(
        "hit_rate_in_sight",
        "Hit rate in sight",
        "Share of the steps with the target in sight, and fire ordered, in which a shot hit it{scope}",
        "higher",
        ", {kind} targets only",
    ),
    Family(
        "carried_out_rate",
        "Orders carried out",
        "Share of the ordered peeks and pie corners that were carried out: the watch point in sight for the ordered"
        " hold, and after a peek the bot back in cover{scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "health_removed",
        "Health removed",
        "Mean health (of 100) that the bot's rounds took from its target in an exam episode with an order to"
        " fire{scope}",
        "higher",
        ", {kind} episodes only",
    ),
    Family(
        "health_lost",
        "Health lost",
        "Mean health (of 100) that the target's rounds took from the bot in an exam episode{scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "fired_against_order_rate",
        "Hold-fire orders broken",
        "Share of the exam episodes with an order not to fire in which the bot fired against it{scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "time_to_first_hit",
        "Time to first hit",
        "Mean seconds from the start of an exam episode to the first hit ordered (the whole episode when none){scope}",
        "lower",
        ", {kind} targets only",
    ),
    Family(
        "on_point_rate",
        "Turns onto the ordered point",
        "Share of exam episodes with an order to turn in which the bot's view came onto the ordered point{scope}",
        "higher",
        ", {kind} points only",
    ),
    Family(
        "time_to_point",
        "Time to the ordered point",
        "Mean seconds until the bot's view was on the ordered point (the whole episode when it never was){scope}",
        "lower",
        ", {kind} points only",
    ),
    Family(
        "kill_rate",
        "Targets killed",
        "Share of the exam episodes with an order to fire in which the bot killed its target{scope}",
        "higher",
        ", {kind} episodes only",
    ),
    Family(
        "time_to_kill",
        "Time to kill",
        "Mean seconds from the start of an exam episode until the target was dead (the whole episode when it"
        " lived){scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "health_per_second_in_sight",
        "Health removed per second in sight",
        "Mean health (of 100) that the bot's rounds took from its target for each second the living target was in"
        " sight{scope}",
        "higher",
        ", {kind} episodes only",
    ),
    Family(
        "time_to_goal",
        "Time to goal, late or never counted",
        "Mean seconds the bot took to reach its goal (the whole episode when it did not){scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "reload_seconds",
        "Seconds an ordered reload takes",
        "Mean seconds from an order to reload until the reload was done{scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "episodes",
        "Episodes",
        "Number of exam episodes behind the other values{scope}",
        "higher",
        ", {kind} only",
    ),
    Family(
        "setups_rejected",
        "Setups rejected",
        "Exam setups redrawn because the target was in sight for too little of the route{scope}",
        "lower",
        ", {kind} targets only",
    ),
    Family(
        "fire_on_target",
        "Shots on target at fire time",
        "Share of the rounds fired in sight at the moving target that the simulator scored as hits{scope}",
        "higher",
    ),
    Family(
        "fire_on_target_run",
        "Shots on target at run speed",
        "Share of the rounds fired in sight at a ground speed of at least 125 units per second that the simulator"
        " scored as hits, in a run with orders{scope}",
        "higher",
    ),
    Family(
        "ordered_fire_rate",
        "Fire rate under a fire order",
        "Rounds per second in the steps in sight where the order says fire = yes, leaving out the steps with the"
        " weapon lowered, in a run with orders{scope}",
        "higher",
    ),
    Family(
        "rounds_against_order",
        "Rounds against the order",
        "Mean rounds per episode fired while the order says fire = no, in a run with orders{scope}",
        "lower",
    ),
    Family(
        "bad_reload_seconds",
        "Badly timed gun seconds in sight",
        "Mean seconds per episode of avoidable bad gun timing with the enemy in sight: the firing time of the rounds"
        " a reload begun with rounds still in the clip threw away, and the time empty with no reload begun{scope}",
        "lower",
    ),
    Family(
        "lead",
        "Lead on moving targets",
        "Degrees the view is ahead of the moving target, mean over the steps where it moved"
        " (observed only: bullets are hitscan){scope}",
        "higher",
    ),
    Family(
        "exposed_seconds",
        "Seconds in sight",
        "Mean seconds the bot stood in the target's line of sight{scope}",
        "lower",
        ", {kind} scenario only",
    ),
    Family(
        "success",
        "Throws on target",
        "Share of grenade throws that went off close to the target{scope}",
        "higher",
        ", {kind} throws only",
    ),
    Family(
        "error",
        "Landing error",
        "Mean distance in map units from where the grenade went off to the target{scope}",
        "lower",
        ", {kind} throws only",
    ),
    Family(
        "dwell",
        "Seconds on the ground",
        "Mean seconds the grenade lay on the ground before it went off{scope}",
        "lower",
        ", {kind} throws only",
    ),
    Family("path_error", "Path error", "Mean distance in map units from the bot to its route", "lower"),
    Family("return", "Return", "Mean total reward of an exam episode", "higher"),
    Family(
        "lives_ratio",
        "Lives ratio",
        "Enemy lives the bots took for each life they lost",
        "higher",
    ),
    Family("exchange_ratio", "Exchange ratio", "Enemies the bots killed for each death of their own", "higher"),
    Family("objective_success", "Objectives taken", "Share of exam rounds where the bots took the objective", "higher"),
    Family(
        "attack_lead",
        "Attack, lead over the bar",
        "How far the attack measure is above 1.1 times the scripted commander's, at the mid tier and mid skill",
        "higher",
    ),
    Family(
        "attack_lead_stock",
        "Attack on stock bots, lead over the bar",
        "How far the attack measure against the game's stock bots is above 1.1 times the scripted commander's",
        "higher",
    ),
    Family(
        "defend_lead",
        "Defence, lead over the bar",
        "How far the share of objectives lost stays below 0.9 times what the scripted defenders lose",
        "higher",
    ),
    Family(
        "exam_rules_held",
        "Exam rules that hold",
        "Share of the pass rules of the attack and defend exams that hold",
        "higher",
    ),
    Family("win_rate", "Round win rate", "Share of exam rounds the bots won", "higher"),
    # What a unified-core training run logs for each iteration (`metrics.jsonl`). A key with no better
    # direction gets no arrow: it is a setting, a count, or a number that is good or bad only in context.
    Family("mean_reward", "Mean reward per step", "Reward per step of the iteration's rollout, as the environment paid it, before any HER relabelling", "higher"),
    Family("explained_variance", "Explained variance", "Share of the variance of the return targets that the value network predicted; 1 is exact, and 0 also means that the targets did not vary", "higher"),
    Family("value_loss", "Value loss", "Loss of the value network over the iteration's PPO updates; it is also small when there is little reward to predict", ""),
    Family("policy_loss", "Policy loss", "PPO clipped surrogate loss over the iteration's updates; its size says nothing about how well the policy plays", ""),
    Family("entropy", "Entropy", "Randomness of the policy's action distribution, summed over the action dimensions", ""),
    Family("approx_kl", "Policy change (KL)", "Approximate KL divergence between the policy before and after the updates; the trainer stops the iteration's epochs early when it passes a limit", ""),
    Family("clip_fraction", "Clip fraction", "Share of the samples whose probability ratio left the PPO clip range", ""),
    Family("epochs_run", "Epochs run", "PPO epochs the iteration ran before the KL limit or the epoch count ended them", ""),
    Family("her_mean_reward", "Reward after HER relabelling", "Reward per step that PPO learnt from, after HER replaced goals; a relabelled step pays 1 when its new goal is met and 0 when not", ""),
    Family("her_relabeled_frac", "Steps relabelled by HER", "Share of the rollout's steps whose goal HER replaced with one reached later in the same episode", ""),
    Family("pickup_completion_rate", "Pickup orders completed, share", "Completed pickup orders over given ones since the training process started (a resumed run starts again); 0 while none was given", "higher"),
    Family("pickup_ordered", "Pickup orders given", "Pickup orders given in the iteration's rollout", ""),
    Family("pickup_completed", "Pickup orders completed", "Pickup orders completed in the iteration's rollout", ""),
    Family("pickup_ordered_total", "Pickup orders given, total", "Pickup orders given since the training process started", ""),
    Family("pickup_completed_total", "Pickup orders completed, total", "Pickup orders completed since the training process started", ""),
    Family("pfsp_opponent_win_rate", "Win rate against the opponent", "Running average of the policy's win rate against this iteration's opponent, 0.5 before its first finished episode; the opponent changes from iteration to iteration", ""),
    Family("pfsp_opponent_idx", "Opponent slot", "Slot of the opponent pool that the iteration played against; slot 0 is the scripted opponent", ""),
    Family("pfsp_pool_size", "Opponents in the pool", "Number of opponents the iteration could be matched against", ""),
    Family("pfsp_episodes", "Finished episodes", "Episodes that ended in the iteration's rollout and count for the win rate", ""),
    Family("pfsp_use_learned", "Learned opponent", "1 when the iteration's opponent was an earlier snapshot of the policy, 0 when it was scripted", ""),
)


@dataclass(frozen=True)
class MetricHelp:
    family: str  # the key of the family
    label: str  # the family's label, for the group
    kind: str  # the variant ("flat"), or "" for a metric with none
    description: str
    better: str

    @property
    def arrow(self) -> str:
        return ARROW[self.better]

    @property
    def variant_label(self) -> str:
        return f"{self.label}, {self.kind.replace('_', ' ')}" if self.kind else self.label


def help_for(key: str) -> MetricHelp | None:
    """The help of a metric key, or None when no family matches it."""
    for family in sorted(FAMILIES, key=lambda f: -len(f.key)):
        if key == family.key:
            kind = ""
        elif key.startswith(family.key + "_"):
            kind = key[len(family.key) + 1 :]
        else:
            continue
        scope = family.scope.format(kind=kind.replace("_", " ")) if kind and family.scope else ""
        if kind in RANGE_SPANS:
            scope = f", episodes that start {RANGE_SPANS[kind]} units from the target"
        return MetricHelp(family.key, family.label, kind, family.description.format(scope=scope), family.better)
    return None
