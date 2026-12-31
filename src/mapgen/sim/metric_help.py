"""Human-readable label, description, and optimization direction for every exam and training metric.

Shared by the dashboard and `docs/dev/sim-dashboard.md`. A metric key is either a family name or
`<family>_<variant>` (e.g. `reach_rate_flat`, `hit_rate_static`); variants group under their family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from mapgen.sim.ranges import RANGE_BUCKETS

# Human-readable range spans, e.g. "under 300" or "300 to 1000".
RANGE_SPANS: Final = {
    name: f"under {high:g}" if low == 0 else f"{low:g} to {high:g}" for name, low, high in RANGE_BUCKETS
}
ARROW: Final = {"higher": "↑", "lower": "↓", "": ""}  # "": neither direction is inherently better


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    description: str  # one line without trailing period; `{scope}` expands to variant scope or ""
    better: str
    scope: str = ""  # variant scope suffix, e.g. ", {kind} regions only"


FAMILIES: Final[tuple[Family, ...]] = (
    Family(
        "reach_rate",
        "Reach rate",
        "Fraction of exam episodes where the bot reached its goal{scope}",
        "higher",
        ", {kind} regions only",
    ),
    Family(
        "time",
        "Time to goal",
        "Mean seconds to reach the goal{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "fall_rate",
        "Fall rate",
        "Fraction of exam episodes with fall damage{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "fall_health",
        "Fall damage",
        "Mean HP lost to falls per episode{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "speed_held",
        "Ordered speed held",
        "Fraction of steps within 15% of ordered speed (walk, run, or crouch) on flat, slope, and stairs episodes"
        "{scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "stance_held",
        "Ordered stance held",
        "Fraction of steps matching the ordered stance (standing or crouched){scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "ordered_reach_rate",
        "Ordered reach rate",
        "Fraction of ordered episodes reaching the goal (denominator for time ratio){scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "time_ratio",
        "Path time ratio",
        "Mean actual-to-ordered travel time for episodes reaching the goal (under 1 is faster than ordered){scope}",
        "lower",
        ", {kind} orders only",
    ),
    Family(
        "final_distance",
        "Final distance to goal",
        "Median distance (units) from the goal at episode end{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "final_distance_p90",
        "Final distance to goal (p90)",
        "90th-percentile distance (units) from the goal at episode end{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "closest_distance",
        "Closest distance to goal",
        "Median minimum distance (units) reached from the goal{scope}",
        "lower",
        ", {kind} regions only",
    ),
    Family(
        "hit_rate",
        "Hit rate",
        "Fraction of shots hitting the target{scope}",
        "higher",
        ", {kind} targets only",
    ),
    Family(
        "hit_rate_in_sight",
        "Hit rate in sight",
        "Fraction of in-sight, fire-ordered steps scoring a hit{scope}",
        "higher",
        ", {kind} targets only",
    ),
    Family(
        "carried_out_rate",
        "Orders completed",
        "Fraction of ordered peeks and corner pies completed (watch point held, returned to cover){scope}",
        "higher",
        ", {kind} orders only",
    ),
    Family(
        "health_removed",
        "Damage dealt",
        "Mean HP dealt to the target in fire-ordered episodes{scope}",
        "higher",
        ", {kind} episodes only",
    ),
    Family(
        "health_lost",
        "Damage taken",
        "Mean HP lost to the target per episode{scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "fired_against_order_rate",
        "Hold-fire violations",
        "Fraction of hold-fire episodes where the bot fired anyway{scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "time_to_first_hit",
        "Time to first hit",
        "Mean seconds to first ordered hit (full episode duration if none){scope}",
        "lower",
        ", {kind} targets only",
    ),
    Family(
        "on_point_rate",
        "Turn-on-point rate",
        "Fraction of turn-ordered episodes where aim reached the ordered point{scope}",
        "higher",
        ", {kind} points only",
    ),
    Family(
        "time_to_point",
        "Time to ordered point",
        "Mean seconds until aim reached the ordered point (full episode if never){scope}",
        "lower",
        ", {kind} points only",
    ),
    Family(
        "kill_rate",
        "Kill rate",
        "Fraction of fire-ordered episodes where the bot killed the target{scope}",
        "higher",
        ", {kind} episodes only",
    ),
    Family(
        "time_to_kill",
        "Time to kill",
        "Mean seconds to kill the target (full episode if it survived){scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "health_per_second_in_sight",
        "DPS in sight",
        "Mean HP dealt per second while the living target is in sight{scope}",
        "higher",
        ", {kind} episodes only",
    ),
    Family(
        "time_to_goal",
        "Time to goal (all episodes)",
        "Mean seconds to reach the goal (full episode duration if unreached){scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "reload_seconds",
        "Ordered reload time",
        "Mean seconds from reload order to completion{scope}",
        "lower",
        ", {kind} episodes only",
    ),
    Family(
        "episodes",
        "Episodes",
        "Exam episode count{scope}",
        "higher",
        ", {kind} only",
    ),
    Family(
        "setups_rejected",
        "Rejected setups",
        "Exam setups redrawn due to insufficient target visibility along the route{scope}",
        "lower",
        ", {kind} targets only",
    ),
    Family(
        "fire_on_target",
        "Moving-target hit rate",
        "Fraction of in-sight rounds hitting a moving target{scope}",
        "higher",
    ),
    Family(
        "fire_on_target_run",
        "Run-speed hit rate",
        "Fraction of in-sight rounds hitting while moving at least 125 u/s under orders{scope}",
        "higher",
    ),
    Family(
        "ordered_fire_rate",
        "Ordered fire rate",
        "Rounds per second while in sight with fire ordered (excluding lowered weapon){scope}",
        "higher",
    ),
    Family(
        "rounds_against_order",
        "Hold-fire rounds",
        "Mean rounds per episode fired during a hold-fire order{scope}",
        "lower",
    ),
    Family(
        "bad_reload_seconds",
        "Poor reload timing (s)",
        "Mean avoidable downtime (s) in sight: wasted firing time from premature reloads plus time spent empty "
        "without reloading{scope}",
        "lower",
    ),
    Family(
        "lead",
        "Target lead",
        "Mean degrees aimed ahead of a moving target (diagnostic only; bullets are hitscan){scope}",
        "higher",
    ),
    Family(
        "exposed_seconds",
        "Exposure time",
        "Mean seconds spent in the target's line of sight{scope}",
        "lower",
        ", {kind} scenario only",
    ),
    Family(
        "success",
        "Grenades on target",
        "Fraction of grenade throws detonating near the target{scope}",
        "higher",
        ", {kind} throws only",
    ),
    Family(
        "error",
        "Grenade landing error",
        "Mean detonation distance (units) from the target{scope}",
        "lower",
        ", {kind} throws only",
    ),
    Family(
        "dwell",
        "Grenade fuse dwell",
        "Mean seconds a grenade sat on the ground before detonating{scope}",
        "lower",
        ", {kind} throws only",
    ),
    Family("path_error", "Path error", "Mean distance (units) from the bot to its planned route", "lower"),
    Family("return", "Return", "Mean total episode reward", "higher"),
    Family("lives_ratio", "Lives ratio", "Enemy lives taken per friendly life lost", "higher"),
    Family("exchange_ratio", "Exchange ratio", "Enemies killed per friendly death", "higher"),
    Family("objective_success", "Objectives captured", "Fraction of exam rounds capturing the objective", "higher"),
    Family(
        "attack_lead",
        "Attack margin",
        "Margin above 1.1x scripted commander attack score (mid tier, mid skill)",
        "higher",
    ),
    Family(
        "attack_lead_stock",
        "Attack margin (stock bots)",
        "Margin above 1.1x scripted commander attack score vs. stock bots",
        "higher",
    ),
    Family(
        "defend_lead",
        "Defense margin",
        "Margin below 0.9x scripted defenders' objective loss rate",
        "higher",
    ),
    Family(
        "exam_rules_held",
        "Exam rules passing",
        "Fraction of attack and defense exam pass rules satisfied",
        "higher",
    ),
    Family("win_rate", "Round win rate", "Fraction of exam rounds won", "higher"),
    # Unified-core per-iteration metrics (`metrics.jsonl`). Empty `better` omits the direction arrow.
    Family(
        "mean_reward",
        "Mean reward per step",
        "Environment reward per rollout step before HER relabeling",
        "higher",
    ),
    Family(
        "explained_variance",
        "Explained variance",
        "Fraction of return variance explained by the value network (1.0 = exact)",
        "higher",
    ),
    Family("value_loss", "Value loss", "Value network loss (also small when reward variance is low)", ""),
    Family("policy_loss", "Policy loss", "PPO clipped surrogate loss (not a direct measure of play strength)", ""),
    Family("entropy", "Entropy", "Action distribution entropy summed across action dimensions", ""),
    Family(
        "approx_kl",
        "Approx KL",
        "Approximate KL divergence of the policy update; high values trigger early epoch stop",
        "",
    ),
    Family("clip_fraction", "Clip fraction", "Fraction of samples clipped by the PPO ratio bound", ""),
    Family("epochs_run", "Epochs run", "PPO epochs executed in the iteration", ""),
    Family(
        "her_mean_reward",
        "HER step reward",
        "Step reward after HER relabeling (1 on achieved goal, 0 otherwise)",
        "",
    ),
    Family(
        "her_relabeled_frac",
        "HER relabeled fraction",
        "Fraction of rollout steps relabeled with a future achieved goal",
        "",
    ),
    Family(
        "pickup_completion_rate",
        "Pickup completion rate",
        "Cumulative completed / issued pickup orders (0 if none issued)",
        "higher",
    ),
    Family(
        "train_cache_damage",
        "Training cache damage",
        "Total explosive damage dealt to weapon caches during the rollout iteration",
        "higher",
    ),
    Family("pickup_ordered", "Pickup orders (iter)", "Pickup orders issued this iteration", ""),
    Family("pickup_completed", "Pickups completed (iter)", "Pickup orders completed this iteration", ""),
    Family("pickup_ordered_total", "Pickup orders (total)", "Cumulative pickup orders issued", ""),
    Family("pickup_completed_total", "Pickups completed (total)", "Cumulative pickup orders completed", ""),
    Family(
        "pfsp_opponent_win_rate",
        "Opponent win rate",
        "Running win rate against the current iteration's opponent",
        "",
    ),
    Family("pfsp_opponent_idx", "Opponent slot", "Opponent pool index (slot 0 = scripted baseline)", ""),
    Family("pfsp_pool_size", "Opponent pool size", "Total opponents in the PFSP pool", ""),
    Family("pfsp_episodes", "PFSP episodes", "Completed episodes contributing to opponent win rate this iteration", ""),
    Family(
        "pfsp_use_learned",
        "Learned opponent",
        "1 if playing a learned snapshot, 0 if playing the scripted baseline",
        "",
    ),
)


@dataclass(frozen=True)
class MetricHelp:
    family: str  # family key
    label: str  # family label for section headers
    kind: str  # variant suffix (e.g. "flat"), or "" if none
    description: str
    better: str

    @property
    def arrow(self) -> str:
        return ARROW[self.better]

    @property
    def variant_label(self) -> str:
        return f"{self.label}, {self.kind.replace('_', ' ')}" if self.kind else self.label


def help_for(key: str) -> MetricHelp | None:
    """Return help metadata for `key`, or None if no family matches."""
    for family in sorted(FAMILIES, key=lambda f: -len(f.key)):
        if key == family.key:
            kind = ""
        elif key.startswith(family.key + "_"):
            kind = key[len(family.key) + 1 :]
        else:
            continue
        scope = family.scope.format(kind=kind.replace("_", " ")) if kind and family.scope else ""
        if kind in RANGE_SPANS:
            scope = f", starting {RANGE_SPANS[kind]} units from target"
        return MetricHelp(family.key, family.label, kind, family.description.format(scope=scope), family.better)
    return None
