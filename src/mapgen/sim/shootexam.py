"""The move-and-shoot sub-stage of level 0: the exam of a bot that walks its route while it fires.

The bot has the route of the movement stage and a target that walks its own route, and is paid for hits and
charged for each unit it strays from the route. It may keep walking while it fires (strafe-shooting) or stop
and fire; which it does is its own choice, since only the primitives are programmed. The motor is the one of
the played rounds, so the speed limit, reaction time, aim spread and tracking lag apply as they do there. The
simulator has no speed-dependent spread, because the game's formula is not measured yet.

The exam plays the hold-out maps at the four skill settings of `level0exam`. The stage passes when all of
these hold:

- at every setting, the hit rate is no more than `HIT_MARGIN` below the benchmark's;
- at every setting, the path error is no more than `PATH_MARGIN` units above the benchmark's;
- at every setting, the reach rate in each range bucket with episodes is at least the benchmark's: a path error
  averaged over the episode cannot show a bot that never arrives;
- the mixed-setting return beats the warm start's (not the curriculum's return rule);
- the hit rate never falls from low to mid to high skill;
- with the gun model, the time the bot spends badly timed with its gun is no more than the benchmark's: a reload
  begun with an enemy in sight while the clip still held rounds, or a step spent dry with an enemy in sight
  (`bad_reload_seconds`);
- with a target that can die, at every setting the time to kill is no more than `KILL_TIME_MARGIN` seconds above
  the benchmark's and the damage per round no more than `DAMAGE_MARGIN` health below it.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import numpy as np

from mapgen.analyze.output import dumps
from mapgen.sim import level0env, ranges
from mapgen.sim.episodetable import by_range, outcomes, with_table
from mapgen.sim.level0env import Level0Config, Policy, rollout, scores
from mapgen.sim.level0exam import ORDERED_SETTINGS, SETTINGS, ExamError, exam_config

SCHEMA_NAME: Final = "move_and_shoot_exam"
SCHEMA_VERSION: Final = 13
RESULTS_NAME: Final = "move_and_shoot_exam.json"
EXAM_SEED: Final = 20263
DEFAULT_BATCH: Final = 64
# The most a hit rate may fall below the benchmark's, and the most a path error may exceed it (units).
HIT_MARGIN: Final = 0.05
PATH_MARGIN: Final = 5.0
# With a target that can die: the most a time to kill may exceed the benchmark's (seconds) and the most a damage
# per round may fall below it (health).
KILL_TIME_MARGIN: Final = 0.5
DAMAGE_MARGIN: Final = 2.0
# The most seconds an ordered reload may take beyond the benchmark's (one level-0 step).
RELOAD_MARGIN: Final = 0.1


def reload_scores(played: Any, dt: float) -> dict[str, float]:
    """`bad_reload_seconds`: the seconds per episode of avoidable bad gun timing with the enemy in line of sight
    (`StepInfo.bad_reload`: the firing time of the rounds a reload begun with rounds in the clip threw away, and the
    steps that began empty with no reload begun, and each step of a tactical reload begun with more than a quarter of
    the magazine in the clip). The reload after a clip emptied by firing is not counted. The reward charges the last
    kind several times over; this metric counts each second once. Lower is better. Empty without a gun model."""
    bad = played.info.bad_reload
    if bad is None:
        return {}
    return {"bad_reload_seconds": float(np.asarray(bad).sum(axis=0).mean())}


def reload_order_scores(played: Any, dt: float) -> dict[str, float]:
    """For the episodes whose order asks for a reload (the order after the conflict rows): `reload_order_done`, the
    share whose reload ran to its end, and `reload_order_seconds`, the mean seconds from the first step that asked
    for it to the step that ended it, over those that ended. A policy that fires a magazine reload away, drops the
    reload or lets another action stop it ends later or never. Empty without a gun model or without orders."""
    asked, running = played.info.reload_asked, played.info.reload_running
    if asked is None or running is None:
        return {}
    asked, running = np.asarray(asked), np.asarray(running)
    steps = asked.shape[0]
    live = np.ones_like(asked) if played.lengths is None else np.arange(steps)[:, None] < np.asarray(played.lengths)
    asked = asked & live
    seconds: list[float] = []
    ordered = 0
    for i in np.flatnonzero(asked.any(axis=0)):
        ordered += 1
        first = int(np.argmax(asked[:, i]))
        started = False
        for t in range(first, steps):
            started = started or bool(running[t, i])
            if started and not running[t, i]:
                seconds.append((t - first + 1) * dt)
                break
    if not ordered:
        return {}
    out = {"reload_order_done": round(len(seconds) / ordered, 4)}
    if seconds:
        out["reload_order_seconds"] = round(float(np.mean(seconds)), 4)
    return out


def switch_damage(played: Any, dt: float) -> dict[str, float]:
    """`switch_damage_per_second`: the health removed per second with the target in sight, once a switch order has put
    another gun in hand and that gun is ready. The switch itself takes the same time for every policy, so its steps do
    not count. A policy that keeps the first gun's recoil, range or magazine in mind removes less. Empty when no
    episode of the rollout switches."""
    info = played.info
    if info.hand is None or info.damage is None or info.rounds is None:
        return {}
    after = np.asarray(info.hand)
    before = np.concatenate([np.zeros_like(after[:1]), after[:-1]])
    waits = np.asarray(played.observations.shot_wait) > 0.0
    steps = np.arange(after.shape[0])[:, None]
    live = np.ones(after.shape, bool) if played.lengths is None else steps < np.asarray(played.lengths)
    switched = np.logical_or.accumulate(before != 0, axis=0)
    fired = np.asarray(info.rounds) > 0
    busy = np.zeros(after.shape, bool)
    for t in range(1, after.shape[0]):
        # The switch of the step before shows in this step's input; it is over when the gun's wait is, or in the
        # step it fires in: a gun that fires without a pause always waits for its next round.
        busy[t] = ((after[t - 1] != before[t - 1]) | busy[t - 1]) & waits[t] & ~fired[t]
    killed = np.asarray(info.killed)
    alive = ~np.concatenate([np.zeros_like(killed[:1]), killed[:-1]])
    counted = switched & ~busy & live & alive & np.asarray(info.hit_sight)
    seconds = float(counted.sum()) * dt
    if not seconds:
        return {}
    return {"switch_damage_per_second": float((np.asarray(info.damage) * counted).sum()) / seconds}


def switch_scores(policy: Policy, config: Level0Config, seed: int) -> dict[str, float]:
    """`switch_damage` over episodes in which every bot without a launcher is ordered to switch: a measure beside the
    exam, which no rule grades."""
    return switch_damage(rollout(jax.random.key(seed), replace(config, switch_share=1.0), policy), config.dt)


def play_scores(policy: Policy, config: Level0Config, seed: int) -> dict[str, Any]:
    """The hit rate, the path error (units) and the mean return of `policy` on `config`."""
    return _played_scores(rollout(jax.random.key(seed), config, policy), config, seed)


def play_table(policy: Policy, config: Level0Config, seed: int) -> dict[str, Any]:
    """`play_scores` with what came of each episode (`episodetable.with_table`)."""
    played = rollout(jax.random.key(seed), config, policy)
    found = {k: round(v, 4) for k, v in _played_scores(played, config, seed).items() if v is not None}
    return with_table(found, (outcomes(played, config.dt), by_range(played)))


def _played_scores(played: Any, config: Level0Config, seed: int) -> dict[str, Any]:
    rejected = level0env.reset_setups(jax.random.split(jax.random.key(seed))[0], config)
    return {
        **scores(played, config.dt),
        **reload_scores(played, config.dt),
        **reload_order_scores(played, config.dt),
        **level0env.launcher_scores(played, config),
        **level0env.setup_totals(rejected),
        **level0env.fallbacks_by_map(rejected, config),
        **ranges.summarise(ranges.from_rollout(played, config.dt, rejected.fell), config.steps * config.dt, reach=True),
        "return": float(np.mean(np.asarray(played.rewards).sum(axis=0))),
    }


def _scores(policy: Policy, training: Level0Config, batch: int, seed: int) -> dict[str, dict[str, float]]:
    return {s: play_scores(policy, exam_config(training, s, batch), seed) for s in SETTINGS}


def _rules(results: dict[str, Any]) -> dict[str, Any]:
    policy, bench, warm = results["policy"], results["benchmark"], results["warm_start"]
    near_benchmark = {
        s: policy[s]["hit_rate_in_sight"] >= bench[s]["hit_rate_in_sight"] - HIT_MARGIN
        and policy[s]["path_error"] <= bench[s]["path_error"] + PATH_MARGIN
        for s in SETTINGS
    }
    hits = [policy[s]["hit_rate_in_sight"] for s in ORDERED_SETTINGS]
    reaches_goal = {
        s: all(
            policy[s][f"reach_rate_{b}"] >= bench[s][f"reach_rate_{b}"]
            for b in ranges.RANGE_NAMES
            if policy[s].get(f"reach_rate_{b}") is not None and bench[s].get(f"reach_rate_{b}") is not None
        )
        for s in SETTINGS
    }
    # Only an exam on the gun model measures it: the rule is left out (and not failed) without one.
    reload_rule = {
        s: policy[s]["bad_reload_seconds"] <= bench[s]["bad_reload_seconds"]
        for s in SETTINGS
        if "bad_reload_seconds" in policy[s] and "bad_reload_seconds" in bench[s]
    }
    # With orders and a gun model: the ordered reload runs to its end as often as the benchmark's, and no later than the
    # benchmark's plus `RELOAD_MARGIN` seconds.
    ordered_reload = {
        s: policy[s]["reload_order_done"] >= bench[s]["reload_order_done"]
        and policy[s].get("reload_order_seconds", 0.0) <= bench[s].get("reload_order_seconds", 0.0) + RELOAD_MARGIN
        for s in SETTINGS
        if "reload_order_done" in policy[s] and "reload_order_done" in bench[s]
    }
    # With a target that can die: the time to kill is at most the benchmark's (plus a margin) and the damage per
    # round at least its (less a margin) at every setting.
    killing = {
        s: policy[s]["time_to_kill"] <= bench[s]["time_to_kill"] + KILL_TIME_MARGIN
        for s in SETTINGS
        if "time_to_kill" in policy[s] and "time_to_kill" in bench[s]
    }
    damage = {
        s: policy[s]["damage_per_round"] >= bench[s]["damage_per_round"] - DAMAGE_MARGIN
        for s in SETTINGS
        if "damage_per_round" in policy[s] and "damage_per_round" in bench[s]
    }
    return {
        **({"bad_reload_seconds": reload_rule} if reload_rule else {}),
        **({"reload_order": ordered_reload} if ordered_reload else {}),
        **({"kills_fast": killing, "damage_per_round": damage} if killing else {}),
        "reaches_goal": reaches_goal,
        "near_benchmark": near_benchmark,
        "beats_warm_start": policy["mixed"]["return"] > warm["mixed"]["return"],
        "monotone": all(a <= b for a, b in itertools.pairwise(hits)),
    }


def run(
    policy: Policy,
    *,
    benchmark: Policy,
    warm_start: Policy,
    training: Level0Config | None = None,
    batch: int = DEFAULT_BATCH,
    seed: int = EXAM_SEED,
) -> dict[str, Any]:
    """Sit `policy` at every skill setting against the frozen `benchmark` and the `warm_start` policy."""
    if batch < 1:
        raise ExamError("batch must be at least 1")
    training = training or Level0Config()
    results = {
        "policy": _scores(policy, training, batch, seed),
        "benchmark": _scores(benchmark, training, batch, seed),
        "warm_start": _scores(warm_start, training, batch, seed),
    }
    rules = _rules(results)
    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "stage": "level0-3-move-and-shoot",
        "seed": seed,
        "batch": batch,
        "settings": list(SETTINGS),
        "rules": {"hit_margin": HIT_MARGIN, "path_margin_units": PATH_MARGIN},
        "results": results,
        **rules,
        "passed": all(rules["near_benchmark"].values())
        and all(rules["reaches_goal"].values())
        and rules["beats_warm_start"]
        and rules["monotone"]
        and all(rules.get("bad_reload_seconds", {}).values())
        and all(rules.get("reload_order", {}).values())
        and all(rules.get("kills_fast", {}).values())
        and all(rules.get("damage_per_round", {}).values()),
    }


def write(report: dict[str, Any], run_dir: Path) -> Path:
    """Write the exam results into the run folder."""
    path = run_dir / RESULTS_NAME
    path.write_bytes(dumps(report))
    return path


__all__ = [
    "RESULTS_NAME",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "play_scores",
    "run",
    "switch_damage",
    "switch_scores",
    "write",
]
