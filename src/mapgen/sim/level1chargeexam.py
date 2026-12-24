"""The charge cell of the level-1 exam: does the policy do an order to use its charge, and does it survive that?

In the stage with charges (`mapgen.sim.level1charges`) the exam adds this cell. Each setup is a region and an area X.
Every bot of the policy's team must take X with the order to use its charge there, and it is played twice with the same
seeds:

- `unguarded`: the other team stands still and does nothing, so who dies there dies by a charge of its own team;
- `guarded`: the scripted benchmark holds X.

The scripted benchmark plays the same rounds in the policy's place. An order is done when the bot's charge explodes near
X within `ordercontract.CHARGE_DEADLINE` (`mapgen.sim.utilityorder`), so a charge that is never set off does none.

The rules (`rules`): the policy does at least as large a share of the orders as the benchmark, unguarded and guarded,
and at least `MIN_DONE` of the unguarded ones; and its team kills itself at most as often as the benchmark's, and at
most `MAX_OWN_DEATHS` times per bot. The fixed bars keep a benchmark that does nothing from passing everybody. Every
seed is fixed, so the same policy gives the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

import numpy as np

from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    UTILITY_LATE,
    UTILITY_NO_KIT,
    Level1Config,
    Level1Env,
    Level1Episode,
)
from mapgen.sim.level1exam import (
    LiveLevel0,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    give_orders,
    live_arguments,
    opponent_policy,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import CHARGE_DEADLINE, URGENCIES
from mapgen.sim.settings import GameSettings
from mapgen.sim.sight import require_walls

UNGUARDED: Final = "unguarded"
GUARDED: Final = "guarded"
CASES: Final = (UNGUARDED, GUARDED)
# Added to the exam seed to draw the cell's setups without repeating those of the other cells.
SETUP_STREAM: Final = 0x0C40
# The seconds of a round: the deadline of the order, and some more for its own bots' orders to arrive.
SECONDS: Final = CHARGE_DEADLINE + 5.0
# The least share of the unguarded orders done, and the most deaths by the own team's charges per bot. Model choices.
MIN_DONE: Final = 0.5
MAX_OWN_DEATHS: Final = 0.1


def play_orders(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    area: int,
    seed: int,
    case: str,
    *,
    settings: GameSettings,
    tables_for: TablesFor = _no_tables,
    level0: LiveLevel0 | None = None,
) -> dict[str, Any]:
    """One group of rounds on the area `area`: for each bot of the policy the seconds from its order to its blast near X
    (R x L, NaN where not done), why its order failed (`Level1Env.utility_failed`), how often it died, and whether its
    charge was used and went off (`Level1Env.charges_used`)."""
    require_walls(sim_map)
    config = replace(config, opponents="goals", episode_seconds=SECONDS)
    team, other = config.team_sizes()
    tasks = (
        Task("take", area, URGENCIES[1], utility_kind="c4", utility_area=area),
        Task("hold", area, URGENCIES[0], guarded=case == GUARDED),
    )
    knobs = (*skill_knobs("mid", team, seed), *skill_knobs("mid", other, seed + 1))
    env = Level1Env(
        sim_map,
        config,
        seed,
        episode=Level1Episode(knobs, settings),
        explosive_tables=tables_for(sim_map),
        **live_arguments(level0, sim_map),
    )
    give_orders(env, tasks, seed)
    own, enemy = policy(env, tasks[0]), opponent_policy(env, tasks[1], scripted_benchmark)
    alive = np.asarray(env.observation().alive).copy()
    deaths = np.zeros(alive.shape, np.int64)
    while not env.done:
        env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))
        now = np.asarray(env.observation().alive).copy()
        deaths += alive & ~now
        alive = now
    used, went = env.charges_used(LEARNER_TEAM)
    return {
        "used": used,
        "went_off": went,
        "seconds": env.utility_done_seconds(LEARNER_TEAM),
        "failed": env.utility_failed(LEARNER_TEAM),
        "deaths": deaths,
    }


def _summary(groups: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    seconds, failed, deaths = (np.concatenate([g[k].ravel() for g in groups]) for k in ("seconds", "failed", "deaths"))
    done = seconds[~np.isnan(seconds)]
    used, went = (np.concatenate([g[k].ravel() for g in groups]) for k in ("used", "went_off"))
    return {
        "orders": float(seconds.size),
        "done_rate": float(done.size / seconds.size),
        "no_kit_rate": float(np.mean(failed == UTILITY_NO_KIT)),
        "late_rate": float(np.mean(failed == UTILITY_LATE)),
        "deaths_per_bot": float(deaths.mean()),
        "mean_seconds": float(done.mean()) if done.size else None,
        # Of the charges that left their kit, those that never went off: their owner died first, or nobody set them off.
        "never_went_off_share": float((used & ~went).sum() / used.sum()) if used.sum() else None,
    }


def charge_orders(
    policy: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    benchmark: PolicyFactory = scripted_benchmark,
    tables_for: TablesFor = _no_tables,
    level0: LiveLevel0 | None = None,
) -> dict[str, Any]:
    """The cell's report: each case of the policy and of the benchmark over at least `games` rounds, and the rules."""
    setups = []
    for group in range(math.ceil(games / config.rounds)):
        sim_map = regions[group % len(regions)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, SETUP_STREAM, group]))
        setups.append((sim_map, int(rng.choice(sorted(a.id for a in sim_map.areas))), int(rng.integers(2**31 - 1))))

    def measure(player: PolicyFactory) -> dict[str, dict[str, float | None]]:
        return {
            case: _summary(
                [
                    play_orders(
                        sim_map,
                        config,
                        player,
                        area,
                        group_seed,
                        case,
                        settings=settings,
                        tables_for=tables_for,
                        level0=level0,
                    )
                    for sim_map, area, group_seed in setups
                ]
            )
            for case in CASES
        }

    own, reference = measure(policy), measure(benchmark)
    return {"policy": own, "benchmark": reference, "rules": rules(own, reference)}


def rules(policy: Mapping[str, Mapping[str, Any]], benchmark: Mapping[str, Mapping[str, Any]]) -> dict[str, bool]:
    """The cell's rules, from the summaries of its cases."""
    done = {case: (policy[case]["done_rate"], benchmark[case]["done_rate"]) for case in CASES}
    deaths = policy[UNGUARDED]["deaths_per_bot"], benchmark[UNGUARDED]["deaths_per_bot"]
    return {
        "sets_its_charge_off_near_an_unguarded_area": done[UNGUARDED][0] >= max(done[UNGUARDED][1], MIN_DONE) - 1e-9,
        "sets_its_charge_off_near_a_guarded_area": done[GUARDED][0] >= done[GUARDED][1] - 1e-9,
        "survives_its_own_charge": deaths[0] <= min(deaths[1], MAX_OWN_DEATHS) + 1e-9,
    }


__all__ = ["CASES", "MAX_OWN_DEATHS", "MIN_DONE", "charge_orders", "play_orders", "rules"]
