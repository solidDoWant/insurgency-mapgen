"""A cell of the level-2 exam second by second through the host: the reference for the cell in one call."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim import level2exam
from mapgen.sim.constants import TICK
from mapgen.sim.level2deaths import DeathLog, _Round
from mapgen.sim.level2env import Level2Config, Level2Env


def _sent(env: Level2Env) -> list[list[tuple[int, int]]]:
    """For each round the ticks of the last second in which an attacker sent a sighting, each with the bot."""
    sent = np.asarray(env.batch.hook_state[env._memory][f"report.{env.attack_team}.event_tick"])
    now = env.batch.tick
    found: list[list[tuple[int, int]]] = [[] for _ in sent]
    for tick in range(max(now - round(1.0 / TICK) + 1, 0), now + 1):
        for r, bot in np.argwhere(sent[:, tick % sent.shape[1]] == tick):
            found[r].append((tick, int(bot)))
    return found


def cell_by_steps(env: Level2Env, commander: Any, defenders: Any) -> tuple[dict[str, Any], DeathLog]:
    """What `level2exam.play_cell` counts of `env`, and its log of deaths with every sighting."""
    config: Level2Config = env.config
    log = DeathLog([_Round() for _ in range(config.rounds)])
    seen, taken, lost, cache, without = 0.0, 0.0, 0.0, 0, 0
    kinds = np.asarray(level2exam._look(env).inputs["kinds"])
    delay = env.episode.knobs.report_delay
    while not env.done:
        before = np.asarray(env.batch.state["stages_done"]).copy()
        env.step(commander, defenders)
        state, credit = env.batch.state, env.member_credit()
        mine = slice(None, config.attackers)
        taken, lost = taken + float(credit.kills[:, mine].sum()), lost + float(credit.lost[:, mine].sum())
        if env.kits is not None:
            stage = np.clip(np.asarray(state["stage"]), 0, len(env._is_cache) - 1)
            plays = env._is_cache[stage] & ~np.asarray(state["round_over"])
            carried = np.asarray(env.kits.explosives)[np.asarray(state["kit_row"])[:, mine]]
            has = (((carried * kinds).sum(-1) > 0) & np.asarray(state["alive"])[:, mine]).any(1)
            cache, without = cache + int(plays.sum()), without + int((plays & ~has).sum())
        done = np.asarray(state["stages_done"])
        for r, events in enumerate(_sent(env)):
            one = log.rounds[r]
            one.events += [(bot, tick * TICK, delay) for tick, bot in events if tick * TICK > seen + 1e-6]
            one.deaths += [(bot, env.time) for bot in range(config.attackers) if credit.lost[r, bot] > 0]
            one.objectives += [env.time] if done[r] > before[r] else []
            one.end = env.time
        seen = env.time
    share = np.asarray(env.batch.state["stages_done"], np.float64) / max(env._objectives, 1)
    cell: dict[str, Any] = {
        "objective_success": float(share.mean()),
        "win_rate": float((share >= 1.0).mean()),
        "lives_ratio": taken / max(lost, 1.0),
        "measure": float(share.mean()),
        level2exam.ROUNDS_KEY: [[float(x), 1.0] for x in share],
        level2exam.IGNORED_GOALS: float(env.ignored_goals["defend"]),
    }
    if env.kits is not None:
        cell |= {"cache_seconds": float(cache), "cache_seconds_without_explosive": float(without)}
    return cell, log
