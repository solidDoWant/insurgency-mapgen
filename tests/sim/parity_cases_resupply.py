"""Three rounds with a weapon cache at level 1 and at level 2: in one an attacker throws two frags at the cache, in the
others an attacker stands in its spawn zone and misses health, in one of them its grenades too. The parity guard
compares what the cache loses and when the attacker gets its things back (see `test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.curriculum import CurriculumStage
from mapgen.sim.explosive_use import FRAG
from mapgen.sim.features import Features
from mapgen.sim.jaxbatch import CACHE_HEALTH
from mapgen.sim.jaxresupply import QUICK_COUNT
from mapgen.sim.level0hook import Level0Knobs
from mapgen.sim.level1env import LEARNER_TEAM, Level0Plug, Level1Config, Level1Env, Level1Episode
from mapgen.sim.map import SimObjective, SimStage, SimZone
from tests.sim import parity_squads as squads
from tests.sim import parity_world as world

# The rounds: two frags, a bot that loses its frags before each step, and one whose life is `OLD_AGE` ticks old.
THROWS, WAITS, OLD = range(3)
ROUNDS = 3
# Longer than the quick resupplies of a new life and the delay after them.
STEPS = 185
# When the two waiting bots are hurt, and the old one gets its age.
HURT_AT = 5
HURT = 40.0
OLD_AGE = 590  # ticks: a resupply heals after 60 s, so soon after the hurt
LONG_AGO = -(10**6)  # ticks: its last resupply does not hold up the next one
FEATURES = Features(
    respawns=True, counterattacks=False, objectives="cache", stages=1, drops=True, explosives=squads.SWITCHES
)
STAGE = CurriculumStage("parity-cache", FEATURES)
KIT = (("frag", 2),)
SERVER = replace(squads.SERVER, round_time=60.0)


def _env_level1() -> Any:
    source = world.yard(sees=True)
    cache = SimObjective("cache", squads.THERE, (squads._area(squads.THERE),))
    spawn = SimZone("attack", LEARNER_TEAM, (squads.SPAWN,), (squads._area(squads.SPAWN),))
    # The opponent is the passive one: it has no orders and stands upright.
    env = Level1Env(
        # Only the explosives of the attackers damage a cache.
        replace(source.sim, attacking_team=LEARNER_TEAM, stages=(SimStage(0, cache, spawn, None),)),
        Level1Config(stage=STAGE, learners=1, opponents_count=1, rounds=ROUNDS, episode_seconds=60.0, kit=KIT),
        3,
        episode=Level1Episode((Level0Knobs(),) * ROUNDS, SERVER),
        explosive_tables=squads._yard_tables(),
        level0=Level0Plug(squads._throws, carry=squads.Asked(jnp.int32(-1), jnp.int32(-1))),
        hull_field=world.field_of(source),
    )
    area = np.full((ROUNDS, 1), squads._area(squads.THERE), np.int32)
    world.set_carry(env, squads.Asked(np.asarray([[FRAG], [squads.NOTHING], [squads.NOTHING]], np.int32), area))
    world.wait_whole_step(env)
    return env


def _env_level2() -> Any:
    # The enemy is a scripted defender with a commander who orders nothing, so it stands and does not crouch.
    return world.level2_env(
        world.yard(sees=True),
        squads.SPAWN,
        squads.THERE,
        walks=False,
        stage=STAGE,
        objective="cache",
        rounds=ROUNDS,
        kit=KIT,
        tables=squads._yard_tables(),
        server=SERVER,
        opponent_commanded=True,
        time_limit=60.0,
    )


def _health(env: Any) -> float:
    """The health of the cache in the round with the throws, from the part of the level that keeps it; 0 once it is
    destroyed."""
    for own in env.batch.hook_state:
        if "cache_health" in own:
            return 0.0 if np.asarray(own["outcome"])[THROWS] == 1 else float(np.asarray(own["cache_health"])[THROWS])
    return float(next(np.asarray(own["left"])[THROWS] for own in env.batch.hook_state if "left" in own))


class Played(NamedTuple):
    """After each step: the health of the cache, whether the waiting bot has frags, and its health and the old one's."""

    cache: np.ndarray[Any, Any]
    armed: np.ndarray[Any, Any]
    young: np.ndarray[Any, Any]
    old: np.ndarray[Any, Any]


@functools.cache
def play(level: str) -> Played:
    """The rounds in the world of `level`."""
    env = _env_level1() if level == "level1" else _env_level2()
    batch = env.batch

    def read() -> tuple[float, bool, float, float]:
        health = np.asarray(batch.state["health"])[:, 0]
        armed = bool(np.asarray(squads._hook(env)["count"])[WAITS, 0, FRAG] > 0)
        return _health(env), armed, float(health[WAITS]), float(health[OLD])

    def set_count(row: int, count: int) -> None:
        counts = np.asarray(squads._hook(env)["count"]).copy()
        counts[row, 0, FRAG] = count
        # A scripted opponent of level 1 throws what it has, and its fire would end the round.
        counts[:, 1] = 0
        squads._hook(env)["count"] = counts

    set_count(THROWS, 2)
    seen = [read()]
    # The plateau hides the enemy below it: nobody resupplies with an enemy in sight.
    waiting = [squads.SPAWN, squads.THERE]
    places = np.asarray([[squads.HERE, squads.FAR_AWAY], waiting, waiting], np.float32)
    areas = np.asarray(batch.area_at(jnp.asarray(places)))
    if level == "level2":
        from mapgen.sim.level2env import UTILITY_NONE, no_orders  # noqa: PLC0415

        idle = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (ROUNDS, 1)).copy(), no_orders(1))
        throw = idle._replace(
            utility=np.asarray([[FRAG + 1], [UTILITY_NONE], [UTILITY_NONE]], np.int32),
            utility_area=np.asarray([[squads._area(squads.THERE)], [-1], [-1]], np.int32),
        )
    for k in range(STEPS):
        batch.state["positions"], batch.state["area_index"] = places.copy(), areas.copy()
        # Nobody shoots.
        guns = world._held_guns(env)
        guns |= {name: np.zeros_like(np.asarray(guns[name])) for name in ("gun_clip", "gun_mags")}
        if k == HURT_AT:
            health = np.asarray(batch.state["health"]).copy()
            health[[WAITS, OLD], 0] = HURT
            batch.state["health"] = health
            zone = next(own for own in batch.hook_state if "born_tick" in own)
            born = np.asarray(zone["born_tick"]).copy()
            born[OLD] -= OLD_AGE
            zone["born_tick"] = born
            last = np.asarray(zone["last_tick"]).copy()
            last[OLD] = LONG_AGO
            zone["last_tick"] = last
        set_count(WAITS, 0)
        if level == "level2":
            env.set_orders(throw)
            env.set_orders(idle, side="defend")
            env.tick()
        else:
            env.step()
        seen.append(read())
    return Played(*(np.asarray(column) for column in zip(*seen, strict=True)))


def losses(level: str) -> float:
    """The health that the first frag takes from the cache, plus 1000 times the steps from there until the second frag
    has destroyed it."""
    left = play(level).cache
    assert left[0] == CACHE_HEALTH
    assert (left == 0.0).any(), "two frags do not destroy the cache"
    first, gone = int(np.argmax(left < CACHE_HEALTH)), int(np.argmax(left == 0.0))
    assert first < gone, "one frag destroys the cache"
    return float(CACHE_HEALTH - left[first] + 1e3 * (gone - first))


def refreshes(level: str) -> float:
    """The steps after which a bot that has no frags gets them again, as one number with three digits for each."""
    steps = 1 + np.flatnonzero(play(level).armed[1:])
    gaps = np.diff(steps)
    assert len(steps) == QUICK_COUNT + 1, f"{level} gives the frags back after the steps {steps}"
    assert gaps[-1] > 10 * gaps[:-1].max(), "the delay after the quick ones is not longer"
    return float(sum(int(step) * 1000**k for k, step in enumerate(steps)))


def healed(level: str) -> float:
    """The health of the bot in a young life at the end, after all its resupplies, plus 1000 times the steps until the
    one in an old life has all of its health back."""
    played = play(level)
    back = played.old[HURT_AT + 1 :] == FULL_HEALTH
    assert back.any(), "a resupply does not heal in an old life"
    return float(played.young[-1] + 1e3 * np.argmax(back))


RULES: dict[str, tuple[Callable[[str], float], float | None]] = {
    "cache_health": (losses, 0.01),
    "resupply": (refreshes, 0.0),
    "resupply_heals": (healed, 0.0),
}
NO_LEVEL_0: tuple[str, ...] = tuple(RULES)
NO_LEVEL_2: dict[str, str] = {}
