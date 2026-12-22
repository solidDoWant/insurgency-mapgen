"""The parity cases of a bot's reaction time, and of what a drawn kit may hold: its supply points and what its class may
buy.

**Reaction.** A bot asks for the same small turn at every step. It gets a target to aim at, and later another one. Its
view stands still while it reacts to each, at the same steps in level 0 and in level 1.

**Kits.** Levels 1 and 2 deal the kits of a match when they build their world, and play the dealt table. That each life
plays its row is checked in `test_level1_drawn_kits.py` and `test_level2_drawn_kits.py`. Both cases read the table that
the built world holds. They look its items up in the theater document, not through the functions that dealt them."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level1env, live_classes
from mapgen.sim.kit_draw import DrawnKit
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level2env import Level2Env
from mapgen.sim.limits import MIN_REACTION
from tests.sim import parity_world as world
from tests.sim import test_level1_drawn_kits as level1
from tests.sim import test_level2_drawn_kits as level2

SEED = 5
# The steps at which the bot gets its two targets, to its sides, and the steps that a case plays.
AIMS: tuple[tuple[int, tuple[float, float, float]], ...] = ((3, (0.0, 900.0, 40.0)), (12, (900.0, -900.0, 40.0)))
STEPS = 20
TURN = 4.0
# So few points that the limit decides what many kits hold.
POINTS = 12


def _turn_and_aim(step: Any) -> dict[str, Any]:
    """What the bot asks for at `step`: a turn at every step, and the newest target."""
    newest = sum((step >= at).astype(jnp.int32) for at, _ in AIMS)
    points = jnp.asarray([(0.0, 0.0, 0.0), *(point for _, point in AIMS)], jnp.float32)
    return {
        "aim_at": jnp.int32(-1),
        "has_aim_point": newest > 0,
        "aim_point": points[newest],
        "view_change": jnp.asarray([TURN, 0.0], jnp.float32),
        "fire": jnp.bool_(False),
        "reload": jnp.bool_(False),
    }


def _level0_that_aims(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, own
    return to_intents(order)._replace(**_turn_and_aim(carry)), carry + 1


def _yaws(level: str) -> list[float]:
    """The yaw of the bot before the first step and after each."""
    if level == "level0":
        state, obs = world._start_level0(STEPS, world.attacker_weapons(1)[0])
        reaction = jnp.full_like(state.motors.reaction_time, MIN_REACTION)
        state = state._replace(motors=state.motors._replace(reaction_time=reaction))
        stepper, yaws = jax.jit(level0env.step), [float(state.motors.yaw[0, 0])]
        for k in range(STEPS):
            asked = {name: value[None] for name, value in _turn_and_aim(jnp.int32(k)).items()}
            action = world._standing(level0env.scripted_policy(obs, jax.random.key(k)))._replace(**asked)
            result = stepper(state, action)
            state, obs = result.state, result.observation
            yaws.append(float(state.motors.yaw[0, 0]))
        return yaws
    source = world.yard()
    # Training draws the time of each bot, as at level 0.
    with mock.patch.dict(level1env.KNOB_RANGES, reaction_time=(MIN_REACTION, MIN_REACTION)):
        env = world.level1_env(source, world.FLOOR_START, _level0_that_aims, carry=np.int32(0))
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    yaws = [float(np.asarray(env.batch.state["view"])[0, 0, 0])]
    for _ in range(STEPS):
        env.step(stay)
        yaws.append(float(np.asarray(env.batch.state["view"])[0, 0, 0]))
    return yaws


def _reaction(level: str) -> float:
    """The steps in which the view stands still, one bit for each step."""
    still = np.abs((np.diff(_yaws(level)) + 180.0) % 360.0 - 180.0) < TURN / 2
    for at, _ in AIMS:
        assert not still[at - 1], f"{level}: the view stands still before step {at}, when a target comes"
        assert still[at], f"{level}: the bot turns at once at the target of step {at}"
    assert not still[-1], f"{level}: the bot never turns to its last target"
    return float(sum(1 << i for i in np.flatnonzero(still)))


@functools.cache
def _dealt(level: str) -> tuple[DrawnKit, ...]:
    """The kit of every life of two teams of three in two rounds, as the level's world holds them."""
    env: Level1Env | Level2Env
    if level == "level1":
        env = level1._env(seed=SEED, learners=3, opponents_count=3, rounds=2, kit_budget=POINTS)
    else:
        env = Level2Env(level2._sim(), replace(level2.CONFIG, kit_budget=POINTS), SEED)
    assert env.kits is not None
    return tuple(env.kits.kits[k] for k in env.kits.lives.ravel())


@functools.cache
def _theater() -> dict[str, Any]:
    return live_classes.load()


def _items(kit: DrawnKit) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Each purchase of a kit: its kind, its name and its row of the theater."""
    bought = [("weapon", w) for w in kit.weapons()]
    bought += [("weapon_upgrade", u) for gun in kit.guns for u in gun.upgrades]
    bought += [("gear", g) for g in kit.gear]
    for kind, name in bought:
        yield kind, name, _theater()["items"][kind][name]


def _supply_points(level: str) -> float:
    """What all the kits of a level cost by the theater's prices. No kit costs more than the round's points."""
    costs = [sum((row["cost"] or {"value": 0})["value"] for *_, row in _items(kit)) for kit in _dealt(level)]
    assert max(costs) <= POINTS, f"{level} deals a kit for {max(costs)} of {POINTS} supply points"
    return float(sum(costs))


def _class_access(level: str) -> float:
    """How many items that only some classes may buy the kits of a level hold. Each class lists every one that it holds,
    and its team has access to every item of its kit."""
    limited = 0
    for kit in _dealt(level):
        allowed = {entry["value"] for entry in _theater()["classes"][kit.template]["allowed_items"]}
        for kind, name, row in _items(kit):
            assert row["teams"] is None or kit.team in row["teams"]["value"], f"{level}: {kit.team} buys {name}"
            if row["restricted"] is not None and row["restricted"]["value"]:
                assert f"{kind}:{name}" in allowed, f"{level}: {kit.template} buys {name}"
                limited += 1
    assert limited > 0, "no kit holds an item that a class must list"
    return float(limited)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray], float | None]] = {
    "reaction_time": (_reaction, 0.0),
    "kit_supply_points": (_supply_points, 0.0),
    "kit_class_access": (_class_access, 0.0),
}
NO_LEVEL_0: tuple[str, ...] = ("kit_supply_points", "kit_class_access")
NO_LEVEL_2: dict[str, str] = {
    "reaction_time": "level 2 moves its bots' motors with level 1's code (`Level0Hook`) and the same time",
}
