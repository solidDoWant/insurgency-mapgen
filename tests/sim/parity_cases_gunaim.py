"""Where a learner's gun points beside its view. The parity guard compares the levels (see `test_parity_guard.py`)."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import gunaim, level0env
from mapgen.sim.constants import TICK
from mapgen.sim.jaxguns import gun_state, gun_tables
from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0hook import Level0Switches
from tests.sim import parity_world as world

STEPS = 16
TICKS_BETWEEN_ROUNDS = 6
TURN = (1.2, 0.4)
STILL = (0.0, 0.0)
PHASE = 3.0
# The step from which a learner that holds its breath has the key down: the sights are up by then. A key that is down
# before they are starts nothing.
PRESS = 5
LEARNER = 0
OPPONENT = 1
# What the hook of level 0 tells the rest of the tick of each bot's place and rounds.
PUBLISHED = ("view", "shot_error", "kick_ahead", "kick_between", "positions")


def _played(steps: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
    views, offs, lines = (np.stack(part) for part in zip(*steps, strict=True))
    views, lines = views - [views[0, 0], 0.0], lines - [views[0, 0], 0.0]
    return {"view": views, "read": offs, "line": lines}


@functools.cache
def level0(gun_aim: bool = True, moves: bool = True, holds: bool = False) -> dict[str, np.ndarray]:
    """Of a learner that holds the trigger and turns by `TURN` a step, or with `moves` off does neither: the view and
    the offset of the gun that it read before each step, and the line of the first round of the step. With `holds` it
    has its sights up and holds its breath."""
    config = level0env.Level0Config(
        batch=1,
        episode_seconds=STEPS * TICK + 2.0,
        knob_ranges=world.GUN_NO_ERROR,
        guns="full",
        weapon=world.attacker_weapons(1)[0],
        crouch=True,
        orders=True,
        map_seeds=1,
        gun_aim=gun_aim,
        sights=holds,
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    state = state._replace(
        recoil_table=world._even(state.recoil_table)._replace(
            cycle=jnp.float32(world.CORRECTED_CYCLES[TICKS_BETWEEN_ROUNDS])
        ),
        gun_table=gun_tables([world._slow_gun(TICKS_BETWEEN_ROUNDS)]),
    )
    if gun_aim:
        assert state.motors.gun is not None
        gun = state.motors.gun._replace(phase=jnp.full_like(state.motors.gun.phase, PHASE))
        state = state._replace(motors=state.motors._replace(gun=gun))
    assert state.order is not None
    order = state.order._replace(
        fire=jnp.full(1, moves),
        crouch=jnp.zeros(1, jnp.bool_),
        prone=jnp.zeros(1, jnp.bool_),
        move_to=jnp.full(1, -1, jnp.int32),
        has_move_point=jnp.zeros(1, jnp.bool_),
        aim_at=jnp.full(1, -1, jnp.int32),
        has_aim_point=jnp.zeros(1, jnp.bool_),
        **({"sights": jnp.ones(1, jnp.bool_)} if holds else {}),
    )
    action = idle_intents(1)._replace(
        fire=jnp.full(1, moves),
        view_change=jnp.asarray([TURN if moves else STILL], jnp.float32),
    )
    stepper = jax.jit(level0env.step)

    @jax.jit
    def line(state: Any) -> Any:
        phase = jax.vmap(level0env._motor_phase, in_axes=(level0env.EPISODE_AXES, 0))(state, action)
        return phase.learner.landing.directions[0, 0]

    steps = []
    for at in range(STEPS):
        state = level0env.with_order(state, order)
        if holds:
            action = action._replace(breath=jnp.full(1, at >= PRESS))
        off = np.zeros(2) if obs.gun_off is None else np.asarray(obs.gun_off)[0]
        view = np.asarray([obs.yaw[0], obs.pitch[0]])
        leaves = np.asarray(line(state))
        result = stepper(state, action)
        state, obs = result.state, result.observation
        steps.append((view, off, leaves))
    return _played(steps)


def _turns(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """A level 0 with `world.Habits` that turns by the same angles in each step and keeps the view and the
    gun's offset that it read."""
    does, turn, _ = carry
    intents, does = world.follows(params, does, own, order)
    read = jnp.zeros(2, jnp.float32) if own.gun_off is None else own.gun_off
    return intents._replace(view_change=turn), (does, turn, jnp.concatenate([own.view, read]))


def _holds(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """`_turns` with the sights up and, from step `PRESS` on, the breath held."""
    intents, carry = _turns(params, carry, own, order)
    # The clock reads one step at the first intent.
    return intents._replace(sights=jnp.bool_(True), breath=own.now > (PRESS + 0.5) * TICK), carry


@functools.cache
def level1(
    gun_aim: bool = True, moves: bool = True, holds: bool = False
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """`level0` in level 1's world, and what the opponent, one of the game's own bots, did in it."""
    source = world.yard(sees=True)
    does = world.habits(trigger=world.HELD if moves else 0, stance=0, blind=True)
    env = world.level1_env(
        source,
        world.FLOOR_START,
        _holds if holds else _turns,
        carry=(does, np.asarray(TURN if moves else STILL, np.float32), np.zeros(4, np.float32)),
        switches=Level0Switches(gun_aim=gun_aim),
        sights=holds,
        ahead=True,
    )
    hook = world._even_recoil(env)
    cycle = jnp.full_like(hook.recoil_tables.cycle, world.CORRECTED_CYCLES[TICKS_BETWEEN_ROUNDS])
    hook.recoil_tables = hook.recoil_tables._replace(cycle=cycle)
    gun = world._slow_gun(TICKS_BETWEEN_ROUNDS)
    tables = world._hold(env, gun)
    held = world._held_guns(env)
    ready = {"wait": np.zeros((1, 2), np.float32), "racked": np.ones((1, 2), bool)}
    for name, value in (gun_state([gun, gun], tables, 1) | ready).items():
        if "gun_" + name in held:
            held["gun_" + name] = jnp.asarray(value)
    slot = env.batch.hooks.index(hook)
    if holds:
        # How long the gun's sights take is written by a tick for the next one. Level 0 knows it from the first tick on,
        # so without this the sights of level 1 start up one tick later, and the sway differs by that tick.
        seconds = np.asarray(env._engagement._sights_seconds)[np.asarray(held["gun_kit"])]
        env.batch.state["sights_seconds"] = seconds.astype(np.float32)
    if gun_aim:
        tree = world._hook_tree(env, hook, slot)
        fresh: Any = jax.tree.map(np.asarray, gunaim.initial(tree["motor"].gun.phase.shape))
        phase = fresh.phase.copy()
        phase[:, LEARNER] = PHASE
        tree["motor"] = tree["motor"]._replace(gun=fresh._replace(phase=phase))
        env.batch.hook_state[slot].update(zip(hook._names, jax.tree_util.tree_leaves(tree), strict=True))
    stay = world.move_to_area(env, world.nearest_area(source, world.FLOOR_START))
    steps, others = [], []
    for _ in range(STEPS):
        health = np.asarray(env.batch.state["health"]).copy()
        health[:] = world.UNKILLABLE
        env.batch.state["health"] = health
        env.step(stay)
        core = {name: np.asarray(env.batch.state[name])[0] for name in PUBLISHED}
        line = core["view"][LEARNER] + core["shot_error"][LEARNER] + core["kick_ahead"][LEARNER]
        read = np.asarray(world._carry_of(env)[2])[0, LEARNER]
        steps.append((read[:2], read[2:], line))
        others.append({k: v[OPPONENT] for k, v in core.items()})
        if gun_aim:
            guns = world._hook_tree(env, hook, slot)["motor"].gun
            assert not np.asarray(guns.off)[0, OPPONENT].any()
    return _played(steps), {k: np.stack([o[k] for o in others]) for k in others[0]}


def _of(level: str, moves: bool, holds: bool = False) -> np.ndarray[Any, Any]:
    played = level0(moves=moves, holds=holds) if level == "level0" else level1(moves=moves, holds=holds)[0]
    # The rounds of a gun that fires nothing have no line to compare.
    return np.concatenate([played[what].ravel() for what in ("view", "read", "line")[: 3 if moves else 2]])


def free_aim(level: str) -> np.ndarray[Any, Any]:
    """The view and the offset of its gun that a turning learner reads, and the line of each round."""
    return _of(level, moves=True)


def sway(level: str) -> np.ndarray[Any, Any]:
    """The view and the offset of its gun that a learner reads who does nothing."""
    return _of(level, moves=False)


def breath(level: str) -> np.ndarray[Any, Any]:
    """The view and the offset of its gun that a learner reads who holds its breath with its sights up."""
    return _of(level, moves=False, holds=True)


RULES: dict[str, tuple[Callable[[str], float | np.ndarray[Any, Any]], float | None]] = {
    "gun_free_aim": (free_aim, 2e-3),
    "gun_sway": (sway, 1e-3),
    "gun_breath": (breath, 1e-3),
}
NO_LEVEL_0: tuple[str, ...] = ()
NO_LEVEL_2: dict[str, str] = dict.fromkeys(
    RULES, "level 2 plays a trained level 0 through level 1's hook; the guard has none for it"
)
