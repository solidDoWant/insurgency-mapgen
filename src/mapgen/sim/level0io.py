"""Level 0's input and output, the same in its own trainer and under level 1.

`Level0Input` is what one bot knows of itself: all of it the bot's own, nothing of an enemy. `level0_features` is
the one builder of a level-0 network's input from it and the order: the level-0 trainer with `orders` on
(`mapgen.sim.trainer.features`) and the level-1 hook (`mapgen.sim.level0hook.learned_level0`) both call it, so the
network reads under level 1 exactly what it trained on. `action_intents` is the one decode of the network's output
(the move offset, the view change and the choice bits) into motor intents, which both call too.

Every function takes leading axes: one bot's arrays or a batch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import episode_record
from mapgen.sim.jaxmotor import (
    LEAN_LEFT,
    LEAN_NONE,
    LEAN_RIGHT,
    NO_PRIMITIVE,
    PEEK,
    PIE_CORNER,
    IntentArrays,
    idle_intents,
)
from mapgen.sim.level0order import DRAW_SECONDS, Order
from mapgen.sim.level0orderinput import ORDER_FEATURES, order_features
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.micromaps import SPACING

# The output of a level-0 network: the move as an offset of the bot (x, y, z in `MOVE_SCALE` units), the view
# change (yaw and pitch in `VIEW_SCALE` degrees), then the choices fire, peek, pie corner, side (set: right, clear:
# left) and reload. A network with lean on also gives `LEAN_CHOICES` (slide, lean left, lean right), one with
# crouch on `CROUCH_CHOICES` after those, one with a launcher `SWITCH_CHOICES` after those (launcher out: set), and
# one with the fire mode `FIRE_MODE_CHOICES` after those (burst: set).
MOVE: Final = 3
VIEW: Final = 2
GAUSSIAN: Final = MOVE + VIEW
CHOICES: Final = 5
ACTION: Final = GAUSSIAN + CHOICES
LEAN_CHOICES: Final = 3
CROUCH_CHOICES: Final = 1
SWITCH_CHOICES: Final = 1
# The inputs of a level 0 with a launcher: the launcher is out, and a switch to or from it is still under way.
LAUNCHER_FEATURES: Final = 2
FIRE_MODE_CHOICES: Final = 1
# The inputs of a level 0 with the fire mode: the mode it asked for last step (burst set), and the share of its burst
# left to fire.
FIRE_MODE_FEATURES: Final = 2
MOVE_SCALE: Final = SPACING
VIEW_SCALE: Final = episode_record.VIEW_SCALE
# A choice column above this asks for its choice.
CHOICE_THRESHOLD: Final = 0.5
# The rounds of a full magazine of the commonest rifle, the scale of the ammunition estimate.
AMMO_SCALE: Final = 30.0
# The bot's own columns of `level0_features` before the ray ring: velocity (3), view (2), crouched, reloading,
# weapon ready and the ammunition estimate.
OWN_FEATURES: Final = 3 + 2 + 3 + 1


class Level0Input(NamedTuple):
    """What one bot knows of itself for level 0: all of it the bot's own, nothing of an enemy."""

    position: Any  # 3
    view: Any  # 2: yaw and pitch, degrees
    velocity: Any  # 3: units per second
    crouched: Any
    ammo_estimate: Any  # the bot's own estimate of the rounds in its gun
    reloading: Any
    weapon_ready: Any  # the weapon is raised and can fire
    rays: Any  # the ray ring (`mapgen.sim.rays`), one row per ray: distance, floor and crouch gain
    now: Any  # seconds since the round began
    sprint_time: Any  # seconds sprinted without a break
    round_by_round: Any  # the held weapon loads one round at a time
    throw_point: Any  # 3: the point of the area the order throws at (the bot's position with no throw)
    draw_seconds: Any = DRAW_SECONDS  # the held weapon's draw time
    # With a launcher (else None): the launcher is out, and a switch to or from it is still under way.
    launcher_out: Any = None
    launcher_switching: Any = None
    # With the fire mode (else None): the mode asked last step (burst set), and the share of the burst left to fire.
    fire_burst: Any = None
    burst_left: Any = None


def feature_width(rays: int, *, launcher: bool = False, fire_mode: bool = False) -> int:
    """The width of `level0_features` with a ring of `rays` rays, the launcher's inputs when `launcher` and the fire
    mode's when `fire_mode`."""
    return (
        OWN_FEATURES
        + 3 * rays
        + (LAUNCHER_FEATURES if launcher else 0)
        + (FIRE_MODE_FEATURES if fire_mode else 0)
        + ORDER_FEATURES
    )


def level0_features(own: Level0Input, order: Order) -> jax.Array:
    """The input of a level-0 network that takes orders: the bot's own state scaled to about 1, the ray ring as three
    runs (every ray's distance, then every floor, then every crouch gain), the launcher's inputs and then the fire
    mode's when `own` has them, then the order in level 0's one order encoding
    (`mapgen.sim.level0orderinput.order_features`). Nothing else: no route, no target, no knob."""
    rays = jnp.asarray(own.rays, jnp.float32)
    ring = jnp.swapaxes(rays, -1, -2).reshape(*rays.shape[:-2], -1)
    flags = jnp.stack(
        [jnp.asarray(own.crouched), jnp.asarray(own.reloading), jnp.asarray(own.weapon_ready)], axis=-1
    ).astype(jnp.float32)
    parts = [
        jnp.asarray(own.velocity, jnp.float32) / MAX_SPEED,
        jnp.asarray(own.view, jnp.float32) / 180.0,
        flags,
        jnp.asarray(own.ammo_estimate, jnp.float32)[..., None] / AMMO_SCALE,
        ring,
    ]
    if own.launcher_out is not None:
        parts += [
            jnp.asarray(own.launcher_out, jnp.float32)[..., None],
            jnp.asarray(own.launcher_switching, jnp.float32)[..., None],
        ]
    if own.fire_burst is not None:
        parts += [
            jnp.asarray(own.fire_burst, jnp.float32)[..., None],
            jnp.asarray(own.burst_left, jnp.float32)[..., None],
        ]
    parts += [
        jnp.asarray(order_features(order, own.position), jnp.float32),
    ]
    return jnp.concatenate(parts, axis=-1)


def action_intents(
    position: Any,
    action: Any,
    peek_point: Callable[[], Any],
    aim_at: Callable[[int], Any] | None = None,
    *,
    crouch: bool = True,
) -> IntentArrays:
    """The motor intents of a batch of network outputs (`action`, batch x columns) for bots at `position`: move to
    the offset point, turn the view, fire, and a peek (about the point `peek_point()` gives) or a pie corner (around
    the offset point) on the side asked, and reload. The aim target is `aim_at(batch)`, or the idle one without it.
    Both are functions so the caller's program computes them where it always did.

    An action with one more column than `ACTION` (the slide bit) also asks for a slide. Two more after it
    (`LEAN_CHOICES` in all) ask for a lean left and a lean right (both or neither: upright). One more after those
    (`CROUCH_CHOICES`) asks to crouch, read only with `crouch` (a network with a launcher but no crouch has the column
    and the motor never sees it), one more (`SWITCH_CHOICES`) asks for the launcher out (set) or away (clear), and
    one more (`FIRE_MODE_CHOICES`) asks for burst fire. Without those columns the slide is off and the lean, crouch,
    switch and fire mode are left out."""
    lean = None
    if action.shape[1] >= ACTION + LEAN_CHOICES:
        left = action[:, ACTION + 1] > CHOICE_THRESHOLD
        right = action[:, ACTION + 2] > CHOICE_THRESHOLD
        lean = jnp.where(left & ~right, LEAN_LEFT, jnp.where(right & ~left, LEAN_RIGHT, LEAN_NONE)).astype(jnp.int32)
    asked_crouch = crouch and action.shape[1] > ACTION + LEAN_CHOICES
    crouch_bit = action[:, ACTION + LEAN_CHOICES] > CHOICE_THRESHOLD if asked_crouch else None
    switch_at = ACTION + LEAN_CHOICES + CROUCH_CHOICES
    switch = action[:, switch_at] > CHOICE_THRESHOLD if action.shape[1] > switch_at else None
    mode_at = switch_at + SWITCH_CHOICES
    burst = action[:, mode_at] > CHOICE_THRESHOLD if action.shape[1] > mode_at else None
    batch = action.shape[0]
    point = position + action[:, :MOVE] * MOVE_SCALE
    peek, pie = action[:, GAUSSIAN + 1] > CHOICE_THRESHOLD, action[:, GAUSSIAN + 2] > CHOICE_THRESHOLD
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_),
        move_point=point,
        **({} if aim_at is None else {"aim_at": aim_at(batch)}),
        view_change=(action[:, MOVE:GAUSSIAN] * VIEW_SCALE).astype(jnp.float32),
        fire=action[:, GAUSSIAN] > CHOICE_THRESHOLD,
        primitive=jnp.where(pie, PIE_CORNER, jnp.where(peek, PEEK, NO_PRIMITIVE)).astype(jnp.int32),
        primitive_point=jnp.where(pie[:, None], point, peek_point()),
        primitive_side=jnp.where(action[:, GAUSSIAN + 3] > CHOICE_THRESHOLD, 1, -1).astype(jnp.int32),
        reload=action[:, GAUSSIAN + 4] > CHOICE_THRESHOLD,
        slide=action[:, ACTION] > CHOICE_THRESHOLD if action.shape[1] > ACTION else jnp.zeros(batch, jnp.bool_),
        lean=lean,
        **({} if crouch_bit is None else {"crouch": crouch_bit}),
        switch=switch,
        **({} if burst is None else {"burst": burst}),
    )


__all__ = [
    "ACTION",
    "AMMO_SCALE",
    "CHOICES",
    "CROUCH_CHOICES",
    "FIRE_MODE_CHOICES",
    "FIRE_MODE_FEATURES",
    "GAUSSIAN",
    "LAUNCHER_FEATURES",
    "LEAN_CHOICES",
    "MOVE",
    "OWN_FEATURES",
    "SWITCH_CHOICES",
    "VIEW",
    "Level0Input",
    "action_intents",
    "feature_width",
    "level0_features",
]
