"""How a stock bot keeps away from its teammates.

Static read of `CINSNextBot::AvoidPlayers` (`server_srv.so`), which the engine calls on the finished move command of
each stock bot, whether it walks or stands. Every living teammate within `REACH` pushes the bot straight away from
itself, with a weight that falls from 1 to 0 over that distance. The sum is made one unit long, and `PUSH` units a
second along it go onto the move. Players and the bots that stand for them (puppets) get no such push. Teammates do
not block each other.
"""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim._jaxmotor_kinematics import NO_PRIMITIVE, IntentArrays

REACH: Final = 72.0
PUSH: Final = 50.0


def push_of(at: Any, positions: Any, mates: Any) -> jax.Array:
    """The push (x, y; units a second) on each of the bots at `at` (B x 3) from the agents at `positions` (A x 3).
    `mates` (B x A) says who is a living teammate of whom."""
    away = at[:, None] - positions[None]
    gap = jnp.linalg.norm(away, axis=-1)
    weight = jnp.where(mates & (gap < REACH), 1.0 - gap / REACH, 0.0) / jnp.maximum(gap, 1e-6)
    total = (away * weight[..., None]).sum(axis=1)
    length = jnp.linalg.norm(total, axis=-1, keepdims=True)
    result: jax.Array = jnp.where(length > 1e-6, total / jnp.maximum(length, 1e-6), 0.0)[:, :2] * PUSH
    return result


def pushed(  # noqa: PLR0917 - a bot's move and what it walks to
    intents: IntentArrays, at: Any, walk_to: Any, has_walk: Any, push: Any, speed: Any, dt: float
) -> tuple[IntentArrays, Any]:
    """The intents and walk points of bots at `at` (B x 3) with `push` (B x 2) on their move. A bot that walks at
    `speed` (B) heads to the side by that much, less as it arrives. One that stands is moved by the push alone."""
    on = jnp.any(push != 0.0, axis=-1) & (intents.primitive == NO_PRIMITIVE)
    goal = jnp.where(intents.has_move_point[:, None], intents.move_point, walk_to)
    left = jnp.linalg.norm((goal - at)[:, :2], axis=-1)
    walks = (intents.has_move_point | has_walk) & (left > PUSH * dt)
    aside = push * (left / jnp.maximum(speed, 1.0))[:, None]
    to = jnp.where(walks[:, None], goal[:, :2] + aside, at[:, :2] + push * dt)
    to = jnp.concatenate([to, jnp.where(walks, goal[:, 2], at[:, 2])[:, None]], axis=-1)
    slow = jnp.where(on & ~walks, PUSH, intents.speed)
    moved = intents._replace(
        move_point=jnp.where((on & (intents.has_move_point | ~walks))[:, None], to, intents.move_point),
        has_move_point=intents.has_move_point | (on & ~walks),
        speed=slow.astype(jnp.float32),
    )
    return moved, jnp.where((on & walks)[:, None], to, walk_to)


__all__ = ["PUSH", "REACH", "push_of", "pushed"]
