"""The scripted level 0's stuck recovery, on arrays: the rule of `mapgen.build.puppet_level0.StuckGuard`.

The plugin's scripted level 0 (`mapgen_drive.inc`, `GuardStuck` and `Sidestep`) does not stay stuck: a wished move
whose read speed stays below `STUCK_SPEED` for `STUCK_SECONDS` starts a recovery of `RECOVER_SECONDS`. The bot
jumps on the first tick of it and walks half ahead and half to one side, and the side changes with each recovery.
Two bots that walk at each other on one line would otherwise stay hull to hull. The constants are read from
`mapgen.build.puppet_level0`, so the plugin and the simulator cannot differ. The simulator's motor has no jump,
so the jump flag is only reported; the step aside is played.

The guard counts in ticks: the timers of the plugin are whole numbers of simulator ticks here. Only the scripted
level 0 has this rule; a learned level 0 never gets it.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax.numpy as jnp

from mapgen.build.puppet_level0 import RECOVER_SECONDS, STUCK_SECONDS, STUCK_SPEED
from mapgen.sim.constants import TICK

# The guard's timers in ticks (the plugin's seconds, rounded to a whole tick).
STUCK_TICKS: Final = round(STUCK_SECONDS / TICK)
RECOVER_TICKS: Final = round(RECOVER_SECONDS / TICK)
NEVER: Final = -1


class GuardState(NamedTuple):
    """The guard of each bot: the tick its wished move started to stay blocked (`NEVER`: not blocked), the tick its
    recovery ends and the side of its last recovery (1 right, -1 left)."""

    blocked_since: Any
    recover_until: Any
    side: Any


def guard_state(*shape: int) -> GuardState:
    """The guards of the bots of `shape` at rest: the first recovery goes to the right, as the plugin's does."""
    return GuardState(
        jnp.full(shape, NEVER, jnp.int32), jnp.full(shape, NEVER, jnp.int32), jnp.full(shape, -1, jnp.int32)
    )


def guard_step(state: GuardState, tick: Any, wished: Any, read_speed: Any) -> tuple[GuardState, Any, Any]:
    """One tick of every guard: the new state, whether a recovery (and its jump) starts this tick, and the side of each
    bot in a recovery (0 for the others), the start tick included. `wished` is the asked move speed and `read_speed`
    the horizontal speed read after the last tick; the rule is `StuckGuard.tick`."""
    recovering = tick < state.recover_until
    clear = ~(wished > 0.0) | (read_speed >= STUCK_SPEED)
    began = state.blocked_since != NEVER
    starts = ~recovering & ~clear & began & (tick - state.blocked_since >= STUCK_TICKS)
    # A recovery returns before the block is looked at, and a start ends the block.
    since = jnp.where(
        recovering, state.blocked_since, jnp.where(clear | starts, NEVER, jnp.where(began, state.blocked_since, tick))
    )
    side = jnp.where(starts, -state.side, state.side)
    until = jnp.where(starts, tick + RECOVER_TICKS, state.recover_until)
    return GuardState(since, until, side), starts, jnp.where(recovering | starts, side, 0)


def recovery_direction(dx: Any, dy: Any, side: Any) -> Any:
    """The unit move of a recovering bot on the map plane: half ahead, half to `side` of the wished move (`dx`, `dy`);
    zero when the wished move is zero."""
    x, y = dx + dy * side, dy - dx * side
    length = jnp.hypot(x, y)
    safe = jnp.where(length > 0.0, length, 1.0)
    return jnp.stack([x / safe, y / safe], axis=-1)
