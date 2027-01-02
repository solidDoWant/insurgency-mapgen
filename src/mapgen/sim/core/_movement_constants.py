"""Shared movement constants, action container, and pure angle helpers.

Leaf module imported by non-movement simulator kernels and helpers so they do
not depend on ``mapgen.sim.core.movement`` (and its Pallas/CUDA kinematic
pipeline). All symbols here are re-exported from ``mapgen.sim.core.movement``
for backwards compatibility.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import settings
from mapgen.sim.core.state import STANCE_STAND

# View clamping and step-up thresholds.
MAX_VIEW_PITCH: Final = 89.0
MAX_PRONE_ENTER_PITCH: Final = 10.0
MAX_STEP_UP: Final[float] = 24.0

# Eye heights above feet (units) per stance and crouched ADS lift.
STAND_EYE_HEIGHT: Final = float(EYE_HEIGHT)
CROUCH_EYE_HEIGHT: Final = 44.0
CROUCH_ADS_EYE_LIFT: Final = 9.0
PRONE_EYE_HEIGHT: Final = 16.0
STANCE_EYE_HEIGHTS: Final[tuple[float, float, float]] = (
    STAND_EYE_HEIGHT,
    CROUCH_EYE_HEIGHT,
    PRONE_EYE_HEIGHT,
)

# Prone crawl weapon-lowering and weapon-raise timings.
CRAWL_LOWER_SECONDS: Final = float(settings.GAME_VALUES.crawl_grace)
WEAPON_RAISE_SECONDS: Final = 0.25

# Default weight used when AgentState carries zero stamina_max.
DEFAULT_LOADOUT_WEIGHT: Final = 60.0


class MoveAction(NamedTuple):
    """Batched per-agent movement intent consumed by ``step_movement``.

    All leaves carry leading axes ``[B, A]``.
    """

    move_xy: jax.Array  # float32[B, A, 2]  desired ground direction (clamped to unit norm)
    yaw_delta: jax.Array  # float32[B, A]  requested yaw turn (deg)
    pitch_delta: jax.Array  # float32[B, A]  requested pitch turn (deg)
    want_stance: jax.Array  # int8[B, A]  0=stand, 1=crouch, 2=prone
    want_sprint: jax.Array  # bool[B, A]  sprint request when standing and moving forward
    want_jump: jax.Array  # bool[B, A]  jump button state (rising edge triggers takeoff)
    want_slide: jax.Array  # bool[B, A]  slide request after sprinting long enough
    want_lean: jax.Array  # int8[B, A]  -1=left, 0=none, 1=right


def idle_move_action(batch_size: int, num_agents: int) -> MoveAction:
    """Return a zeroed ``MoveAction`` requesting stand-still, no turn, no lean."""
    return MoveAction(
        move_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        yaw_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        pitch_delta=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        want_stance=jnp.full((batch_size, num_agents), STANCE_STAND, dtype=jnp.int8),
        want_sprint=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_lean=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def wrap_yaw(angle: jax.Array) -> jax.Array:
    """Wrap yaw angles in degrees into ``[-180, 180)`` using float32 arithmetic."""
    wrapped = (angle.astype(jnp.float32) + jnp.float32(180.0)) % jnp.float32(360.0) - jnp.float32(180.0)
    return jnp.where(wrapped >= jnp.float32(180.0), wrapped - jnp.float32(360.0), wrapped).astype(jnp.float32)


def clamp_pitch(pitch: jax.Array) -> jax.Array:
    """Clamp view pitch in degrees to ``[-89, 89]``."""
    return jnp.clip(pitch.astype(jnp.float32), jnp.float32(-MAX_VIEW_PITCH), jnp.float32(MAX_VIEW_PITCH))
