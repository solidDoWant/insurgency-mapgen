"""The sizes and times of level 0's movement primitives and of its aim, shared with the puppet plugin."""

from __future__ import annotations

CORNER_RADIUS = 60.0
PIE_SWEEP = 90.0
PEEK_OFFSET = 40.0
PEEK_HOLD = 0.4
STRAFE_PERIOD = 0.6
STRAFE_SPEED_FACTOR = 0.5
FIRE_CONE = 5.0
# Positions of the aim target a bot remembers for its tracking lag, one for each step.
TRACK_HISTORY = 64
# A walking bot nearer than this (units) to the point it walks to keeps the direction of its view and levels it, as the
# game's path follower does (`stock_bot.look_ahead` in `tests/fixtures/engine_golden.json`).
LOOK_AHEAD_MIN = 48.0
# Above this speed (units a second) a slide ends at what it meets, and breaks what breaks
# (`CINSGameMovement::HandleCustomCollision`).
SLIDE_IMPACT_SPEED = 120.0
