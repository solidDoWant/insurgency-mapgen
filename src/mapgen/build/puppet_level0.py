"""Level 0 of the puppets, as the `mapgen_puppet` plugin runs it every tick.

The brain decides at 10 Hz and sends an intent (`mapgen.sim.intent`); the plugin holds the latest intent
and turns it into a user command in every tick of `OnPlayerRunCmd` (64 per game second). This module is
the Python form of the plugin's per-tick aim, so its rules can be tested; the plugin source carries the
same constants. It follows the shared aim model of `mapgen.sim.kinematics`:

- A new aim target is not turned to until `MIN_REACTION` seconds after the plugin first holds it.
- The view then turns at most `TURN_RATE` degrees per second toward the target plus the aim error.
- The aim error is drawn by the brain once per new target (`AimErrors`), so the plugin needs no random
  source of its own and a recorded stream replays the same errors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mapgen.sim.intent import PEEK, STRAFE_SHOOT, Intent
from mapgen.sim.limits import AIM_ERROR_DEG, MIN_REACTION, TURN_RATE

AimKey = tuple[str, object] | None


def aim_key(intent: Intent) -> AimKey:
    """What the intent aims at, as the plugin compares it from one intent to the next.

    An agent first, then a point, then the point of a peek or a strafe-shoot; None aims nowhere.
    """
    if intent.aim_at is not None:
        return ("agent", intent.aim_at)
    if intent.aim_point is not None:
        return ("point", intent.aim_point)
    p = intent.primitive
    if p is not None and p.kind in (PEEK, STRAFE_SHOOT):
        return ("point", p.point)
    return None


def wrap(angle: float) -> float:
    """The angle in degrees in [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


def turn_toward(current: float, wanted: float, step: float) -> float:
    """`current` turned toward `wanted` by at most `step` degrees, the short way round."""
    delta = max(-step, min(step, wrap(wanted - current)))
    return current + delta


class AimErrors:
    """The brain's aim errors: one (yaw, pitch) draw in degrees per player for each new aim target."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._held: dict[int, tuple[AimKey, tuple[float, float]]] = {}

    def error(self, player: int, intent: Intent) -> tuple[float, float]:
        key = aim_key(intent)
        held = self._held.get(player)
        if held is not None and held[0] == key:
            return held[1]
        error = (0.0, 0.0)
        if key is not None:
            error = (float(self._rng.normal(0.0, AIM_ERROR_DEG)), float(self._rng.normal(0.0, AIM_ERROR_DEG)))
        self._held[player] = (key, error)
        return error


@dataclass
class TickAim:
    """One puppet's view between intents: `tick` runs once per game tick, as `OnPlayerRunCmd` does."""

    yaw: float = 0.0
    pitch: float = 0.0
    _key: AimKey = None
    _since: float = 0.0

    def tick(
        self, key: AimKey, wanted: tuple[float, float] | None, error: tuple[float, float], now: float, dt: float
    ) -> tuple[float, float]:
        """Turn for the tick at `now`; `wanted` is the (yaw, pitch) to the target, or None when it is gone."""
        if key != self._key:
            self._key = key
            self._since = now
        if wanted is not None and now >= self._since + MIN_REACTION - 1e-9:
            step = TURN_RATE * dt
            self.yaw = wrap(turn_toward(self.yaw, wanted[0] + error[0], step))
            self.pitch = turn_toward(self.pitch, wanted[1] + error[1], step)
        return self.yaw, self.pitch


__all__ = ["AimErrors", "AimKey", "TickAim", "aim_key", "turn_toward", "wrap"]
