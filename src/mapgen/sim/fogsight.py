"""How fog cuts sight in the simulator.

This is a rule of this project, not a copy of a game rule: the game's own bots refuse a target only where the fog
hides 95% of it, which our maps never reach within the 5,000 units that such a bot sees. The owner asked that bots
lose sight of targets in fog, so the chance to see a target falls with the fog the line of sight crosses.

The fog is the map's first `env_fog_controller` (the master). Its fog is nothing up to `start` and rises in a
straight line to `max_density` at `end`, as the client draws it. A target at distance `d` is seen with the chance
`1 - max_density * ramp(d)` for `d < end`, and never seen from `end` on. The fog volumes are not used: on every
corpus map they change only the post-process, not the distance (`docs/design/game-mechanics.md`). Rain is not
modelled. A map without a fog controller has no fog rule at all."""

from __future__ import annotations

from typing import Any

from mapgen.sim.map import SimMap


def master_fog(sim_map: SimMap) -> tuple[float, float, float] | None:
    """`(start, end, max_density)` of the master fog controller, or None when the map has no fog or its fog
    cannot hide anything (an end not past the start)."""
    if not sim_map.fog_controllers:
        return None
    fog = sim_map.fog_controllers[0]
    if fog.end <= fog.start:
        return None
    return (fog.start, fog.end, fog.max_density)


def ramp(xp: Any, distance: Any, start: Any, end: Any, per_unit: Any = None) -> Any:
    """The share of the fog's full density at `distance`: 0 up to `start`, 1 from `end` on. `per_unit` is
    `1 / (end - start)`, for a caller that knows it."""
    past = distance - start
    return xp.clip(past / (end - start) if per_unit is None else past * per_unit, 0.0, 1.0)


def see_chance(  # noqa: PLR0917
    xp: Any, distance: Any, start: Any, end: Any, max_density: Any, per_unit: Any = None
) -> Any:
    """The chance to see a target at `distance` (game units) through the fog. `xp` is `numpy` or `jax.numpy`."""
    chance = xp.clip(1.0 - max_density * ramp(xp, distance, start, end, per_unit), 0.0, 1.0)
    return xp.where(distance >= end, 0.0, chance)
