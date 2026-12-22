"""Concealment: how deep a line of sight runs through cover that hides without blocking.

The cover is a set of balls: the smoke clouds the grenade model keeps in the core state, and the foliage volumes
of `mapgen.sim.settings.Concealment`. `mapgen.sim.sight` turns the depth into the chance that one of our
bots sees a target, and the observation layer into an error of its position. Shots and hits do not read it.
"""

from __future__ import annotations

from typing import Any

from mapgen.sim.explosive_use import DEFAULT_SMOKE_LIFE_TICKS, smoke_radii


def depth_through(xp: Any, eyes: Any, targets: Any, *, centers: Any, radii: Any, density: Any) -> Any:
    """P x A: for each eye and target, the length of the line between them inside each ball times the ball's
    density, summed over the balls. `eyes` is P x 3, `targets` A x 3, `centers` C x 3, `radii` and `density` C
    (a density of 0 switches a ball off). `xp` is `numpy` or `jax.numpy`."""
    start = eyes[:, None, None, :]
    line = targets[None, :, None, :] - start
    a = xp.maximum((line**2).sum(-1), 1e-9)
    offset = start - centers[None, None, :, :]
    b = (offset * line).sum(-1)
    c = (offset**2).sum(-1) - radii[None, None, :] ** 2
    disc = b**2 - a * c
    root = xp.sqrt(xp.maximum(disc, 0.0))
    t0 = xp.clip((-b - root) / a, 0.0, 1.0)
    t1 = xp.clip((-b + root) / a, 0.0, 1.0)
    chord = xp.where(disc > 0.0, (t1 - t0) * xp.sqrt(a), 0.0)
    return (chord * density[None, None, :]).sum(-1)


def cover_volumes(
    xp: Any,
    foliage: Any,
    *,
    smoke_center: Any,
    smoke_until: Any,
    smoke_radius: float | None,
    tick: Any,
    smoke_life: int = DEFAULT_SMOKE_LIFE_TICKS,
    smoke_density: float = 1.0,
    dust: Any = None,
) -> dict[str, Any]:
    """The balls of cover as `depth_through` takes them (`centers`, `radii`, `density`): the foliage volumes
    (x, y, z, radius, density), then the smoke clouds while they are up (`tick < until`), each the growing sphere
    of `smoke_radii` with density `smoke_density` (the skill knob `smoke.concealment`).
    `smoke_center` (C x 3) and `smoke_until` (C) are None with no smoke. `dust` (C) marks the clouds that are dust."""
    centers = [xp.asarray([v[:3] for v in foliage], xp.float32).reshape(-1, 3)]
    radii = [xp.asarray([v[3] for v in foliage], xp.float32)]
    density = [xp.asarray([v[4] for v in foliage], xp.float32)]
    if smoke_radius is not None and smoke_center is not None and smoke_until is not None:
        centers.append(xp.asarray(smoke_center, xp.float32))
        now = smoke_radii(xp, smoke_until, peak=smoke_radius, tick=tick, life=smoke_life, dust=dust)
        radii.append(now.astype(xp.float32))
        density.append((tick < smoke_until).astype(xp.float32) * smoke_density)
    return {
        "centers": xp.concatenate(centers),
        "radii": xp.concatenate(radii),
        "density": xp.concatenate(density),
    }
