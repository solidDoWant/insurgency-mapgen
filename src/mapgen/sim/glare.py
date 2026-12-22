"""Glare: a bright light aimed at a viewer hides what is near it, as perception noise only.

A light hides a target for a viewer when three things hold. The viewer looks toward the light (inside half the
view cone). The target is close to the light in the viewer's view (inside `Glare.hide_cone` degrees of it; the
hiding falls linearly to nothing at the edge). The light shines at the viewer: a flashlight has a beam direction,
and its glare falls with the cosine of the angle between the beam and the line to the viewer (a power of it);
a light with no direction (a map lamp) shines every way. The strength also falls with the distance from the
light to the viewer, and a light is close to blinding at point-blank range. A light never hides its own bearer:
a lit flashlight makes its bearer easier to see in the dark (`lit_light`).

Only the observation layer reads the result, as the chance that a seen enemy is missed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.settings import Glare


def strength(
    glare: Glare,
    viewer: Any,
    view_yaw_deg: Any,
    *,
    source: Any,
    beam: Any,
    brightness: Any,
    xp: Any = np,
) -> Any:
    """How strongly each light blinds each viewer, 0..1, before the position of any target.

    `viewer` (..., 3) eyes, `view_yaw_deg` (...) their yaw, `source` (..., 3) light positions, `beam` (..., 3) unit
    beam directions (zeros for a light that shines every way), `brightness` (...) 0..1 shares of a full light. The
    arrays broadcast against each other."""
    to_light = source - viewer
    distance = xp.linalg.norm(to_light, axis=-1)
    unit = to_light / xp.maximum(distance, 1e-9)[..., None]
    yaw = xp.radians(view_yaw_deg)
    facing = unit[..., 0] * xp.cos(yaw) + unit[..., 1] * xp.sin(yaw)
    looking = facing >= xp.cos(xp.radians(glare.view_cone / 2.0))
    # The beam's cosine to the viewer: the viewer sits at -unit from the light.
    aimed = xp.clip(-(unit * beam).sum(axis=-1), 0.0, 1.0)
    shape = xp.where(xp.linalg.norm(beam, axis=-1) > 0.0, aimed**glare.beam_power, 1.0)
    near = 1.0 / (1.0 + (distance / glare.range) ** 2)
    return xp.clip(glare.scale * looking * shape * near * xp.clip(brightness, 0.0, 1.0), 0.0, 1.0)


def miss_chance(
    glare: Glare,
    viewer: Any,
    view_yaw_deg: Any,
    *,
    target: Any,
    source: Any,
    beam: Any,
    brightness: Any,
    own: Any = None,
    xp: Any = np,
) -> Any:
    """The chance that a viewer misses a target because of the lights, 0..1.

    Light arrays have a last-but-one axis of lights (`L`), and the result has none: `viewer` (..., 3), `target`
    (..., 3), `source` and `beam` (..., L, 3), `brightness` (..., L). `own` (..., L), when given, marks a light
    whose bearer is the target: it never hides it."""
    viewer_l = viewer[..., None, :]
    blind = strength(
        glare, viewer_l, xp.asarray(view_yaw_deg)[..., None], source=source, beam=beam, brightness=brightness, xp=xp
    )
    to_target = target[..., None, :] - viewer_l
    to_light = source - viewer_l
    t = to_target[..., :2]
    s = to_light[..., :2]
    cos = (t * s).sum(axis=-1) / xp.maximum(xp.linalg.norm(t, axis=-1) * xp.linalg.norm(s, axis=-1), 1e-9)
    off = xp.degrees(xp.arccos(xp.clip(cos, -1.0, 1.0)))
    near_light = xp.clip(1.0 - off / glare.hide_cone, 0.0, 1.0)
    hide = blind * near_light
    if own is not None:
        hide = xp.where(own, 0.0, hide)
    return 1.0 - xp.prod(1.0 - hide, axis=-1)


def lit_light(glare: Glare, level: Any, lit: Any, full_light: float, xp: Any = np) -> Any:
    """A target's light level for being seen: its area's level plus the light of a lit flashlight, which is
    `Glare.flashlight_light` of `full_light` (the level with no darkness effect). `xp` is numpy or `jax.numpy`."""
    return level + xp.where(lit, glare.flashlight_light * full_light, 0.0)
