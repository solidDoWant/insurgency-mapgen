"""How lit each nav area is, from the compiled map's light entities.

The light level comes from the light entities in the BSP's entity lump (read by
srctools), not from the lightmaps: srctools reads the entities and their keys,
but it does not decode the lightmap lump, and a hand-written lightmap reader is
what the project's library rule forbids. Shadows come from rays on the collision
mesh (trimesh), the same mesh line of sight uses.

The level is measured at one point per area: its centre at eye height. It sums:

- each ``light`` and ``light_spot`` that a ray from the eye reaches unblocked,
  as its brightness (the fourth number of ``_light``, weighted by the colour's
  Rec. 709 luma) times the compiler's attenuation. The compiler scales the
  attenuation so that the light has its set brightness at 100 units:
  ``(c + 100 l + 10000 q) / (c + l d + q d^2)`` from the keys
  ``_constant_attn``, ``_linear_attn`` and ``_quadratic_attn`` (only the
  quadratic term when all three are 0). A light past its
  ``_zero_percent_distance``, or past ``LIGHT_RANGE``, adds nothing. A spot adds
  its full share inside ``_inner_cone``, nothing outside ``_cone``, and a
  linear blend (in the cosine of the angle) between them;
- the ``light_environment`` sun (``_light``) when a ray from the eye against
  the sun's direction leaves the mesh (sky sides are not in it, so it reaches
  the sky);
- its sky light (``_ambient``) times the share of ``SKY_DIRECTIONS`` whose rays
  leave the mesh.

Static props are not in the mesh unless the caller passes them, so they cast
no shadow. Texture lights (``lights.rad``) and light bounces are not counted.

Each area also keeps its ``GLARE_SOURCES`` strongest visible sources (the sun
or a light), with their position and their light at the eye: what a viewer
there could face.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt
from srctools import Entity
from srctools.bsp import BSP

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.nav import Vec3

LIGHT_RANGE: Final = 4096.0  # beyond this a point light adds nothing
SUN_DISTANCE: Final = 32768.0  # how far the sun and sky rays go
GLARE_SOURCES: Final = 4
# Rec. 709 luma weights of the red, green and blue of a light's colour.
_LUMA: Final = (0.2126, 0.7152, 0.0722)
# Straight up and 8 directions 45 degrees above the horizon, for the sky light.
SKY_DIRECTIONS: Final = tuple(
    [(0.0, 0.0, 1.0)]
    + [
        (math.cos(math.radians(a)) * math.sqrt(0.5), math.sin(math.radians(a)) * math.sqrt(0.5), math.sqrt(0.5))
        for a in range(0, 360, 45)
    ]
)
_ROUND: Final = 4  # decimals kept, so the JSON does not carry float noise


@dataclass(frozen=True)
class LightSource:
    """A light a viewer in an area faces: where it is and how much light it gives at the area's eye."""

    kind: str  # light, light_spot or sun
    position: Vec3  # for the sun, a point SUN_DISTANCE away along its direction
    light: float


@dataclass(frozen=True)
class _PointLight:
    kind: str
    origin: npt.NDArray[np.float64]
    brightness: float
    attenuation: tuple[float, float, float]  # constant, linear, quadratic
    zero_distance: float
    direction: npt.NDArray[np.float64] | None  # spots only
    cos_inner: float
    cos_outer: float


@dataclass(frozen=True)
class _Sky:
    to_sun: npt.NDArray[np.float64]  # unit vector from a point towards the sun
    sun: float
    ambient: float


def _floats(text: str, count: int) -> list[float]:
    values = []
    for part in text.split()[:count]:
        try:
            value = float(part)
        except ValueError:
            value = 0.0
        values.append(value if math.isfinite(value) else 0.0)
    return values + [0.0] * (count - len(values))


def brightness(text: str) -> float:
    """The light of a `_light` or `_ambient` value ("r g b brightness"): brightness times the colour's luma."""
    r, g, b, level = _floats(text, 4)
    luma = (_LUMA[0] * r + _LUMA[1] * g + _LUMA[2] * b) / 255
    return max(0.0, level * luma)


def _number(ent: Entity, key: str) -> float:
    return _floats(ent[key, "0"], 1)[0]


def _direction(ent: Entity) -> npt.NDArray[np.float64]:
    """The unit vector a light points along, from `angles` (pitch yaw roll) with `pitch` overriding the pitch."""
    pitch, yaw, _ = _floats(ent["angles", "0 0 0"], 3)
    if ent["pitch", ""].strip():
        pitch = _number(ent, "pitch")
    p, y = math.radians(pitch), math.radians(yaw)
    # Lights read the pitch with the opposite sign of other entities: -90 points straight down
    # (the stock ceiling spots and every stock sun have a negative pitch).
    return np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)], dtype=np.float64)


def _point_light(ent: Entity) -> _PointLight | None:
    level = brightness(ent["_light", ""])
    if level <= 0:
        return None
    origin = np.array(_floats(ent["origin", ""], 3), dtype=np.float64)
    c, lin, q = (max(0.0, _number(ent, k)) for k in ("_constant_attn", "_linear_attn", "_quadratic_attn"))
    if c == lin == q == 0:
        q = 1.0
    spot = ent["classname"].casefold() == "light_spot"
    outer = _number(ent, "_cone") if spot else 0.0
    inner = min(_number(ent, "_inner_cone"), outer) if spot else 0.0
    return _PointLight(
        kind="light_spot" if spot else "light",
        origin=origin,
        brightness=level,
        attenuation=(c, lin, q),
        zero_distance=_number(ent, "_zero_percent_distance"),
        direction=_direction(ent) if spot else None,
        cos_inner=math.cos(math.radians(inner)),
        cos_outer=math.cos(math.radians(outer)),
    )


def _sky(ents: Iterable[Entity]) -> _Sky | None:
    for ent in ents:
        to_sun = -_direction(ent)
        return _Sky(to_sun, brightness(ent["_light", ""]), brightness(ent["_ambient", ""]))
    return None


def _point_share(light: _PointLight, eyes: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Each eye's light from `light` before shadows."""
    offset = light.origin[None, :] - eyes
    distance = np.maximum(np.linalg.norm(offset, axis=1), 1.0)
    c, lin, q = light.attenuation
    share = light.brightness * (c + 100 * lin + 10000 * q) / (c + lin * distance + q * distance**2)
    share[distance > LIGHT_RANGE] = 0.0
    if light.zero_distance > 0:
        share[distance > light.zero_distance] = 0.0
    if light.direction is not None:
        cos = (-offset / distance[:, None]) @ light.direction
        if light.cos_inner > light.cos_outer:
            blend = np.clip((cos - light.cos_outer) / (light.cos_inner - light.cos_outer), 0.0, 1.0)
        else:
            blend = (cos >= light.cos_outer).astype(np.float64)
        share *= blend
    return share


def area_lighting(
    bsp: BSP, mesh: CollisionMesh, eyes: Sequence[Vec3]
) -> tuple[tuple[float, ...], tuple[tuple[LightSource, ...], ...]]:
    """The light level at each eye and its strongest visible sources, strongest first."""
    points = np.array(eyes, dtype=np.float64).reshape(-1, 3)
    count = len(points)
    lights = sorted(
        (
            light
            for name in ("light", "light_spot")
            for ent in bsp.ents.by_class[name]
            if (light := _point_light(ent)) is not None
        ),
        key=lambda s: (s.kind, tuple(s.origin.tolist()), s.brightness),
    )
    levels = np.zeros(count, dtype=np.float64)
    sources: list[list[LightSource]] = [[] for _ in range(count)]
    # Batch all point-light, sun, and sky-ambient sight segments into a single `visible_many` call
    # so large maps amortize raycaster overhead and engage GPU BVH raytracing in one launch.
    all_segments: list[npt.NDArray[np.float64]] = []
    light_meta: list[tuple[_PointLight, npt.NDArray[np.int64], npt.NDArray[np.float64]]] = []
    for light in lights:
        share = _point_share(light, points)
        lit = np.flatnonzero(share > 0)
        if len(lit) == 0:
            continue
        all_segments.append(np.stack([points[lit], np.broadcast_to(light.origin, (len(lit), 3))], axis=1))
        light_meta.append((light, lit, share))
    sky = _sky(bsp.ents.by_class["light_environment"])
    sun_points: npt.NDArray[np.float64] | None = None
    has_sun = sky is not None and count > 0 and sky.sun > 0
    has_ambient = sky is not None and count > 0 and sky.ambient > 0
    if has_sun:
        assert sky is not None
        sun_points = points + sky.to_sun * SUN_DISTANCE
        all_segments.append(np.stack([points, sun_points], axis=1))
    if has_ambient:
        dirs = np.asarray(SKY_DIRECTIONS, dtype=np.float64) * SUN_DISTANCE
        starts = np.broadcast_to(points[None, :, :], (len(SKY_DIRECTIONS), count, 3))
        ends = points[None, :, :] + dirs[:, None, :]
        all_segments.append(np.stack([starts, ends], axis=2).reshape(-1, 2, 3))
    if all_segments:
        all_visible = mesh.visible_many(np.concatenate(all_segments, axis=0))
        offset = 0
        for light, lit, share in light_meta:
            end = offset + len(lit)
            seen = lit[all_visible[offset:end]]
            offset = end
            levels[seen] += share[seen]
            position = (float(light.origin[0]), float(light.origin[1]), float(light.origin[2]))
            for i in seen.tolist():
                sources[i].append(LightSource(light.kind, position, round(float(share[i]), _ROUND)))
        if has_sun and sun_points is not None:
            assert sky is not None
            sunlit = np.flatnonzero(all_visible[offset : offset + count])
            offset += count
            levels[sunlit] += sky.sun
            for i in sunlit.tolist():
                p = sun_points[i]
                sources[i].append(LightSource("sun", (float(p[0]), float(p[1]), float(p[2])), round(sky.sun, _ROUND)))
        if has_ambient:
            assert sky is not None
            n_sky = len(SKY_DIRECTIONS) * count
            open_rays = (
                all_visible[offset : offset + n_sky].reshape(len(SKY_DIRECTIONS), count).sum(axis=0).astype(np.float64)
            )
            levels += sky.ambient * open_rays / len(SKY_DIRECTIONS)
    glare = tuple(
        tuple(sorted(found, key=lambda s: (-s.light, s.kind, s.position))[:GLARE_SOURCES]) for found in sources
    )
    return tuple(round(float(v), _ROUND) for v in levels), glare
