"""The throw environment of the grenade sub-stage of level 0: one frag grenade thrown to a point.

An episode puts a thrower and a target point on two areas of a map of the level-0 environment (a region of a
stock map, or a micro-map). The thrower presses the throw input, holds the armed grenade for the cook time,
lets it go and watches it fly. The episode ends when the grenade goes off. Its geometry is one of three:

- `open`: nothing between the two;
- `over`: a wall across the whole way, `wall_height` units high, that the grenade must clear;
- `around`: a tall wall of half-width `wall_half` between the two, with a long wall beside the throw line
  at `side` units to one side: the grenade must bounce off the side wall to come back behind the tall wall.

Timing (the measured throw table of the game): an overhand throw leaves the hand 1.81 s after the press and
its fuse starts 1.39 s after the press; an underhand throw leaves 1.48 s after the press and its fuse starts at
the release. The fuse is the theater's. A cook shorter than the release time changes nothing; a longer cook
holds the grenade and shortens its flight, so it goes off sooner after it has left the hand. The grenade never
goes off before its release.

Flight is a time-stepped ballistic model: the theater's throw speed (overhand) or the roll speeds (underhand),
the navigation gravity, a bounce that keeps `BOUNCE` of the vertical speed and `SKID` of the horizontal speed,
and a roll that slows at `ROLL_DRAG` per second. The bounce and roll numbers and the 0.5 bounce off a wall are
estimates pending a measurement. The floor slopes evenly from the thrower's floor to the target's.

The reward counts outcomes only: the share of the blast's damage at the target (the theater's linear falloff
over the blast radius) less `DWELL_COST` for each second the grenade lay on the ground before it went off.
Every result depends on its inputs and the seeds only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.model.navgraph import GRAVITY
from mapgen.sim import level0env
from mapgen.sim.curriculum import THROW_KINDS
from mapgen.sim.explosives import explosive_facts, throw_speed
from mapgen.sim.level0env import Level0Config

GEOMETRIES: Final = THROW_KINDS
OPEN, OVER, AROUND = range(3)
# Height of the hand above the floor when the grenade is released (a standing player's eye).
HAND_HEIGHT: Final = 64.0
# Seconds from the press to the release, and from the press to the start of the fuse (overhand, underhand).
RELEASE: Final = (1.81, 1.48)
FUSE_START: Final = (1.39, 1.48)
# Underhand: speed along the aim and the extra upward speed (the theater's roll speeds).
ROLL_SPEED: Final = 425.0
ROLL_UP_SPEED: Final = 250.0
DT: Final = 1.0 / 32.0
MAX_FLIGHT: Final = 4.0
BOUNCE: Final = 0.3
SKID: Final = 0.2
ROLL_DRAG: Final = 6.0
WALL_BOUNCE: Final = 0.5
# The wall is passed through at its height above the floor of the thrower; around walls are taller than any arc.
MIN_DISTANCE: Final = 250.0
MAX_DISTANCE: Final = 1100.0
# A throw succeeds when the grenade goes off this near the target point (units).
SUCCESS_RADIUS: Final = 150.0
DWELL_COST: Final = 0.1
MAX_COOK: Final = 5.2
FAR: Final = 1e6


def _facts() -> tuple[float, float, float]:
    """The frag's fuse, blast radius and the overhand throw speed, all from the stock theater values."""
    frag = explosive_facts()["grenade_m67"]
    return frag["fuse"].value, frag["radius"].value, throw_speed().value


FUSE, BLAST_RADIUS, THROW_SPEED = _facts()


class Episode(NamedTuple):
    """A batch of throws (leading axis). Everything is in the frame of the thrower, `along` the line to the target."""

    kind: Any  # index into GEOMETRIES
    distance: Any  # horizontal distance to the target
    rise: Any  # target floor height minus thrower floor height
    wall_along: Any
    wall_height: Any
    wall_half: Any
    side: Any  # signed lateral distance of the side wall; FAR when there is none
    throw_area: Any  # index of the target's area in the episode's map


class Action(NamedTuple):
    """What the thrower does: yaw off the line to the target (radians), pitch (radians), the underhand throw
    (else overhand) and the time the armed grenade is held after the press (seconds)."""

    yaw: Any
    pitch: Any
    underhand: Any
    cook: Any


class Outcome(NamedTuple):
    error: Any  # distance of the blast to the target point
    success: Any
    dwell: Any  # seconds on the ground before the blast
    reward: Any


Policy = Callable[[Episode, jax.Array], Action]


def _flight_seconds(underhand: Any, cook: Any) -> Any:
    """Seconds from the release to the blast."""
    under = underhand.astype(jnp.int32)
    release = jnp.maximum(jnp.asarray(RELEASE)[under], cook)
    blast = jnp.asarray(FUSE_START)[under] + FUSE
    return jnp.clip(blast - release, 0.0, MAX_FLIGHT)


def _fly(ep: Any, action: Any) -> tuple[Any, Any, Any]:
    """One throw: the blast position (along, lateral, height above the thrower's floor), the seconds the grenade
    spent on the ground and its flight time."""
    flight = _flight_seconds(action.underhand, action.cook)
    horizontal = jnp.where(action.underhand, ROLL_SPEED, THROW_SPEED) * jnp.cos(action.pitch)
    up = jnp.where(action.underhand, ROLL_SPEED, THROW_SPEED) * jnp.sin(action.pitch) + jnp.where(
        action.underhand, ROLL_UP_SPEED, 0.0
    )
    velocity = jnp.stack([horizontal * jnp.cos(action.yaw), horizontal * jnp.sin(action.yaw), up])
    position = jnp.array([0.0, 0.0, HAND_HEIGHT])
    sign = jnp.sign(ep.side)

    def body(carry: Any, index: Any) -> tuple[Any, None]:
        p, v, landed, since = carry
        dt = jnp.clip(flight - index * DT, 0.0, DT)
        v = v.at[2].add(-GRAVITY * dt)
        old = p
        p = p + v * dt
        # The wall across the throw line: the over wall by height, the around wall by width.
        crossing = (old[0] < ep.wall_along) & (p[0] >= ep.wall_along)
        blocked = jnp.where(
            ep.kind == OVER, p[2] < ep.wall_height, (ep.kind == AROUND) & (jnp.abs(p[1]) < ep.wall_half)
        )
        hit_wall = crossing & blocked
        p = p.at[0].set(jnp.where(hit_wall, ep.wall_along - 1.0, p[0]))
        v = v.at[0].set(jnp.where(hit_wall, -0.25 * v[0], v[0]))
        # The side wall of an around throw sends the grenade back across the line.
        hit_side = (ep.kind == AROUND) & (sign * p[1] >= jnp.abs(ep.side))
        p = p.at[1].set(jnp.where(hit_side, sign * jnp.abs(ep.side), p[1]))
        v = v.at[1].set(jnp.where(hit_side, -WALL_BOUNCE * v[1], v[1]))
        # The floor.
        ground = ep.rise * jnp.clip(p[0] / ep.distance, 0.0, 1.0)
        down = p[2] < ground
        fast = down & (v[2] < -50.0)
        v = v.at[2].set(jnp.where(fast, -BOUNCE * v[2], jnp.where(down, 0.0, v[2])))
        slow = jnp.where(fast, SKID, jnp.where(down, jnp.exp(-ROLL_DRAG * dt), 1.0))
        v = v.at[0].multiply(slow).at[1].multiply(slow)
        p = p.at[2].set(jnp.where(down, ground, p[2]))
        since = jnp.where(down & ~landed, flight - index * DT, since)
        landed = landed | down
        return (p, v, landed, since), None

    count = math.ceil(MAX_FLIGHT / DT)
    init = (position, velocity, jnp.bool_(False), jnp.float32(0.0))
    (final, _, landed, since), _ = jax.lax.scan(body, init, jnp.arange(count))
    dwell = jnp.where(landed, jnp.maximum(since, 0.0), 0.0)
    return final, dwell, flight


def throw(ep: Episode, action: Action) -> Outcome:
    """The outcome of every throw of a batch."""

    def one(e: Any, a: Any) -> Outcome:
        blast, dwell, _ = _fly(e, a)
        target = jnp.stack([e.distance, 0.0, e.rise])
        error = jnp.linalg.norm(blast - target)
        damage = jnp.maximum(1.0 - error / BLAST_RADIUS, 0.0)
        return Outcome(error, error <= SUCCESS_RADIUS, dwell, damage - DWELL_COST * dwell)

    result: Outcome = jax.jit(jax.vmap(one))(ep, action)
    return result


def reset(key: jax.Array, config: Level0Config, kinds: jax.Array) -> Episode:
    """`config.batch` throws of the geometry `kinds` (one index into GEOMETRIES each) on the maps of the config."""
    centers, _, counts, _ = (jnp.asarray(a) for a in level0env._map_arrays(config.maps()))

    def one(k: jax.Array, kind: jax.Array) -> Episode:
        k_map, k_from, k_to, k_wall, k_height, k_half, k_gap, k_side = jax.random.split(k, 8)
        map_id = jax.random.randint(k_map, (), 0, centers.shape[0])
        count = counts[map_id]
        here = jax.random.randint(k_from, (), 0, count)
        on_map = jnp.arange(centers.shape[1]) < count
        flat = jnp.linalg.norm(centers[map_id][:, :2] - centers[map_id][here, :2], axis=-1)
        fits = on_map & (flat >= MIN_DISTANCE) & (flat <= MAX_DISTANCE)
        # A map with no area in range gives its farthest area.
        farthest = on_map & (flat >= jnp.max(jnp.where(on_map, flat, 0.0)))
        allowed = jnp.where(jnp.any(fits), fits, farthest)
        there = jax.random.categorical(k_to, jnp.where(allowed, 0.0, -jnp.inf))
        distance = jnp.maximum(flat[there], 1.0)
        half = jax.random.uniform(k_half, (), minval=60.0, maxval=140.0)
        gap = jax.random.uniform(k_gap, (), minval=120.0, maxval=200.0)
        wall = jax.random.uniform(k_wall, (), minval=0.4, maxval=0.6) * distance
        towards = jnp.where(jax.random.bernoulli(k_side), 1.0, -1.0)
        return Episode(
            kind=kind,
            distance=distance,
            rise=centers[map_id][there, 2] - centers[map_id][here, 2],
            wall_along=jnp.where(kind == OPEN, FAR, wall),
            wall_height=jnp.where(kind == OVER, jax.random.uniform(k_height, (), minval=110.0, maxval=230.0), 0.0),
            wall_half=jnp.where(kind == AROUND, half, 0.0),
            side=jnp.where(kind == AROUND, towards * (half + gap), FAR),
            throw_area=there,
        )

    keys = jax.random.split(key, config.batch)
    episode: Episode = jax.vmap(one)(keys, kinds)
    return episode


def _arc(distance: Any, rise: Any, speed: Any, high: Any) -> Any:
    """The launch pitch that lands at `distance` and `rise` from the hand: the low or the high arc."""
    drop = rise - HAND_HEIGHT
    root = speed**4 - GRAVITY * (GRAVITY * distance**2 + 2 * drop * speed**2)
    root = jnp.sqrt(jnp.maximum(root, 0.0))
    tangent = (speed**2 + jnp.where(high, root, -root)) / (GRAVITY * jnp.maximum(distance, 1.0))
    return jnp.arctan(tangent)


def scripted_policy(ep: Episode, key: jax.Array) -> Action:
    """The scripted throwers: a low arc in the open, a high arc over cover, and for an around throw the arc at the
    target as seen in the side wall's mirror (unfolded for the bounce). Each throws overhand and lets go at once:
    it never cooks."""
    del key
    side = jnp.where(ep.kind == AROUND, ep.side, 0.0)
    unfolded = side * (1.0 + 1.0 / WALL_BOUNCE)
    reach = jnp.sqrt(ep.distance**2 + unfolded**2)
    pitch = _arc(reach, ep.rise, THROW_SPEED, ep.kind == OVER)
    return Action(
        yaw=jnp.arctan2(unfolded, ep.distance),
        pitch=pitch,
        underhand=jnp.zeros(ep.distance.shape, jnp.bool_),
        cook=jnp.zeros(ep.distance.shape, jnp.float32),
    )


def landing_time(ep: Episode, action: Action) -> Any:
    """Seconds from the release to the first touch of the target's floor, for a throw that meets nothing."""
    up = THROW_SPEED * jnp.sin(action.pitch)
    return (up + jnp.sqrt(jnp.maximum(up**2 + 2 * GRAVITY * (HAND_HEIGHT - ep.rise), 0.0))) / GRAVITY


def cooking(policy: Policy) -> Policy:
    """`policy` with its overhand throws timed to go off as they land: held for as long as the fuse leaves."""

    def timed(ep: Episode, key: jax.Array) -> Action:
        action = policy(ep, key)
        flight = landing_time(ep, action)
        cook = FUSE_START[0] + FUSE - flight
        return action._replace(cook=jnp.where(action.underhand, 0.0, jnp.clip(cook, 0.0, MAX_COOK)).astype(jnp.float32))

    return timed


def cover_blind(ep: Episode, key: jax.Array) -> Action:
    """A thrower that throws the low arc at the target as if nothing stood in the way."""
    open_ground = ep._replace(kind=jnp.full_like(ep.kind, OPEN))
    return scripted_policy(open_ground, key)


__all__ = [
    "AROUND",
    "GEOMETRIES",
    "OPEN",
    "OVER",
    "Action",
    "Episode",
    "Outcome",
    "Policy",
    "cooking",
    "cover_blind",
    "reset",
    "scripted_policy",
    "throw",
]
