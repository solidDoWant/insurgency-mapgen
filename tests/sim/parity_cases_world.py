"""Cases of the parity guard about the rounds of a world: when they land, who gets the kill and what a mate loses."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.hullfield import HullField
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level0tables import map_world
from mapgen.sim.map import SimDoor
from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world

# Nobody dies unless a case wants it: a dead bot fires no more, and a dead target takes nothing.
HEALTH = 1e5
EYE = 64.0
STEPS = 40
THIN_DOOR, MEASURED_DOOR = 2.0, 8.0
SHOOTER: world.Point = (192.0, 96.0, 0.0)
# On the floor, away from the places where the teams spawn.
BESIDE: world.Point = (192.0, 288.0, 0.0)
FRONT: world.Point = (288.0, 288.0, 0.0)
SECOND: world.Point = (192.0, 336.0, 0.0)
AWAY: world.Point = (48.0, 384.0, 250.0)


class _Volley(NamedTuple):
    """A tick of a scene after the bots moved: where each agent stands (agents x 3), who holds the trigger, at whom the
    shooters look, and the health everybody has before the rounds land."""

    places: Any
    fires: Any
    at: int
    health: float = HEALTH
    pitch: float = 0.0


class _Played(NamedTuple):
    """What a scene gave: where each agent stood in each tick (ticks x rounds x agents x 3), the health it lost and the
    rounds it fired in it, and the kills of each agent at the end (rounds x agents)."""

    places: np.ndarray[Any, Any]
    lost: np.ndarray[Any, Any]
    fired: np.ndarray[Any, Any]
    kills: np.ndarray[Any, Any]


def _play(
    level: str, source: RegionSource, scene: Callable[[Any], _Volley], *, attackers: int = 1, rounds: int = 1
) -> _Played:
    """`scene(tick)` in the level's own step: after the hook moved the bots they stand where the scene says, and then
    the engagement plays its rounds. The attackers are the first agents, the next is an enemy."""
    motor, key = Level0Hook.tick, Level0Hook.trace_key

    def tick(self: Any, batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        core, own = motor(self, batch, core, own, **kw)
        volley = scene(kw["tick"])
        places = jnp.asarray(volley.places, jnp.float32)
        way = places[volley.at] - places
        yaw = jnp.degrees(jnp.arctan2(way[:, 1], way[:, 0]))
        agents = len(places)
        core = {
            **core,
            "alive": jnp.ones(agents, jnp.bool_),
            "round_over": jnp.zeros((), jnp.bool_),
            "positions": places,
            "shot_from": places,
            "view": jnp.stack([yaw, jnp.full(agents, volley.pitch)], axis=1),
            "shot_error": jnp.zeros_like(core["shot_error"]),
            "own_trigger": jnp.asarray(volley.fires),
            "fire_hold": ~jnp.asarray(volley.fires),
            # A gun that reloads fires nothing.
            "reload_request": jnp.zeros(agents, jnp.bool_),
            "climbing": jnp.zeros(agents, jnp.bool_),
            # Everybody stands and faces where they look: else each level's own orders decide which part a round hits.
            "crouched": jnp.zeros(agents, jnp.bool_),
            "prone": jnp.zeros(agents, jnp.bool_),
            "body_yaw": yaw,
            "eye_offset": jnp.zeros((agents, 3), jnp.float32).at[:, 2].set(EYE),
            "health": jnp.full(agents, volley.health, jnp.float32),
        }
        return core, own

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Level0Hook, "tick", tick)
        # The scene is part of the compiled step, and batches with one key share that step.
        patch.setattr(Level0Hook, "trace_key", lambda self: (key(self), scene))
        if level == "level1":
            env: Any = world.level1_env(source, SHOOTER, learners=attackers, rounds=rounds)
            step = functools.partial(env.step, world.move_to_area(env, world.nearest_area(source, SHOOTER)))
        else:
            env = world.level2_env(source, SHOOTER, SHOOTER, size=attackers, rounds=rounds)
            step = env.tick
        places, lost, fired = [], [], []
        for k in range(STEPS):
            step()
            places.append(np.asarray(env.batch.positions).copy())
            lost.append(float(scene(k).health) - np.asarray(env.batch.state["health"], np.float64))
            fired.append(np.asarray(env.batch.state["shots_fired"]).copy())
        kills = next(np.asarray(own["kills"]) for own in env.batch.hook_state if "kills" in own)
    return _Played(np.asarray(places), np.asarray(lost), np.asarray(fired), kills)


def _agents(level: str, attackers: int) -> int:
    """Level 1's worlds have one enemy, level 2's as many as attackers."""
    return attackers + 1 if level == "level1" else 2 * attackers


def kill_credit(level: str) -> Any:
    """Two attackers whose rounds kill the same enemy in the same tick: the kills of both for each death (one), and the
    first one's share of them (a half: the draw is fair)."""
    others = _agents(level, 2) - 3

    def scene(tick: Any) -> _Volley:
        del tick
        places = [BESIDE, SECOND, FRONT, *[AWAY] * others]
        return _Volley(places, [True, True, False, *[False] * others], 2, health=1.0)

    got = _play(level, world.yard(sees=True), scene, attackers=2, rounds=8)
    deaths = (got.lost[:, :, 2] >= 1.0).sum()
    both = ((got.fired[:, :, 0] > 0) & (got.fired[:, :, 1] > 0)).sum()
    assert both >= 60, f"both fired in only {both} ticks of {level}"
    kills = got.kills[:, :2].sum(axis=0)
    return np.asarray([kills.sum() / deaths, kills[0] / kills.sum()])


@functools.cache
def rounds_at(level: str) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """What the same rounds take from an enemy and from a teammate at the same place, away from the places where the
    teams spawn: one entry for each tick in which one round left and hit. A round at the enemy that takes the most one
    round can take is left out: the factor of a teammate comes before that cap."""
    others = _agents(level, 2) - 3

    def loss(mate: bool) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        def scene(tick: Any) -> _Volley:
            del tick
            hit, spared = (FRONT, AWAY) if mate else (AWAY, FRONT)
            return _Volley(
                [BESIDE, hit, spared, *[AWAY] * others],
                [True, False, False, *[False] * others],
                1 if mate else 2,
                # At the stomach: a hit in the head takes the most one round can take.
                pitch=-16.0,
            )

        got = _play(level, world.yard(sees=True), scene, attackers=2)
        return got.lost[:, 0, 1 if mate else 2], got.fired[:, 0, 0] == 1

    (enemy, one), (mate, same) = loss(False), loss(True)
    assert np.array_equal(one, same), "the two scenes do not fire the same rounds"
    kept = one & (enemy > 0.0) & (enemy < FULL_HEALTH)
    assert kept.any(), f"no round of {level} hits the enemy below the cap"
    return enemy[kept], mate[kept]


def friendly_fire(level: str) -> float:
    """The share of its damage that a round does to a teammate."""
    enemy, mate = rounds_at(level)
    return float(mate.sum() / enemy.sum())


@functools.cache
def _door_yard(thick: float) -> tuple[RegionSource, HullField]:
    """A yard with a closed door `thick` units thick, which a player opens, across the line of
    `parity_world.WALL_SHOT`; and its hull field, which also holds the field without the doors that players open."""
    walled = world.walled_yard(thick)
    at = world.WALL_SHOT_AT
    door = SimDoor(1, "door", (at, -60.0, 0.0), (at + thick, 60.0, 130.0), "touch", False, True, ())
    source = RegionSource(replace(walled.sim, doors=(door,)), walled.mesh)
    assert source.mesh is not None
    field = map_world(source.sim, source.mesh).hull_field
    assert field is not None
    assert field.passage is not None
    return source, field


def _behind_a_door(level: str, thick: float) -> float:
    source, field = _door_yard(thick)
    if level == "level0":
        return world.wall_factor_level0(source)
    if level == "level1":
        return world._wall_factor_in(world.level1_env(source, world.FLOOR_START, field=field))
    return world._wall_factor_in(world.level2_env(source, world.FLOOR_START, world.FLOOR_START, field=field))


def through_a_door(level: str) -> Any:
    """The share of its damage that a rifle's round keeps behind a thin closed door and behind the door of the
    measurement, 8 units thick (in the game 0.107). The thick one is at the lowest share that the game's curve gives, so
    only the thin one shows an error in the thickness."""
    thin, thick = (_behind_a_door(level, t) for t in (THIN_DOOR, MEASURED_DOOR))
    assert 0.0 < thick < thin < 1.0, f"{level}: {thin} behind the thin door, {thick} behind the thick one"
    return np.asarray([thin, thick])


# A kill has one owner, so the first column must be equal. The share of one shooter is a draw of 60 kills or more.
RULES: dict[str, tuple[Callable[[str], Any], float | None]] = {
    "kill_credit": (kill_credit, 0.2),
    "friendly_round": (friendly_fire, 0.01),
    "shot_damage_through_door": (through_a_door, 0.001),
}
NO_LEVEL_0: tuple[str, ...] = ("kill_credit", "friendly_round")
NO_LEVEL_2: dict[str, str] = {}
