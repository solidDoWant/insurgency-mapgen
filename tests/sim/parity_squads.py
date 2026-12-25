"""Two bots on each side of an open yard: the grenades, the dropped items and the end of a round of the parity guard.

Each `Scene` is one round of level 1's world and of level 2's, and all of them play together, so each level compiles one
world. The first bot throws the way its level throws: a level 1 bot because its level 0 asks for it, a level 2 bot
because its commander orders it. Nobody walks or shoots, and nobody comes back to life."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from types import SimpleNamespace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import explosives, jaxdrops
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.explosive_use import (
    BUNDLE,
    C4,
    FIRE,
    FRAG,
    GONE_OFF,
    INCENDIARY,
    LAUNCHER,
    PENDING,
    ExplosiveFeatures,
)
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.grenadeenv import RELEASE
from mapgen.sim.jaxbatch import device_tree, step_traces
from mapgen.sim.jaxexplosives import NO_CHARGE, JaxExplosives
from mapgen.sim.jaxguns import TACTICAL
from mapgen.sim.jaxlayered import layered_defenders
from mapgen.sim.jaxsuppression import HOLD_SECONDS
from mapgen.sim.level0hook import PICKUP_HAS, PICKUP_KIND, PICKUP_POINT
from mapgen.sim.level1env import Action, Level0Plug, Level1Config, Level1Env, Level1Episode, no_action
from mapgen.sim.regions import RegionSource
from mapgen.sim.settings import GameSettings, Level0Knobs
from tests.sim import parity_world as world
from tests.sim.parity_world import SPACING, Point

STEPS = 100
KIT: Final = (("frag", 2), ("smoke", 1), ("launcher", 1), ("fire", 1), ("c4", 1))
# A short round clock.
SERVER: Final = GameSettings(round_time=8.0, counterattack_disable=True)
SWITCHES: Final = ExplosiveFeatures(frag=True, smoke=True, launcher=True, fire=True, fuse_timing=True, c4=True)
THROWER, MATE, FOE, ARMOURED_FOE = range(4)
HERE: Point = (2 * SPACING, 0.0, 0.0)
# Nobody throws from a spawn area, where a teammate takes no damage.
SPAWN: Point = (0.0, 0.0, world.PLATEAU)
THERE: Point = (2 * SPACING, 3 * SPACING, 0.0)
# An area with walls and a roof around it, for the throw tables and the sight between areas only: no throw gets in.
SHED: Point = (4 * SPACING, 4 * SPACING, 0.0)

# Farther from the blast than a frag kills, and equally far for all.
SAFE = 290.0
# In the first hit of a molotov and in its fire from the first moment.
BURNS = 150.0
NEAR_HERE: Point = (HERE[0] + SAFE, 0.0, 0.0)
# The step after the throw began from which a running thrower moves: some steps before the grenade leaves the hand, so
# that it has its speed then.
LETS_GO = round(RELEASE[0] / world.TICK) - 4
FAR_AWAY: Point = (0.0, 3 * SPACING, world.PLATEAU)
NOTHING = -1
# The rounds in the gun of each bot that dies before the first step, and in the gun that the teammate picks up.
LOADED = 7
FOUND = 9
USE = 3
RUN = 200.0  # units a second
LAUNCHES = 16
# A charge does not fly as far as a frag.
CHARGE_THERE: Point = (2 * SPACING, 2 * SPACING, 0.0)
# Out of reach of a charge, and the step after the throw began at which its thrower is there: the charge has left the
# hand, and its trigger is not ready yet. It is far from the spawn area, for the damage to its teammate.
OUT_OF_REACH: Point = (1700.0, 0.0, 0.0)
GETS_AWAY = 12
# Under the edge of the plateau, with its side before the eyes.
AT_THE_CLIFF: Point = (world.EDGE + 30.0, 0.0, 0.0)
# Nobody dies of a charge, so each bot shows all that it takes.
TOUGH = 1000.0


class Scene(NamedTuple):
    """One round. `kind` and `target`: what the thrower asks for, at every step. `carries`: how many of the kind it
    has. `others`: where its teammate and its two enemies stand. `dies_after`: the steps after the throw began at which
    the thrower dies. `runs`: from some steps before the grenade leaves its hand, it runs along +x. `dead`: the
    bots that die before the first step. `crowded`: as many items as the world holds lie there from the start. `uses`:
    the teammate is ordered to take a gun of its own kind at step `USE`, which lies in its view. `reborn`: the step at
    which the thrower lives again. `asks_gun`: from the start, the thrower waits for the gun that its enemies carry.
    `leaves_after`: the steps after the throw began at which the thrower stands `OUT_OF_REACH`. `then_frag`: the step
    from which the thrower asks for a frag at `THERE` instead. `health`: what each bot starts with. `suppressed`: the
    suppression that a round has just given to each bot. The thrower asks at every step to set off a charge. `plants`:
    the thrower stands `AT_THE_CLIFF`, and lays its charge in its own area."""

    kind: int = FRAG
    target: Point = THERE
    carries: int = 1
    others: tuple[Point, Point, Point] = (FAR_AWAY, FAR_AWAY, FAR_AWAY)
    dies_after: int | None = None
    runs: bool = False
    dead: tuple[int, ...] = ()
    crowded: bool = False
    uses: bool = False
    reborn: int | None = None
    asks_gun: bool = False
    leaves_after: int | None = None
    then_frag: int | None = None
    health: float = 100.0
    suppressed: float = 0.0
    plants: bool = False
    loose: bool = False


def _around(distance: float, middle: Point = THERE) -> tuple[Point, Point, Point]:
    """Three places at one distance from the blast. Nobody stands on the line to another one: a body takes a part of
    the damage off."""
    turns = np.radians([-35.0, 0.0, 35.0])
    x, y = middle[0] + distance * np.cos(turns), middle[1] + distance * np.sin(turns)
    return (float(x[0]), float(y[0]), 0.0), (float(x[1]), float(y[1]), 0.0), (float(x[2]), float(y[2]), 0.0)


def _charge(**fields: Any) -> Scene:
    """A round in which the thrower throws a charge."""
    others = _around(SAFE, CHARGE_THERE)
    return Scene(kind=C4, target=CHARGE_THERE, others=others, health=TOUGH)._replace(**fields)


SCENES: Final[dict[str, Scene]] = {
    "frag": Scene(others=_around(SAFE)),
    "two_frags": Scene(carries=2),
    "molotov": Scene(kind=FIRE, others=_around(BURNS)),
    "running": Scene(runs=True, others=_around(SAFE)),
    "at_the_shed": Scene(target=SHED),
    # The fuse is lit 1.39 s after the press and the grenade leaves the hand after 1.81 s.
    "dies_with_it": Scene(dies_after=16, others=(NEAR_HERE, NEAR_HERE, NEAR_HERE)),
    "dies_before": Scene(dies_after=5, others=(NEAR_HERE, NEAR_HERE, NEAR_HERE)),
    "reborn": Scene(dies_after=16, reborn=60),
    "new_gun": Scene(dies_after=16, reborn=60, asks_gun=True),
    "quiet": Scene(kind=NOTHING),
    "suppressed": Scene(kind=NOTHING, suppressed=80.0),
    "attackers_die": Scene(kind=NOTHING, carries=3, dead=(THROWER, MATE)),
    "defenders_die": Scene(kind=NOTHING, dead=(FOE, ARMOURED_FOE)),
    "crowded": Scene(kind=NOTHING, dead=(FOE,), crowded=True),
    "picks_up": Scene(kind=NOTHING, uses=True),
    "charge": _charge(leaves_after=GETS_AWAY),
    "late_charge": _charge(leaves_after=45),
    "near_charge": _charge(carries=3),
    "two_charges": _charge(carries=2, leaves_after=GETS_AWAY),
    # The trigger is pressed 2.18 s after the throw began, and the charge goes off 2.70 s after it.
    "dies_before_press": _charge(leaves_after=GETS_AWAY, dies_after=20),
    "dies_after_press": _charge(leaves_after=GETS_AWAY, dies_after=25),
    # The charge lies after 1.4 s, a frag goes off 5.4 s after its press, and the round clock stops at 8 s.
    "frag_at_charge": _charge(then_frag=16),
    "planted": _charge(leaves_after=GETS_AWAY, target=HERE, plants=True),
    **{f"launcher_{k}": Scene(kind=LAUNCHER, others=_around(SAFE)) for k in range(LAUNCHES)},
    # It goes off 6.4 s after its press. The thrower stands in its blast too, and nobody dies.
    "bundle": Scene(kind=BUNDLE, others=_around(SAFE), health=TOUGH),
    # A frag goes off where a Geballte Ladung of the enemy lies, whose own fuse is longer than the round.
    "frag_at_bundle": Scene(others=_around(SAFE), health=TOUGH, loose=True),
}
NAMES: Final = tuple(SCENES)
LAUNCHER_ROUNDS: Final = tuple(name for name in NAMES if name.startswith("launcher_"))


class Played(NamedTuple):
    """What one round showed after each step (steps x ...): the health of the four bots, the items of the thrown kind
    the thrower still has, where the last blast that struck each bot went off (NaN before one did), and the suppression
    of the four bots. `began` is the step at which the thrower's count fell, or `STEPS` when it never did. `charge`: a
    charge of the thrower lies."""

    health: np.ndarray[Any, Any]
    left: np.ndarray[Any, Any]
    blast_from: np.ndarray[Any, Any]
    over: np.ndarray[Any, Any]
    items: dict[str, np.ndarray[Any, Any]]  # steps x places for items
    guns: dict[str, np.ndarray[Any, Any]]  # steps x bots
    charge: np.ndarray[Any, Any]
    suppression: np.ndarray[Any, Any]

    @property
    def began(self) -> int:
        used = np.diff(self.left) < 0
        return int(np.argmax(used)) + 1 if used.any() else STEPS

    def lost(self) -> np.ndarray[Any, Any]:
        """The health each bot lost in the round."""
        return np.asarray(self.health[0] - self.health[-1])

    def first_loss(self) -> int:
        """The step after which an enemy has lost health for the first time."""
        hurt = self.health[:, FOE] < self.health[0, FOE]
        assert hurt.any(), "no enemy is hurt"
        return int(np.argmax(hurt))

    def went_off(self) -> float:
        """The steps from the start of the throw to the first health lost to a blast."""
        struck = np.isfinite(self.blast_from).all(axis=-1).any(axis=-1)
        return float(np.argmax(struck) - self.began) if struck.any() else float(STEPS)


@functools.cache
def _walled() -> CollisionMesh:
    """The mesh of the yard with the walls and the roof of the shed."""
    source = world.yard(sees=True)
    assert source.mesh is not None
    (x, y, _), out, high = SHED, 40.0, 100.0
    boxes: list[tuple[float, ...]] = [
        (x - out - 8.0, y - out - 8.0, 0.0, x - out, y + out + 8.0, high),
        (x + out, y - out - 8.0, 0.0, x + out + 8.0, y + out + 8.0, high),
        (x - out, y - out - 8.0, 0.0, x + out, y - out, high),
        (x - out, y + out, 0.0, x + out, y + out + 8.0, high),
        (x - out - 8.0, y - out - 8.0, high, x + out + 8.0, y + out + 8.0, high + 8.0),
    ]
    yard, shed = source.mesh, world._box_mesh(boxes)
    return CollisionMesh(
        np.concatenate([yard.vertices, shed.vertices]), np.concatenate([yard.faces, shed.faces + len(yard.vertices)])
    )


@functools.cache
def _squad_yard() -> RegionSource:
    """The yard, with the sight between its areas as a map build computes it with the shed. The bots' own sight and
    the blasts are without the shed."""
    source = world.yard(sees=True)
    sim = source.sim.with_ray_visibility(_walled())
    assert not sim.ray_visible(_area(HERE), _area(SHED)), "the shed hides what is in it"
    assert sim.ray_visible(_area(HERE), _area(THERE))
    return RegionSource(sim, source.mesh)


@functools.cache
def _yard_tables() -> Any:
    return explosives.build_tables(world.yard(sees=True).sim, _walled())


def _area(point: Point) -> int:
    return world.nearest_area(world.yard(sees=True), point)


def areas_seen(level: str) -> list[bool]:
    """Whether each two of four places see each other as whole areas, in the world of `level`. (What a bot sees is the
    line from its eye; this table says from where the spot of a flashlight and the reload of a player are noticed.)"""
    batch = (_env_level1() if level == "level1" else _env_level2()).batch
    places = np.asarray(batch.area_at(jnp.asarray([[HERE, THERE, SHED, SPAWN]], jnp.float32)))[0]
    table = np.asarray(batch._vis)[np.ix_(places, places)]
    return [bool(seen) for seen in table.ravel()]


def _hook(env: Any) -> dict[str, Any]:
    """The state of `env`'s explosives hook."""
    index = next(i for i, h in enumerate(env.batch.hooks) if isinstance(h, JaxExplosives))
    return env.batch.hook_state[index]


GUN_FIELDS = ("clip", "mags", "wait", "kit", "racked", "kind")


def _lay_bundle(env: Any, own: dict[str, Any], scene: int) -> None:
    """A thrown Geballte Ladung of the enemy lies at `THERE` in one scene."""
    lying = {"command_kind": BUNDLE, "command_target": env.batch.geometry.index[_area(THERE)], "land_point": THERE}
    lying |= {"command_state": PENDING, "blast_tick": 10_000, "land_release": 0, "land_air": 0.0, "land_late": 0}
    for name, value in {**lying, "local": False, "loose_left": 50.0, "loose_by": -1}.items():
        column = np.asarray(own[name]).copy()
        column[scene, FOE - 4] = value
        own[name] = column


def _set_up(env: Any) -> None:
    """The kits, the guns and the items at the start of every scene."""
    scenes, rows = list(SCENES.values()), np.arange(len(SCENES))
    own, guns = _hook(env), world._held_guns(env)
    count = np.asarray(own["count"]).copy()
    # A scripted opponent of level 1 throws its molotov when it likes, and the fire would burn the others. Level 1 also
    # gives every bot an AN-M14 for it, which no bot of level 2 has here.
    count[:, :, [FIRE, INCENDIARY]] = 0
    count[rows, THROWER, [max(t.kind, 0) for t in scenes]] = [t.carries for t in scenes]
    own["count"] = count
    clip, health = np.zeros_like(np.asarray(guns["gun_clip"])), np.asarray(env.batch.state["health"]).copy()
    alive = np.asarray(env.batch.state["alive"]).copy()
    places, kind = np.asarray(guns["item_pos"]).copy(), np.asarray(guns["item_kind"]).copy()
    held = np.asarray(guns["item_count"]).copy()
    for r, scene in enumerate(scenes):
        for bot in scene.dead:
            clip[r, bot], health[r, bot], alive[r, bot] = LOADED, 0.0, False
        if scene.loose:
            _lay_bundle(env, own, r)
        if scene.crowded:
            kind[r], held[r], places[r] = jaxdrops.GRENADE, 1, HERE
        health[r] = np.where(health[r] > 0.0, scene.health, 0.0)
    env.batch.state["health"], env.batch.state["alive"] = health, alive
    level = np.asarray([[t.suppressed] * 4 for t in scenes], np.float32)
    env.batch.state["suppression"] = level
    guns["suppression_hold"] = np.where(level > 0.0, HOLD_SECONDS, 0.0).astype(np.float32)
    asks: Any = np.asarray([t.asks_gun for t in scenes])
    pending = np.asarray(guns["gun_pending"]).copy()
    pending[asks, THROWER] = np.asarray(guns["gun_kit"])[asks, FOE]
    guns["gun_pending"] = pending
    guns |= {"gun_clip": clip, "gun_mags": np.zeros_like(np.asarray(guns["gun_mags"]))}
    guns |= {"item_pos": places, "item_kind": kind, "item_count": held}


def _order_pickup(env: Any) -> None:
    """The teammate of each scene that `uses` is ordered to take a gun of its own kind, which lies on the line of its
    view. The order stands until the bot has the gun: at level 1 an order may take a step to reach the bot."""
    guns, state = world._held_guns(env), env.batch.state
    scenes: Any = np.asarray([t.uses for t in SCENES.values()])
    yaw, pitch = np.radians(np.asarray(state["view"], np.float64)[scenes, MATE]).T
    along = np.stack([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)], axis=-1)
    eye = np.asarray(state["positions"])[scenes, MATE] + np.array([0.0, 0.0, EYE_HEIGHT])
    found = {
        "pos": eye + 40.0 * along,
        "kind": jaxdrops.FIREARM,
        "rounds": FOUND,
        "gun": np.asarray(guns["gun_kit"])[scenes, MATE],
        "area": np.asarray(state["area_index"])[scenes, MATE],
    }
    for name, value in found.items():
        column = np.asarray(guns[f"item_{name}"]).copy()
        column[scenes, 0] = value
        guns[f"item_{name}"] = column
    # It is in the middle of a reload.
    for name, value in (("gun_kind", TACTICAL), ("gun_reload", 5.0)):
        column = np.asarray(guns[name]).copy()
        column[scenes, MATE] = value
        guns[name] = column
    orders = env.batch.hook_state[0]
    for name, value in ((PICKUP_HAS, True), (PICKUP_POINT, found["pos"]), (PICKUP_KIND, jaxdrops.FIREARM)):
        orders[name][scenes, MATE] = value


def _play(env: Any, step: Callable[[int], None]) -> dict[str, Played]:
    """Play every scene in `env`, one `step` at a time, with the bots held where they stand and their guns empty."""
    batch, scenes = env.batch, list(SCENES.values())
    # An entry of another type than the tick gives back brings a second copy of the program into memory.
    states = [device_tree(state) for state in (batch.state, *batch.hook_state)]
    wide = [name for state in states for name, leaf in state.items() if np.asarray(leaf).dtype.itemsize == 8]
    assert not wide, f"the state starts with 64-bit entries: {wide}"
    places = np.asarray([[AT_THE_CLIFF if t.plants else HERE, *t.others] for t in scenes], np.float32)
    areas = np.asarray(batch.area_at(jnp.asarray(places)))
    kinds: Any = np.asarray([max(t.kind, 0) for t in scenes])
    rows = np.arange(len(scenes))
    dies = np.asarray([STEPS if t.dies_after is None else t.dies_after for t in scenes])
    runs: Any = np.asarray([t.runs for t in scenes])
    began = np.full(len(scenes), -1)
    leaves = np.asarray([STEPS if t.leaves_after is None else t.leaves_after for t in scenes])
    seen: list[Any] = []
    traced = 0
    batch.state["positions"], batch.state["area_index"] = places.copy(), areas.copy()
    _set_up(env)

    def read() -> None:
        state, guns = batch.state, world._held_guns(env)
        now = {
            "health": state["health"],
            "left": np.asarray(_hook(env)["count"])[rows, THROWER, kinds],
            "blast_from": state["blast_from"],
            "over": state["round_over"],
            "items": {name: guns[f"item_{name}"] for name in jaxdrops.ItemTables._fields},
            "guns": {name: guns[f"gun_{name}"] for name in GUN_FIELDS},
            "charge": np.asarray(_hook(env)["charge_state"])[:, THROWER] != NO_CHARGE,
            "suppression": state["suppression"],
        }
        seen.append(jax.tree.map(lambda leaf: np.asarray(leaf).copy(), now))

    read()
    for k in range(STEPS):
        now: Any = places.copy()
        now[runs, THROWER, 0] += RUN * world.TICK * np.asarray(np.maximum(k - began - LETS_GO, 0))[runs]
        now[(began >= 0) & (k - began >= leaves), THROWER] = OUT_OF_REACH
        batch.state["positions"], batch.state["area_index"] = now, areas.copy()
        dying = (began >= 0) & (k - began == dies)
        if dying.any():
            health, alive = np.asarray(batch.state["health"]).copy(), np.asarray(batch.state["alive"]).copy()
            health[dying, THROWER], alive[dying, THROWER] = 0.0, False
            batch.state["health"], batch.state["alive"] = health, alive
        if k == USE:
            _order_pickup(env)
        new = np.asarray([t.reborn == k for t in scenes])
        state = batch.state
        state["health"] = np.where(new[:, None] & (np.arange(4) == THROWER), 100.0, state["health"]).astype(np.float32)
        state["alive"] = np.asarray(state["alive"]) | (new[:, None] & (np.arange(4) == THROWER))
        state["respawns"] = np.asarray(state["respawns"]) + (new[:, None] & (np.arange(4) == THROWER))
        step(k)
        if k == 0:
            traced = step_traces()
        elif k == 1:
            assert step_traces() == traced, "the second tick compiled the step again"
        read()
        began = np.where((began < 0) & (seen[-1]["left"] < seen[-2]["left"]), k, began)
    every = jax.tree.map(lambda *column: np.stack(column), *seen)
    return {name: Played(**jax.tree.map(lambda leaf, r=r: leaf[:, r], every)) for r, name in enumerate(NAMES)}


class Asked(NamedTuple):
    """What a level 1 thrower's level 0 asks for: the carry of `_throws`."""

    kind: Any
    area: Any
    plants: Any = None  # its charge, as level 1's order says (`_plant_orders`); None: nobody plants


def _throws(params: Any, asked: Asked, own: Any, order: Any) -> tuple[Any, Any]:
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, own
    plants = jnp.zeros(jnp.shape(asked.kind), jnp.bool_) if asked.plants is None else asked.plants
    return to_intents(order)._replace(
        throw_kind=jnp.where(plants, -1, asked.kind),
        throw_area=asked.area,
        fire=jnp.bool_(False),
        detonate=jnp.bool_(True),
        # The order names the surface (`level0order.with_charge`), at both levels.
        plant=plants & order.plant,
        take_back=jnp.bool_(False),
        has_aim_point=plants & order.has_aim_point,
        crouch=jnp.bool_(False),
        move_to=jnp.int32(-1),
        has_move_point=jnp.bool_(False),
        # Its view stays where it is: the item of a pickup order lies on it.
        aim_at=jnp.int32(-1),
    ), asked


def _asked(step: int = 0) -> Asked:
    """Rounds x learners: the thrower asks for its throw at `step`, its teammate for nothing."""
    frags = [t.then_frag is not None and step >= t.then_frag for t in SCENES.values()]
    kinds = np.asarray(
        [[FRAG if frag else t.kind, NOTHING] for t, frag in zip(SCENES.values(), frags, strict=True)], np.int32
    )
    plants = np.asarray([[t.plants, False] for t in SCENES.values()])
    targets = [THERE if frag else t.target for t, frag in zip(SCENES.values(), frags, strict=True)]
    areas = np.asarray([[_area(target), -1] for target in targets], np.int32)
    return Asked(kinds, areas, plants)


def _plant_orders() -> Action:
    """Level 1's orders: the thrower of a scene that `plants` plants its charge. Nobody else has an order."""
    base = no_action(2, heads=True)
    whole = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (len(NAMES), *np.shape(leaf))).copy(), base)
    plants = np.asarray([[t.plants, False] for t in SCENES.values()])
    return whole._replace(orders=whole.orders._replace(plant=plants, throw_only=plants))


@functools.cache
def _env_level1(live_grenades: bool = False) -> Level1Env:
    """`live_grenades`: the bots see and remember what lies there, as a learned level 1 does under level 2."""
    source, asked = _squad_yard(), _asked()
    features = Features(respawns=True, counterattacks=False, objectives="none", drops=True, explosives=SWITCHES)
    # The opponents are the passive ones: they have no orders and stand upright, but throw a molotov that they hold.
    env = Level1Env(
        source.sim,
        Level1Config(
            stage=CurriculumStage("parity-squads", features),
            learners=2,
            opponents_count=2,
            rounds=len(NAMES),
            episode_seconds=60.0,
            kit=KIT,
            armour_classes=True,
            contract=True,
            heads=True,
            live_grenades=live_grenades,
            # The scenes whose thrower stands in the blast and asks for the trigger at every step.
            charge_hold=True,
        ),
        3,
        episode=Level1Episode((Level0Knobs(),) * 4, SERVER),
        explosive_tables=_yard_tables(),
        level0=Level0Plug(_throws, carry=Asked(jnp.int32(-1), jnp.int32(-1), jnp.bool_(False))),
        hull_field=world.field_of(source),
    )
    world.set_carry(env, asked)
    world.wait_whole_step(env)
    _dress(env)
    return env


@functools.cache
def level1() -> dict[str, Played]:
    """What level 1's squads do."""
    env, orders = _env_level1(), _plant_orders()

    def step(k: int) -> None:
        if any(t.then_frag == k for t in SCENES.values()):
            world.set_carry(env, _asked(k))
        env.step(orders if k == 0 else None)

    return _play(env, step)


def standing_defenders(tables: Any, looks: Any) -> Any:
    """Level 2's scripted defenders, but they stand, as the passive enemies of level 1 do. A defender that sees an enemy
    crouches, and the eyes of a crouched player are nearer to a blast on the ground."""
    policy = layered_defenders(tables, looks)

    def standing(*args: Any) -> tuple[Any, Any]:
        orders, state = policy(*args)
        return orders._replace(stance=jnp.zeros_like(orders.stance)), state

    return standing


@functools.cache
def _env_level2() -> Any:
    source = _squad_yard()
    features = Features(
        respawns=True, counterattacks=False, objectives="capture", stages=1, drops=True, explosives=SWITCHES
    )
    env = world.level2_env(
        source,
        SPAWN,
        THERE,
        walks=False,
        stage=CurriculumStage("parity-squads", features),
        size=2,
        rounds=len(NAMES),
        kit=KIT,
        armour_classes=True,
        tables=_yard_tables(),
        server=SERVER,
        # The defenders have a commander who orders nothing, so they stand. Their own scripts crouch near an enemy, and
        # a blast is measured to the eye.
        opponent_commanded=True,
        # Only the round clock ends a round.
        time_limit=60.0,
    )
    _dress(env)
    return env


@functools.cache
def level2() -> dict[str, Played]:
    """What level 2's squads do."""
    from mapgen.sim.level2env import UTILITY_NONE, no_orders  # noqa: PLC0415

    env = _env_level2()
    idle = jax.tree.map(
        lambda leaf: np.broadcast_to(np.asarray(leaf), (len(NAMES), 2)).copy(),
        no_orders(2),
    )

    def step(k: int) -> None:
        asked = _asked(k)
        utility = np.where(asked.kind >= 0, asked.kind + 1, UTILITY_NONE).astype(np.int32)
        if k == 0:
            # In its first tick a bot does not know yet that it stands at a surface.
            utility = np.where(asked.plants, UTILITY_NONE, utility)
        env.set_orders(idle._replace(utility=utility, utility_area=asked.area))
        env.set_orders(idle, side="defend")
        env.tick()

    return _play(env, step)


def _dress(env: Any) -> None:
    """Nobody wears armour but `ARMOURED_FOE`, who wears the heavy one."""
    from mapgen.sim.level0loadout import ARMOUR_ITEMS  # noqa: PLC0415
    from mapgen.sim.level1env import ARMOUR_FACTORS  # noqa: PLC0415

    worn = np.full((len(NAMES), 4), ARMOUR_ITEMS.index("none"))
    worn[:, ARMOURED_FOE] = np.argmin([sum(factors) for factors in ARMOUR_FACTORS])
    engagement = next(s for s in env.batch.hook_state if "gun_clip" in s)
    engagement["armour_groups"] = np.asarray(ARMOUR_FACTORS, np.float32)[worn]


def _one_round(level: str, places: Sequence[tuple[float, float]]) -> tuple[Any, Any]:
    """The state after one round of the teammate along +x, by the level's own engagement, and the suppression that the
    round gives each bot. `places` is where the bots stand. The teammate's gun is a rifle: its rounds go through a body.
    Nobody wears armour, and the round has no error."""
    env = _env_level1() if level == "level1" else _env_level2()
    engagement = world.level1_engagement(env)
    core = {name: jnp.asarray(leaf[0]) for name, leaf in env.batch.state.items()}
    stand = jnp.asarray([(x, y, 0.0) for x, y in places], jnp.float32)
    nobody, everybody = jnp.zeros(4, jnp.int32), jnp.ones(4, jnp.bool_)
    core |= {
        "positions": stand,
        "shot_from": stand,
        "view": jnp.asarray([(0.0, 0.0) if bot == MATE else (np.nan, np.nan) for bot in range(4)], jnp.float32),
        "health": jnp.full(4, 1000.0, jnp.float32),
        "alive": everybody,
        "round_over": jnp.bool_(False),
        **{name: jnp.zeros(4, jnp.bool_) for name in ("crouched", "prone", "protected") if name in core},
        **{name: jnp.zeros_like(core[name]) for name in ("aim_punch", "kick_ahead") if name in core},
    }
    after, *_, hits = engagement._bullet_hits(
        core,
        {
            "aim_group": jnp.full(4, HIT_GROUPS.index("chest"), jnp.int32),
            "armour_groups": jnp.ones((4, len(HIT_GROUPS)), jnp.float32),
        },
        key=jax.random.key(0),
        guns={"shots": nobody.at[MATE].set(1), "shot_at": jnp.zeros(4), "kit": jnp.arange(4)},
        tables=SimpleNamespace(
            melee=None,
            spread_tan=jnp.zeros(4, jnp.float32),
            spread_pitch=jnp.ones(4, jnp.float32),
            pellets=jnp.ones(4, jnp.int32),
            cycle=jnp.full(4, 0.1),
        ),
        has=jnp.arange(4) == MATE,
        target=nobody + FOE,
        distance=jnp.full(4, 150.0, jnp.float32),
        walls=jnp.where(jnp.eye(4, dtype=jnp.bool_), jnp.inf, 0.0),
    )
    return after, hits.gained


def health_behind(level: str) -> tuple[float, float]:
    """The health that one round of the teammate takes from an enemy straight ahead and from the enemy behind it."""
    after, _ = _one_round(level, ((0.0, 200.0), (0.0, 0.0), (150.0, 0.0), (210.0, 0.0)))
    lost = 1000.0 - np.asarray(after["health"])
    return float(lost[FOE]), float(lost[ARMOURED_FOE])


def suppression_of_a_round(level: str) -> np.ndarray[Any, Any]:
    """The suppression that a round gives each bot: a teammate at its side, the shooter, an enemy 25 units beside its
    line and one 50 units beside it. Then the level of an enemy after each of 30 steps, from the round that brought it
    to 80 on: it holds and falls."""
    _, gained = _one_round(level, ((200.0, 30.0), (0.0, 0.0), (300.0, -25.0), (400.0, 50.0)))
    rise = np.asarray(gained)
    assert rise[FOE] > rise[ARMOURED_FOE] > 0.0
    kept = of(level)["suppressed"].suppression[:30, FOE]
    assert kept[5] == kept[0] > kept[-1]
    return np.concatenate([rise, kept])


def suppression_of_a_blast(level: str) -> np.ndarray[Any, Any]:
    """The suppression of the three bots around a frag in the step of the blast and in each of the 5 after it."""
    shot = of(level)["frag"]
    after = shot.suppression[shot.began + int(shot.went_off()) :][:6, MATE:]
    assert after.max() > 0.0
    return after


class Reference(NamedTuple):
    """A throw of level 0: where the grenade goes off, and the steps from the press to the blast."""

    blast: np.ndarray[Any, Any]
    steps: int
    damage: float  # of a target `SAFE` from the blast


@functools.cache
def level0(velocity: float = 0.0, grenade: str = "frag") -> Reference:
    """Level 0's own thrower, who throws `grenade` from `HERE` to `THERE` and leaves it at `velocity` along +x. A frag
    is cooked."""
    from mapgen.sim import grenadeenv  # noqa: PLC0415
    from mapgen.sim.explosives import LAND_HEIGHT  # noqa: PLC0415

    source = world.yard(sees=True)
    assert source.mesh is not None
    eye, aim = np.array([[*HERE[:2], grenadeenv.EYE_HEIGHT]]), np.array([[*THERE[:2], LAND_HEIGHT]])
    zero = np.zeros(1, np.int64)
    line = (aim - eye)[0]
    episode = grenadeenv.Episode(
        zero + list(grenadeenv.ENTITIES).index(grenade),
        zero,
        zero,
        eye,
        aim,
        np.arctan2(line[1:2], line[:1]),
        np.hypot(line[:1], line[1:2]),
        line[2:],
        False,
        np.array([[velocity, 0.0, 0.0]]),
    )
    action = grenadeenv.scripted_policy(episode, 0)
    flown = grenadeenv.fly(episode, action, {0: source.mesh})
    held = float(grenadeenv.press_seconds(episode.grenade, action.underhand, action.cook)[0])
    # A player at the target, `SAFE` from the blast.
    near = np.array([[THERE[0] + SAFE, THERE[1], LAND_HEIGHT]])
    share = grenadeenv.blast_share(episode._replace(target=near), aim, 0.0, {0: source.mesh})
    return Reference(
        flown.blast[0],
        round((held + float(flown.flight[0])) / world.TICK),
        grenadeenv.FRAG_DAMAGE * float(share[0]),
    )


def of(level: str) -> dict[str, Played]:
    """The rounds of `level`."""
    return level1() if level == "level1" else level2()


# The two sides of the only doorway in a wall, which has a window in it.
INSIDE: Point = (SPACING, SPACING, 0.0)
OUTSIDE: Point = (4 * SPACING, SPACING, 0.0)


@functools.cache
def window_mesh() -> CollisionMesh:
    """The yard with the window, for the throws: its wall is too high to throw over."""
    yard = world.window_yard(world.WINDOW).mesh
    assert yard is not None
    x, far = (world.WINDOW.mins[0] + world.WINDOW.maxs[0]) / 2, world.SIDE * SPACING + 100.0
    top = world._box_mesh([(x - 8.0, -200.0, 200.0, x + 8.0, far, 4000.0)])
    glass = np.concatenate([yard.glass_faces, np.zeros(len(top.faces), np.bool_)])
    return CollisionMesh(
        np.concatenate([yard.vertices, top.vertices]),
        np.concatenate([yard.faces, top.faces + len(yard.vertices)]),
        glass_faces=glass,
        pane_faces=glass,
    )


@functools.cache
def _window_tables() -> Any:
    return explosives.build_tables(world.window_yard(world.WINDOW).sim, window_mesh())


def _window_level0(broken: bool) -> np.ndarray[Any, Any]:
    from mapgen.sim import grenadeenv, grenadetable  # noqa: PLC0415
    from mapgen.sim.explosives import LAND_HEIGHT  # noqa: PLC0415

    mesh = window_mesh()
    aim = np.array([[*OUTSIDE[:2], LAND_HEIGHT]])
    episode = grenadetable._episode(0, np.zeros(1), np.array([[*INSIDE[:2], EYE_HEIGHT]]), aim, prone=False)
    meshes = {0: grenadetable.without_panes(mesh) if broken else mesh}
    return np.asarray(grenadeenv.fly(episode, grenadeenv.scripted_policy(episode, 0), meshes).blast[0])


def _window_env(level: str) -> tuple[Any, Callable[[], None]]:
    """A thrower of `level` who throws a frag from `INSIDE` to `OUTSIDE` in two rounds, and what plays one step."""
    source = world.window_yard(world.WINDOW)
    world._fields[id(source)] = (source, world.window_field(world.WINDOW))
    area = world.nearest_area(source, OUTSIDE)
    switches = ExplosiveFeatures(frag=True, fuse_timing=True)
    if level == "level1":
        features = Features(respawns=False, counterattacks=False, objectives="none", explosives=switches)
        env = Level1Env(
            source.sim,
            Level1Config(
                stage=CurriculumStage("parity-window", features),
                learners=1,
                opponents_count=1,
                rounds=2,
                episode_seconds=60.0,
                kit=(("frag", 1),),
            ),
            3,
            explosive_tables=_window_tables(),
            level0=Level0Plug(_throws, carry=Asked(jnp.int32(-1), jnp.int32(-1), jnp.bool_(False))),
            hull_field=world.field_of(source),
        )
        world.set_carry(
            env, Asked(np.full((2, 1), FRAG, np.int32), np.full((2, 1), area, np.int32), np.zeros((2, 1), bool))
        )
        return env, lambda: env.step() and None
    from mapgen.sim.level2env import no_orders  # noqa: PLC0415

    features = Features(respawns=False, counterattacks=False, objectives="capture", stages=1, explosives=switches)
    env2 = world.level2_env(
        source,
        (0.0, 0.0, 0.0),
        OUTSIDE,
        walks=False,
        stage=CurriculumStage("parity-window", features),
        rounds=2,
        kit=(("frag", 1),),
        tables=_window_tables(),
    )
    idle = jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (2, 1)).copy(), no_orders(1))
    orders = idle._replace(utility=np.full((2, 1), FRAG + 1, np.int32), utility_area=np.full((2, 1), area, np.int32))

    def step() -> None:
        env2.set_orders(orders)
        env2.tick()

    return env2, step


class WindowThrow(NamedTuple):
    """Where a frag thrown at a window went off, and whether the window is broken after it."""

    blast: np.ndarray[Any, Any]
    broken: bool


@functools.cache
def window_throw(level: str) -> tuple[WindowThrow, WindowThrow]:
    """The same throw of `level` with the window whole and with it broken."""
    if level == "level0":
        return WindowThrow(_window_level0(broken=False), True), WindowThrow(_window_level0(broken=True), True)
    env, step = _window_env(level)
    batch = env.batch
    places = np.asarray([[INSIDE, (4 * SPACING, 4 * SPACING, 0.0)]] * 2, np.float32)
    areas = np.asarray(batch.area_at(jnp.asarray(places)))
    taken = np.zeros_like(np.asarray(batch.state["breaking_taken"]))
    taken[1] = np.inf
    batch.state["breaking_taken"] = taken
    slot = np.asarray(_hook(env)["command_agent"]).shape[1] - 2
    for _ in range(STEPS):
        batch.state["positions"], batch.state["area_index"] = places.copy(), areas.copy()
        step()
        if (np.asarray(_hook(env)["command_state"])[:, slot] == GONE_OFF).all():
            break
    else:
        raise AssertionError(f"{level}: the frag did not go off in {STEPS} steps")
    ends, after = np.asarray(_hook(env)["land_point"])[:, slot], np.asarray(batch.state["breaking_taken"])[:, 0]
    whole, open_ = (WindowThrow(ends[r], bool(after[r] > 0.0)) for r in range(2))
    return whole, open_
