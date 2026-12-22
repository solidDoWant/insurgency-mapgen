"""The bots of the parity guard that hold still and do one thing each: hold the trigger with one gun, lean, look up.

Every `Puppet` is one episode of level 0's environment and one round of level 1's world. All of them play together, so
each level compiles one world for all of these rules. A level 1 puppet's level 0 is one function that reads what to do
from its carry, so the worlds of all puppets are the same program.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np
import pytest

from mapgen.sim import jaxguns, level0draw, level0env, level0weapons
from mapgen.sim.guns import Gun
from mapgen.sim.jaxguns import GunTables, gun_tables
from mapgen.sim.kits import attacker_weapons
from mapgen.sim.level0hook import Level0Switches
from mapgen.sim.regions import RegionSource
from tests.sim import parity_world as world

STEPS = 90
# The gun of a puppet with none of its own: the one that levels 1 and 2 give their first attacker.
OWN_WEAPON: Final = attacker_weapons(1)[0]
UNKILLABLE = 1e6
ASK_DEGREES = 30.0

# One gun for each rule of firing and reloading.
MAGAZINE_GUN = Gun(cycle=0.25, magazine=5, spares=2, chamber=False, tactical=1.0, empty=1.5)
BURST_GUN = Gun(
    cycle=0.1,
    magazine=9,
    spares=1,
    chamber=False,
    tactical=1.0,
    empty=1.5,
    burst_rounds=3,
    burst_delay=0.5,
    burst_only=True,
)
TUBE_GUN = Gun(
    cycle=0.3,
    magazine=4,
    spares=6,
    chamber=False,
    round_by_round=True,
    first_round=0.5,
    per_round=0.3,
    chamber_time=0.4,
    interrupt=0.2,
    finish=0.2,
    no_interrupt=True,
)
GAP_GUN = Gun(cycle=0.25, magazine=5, spares=2, chamber=False, tactical=1.0, empty=1.5, reload_fire_gap=0.5)
SEMI_GUN = replace(MAGAZINE_GUN, has_semi=True, semi_only=True)


class Puppet(NamedTuple):
    """What one bot does at every step. `reloads`: it asks for a reload when its own count says the gun is empty.
    `racked`: it starts with a gun ready to fire, not one just drawn at its spawn. `look_up`: the degrees it asks its
    view to rise by each step. `walks`: it walks straight ahead of the map's first axis all the time."""

    fire: bool = True
    reloads: bool = False
    racked: bool = True
    look_up: float = 0.0
    lean: int = 0
    crouched: bool = False
    walks: bool = False
    gun: Gun | None = None


PUPPETS: Final[dict[str, Puppet]] = {
    "magazine": Puppet(gun=MAGAZINE_GUN, reloads=True),
    "never_reloads": Puppet(gun=MAGAZINE_GUN),
    "semi": Puppet(gun=SEMI_GUN, reloads=True),
    "burst": Puppet(gun=BURST_GUN, reloads=True),
    "tube": Puppet(gun=TUBE_GUN, reloads=True),
    "gap": Puppet(gun=GAP_GUN, reloads=True),
    "at_the_sky": Puppet(gun=MAGAZINE_GUN, reloads=True, look_up=ASK_DEGREES),
    "spawned": Puppet(fire=False, racked=False),
    "leaning": Puppet(fire=False, lean=1),
    "leaning_crouched": Puppet(fire=False, lean=1, crouched=True),
    "leaning_on_the_move": Puppet(fire=False, lean=1, walks=True),
    "looking_up": Puppet(fire=False, look_up=ASK_DEGREES),
    # The kick of a round has a random part, so these rules read the mean of several bots.
    **{f"sprays_{k}": Puppet() for k in range(8)},
}
NAMES: Final = tuple(PUPPETS)
SPRAYS: Final = tuple(name for name in NAMES if name.startswith("sprays_"))


class Told(NamedTuple):
    """A `Puppet` as arrays, for one bot: the carry of its level 0."""

    fire: Any
    reloads: Any
    turn: Any  # 2: yaw and pitch, degrees
    lean: Any
    crouched: Any
    walks: Any


def _told() -> Told:
    """Every puppet, one row each."""
    every = PUPPETS.values()
    return Told(
        jnp.asarray([p.fire for p in every]),
        jnp.asarray([p.reloads for p in every]),
        jnp.asarray([(0.0, p.look_up) for p in every], jnp.float32),
        jnp.asarray([p.lean for p in every], jnp.int32),
        jnp.asarray([p.crouched for p in every]),
        jnp.asarray([p.walks for p in every]),
    )


def _ahead(position: Any) -> Any:
    """A point that a walking puppet at `position` never reaches."""
    return position + jnp.asarray([100.0, 0.0, 0.0], jnp.float32)


class Puppets(NamedTuple):
    """What the puppets of one level did: for each value, steps + 1 x puppets, the first row before the first step.

    `clip`, `kind`, `estimate`, `spares` and `wait` are their guns' (`kind` is `jaxguns.NONE` without a reload, `spares`
    the rounds in the spare magazines, `wait` the seconds until the gun can fire). `pitch` is the view's, `punch` the
    degrees that the aim punch turns a round up, `recoil` the aim punch in the bot's recoil state, and `leaned` how far
    a shot starts from where the bot stands. `rack` is each gun's rack time."""

    clip: np.ndarray[Any, Any]
    kind: np.ndarray[Any, Any]
    estimate: np.ndarray[Any, Any]
    spares: np.ndarray[Any, Any]
    wait: np.ndarray[Any, Any]
    pitch: np.ndarray[Any, Any]
    punch: np.ndarray[Any, Any]
    recoil: np.ndarray[Any, Any]
    leaned: np.ndarray[Any, Any]
    rack: np.ndarray[Any, Any]

    def of(self, name: str) -> Puppets:
        """The puppet `name` alone."""
        return Puppets(*(np.asarray(column)[..., NAMES.index(name)] for column in self))


def _custom() -> tuple[list[int], GunTables]:
    """The rows of the puppets that have a gun of their own, and the table of these guns."""
    rows = [k for k, p in enumerate(PUPPETS.values()) if p.gun is not None]
    return rows, gun_tables([p.gun for p in PUPPETS.values() if p.gun is not None])


def _fitted(custom: Any, like: Any) -> Any:
    """`custom` with as many magazine slots as `like` when it is a table of magazines."""
    custom = jnp.asarray(custom)
    missing = like.shape[-1] - custom.shape[-1] if like.ndim > 1 and custom.ndim > 1 else 0
    return jnp.pad(custom, [(0, 0)] * (custom.ndim - 1) + [(0, missing)]) if missing > 0 else custom


def _only_draw(weapon: str) -> level0draw.Pool:
    """Level 0's weapon pool with every chance on `weapon`, with no upgrade and its stats unscaled."""
    drawn = level0weapons.pool()
    assert weapon in drawn.weapons, f"level 0 never draws {weapon}"
    chances = tuple(float(w == weapon) for w in drawn.weapons)
    return replace(drawn, chances=chances, perturbation=(1.0, 1.0), upgrade_share=0.0)


def _yard(water: float) -> RegionSource:
    """The yard of the puppets, where everyone sees everyone, under `water` units of water."""
    source = world.yard(sees=True)
    return world.flooded(source, water) if water else source


def _level0_start(water: float) -> tuple[Any, Any]:
    """An episode of level 0's environment for each puppet, with its gun in hand and its enemy unkillable, and its
    first observation."""
    config = level0env.Level0Config(
        batch=len(NAMES),
        episode_seconds=(STEPS + 10) * world.TICK,
        knob_ranges=world.GUN_NO_ERROR,
        guns="full",
        episode_loadout=True,
        target_health=True,
        weapon_draw=True,
        lean=True,
        crouch=True,
        region_sources={"parity_coop": _yard(water)},
        falling=water > 0.0,
        region_count=1,
        held_out=(),
    )
    only = _only_draw(OWN_WEAPON)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level0weapons, "pool", lambda: only)
        state, obs = level0env.reset(jax.random.key(3), config)
    rows, custom = _custom()
    tables = GunTables(
        *(
            leaf if new is None or leaf is None else leaf.at[jnp.asarray(rows)].set(_fitted(new[:, None], leaf))
            for leaf, new in zip(state.drawn_gun_table, custom, strict=True)
        )
    )
    # The reset gave every gun its state at the spawn; only a puppet's own gun starts anew.
    mine = jnp.asarray(rows)
    fresh = jax.vmap(level0weapons.gun_start)(tables)
    gun = {name: leaf.at[mine].set(fresh[name][mine]) for name, leaf in state.gun.items()}
    ready = jnp.asarray([p.racked for p in PUPPETS.values()])[:, None]
    gun |= {"wait": jnp.where(ready, 0.0, gun["wait"]), "racked": gun["racked"] | ready}
    state = state._replace(
        drawn_gun_table=tables,
        gun=gun,
        # The punch and the cone of a round are one number in level 0's motor: without the cone it is the punch.
        drawn_recoil_table=state.drawn_recoil_table._replace(spread=jnp.zeros_like(state.drawn_recoil_table.spread)),
        target_health=jnp.full_like(state.target_health, UNKILLABLE),
        motors=state.motors._replace(pitch=jnp.zeros_like(state.motors.pitch)),
    )
    return state, obs


@functools.cache
def level0(water: float = 0.0) -> Puppets:
    """What the puppets do in level 0's environment, under `water` units of water."""
    told, (start, first) = _told(), _level0_start(water)

    def read(state: Any) -> tuple[Any, ...]:
        gun = {k: state.gun[k][:, 0] for k in ("clip", "kind", "estimate", "mags", "wait")}
        me = jax.tree.map(lambda leaf: leaf[:, level0env.LEARNER], state.motors)
        shot, _ = jax.vmap(level0env.leaned_points)(me)
        return (
            gun["clip"],
            gun["kind"],
            gun["estimate"],
            gun["mags"].sum(axis=-1),
            gun["wait"],
            me.pitch,
            me.punch[:, 1],
            state.recoil.pitch.reshape(len(NAMES), -1)[:, 0],
            jnp.linalg.norm(shot - me.position, axis=-1),
        )

    def play(now: tuple[Any, Any], _: Any) -> tuple[Any, Any]:
        state, obs = now
        dry = (obs.ammo_estimate < 0.5) & ~jnp.asarray(obs.reloading, jnp.bool_)
        action = level0env.scripted_policy(obs, jax.random.key(0))._replace(
            fire=told.fire,
            reload=told.reloads & dry,
            view_change=told.turn,
            lean=told.lean,
            crouch=told.crouched,
            has_move_point=told.walks,
            move_point=_ahead(state.motors.position[:, level0env.LEARNER]),
            move_to=jnp.full(len(NAMES), -1, jnp.int32),
        )
        result = level0env.step(state, action)
        return (result.state, result.observation), read(result.state)

    _, rows = jax.jit(lambda state: jax.lax.scan(play, (state, first), None, STEPS))(start)
    columns = (np.concatenate([np.asarray(a)[None], np.asarray(b)]) for a, b in zip(read(start), rows, strict=True))
    return Puppets(*columns, np.asarray(start.drawn_gun_table.rack)[:, 0])


def _puppet(params: Any, told: Told, own: Any, order: Any) -> tuple[Any, Any]:
    """The level 0 of every puppet in level 1's world: it does what its carry says."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params
    dry = (own.ammo_estimate < 0.5) & ~own.reloading
    intents = to_intents(order)._replace(
        fire=told.fire, reload=told.reloads & dry, view_change=told.turn, lean=told.lean, crouch=told.crouched
    )
    goes = {"has_move_point": told.walks, "move_point": _ahead(own.position)}
    intents = intents._replace(**{k: jnp.where(told.walks, v, getattr(intents, k)) for k, v in goes.items()})
    return intents, told


def level1_puppets(told: Told, *, rounds: int, water: float = 0.0) -> Any:
    """Level 1's world with one learner in each round doing what its row of `told` says, looking at an enemy it sees."""
    source = _yard(water)
    env = world.level1_env(
        source,
        world.FLOOR_START,
        _puppet,
        switches=Level0Switches(lean=True),
        carry=jax.tree.map(lambda leaf: leaf[0], told),
        rounds=rounds,
    )
    world.set_carry(env, jax.tree.map(lambda leaf: leaf[:, None], told))
    return env


def step_level1(env: Any, stay: Any) -> None:
    """One step of `env` with its enemies unkillable, so that every puppet goes on seeing one."""
    health = np.asarray(env.batch.state["health"]).copy()
    health[:, 1] = UNKILLABLE
    env.batch.state["health"] = health
    env.step(stay)


@functools.cache
def level1(water: float = 0.0) -> Puppets:
    """What the puppets do in level 1's world, under `water` units of water."""
    count = len(NAMES)
    env = level1_puppets(_told(), rounds=count, water=water)
    engagement = world.level1_engagement(env)
    rows, custom = _custom()
    # The guns of the learner and the enemy keep their rows; the puppets' own guns follow.
    first: Any = engagement._guns
    slots = max(first.start_mags.shape[1], custom.start_mags.shape[1])
    padded = [
        t._replace(start_mags=jnp.pad(t.start_mags, ((0, 0), (0, slots - t.start_mags.shape[1]))))
        for t in (first, custom)
    ]
    # Whether one gun's spares load into another is a square of all guns: none of one table loads a gun of the other.
    fits = jax.scipy.linalg.block_diag(*(t.fits for t in padded)).astype(jnp.bool_)
    padded = [t._replace(fits=None) for t in padded]
    tables = GunTables(*(None if a is None else jnp.concatenate([a, b]) for a, b in zip(*padded, strict=True)))
    tables = tables._replace(fits=fits)
    engagement._guns = tables
    held = world._held_guns(env)
    kit = np.asarray(held["gun_kit"]).copy()
    kit[rows, 0] = np.arange(len(rows)) + first.magazine.shape[0]
    mine = kit[:, 0]
    # The world gave every gun its state at the spawn, and it stays: a rule reads it. A puppet's own gun gets the state
    # that a spawn gives that gun. Only a puppet that starts with its gun ready skips the rack.
    own = jaxguns.gun_state([p.gun for p in PUPPETS.values() if p.gun is not None], custom, 1)
    mags = np.pad(np.asarray(held["gun_mags"]), ((0, 0), (0, 0), (0, slots - held["gun_mags"].shape[2])))
    mags[rows, 0] = np.pad(own["mags"][0], ((0, 0), (0, slots - own["mags"].shape[2])))
    held |= {"gun_kit": kit, "gun_mags": mags}
    ready = np.flatnonzero([p.racked for p in PUPPETS.values()])
    for name, skipped in {"clip": None, "estimate": None, "wait": 0.0, "racked": True}.items():
        column = np.asarray(held[f"gun_{name}"]).copy()
        column[rows, 0] = own[name][0]
        if skipped is not None:
            column[ready, 0] = skipped
        held[f"gun_{name}"] = column

    hook = env.batch.hooks[0]

    def read() -> tuple[Any, ...]:
        gun, state = world._held_guns(env), env.batch.state
        names = ("gun_clip", "gun_kind", "gun_estimate", "gun_mags", "gun_wait")
        clip, kind, estimate, spare, wait = (np.asarray(gun[name])[:, 0].copy() for name in names)
        off = np.asarray(state["shot_from"])[:, 0] - np.asarray(state["positions"])[:, 0]
        return (
            clip,
            kind,
            estimate,
            spare.sum(axis=-1),
            wait,
            np.nan_to_num(np.asarray(state["view"])[:, 0, 1]),
            np.asarray(state["aim_punch"])[:, 0].copy(),
            np.asarray(world._hook_tree(env, hook, 0)["recoil"].pitch)[:, 0].copy(),
            np.linalg.norm(off, axis=-1),
        )

    stay = world.move_to_area(env, world.nearest_area(world.yard(sees=True), world.FLOOR_START))
    seen = [read()]
    for _ in range(STEPS):
        step_level1(env, stay)
        seen.append(read())
    return Puppets(*(np.stack(column) for column in zip(*seen, strict=True)), np.asarray(tables.rack)[mine])
