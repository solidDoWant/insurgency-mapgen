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
from mapgen.sim.settings import Level0Knobs
from tests.sim import parity_world as world
from tests.sim.parity_world import Point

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
    view to rise by each step. `walks`: it walks straight ahead of the map's first axis all the time. `tracks`: its
    enemy runs past it, and it turns its view to where it sees the enemy."""

    fire: bool = True
    reloads: bool = False
    racked: bool = True
    look_up: float = 0.0
    lean: int = 0
    crouched: bool = False
    walks: bool = False
    tracks: bool = False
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
    "tracks": Puppet(fire=False, tracks=True),
    # The kick of a round has a random part, so these rules read the mean of several bots.
    **{f"sprays_{k}": Puppet() for k in range(8)},
}
NAMES: Final = tuple(PUPPETS)
TRACKER: Final = NAMES.index("tracks")
# The enemy of the puppet that tracks one: where it is after each step, on a line along y across the puppet's view.
PASSING = 100.0  # units a second
PASSES: Final = [(384.0, PASSING * world.TICK * min(k, 20) - 40.0, 0.0) for k in range(STEPS + 1)]
SPRAYS: Final = tuple(name for name in NAMES if name.startswith("sprays_"))


class Told(NamedTuple):
    """A `Puppet` as arrays, for one bot: the carry of its level 0."""

    fire: Any
    reloads: Any
    turn: Any  # 2: yaw and pitch, degrees
    lean: Any
    crouched: Any
    walks: Any
    tracks: Any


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
        jnp.asarray([p.tracks for p in every]),
    )


def _ahead(position: Any) -> Any:
    """A point that a walking puppet at `position` never reaches."""
    return position + jnp.asarray([100.0, 0.0, 0.0], jnp.float32)


class Puppets(NamedTuple):
    """What the puppets of one level did: for each value, steps + 1 x puppets, the first row before the first step.

    `clip`, `kind`, `estimate`, `spares` and `wait` are their guns' (`kind` is `jaxguns.NONE` without a reload,
    `spares` the rounds in the spare magazines, `wait` the seconds until the gun can fire). `pitch` and `yaw` are
    the view's, `punch` the degrees that the aim punch turns a round up, `recoil` the aim punch in the bot's recoil
    state, and `leaned` how far a shot starts from where the bot stands. `bearing` is the yaw from the bot to its
    enemy. `rack` is each gun's rack time and `lag` the bot's tracking lag."""

    clip: np.ndarray[Any, Any]
    kind: np.ndarray[Any, Any]
    estimate: np.ndarray[Any, Any]
    spares: np.ndarray[Any, Any]
    wait: np.ndarray[Any, Any]
    pitch: np.ndarray[Any, Any]
    punch: np.ndarray[Any, Any]
    recoil: np.ndarray[Any, Any]
    leaned: np.ndarray[Any, Any]
    yaw: np.ndarray[Any, Any]
    bearing: np.ndarray[Any, Any]
    rack: np.ndarray[Any, Any]
    lag: np.ndarray[Any, Any]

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


def _turn_to(position: Any, view: Any, point: Any) -> Any:
    """The yaw and pitch, in degrees, from `view` to `point` on the floor of the bot; none to the bot's own place."""
    offset = jnp.asarray(point) - jnp.asarray(position)
    yaw = jnp.degrees(jnp.arctan2(offset[..., 1], offset[..., 0])) - view[..., 0]
    away = jnp.linalg.norm(offset, axis=-1) > 1.0
    return jnp.stack([jnp.where(away, (yaw + 180.0) % 360.0 - 180.0, 0.0), jnp.zeros_like(yaw)], axis=-1)


def _bearing(places: Any) -> Any:
    """The yaw in degrees from the first to the second bot of each round (rounds x bots x 3)."""
    offset = places[:, 1] - places[:, 0]
    return jnp.degrees(jnp.arctan2(offset[:, 1], offset[:, 0]))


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
        motors=state.motors._replace(
            pitch=jnp.zeros_like(state.motors.pitch),
            yaw=state.motors.yaw.at[TRACKER].set(0.0),
            position=state.motors.position.at[TRACKER].set(jnp.asarray([world.FLOOR_START, PASSES[0]], jnp.float32)),
            tracking_lag=state.motors.tracking_lag.at[TRACKER].set(Level0Knobs().tracking_lag),
        ),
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
            me.yaw,
            _bearing(state.motors.position),
        )

    def play(now: tuple[Any, Any], passes: Any) -> tuple[Any, Any]:
        state, obs = now
        me = jax.tree.map(lambda leaf: leaf[:, level0env.LEARNER], state.motors)
        seen = _turn_to(me.position, jnp.stack([me.yaw, me.pitch], axis=-1), obs.target_seen)
        dry = (obs.ammo_estimate < 0.5) & ~jnp.asarray(obs.reloading, jnp.bool_)
        action = level0env.scripted_policy(obs, jax.random.key(0))._replace(
            fire=told.fire,
            reload=told.reloads & dry,
            view_change=jnp.where(told.tracks[:, None], seen, told.turn),
            lean=told.lean,
            crouch=told.crouched,
            has_move_point=told.walks,
            move_point=_ahead(state.motors.position[:, level0env.LEARNER]),
            move_to=jnp.full(len(NAMES), -1, jnp.int32),
        )
        places = state.motors.position.at[TRACKER, level0env.TARGET].set(passes)
        result = level0env.step(state._replace(motors=state.motors._replace(position=places)), action)
        return (result.state, result.observation), read(result.state)

    _, rows = jax.jit(lambda state: jax.lax.scan(play, (state, first), jnp.asarray(PASSES[1:], jnp.float32)))(start)
    columns = (np.concatenate([np.asarray(a)[None], np.asarray(b)]) for a, b in zip(read(start), rows, strict=True))
    lag = np.asarray(start.motors.tracking_lag)[:, level0env.LEARNER]
    return Puppets(*columns, np.asarray(start.drawn_gun_table.rack)[:, 0], lag)


def _puppet(params: Any, told: Told, own: Any, order: Any) -> tuple[Any, Any]:
    """The level 0 of every puppet in level 1's world: it does what its carry says."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params
    dry = (own.ammo_estimate < 0.5) & ~own.reloading
    turn = jnp.where(told.tracks, _turn_to(own.position, own.view, own.target_seen), told.turn)
    intents = to_intents(order)._replace(
        fire=told.fire, reload=told.reloads & dry, view_change=turn, lean=told.lean, crouch=told.crouched
    )
    goes = {"has_move_point": told.walks, "move_point": _ahead(own.position)}
    intents = intents._replace(**{k: jnp.where(told.walks, v, getattr(intents, k)) for k, v in goes.items()})
    return intents, told


def level1_puppets(told: Told, *, rounds: int, water: float = 0.0, level0: Any = _puppet) -> Any:
    """Level 1's world with one learner in each round doing what its row of `told` says, looking at an enemy it sees."""
    source = _yard(water)
    env = world.level1_env(
        source,
        world.FLOOR_START,
        level0,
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
    from mapgen.sim.jaxskills import FALL_BACK  # noqa: PLC0415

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
    for name, skipped in {"clip": None, "estimate": None, "fire_mode": None, "wait": 0.0, "racked": True}.items():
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
            np.nan_to_num(np.asarray(state["view"])[:, 0, 0]),
            np.asarray(_bearing(np.asarray(state["positions"]))),
        )

    def enemy_passes(place: Point) -> None:
        for name in ("positions", "shot_from"):
            places = np.asarray(env.batch.state[name]).copy()
            places[TRACKER, 1] = place
            env.batch.state[name] = places

    enemy_passes(PASSES[0])
    stay = world.move_to_area(env, world.nearest_area(world.yard(sees=True), world.FLOOR_START))
    # A goal of this kind names the enemy that the bot sees as its target; a walk names none.
    stay = stay._replace(kind=stay.kind.at[TRACKER].set(FALL_BACK))
    seen = [read()]
    for place in PASSES[1:]:
        step_level1(env, stay)
        # The enemy moves in the step, so the bot turns to where it was before it, as at level 0.
        enemy_passes(place)
        seen.append(read())
    return Puppets(
        *(np.stack(column) for column in zip(*seen, strict=True)),
        np.asarray(tables.rack)[mine],
        np.full(count, env.episode.knobs[0].tracking_lag),
    )


BIPOD_WEAPON = "weapon_m249"
GUNNERS = 8
# The steps in which a gunner lies down and its bipod is down, and the steps of fire after them.
SETTLES, BURST = 40, 12


def _climbs(pitch: Any, clip: Any) -> np.ndarray[Any, Any]:
    """The degrees that each gunner's view climbs for each of its rounds after it has settled (steps x gunners)."""
    pitch, clip = np.asarray(pitch), np.asarray(clip)
    fired = clip[SETTLES] - clip[-1]
    assert (fired > 0).all(), "a gunner did not fire"
    return np.asarray((pitch[-1] - pitch[SETTLES]) / fired)


def _gunner_level0() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    config = level0env.Level0Config(
        batch=GUNNERS,
        episode_seconds=10.0,
        knob_ranges=world.GUN_NO_ERROR,
        guns="full",
        orders=True,
        crouch=True,
        weapon=BIPOD_WEAPON,
        region_sources={"parity_coop": world.yard(sees=True)},
        region_count=1,
        held_out=(),
    )
    state, _ = level0env.reset(jax.random.key(1), config)
    assert state.order is not None
    every = jnp.ones(GUNNERS, jnp.bool_)
    state = state._replace(
        order=state.order._replace(
            bipod=every,
            prone=every,
            crouch=~every,
            move_to=jnp.full(GUNNERS, -1, jnp.int32),
            has_move_point=~every,
            fire=every,
            aim_at=jnp.full(GUNNERS, -1, jnp.int32),
            has_aim_point=~every,
        ),
        motors=state.motors._replace(pitch=jnp.zeros_like(state.motors.pitch)),
    )
    action = level0env.idle_intents(GUNNERS)._replace(fire=every, view_change=jnp.zeros((GUNNERS, 2)))

    def play(now: Any, _: Any) -> tuple[Any, Any]:
        after = level0env.step(now, action).state
        me = level0env.LEARNER
        return after, (after.motors.pitch[:, me], after.gun["clip"][:, 0], after.motors.bipod_stance[:, me])

    _, (pitch, clip, stance) = jax.jit(lambda now: jax.lax.scan(play, now, None, SETTLES + BURST))(state)
    return _climbs(pitch, clip), np.asarray(stance)


def _lies_and_fires(params: Any, carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """The level 0 of a gunner in level 1's world."""
    from mapgen.sim.level0order import to_intents  # noqa: PLC0415

    del params, own
    on = jnp.bool_(True)
    intents = to_intents(order)._replace(
        fire=on,
        view_change=jnp.zeros(2, jnp.float32),
        move_to=jnp.int32(-1),
        has_move_point=~on,
        bipod=on,
        prone=on,
        crouch=~on,
    )
    return intents, carry


def _gunner_level1() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("mapgen.sim.level1env.attacker_weapons", lambda count: [BIPOD_WEAPON] * count)
        env = world.level1_env(world.yard(sees=True), world.FLOOR_START, _lies_and_fires, rounds=GUNNERS)
    stay = world.move_to_area(env, world.nearest_area(world.yard(sees=True), world.FLOOR_START))
    rows = []
    for _ in range(SETTLES + BURST):
        step_level1(env, stay)
        motor = world._hook_tree(env, env.batch.hooks[0], 0)["motor"]
        clip = np.asarray(world._held_guns(env)["gun_clip"])[:, 0].copy()
        rows.append((np.asarray(env.batch.state["view"])[:, 0, 1].copy(), clip, np.asarray(motor.bipod_stance)[:, 0]))
    pitch, clip, stance = (np.stack(column) for column in zip(*rows, strict=True))
    return _climbs(pitch, clip), stance


@functools.cache
def gunners(level: str) -> np.ndarray[Any, Any]:
    """The climb of the view for each round of bots that lie prone and have been ordered to deploy their bipod."""
    climbs, stance = _gunner_level0() if level == "level0" else _gunner_level1()
    assert (stance[SETTLES:] >= 0).all(), "a bipod is not down"
    return climbs
