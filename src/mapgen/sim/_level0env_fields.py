"""Weapon, health, stance, lowering, hit-model, motor-phase and metric helpers for `mapgen.sim.level0env`."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import replace
from typing import (
    Any,
    Final,
    NamedTuple,
)

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import (
    bipod,
    breakage,
    bullet_damage,
    bullet_pierce,
    drowning,
    gunaim,
    hullfield,
    jaxguns,
    jumping,
    kit_values,
    leaning,
    level0draw,
    level0guns,
    level0loadout,
    level0order,
    level0recoil,
    level0weapons,
    roundfield,
    settings,
    target_styles,
    wallslide,
    water,
    weapon_stats,
    weightmotion,
)
from mapgen.sim._level0env_observe import (
    _gun_table,
    _known_agents,
    _melee_of,
    _past_boards,
    _recoil_table_of,
    _with_swing,
    eye_height,
    is_prone,
    leaned_points,
    on_ground,
    resolved_order,
    sight_clear,
)
from mapgen.sim._level0env_types import (
    BLOCKED_REACH,
    BLOCKED_SLACK,
    EPISODE_AXES,
    LEARNER,
    NEEDLESS_RELOAD_SHARE,
    REACHED,
    SWITCH_STREAM,
    TARGET,
    Level0Config,
    Level0State,
    StepInfo,
    _l0_attr,
    episode_leaves,
    logger,
)
from mapgen.sim.doors import walk_through
from mapgen.sim.guns import (
    Gun,
    tick_count,
)
from mapgen.sim.jaxmotor import (
    NEVER,
    NO_PRIMITIVE,
    STANCES,
    STAND_EYE_HEIGHT,
    IntentArrays,
    MotorState,
    body_stance,
    body_yaw,
    hit_model,
    idle_intents,
    land_rounds,
    motor_step,
    slide_met,
    stamina_spent,
    standing_on_ladder,
    still_slides,
    teacher_view_change,
    view_owned,
    with_jump,
    with_stamina,
)
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.round_order import rounds_that_count
from mapgen.sim.somerows import for_some


def weapon_tables(config: Level0Config) -> dict[str, Any]:
    """What a reset reads of the one weapon all its episodes play: its gun table, a fresh gun, its recoil table and
    its hit model. Empty where the episodes draw their weapons. A compiled reset takes them as an argument, not as
    constants, so the resets of two weapons with tables of the same sizes are the same program text, and the disk cache
    compiles it once."""
    held: dict[str, Any] = {}
    if config.guns != "off" and not config.draws_weapon and not config.mixes_launcher:
        played = level0guns.learner_gun(config.weapon, config.gun, config.launcher)
        tables, gun = level0guns.initial(played, config.batch)
        if config.launcher is not None:
            gun = level0guns.with_launcher(gun, config.launcher, level0guns.learner_gun(config.weapon, config.gun))
        held.update(gun=gun, gun_table=tables, recoil_table=_recoil_table(config, played))
    if config.target_health and not (config.draws_weapon or config.plays_melee or config.episode_loadout):
        model = hit_model(config.weapon, aim_group=config.aim_group, armour=config.target_armour)
        held["hit_model"] = _with_pellets(model, [config.weapon])._replace(pierce=_pierce_rows([config.weapon]))
    return held


def _gun_fields(
    config: Level0Config,
    key: jax.Array,
    drawn: Any = None,
    *,
    weapon: dict[str, Any] | None = None,
    second: tuple[Any, Any] | None = None,
    launcher_key: jax.Array | None = None,
) -> dict[str, Any]:
    """The gun's fields of a new batch: none with `guns` off. With `drawn` (the learner's and the target's
    weapon draws), each episode gets its own drawn, perturbed gun and recoil tables, with a row for
    the `second` gun of `_second_draw` too. `weapon` and `launcher_key` as in `_draw`."""
    if config.guns == "off":
        # A bot with the launcher inputs reads zeros where the stage has no gun.
        return {"launcher_zero": jnp.zeros(config.batch, jnp.bool_)} if config.launcher_mix else {}
    if drawn is not None and config.mixes_launcher:
        return _drawn_mixed_gun_fields(config, key, drawn, second, launcher_key)
    if drawn is not None:
        return _drawn_gun_fields(config, key, drawn, second)
    if config.mixes_launcher:
        return _mixed_gun_fields(config, key, launcher_key)
    held = weapon_tables(config) if weapon is None else weapon
    tables, gun = held["gun_table"], held["gun"]
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, key)
    return {
        "gun": gun,
        "gun_table": tables,
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": held["recoil_table"],
    }


def _mixed_gun_fields(config: Level0Config, key: jax.Array, launcher_key: jax.Array | None = None) -> dict[str, Any]:
    """The gun fields of a batch with a launcher mix: each episode's own gun and recoil tables (the rifle's, or one
    of the launcher rows'), its gun state and its weapon index, with the shared fields holding the rifle's.
    `launcher_key` as in `_draw`."""
    rifle = level0guns.learner_gun(config.weapon, config.gun)
    k_pick, k_start = jax.random.split(key)
    k_pick = k_pick if launcher_key is None else launcher_key
    tables, gun, pick, arming = level0guns.mixed(
        rifle, config.launcher_mix, config.launcher_share, k_pick, config.batch
    )
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, k_start, full=tables.magazine)
    base = _recoil_table(config, rifle)
    rows = [base, *(level0guns.launcher_recoil(base, row) for row in config.launcher_mix)]
    stacked = jax.tree.map(lambda *leaves: jnp.stack([jnp.asarray(x, jnp.float32) for x in leaves]), *rows)
    recoil = jax.tree.map(lambda a: a[pick], stacked)
    first = jax.tree.map(lambda a: a[0], stacked)
    return {
        "gun": gun,
        "gun_table": jax.tree.map(lambda a: a[0], tables),
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": first,
        "drawn_gun_table": tables,
        "drawn_recoil_table": recoil,
        "launcher_kind": pick,
        "launcher_arming": arming,
    }


def _second_draw(config: Level0Config, key: jax.Array) -> tuple[Any, Any] | None:
    """Which episodes carry a second gun, and its catalogue row; None without `switch_share`."""
    if not config.switch_share:
        return None
    return level0weapons.draw_second(jax.random.fold_in(key, SWITCH_STREAM), config.batch, config.switch_share)


def _drawn_gun_fields(config: Level0Config, key: jax.Array, drawn: Any, second: Any = None) -> dict[str, Any]:
    (index, factors), _ = drawn
    tables = jax.vmap(level0weapons.episode_guns)(index, factors)
    gun = jax.vmap(level0weapons.gun_start)(tables)
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, key, full=tables.magazine)
    # The shared fields keep the first pool weapon's rows so the batch has the shapes of a gun stage; every reader
    # takes the drawn tables.
    first = jax.tree.map(lambda a: a[0], tables)
    recoil_of = jax.vmap(functools.partial(level0weapons.episode_recoil, gun_aim=_gun_aim_in_play(config)))
    recoil = recoil_of(index, factors)
    first_recoil = jax.tree.map(lambda a: a[0], recoil)
    if second is not None:
        # The second gun takes the factors of the episode too.
        carried, row = second
        spare = jax.vmap(level0weapons.episode_guns)(row, factors)
        tables, gun = jax.vmap(level0weapons.with_second)(tables, spare, gun, carried)
        other = recoil_of(row, factors)
        recoil = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=1), recoil, other)
    return {
        "gun": gun,
        "gun_table": first,
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": first_recoil,
        "drawn_gun_table": tables,
        "drawn_recoil_table": recoil,
        "weapon_factors": factors,
    }


def _pad_slots(table: Any, slots: int) -> Any:
    """`table` (a `GunTables`) with `start_mags` padded with empty magazine slots up to `slots`."""
    mags = table.start_mags
    return table._replace(start_mags=jnp.pad(mags, [(0, 0)] * (mags.ndim - 1) + [(0, slots - mags.shape[-1])]))


def _per_episode(mask: Any, launcher: Any, rifle: Any) -> Any:
    """`launcher` where an episode plays a launcher (`mask`, one per episode), else `rifle`, leaf by leaf."""

    def pick(a: Any, b: Any) -> Any:
        a = jnp.asarray(a)
        return jnp.where(mask.reshape((-1,) + (1,) * (a.ndim - 1)), a, jnp.asarray(b, a.dtype))

    return jax.tree.map(pick, launcher, rifle)


def _drawn_mixed_gun_fields(
    config: Level0Config, key: jax.Array, drawn: Any, second: Any = None, launcher_key: jax.Array | None = None
) -> dict[str, Any]:
    """The gun fields of a batch with a launcher mix and a weapon draw: an episode that plays a launcher has the
    launcher's tables and gun state (`_mixed_gun_fields`), and every other episode its drawn weapon's
    (`_drawn_gun_fields`). A bot with a launcher carries no `second` gun."""
    launchers = _mixed_gun_fields(config, key, launcher_key)
    mask = launchers["launcher_kind"] > 0
    rifle = _drawn_gun_fields(config, key, drawn, None if second is None else (second[0] & ~mask, second[1]))
    if second is not None:
        # The place of the second gun stays empty; its rows only give the tables their shape.
        none = jnp.zeros(config.batch, jnp.bool_)
        own, kicks = launchers["drawn_gun_table"], launchers["drawn_recoil_table"]
        both, held = jax.vmap(level0weapons.with_second)(own, own, launchers["gun"], none)
        launchers = {
            **launchers,
            "gun": held,
            "drawn_gun_table": both,
            "drawn_recoil_table": jax.tree.map(lambda a: jnp.stack([a, a], axis=1), kicks),
        }
    slots = max(rifle["drawn_gun_table"].start_mags.shape[-1], launchers["drawn_gun_table"].start_mags.shape[-1])
    tables = _per_episode(
        mask, _pad_slots(launchers["drawn_gun_table"], slots), _pad_slots(rifle["drawn_gun_table"], slots)
    )
    drawn_gun = {
        k: v.astype(launchers["gun"][k].dtype) if k in launchers["gun"] else v for k, v in rifle["gun"].items()
    }
    padded = dict(launchers["gun"])
    for guns in (drawn_gun, padded):
        for name in ("mags", "list_mags"):
            if name in guns:
                room = slots - guns[name].shape[-1]
                guns[name] = jnp.pad(guns[name], [(0, 0)] * (guns[name].ndim - 1) + [(0, room)])
    gun = {k: _per_episode(mask, padded[k], drawn_gun[k]) if k in drawn_gun else padded[k] for k in padded}
    recoil = _per_episode(mask, launchers["drawn_recoil_table"], rifle["drawn_recoil_table"])
    return {
        **rifle,
        "gun": gun,
        # One row, with a second gun too: a stage with switch orders shares a batch with stages without them.
        "gun_table": jax.tree.map(lambda a: a[0, :1], tables),
        "recoil_table": jax.tree.map(lambda a: a[0] if second is None else a[0, 0], recoil),
        "drawn_gun_table": tables,
        "drawn_recoil_table": recoil,
        # A launcher's round has no weapon perturbation: its damage factor is 1.
        "weapon_factors": jnp.where(mask[:, None], 1.0, rifle["weapon_factors"]),
        "launcher_kind": launchers["launcher_kind"],
        "launcher_arming": launchers["launcher_arming"],
    }


def _carried_weights(config: Level0Config, batch: int, drawn: Any = None) -> tuple[Sequence[float], Any]:
    """The weights that learners can carry, and which of them each episode's learner has: that of its weapon in `drawn`
    (`_draws`), else of the configured one."""
    if drawn is not None:
        return level0weapons.catalogue_weights(), drawn[0][0]
    # A knife is carried besides the kit: its bot weighs what the default primary's class carries.
    carried = level0guns.DEFAULT_WEAPON if config.plays_melee else config.weapon
    return [kit_values.weapon_kit_weight(kit_values.load(), carried)], jnp.zeros(batch, jnp.int32)


def _weight_fields(config: Level0Config, batch: int, drawn: Any = None) -> dict[str, Any]:
    """The learner's motion curves (`Level0Config.weight_motion`) and weight input (`own_weight`) at its kit's
    weight (`_carried_weights`)."""
    if not (config.weight_motion or config.own_weight):
        return {}
    weights, row = _carried_weights(config, batch, drawn)
    fields: dict[str, Any] = {}
    if config.weight_motion:
        fields["weight_motion"] = jnp.asarray([weightmotion.curves_at(w) for w in weights], jnp.float32)[row]
        fields["walk"] = weightmotion.at_rest(RUN_SPEED, batch)
    if config.own_weight:
        fields["weight_input"] = jnp.asarray([w / weightmotion.MAX_WEIGHT for w in weights], jnp.float32)[row]
    return fields


def _recoil_table(config: Level0Config, played: Gun) -> level0recoil.RecoilTable:
    if played.melee_range is not None:
        # A swing has no kick, punch or spread cone.
        base = level0recoil.table_of(level0guns.DEFAULT_WEAPON)
        zero = jnp.zeros_like(base.vertical)
        return base._replace(
            vertical=zero,
            lateral=jnp.zeros_like(base.lateral),
            aim_punch=jnp.zeros_like(base.aim_punch),
            spread=jnp.float32(0.0),
            aim=gunaim.table_of(config.weapon) if _gun_aim_in_play(config) else None,
        )
    table = level0recoil.table_of(config.weapon, cycle=played.cycle, gun_aim=_gun_aim_in_play(config))
    return table if config.launcher is None else level0guns.launcher_recoil(table, config.launcher)


def _health_fields(
    config: Level0Config,
    key: jax.Array,
    drawn: Any = None,
    launcher_kind: Any = None,
    *,
    weapon: dict[str, Any] | None = None,
    second: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """The target's health fields of a new batch: none with `target_health` off. With `episode_loadout` the model
    holds every ammo and armour an episode may draw, and each episode gets its draw from `key`. With `drawn` (the
    learner's and the target's weapon draws), the model holds every pool weapon and the episode fires its drawn one."""
    if not config.target_health:
        return {}
    fields: dict[str, Any] = {"target_health": jnp.full(config.batch, bullet_damage.FULL_HEALTH, jnp.float32)}
    if drawn is not None:
        return {**fields, **_drawn_health_fields(config, key, drawn, launcher_kind, second)}
    if config.plays_melee:
        # The motor takes a swing's damage from the gun table, not from a bullet hit model.
        return fields
    if not config.episode_loadout:
        return {"hit_model": (weapon_tables(config) if weapon is None else weapon)["hit_model"], **fields}
    ammo, armour = level0loadout.draw(key, config.batch, len(level0loadout.ammo_types()))
    model = hit_model(
        config.weapon,
        aim_group=config.aim_group,
        weapons=level0loadout.ammo_types(),
        armours=level0loadout.ARMOUR_ITEMS,
    )
    model = _with_pellets(model, level0loadout.ammo_types())._replace(pierce=_pierce_rows(level0loadout.ammo_types()))
    return {
        **fields,
        "hit_model": model,
        "loadout_ammo": ammo,
        "loadout_armour": armour,
        "loadout_weapon": jnp.asarray(
            level0loadout.weapon_vectors(config.weapon, config.gun, config.guns, config.plays_bursts)
        )[ammo],
        "armour_read": jnp.full(config.batch, level0loadout.NOT_SEEN, jnp.int32) if config.armour_seen else None,
        "misread_most": jnp.full(config.batch, config.skills.armour_misread, jnp.float32)
        if config.armour_seen
        else None,
    }


def _with_pellets(model: Any, weapons: list[str]) -> Any:
    """`model`, whose rows are `weapons`, with the pellets of each weapon's ammo; unchanged when all fire bullets."""
    doc = weapon_stats.load()
    counts = np.asarray([weapon_stats.pellets_of(doc, weapon_stats.configure(doc, w).ammo) for w in weapons], np.int32)
    if counts.max() == 1:
        return model
    axis = jnp.arange(int(counts.max()), dtype=jnp.int32)
    return model._replace(pellet_counts=jnp.asarray(counts), pellet_axis=axis)


def _target_fire_fields(config: Level0Config, drawn: Any = None) -> dict[str, Any]:
    """The target's gun and hit model of a new batch: none without `target_fires`. The target fires the drawn target
    weapon with `weapon_draw`, else the configured weapon; its rounds aim at the learner's chest."""
    if not config.target_fires:
        return {}
    base = hit_model(config.weapon, armours=level0loadout.ARMOUR_ITEMS if config.own_armour else None)
    if drawn is None:
        tables, gun = level0guns.initial(level0guns.learner_gun(config.weapon, config.gun), config.batch)
        recoil = level0recoil.table_of(config.weapon)
        tables, recoil = jax.tree.map(lambda a: jnp.broadcast_to(a, (config.batch, *jnp.shape(a))), (tables, recoil))
        base = _with_pellets(base, [config.weapon])._replace(pierce=_pierce_rows([config.weapon]))
    else:
        _, (target, target_factors) = drawn
        tables = jax.vmap(level0weapons.episode_guns)(target, target_factors)
        recoil = jax.vmap(level0weapons.episode_recoil)(target, target_factors)
        gun = jax.vmap(level0weapons.gun_start)(tables)
        cat = level0weapons.catalogue()
        base = base._replace(
            distances=jnp.asarray(cat.distances),
            damages=jnp.asarray(cat.damages),
            factors=jnp.asarray(cat.factors),
            max_ranges=jnp.asarray(cat.guns.cutoff),
            pellet_counts=jnp.asarray(cat.pellets),
            pierce=_pierce_rows(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades()),
            pellet_axis=jnp.arange(int(cat.pellets.max()), dtype=jnp.int32),
        )
    return {
        "target_gun": gun,
        "target_recoil_table": recoil,
        "target_gun_table": tables,
        "target_hit_model": base,
        "target_sees": jnp.zeros(config.batch, jnp.bool_),
    }


def _drawn_health_fields(
    config: Level0Config, key: jax.Array, drawn: Any, launcher_kind: Any = None, second: Any = None
) -> dict[str, Any]:
    (index, factors), (target, target_factors) = drawn
    _, armour = level0loadout.draw(key, config.batch, 1)
    base = hit_model(config.weapon, aim_group=config.aim_group, armours=level0loadout.ARMOUR_ITEMS)
    cat = level0weapons.catalogue()
    blasts = [level0guns.blast_damage(row) for row in config.launcher_mix] if config.mixes_launcher else []
    distances, damages, factor_rows, pellets = level0weapons.launcher_hit_rows(
        blasts, jnp.asarray(cat.distances), jnp.asarray(cat.damages), jnp.asarray(cat.factors), jnp.asarray(cat.pellets)
    )
    model = base._replace(
        distances=distances,
        damages=damages,
        factors=factor_rows,
        # A launcher's blast row has no `maxrange`.
        max_ranges=jnp.concatenate([jnp.asarray(cat.guns.cutoff), jnp.full(len(blasts), jnp.inf, jnp.float32)]),
        armour_acts=jnp.arange(len(cat.pellets) + len(blasts)) < len(cat.pellets),
        pellet_counts=pellets,
        pierce=_pierce_rows(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), len(blasts)),
        pellet_axis=jnp.arange(int(cat.pellets.max()), dtype=jnp.int32),
    )
    played = level0loadout.played_columns(config.guns, drawn=True, bursts=config.plays_bursts)
    vectors = jax.vmap(lambda i, f: level0weapons.own_vector(i, f, played, level0loadout.ARMOUR_ITEMS))(index, factors)
    ammo = index.astype(jnp.int32)
    if launcher_kind is not None:
        # A launcher episode fires its own round: the hit model row after the catalogue's, the launcher's own damage
        # (no perturbation) and its own stat vector.
        launched = launcher_kind > 0
        rows = jnp.stack([level0weapons.launcher_vector(b, played) for b in blasts])
        ammo = jnp.where(launched, len(cat.pellets) + launcher_kind - 1, ammo)
        vectors = jnp.where(launched[:, None], rows[jnp.maximum(launcher_kind - 1, 0)], vectors)
    carried: dict[str, Any] = {}
    if second is not None:
        row = second[1].astype(jnp.int32)
        other = jax.vmap(lambda i, f: level0weapons.own_vector(i, f, played, level0loadout.ARMOUR_ITEMS))(row, factors)
        carried = {
            "guns_ammo": jnp.stack([ammo, row], axis=1),
            "guns_vectors": jnp.stack([vectors, other], axis=1),
        }
    return {
        **carried,
        "hit_model": model,
        "loadout_ammo": ammo,
        "loadout_armour": armour,
        "loadout_weapon": vectors,
        "armour_read": jnp.full(config.batch, level0loadout.NOT_SEEN, jnp.int32) if config.armour_seen else None,
        "misread_most": jnp.full(config.batch, config.skills.armour_misread, jnp.float32)
        if config.armour_seen
        else None,
        "target_weapon": target.astype(jnp.int32),
        "target_factors": target_factors,
    }


def _episode_hits(state: Level0State) -> Any:
    """The hit model of one episode: the shared model, with the episode's ammo and armour picked from it, and with a
    drawn weapon its damage factor."""
    model = state.hit_model
    if model is None:
        return None
    if state.loadout_ammo is None:
        if model.pellet_counts is not None:
            model = model._replace(pellet_mask=model.pellet_axis < model.pellet_counts[0])
        return model
    model = model._replace(shooter=state.loadout_ammo, armour=model.armours[state.loadout_armour])
    if model.pellet_counts is not None:
        model = model._replace(pellet_mask=model.pellet_axis < model.pellet_counts[state.loadout_ammo])
    if state.weapon_factors is None:
        return model
    return model._replace(damage_factor=state.weapon_factors[level0draw.FACTOR_NAMES.index("damage")])


def _taught(intent: IntentArrays, primitives: jax.Array, slides: jax.Array) -> IntentArrays:
    """The intent with what the stage does not teach taken out: no nav-area move, and no primitive or slide
    unless allowed."""
    return intent._replace(
        slide=intent.slide & slides,
        slide_off=jnp.broadcast_to(~slides, jnp.shape(intent.slide)),
        primitive=jnp.where(primitives, intent.primitive, jnp.int32(NO_PRIMITIVE)),
        move_to=jnp.int32(-1),
        primitive_side=jnp.where(primitives, intent.primitive_side, jnp.int32(1)),
        primitive_point=jnp.where(primitives, intent.primitive_point, jnp.zeros(3, jnp.float32)),
    )


def _with_gun_and_bar(motors: MotorState, config: Level0Config, drawn: Any) -> MotorState:
    """The motor states of every episode's two bots with a view kick when a gun is played, and with the stamina bar of
    the learner's weight (`_carried_weights`) when bots move by it."""
    if config.guns != "off":
        motors = motors._replace(punch=jnp.zeros((*motors.yaw.shape, 2), jnp.float32))
    if not config.weight_motion:
        return motors
    weights, row = _carried_weights(config, motors.yaw.shape[0], drawn)
    return with_stamina(motors, jnp.asarray(weights, jnp.float32)[row][:, None])


def _with_lean(motors: MotorState, lean: bool) -> MotorState:
    """The bots' motor states with an upright lean state when the lean switch is on, else unchanged."""
    if not lean:
        return motors
    upright = jnp.zeros(motors.yaw.shape, jnp.float32)
    return motors._replace(lean=upright, lean_offsets=jnp.zeros((*motors.yaw.shape, 3), jnp.float32))


# The half width of the box the game sweeps from the eye along the view, units.
WEAPON_HALF_WIDTH: Final = 2.0


def _with_weapon_lowering(motors: MotorState, lowering: bool) -> MotorState:
    """The bots' motor states with a ready weapon when the weapon-lowering switch is on, else unchanged."""
    if not lowering:
        return motors
    return motors._replace(
        weapon_ready_at=jnp.zeros(motors.yaw.shape, jnp.float32),
        wall_blocked=jnp.zeros(motors.yaw.shape, jnp.bool_),
        wall_check_at=jnp.zeros(motors.yaw.shape, jnp.float32),
    )


def _bipod_in_play(config: Level0Config) -> bool:
    """Whether the learner can be ordered to deploy a bipod: it has orders, a gun and a weapon with one (or it can
    draw one)."""
    weapons = level0weapons.pool().weapons if config.draws_weapon else (config.weapon,)
    return config.orders and config.guns != "off" and any(level0recoil.has_bipod(w) for w in weapons)


def _with_bipod(motors: MotorState, bipod_in_play: bool) -> MotorState:
    """The bots' motor states with a folded bipod when one is in play, else unchanged."""
    if not bipod_in_play:
        return motors
    return motors._replace(
        bipod_stance=jnp.full(motors.yaw.shape, -1, jnp.int32),
        bipod_ready_at=jnp.zeros(motors.yaw.shape, jnp.float32),
        bipod_yaw=jnp.zeros(motors.yaw.shape, jnp.float32),
        bipod_eye=jnp.full(motors.yaw.shape, STAND_EYE_HEIGHT, jnp.float32),
    )


def _sights_in_play(config: Level0Config) -> bool:
    """Whether the learner can be ordered to raise its sights: the switch, orders and a gun."""
    return config.sights and config.orders and config.guns != "off"


def _with_sights(motors: MotorState, sights_in_play: bool) -> MotorState:
    """The bots' motor states with their sights down when any are in play, else unchanged."""
    return motors._replace(sights=jnp.zeros(motors.yaw.shape, jnp.float32)) if sights_in_play else motors


def _gun_aim_in_play(config: Level0Config) -> bool:
    """Whether the learner's gun points beside its view: the switch, orders and a gun."""
    return config.gun_aim and config.orders and config.guns != "off"


def _beside_view(motor: MotorState) -> dict[str, Any]:
    """What `gunaim.kicked` and `gunaim.rounds` read of the bot: its sights and its bipod."""
    return {
        "sights": 0.0 if motor.sights is None else motor.sights,
        "deployed": False if motor.bipod_stance is None else motor.bipod_stance >= 0,
    }


def _sights_ready(state: Level0State) -> Any:
    """Whether the learner's weapon can have its sights up: it has some, and is not reloaded, racked or changed."""
    ready = _recoil_table_of(state).has_sights.astype(jnp.bool_)
    if state.gun is None:
        return ready
    if "out" in state.gun:
        ready = ready & ~level0guns.observe_launcher(state.gun)[1]
    return ready & ~level0guns.observe(_gun_table(state), state.gun)[1] & ~level0guns.racks(state.gun)


def _bipod_surface(state: Level0State, motor: MotorState, prone: Any) -> dict[str, Any]:
    """What the motor needs of the learner's bipod: whether it can deploy where the learner stands and the eye height
    then (`mapgen.sim.bipod.deploy`), and the seconds it takes."""
    grid = (state.sight_solid, state.sight_origin, state.map_id)
    can, eye = bipod.deploy(grid, motor.position, motor.yaw, False if prone is None else prone)
    table = _recoil_table_of(state)
    surface = state.has_hull & table.has_bipod.astype(jnp.bool_) & can
    return {"bipod_surface": surface, "bipod_eye": eye, "bipod_seconds": table.bipod_seconds}


def _body_fits(state: Level0State, motor: MotorState) -> Any:
    """The stances the bot's body fits in where it is (`hullfield.body_fits`): all of them on a map with no hull field.
    None for a bot with no stance state, whose stance is not checked."""
    if motor.stance is None:
        return None
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    fits: Any = hullfield.body_fits(grid, motor.position)
    if state.breaking is not None:
        gone = breakage.broken(state.breaking, state.map_id, state.breaking_taken)
        field = (state.hull_heights, state.hull_origin)
        fits = breakage.stances(state.breaking, state.map_id, gone, field, motor.position, fits)
    return ~state.has_hull | fits


def _lean_room(state: Level0State, motor: MotorState, intent: IntentArrays) -> dict[str, Any]:
    """The `lean_blocked` argument of `motor_step`: whether a wall beside the bot leaves no room for the lean that
    `intent` asks for. Empty without leaning."""
    if motor.lean is None or intent.lean is None:
        return {}
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    blocked = leaning.blocked(grid, motor, eye_height(motor), intent.lean, intent.crouch)
    return {"lean_blocked": state.has_hull & blocked}


def _wall_ahead(state: Level0State, motor: MotorState) -> jax.Array:
    """Whether a wall of the sight field is within the weapon's reach of the bot's eye along its view."""
    yaw, pitch = jnp.radians(motor.yaw), jnp.radians(motor.pitch)
    direction = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
    eye = motor.position + jnp.array([0.0, 0.0, 1.0]) * eye_height(motor)
    # The upgrades of the held gun reach further ahead: a silencer by 8 or 12 units.
    longer = 0.0 if state.gun is None else _gun_table(state).length[state.gun["kit"][0]]
    end = eye + direction * (state.wall_reach + longer + WEAPON_HALF_WIDTH)
    clear = sight_clear((state.sight_solid, state.sight_origin, state.map_id), eye, end)
    result: jax.Array = state.has_hull & ~clear & ~_past_boards(state, eye, end)
    return result


def _with_jump(motors: MotorState, jumps: bool) -> MotorState:
    return with_jump(motors) if jumps else motors


def _with_crouch(motors: MotorState, crouch: bool) -> MotorState:
    """The bots' motor states with a standing eye state when the crouch switch is on, else unchanged."""
    if not crouch:
        return motors
    # The stance state gives an order of prone its change time (`jaxmotor.PRONE_DOWN_SECONDS`).
    return motors._replace(
        eye=jnp.full(motors.yaw.shape, EYE_HEIGHT, jnp.float32),
        stance=jnp.zeros(motors.yaw.shape, jnp.int32),
        stance_until=jnp.full(motors.yaw.shape, NEVER, jnp.float32),
        stance_from=jnp.zeros(motors.yaw.shape, jnp.int32),
        prone_ready_at=jnp.full(motors.yaw.shape, NEVER, jnp.float32),
        crawl_time=jnp.zeros(motors.yaw.shape, jnp.float32),
        prone_yaw=motors.yaw,
    )


def _with_switch_history(past: IntentArrays, config: Level0Config) -> IntentArrays:
    """The intent history with a switch column (launcher out) when the stage plays a launcher, a jump column with
    the jump on and a breath column with guns that point beside the view, else without."""
    if _gun_aim_in_play(config):
        past = past._replace(breath=jnp.zeros(past.fire.shape, jnp.bool_))
    if config.jumping:
        past = past._replace(jump=jnp.zeros(past.fire.shape, jnp.bool_))
    return past if not config.has_launcher_inputs else past._replace(switch=jnp.ones(past.fire.shape, jnp.bool_))


def _can_fire(state: Level0State) -> jax.Array:
    """Whether each bot (learner, target) has its eyes out of the water where it stands: under it nobody fires. Read
    from the places and not from `under_water`, which is still 0 on the first step of an episode."""
    if state.under_water is None:
        return jnp.ones(2, jnp.bool_)
    heads = jax.vmap(_eyes_of)(state.motors, state.motors.position)
    return ~drowning.submerged(jnp, state.water[state.map_id], heads)


def _target_fires(state: Level0State) -> jax.Array:
    """Whether the target holds its trigger in this step: it sees the learner, and its eyes are out of the water."""
    return state.target_sees & state.has_target & _can_fire(state)[TARGET]


def _applied(state: Level0State, action: IntentArrays, key: jax.Array) -> tuple[IntentArrays, IntentArrays, Any]:
    """The new intent history, the intent applied this step (held back by the decision noise) and its lag.

    An intent with no view change asks for the motor's own aim: the history keeps its last view changes, and the
    applied intent carries none. With the lean switch off the history holds no lean and a lean intent is dropped;
    with it on, an intent with no lean asks for none."""
    if state.history.lean is None:
        action = action._replace(lean=None)
    elif action.lean is None:
        action = action._replace(lean=jnp.zeros(state.history.lean.shape[1:], jnp.int32))
    # The fire mode is the order's, applied after the history (`level0order.gait_fields`), never the policy's.
    action = action._replace(fire_mode=None)
    if state.history.switch is None:
        action = action._replace(switch=None)
    elif action.switch is None:
        action = action._replace(switch=jnp.ones(state.history.switch.shape[1:], jnp.bool_))
    if state.history.breath is None:
        action = action._replace(breath=None)
    elif action.breath is None:
        action = action._replace(breath=jnp.zeros(state.history.breath.shape[1:], jnp.bool_))
    if state.history.jump is None:
        action = action._replace(jump=None)
    elif action.jump is None:
        action = action._replace(jump=jnp.zeros(state.history.jump.shape[1:], jnp.bool_))
    if state.history.use is None:
        action = action._replace(use=None)
    elif action.use is None:
        action = action._replace(use=jnp.zeros(state.history.use.shape[1:], jnp.bool_))
    scripted = action.view_change is None
    if scripted:
        action = action._replace(view_change=state.history.view_change[0])
    history = jax.tree.map(lambda past, new: jnp.roll(past, 1, axis=0).at[0].set(new), state.history, action)
    size = state.history.fire.shape[0]
    most = jnp.minimum(jnp.floor(state.decision_noise / state.dt + 1e-6).astype(jnp.int32), size - 1)
    drawn = jax.random.randint(key, (), 0, most + 1)
    lag = jnp.minimum(drawn, state.lag + 1)
    applied = _taught(jax.tree.map(lambda past: past[lag], history), state.primitives, state.slides)
    applied = applied._replace(fire=applied.fire & _can_fire(state)[LEARNER])
    if applied.jump is not None:
        # Without a hull field there is no height, so nothing to jump over.
        applied = applied._replace(jump=applied.jump & state.has_hull)
    return history, applied._replace(view_change=None) if scripted else applied, lag


def _held_back(learner: MotorState, applied: IntentArrays, lag: Any, dt: Any) -> MotorState:
    """The learner as its motor aims this step. The motor's own aim (no view change) is held back by the
    decision noise as a view change is: it turns toward the target as of the decision the noise picked, `lag`
    steps ago, so its tracking lag grows by that delay."""
    if applied.view_change is not None:
        return learner
    return learner._replace(tracking_lag=learner.tracking_lag + lag * dt)


def _teacher_one(state: Level0State, action: IntentArrays) -> jax.Array:
    _, k_lag, k_learner, _ = jax.random.split(state.key, 4)
    _, applied, _ = _applied(state, action._replace(view_change=None), k_lag)
    # The label is the turn decided now, from the current view: `step` holds the played view change back by
    # the decision noise, so holding it back here as well would delay the teacher's aim twice.
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    agents, present = _known_agents(state)
    nowhere = jnp.zeros(3, jnp.float32)
    return teacher_view_change(
        learner, applied, state.time, state.dt, agents, present, nowhere, jnp.bool_(False), k_learner
    )


@jax.jit
def teacher_view(state: Level0State, action: IntentArrays) -> jax.Array:
    """The view change (batch x 2, degrees) of the scripted aim of `action` this step, for every episode: the
    behaviour-cloning teacher of the learned aim (`mapgen.sim.jaxmotor.teacher_view_change`). The decision noise
    holds the intent's choices back as `step` does; the turn is the one decided now, since `step` holds the played
    view change back."""
    result: jax.Array = jax.vmap(_teacher_one, in_axes=(EPISODE_AXES, 0))(state, action)
    return result


def _over(state: Level0State) -> jax.Array:
    """Whether the episode (or each episode of a batch) has ended on its goal reward."""
    result: jax.Array = state.reached & state.ends_at_goal
    if state.fall_lost is not None:
        result = result | _dead(state.fall_lost)
    return result


def _dead(fall_lost: jax.Array) -> jax.Array:
    """Whether the learner's falls have taken all its health."""
    return fall_lost[..., 0] >= hullfield.FALL_FULL_HEALTH


def waypoint_reached(
    state: Level0State, position: jax.Array, wanted: jax.Array, waypoint: jax.Array, near: float = REACHED
) -> jax.Array:
    """Whether a bot the mover put at `position` (the motor wanted `wanted`) has reached `waypoint`: within
    `near` along the ground, or within `BLOCKED_REACH` when its hull was stopped by the mesh."""
    distance = jnp.linalg.norm((position - waypoint)[:2])
    blocked = state.has_hull & (jnp.linalg.norm((wanted - position)[:2]) > BLOCKED_SLACK)
    result: jax.Array = (distance <= near) | (blocked & (distance <= BLOCKED_REACH))
    return result


class _Motion(NamedTuple):
    """An episode's step up to the mover: the motor's moves of both bots, before the hull or the nav ground
    stops them."""

    key: Any
    history: Any
    applied: IntentArrays
    lag: Any
    before: Any  # the learner's motor state before the step
    learner: Any  # the learner's motor state after the motor, at the position it wants
    target: Any  # the same for the target
    crouch: Any  # whether the target crouches
    style: Any  # the target's movement style
    walk: Any  # the learner's walk after the motor (None without `weight_motion`)
    view: Any  # 2: the yaw of the learner and of the target, NaN for one that does not own its view


def _target_hits(state: Level0State, learner_stance: Any, learner_yaw: Any) -> Any:
    """The hit model of the target's rounds against the learner: the shared model, with the drawn target weapon's row
    damage factor and pellets when the episode drew one, and the learner's stance and body, which faces where it
    looks."""
    model = state.target_hit_model
    if state.target_weapon is not None:
        model = model._replace(
            shooter=state.target_weapon,
            damage_factor=state.target_factors[level0draw.FACTOR_NAMES.index("damage")],
        )
    if state.own_armour_class is not None and model.armours is not None:
        model = model._replace(armour=model.armours[state.own_armour_class])
    if model.pellet_counts is not None:
        row = 0 if state.target_weapon is None else state.target_weapon
        model = model._replace(pellet_mask=model.pellet_axis < model.pellet_counts[row])
    return model._replace(stance=learner_stance, facing=learner_yaw)


def _pellet_slots(model: Any) -> int:
    """The most pellets that a round of hit model `model` fires (1 without pellets or without a model)."""
    return 1 if model is None or model.pellet_axis is None else len(model.pellet_axis)


def _landed(shooter: MotorState, shots: Any) -> tuple[Any, Any]:
    """Which of the rounds that the gun of `shooter` may fire in the step are on target (R, False from the `shots`
    fired on), and the health that each takes. A motor that played one round (a melee swing) has no axis of rounds."""
    fired = jnp.atleast_1d(shooter.fired)
    on_target = fired & (jnp.arange(len(fired)) < shots)
    if shooter.landing is None:
        return on_target, jnp.zeros(len(fired), jnp.float32)
    return on_target, jnp.where(on_target, jnp.atleast_2d(shooter.landing)[:, 1], 0.0)


# The stat row of a round that no wall lets through: it has the power to reach its target and nothing more.
_NO_PIERCE: Final = {"penetrationpower/0": 1e-3}


@functools.cache
def _wall_costs() -> Any:
    """The costs of `bullet_pierce.wall_costs` on a shut line and on an open one (`roundfield.costs`), read once."""
    return tuple(c.astype(np.float32) for c in roundfield.costs(bullet_pierce.wall_costs()))


def _pierce_rows(weapons: Sequence[str], upgrades: Sequence[Sequence[str]] | None = None, blasts: int = 0) -> Any:
    """`HitModel.pierce` of a model whose rows are `weapons`, each with its `upgrades`, and then `blasts` launchers,
    whose round explodes at the first wall."""
    doc = weapon_stats.load()
    fits = [()] * len(weapons) if upgrades is None else upgrades
    ammos = [doc["ammo"][weapon_stats.configure(doc, w, u).ammo] for w, u in zip(weapons, fits, strict=True)]
    table = bullet_pierce.ammo_pierce_table([*ammos, *[_NO_PIERCE] * blasts])
    return tuple(jnp.asarray(a, jnp.float32) for a in (table.power_x, table.power_y, table.scale_x, table.scale_y))


def _sees_along(start: Any, end: Any, map_id: Any, origin: Any, solid: Any) -> jax.Array:
    """Whether the sight field of the map is open from `start` to `end`: such a line meets no wall."""
    return sight_clear((solid, origin, map_id), start, end)


def _walls_along(start: Any, end: Any, where: tuple[Any, Any], shut: Any, field: tuple[Any, Any]) -> jax.Array:
    """The power that the solids from `start` to `end` take from a round (`bullet_pierce.line_use`). `where` is the map
    and its corner."""
    heights, materials = field
    map_id, origin = where
    grid = (heights, None, origin, map_id)
    return bullet_pierce.line_use(grid, start, end, materials=materials, costs=_wall_costs(), shut=shut)


# Few shooters fire in a step, and few of those at a target behind a wall or on a map with glass that no round breaks.
# Only these read the fields.
_OPEN_LINE: Final = for_some(_sees_along, True)


_WALL_USE: Final = for_some(_walls_along, 0.0)


def _through(state: Level0State, model: Any) -> dict[str, Any]:
    """The `through` argument of `motor_step` for a shooter whose hit model is `model` (None without one): the walls
    on the way of its rounds. On a line that is open in the sight field only glass takes some: what no round breaks,
    and a whole pane, which all the rounds of the step that breaks it pay for.
    Empty where no map has a field."""
    if state.round_materials is None:
        return {}
    field = (state.round_heights, state.round_materials)
    row = 0 if model is None or model.shooter is None else model.shooter

    def passed(shooter: MotorState, end: Any, fires: Any) -> jax.Array:
        start = leaned_points(shooter)[0] + jnp.array([0.0, 0.0, 1.0]) * eye_height(shooter)
        line = (start, end, state.map_id)
        fires = fires & state.has_target & state.has_hull
        shut = ~_OPEN_LINE(fires, (*line, state.sight_origin), state.sight_solid)
        shut &= ~_past_boards(state, start, end, fires)
        clear = fires & (False if state.round_clear is None else state.round_clear)
        used = _WALL_USE(shut | clear, (start, end, (state.map_id, state.round_origin), shut), field)
        if state.breaking is not None:
            panes = breakage.pane_use(state.breaking, state.map_id, state.breaking_taken, start, end, _wall_costs()[0])
            used = used + jnp.where(fires, panes, 0.0)
        if model is None or model.pierce is None:
            factor = (used <= 0.0).astype(jnp.float32)
        else:
            curves = tuple(curve[row] for curve in model.pierce)
            factor = bullet_pierce.factor_after(used, jnp.linalg.norm(end - start), curves)
        return jnp.where(state.has_hull, factor, 1.0)

    return {"through": passed}


def _met(state: Level0State, motion: _Motion, learner: MotorState, target: MotorState) -> tuple[MotorState, MotorState]:
    """`learner` and `target` with the rounds of the step landed. All players move first, and then each round meets the
    other bot where the step has put it, in the stance and with the body it has there. The shooters turned their views
    before that, towards the place that they knew."""
    model = _l0_attr("_episode_hits", _episode_hits)(state)
    if model is not None:
        model = model._replace(facing=body_yaw(target))
    land_fn = _l0_attr("land_rounds", land_rounds)
    met, landing = land_fn(learner, learner.landing, target.position, model, _melee_of(state), **_through(state, model))
    learner = learner._replace(fired=learner.fired & met, landing=landing)
    theirs = None
    if state.target_gun is not None:
        theirs = _target_hits(state, body_stance(learner, motion.applied.crouch), body_yaw(learner))
    met, landing = land_fn(target, target.landing, learner.position, theirs, **_through(state, theirs))
    return learner, target._replace(fired=target.fired & met, landing=landing)


class _TargetRounds(NamedTuple):
    """What the target's gun does in a step: its state after it, the rounds it fires, and for each round that may leave
    (R) the health it takes from the learner, the pitch it sets the learner's view punch to (NaN: none) and the hit
    group it hits (under 0: none). A shell punches as one bullet with the damage of all its pellets."""

    gun: Any
    shots: Any
    takes: Any
    punches: Any
    groups: Any


def _round_ticks(gun: dict[str, Any], table: Any, now: Any, rounds: int) -> jax.Array:
    """The server tick at which each of the first `rounds` rounds of a step leaves `gun` (its state after the step),
    counted from the start of the episode."""
    times = now + gun["shot_at"][0] + jnp.arange(rounds) * table.cycle[gun["kit"][0]]
    result: jax.Array = tick_count(times).astype(jnp.int32)
    return result


def _in_order(state: Level0State, takes: Any, shots: Any, gun: dict[str, Any], against: _TargetRounds) -> Any:
    """Which of the learner's and of the target's rounds of a step leave their guns (R each): a round whose shooter an
    earlier one killed does not. `takes` (R) is the health each of the learner's rounds takes from the target."""
    mine, theirs = len(takes), len(against.takes)
    left = jnp.maximum(hullfield.FALL_FULL_HEALTH - state.fall_lost[LEARNER], 0.0)
    leaves = rounds_that_count(
        fired=jnp.concatenate([jnp.arange(mine) < shots, jnp.arange(theirs) < against.shots]),
        tick=jnp.concatenate(
            [
                _round_ticks(gun, _gun_table(state), state.time, mine),
                _round_ticks(against.gun, state.target_gun_table, state.time, theirs),
            ]
        ),
        shooter=jnp.asarray([LEARNER] * mine + [TARGET] * theirs),
        takes=jnp.concatenate(
            [jnp.stack([jnp.zeros(mine), takes], axis=1), jnp.stack([against.takes, jnp.zeros(theirs)], axis=1)]
        ),
        health=jnp.stack([left, jnp.float32(jnp.inf) if state.target_health is None else state.target_health]),
        key=jax.random.fold_in(state.key, 13),
    )
    return leaves[:mine], leaves[mine:]


def _kick_key(key: Any) -> Any:
    """The key of the kicks of a step whose motor phase leaves `key`: the motor needs them before the gun has fired."""
    return jax.random.fold_in(jax.random.split(key)[1], 7)


def _under_order(state: Level0State, applied: IntentArrays) -> IntentArrays:
    """The intents with what the resolved order decides, as under level 1: the speed, the stance and the fire mode,
    which the motor applies, and whether a use press counts."""
    order = resolved_order(state)[0]
    return level0order.with_use(
        applied._replace(**level0order.gait_fields(order)), order, state.motors.position[LEARNER]
    )


def _sights_fields(state: Level0State) -> dict[str, Any]:
    """The motor's arguments for the learner's sights: how long they take, and whether its hands can raise them."""
    if state.motors.sights is None:
        return {}
    return {"sights_seconds": _recoil_table_of(state).sights_seconds, "sights_ready": _sights_ready(state)}


def _bipod_order(state: Level0State, before: MotorState, applied: IntentArrays) -> tuple[IntentArrays, dict[str, Any]]:
    """The intents that the bipod of the learner's weapon allows, and what `motor_step` needs to play it."""
    if applied.bipod is not None:
        # Only a weapon with a bipod takes the order: going prone deploys with no test of the surface.
        applied = applied._replace(bipod=applied.bipod & _recoil_table_of(state).has_bipod.astype(jnp.bool_))
    fields = _bipod_surface(state, before, applied.prone)
    return level0order.held_by_bipod(applied, before.bipod_stance, fields["bipod_surface"]), fields


def _slows(state: Level0State, bot: int) -> dict[str, Any]:
    """What lowers the top speed of `bot` in this step, as inputs of `motor_step`: its reload and its hit factor. A bot
    in a fall is not `grounded`; one on a ladder is."""
    gun, table = (state.gun, _gun_table) if bot == LEARNER else (state.target_gun, lambda s: s.target_gun_table)
    return {
        "reloading": False if gun is None else level0guns.observe(table(state), gun)[1],
        "slowed": None if state.slowed is None else state.slowed[bot],
        "grounded": True if state.fall_speed is None else state.fall_speed[bot] == 0.0,
    }


def _motor_phase(state: Level0State, action: IntentArrays) -> _Motion:  # noqa: PLR0915 - the parts of one step
    key, k_lag, k_learner, k_target = jax.random.split(state.key, 4)
    history, applied, lag = _applied(state, action, k_lag)
    if state.order is not None:
        applied = _under_order(state, applied)
    if state.climb_link is not None:
        applied = standing_on_ladder(applied, state.climb_link[LEARNER] >= 0)
    now = state.time
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    before = learner
    target = jax.tree.map(lambda a: a[TARGET], state.motors)
    moves = jnp.any(state.target_route != state.target_route[0])
    style = target_styles.style_at(state.target_styles, now, moves)
    point, going, crouch, speed = target_styles.target_command(
        style,
        state.style_timing[target_styles.segment(now)],
        now,
        target.position,
        state.target_route[state.target_next],
        state.target_route[jnp.maximum(state.target_next - 1, 0)],
    )
    target_intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=going, move_point=point, crouch=crouch, speed=speed
    )
    agents = state.motors.position
    known, known_present = _known_agents(state)
    present = jnp.ones(2, jnp.bool_)
    nowhere = jnp.zeros(3, jnp.float32)
    no_walk = jnp.bool_(False)
    held = _held_back(learner, applied, lag, state.dt)
    if state.weight_motion is not None:
        held = held._replace(walk=state.walk, motion=state.weight_motion)
    lowering: dict[str, Any] = {} if held.weapon_ready_at is None else {"wall_ahead": _wall_ahead(state, before)}
    if state.recoil is not None:
        lowering["kick_ahead"] = level0recoil.kick_before_shot(_recoil_table_of(state), state.recoil)
    if before.bipod_stance is not None:
        applied, bipod = _bipod_order(state, before, applied)
        lowering |= bipod
    lowering |= _sights_fields(state)
    if state.gun is not None:
        # No sprint while rounds of a burst are still to fire.
        lowering["gun_queued"] = state.gun["queue"][0] > 0
    model = _l0_attr("_episode_hits", _episode_hits)(state)
    if state.recoil is not None and _melee_of(state) is None:
        # This step's bullets leave off the view by the weapon's spread, each with its own draw. The learner stands for
        # a puppet, whose bullets do not follow the aim punch.
        turns = level0recoil.rounds_off(
            _recoil_table_of(state),
            state.recoil,
            jax.random.fold_in(k_learner, 7),
            applied.crouch,
            jnp.linalg.norm(state.velocity),
            level0guns.ROUNDS_PER_STEP,
            _pellet_slots(model),
        )
        # The bot cannot answer the kick of a round before the next one of the same step leaves.
        between = level0recoil.kick_between(
            _recoil_table_of(state),
            _kick_key(key),
            level0guns.ROUNDS_PER_STEP,
            crouched=applied.crouch,
            prone=is_prone(learner),
            speed=jnp.linalg.norm(state.velocity),
            lean=0.0 if learner.lean is None else learner.lean,
            deployed=None if learner.bipod_stance is None else learner.bipod_stance >= 0,
            aimed=learner.sights,
            spent=stamina_spent(learner),
            holds=None if learner.gun is None else learner.gun.held,
        )
        turns = replace(turns, turn=turns.turn + between[np.asarray(turns.round)])
        held = held._replace(punch=turns.turn[0])
        lowering["turns"] = turns
    aim_table = None if held.gun is None else _recoil_table_of(state).aim
    learner = motor_step(
        held,
        _with_swing(state, applied),
        now,
        state.dt,
        known,
        known_present,
        nowhere,
        no_walk,
        k_learner,
        hits=model,
        # An ordered peek holds for the order's hold; without orders it holds for the motor's default.
        peek_hold=None if state.order is None else resolved_order(state)[0].primitive_hold,
        climbing=False if state.climb_link is None else state.climb_link[LEARNER] >= 0,
        body_fits=_body_fits(state, before),
        water=water.depth(jnp, state.water[state.map_id], agents[LEARNER]),
        lands_later=True,
        gun_table=aim_table,
        values=state.play_values,
        **_slows(state, LEARNER),
        **lowering,
        **_lean_room(state, before, applied),
    )
    if aim_table is not None and "turns" in lowering:
        # The rounds leave along the gun: beside the view, and the kicks before them turn it more than the view.
        beside = gunaim.rounds(aim_table, learner.gun, lowering["kick_ahead"] + between, **_beside_view(learner))
        away: Any = learner.landing
        away = away._replace(view=away.view + beside[0], directions=away.directions + beside[np.asarray(turns.round)])
        learner = learner._replace(landing=away)
    walk = learner.walk
    learner = learner._replace(tracking_lag=before.tracking_lag, walk=None, motion=None)
    target_hits, target_turns = None, None
    if state.target_gun is not None:
        # The target aims at the learner while it had a clear line to it, and holds the trigger: a new sighting is a
        # new aim target, so the motor holds its aim for the reaction time and draws one aim error.
        sees = state.target_sees & state.has_target
        target_intent = target_intent._replace(
            aim_at=jnp.where(sees, LEARNER, -1).astype(jnp.int32), fire=_target_fires(state)
        )
        target_hits = _target_hits(state, body_stance(learner, applied.crouch), before.yaw)
        # The target's rounds leave by the spread of its weapon. It has no recoil.
        target_turns = level0recoil.rounds_off(
            state.target_recoil_table,
            jax.tree.map(lambda a: a[0], level0recoil.initial(1)),
            jax.random.fold_in(k_target, 7),
            crouch,
            jnp.where(going, speed, 0.0),
            level0guns.ROUNDS_PER_STEP,
            _pellet_slots(target_hits),
        )
    target = motor_step(
        target,
        target_intent,
        now,
        state.dt,
        agents,
        present,
        nowhere,
        no_walk,
        k_target,
        hits=target_hits,
        turns=target_turns,
        body_fits=_body_fits(state, target),
        **_slows(state, TARGET),
        water=water.depth(jnp, state.water[state.map_id], agents[TARGET]),
        lands_later=True,
        values=state.play_values,
    )
    # Where each of the two looks as a ladder reads it (`climb_on_ladders`).
    owned = jnp.stack([view_owned(applied, known_present), view_owned(target_intent, present)])
    view = jnp.where(owned, jnp.stack([learner.yaw, target.yaw]), jnp.nan)
    return _Motion(key, history, applied, lag, before, learner, target, crouch, style, walk, view)


# Episodes whose nav ground is read at a time: each holds a points x areas x links table (256 x 256 x 21 x 2 on the
# biggest maps, about 10 MiB per episode per copy), so a group of 8 keeps a step or a draw at a few hundred MB.
NAV_GROUP: Final = 8


# The step reads the nav ground of all episodes at once when its temporary memory fits this budget, and a group at
# a time above it: the grouped loop costs about three times the step time at a training batch, so it is for the
# biggest maps only. The temporary memory is `NAV_BYTES_PER_LINK` for each bot x area x link (106 bytes measured
# on the compiled step at the biggest table sizes).
NAV_BUDGET_BYTES: Final = 4 * 2**30


NAV_BYTES_PER_LINK: Final = 112


def nav_read_is_grouped(batch: int, bots: int, areas: int, links: int) -> bool:
    """Whether a step of `batch` episodes with `bots` bots each reads the nav ground a group of episodes at a time:
    only when all episodes at once would not fit `NAV_BUDGET_BYTES` and the batch is more than one group. A
    function of static shapes, so a compiled step is deterministic."""
    return batch > NAV_GROUP and batch * bots * areas * links * NAV_BYTES_PER_LINK > _l0_attr(
        "NAV_BUDGET_BYTES", NAV_BUDGET_BYTES
    )


def _body_stances(motion: _Motion) -> list[jax.Array]:
    """The stances of the learner's and the target's body after the motor."""
    return [body_stance(motion.learner, motion.applied.crouch), body_stance(motion.target, motion.crouch)]


def _broken(state: Level0State) -> jax.Array:
    """Batch x D: which breakables of each episode's map are broken."""
    gone: jax.Array = jax.vmap(lambda m, taken: breakage.broken(state.breaking, m, taken))(
        state.map_id, state.breaking_taken
    )
    return gone


def _through_broken(  # noqa: PLR0917
    state: Level0State, field: tuple[Any, Any], starts: Any, ends: Any, heights: Any, whole: Any
) -> jax.Array:
    """Where the bots (rows of batch x bots) end their moves on the ground, with what broke out of their way
    (`breakage.move`). `field` is the packed field and the origin of each episode's map, `whole` where they end when
    everything is whole."""
    if state.breaking is None:
        return jnp.asarray(whole)
    bots = len(starts) // len(state.map_id)

    def one(m: Any, gone: Any, corner: Any, start: Any, end: Any, height: Any, whole: Any) -> Any:  # noqa: PLR0917
        return breakage.move(state.breaking, m, gone, (field[0], corner), start, end, height, whole)

    per_bot = (jnp.repeat(a, bots, axis=0) for a in (state.map_id, _broken(state), field[1]))
    moved: jax.Array = jax.vmap(one)(*per_bot, starts, ends, heights, whole)
    return moved


def _ground_batch(state: Level0State, motion: _Motion, targets: bool = True) -> tuple[jax.Array, jax.Array]:
    """Where the bots of every episode (batch x 2 x 3: learner, target) end the step: `grounded` for each, with
    the hull's split move run only for the bots a wall blocked (`wallslide.moves`), and the learner and the
    target, enemies, blocking each other with `Level0Config.bot_collision` (`hullfield.players_move`). Without
    `targets` (no episode of the batch has one), only the learners move and every parked target stays where it is.
    Also the floor each bot falls against (batch x 2, for `_falls`): with `falling` and `bot_collision`, the one
    `hullfield.players_fall` tested it at; otherwise the height of its place."""
    batch = motion.learner.position.shape[0]
    bots = 2 if targets else 1
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]][:bots], axis=1).reshape(-1, 3)
    ends = jnp.stack([motion.learner.position, motion.target.position][:bots], axis=1).reshape(-1, 3)
    stances = jnp.stack(_body_stances(motion)[:bots], axis=1).reshape(-1)
    heights = jnp.asarray(hullfield.STANCE_HEIGHTS, jnp.float32)[stances]

    heights_table, origin = state.hull_heights, state.hull_origin
    if state.passage is not None:
        heights_table, origin = state.passage.heights, state.passage.origin[state.map_id]

    def world(starts: jax.Array, ends: jax.Array) -> jax.Array:
        hull = wallslide.moves(
            heights_table,
            None,
            jnp.repeat(state.map_id, bots),
            jnp.repeat(origin, bots, axis=0),
            starts.reshape(-1, 3),
            ends.reshape(-1, 3),
            heights,
            jnp.repeat(state.has_hull & ~_over(state), bots),
        )
        ways = (starts.reshape(-1, 3), ends.reshape(-1, 3))
        hull = _through_broken(state, (heights_table, origin), *ways, heights, hull).reshape(batch, bots, 3)

        def with_nav() -> jax.Array:
            # `on_ground` builds an area x link array for every bot; all episodes at once that is batch x bots x
            # areas x links, so a group of episodes at a time keeps it bounded.
            def episode(index: jax.Array) -> jax.Array:
                ep = episode_leaves(lambda a: a[index], state)
                return jax.vmap(lambda p: _l0_attr("on_ground", on_ground)(ep, p))(ends[index])

            # A batch whose table fits the budget needs no loop: a device loop costs host round trips every step.
            areas, links = state.links.shape[-2:]
            grouped = nav_read_is_grouped(batch, bots, areas, links)
            logger.info("nav ground read for %d episodes: %s", batch, "in groups" if grouped else "all at once")
            if grouped:
                nav = jax.lax.map(episode, jnp.arange(batch), batch_size=NAV_GROUP)
            else:
                nav = jax.vmap(episode)(jnp.arange(batch))
            return jnp.where(state.has_hull[:, None, None], hull, nav)

        if state.motors.airborne_jump is not None:
            # A bot in the air flies: no step up, and walls and roofs at the height of its feet.
            flies = _in_air(state, motion)[:, :bots].reshape(-1)
            air = jax.lax.cond(jnp.any(flies), lambda: _flight(state, motion, *ways, bots), lambda: _no_flight(ways[0]))
            place = jnp.concatenate([air.position[:, :2], air.floor[:, None]], axis=1)
            hull = jnp.where(flies[:, None], place, hull.reshape(-1, 3)).reshape(batch, bots, 3)

        # The nav ground reads every link of the episode's map for each bot, the largest part of a step's memory
        # traffic, and a batch on regions with a mesh throws all of it away: run it only when an episode needs it.
        moved: jax.Array = jax.lax.cond(jnp.all(state.has_hull), lambda: hull, with_nav)
        return moved

    if targets and state.bot_collision is not None:
        # The learner and the target are enemies, so each blocks the other while the target is there.
        players = (
            starts.reshape(batch, bots, 3),
            ends.reshape(batch, bots, 3),
            heights.reshape(batch, bots),
            jnp.broadcast_to(jnp.arange(bots), (batch, bots)),
            jnp.stack([state.bot_collision, state.has_target & state.bot_collision], axis=1),
        )
        if state.fall_speed is None:
            result = hullfield.players_move(*players, world=world)
            floors = result[..., 2]
        else:
            speed = state.fall_speed
            if state.motors.airborne_jump is not None:
                speed = jnp.where(_take_offs(state, motion), -jumping.TAKE_OFF_SPEED, speed)

            def air_height(i: int, z: jax.Array, floor: jax.Array) -> jax.Array:
                dt = state.dt[:, None]
                if state.motors.airborne_jump is not None:
                    return jumping.air_step(z, speed[:, i, None], floor, jnp.inf, False, dt)[0]
                return hullfield.fall_step(z, speed[:, i, None], floor, dt)[0]

            result, floors = hullfield.players_fall(
                *players, world=world, air_height=air_height, falls=~_grounded(state, None)
            )
    else:
        result = world(starts.reshape(batch, bots, 3), ends.reshape(batch, bots, 3))
        floors = result[..., 2]
    if not targets:
        result = jnp.concatenate([result, state.motors.position[:, TARGET][:, None]], axis=1)
        floors = result[..., 2]
    return result, floors


def _bad_gun_seconds(state: Level0State, gun: dict[str, Any], reload: Any, before_clip: Any, before_kind: Any) -> Any:
    """The avoidable bad gun timing of a step, in seconds: a reload begun with rounds in the clip throws away the
    firing time of those rounds; a step that starts empty with no reload begun is dry. The reload that follows a
    clip emptied by firing is not counted: a bot that keeps hitting a target that does not die must make it."""
    tactical = reload & (before_kind == 0) & (before_clip > 0) & (gun["kind"][0] != 0) & (gun["clip"][0] > 0)
    dry = (before_clip == 0) & (before_kind == 0) & (gun["kind"][0] == 0)
    if "out" in state.gun:
        # A launcher with no round left, or one put away, cannot be fired: that is not bad timing.
        spare = level0guns.observe(_gun_table(state), state.gun)[2] > 0
        dry = dry & spare & state.gun["out"][0]
    return (
        jnp.where(tactical, before_clip * _gun_table(state).cycle[gun["kit"][0]], 0.0)
        + jnp.where(dry, state.dt, 0.0)
        + jnp.where(_needless_reload(state, gun, before_clip), state.dt, 0.0)
    )


def _needless_reload(state: Level0State, gun: dict[str, Any], before_clip: Any) -> Any:
    """Whether the gun spends this step in a tactical reload that began with more than `NEEDLESS_RELOAD_SHARE` of
    the magazine in the clip. Rounds in the clip do not change during a tactical reload, so the clip before the step
    is the clip the reload began with. The rounds a reload throws away are charged once at its start; this adds the
    seconds the gun cannot fire for it, so that holding reload in sight never beats firing."""
    full = _gun_table(state).magazine[gun["kit"][0]]
    return (gun["kind"][0] == jaxguns.TACTICAL) & (before_clip > NEEDLESS_RELOAD_SHARE * full)


def _after_hits(state: Level0State, hit: Any, lost: Any) -> tuple[Any, Any, Any]:
    """The target's health, whether it is still there and the health removed this step, after the learner's rounds
    that `hit` it and take `lost` together; all three are unchanged (and the last None) without target health."""
    health = state.target_health
    if health is None:
        return None, state.has_target, None
    taken = jnp.where(hit, lost, 0.0)
    return health - taken, state.has_target & (health - taken > 0.0), jnp.minimum(taken, jnp.maximum(health, 0.0))


def _at_doors(state: Level0State, motion: _Motion) -> tuple[_Motion, jax.Array]:
    """`motion` with the bots that walk into a closed door held in front of it, and from when each door is open
    (`mapgen.sim.doors.walk_through`)."""
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]], axis=1)
    ends = jnp.stack([motion.learner.position, motion.target.position], axis=1)
    live = jnp.stack([jnp.ones_like(state.has_target), state.has_target], axis=1) & ~_over(state)[:, None]
    gates = jax.tree.map(lambda a: a[state.map_id], state.passage.gates)
    held, doors_open = jax.vmap(walk_through)(
        gates, state.doors_open, starts, ends, live & state.has_hull[:, None], state.time
    )
    learner = motion.learner._replace(position=held[:, LEARNER])
    target = motion.target._replace(position=held[:, TARGET])
    return motion._replace(learner=learner, target=target), doors_open


def _grounded(state: Level0State, climbs: tuple[jax.Array, jax.Array] | None) -> jax.Array:
    """The bots (batch x 2) that cannot be in the air: a bot with no hull field, a parked target, a bot of an
    ended episode and a bot on a ladder last step or (with `climbs`) this step."""
    grounded: jax.Array = ~state.has_hull[:, None] | ~jnp.stack(
        [jnp.ones_like(state.has_target), state.has_target], axis=1
    )
    grounded = grounded | _over(state)[:, None]
    if state.climb_link is not None:
        grounded = grounded | (state.climb_link >= 0)
        if climbs is not None:
            grounded = grounded | (climbs[0] >= 0)
    return grounded


def _take_offs(state: Level0State, motion: _Motion) -> jax.Array:
    """The bots (batch x 2) that jump in this step."""
    after = jnp.stack([motion.learner.airborne_jump, motion.target.airborne_jump], axis=1)
    result: jax.Array = after & ~state.motors.airborne_jump
    return result


def _in_air(state: Level0State, motion: _Motion) -> jax.Array:
    """The bots (batch x 2) that `jumping.fly` moves in this step: those that jump, and those in the air since a step
    before, by a jump or over a ledge."""
    after = jnp.stack([motion.learner.airborne_jump, motion.target.airborne_jump], axis=1)
    return (after | (state.fall_speed != 0.0)) & ~_grounded(state, None)


def _no_flight(starts: jax.Array) -> jumping.Flight:
    still = jnp.zeros(starts.shape[0], jnp.float32)
    return jumping.Flight(starts, still, still, starts[:, 2])


def _flight(  # noqa: PLR0917
    state: Level0State, motion: _Motion, starts: jax.Array, ends: jax.Array, bots: int, head: Any = None
) -> jumping.Flight:
    """The step in the air of the first `bots` bots of every episode (rows of batch x `bots`), whether they are in the
    air or not, from `starts` toward `ends`. `head` (a row each): the head of an enemy under the bot."""
    heights_table, origin = state.hull_heights, state.hull_origin
    if state.passage is not None:
        heights_table, origin = state.passage.heights, state.passage.origin[state.map_id]
    stances = jnp.stack(_body_stances(motion)[:bots], axis=1).reshape(-1)
    heights = jnp.asarray(hullfield.STANCE_HEIGHTS, jnp.float32)[stances]

    def one(m: Any, origin: Any, start: Any, end: Any, speed: Any, up: Any, height: Any, dt: Any, head: Any) -> Any:  # noqa: PLR0917
        return jumping.fly((heights_table, None, origin, m), start, end, speed, up, height, dt, head=head)

    maps, corners = jnp.repeat(state.map_id, bots), jnp.repeat(origin, bots, axis=0)
    flights = (
        starts,
        ends,
        state.fall_speed[:, :bots].reshape(-1),
        _take_offs(state, motion)[:, :bots].reshape(-1),
        heights,
        jnp.repeat(state.dt, bots),
        jnp.full(starts.shape[0], -jnp.inf, jnp.float32) if head is None else head,
    )
    result: jumping.Flight = jax.vmap(one)(maps, corners, *flights)
    if state.breaking is None:
        return result
    gone = jnp.repeat(_broken(state), bots, axis=0)

    def through(m: Any, gone: Any, corner: Any, way: Any, whole: Any) -> jumping.Flight:
        return breakage.fly(state.breaking, m, gone, (heights_table, corner), way, whole)

    opened: jumping.Flight = jax.vmap(through)(maps, gone, corners, flights, result)
    return opened


def _after_slides(
    state: Level0State,
    motion: _Motion,
    new: Level0State,
    positions: jax.Array,
    climbs: tuple[jax.Array, jax.Array] | None,
) -> Level0State:
    """`new` with the slides ended that the world ended on the way to `positions` (`jaxmotor.slide_met`), and what they
    ran into broken (`breakage.slid_into`)."""
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]], axis=1)
    wanted = jnp.stack([motion.learner.position, motion.target.position], axis=1)
    off = jnp.zeros(positions.shape[:2], jnp.bool_)
    if new.fall_speed is not None:
        off = off | ((new.fall_speed != 0.0) & ~_grounded(state, climbs))
    if climbs is not None:
        off = off | (climbs[0] >= 0)
    # The learner's walk and its kit's slide are held apart from the motors.
    motors = [jax.tree.map(lambda leaf, slot=slot: leaf[:, slot], new.motors) for slot in (LEARNER, TARGET)]
    if new.walk is not None:
        motors[LEARNER] = motors[LEARNER]._replace(walk=new.walk, motion=state.weight_motion)
    slides = jnp.stack([jax.vmap(still_slides)(motor, state.time) for motor in motors], axis=1) & ~_over(state)[:, None]
    struck, taken = jnp.zeros_like(off), new.breaking_taken
    if state.breaking is not None:
        height = jnp.float32(hullfield.STANCE_HEIGHTS[STANCES.index("crouch")])

        def hits(m: Any, taken: Any, start: Any, want: Any, at: Any, dt: Any) -> Any:  # noqa: PLR0917
            return jax.vmap(lambda a, b, c: breakage.slid_into(state.breaking, m, taken, a, b, c, height, dt))(
                start, want, at
            )

        lost = jax.vmap(hits)(state.map_id, state.breaking_taken, starts, wanted, positions, state.dt)
        lost = jnp.where(slides[..., None], lost, 0.0)
        struck = (lost > 0.0).any(axis=-1)
        taken = jax.vmap(lambda m, old, more: breakage.hurt(state.breaking, m, old, more, "slide"))(
            state.map_id, taken, lost.max(axis=1)
        )

    def one(motor: Any, bot: tuple[Any, ...], now: Any, dt: Any, values: Any) -> Any:
        start, want, at, falls, hit, slide = bot
        after = slide_met(motor, start, want, at, now, dt, falls, hit, values)
        return jnp.where(slide, after.slide_since, motor.slide_since), after.walk

    since = []
    for slot, motor in enumerate(motors):
        bot = tuple(leaf[:, slot] for leaf in (starts, wanted, positions, off, struck, slides))
        since.append(jax.vmap(one)(motor, bot, state.time, state.dt, state.play_values))
    walk = new.walk
    if walk is not None:
        walk = jax.tree.map(
            lambda old, met: jnp.where(slides[:, LEARNER].reshape((-1,) + (1,) * (old.ndim - 1)), met, old),
            walk,
            since[LEARNER][1],
        )
    ended = new.motors._replace(slide_since=jnp.stack([at for at, _ in since], axis=1))
    return new._replace(motors=ended, walk=walk, breaking_taken=taken)


def _after_flight(
    state: Level0State, new: Level0State, info: StepInfo, climbs: tuple[jax.Array, jax.Array] | None
) -> tuple[Level0State, StepInfo]:
    """`new` and `info` with the jumps of the bots that are down again ended, when the jump is on."""
    if new.motors.airborne_jump is None:
        return new, info
    # A bot on the ground has no speed; in the air it always has some at the end of a step.
    airborne = (new.fall_speed != 0.0) & ~_grounded(state, climbs)
    motors = jumping.flown(new.motors, airborne, (state.time + state.dt)[:, None])
    return new._replace(motors=motors), info._replace(airborne=airborne[:, LEARNER])


def _falls(
    state: Level0State,
    motion: _Motion,
    positions: jax.Array,
    floors: jax.Array,
    climbs: tuple[jax.Array, jax.Array] | None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array], jax.Array]:
    """`positions` (batch x 2 x 3, where the mover and the ladders put the bots) with the bots that walked off a
    ledge in the air (`hullfield.fall_step`), the new fall speed and health lost of each bot, and the speed each bot
    landed at (0: it did not).

    Each bot falls against `floors` (batch x 2, from `_ground_batch`). With `bot_collision` that is the floor
    `hullfield.players_fall` tested the bot at: under its place (under its start when an enemy held it there),
    or the head of an enemy it fell onto. So the fall gives the height the move tested, and a bot never falls
    into an enemy. The bots of `_grounded` are not in the air."""
    before = jnp.stack([motion.before.position, state.motors.position[:, TARGET]], axis=1)
    height, speed, landed = hullfield.fall_step(before[..., 2], state.fall_speed, floors, state.dt[:, None])
    grounded = _grounded(state, climbs)
    if state.motors.airborne_jump is not None:
        flies = _in_air(state, motion)
        ways = (before.reshape(-1, 3), positions.reshape(-1, 3))
        # The place is settled, by the world and by the other player: the flight to it gives the height.
        air = jax.lax.cond(
            jnp.any(flies),
            lambda: _flight(state, motion, *ways, 2, floors.reshape(-1)),
            lambda: _no_flight(ways[0]),
        )
        height = jnp.where(flies, air.position[:, 2].reshape(flies.shape), height)
        speed = jnp.where(flies, air.speed.reshape(flies.shape), speed)
        landed = jnp.where(flies, air.landed.reshape(flies.shape), landed)
    held = jnp.where(grounded, positions[..., 2], height)
    speed = jnp.where(grounded, 0.0, speed)
    landed = jnp.where(grounded, 0.0, landed)
    return (
        positions.at[..., 2].set(held),
        (speed, state.fall_lost + jumping.fall_damage(landed, _beside_bots(state.play_values))),
        landed,
    )


def _beside_bots(values: settings.PlayValues) -> settings.PlayValues:
    """The episodes' `values` with an axis for their bots."""
    one: settings.PlayValues = jax.tree.map(lambda value: value[:, None], values)
    return one


def _eyes_of(motor: MotorState, at: jax.Array) -> jax.Array:
    """Where the eyes of a bot that stands at `at` are."""
    head = leaned_points(motor._replace(position=at))[1]
    return head + jnp.array([0.0, 0.0, 1.0]) * eye_height(motor)
