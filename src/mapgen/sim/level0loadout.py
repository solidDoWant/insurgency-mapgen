"""The shooter's ammo and the target's armour of a level-0 episode, and what the learner sees of them.

Each episode draws the shooter's ammo (the damage curve and hit-group factors of one of the theater's kit
primaries) and the target's armour class from the episode's key. Only the damage follows the draw: the gun the
episode plays (cycle, magazine, reloads, recoil) is `Level0Config.weapon`'s. It sees the target's armour class only
through a noisy glance: the chance of reading the wrong class grows with the range. The target's ammo is never
observed.

The learner never reads a weapon or armour name or index. It reads a stat vector in `weapon_stats.LAYOUT` order
(`weapon_vectors`) that describes what it plays: the vector of the played weapon, with its gun and recoil values
from the simulator's own gun row and kit values, and with the damage columns of the drawn ammo, read off the hit
model that lands its rounds. A column is filled only when the episode plays that stat (`played_columns`, from
`Level0Config.guns`); every other column reads 0. It reads the armour vector of the class it reads
(`weapon_stats.armour_vector`).
`WEAPON_DRAW` names this mix in the checkpoint fingerprint, so a checkpoint trained on it is retrained once the
episode plays the drawn weapon's gun; the fingerprint also records the played columns.
"""

from __future__ import annotations

from functools import cache
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import bullet_damage, kit_values, kits, level0guns, weapon_stats
from mapgen.sim.guns import Gun

# The armour classes the stock theater models, and the `player_gear` item each stands for ("none": no armour).
# The theater has no helmet item.
ARMOUR_CLASSES: Final = ("none", "light", "heavy")
ARMOUR_ITEMS: Final = ("none", "ins_light_armor", "ins_heavy_armor")
# The class index the observation holds when the target is not in sight.
NOT_SEEN: Final = -1
# INTERIM value, to be replaced by a measurement: the chance of reading the target's armour class wrong is 0 up to
# the first number (units), rises in a straight line to the last number at the second, and stays there. A wrong
# reading is one of the two other classes, with equal chance.
MISREAD_CURVE: Final = (300.0, 2000.0, 0.5)
# The weapon classes (of the stat table) left out of the ammo draw: it changes only the damage curve of a single
# bullet, so a shotgun (whose pellets the weapon draw plays) is out, and so is a bolt rifle, whose cycle is not read
# from the theater.
LEFT_OUT_CLASSES: Final = ("shotgun", "sniper_rifle")
# What the stat vector of a drawn weapon describes: only its damage follows the draw (see the module docstring).
WEAPON_DRAW: Final = "damage_only"
# The stat-vector columns each `Level0Config.guns` mode plays on top of the damage columns, which every mode plays.
# Only a drawn gun (`Level0Config.weapon_draw`) starts unracked and waits its rack time
# (`level0weapons.gun_start`), so ``rack`` is played only with the draw; `level0guns.initial` starts the fixed gun
# racked. The aimed zoom and the weapon class are never played: level 0 does not model them; the fire modes are played
# only with `_BURST_COLUMNS`.
_AIM_COLUMNS: Final = (
    "fire_cycle",
    "spread",
    *(n for n in weapon_stats.LAYOUT if n.startswith("recoil_")),
)
_FULL_COLUMNS: Final = (
    "magazine",
    "spare_magazines",
    "reload_empty",
    "reload_tactical",
    "low_ammo",
    "reload_low_ammo",
    "reload_empty_bipod",
    "reload_tactical_bipod",
    "reload_low_ammo_bipod",
    "chamber",
    "drop_partial",
)
# The burst values and the modes a weapon offers, played by a run whose weapons can fire bursts (a drawn weapon or the
# fire-mode choice). The offered modes tell a burst-only gun from one with burst and full fire.
_BURST_COLUMNS: Final = ("cycling_burst", "cycling_burst_count", "cycling_burst_delay", "fire_semi", "fire_full")
_PLAYED_BY_MODE: Final = {"off": (), "aim": _AIM_COLUMNS, "full": (*_AIM_COLUMNS, *_FULL_COLUMNS)}
# Streams of an episode's key.
_AMMO_STREAM: Final = 1
_ARMOUR_STREAM: Final = 2
_GLANCE_STREAM: Final = 3


@cache
def ammo_types() -> list[str]:
    """The ammo each episode may draw: the primaries of the stock class kits, as the weapon of each, without the
    classes of `LEFT_OUT_CLASSES`."""
    doc = weapon_stats.load()
    return [w for w in kits.kit_primaries() if weapon_stats.configure(doc, w).weapon_class not in LEFT_OUT_CLASSES]


def plays_bursts(guns: str, *, weapon_draw: bool, launcher: bool) -> bool:
    """The episode's weapon can fire bursts: a gun, and a drawn weapon (`weapon_draw` on a stage with no launcher: the
    pool holds a burst-only weapon). The one rule of the environment and the fingerprint."""
    return guns != "off" and weapon_draw and not launcher


def played_columns(guns: str, *, drawn: bool = False, bursts: bool = False) -> tuple[str, ...]:
    """The stat-vector columns (sorted names of `weapon_stats.LAYOUT`) that an episode with `Level0Config.guns`
    set to `guns` plays: the damage columns always, the cycle, spread and recoil from ``aim``, and the magazine,
    spares, reloads, chamber and partial-magazine drop with ``full``. A `drawn` gun (`Level0Config.weapon_draw`)
    also plays its rack time and its pellet count in both gun modes. With `bursts` (the episode's weapon can fire
    bursts) and a gun, the burst flag, rounds and delay and the modes the weapon offers too."""
    damage = [n for n in weapon_stats.LAYOUT if n.startswith("damage_")]
    drawn_columns = ("rack", "projectile_pellets") if drawn and guns != "off" else ()
    burst = _BURST_COLUMNS if bursts and guns != "off" else ()
    return tuple(sorted((*damage, *_PLAYED_BY_MODE[guns], *drawn_columns, *burst)))


def _scaled_damage(lost: Any) -> float:
    """Health lost as the stat vector's damage columns hold it."""
    return float(min(float(lost), bullet_damage.FULL_HEALTH) / bullet_damage.FULL_HEALTH * 2 - 1)


@cache
def weapon_vectors(weapon: str, gun: Gun | None, guns: str, bursts: bool = False) -> np.ndarray:
    """The stat vector the learner reads for each ammo of `ammo_types()` (one row each, `weapon_stats.LAYOUT`
    order) while it plays `weapon` (with the gun row `gun` in place of its own, as `Level0Config.gun`): the
    played gun's values (`weapon_stats.gun_vector`), and the damage columns of the drawn ammo from the hit model
    (`mapgen.sim.jaxmotor.hit_model`) that lands its rounds, against a standing target aimed at the chest and at
    the head. Only the columns of `played_columns(guns, bursts)` are filled; the others read 0."""
    from mapgen.sim.jaxmotor import hit_model, landing_damage  # noqa: PLC0415

    doc = weapon_stats.load()
    weapons = ammo_types()
    played = level0guns.learner_gun(weapon, gun)
    kit = kit_values.load()["weapons"]
    assert isinstance(kit, dict)
    # The first call may come while a step is traced; the tables are constant, so compute them as plain numbers.
    with jax.ensure_compile_time_eval():
        base = weapon_stats.gun_vector(doc, weapon, played, kit[weapon])
        layout = list(weapon_stats.LAYOUT)
        models = {
            g: hit_model(weapons[0], aim_group=g, weapons=weapons, armours=ARMOUR_ITEMS) for g in ("chest", "head")
        }

        def lost(group: str, shooter: int, armour: int, distance: float) -> float:
            model = models[group]
            picked = model._replace(shooter=jnp.int32(shooter), armour=model.armours[armour])
            return _scaled_damage(np.asarray(landing_damage(picked, 0.0, 0.0, distance))[1])

        rows = []
        for shooter in range(len(weapons)):
            row = base.copy()
            for armour, (name, _) in enumerate(weapon_stats.ARMOUR_ITEMS):
                for distance in weapon_stats.DAMAGE_RANGES:
                    row[layout.index(f"damage_chest_{name}_{distance}")] = lost("chest", shooter, armour, distance)
            for distance in weapon_stats.HEAD_RANGES:
                row[layout.index(f"damage_head_{distance}")] = lost("head", shooter, 0, distance)
            rows.append(row)
    played_mask = np.isin(np.asarray(layout), played_columns(guns, bursts=bursts))
    return np.where(played_mask, np.stack(rows), 0.0).astype(np.float32)


@cache
def armour_vectors() -> np.ndarray:
    """The armour vector of each class of `ARMOUR_CLASSES`, one row each, in `weapon_stats.ARMOUR_LAYOUT` order."""
    doc = weapon_stats.load()
    return np.stack([weapon_stats.armour_vector(doc, None if item == "none" else item) for item in ARMOUR_ITEMS])


def armour_seen(read: Any) -> Any:
    """The armour vector of the class `read` off the target, all 0 when it reads `NOT_SEEN`."""
    rows = jnp.asarray(armour_vectors())[jnp.maximum(read, 0)]
    return jnp.where((read != NOT_SEEN)[..., None], rows, 0.0).astype(jnp.float32)


def draw(key: jax.Array, batch: int, ammo_count: int) -> tuple[jax.Array, jax.Array]:
    """The ammo index and the armour class index of each of `batch` episodes: the same key gives the same draws."""
    ammo = jax.random.randint(jax.random.fold_in(key, _AMMO_STREAM), (batch,), 0, ammo_count, jnp.int32)
    armour = jax.random.randint(jax.random.fold_in(key, _ARMOUR_STREAM), (batch,), 0, len(ARMOUR_CLASSES), jnp.int32)
    return ammo, armour


def misread_chance(distance: Any, most: Any = MISREAD_CURVE[2]) -> Any:
    """The chance of reading the target's armour class wrong at `distance` units; `most` is the chance at the far
    range (the skill knob `w42.armour_misread`)."""
    near, far, _ = MISREAD_CURVE
    return most * jnp.clip((distance - near) / (far - near), 0.0, 1.0)


def misread_shift(draw: Any, shift: Any, distance: Any, most: Any = MISREAD_CURVE[2]) -> Any:
    """How far a read at `distance` units is off: `shift` when the uniform `draw` falls under the misread chance, else
    0. Levels 0 and 1 both read an enemy's model through this."""
    return jnp.where(draw < misread_chance(distance, most), shift, 0)


def glance(key: jax.Array, armour: Any, distance: Any, in_sight: Any, most: Any = MISREAD_CURVE[2]) -> Any:
    """The class index the learner reads off a target of class `armour` at `distance` units, or `NOT_SEEN` when
    the target is not in sight. `key` is the glance's own key (one per episode and step)."""
    k_wrong, k_which = jax.random.split(jax.random.fold_in(key, _GLANCE_STREAM))
    # One of the two other classes: shift the true class by 1 or 2 places round the ring.
    shift = jax.random.randint(k_which, (), 1, len(ARMOUR_CLASSES), jnp.int32)
    read = (armour + misread_shift(jax.random.uniform(k_wrong), shift, distance, most)) % len(ARMOUR_CLASSES)
    return jnp.where(in_sight, read, NOT_SEEN).astype(jnp.int32)
