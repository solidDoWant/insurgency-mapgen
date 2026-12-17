"""The level-0 weapon draw: which gun an episode's learner and target carry, and how its numbers are perturbed.

`pool` reads the stat table (``mapgen.sim.weapon_stats``) into the weapons that can be drawn and the chance of each.
A weapon is drawable when it is an automatic or controlled rifle, an SMG, an LMG, a bolt rifle (a sniper rifle with
a bolt mode) or a shotgun (a magazine-fed one with a full or semi mode, or a pump one with a measured cycle and
loading times) (a semi-only rifle is drawn at the theater's
rate; a weapon with a burst mode plays bursts when the bot asks for them, and a burst-only weapon always does).
Pistols, unmeasured round-by-round shotguns and launchers are out, and so is every weapon of the config's held-out set.
The class shares are `DrawConfig.shares`, and a weapon takes an equal part of its group's share. A bolt rifle
plays the cycle, the round-by-round load and the rack measured for it (`mapgen.sim.guns.MEASURED`).

`draw` is a pure function of an episode key: the same key gives the same weapon and the same factors. It works under
`jax.jit` and `jax.vmap`. `draw_pair` gives the learner and the target their own key streams.

The factors have the layout `FACTOR_NAMES`: the first scales every damage sample of the weapon together (the damage
curve keeps its shape; `scale_damage`), and each other one scales the `mapgen.sim.weapon_stats.CONTINUOUS` value of
that name (`factor_name`: the two ends of a recoil range share one). Each is uniform in `DrawConfig.perturbation`.
`apply_factors` is the form the simulator and the network input share: multiply the raw continuous value
(`mapgen.sim.weapon_stats.raw_values`) by its factor, round the counts of `COUNTS` to whole numbers, then scale.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_stats
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.guns import MEASURED
from mapgen.sim.weapon_stats import CONTINUOUS

# Whole-number values of the gun: the game plays a whole count, so the perturbed value is rounded.
COUNTS: Final = frozenset({"magazine", "spare_magazines", "cycling_burst_count"})


def factor_name(value: str) -> str:
    """The factor that scales the `CONTINUOUS` value `value`: the two ends of a recoil range share one factor, so a
    perturbed range keeps its centre and its order."""
    if value.startswith("recoil_") and value.endswith(("_lo", "_hi")):
        return value[:-3]
    return value


FACTOR_NAMES: Final[tuple[str, ...]] = (
    "damage",
    *dict.fromkeys(factor_name(name) for name, _ in CONTINUOUS),
)

RIFLE_CLASSES: Final = ("rifle_automatic_fire", "rifle_controlled_fire")
BOLT_CLASS: Final = "sniper_rifle"
DRAWN_CLASSES: Final = (*RIFLE_CLASSES, BOLT_CLASS, "smg", "lmg", "shotgun")


# INTERIM value: the design gives shotguns a share without a number. It comes out of the rifles' share.
SHOTGUN_SHARE: Final = 0.05


@dataclass(frozen=True)
class DrawConfig:
    """What the draw reads: the share of each group, the perturbation range and the weapons never drawn.

    `shares` are rifle, bolt, shotgun, smg and lmg (they sum to 1).
    """

    rifle: float = 0.40 - SHOTGUN_SHARE
    bolt: float = 0.15
    shotgun: float = SHOTGUN_SHARE
    smg: float = 0.30
    lmg: float = 0.15
    perturbation: tuple[float, float] = (0.9, 1.1)
    held_out: tuple[str, ...] = (
        "weapon_l85a2",
        "weapon_sr25",
        "weapon_mk46",
        "weapon_p90",
        "weapon_kar98",
        "weapon_m590",
    )

    def shares(self) -> dict[str, float]:
        return {"rifle": self.rifle, "bolt": self.bolt, "shotgun": self.shotgun, "smg": self.smg, "lmg": self.lmg}


@dataclass(frozen=True)
class Pool:
    """The drawable weapons, sorted by name, and the chance of each."""

    weapons: tuple[str, ...]
    chances: tuple[float, ...]
    perturbation: tuple[float, float]


def drawable(doc: Mapping[str, Any], weapon: str) -> bool:
    entry = doc["weapons"][weapon]
    modes = entry["fire_modes"]
    if entry["class"] == BOLT_CLASS:
        return "bolt" in modes
    if entry["class"] not in DRAWN_CLASSES:
        return False
    if entry["class"] == "shotgun" and weapon in MEASURED and MEASURED[weapon].round_by_round:
        return True
    if not any(mode in ("full", "semi", "burst") for mode in modes):
        return False
    # A shotgun that loads round by round is drawn only with a measured pump cycle and round-by-round loading times
    # (its row of `guns.MEASURED`, above): a stand-in's times would make up the weapon's cycle.
    return entry["class"] != "shotgun" or not weapon_stats.gun(doc, weapon_stats.configure(doc, weapon)).round_by_round


def pool(doc: Mapping[str, Any], config: DrawConfig | None = None) -> Pool:
    """The drawable weapons of the stat table `doc` with their chances. Raises ValueError for a held-out weapon the
    table lacks, or for shares that do not sum to 1."""
    config = DrawConfig() if config is None else config
    missing = [w for w in config.held_out if w not in doc["weapons"]]
    if missing:
        raise ValueError(f"held-out weapons not in the table: {missing}")
    if abs(sum(config.shares().values()) - 1.0) > 1e-9:
        raise ValueError(f"the shares sum to {sum(config.shares().values())}, not 1")
    groups: dict[str, list[str]] = {"rifle": [], "bolt": [], "shotgun": [], "smg": [], "lmg": []}
    for weapon in sorted(doc["weapons"]):
        if weapon in config.held_out or not drawable(doc, weapon):
            continue
        weapon_class = doc["weapons"][weapon]["class"]
        groups[
            "rifle" if weapon_class in RIFLE_CLASSES else "bolt" if weapon_class == BOLT_CLASS else weapon_class
        ].append(weapon)
    weapons: list[str] = []
    chances: list[float] = []
    for group, members in groups.items():
        for weapon in members:
            weapons.append(weapon)
            chances.append(config.shares()[group] / len(members))
    order = sorted(range(len(weapons)), key=lambda i: weapons[i])
    return Pool(
        tuple(weapons[i] for i in order),
        tuple(chances[i] for i in order),
        (config.perturbation[0], config.perturbation[1]),
    )


def draw(key: jax.Array, drawn: Pool) -> tuple[jax.Array, jax.Array]:
    """The weapon index into `drawn.weapons` and the factors (`FACTOR_NAMES` order) for one episode key."""
    k_weapon, k_factors = jax.random.split(key)
    logits = jnp.log(jnp.asarray(drawn.chances, dtype=jnp.float32))
    index = jax.random.categorical(k_weapon, logits)
    low, high = drawn.perturbation
    factors = jax.random.uniform(k_factors, (len(FACTOR_NAMES),), minval=low, maxval=high)
    return index, factors


def draw_pair(key: jax.Array, drawn: Pool) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """The learner's draw and the target's, each on its own key stream of the episode key."""
    k_own, k_target = jax.random.split(key)
    return draw(k_own, drawn), draw(k_target, drawn)


def apply_factors(raw: Mapping[str, float], factors: np.ndarray) -> dict[str, float]:
    """The perturbed continuous values: each raw value times the factor of its `factor_name`. A count in `COUNTS`
    is rounded to a whole number, at least 1 when it was above 0."""
    by_name = dict(zip(FACTOR_NAMES, (float(f) for f in factors), strict=True))
    out: dict[str, float] = {}
    for name, value in raw.items():
        scaled = value * by_name[factor_name(name)]
        out[name] = float(max(1, round(scaled)) if value > 0 else 0) if name in COUNTS else scaled
    return out


def scale_damage(lost: Any, factor: Any) -> Any:
    """Health lost by one hit after the damage factor, capped at full health (the cap comes after the factor)."""
    return jnp.minimum(jnp.asarray(lost) * factor, FULL_HEALTH)
