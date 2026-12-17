"""The level-0 weapon draw: which gun an episode's learner and target carry, and how its numbers are perturbed.

`pool` reads the stat table (``mapgen.sim.weapon_stats``) into the weapons that can be drawn and the chance of each.
A weapon is drawable when it is an automatic or controlled rifle, an SMG, an LMG, a bolt rifle (a sniper rifle with
a bolt mode) or a shotgun (a magazine-fed one with a full or semi mode, or a pump one with a measured cycle and
loading times) (a semi-only rifle is drawn at the theater's
rate; a weapon with a burst mode plays bursts when the bot asks for them, and a burst-only weapon always does).
Pistols, unmeasured round-by-round shotguns and launchers are out, and so is every weapon of the config's held-out set.
The semi-only sniper and marksman rifles (``weapon_svd``, ``weapon_m107``, ``weapon_sandstorm_m110`` and the like) are
in the controlled-fire class of the table, so they draw with the rifles; the table's sniper-rifle class holds only the
bolt rifles and the grenade launchers. The group shares are `DrawConfig.shares` (equal by default), and a weapon takes
an equal part of its group's share. `adapted_shares` moves them toward the groups that lag in the latest per-class
exam; `draw` takes such shares as an argument, so a compiled program serves every value of them. A bolt rifle
plays the cycle, the round-by-round load and the rack measured for it (`mapgen.sim.guns.MEASURED`).

With `DrawConfig.upgrade_share` a draw is an upgraded form of its weapon (one upgrade, equally likely among those
`upgrades_of` finds), so the same gun appears with the common magazine, optic and reload-speed upgrades the stat table
reads. Ammo swaps and underbarrel attachments are not drawn. An upgraded form keeps its weapon's chance and class.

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
GROUPS: Final = ("rifle", "bolt", "shotgun", "smg", "lmg")

# Every group has the same share, so each class gets as much practice as the others whatever its size in the table.
# Pistols are not drawn: playing one needs the switch to the secondary weapon. They are planned as a sixth group,
# `pistol` (the table's pistol class, with one pistol held out), at an equal share of 1/6 like every other group.
BALANCED_SHARE: Final = 1.0 / len(GROUPS)
# How far `adapted_shares` moves a group: a lagging group's weight is this times its base share, before the shares
# are scaled to sum to 1 again. So no group ever gets more than this times, or less than its inverse times, its base.
ADAPT_FACTOR: Final = 2.0


@dataclass(frozen=True)
class DrawConfig:
    """What the draw reads: the share of each group, the perturbation range and the weapons never drawn.

    `shares` are rifle, bolt, shotgun, smg and lmg (`GROUPS` order; they sum to 1).
    """

    rifle: float = BALANCED_SHARE
    bolt: float = BALANCED_SHARE
    shotgun: float = BALANCED_SHARE
    smg: float = BALANCED_SHARE
    lmg: float = BALANCED_SHARE
    perturbation: tuple[float, float] = (0.9, 1.1)
    upgrade_share: float = 0.5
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
    # The upgraded forms of the weapons: (weapon, upgrade) pairs, sorted. Row `offset + j` of the catalogue is
    # variant `j`; the rows before `offset` are the pool's weapons and then the held-out ones.
    variants: tuple[tuple[str, str], ...] = ()
    offset: int = 0
    upgrade_share: float = 0.0
    # The `GROUPS` index of each weapon: `draw` spreads shares passed as an argument over the groups' weapons.
    groups: tuple[int, ...] = ()

    def weapon_at(self, row: int) -> str:
        """The weapon of catalogue row `row` of a draw (its bare weapon, for an upgraded row)."""
        return self.weapons[row] if row < len(self.weapons) else self.variants[row - self.offset][0]

    def variant_table(self) -> np.ndarray:
        """For each pool weapon the catalogue rows of its upgraded forms, padded with -1 (W x V, at least 1 wide)."""
        rows: list[list[int]] = [[] for _ in self.weapons]
        index = {w: i for i, w in enumerate(self.weapons)}
        for j, (weapon, _) in enumerate(self.variants):
            rows[index[weapon]].append(self.offset + j)
        width = max(1, *(len(r) for r in rows))
        return np.asarray([r + [-1] * (width - len(r)) for r in rows], np.int32)

    def logits_for(self, shares: jax.Array) -> jax.Array:
        """The log chance of each weapon with the group shares `shares` (`GROUPS` order): each weapon takes an
        equal part of its group's share."""
        groups = jnp.asarray(self.groups, jnp.int32)
        sizes = jnp.asarray(np.bincount(np.asarray(self.groups, np.int64), minlength=len(GROUPS)), jnp.float32)
        return jnp.log(jnp.asarray(shares, jnp.float32)[groups]) - jnp.log(sizes[groups])


def upgrades_of(doc: Mapping[str, Any], weapon: str, cache: dict[str, dict[str, float]] | None = None) -> list[str]:
    """The upgrades that change a value of the weapon's stat vector (the magazine, the optic's zoom, the reload
    speed), each alone. An upgrade that swaps the ammo or attaches an underbarrel weapon is left out: the draw does
    not play it. So is an upgrade that gives the weapon's own values."""
    bare = weapon_stats.raw_values(doc, weapon_stats.configure(doc, weapon), cache)
    found: list[str] = []
    for name in sorted(doc["upgrades"]):
        upgrade = doc["upgrades"][name]
        if weapon not in upgrade["allowed_weapons"] or upgrade["ammo_type_override"] or upgrade["attach_weapon"]:
            continue
        configured = weapon_stats.configure(doc, weapon, [name])
        if weapon_stats.raw_values(doc, configured, cache) != bare:
            found.append(name)
    return found


def group_of(weapon_class: str) -> str:
    """The share group of a stat table weapon class: rifle, bolt, shotgun, smg or lmg."""
    return "rifle" if weapon_class in RIFLE_CLASSES else "bolt" if weapon_class == BOLT_CLASS else weapon_class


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
        groups[group_of(weapon_class)].append(weapon)
    weapons: list[str] = []
    chances: list[float] = []
    for group, members in groups.items():
        for weapon in members:
            weapons.append(weapon)
            chances.append(config.shares()[group] / len(members))
    order = sorted(range(len(weapons)), key=lambda i: weapons[i])
    cache: dict[str, dict[str, float]] = {}
    variants = tuple((w, u) for w in sorted(weapons) for u in upgrades_of(doc, w, cache))
    return Pool(
        tuple(weapons[i] for i in order),
        tuple(chances[i] for i in order),
        (config.perturbation[0], config.perturbation[1]),
        variants,
        len(weapons) + len(config.held_out),
        config.upgrade_share,
        tuple(GROUPS.index(group_of(doc["weapons"][weapons[i]]["class"])) for i in order),
    )


def adapted_shares(base: Mapping[str, float], margins: Mapping[str, float | None]) -> dict[str, float]:
    """The group shares for the next training steps after a per-class exam: a group whose margin (the stage's pass
    rules against the scripted bot playing the same class, `mapgen.sim.curriculum.StageDeclaration.class_margins`) is
    below the mean margin of the groups, or has no margin, weighs `ADAPT_FACTOR` times its `base` share; the others
    keep theirs; then the shares are scaled to sum to 1. With no margin at all, or all equal, the shares are `base`.
    """
    measured = [m for m in margins.values() if m is not None]
    if not measured:
        return dict(base)
    mean = sum(measured) / len(measured)

    def lags(group: str) -> bool:
        margin = margins.get(group)
        return margin is None or margin < mean

    weights = {group: share * (ADAPT_FACTOR if lags(group) else 1.0) for group, share in base.items()}
    total = sum(weights.values())
    return {group: weight / total for group, weight in weights.items()}


def draw(key: jax.Array, drawn: Pool, shares: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """The catalogue row (a pool weapon, or an upgraded form of one: `Pool.variants`) and the factors
    (`FACTOR_NAMES` order) for one episode key. `shares` (`GROUPS` order) replaces the pool's own group shares."""
    k_weapon, k_factors = jax.random.split(key)
    logits = jnp.log(jnp.asarray(drawn.chances, dtype=jnp.float32)) if shares is None else drawn.logits_for(shares)
    index = jax.random.categorical(k_weapon, logits)
    if drawn.variants:
        # The upgrade comes from its own stream of the key, so the weapon and the factors stay as they were.
        k_up, k_pick = jax.random.split(jax.random.fold_in(key, 2))
        table = jnp.asarray(drawn.variant_table())[index]
        count = jnp.sum(table >= 0)
        pick = jnp.minimum(jnp.floor(jax.random.uniform(k_pick) * count).astype(jnp.int32), jnp.maximum(count - 1, 0))
        upgraded = (count > 0) & (jax.random.uniform(k_up) < drawn.upgrade_share)
        index = jnp.where(upgraded, table[pick], index)
    low, high = drawn.perturbation
    factors = jax.random.uniform(k_factors, (len(FACTOR_NAMES),), minval=low, maxval=high)
    return index, factors


def draw_pair(
    key: jax.Array, drawn: Pool, shares: jax.Array | None = None
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """The learner's draw and the target's, each on its own key stream of the episode key. `shares` moves the
    learner's draw only: the target's weapon is the opponent, not the practice."""
    k_own, k_target = jax.random.split(key)
    return draw(k_own, drawn, shares), draw(k_target, drawn)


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
