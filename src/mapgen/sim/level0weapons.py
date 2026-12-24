"""The drawn, perturbed gun a level-0 episode plays, and the stat vector the learner reads of it.

With `Level0Config.weapon_draw`, each episode draws its learner's weapon and its target's weapon from the pool of
`mapgen.sim.level0draw` (the shares and the held-out set), each on its own stream of the episode key, together
with a factor in U(0.9, 1.1) for each continuous stat (`level0draw.FACTOR_NAMES`).

The tables have this layout. `catalogue()` holds one row for each weapon of the pool, built from the stat table
(`weapon_stats.gun` for the gun, `level0recoil.table_of` over the table's values for the recoil, the ammo's damage
curve and hit-group factors for the hit model). They are host constants. Each episode then gets its own one-row
gun table (`episode_guns`) and its own recoil table (`episode_recoil`): the catalogue row of its weapon with the
factors applied. These are per-episode leaves of `Level0State` (a leading batch axis), so the step reads them
exactly as it reads the one shared row without a draw. The hit model stays shared, with a row for each pool weapon;
the episode picks its row by index and scales the uncapped damage of a hit by its damage factor
(before the cap at full health).

The stat vector (`own_vector`) is computed from the same catalogue row and the same factors, in the same order and
with the same rounding (`jnp.round`, halves to even, as Python's `round` in `level0draw.apply_factors`), so the
simulator and the input see the same perturbed stats.
"""

from __future__ import annotations

from functools import cache
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import armour as armour_values
from mapgen.sim import bullet_damage, gunaim, kit_values, level0draw, level0recoil, weapon_stats
from mapgen.sim.bullet_hits import interp
from mapgen.sim.guns import BIPOD_TIMES, whole_ticks
from mapgen.sim.jaxguns import GunTables, gun_list, gun_tables

# What the stat vector of an episode's weapon describes with the draw on: the drawn, perturbed gun, which starts
# unracked and waits its rack time (`gun_start`).
WEAPON_DRAW: Final = "drawn_gun_racked"
PISTOL_CLASS: Final = "pistol"
# The continuous columns the episode's gun plays: each is scaled by its factor in the simulator.
_COUNT_NAMES: Final = tuple(sorted(level0draw.COUNTS))
_CONTINUOUS_NAMES: Final = tuple(name for name, _ in weapon_stats.CONTINUOUS)


class Catalogue(NamedTuple):
    """The pool's weapons, then the held-out ones, as host tables, one row each (`catalogue_weapons` order)."""

    guns: GunTables
    cycle_measured: Any  # K: the gun's fire cycle is a measured time, which is not rounded to ticks
    spares: Any  # K: the spare magazines each weapon starts with
    recoil: level0recoil.RecoilTable  # each field with a leading K axis; no carried-weight curves
    raw: Any  # K x C: the continuous values (`weapon_stats.CONTINUOUS` order) before scaling
    base: Any  # K x L: the unperturbed stat vector (`weapon_stats.vector`), for the flags and the class
    distances: Any  # K x P: the ammo's damage curve
    damages: Any  # K x P
    factors: Any  # K x G: the ammo's and the player's hit-group factors, multiplied
    pellets: Any  # K: the pellets of one round, the ammo's ``bulletcount`` (1 for a bullet)


@cache
def pool() -> level0draw.Pool:
    """The weapons an episode may draw, with the chance of each."""
    # The first call may come while a reset is traced; the upgrade scan reads plain numbers.
    with jax.ensure_compile_time_eval():
        return level0draw.pool(weapon_stats.load())


def held_out() -> tuple[str, ...]:
    """The weapons the training draw never plays, in the order of their exams."""
    return tuple(level0draw.DrawConfig().held_out)


@cache
def second_guns() -> tuple[str, ...]:
    """The guns an episode may carry besides its drawn one (`Level0Config.switch_share`): the pistols of the stat
    table, sorted by name."""
    return tuple(sorted(w for w, row in weapon_stats.load()["weapons"].items() if row["class"] == PISTOL_CLASS))


def catalogue_weapons() -> tuple[str, ...]:
    """The catalogue's rows: the pool's weapons, then the held-out ones (never drawn; only an exam plays them), then
    the upgraded forms of pool weapons (`catalogue_upgrades` gives each one's upgrade; here, its bare weapon), then the
    second guns (`second_guns`), which no episode starts with in hand."""
    return (*pool().weapons, *held_out(), *(w for w, _ in pool().variants), *second_guns())


def catalogue_upgrades() -> tuple[tuple[str, ...], ...]:
    """The upgrades each row of `catalogue_weapons` plays: none for a bare weapon, one for an upgraded form."""
    bare = len(pool().weapons) + len(held_out())
    return ((),) * bare + tuple((u,) for _, u in pool().variants) + ((),) * len(second_guns())


def catalogue_index(weapon: str) -> int:
    """The row of `weapon` in the catalogue; raises ValueError for a weapon it does not hold."""
    return catalogue_weapons().index(weapon)


@cache
def catalogue_weights() -> tuple[float, ...]:
    """The weight that a player with the weapon of each catalogue row carries."""
    kit = kit_values.load()
    return tuple(kit_values.carried_weight(kit, weapon) for weapon in catalogue_weapons())


def _curve(doc: dict[str, Any], weapon: str) -> tuple[list[tuple[float, float]], list[float]]:
    ammo = doc["ammo"][doc["weapons"][weapon]["ammo"]]
    points = sorted((float(k[len("damage/") :]), float(v)) for k, v in ammo.items() if k[len("damage/") :].isdigit())
    if not points:
        raise ValueError(f"the stat table holds no damage curve for {weapon}")
    groups = [
        float(ammo[f"damagehitgroups/hitgroup_{g}"]) * float(doc["player"][f"damage/damagehitgroups/hitgroup_{g}"])
        for g in bullet_damage.HIT_GROUPS
    ]
    return points, groups


@cache
def catalogue() -> Catalogue:
    """The tables of every pool weapon, built once from the stat table."""
    # The first call may come while a reset is traced; the tables are constants, so build them as plain numbers.
    with jax.ensure_compile_time_eval():
        return _catalogue()


def _catalogue() -> Catalogue:
    doc = weapon_stats.load()
    weapons = catalogue_weapons()
    configs = [weapon_stats.configure(doc, w, u) for w, u in zip(weapons, catalogue_upgrades(), strict=True)]
    guns = [weapon_stats.gun(doc, c) for c in configs]
    # No `fits`, as in `level0guns.mixed`.
    tables = gun_tables(guns)._replace(fits=None)
    # Room for the most spare magazines a factor can give.
    high = level0draw.DrawConfig().perturbation[1]
    slots = max(int(np.ceil(int(g.spares or 0) * high)) for g in guns if not g.round_by_round) + 1
    mags = np.zeros((len(guns), slots), np.int32)
    mags[:, : tables.start_mags.shape[1]] = np.asarray(tables.start_mags)
    tables = tables._replace(start_mags=jnp.asarray(mags))
    # Forms of a weapon with the same recoil share one table: each new one costs many small arrays.
    tables_of: dict[Any, level0recoil.RecoilTable] = {}
    recoils = []
    for config, gun in zip(configs, guns, strict=True):
        values = weapon_stats.fitted_values(doc, config)
        bipod = level0recoil.has_bipod(config.weapon, config.upgrades)
        form = (config.weapon, gun.cycle, bipod, repr(sorted(values.items())))
        if form not in tables_of:
            kit = {"weapons": {config.weapon: {k: {"value": v} for k, v in values.items()}}}
            tables_of[form] = level0recoil.table_of(config.weapon, kit, cycle=gun.cycle, upgrades=config.upgrades)
        recoils.append(tables_of[form])
    recoil = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x, jnp.float32) for x in xs]), *recoils)
    aims = jax.tree.map(
        lambda *xs: jnp.asarray(np.stack(xs)), *(gunaim.table_of(c.weapon, c.upgrades) for c in configs)
    )
    curves = [_curve(doc, w) for w in weapons]
    longest = max(len(points) for points, _ in curves)
    padded = [points + [points[-1]] * (longest - len(points)) for points, _ in curves]
    return Catalogue(
        guns=tables,
        cycle_measured=np.asarray([g.cycle_measured for g in guns]),
        spares=np.asarray([int(g.spares or 0) for g in guns], np.int32),
        recoil=recoil._replace(aim=aims),
        raw=np.asarray(
            [[values[n] for n in _CONTINUOUS_NAMES] for values in (weapon_stats.raw_values(doc, c) for c in configs)],
            np.float32,
        ),
        base=np.stack([weapon_stats.vector(doc, w, u) for w, u in zip(weapons, catalogue_upgrades(), strict=True)]),
        distances=np.asarray([[d for d, _ in c] for c in padded], np.float32),
        damages=np.asarray([[v for _, v in c] for c in padded], np.float32),
        factors=np.asarray([groups for _, groups in curves], np.float32),
        pellets=np.asarray([weapon_stats.pellets_of(doc, c.ammo) for c in configs], np.int32),
    )


def _factor(factors: Any, name: str) -> Any:
    return factors[level0draw.FACTOR_NAMES.index(level0draw.factor_name(name))]


def perturbed_raw(index: Any, factors: Any) -> Any:
    """The perturbed continuous values (C, `weapon_stats.CONTINUOUS` order) of pool weapon `index`: each raw
    value times its factor, the counts rounded half to even and kept at 1 or more when they were above 0."""
    raw = jnp.asarray(catalogue().raw)[index]
    picks = jnp.asarray([level0draw.FACTOR_NAMES.index(level0draw.factor_name(n)) for n in _CONTINUOUS_NAMES])
    scaled = raw * factors[picks]
    is_count = jnp.asarray([n in level0draw.COUNTS for n in _CONTINUOUS_NAMES])
    counted = jnp.where(raw > 0, jnp.maximum(1.0, jnp.round(scaled)), 0.0)
    return jnp.where(is_count, counted, scaled)


def _raw(values: Any, name: str) -> Any:
    return values[_CONTINUOUS_NAMES.index(name)]


def episode_guns(index: Any, factors: Any) -> GunTables:
    """The one-row gun table of an episode that drew pool weapon `index` with `factors`: the fire cycle, the
    magazine, the spare magazines, the two reloads (a round-by-round gun's loading times) and the rack time scaled,
    the counts as `perturbed_raw` rounds them. The scaled fire cycle and burst delay play in whole server ticks, as
    `mapgen.sim.guns.Gun.played_cycle` has them; a measured cycle stays as it is scaled."""
    cat = catalogue()
    row: GunTables = jax.tree.map(lambda a: jnp.asarray(a)[index][None], cat.guns)
    values = perturbed_raw(index, factors)
    magazine = _raw(values, "magazine").astype(jnp.int32)
    spares = _raw(values, "spare_magazines").astype(jnp.int32)
    slots = row.start_mags.shape[1]
    mags = jnp.where(jnp.arange(slots) < spares, magazine, 0).astype(jnp.int32)
    empty, tactical = _raw(values, "reload_empty"), _raw(values, "reload_tactical")
    # A round-by-round gun's loose rounds are not perturbed. Its loading times scale together so that loading the
    # perturbed tube takes the perturbed tactical reload, and an empty load the perturbed empty reload (the two
    # values of the stat vector); a fire press stops the load after the same scaled time.
    by_round = row.by_round[0]
    # Values of the whole load, as `weapon_stats` counts them: a gun whose start phase loads a round takes one step
    # less with a round in the chamber than from empty.
    ahead = row.start_loads[0].astype(jnp.float32)
    unscaled = row.first_round[0] + row.per_round[0] * (magazine - 1 - ahead) + row.finish[0]
    raw = jnp.asarray(cat.raw)[index]
    # How much longer than the gun's own the two reloads are. A clip takes the times of a magazine.
    longer = tactical / jnp.maximum(_raw(raw, "reload_tactical"), 1e-6)
    dry_longer = empty / jnp.maximum(_raw(raw, "reload_empty"), 1e-6)
    by_clip = row.clip_load[0] > 0
    scale = jnp.where(by_round, tactical / jnp.maximum(unscaled, 1e-6), 1.0)
    scale = jnp.where(by_clip, longer, scale)
    chamber = jnp.maximum(empty - tactical - ahead * row.per_round[0] * scale, 0.0)
    chamber = jnp.where(row.chamber_time[0] > 0, chamber, 0.0)
    # The rest of a magazine reload's animation is as much faster as the reload.
    gap = tactical / jnp.maximum(row.tactical[0], 1e-6)
    empty_gap = empty / jnp.maximum(row.empty[0], 1e-6)
    cycle = _raw(values, "fire_cycle")
    by_name = {"empty": dry_longer, "empty_fire_gap": dry_longer}
    bipod = jnp.stack([by_name.get(name, longer) for name in BIPOD_TIMES])
    return row._replace(
        cycle=jnp.where(jnp.asarray(cat.cycle_measured)[index], cycle, whole_ticks(cycle))[None],
        magazine=magazine[None],
        start_rounds=(row.start_rounds - row.magazine) + magazine,
        empty=jnp.where(by_clip, row.empty[0] * dry_longer, empty)[None],
        tactical=jnp.where(by_clip, row.tactical[0] * longer, tactical)[None],
        near_empty=(row.near_empty[0] * longer)[None],
        near_fire_gap=(row.near_fire_gap[0] * longer)[None],
        low_ammo=jnp.where(row.low_ammo[0] >= 0, _raw(values, "low_ammo").astype(jnp.int32), -1)[None],
        clip_load=jnp.where(row.clip_whole[0], row.clip_load[0], jnp.where(by_clip, magazine, 0))[None],
        clip_next=(row.clip_next[0] * dry_longer)[None],
        bipod=row.bipod * bipod,
        first_round=(row.first_round[0] * scale)[None],
        per_round=(row.per_round[0] * scale)[None],
        chamber_time=jnp.where(by_round, chamber, row.chamber_time[0])[None],
        interrupt=(row.interrupt[0] * scale)[None],
        finish=(row.finish[0] * scale)[None],
        reload_fire_gap=(row.reload_fire_gap[0] * jnp.where(by_clip, longer, jnp.where(by_round, 0.0, gap)))[None],
        empty_fire_gap=(row.empty_fire_gap[0] * jnp.where(by_clip, dry_longer, jnp.where(by_round, 0.0, empty_gap)))[
            None
        ],
        rack=_raw(values, "rack")[None],
        burst_rounds=_raw(values, "cycling_burst_count").astype(jnp.int32)[None],
        burst_delay=whole_ticks(_raw(values, "cycling_burst_delay"))[None],
        start_mags=jnp.where(by_round, row.start_mags[0], mags)[None],
    )


def episode_recoil(index: Any, factors: Any, gun_aim: bool = False) -> level0recoil.RecoilTable:
    """The recoil table of an episode that drew pool weapon `index` with `factors`: each recoil value and the
    spread times its factor (a range's two ends share one), and the perturbed fire cycle."""
    row: level0recoil.RecoilTable = jax.tree.map(
        lambda a: a[index], catalogue().recoil if gun_aim else catalogue().recoil._replace(aim=None)
    )
    values = perturbed_raw(index, factors)
    f = jnp.float32
    return row._replace(
        vertical=jnp.stack([_raw(values, "recoil_vertical_lo"), _raw(values, "recoil_vertical_hi")]).astype(f),
        lateral=jnp.stack([_raw(values, "recoil_lateral_lo"), _raw(values, "recoil_lateral_hi")]).astype(f),
        aim_punch=jnp.stack([_raw(values, "recoil_aim_punch_lo"), _raw(values, "recoil_aim_punch_hi")]).astype(f),
        additive_factor=_raw(values, "recoil_additive_factor").astype(f),
        rest_rate=_raw(values, "recoil_rest_rate").astype(f),
        rest_add=_raw(values, "recoil_rest_per_shot").astype(f),
        rest_delay=_raw(values, "recoil_rest_delay").astype(f),
        reset_time=_raw(values, "recoil_reset_time").astype(f),
        spread=_raw(values, "spread").astype(f),
        cycle=whole_ticks(_raw(values, "fire_cycle")).astype(f),
    )


def armour_factors(items: tuple[str, ...]) -> np.ndarray:
    """The hit-group damage factors (N x G) of each armour item of `items` ("none": no armour)."""
    return np.asarray([[armour_values.group_factor(a, g) for g in bullet_damage.HIT_GROUPS] for a in items], np.float32)


def hit_lost(index: Any, damage_factor: Any, group: str, distance: Any, armour: Any) -> Any:
    """Health one round of pool weapon `index` takes in hit group `group` at `distance`, as the hit model lands
    it (`mapgen.sim.bullet_damage.health_taken`): the curve times the hit-group, damage and armour (`armour`: G)
    factors, then capped at full health and rounded."""
    cat = catalogue()
    g = bullet_damage.HIT_GROUPS.index(group)
    curve = interp(distance, jnp.asarray(cat.distances)[index], jnp.asarray(cat.damages)[index])
    lost = bullet_damage.health_taken(curve * jnp.asarray(cat.factors)[index, g] * damage_factor * armour[g], jnp)
    return jnp.where(distance > jnp.asarray(cat.guns.cutoff)[index], 0.0, lost)


def own_vector(index: Any, factors: Any, played: tuple[str, ...], armours: tuple[str, ...]) -> Any:
    """The stat vector (`weapon_stats.LAYOUT`) the learner reads of its drawn weapon: the class and flags of pool
    weapon `index`, its continuous values perturbed by `factors` and scaled, and the damage the hit model lands for
    it against each armour class of `armours` (none, light, heavy). Columns not in `played` read 0."""
    layout = list(weapon_stats.LAYOUT)
    vec = jnp.asarray(catalogue().base)[index]
    values = perturbed_raw(index, factors)
    for i, (name, kind) in enumerate(weapon_stats.CONTINUOUS):
        _, lo, hi = weapon_stats.scaled_bounds(name)
        x = jnp.log1p(jnp.maximum(values[i], 0.0)) if kind == "log1p" else values[i]
        vec = vec.at[layout.index(name)].set(2.0 * (x - lo) / (hi - lo) - 1.0)
    table = armour_factors(armours)
    damage = _factor(factors, "damage")
    vec = _with_damage(vec, lambda group, distance, a: hit_lost(index, damage, group, distance, jnp.asarray(table[a])))
    mask = jnp.asarray(np.isin(np.asarray(layout), played))
    return jnp.where(mask, vec, 0.0).astype(jnp.float32)


def _with_damage(vec: Any, lost: Any) -> Any:
    """`vec` with its damage columns set from `lost(group, distance, armour index)`, the health one round takes."""
    layout = list(weapon_stats.LAYOUT)
    for a, (name, _) in enumerate(weapon_stats.ARMOUR_ITEMS):
        for distance in weapon_stats.DAMAGE_RANGES:
            vec = vec.at[layout.index(f"damage_chest_{name}_{distance}")].set(
                _scaled_damage(lost("chest", float(distance), a))
            )
    for distance in weapon_stats.HEAD_RANGES:
        vec = vec.at[layout.index(f"damage_head_{distance}")].set(_scaled_damage(lost("head", float(distance), 0)))
    return vec


def launcher_vector(blast: Any, played: tuple[str, ...]) -> Any:
    """The stat vector the learner reads of a launcher it plays: every column 0 but the damage ones, which hold the
    health a round that lands takes (`blast`, the same in every armour: a blast ignores it). The launcher has no class,
    flags or cycle in the weapon stat vector. Columns not in `played` read 0."""
    layout = list(weapon_stats.LAYOUT)
    taken = bullet_damage.health_taken(blast, jnp)
    vec = _with_damage(jnp.zeros(len(layout), jnp.float32), lambda _group, _distance, _armour: taken)
    mask = jnp.asarray(np.isin(np.asarray(layout), played))
    return jnp.where(mask, vec, 0.0).astype(jnp.float32)


def launcher_hit_rows(blasts: Any, distances: Any, damages: Any, factors: Any, pellets: Any) -> tuple[Any, ...]:
    """The catalogue's damage tables (`distances`, `damages`, `factors`, `pellets`) with one row more for each launcher
    round of `blasts` (its detonation damage, the same at every range and in every hit group, one pellet)."""
    count = len(blasts)
    wide = distances.shape[1]
    return (
        jnp.concatenate([distances, jnp.broadcast_to(distances[:1], (count, wide))]),
        jnp.concatenate([damages, jnp.broadcast_to(jnp.asarray(blasts, jnp.float32)[:, None], (count, wide))]),
        jnp.concatenate([factors, jnp.ones((count, factors.shape[1]), jnp.float32)]),
        jnp.concatenate([pellets, jnp.ones(count, pellets.dtype)]),
    )


def _scaled_damage(lost: Any) -> Any:
    return jnp.minimum(lost, bullet_damage.FULL_HEALTH) / bullet_damage.FULL_HEALTH * 2 - 1


def draw_second(key: jax.Array, batch: int, share: float) -> tuple[Any, Any]:
    """Which episodes carry a second gun (a `share` of them) and the catalogue row of each episode's, drawn evenly."""
    k_carry, k_row = jax.random.split(key)
    first = len(catalogue_weapons()) - len(second_guns())
    rows = first + jax.random.randint(k_row, (batch,), 0, len(second_guns()))
    return jax.random.uniform(k_carry, (batch,)) < share, rows


def with_second(tables: GunTables, second: GunTables, g: dict[str, Any], carried: Any) -> tuple[GunTables, Any]:
    """One episode's gun table and state with its second gun: a table of two rows, and the list of the guns the bot
    carries (`mapgen.sim.jaxguns.gun_list`), the drawn gun in hand. A bot without a second gun (`carried` false) has an
    empty place there."""
    both: GunTables = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), tables, second)
    rows = jnp.stack([jnp.int32(0), jnp.where(carried, 1, -1).astype(jnp.int32)])[None]
    return both, {**g, **gun_list(both, rows)}


def draws(key: jax.Array, batch: int, shares: jax.Array | None = None) -> tuple[tuple[Any, Any], tuple[Any, Any]]:
    """Each episode's (weapon index, factors) for the learner and for the target, from `batch` keys of `key`.
    `shares` (`level0draw.GROUPS` order) replaces the pool's group shares for the learner's draw."""
    return jax.vmap(lambda k: level0draw.draw_pair(k, pool(), shares))(jax.random.split(key, batch))


def class_members(group: str) -> tuple[str, ...]:
    """The pool's weapons of share group `group` (`level0draw.GROUPS`), sorted by name; raises ValueError for a
    group the pool has no weapon of."""
    doc = weapon_stats.load()
    members = tuple(w for w in pool().weapons if level0draw.group_of(doc["weapons"][w]["class"]) == group)
    if not members:
        raise ValueError(f"no drawable weapon of group {group!r}; the groups are {list(level0draw.GROUPS)}")
    return members


def class_rack_seconds(group: str) -> float:
    """The mean unperturbed rack time of the weapons of `group`."""
    names = pool().weapons
    rack = np.asarray(catalogue().guns.rack, np.float64)
    return float(np.mean([rack[names.index(w)] for w in class_members(group)]))


def mean_rack_seconds() -> float:
    """The rack time an episode waits on average: the pool weapons' rack times weighted by their chances."""
    chances = np.asarray(pool().chances, np.float64)
    rack = np.asarray(catalogue().guns.rack, np.float64)[: len(chances)]
    return float(np.dot(rack, chances))


def rack_seconds(weapon: str) -> float:
    """The unperturbed rack time of catalogue weapon `weapon`."""
    return float(np.asarray(catalogue().guns.rack, np.float64)[catalogue_index(weapon)])


def gun_start(tables: GunTables) -> dict[str, Any]:
    """The gun state (one agent) of an episode at the start: a full gun and its spare magazines, drawn but not
    racked yet. As after a spawn in `jaxguns`, it fires no sooner than its rack time (`tables`'
    perturbed ``rack``) after the start; holding fire does not shorten the wait, and its end marks the gun
    racked."""
    return {
        "clip": tables.start_rounds,
        "mags": tables.start_mags,
        "wait": tables.rack.astype(jnp.float32),
        "kind": jnp.zeros(1, jnp.int32),
        "reload": jnp.zeros(1, jnp.float32),
        "shots": jnp.zeros(1, jnp.int32),
        "shot_at": jnp.full(1, -1.0, jnp.float32),
        "alive": jnp.ones(1, bool),
        "estimate": tables.start_rounds.astype(jnp.float32),
        "burst": jnp.zeros(1, jnp.int32),
        "kit": jnp.zeros(1, jnp.int32),
        "pending": jnp.full(1, -1, jnp.int32),
        "racked": jnp.zeros(1, bool),
        "queue": jnp.zeros(1, jnp.int32),
        "trigger": jnp.zeros(1, bool),
        "load_stop": jnp.zeros(1, bool),
        "fire_mode": tables.start_mode.astype(jnp.int32),
        "changing": jnp.zeros(1, bool),
        "swing": jnp.zeros(1, jnp.float32),
        "redraw": jnp.zeros(1, jnp.float32),
        "uncocked": jnp.zeros(1, bool),
        "aim_held": jnp.zeros(1, bool),
    }
