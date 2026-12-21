"""Per-round bullet hits: the hit-group map, the health a round takes, and the NumPy and JAX versions."""

import json
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage as bd
from mapgen.sim import bullet_hits as bh
from mapgen.sim import theater_values as tv
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.core import Batch
from mapgen.sim.engagement import Engagement
from mapgen.sim.guns import GUNS, TUG_TIMES
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map
from tests.sim.support import OPEN_AIR


@pytest.mark.parametrize("theater", ["stock", "tug"])
@pytest.mark.parametrize("stance", bh.STANCES)
def test_the_map_covers_the_measured_area_of_each_hit_group(theater: str, stance: str) -> None:
    document = json.loads((bh.MAP_DIR / bh.THEATER_MAPS[theater]).read_text())
    view = document["stances"][stance][bh.VIEW]
    hit_map = bh.committed_map(theater)
    cells = hit_map.cells[hit_map.stance_index(stance)]
    for i, group in enumerate(bd.HIT_GROUPS):
        assert (cells == i).sum() * hit_map.step**2 == view["area"].get(group, 0.0)


def _cell(hit_map: bh.HitGroupMap, stance: str, group: str) -> tuple[float, float]:
    """The (across, up) position of one cell of `group`."""
    rows, cols = np.nonzero(hit_map.cells[hit_map.stance_index(stance)] == bd.HIT_GROUPS.index(group))
    k = len(rows) // 2
    return hit_map.left + hit_map.step * cols[k], hit_map.bottom + hit_map.step * rows[k]


def _one_round(weapon: str, stance: str, across: float, up: float, distance: float) -> tuple[int, float]:
    hit_map = bh.committed_map("stock")
    table = bh.damage_table([weapon])
    group, lost = bh.round_damage(
        hit_map,
        table,
        shooter=np.array([0]),
        stance=np.array([hit_map.stance_index(stance)]),
        distance=np.array([distance]),
        aim_height=np.array([up]),
        yaw_error=np.array([np.arctan2(across, distance)]),
        pitch_error=np.array([0.0]),
    )
    return int(group[0]), float(lost[0])


@pytest.mark.parametrize("group", bd.HIT_GROUPS)
@pytest.mark.parametrize("stance", ["stand", "crouch"])
def test_a_round_on_a_hit_group_takes_the_read_damage_of_that_group(group: str, stance: str) -> None:
    hit_map = bh.committed_map("stock")
    if not (hit_map.cells[hit_map.stance_index(stance)] == bd.HIT_GROUPS.index(group)).any():
        pytest.skip(f"no {group} cells in the {stance} front view")
    across, up = _cell(hit_map, stance, group)
    found, lost = _one_round("weapon_m16a4", stance, across, up, 2000.0)
    assert bd.HIT_GROUPS[found] == group
    assert lost == bd.health_lost(tv.load(), "weapon_m16a4", group, 2000.0)


def test_a_leg_hit_takes_the_health_the_engine_measured() -> None:
    # The engine measured 63 lost for an M4A1 round in the left leg at 300 units (stock theater).
    hit_map = bh.committed_map("stock")
    across, up = _cell(hit_map, "stand", "leftleg")
    assert _one_round("weapon_m4a1", "stand", across, up, 300.0) == (bd.HIT_GROUPS.index("leftleg"), 63.0)


def test_a_round_above_the_head_misses_and_takes_nothing() -> None:
    hit_map = bh.committed_map("stock")
    top = hit_map.bottom + hit_map.step * (hit_map.cells.shape[1] + 2)
    assert _one_round("weapon_m4a1", "stand", 0.0, top, 300.0) == (bh.MISS, 0.0)


def test_a_weapon_without_a_damage_curve_is_refused() -> None:
    with pytest.raises(ValueError, match="no damage curve"):
        bh.damage_table(["weapon_not_in_the_theater"])


def test_numpy_and_jax_give_the_same_groups_and_damage() -> None:
    hit_map = bh.committed_map("stock")
    weapons = ["weapon_m4a1", "weapon_akm", "weapon_mp5", "weapon_m16a4"]
    table = bh.damage_table(weapons)
    rng = np.random.default_rng(7)
    n = 4000
    args: dict[str, Any] = {
        "shooter": rng.integers(0, len(weapons), n).astype(np.int32),
        "stance": rng.integers(0, len(bh.STANCES), n).astype(np.int32),
        # Odd distances and offsets keep the points off the cell borders, where float32 and float64 could
        # round to different cells.
        "distance": rng.uniform(50.0, 12000.0, n),
        "aim_height": rng.integers(0, 36, n) * 2.0 + 0.3,
        "yaw_error": rng.normal(0.0, 0.004, n),
        "pitch_error": np.zeros(n),
    }
    group, lost = bh.round_damage(hit_map, table, **args)
    f = jnp.float32
    jgroup, jlost = bh.jax_round_damage(
        jnp.asarray(hit_map.cells),
        left=hit_map.left,
        bottom=hit_map.bottom,
        step=hit_map.step,
        distances=jnp.asarray(table.distances, f),
        damages=jnp.asarray(table.damages, f),
        factors=jnp.asarray(table.factors, f),
        **{k: jnp.asarray(v, f if v.dtype.kind == "f" else jnp.int32) for k, v in args.items()},
    )
    assert (group != bh.MISS).sum() > n // 10
    np.testing.assert_array_equal(np.asarray(jgroup), group)
    assert np.abs(np.asarray(jlost) - lost).max() <= 1.0
    assert (np.asarray(jlost) == lost).mean() > 0.99


def _bullet_duel(seed: int = 3, aim: str = "leftleg") -> list[tuple[bytes, bytes]]:
    """Two M4A1s at the ends of a corridor with the bullet-damage switch on and the kill rate at 0: every
    death is from read bullet damage. Both aim at `aim`. Gives (health, alive) bytes of each tick of round 0."""

    gun = GUNS["weapon_m4a1"]
    engagement = JaxEngagement(
        ["rifle", "rifle"],
        reactions=[0.1, 0.1],
        rate_scales=[0.0, 0.0],
        guns=[gun, gun],
        bullet_weapons=["weapon_m4a1", "weapon_m4a1"],
    )
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = JaxBatch(
        corridor_map(), agents, seed=seed, rounds=2, time_limit=20.0, hooks=(engagement,), ends_on_arrival=False
    )
    batch.hook_state[0]["aim_group"] = np.full((2, 2), bd.HIT_GROUPS.index(aim), np.int32)
    seen = []
    for _ in range(60):
        batch.step()
        seen.append((np.asarray(batch.health)[0].tobytes(), np.asarray(batch.alive)[0].tobytes()))
    return seen


def test_with_the_switch_on_rounds_lower_health_and_a_target_dies_at_zero() -> None:
    seen = _bullet_duel()
    healths = [np.frombuffer(h, np.float32) for h, _ in seen]
    alive = [np.frombuffer(a, np.bool_) for _, a in seen]
    partial = [h for h in healths if ((h > 0) & (h < 100)).any()]
    assert partial, "some hit leaves health between 0 and 100"
    assert any(not a.all() for a in alive), "someone dies from bullet damage with the kill rate at 0"
    for h, a in zip(healths, alive, strict=True):
        assert np.array_equal(a, h > 0)
        assert ((h >= 0) & (h <= 100)).all()


def test_with_the_switch_on_the_same_seed_gives_the_same_bytes() -> None:
    assert _bullet_duel(5) == _bullet_duel(5)


def _numpy_duel(seed: int) -> list[bytes]:
    """The NumPy core's duel of `_bullet_duel`, with the switch on and the kill rate at 0."""

    cycle = GUNS["weapon_m4a1"].cycle
    assert cycle is not None
    engagement = Engagement(["rifle", "rifle"], bullet_weapons=["weapon_m4a1"] * 2, cycles=[cycle, cycle])
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    batch = Batch(
        corridor_map(),
        agents,
        seed=seed,
        rounds=2,
        time_limit=20.0,
        hooks=(engagement,),
        ends_on_arrival=False,
        mesh=OPEN_AIR,
    )
    seen = []
    for _ in range(60):
        batch.step()
        seen.append(batch.health[0].tobytes())
    return seen


def test_the_numpy_core_with_the_switch_on_takes_read_health_and_kills_at_zero() -> None:
    seen = [np.frombuffer(h) for h in _numpy_duel(3)]
    assert all(((h >= 0) & (h <= 100)).all() for h in seen)
    assert any((h == 0).any() for h in seen)
    assert _numpy_duel(4) == _numpy_duel(4)


_TUG_ONLY_BOLT_AND_PUMP = (
    "weapon_doi2ins_m1897",
    "weapon_enfield",
    "weapon_gol",
    "weapon_kar98",
    "weapon_ksg",
    "weapon_m1014",
    "weapon_m500",
    "weapon_nova",
    "weapon_remingtonmsr",
    "weapon_spas12",
)


@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_every_weapon_of_the_gun_table_has_a_damage_curve_and_hit_group_factors(theater: str) -> None:
    weapons = sorted(GUNS)
    if theater == "stock":
        # The stock theater has no definition of the TUG-only weapons.
        values = tv.load()
        held_out = [w for w in weapons if not bd.ammo_curve(values, w, "stock")]
        # The 45 weapons with TUG times and the bolt and pump weapons of the tuple exist only in the TUG theater.
        assert set(_TUG_ONLY_BOLT_AND_PUMP) <= set(held_out)
        assert len(held_out) == 45 + len(_TUG_ONLY_BOLT_AND_PUMP)
        weapons = [w for w in weapons if w not in held_out]
    table = bh.damage_table(weapons, theater)
    assert (table.damages > 0).all()
    assert (table.factors > 0).all()


@pytest.mark.parametrize("theater", ["stock", "tug"])
def test_every_weapon_with_tug_times_has_a_damage_curve_in_the_theater_values(theater: str) -> None:
    values = tv.load()
    missing = [w for w in sorted(TUG_TIMES) if not bd.ammo_curve(values, w, theater)]
    # The stock theater lacks the TUG-only weapons and nothing else.
    assert len(missing) == (45 if theater == "stock" else 0)
    assert set(TUG_TIMES) <= set(tv.GUN_WEAPONS)


@pytest.mark.parametrize("weapon", ["weapon_m9", "weapon_makarov"])
def test_class_kit_pistols_have_stock_damage_rows(weapon: str) -> None:
    values = tv.load()
    assert bd.ammo_curve(values, weapon, "stock") == [(1.0, 60.0), (100.0, 60.0), (5000.0, 32.0)]
    assert bd.hit(values, weapon, "head", 50.0).ammo_factor == 1.0
    assert bd.hit(values, weapon, "chest", 50.0).ammo_factor == 0.6
    assert bd.hit(values, weapon, "leftleg", 50.0).ammo_factor == 1.3
