"""Armour and the bodies a round went through scale its damage before the cap at full health and the one rounding, at
every level: the health lost is what the engine measured. A launcher's blast ignores armour."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage as bd
from mapgen.sim import bullet_hits, level0loadout, level0weapons, theater_values
from mapgen.sim.armour import group_factor
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import hit_model, landing_damage
from tests.sim.test_bullet_damage import MEASURED_ARMOURED_LOSS

MEASURED = pytest.mark.parametrize("measured", MEASURED_ARMOURED_LOSS)
Measured = tuple[str, str, str, float, int]  # weapon, armour, hit group, distance, health lost
CHEST = bd.HIT_GROUPS.index("chest")


def _off_chest(group: str, distance: float) -> tuple[float, float]:
    """The turn (yaw, pitch, degrees) from the middle of the chest of a standing TUG target to a cell of `group`."""
    hit_map = bullet_hits.committed_map("tug")
    rows, cols = np.nonzero(hit_map.cells[hit_map.stance_index("stand")] == bd.HIT_GROUPS.index(group))
    k = len(rows) // 2
    across, up = hit_map.left + hit_map.step * cols[k], hit_map.bottom + hit_map.step * rows[k]
    rise = up - hit_map.middle("stand", "chest")
    return math.degrees(math.atan2(across, distance)), math.degrees(math.atan2(rise, distance))


@MEASURED
def test_level_0_takes_the_measured_health_in_armour(measured: Measured) -> None:
    weapon, armour, group, distance, lost = measured
    model = hit_model(weapon, theater="tug", armour=armour)
    landed = np.asarray(landing_damage(model, *_off_chest(group, distance), distance))
    assert landed.tolist() == [bd.HIT_GROUPS.index(group), lost]


def _fire(weapon: str, armour: list[str], turn: tuple[float, float], distance: float, *, bodies: bool) -> list[float]:
    """The health each agent loses when agent 0 fires one round at agent 1, with the others 100 units further each."""
    count = len(armour)
    bullets = BulletHits([weapon] * count, [0.1] * count, theater="tug")
    none = jnp.full((count - 1, 2), jnp.nan)
    places = jnp.asarray([[0.0, 0.0, 0.0], *([distance + 100.0 * i, 0.0, 0.0] for i in range(count - 1))], jnp.float32)
    lost, _, _ = bullets.tick(
        key=jax.random.key(0),
        shots=jnp.asarray([1] + [0] * (count - 1), jnp.int32),
        target=jnp.asarray([1] + [0] * (count - 1), jnp.int32),
        distance=jnp.full(count, distance),
        stance=jnp.zeros(count, jnp.int32),
        aim_group=jnp.full(count, CHEST, jnp.int32),
        spread_tan=jnp.zeros(count),
        view_error=jnp.concatenate([jnp.radians(jnp.asarray([turn])), none]),
        armour=jnp.asarray([[group_factor(a, g) for g in bd.HIT_GROUPS] for a in armour], jnp.float32),
        positions=places if bodies else None,
        bodies=jnp.asarray([[i > 0 for i in range(count)]] + [[False] * count] * (count - 1)) if bodies else None,
    )
    return np.asarray(lost).tolist()


@pytest.mark.parametrize("bodies", [False, True])
@MEASURED
def test_levels_1_and_2_take_the_measured_health_in_armour(measured: Measured, bodies: bool) -> None:
    weapon, armour, group, distance, lost = measured
    assert _fire(weapon, ["none", armour], _off_chest(group, distance), distance, bodies=bodies) == [0.0, lost]


def test_the_second_body_in_heavy_armour_loses_the_scaled_damage_of_the_whole_round() -> None:
    # TUG m40a1 at 300 and 400 units, chest, by hand. A body costs 35 x 16 = 560 of the round's power (1100 near, 600
    # at 20000 units: 1090 left at 400 before the use), and the penetration damage curve ends at 0.1 (at 200 and more).
    # So the bare first body loses all its health and a bare second one the damage D x 0.1 x 3 (chest), rounded once.
    curve = bd.curve_damage(bd.ammo_curve(theater_values.load(), "weapon_m40a1", "tug"), 400.0)
    bare = math.floor(curve * 3.0 * 0.1 + 0.5)
    heavy = math.floor(curve * 3.0 * 0.1 * 0.1 + 0.5)
    first, second = _fire("weapon_m40a1", ["none", "none", "none"], (0.0, 0.0), 300.0, bodies=True)[1:]
    assert (first, second) == (100.0, bare)
    assert bare > 10
    assert _fire("weapon_m40a1", ["none", "none", "ins_heavy_armor"], (0.0, 0.0), 300.0, bodies=True)[2] == heavy


@pytest.mark.parametrize("armour", level0loadout.ARMOUR_ITEMS)
@pytest.mark.parametrize("weapon", ["weapon_m249", "weapon_akm"])
def test_the_weapon_input_holds_the_health_the_engine_rule_gives(weapon: str, armour: str) -> None:
    index = level0weapons.catalogue_index(weapon)
    factors = level0weapons.armour_factors((armour,))[0]
    for group in ("head", "chest", "stomach"):
        for distance in (300.0, 3000.0):
            expected = bd.health_lost(
                theater_values.load(), weapon, group, distance, armour=None if armour == "none" else armour
            )
            assert float(level0weapons.hit_lost(index, 1.0, group, distance, factors)) == expected


def test_a_launcher_round_takes_the_same_health_in_every_armour_and_reads_so() -> None:
    model = hit_model("weapon_m4a1", theater="tug", armours=level0loadout.ARMOUR_ITEMS)
    distances, damages, factors, _ = level0weapons.launcher_hit_rows(
        [170.0, 60.0], model.distances, model.damages, model.factors, jnp.ones(1, jnp.int32)
    )
    model = model._replace(
        distances=distances,
        damages=damages,
        factors=factors,
        max_ranges=None,
        armour_acts=jnp.asarray([True, False, False]),
    )
    for row, blast in ((1, 100.0), (2, 60.0)):
        lost = [
            float(landing_damage(model._replace(shooter=jnp.int32(row), armour=worn), 0.0, 0.0, 300.0)[1])
            for worn in model.armours
        ]
        assert lost == [blast] * len(level0loadout.ARMOUR_ITEMS)
    rifle = [
        float(landing_damage(model._replace(shooter=jnp.int32(0), armour=worn), 0.0, 0.0, 300.0)[1])
        for worn in model.armours
    ]
    # Light armour takes nothing off a round that is still worth a full health behind it.
    assert rifle[0] == rifle[1] == 100.0 > rifle[2]
    columns = [c for c in level0loadout.played_columns("full", drawn=True) if "damage_chest" in c]
    read = np.asarray(level0weapons.launcher_vector(60.0, tuple(columns)))
    assert read[read != 0].tolist() == pytest.approx([0.2] * int((read != 0).sum()))
    assert (read != 0).any()
