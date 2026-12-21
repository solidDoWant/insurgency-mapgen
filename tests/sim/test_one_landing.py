"""A level-1 round lands as a level-0 learner's round does: the same spread disc, pellets and damage."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0recoil as lr
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import hit_model, landing_damage, pellet_sum

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

SHOOTERS = 4000
SPREAD_DEGREES = 2.0
DISTANCES = (300.0, 1200.0, 2400.0)


def _table() -> lr.RecoilTable:
    """A table that holds only the spread: the other fields are not read by `spread_offset`."""
    zero = jnp.zeros(2, jnp.float32)
    one = jnp.float32(0.0)
    fields: dict[str, Any] = dict.fromkeys(lr.RecoilTable._fields, one)
    fields.update(vertical=zero, lateral=zero, aim_punch=zero, spread=jnp.float32(SPREAD_DEGREES))
    return lr.RecoilTable(**fields)


def _level1_damage(weapon: str, distance: float, pellets: int, max_pellets: int | None = None) -> np.ndarray[Any, Any]:
    """The health each of SHOOTERS shooters takes off its own target (one round, no view error)."""
    bullets = BulletHits(
        [weapon] * SHOOTERS, [0.1] * SHOOTERS, aim_spread=[0.0] * SHOOTERS, max_pellets=max_pellets or pellets
    )
    self_target = jnp.arange(SHOOTERS, dtype=jnp.int32)
    lost, landed, _ = bullets.tick(
        key=jax.random.key(3),
        shots=jnp.ones(SHOOTERS, jnp.int32),
        target=self_target,
        distance=jnp.full(SHOOTERS, distance, jnp.float32),
        stance=jnp.zeros(SHOOTERS, jnp.int32),
        aim_group=jnp.asarray(bullets.initial_aim(1, SHOOTERS)[0]),
        spread_tan=jnp.full(SHOOTERS, np.tan(np.radians(SPREAD_DEGREES)), jnp.float32),
        pellets=jnp.full(SHOOTERS, pellets, jnp.int32),
    )
    assert landed.shape == (SHOOTERS,)
    return np.asarray(lost)


def _level0_damage(weapon: str, distance: float, pellets: int) -> np.ndarray[Any, Any]:
    """The same round through the landing functions a level-0 learner uses."""
    hits = hit_model(weapon)
    table = _table()
    keys = jax.random.split(jax.random.key(11), SHOOTERS)

    def one(key: Any) -> Any:
        offsets = jax.vmap(lambda k: lr.spread_offset(table, k, 1.0))(jax.random.split(key, pellets))
        each = jax.vmap(lambda o: landing_damage(hits, o[0], o[1], distance))(offsets)
        return pellet_sum(each, jnp.ones(pellets, jnp.bool_))[1]

    return np.asarray(jax.vmap(one)(keys))


@pytest.mark.parametrize("distance", DISTANCES)
def test_a_rifle_round_takes_the_damage_a_level_0_round_takes(distance: float) -> None:
    mine = _level1_damage("weapon_m4a1", distance, 1)
    theirs = _level0_damage("weapon_m4a1", distance, 1)
    assert np.mean(mine > 0) == pytest.approx(np.mean(theirs > 0), abs=0.03)
    assert np.mean(mine) == pytest.approx(np.mean(theirs), rel=0.08)


@pytest.mark.parametrize("distance", DISTANCES)
def test_a_shotgun_round_sums_the_damage_of_every_pellet(distance: float) -> None:
    mine = _level1_damage("weapon_m590", distance, 12)
    theirs = _level0_damage("weapon_m590", distance, 12)
    assert np.mean(mine) == pytest.approx(np.mean(theirs), rel=0.08)


def test_a_round_fires_as_many_pellets_as_its_gun_has() -> None:
    one = _level1_damage("weapon_m590", 300.0, 1, max_pellets=12)
    twelve = _level1_damage("weapon_m590", 300.0, 12)
    assert np.mean(twelve) == pytest.approx(12 * np.mean(one), rel=0.08)


def test_the_landings_are_the_same_bytes_for_the_same_key() -> None:
    assert _level1_damage("weapon_m4a1", 1200.0, 1).tobytes() == _level1_damage("weapon_m4a1", 1200.0, 1).tobytes()
