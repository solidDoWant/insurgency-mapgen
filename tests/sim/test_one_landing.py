"""A level-1 round lands as a level-0 learner's round does: the same spread disc, pellets and damage."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0recoil as lr
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import hit_model, landing_damage, pellet_sum
from mapgen.sim.kits import kit_guns

pytestmark = pytest.mark.xdist_group("heavy-sim-files")

SHOOTERS = 3000
SPREAD_DEGREES = 2.0
DISTANCES = (300.0, 1200.0, 2400.0)


def _table() -> lr.RecoilTable:
    """A table that holds only the spread: the other fields are not read by `spread_offset`."""
    zero = jnp.zeros(2, jnp.float32)
    one = jnp.float32(0.0)
    fields: dict[str, Any] = dict.fromkeys(lr.RecoilTable._fields, one)
    fields.update(vertical=zero, lateral=zero, aim_punch=zero, spread=jnp.float32(SPREAD_DEGREES))
    # The disc is as high as it is wide, as `BulletHits.tick` takes it by default.
    fields.update(spread_pitch=one + 1.0)
    return lr.RecoilTable(**fields)


def _level1_damage(weapon: str, distance: float, pellets: int, slots: int | None = None) -> np.ndarray[Any, Any]:
    """The health each of SHOOTERS shooters takes off its own target (one round, no view error)."""
    bullets = BulletHits(
        [weapon] * SHOOTERS, [0.1] * SHOOTERS, aim_spread=[0.0] * SHOOTERS, pellet_slots=[slots or pellets] * SHOOTERS
    )
    self_target = jnp.arange(SHOOTERS, dtype=jnp.int32)
    lost, landed, *_ = bullets.tick(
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
    one = _level1_damage("weapon_m590", 300.0, 1, slots=12)
    twelve = _level1_damage("weapon_m590", 300.0, 12)
    assert np.mean(twelve) == pytest.approx(12 * np.mean(one), rel=0.08)


def test_the_landings_are_the_same_bytes_for_the_same_key() -> None:
    assert _level1_damage("weapon_m4a1", 1200.0, 1).tobytes() == _level1_damage("weapon_m4a1", 1200.0, 1).tobytes()


def _three_agents(slots: list[int], **extra: Any) -> tuple[Any, Any]:
    """Agent 0 fires one round of `weapon_m590` at agent 1 with agent 2 in line behind it, `pellets` as given."""
    bullets = BulletHits(
        ["weapon_m590"] * 3, [0.1] * 3, aim_spread=[0.0] * 3, pellet_slots=slots, **extra.pop("make", {})
    )
    args: dict[str, Any] = {
        "key": jax.random.key(5),
        "shots": jnp.asarray([1, 0, 0], jnp.int32),
        "target": jnp.asarray([1, 0, 0], jnp.int32),
        "distance": jnp.asarray([300.0, 1.0, 1.0]),
        "stance": jnp.zeros(3, jnp.int32),
        "aim_group": jnp.asarray(bullets.initial_aim(1, 3)[0]),
        "spread_tan": jnp.full(3, np.tan(np.radians(0.5)), jnp.float32),
    }
    args.update(extra)
    return bullets, args


def test_pellets_go_through_the_bodies_in_line_and_sum_their_damage() -> None:
    line = {
        "positions": jnp.asarray([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0], [400.0, 0.0, 0.0]], jnp.float32),
        "bodies": jnp.asarray([[False, True, True], [False] * 3, [False] * 3]),
    }
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([12, 1, 1]), **line)
    many = np.asarray(bullets.tick(**args)[0])
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([1, 1, 1]), **line)
    one = np.asarray(bullets.tick(**args)[0])
    assert many[1] > 4 * one[1] > 0


def test_a_shooter_with_fewer_pellets_than_slots_fires_only_its_pellets() -> None:
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([3, 1, 1]))
    three = np.asarray(bullets.tick(**args)[0])[1]
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([6, 1, 1]))
    six = np.asarray(bullets.tick(**args)[0])[1]
    assert 1.2 * three < six < 3.0 * three


def test_a_round_gives_suppression_once_whatever_its_pellets() -> None:
    def gained(pellets: int) -> float:
        bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([pellets, 1, 1]), make={"suppression": True})
        return float(bullets.tick(**args)[2][1])

    assert gained(12) == gained(1)


def test_blind_shooters_and_armour_apply_to_every_pellet() -> None:
    blind = jnp.asarray([1.0, 0.0, 0.0])
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([12, 1, 1]), blind=blind)
    assert np.asarray(bullets.tick(**args)[0]).sum() == 0
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([12, 1, 1]))
    bare = np.asarray(bullets.tick(**args)[0])[1]
    armour = jnp.full((3, len(HIT_GROUPS)), 0.5, jnp.float32)
    bullets, args = _three_agents([12, 1, 1], pellets=jnp.asarray([12, 1, 1]), armour=armour)
    # Each pellet's health is rounded on its own, with and without the armour: at most 0.75 a pellet between the two.
    assert np.asarray(bullets.tick(**args)[0])[1] == pytest.approx(0.5 * bare, abs=0.75 * 12)


@pytest.mark.parametrize("slots", [[0, 1, 1], [1, 1]])
def test_each_agent_needs_a_pellet_slot(slots: list[int]) -> None:
    with pytest.raises(ValueError, match="pellet slot"):
        BulletHits(["weapon_m4a1"] * 3, [0.1] * 3, pellet_slots=slots)


def test_an_engagement_gives_a_shotgun_bot_one_slot_for_each_pellet_and_others_one() -> None:
    weapons = ["weapon_m590", "weapon_mk18"]
    engagement = JaxEngagement(["rifle"] * 2, guns=kit_guns(weapons), bullet_weapons=weapons)
    assert engagement._bullets is not None
    assert engagement._bullets.pair_shooter.tolist() == [0] * kit_guns(weapons)[0].pellets + [1]
