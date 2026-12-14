"""A shotgun round in the level-0 hit test: each pellet has its own spread draw and its own damage."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits, level0draw, level0env, level0recoil, level0weapons, weapon_stats
from mapgen.sim.jaxmotor import MotorState, hit_model, idle_intents, motor_state, motor_step, pellet_sum
from mapgen.sim.level0env import Level0Config, _episode_hits, map_episodes, reset, scripted_policy, step
from mapgen.sim.settings import Level0Knobs

DT = 1 / 16
WEAPON = "weapon_m4a1"
DISTANCE = 400.0
WIDE = (45.0, 0.0)
_motor_step = jax.jit(motor_step, static_argnames="dt")


def _model(slots: int, fired: int) -> object:
    base = hit_model(WEAPON)
    return base._replace(
        pellet_counts=jnp.asarray([fired], jnp.int32),
        pellet_axis=jnp.arange(slots, dtype=jnp.int32),
        pellet_mask=jnp.arange(slots) < fired,
    )


def _step(model: object, punch: list[tuple[float, float]]) -> MotorState:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0))
    state = state._replace(punch=jnp.asarray(punch[0], jnp.float32))
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    one = one._replace(aim_at=jnp.int32(1), fire=jnp.bool_(True), view_change=jnp.zeros(2, jnp.float32))
    agents = np.array([[0.0, 0.0, 0.0], [DISTANCE, 0.0, 0.0]], np.float32)
    out: MotorState = _motor_step(
        state,
        one,
        0.0,
        DT,
        agents,
        np.ones(2, bool),
        jnp.zeros(3, jnp.float32),
        False,
        jax.random.key(3),
        hits=model,
        pellet_punch=jnp.asarray(punch, jnp.float32),
    )
    return out


def test_the_round_does_the_damage_of_every_pellet_that_lands() -> None:
    one = np.asarray(_step(_model(1, 1), [(0.0, 0.0)]).landing)
    assert one[1] > 0.0
    three = np.asarray(_step(_model(4, 3), [(0.0, 0.0)] * 4).landing)
    assert three[1] == pytest.approx(3 * one[1], rel=1e-5)
    assert int(three[0]) == int(one[0])


def test_a_pellet_that_misses_adds_no_damage() -> None:
    one = np.asarray(_step(_model(1, 1), [(0.0, 0.0)]).landing)
    mixed = np.asarray(_step(_model(4, 4), [(0.0, 0.0), WIDE, (0.0, 0.0), WIDE]).landing)
    assert mixed[1] == pytest.approx(2 * one[1], rel=1e-5)


def test_the_round_is_on_target_when_any_pellet_is_but_not_the_first() -> None:
    off = _step(_model(4, 4), [WIDE] * 4)
    assert not bool(off.fired)
    assert int(np.asarray(off.landing)[0]) == bullet_hits.MISS
    assert float(np.asarray(off.landing)[1]) == 0.0
    assert bool(_step(_model(4, 4), [WIDE, WIDE, (0.0, 0.0), WIDE]).fired)


def test_a_pellet_slot_the_weapon_does_not_fire_neither_hits_nor_counts() -> None:
    assert not bool(_step(_model(4, 1), [WIDE, (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]).fired)


def test_the_group_is_the_first_fired_pellet_that_landed() -> None:
    each = jnp.asarray([[-1.0, 0.0], [2.0, 5.0], [1.0, 7.0]])
    assert np.asarray(pellet_sum(each, jnp.asarray([True, True, True]))).tolist() == [2.0, 12.0]
    assert np.asarray(pellet_sum(each, jnp.asarray([True, False, True]))).tolist() == [1.0, 7.0]
    assert np.asarray(pellet_sum(each, jnp.asarray([True, False, False]))).tolist() == [-1.0, 0.0]


def test_each_pellet_has_its_own_spread_draw_and_the_first_is_the_single_bullets() -> None:
    table = level0recoil.table_of(WEAPON)._replace(spread=jnp.float32(3.0))
    st = level0recoil.initial(1)
    st = jax.tree.map(lambda a: a[0], st)
    key = jax.random.key(11)
    pellets = np.asarray(level0recoil.pellets_off(table, st, key, False, 0.0, 6))
    assert len({tuple(row) for row in pellets.round(5)}) == 6
    single = np.asarray(level0recoil.bullets_off(table, st, key, False, 0.0))
    np.testing.assert_allclose(pellets[0], single)
    assert np.abs(pellets).max() <= 3.0 + 1e-5


def test_the_table_reads_the_pellets_of_the_ammo() -> None:
    doc = weapon_stats.load()
    assert weapon_stats.pellets_of(doc, "4buckshot") == 25
    assert weapon_stats.pellets_of(doc, "00buckshot") == 10
    rifle_ammo = doc["weapons"][WEAPON]["ammo"]
    assert weapon_stats.pellets_of(doc, rifle_ammo) == 1
    layout = list(weapon_stats.LAYOUT)
    column = layout.index("projectile_pellets")
    assert weapon_stats.vector(doc, WEAPON)[column] == 0.0
    shot = weapon_stats.vector(doc, "weapon_m590")[column]
    assert shot == pytest.approx(math.log1p(24) / math.log1p(weapon_stats.MAX_PELLETS - 1))
    assert weapon_stats.vector(doc, "weapon_doi2ins_m1897")[column] < shot


def test_only_the_magazine_fed_shotgun_is_drawn_with_its_share() -> None:
    doc = weapon_stats.load()
    drawn = level0draw.pool(doc)
    shotguns = [w for w in drawn.weapons if doc["weapons"][w]["class"] == "shotgun"]
    assert shotguns == ["weapon_saiga12auto"]
    assert dict(zip(drawn.weapons, drawn.chances, strict=True))["weapon_saiga12auto"] == pytest.approx(0.05)
    assert level0weapons.catalogue().pellets[drawn.weapons.index("weapon_saiga12auto")] == 25


def test_an_episode_fires_the_pellets_of_its_drawn_weapon() -> None:
    config = Level0Config(
        batch=4,
        episode_seconds=1.0,
        guns="full",
        map_seeds=1,
        target_health=True,
        episode_loadout=True,
        weapon_draw=True,
    )
    state, _ = reset(jax.random.key(5), config)
    weapons = level0weapons.pool().weapons
    saiga, rifle = weapons.index("weapon_saiga12auto"), weapons.index(WEAPON)
    for index, count in ((saiga, 25), (rifle, 1)):
        forced = state._replace(loadout_ammo=jnp.full(4, index, jnp.int32))
        mask = np.asarray(map_episodes(lambda one: _episode_hits(one).pellet_mask, forced))
        assert mask.sum(axis=1).tolist() == [count] * 4


def test_a_drawn_shotgun_takes_far_more_health_per_round_than_a_rifle_through_the_episode_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stepped through the environment with the scripted bot on a target in front, so the pellet spread draws reach
    the hit test; a rifle's round is one bullet, so its health loss stays at what single rounds take."""
    config = Level0Config(
        batch=4,
        episode_seconds=2.0,
        knob_ranges={
            "reaction_time": (0.0, 0.0),
            "aim_spread": (0.0, 0.0),
            "tracking_lag": (0.0, 0.0),
            "decision_noise": (0.0, 0.0),
        },
        guns="full",
        map_seeds=1,
        target_health=True,
        episode_loadout=True,
        weapon_draw=True,
    )
    state, obs = reset(jax.random.key(6), config)
    weapons = level0weapons.pool().weapons

    def lost(name: str, spread: float = 1.0) -> np.ndarray:
        current, seen = state._replace(loadout_ammo=jnp.full(4, weapons.index(name), jnp.int32)), obs
        # A wide spread for the rifle, so that which rounds land depends on the spread draw
        # and a changed key shows in the loss.
        wide = current.drawn_recoil_table
        current = current._replace(drawn_recoil_table=wide._replace(spread=wide.spread * spread))
        # The gun the reset drew may be a slow one that is still racking; each run fires the named weapon's own gun,
        # ready at the start.
        row = level0weapons.episode_guns(weapons.index(name), jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32))
        table = jax.tree.map(lambda a: jnp.broadcast_to(a[None], (4, *a.shape)), row)
        current = current._replace(
            drawn_gun_table=table,
            gun={
                **current.gun,
                "wait": jnp.zeros_like(current.gun["wait"]),
                "clip": jnp.broadcast_to(table.magazine, current.gun["clip"].shape).astype(current.gun["clip"].dtype),
            },
        )
        before, steps = np.asarray(current.target_health), []
        for i in range(12):
            result = step(current, scripted_policy(seen, jax.random.key(i)))
            current, seen = result.state, result.observation
            after = np.asarray(current.target_health)
            steps.append(before - after)
            before = after
        return np.asarray(steps)

    shotgun, rifle = lost("weapon_saiga12auto"), lost(WEAPON, 150.0)
    assert rifle.sum() > 0.0
    # Without the pellet fields on the hit model the rifle's round is the plain single bullet; it loses the same.
    original = level0env._episode_hits

    def plain(one: Any) -> Any:
        model = original(one)
        return None if model is None else model._replace(pellet_counts=None, pellet_axis=None, pellet_mask=None)

    monkeypatch.setattr(level0env, "_episode_hits", plain)
    jax.clear_caches()  # type: ignore[no-untyped-call]
    np.testing.assert_array_equal(lost(WEAPON, 150.0), rifle)
    assert shotgun.sum() > 5 * rifle.sum()
