"""Each level-0 episode plays a weapon drawn from the pool, with its stats perturbed, and reads the same stats."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits, level0draw, level0weapons, weapon_stats
from mapgen.sim.jaxmotor import landing_damage
from mapgen.sim.level0env import (
    Level0Config,
    Level0EnvError,
    _episode_hits,
    _observe,
    _placed,
    map_episodes,
    reset,
    scripted_policy,
    step,
)

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
BATCH = 16


def _config(draw: bool = True, guns: str = "full", seconds: float = 2.0) -> Level0Config:
    return Level0Config(
        batch=BATCH,
        episode_seconds=seconds,
        knob_ranges=NO_ERROR,
        guns=guns,
        map_seeds=1,
        target_health=True,
        episode_loadout=True,
        weapon_draw=draw,
    )


def _expected(index: int, factors: np.ndarray) -> dict[str, float]:
    """The perturbed values from the stat table and the shared rule, not from the environment's tables."""
    doc = weapon_stats.load()
    weapon = level0weapons.pool().weapons[index]
    return level0draw.apply_factors(weapon_stats.raw_values(doc, weapon_stats.configure(doc, weapon)), factors)


def _scaled(name: str, value: float) -> float:
    scale = weapon_stats.load()["scales"][name]
    lo, hi, x = float(scale["lo"]), float(scale["hi"]), value
    if scale["kind"] == "log1p":
        lo, hi, x = np.log1p(lo), np.log1p(hi), np.log1p(x)
    return float(2 * (x - lo) / (hi - lo) - 1)


def test_the_draw_needs_the_loadout_and_plays_only_on_a_stage_with_a_gun() -> None:
    with pytest.raises(Level0EnvError):
        Level0Config(batch=BATCH, target_health=True, weapon_draw=True)
    assert not _config(guns="off").draws_weapon
    state, _ = reset(jax.random.key(3), _config(guns="off"))
    assert state.drawn_gun_table is None
    assert state.weapon_factors is None


def test_the_simulator_and_the_input_see_the_same_perturbed_stats() -> None:
    state, _ = reset(jax.random.key(11), _config())
    layout = list(weapon_stats.LAYOUT)
    observed = np.asarray(map_episodes(_observe, state).own_weapon)
    # The damage of a round on the chest at 10 units, unarmoured, as each episode's hit model lands it.
    landed_all = np.asarray(
        map_episodes(
            lambda one: landing_damage(_episode_hits(one)._replace(armour=jnp.ones(7)), 0.0, 0.0, 10.0)[1], state
        )
    )
    damage_factors = np.asarray(map_episodes(lambda one: _episode_hits(one).damage_factor, state))
    weapons = set()
    for i in range(BATCH):
        index = int(state.loadout_ammo[i])
        weapons.add(index)
        factors = np.asarray(state.weapon_factors[i])
        expected = _expected(index, factors)
        table = jax.tree.map(lambda a, i=i: a[i], state.drawn_gun_table)
        recoil = jax.tree.map(lambda a, i=i: a[i], state.drawn_recoil_table)
        # What the simulator plays.
        assert float(table.cycle[0]) == pytest.approx(expected["fire_cycle"], rel=1e-5)
        assert int(table.magazine[0]) == expected["magazine"]
        assert int(np.count_nonzero(np.asarray(table.start_mags[0]))) == expected["spare_magazines"]
        assert float(table.empty[0]) == pytest.approx(expected["reload_empty"], rel=1e-5)
        assert float(table.tactical[0]) == pytest.approx(expected["reload_tactical"], rel=1e-5)
        assert int(state.gun["clip"][i, 0]) <= expected["magazine"]
        assert float(recoil.spread) == pytest.approx(expected["spread"], rel=1e-5)
        assert float(recoil.vertical[1]) == pytest.approx(expected["recoil_vertical_hi"], rel=1e-5)
        assert float(recoil.rest_rate) == pytest.approx(expected["recoil_rest_rate"], rel=1e-5)
        # What the learner reads, from the same numbers.
        own = observed[i]
        for name in ("fire_cycle", "magazine", "spare_magazines", "reload_empty", "spread", "recoil_vertical_hi"):
            assert own[layout.index(name)] == pytest.approx(_scaled(name, expected[name]), abs=1e-5), name
        # The damage column is the damage the episode's hit model lands, with the episode's factor.
        landed = float(landed_all[i])
        assert float(damage_factors[i]) == float(factors[level0draw.FACTOR_NAMES.index("damage")])
        assert own[layout.index("damage_chest_none_10")] == pytest.approx(min(landed, 100.0) / 50.0 - 1, abs=1e-5)
    assert len(weapons) > 1


def test_the_same_key_gives_the_same_weapon_and_perturbation_in_the_env() -> None:
    a, _ = reset(jax.random.key(5), _config())
    b, _ = reset(jax.random.key(5), _config())
    c, _ = reset(jax.random.key(6), _config())
    for name in ("loadout_ammo", "weapon_factors", "target_weapon", "target_factors", "loadout_weapon"):
        assert np.asarray(getattr(a, name)).tobytes() == np.asarray(getattr(b, name)).tobytes(), name
    assert np.asarray(a.weapon_factors).tobytes() != np.asarray(c.weapon_factors).tobytes()
    # The target draws on its own stream.
    assert np.asarray(a.target_factors).tobytes() != np.asarray(a.weapon_factors).tobytes()
    low, high = level0weapons.pool().perturbation
    assert float(np.min(a.weapon_factors)) >= low
    assert float(np.max(a.weapon_factors)) <= high
    held = set(level0draw.DrawConfig().held_out)
    drawn = {level0weapons.pool().weapons[int(i)] for i in (*np.asarray(a.loadout_ammo), *np.asarray(a.target_weapon))}
    assert not drawn & held


def test_the_damage_factor_applies_before_the_cap_at_full_health() -> None:
    # 105 health uncapped at a factor of 0.9 is 94.5, which rounds to 95; capping first would give 90.
    cells = jnp.full((1, 3, 3), 1, jnp.int32)
    group, lost = bullet_hits.jax_round_damage(
        cells,
        left=-1.0,
        bottom=-1.0,
        step=1.0,
        distances=jnp.asarray([[0.0, 100.0]]),
        damages=jnp.asarray([[105.0, 105.0]]),
        factors=jnp.ones((1, 7)),
        shooter=jnp.zeros(1, jnp.int32),
        stance=jnp.zeros(1, jnp.int32),
        distance=jnp.asarray([10.0]),
        aim_height=jnp.asarray([0.0]),
        yaw_error=jnp.zeros(1),
        pitch_error=jnp.zeros(1),
        damage_factor=jnp.asarray([0.9]),
    )
    assert int(group[0]) == 1
    assert float(lost[0]) == 95.0


def test_counts_round_half_to_even_as_the_shared_rule_does() -> None:
    weapons = level0weapons.pool().weapons
    index = weapons.index("weapon_m1garand")
    factors = np.ones(len(level0draw.FACTOR_NAMES), np.float32)
    # An 8-round clip at 17/16 is 8.5 rounds: halves go to the even count, 8 (Python's `round`), not 9.
    factors[level0draw.FACTOR_NAMES.index("magazine")] = 1.0625
    expected = _expected(index, factors)
    assert expected["magazine"] == 8
    table = level0weapons.episode_guns(jnp.int32(index), jnp.asarray(factors))
    assert int(table.magazine[0]) == 8


def test_a_damage_only_checkpoint_reads_retrain_against_a_drawn_gun_run() -> None:
    from mapgen.sim import fingerprint  # noqa: PLC0415
    from mapgen.sim.fingerprint import Verdict, compare  # noqa: PLC0415
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    damage_only = fingerprint.level0_fingerprint(TrainConfig(episode_loadout=True, guns="full"))
    drawn = fingerprint.level0_fingerprint(TrainConfig(episode_loadout=True, guns="full", weapon_draw=True))
    assert damage_only["layout"]["observation"]["weapon_draw"] == "damage_only"
    assert drawn["layout"]["observation"]["weapon_draw"] == level0weapons.WEAPON_DRAW
    assert drawn["layout"]["observation"]["weapon_pool"] == list(level0weapons.pool().weapons)
    assert compare(damage_only, drawn) == Verdict("retrain", ("observation",))
    assert compare(drawn, drawn) == Verdict("ok")


def _held_fire(state: Any, obs: Any) -> Any:
    """The scripted intent with the trigger held and no reload asked."""
    batch = state.gun["clip"].shape[0]
    return scripted_policy(obs, jax.random.key(0))._replace(
        fire=jnp.ones(batch, jnp.bool_), reload=jnp.zeros(batch, jnp.bool_)
    )


def _steps_to_empty(magazine: int, cycle: float, dt: float) -> int:
    """The step whose start sees an empty clip, with the trigger held from step 0: the first round leaves at once and
    each next one a fire cycle later."""
    return math.ceil((magazine - 1) * cycle / dt)


def test_a_held_trigger_empties_the_drawn_magazine_at_the_drawn_fire_cycle() -> None:
    config = _config(seconds=6.0)
    state, obs = reset(jax.random.key(11), config)
    drawn = state.drawn_gun_table
    magazines = np.asarray(drawn.magazine[:, 0])
    cycles = np.asarray(drawn.cycle[:, 0])
    shared_magazine, shared_cycle = int(state.gun_table.magazine[0]), float(state.gun_table.cycle[0])
    stepped = jax.jit(step)
    clips = []
    for _ in range(40):
        clips.append(np.asarray(state.gun["clip"][:, 0]))
        result = stepped(state, _held_fire(state, obs))
        state, obs = result.state, result.observation
    by_step = np.stack(clips)
    assert by_step[0].tolist() == magazines.tolist()
    checked = 0
    for i in range(BATCH):
        expected = _steps_to_empty(int(magazines[i]), float(cycles[i]), config.dt)
        shared = _steps_to_empty(shared_magazine, shared_cycle, config.dt)
        if expected >= len(clips) or abs(expected - shared) < 2:
            continue  # the clip outlasts the steps, or the first pool weapon's gun would empty at the same step
        assert int(state.loadout_ammo[i]) != 0
        empty = int(np.argmax(by_step[:, i] == 0))
        assert by_step[empty, i] == 0, i
        # Rounds leave at the drawn cycle until the drawn magazine is spent: the clip is first empty at that step.
        assert abs(empty - expected) <= 1, (i, empty, expected, shared)
        checked += 1
    assert checked >= 4


def test_the_kick_follows_the_drawn_recoil_table() -> None:
    state, obs = reset(jax.random.key(11), _config())
    recoil = state.drawn_recoil_table
    # The same episodes with every drawn vertical kick doubled: the first step's aim punch doubles with it.
    doubled = state._replace(drawn_recoil_table=recoil._replace(vertical=recoil.vertical * 2.0))
    stepped = jax.jit(step)
    pitch = np.asarray(stepped(state, _held_fire(state, obs)).state.recoil.pitch)
    pitch_doubled = np.asarray(stepped(doubled, _held_fire(doubled, obs)).state.recoil.pitch)
    assert np.all(np.abs(pitch) > 0.0)
    np.testing.assert_allclose(pitch_doubled, 2.0 * pitch, rtol=1e-5, atol=1e-6)


def test_the_order_sampler_reads_the_drawn_magazine() -> None:
    config = _config()
    state, _ = reset(jax.random.key(11), config)
    drawn = state.drawn_gun_table
    magazines = drawn.magazine[:, 0]
    assert len(set(np.asarray(magazines).tolist())) > 1

    def with_estimate(rounds: Any) -> Any:
        estimate = jnp.broadcast_to(rounds.astype(jnp.float32)[:, None], state.gun["estimate"].shape)
        return state._replace(gun={**state.gun, "estimate": estimate})

    # One round short of the drawn magazine, with spares: it can load; a full drawn magazine cannot.
    short = _placed(with_estimate(magazines - 1), config)
    full = _placed(with_estimate(magazines), config)
    assert np.asarray(short.can_load).all()
    assert not np.asarray(full.can_load).any()
    assert np.asarray(full.round_by_round).tolist() == np.asarray(drawn.by_round[:, 0]).tolist()
