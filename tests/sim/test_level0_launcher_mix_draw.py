"""A launcher mix plays together with the weapon draw: launcher episodes use the launcher's own values, the others
their drawn weapon."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0guns, level0weapons, weapon_stats
from mapgen.sim.level0env import (
    SHARED_FIELDS,
    Level0Config,
    Level0EnvError,
    _episode_hits,
    reset,
    reset_counted,
    rollout,
    scripted_policy,
)
from mapgen.sim.weaponexam import at_class, at_weapon

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
ROWS = ("weapon_m203_he+underbarrel_m203_he", "weapon_rpg7")
BATCH = 64


def _config(share: float = 0.5, **extra: Any) -> Level0Config:
    return Level0Config(
        batch=BATCH,
        episode_seconds=2.0,
        knob_ranges=NO_ERROR,
        guns="full",
        launcher_mix=ROWS,
        launcher_share=share,
        map_seeds=1,
        target_health=True,
        episode_loadout=True,
        weapon_draw=True,
        **extra,
    )


def test_a_launcher_mix_with_the_loadout_and_the_weapon_draw_loads_and_steps() -> None:
    config = _config()
    state, _ = reset(jax.random.key(3), config)
    assert state.launcher_kind is not None
    assert state.drawn_gun_table is not None
    played = rollout(jax.random.key(4), config, scripted_policy)
    assert played.info.launcher_kind is not None
    assert np.isfinite(np.asarray(played.rewards)).all()


def test_each_drawn_gun_and_launcher_points_beside_the_view_by_its_own_values() -> None:
    config = _config(orders=True, sights=True, gun_aim=True)
    state, _ = reset(jax.random.key(3), config)
    kind, aim = np.asarray(state.launcher_kind), state.drawn_recoil_table.aim
    distance = np.asarray(aim.distance)[..., 0].reshape(BATCH, -1)[:, 0]
    for row, expected in ((1, 13.0), (2, 10.25)):
        assert (kind == row).any()
        assert np.unique(distance[kind == row]).tolist() == [expected]
    assert len(np.unique(np.asarray(aim.widening).reshape(BATCH, -1)[kind == 0, 0])) > 2
    played = rollout(jax.random.key(4), config, scripted_policy)
    assert np.isfinite(np.asarray(played.rewards)).all()


def test_the_mix_still_refuses_what_it_has_no_rows_for() -> None:
    with pytest.raises(Level0EnvError):
        Level0Config(guns="full", launcher_mix=ROWS, launcher_share=0.5, target_health=True)


def test_a_launcher_episode_uses_the_launchers_damage_and_a_gun_episode_its_drawn_weapon() -> None:
    config = _config()
    state, _ = reset(jax.random.key(5), config)
    kind = np.asarray(state.launcher_kind)
    assert (kind > 0).any()
    assert (kind == 0).any()
    table = np.asarray(state.drawn_gun_table.cycle)[:, 0]
    for i in range(BATCH):
        episode = state._replace(
            loadout_ammo=state.loadout_ammo[i],
            loadout_armour=state.loadout_armour[i],
            weapon_factors=state.weapon_factors[i],
            gun={k: v[i] for k, v in state.gun.items()},
        )
        model = _episode_hits(episode)
        if kind[i] > 0:
            blast = level0guns.blast_damage(ROWS[kind[i] - 1])
            assert float(model.damages[int(episode.loadout_ammo)][0]) == blast
            assert float(episode.weapon_factors[0]) == 1.0
            assert table[i] == pytest.approx(level0guns.launcher_gun(ROWS[kind[i] - 1]).cycle, rel=1e-5)
        else:
            assert int(episode.loadout_ammo) < len(level0weapons.catalogue_weapons())
            assert table[i] > 0.0
            assert bool(episode.gun["racked"][0]) is False


def test_the_own_weapon_input_follows_the_weapon_each_episode_plays() -> None:
    config = _config()
    state, _ = reset(jax.random.key(6), config)
    kind = np.asarray(state.launcher_kind)
    vectors = np.asarray(state.loadout_weapon)
    layout = list(weapon_stats.LAYOUT)
    rack = layout.index("rack")
    for i in range(BATCH):
        if kind[i] > 0:
            assert vectors[i][rack] == 0.0
            assert (vectors[i] != 0.0).any()
    gun = vectors[kind == 0]
    assert (gun[:, rack] != 0.0).any()


def test_a_full_share_plays_launchers_only_and_no_share_draws_only_guns() -> None:
    state, _ = reset(jax.random.key(7), _config(1.0))
    assert (np.asarray(state.launcher_kind) > 0).all()
    none, _ = reset(jax.random.key(7), _config(0.0))
    assert not (np.asarray(none.launcher_kind) > 0).any()
    assert jnp.all(none.loadout_ammo < len(level0weapons.catalogue_weapons()))


def test_a_setup_that_is_drawn_again_keeps_its_launcher_or_its_gun() -> None:
    config = _config(0.25)
    key = jax.random.key(8)
    first, _ = reset(key, config)
    # A rule that refuses every gun episode: with a new launcher draw each time, the whole batch would end up with one.
    kept, _, setups = reset_counted(key, config, valid=lambda s: s.launcher_kind > 0)
    assert int(np.asarray(setups.rejected).sum()) > 0
    np.testing.assert_array_equal(np.asarray(kept.launcher_kind), np.asarray(first.launcher_kind))
    assert (np.asarray(kept.launcher_kind) == 0).any()


@pytest.mark.parametrize("at", [lambda env: at_weapon(env, "weapon_l85a2"), lambda env: at_class(env, "smg")])
def test_the_exam_on_one_weapon_or_class_plays_no_launcher(at: Any) -> None:
    env = SimpleNamespace(trainer=SimpleNamespace(env=_config(0.25), _scripted=None))
    with at(env):
        assert env.trainer.env.launcher_share == 0.0
    assert env.trainer.env.launcher_share == 0.25


def test_a_stage_that_leaves_launchers_out_plays_with_a_target_that_fires() -> None:
    fires = {"falling": True, "target_fires": True}
    with pytest.raises(Level0EnvError, match="target_fires"):
        _config(0.25, **fires)
    played = rollout(jax.random.key(4), _config(0.0, **fires), scripted_policy)
    assert not (np.asarray(played.info.launcher_kind) > 0).any()
    assert np.isfinite(np.asarray(played.rewards)).all()


def test_the_shared_tables_have_one_shape_with_and_without_switch_orders() -> None:
    """A stage with switch orders to a second gun stacks in one batch with a stage without them."""
    options: dict[str, Any] = {"orders": True, "sights": True, "order_stage": "move-and-shoot"}
    one, two = (reset(jax.random.key(9), _config(0.25, switch_share=share, **options))[0] for share in (0.0, 0.5))
    assert one.guns_ammo is None
    assert two.guns_ammo is not None
    for name in SHARED_FIELDS:
        first, second = getattr(one, name), getattr(two, name)
        assert jax.tree.structure(first) == jax.tree.structure(second), name
        assert [jnp.shape(x) for x in jax.tree.leaves(first)] == [jnp.shape(x) for x in jax.tree.leaves(second)], name


def test_the_aim_stage_of_a_curriculum_run_trains_on_launcher_and_drawn_gun_episodes(tmp_path: Path) -> None:
    from mapgen.sim.aimstage import AimEnvironment  # noqa: PLC0415
    from mapgen.sim.curriculum import LEVEL0_AIM  # noqa: PLC0415
    from mapgen.sim.curriculum_run import environments  # noqa: PLC0415
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    config = TrainConfig(
        curriculum="level0",
        hidden=16,
        rollout_episodes=16,
        episode_seconds=1.0,
        episode_loadout=True,
        weapon_draw=True,
        launcher_mix=ROWS,
        launcher_share=0.5,
    )
    stage = environments(config, tmp_path / "run")[LEVEL0_AIM.name]
    assert isinstance(stage, AimEnvironment)
    state = stage.start(None)
    for step in range(2):
        state = stage.step(state, step)
    layout = stage.fingerprint(state)["layout"]
    assert layout["observation"]["launcher"] is True
    assert layout["observation"]["episode_loadout"] is True
    drawn, _ = stage.draw_episodes(jax.random.key(3), stage.episode_config())
    kind = np.asarray(drawn.launcher_kind)
    assert (kind == 0).any()
    assert set(kind[kind > 0].tolist()) == {1, 2}
    assert np.asarray(drawn.loadout_ammo)[kind > 0].min() >= len(level0weapons.catalogue_weapons())


def test_blast_damage_reads_the_table_and_refuses_an_unknown_row() -> None:
    assert level0guns.blast_damage("weapon_rpg7") == 230.0
    assert level0guns.blast_damage("weapon_m203_he+underbarrel_m203_he") == 170.0
    with pytest.raises(ValueError, match="unknown launcher"):
        level0guns.blast_damage("weapon_nothing")
