"""Rehearsal: a later stage's batches hold episodes of the earlier stages that passed."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.report import site
from mapgen.sim import level0env, level0tables
from mapgen.sim.curriculum_trainer import CurriculumError, CurriculumTrainer
from mapgen.sim.level0env import Level0Config, Level0State, Observation
from mapgen.sim.rehearsal import Rehearsing, mix_episodes, ppo_on_mix, rehearsal_counts, rollout_parts
from mapgen.sim.trainer import TrainConfig, Trainer
from tests.sim.test_curriculum_trainer import EVERY, Synthetic, _stage, _status

MOVEMENT_WEIGHTS = {"path_error": 0.05, "hit": 0.0, "goal": 2.0, "time": 0.5, "fall": 1.0}
AIM_WEIGHTS = {"path_error": 0.0, "hit": 1.0}
POSITIONAL_WEIGHTS = {"path_error": 0.0, "hit": 1.0, "exposed": 0.5}


@dataclass
class Source:
    """A stage that draws real level-0 episodes of its own configuration."""

    config: Level0Config

    def episode_config(self) -> Level0Config:
        return self.config

    def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
        return level0env.reset(key, config)


def _config(weights: dict[str, float], *, seconds: float = 2.0, batch: int = 8, **extra: Any) -> Level0Config:
    return Level0Config(batch=batch, episode_seconds=seconds, reward_weights=weights, **extra)


def _weights(state: Level0State, term: str) -> list[float]:
    column = np.asarray(state.weights)[:, level0env.REWARD_TERMS.index(term)]
    return [float(v) for v in column.round(6)]


def test_rehearsal_counts_are_a_fixed_share_of_the_batch_split_evenly() -> None:
    assert rehearsal_counts(16, 0.25, 1) == [4]
    assert rehearsal_counts(16, 0.25, 2) == [2, 2]
    assert rehearsal_counts(16, 0.0, 2) == []
    assert rehearsal_counts(16, 0.25, 0) == []
    assert rehearsal_counts(2, 0.9, 3) == []  # at least one own episode stays


def test_a_mixed_batch_holds_each_earlier_stage_episodes_with_its_own_reward_and_flags() -> None:
    own = Source(_config(POSITIONAL_WEIGHTS, primitives=True, batch=8))
    movement = Source(_config(MOVEMENT_WEIGHTS, batch=8))
    aim = Source(_config(AIM_WEIGHTS, batch=8))
    state, obs, steps = mix_episodes(own, [movement, aim], 0.5, jax.random.key(3))
    assert steps is None
    assert obs.time.shape[0] == 8
    assert state.step.shape[0] == 8
    # 4 own episodes, then 2 of the first earlier stage, then 2 of the second.
    assert _weights(state, "exposed") == [0.5] * 4 + [0.0] * 4
    assert _weights(state, "goal") == [0.0] * 4 + [2.0] * 2 + [0.0] * 2
    assert np.asarray(state.primitives).tolist() == [True] * 4 + [False] * 4
    assert _weights(state, "hit") == [1.0] * 4 + [0.0] * 2 + [1.0] * 2


def test_stages_of_different_lengths_stack_and_the_rollout_runs_the_longest() -> None:
    own = Source(_config(AIM_WEIGHTS, seconds=2.0))
    movement = Source(_config(MOVEMENT_WEIGHTS, seconds=3.0))
    state, obs, steps = mix_episodes(own, [movement], 0.25, jax.random.key(3))
    assert steps == 30
    assert np.asarray(state.steps).tolist() == [20] * 6 + [30] * 2
    assert state.route.shape[0] == obs.time.shape[0] == 8


def test_zero_share_draws_exactly_the_stage_own_batch() -> None:
    own = Source(_config(AIM_WEIGHTS))
    movement = Source(_config(MOVEMENT_WEIGHTS, seconds=3.0))
    key = jax.random.key(5)
    plain, plain_obs = own.draw_episodes(key, own.config)
    mixed, mixed_obs, steps = mix_episodes(own, [movement], 0.0, key)
    assert steps is None
    for left, right in zip(jax.tree.leaves(plain), jax.tree.leaves(mixed), strict=True):
        if left.dtype == jax.random.key(0).dtype:
            left, right = jax.random.key_data(left), jax.random.key_data(right)  # noqa: PLW2901
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    np.testing.assert_array_equal(np.asarray(plain_obs.position), np.asarray(mixed_obs.position))


def test_a_ppo_step_on_a_mixed_length_batch_updates_the_policy_with_finite_numbers(tmp_path: Path) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=8, episode_seconds=2.0, ppo_epochs=2)
    trainer = Trainer(tmp_path, config)
    state = trainer._initial()
    own = Source(trainer.env)
    longer = Source(replace(trainer.env, episode_seconds=3.0, reward_weights=MOVEMENT_WEIGHTS))
    env_state, obs, steps = mix_episodes(own, [longer], 0.25, jax.random.key(1))
    assert steps == 30
    params, _, logged = trainer._ppo_step(
        state.params, trainer.ppo_optimizer.init(state.params), env_state, obs, jax.random.key(2), steps=steps
    )
    assert all(np.isfinite(float(v)) for v in logged.values())
    assert any(
        not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(state.params), strict=True)
    )


def test_rollout_parts_give_each_run_of_one_length_in_batch_order() -> None:
    own = Source(_config(AIM_WEIGHTS, seconds=2.0))
    movement = Source(_config(MOVEMENT_WEIGHTS, seconds=3.0))
    aim = Source(_config(AIM_WEIGHTS, seconds=2.0))
    assert rollout_parts(own, [movement], 0.25) == ((6, 20), (2, 30))
    assert rollout_parts(own, [movement, aim], 0.5) == ((4, 20), (2, 30), (2, 20))
    # Neighbouring parts of one length are rolled out together.
    assert rollout_parts(own, [aim, movement], 0.5) == ((6, 20), (2, 30))
    assert rollout_parts(own, [aim], 0.25) is None
    assert rollout_parts(own, [movement], 0.0) is None


def test_with_own_lengths_each_part_plays_only_its_own_steps(tmp_path: Path) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=8, episode_seconds=2.0, ppo_epochs=2)
    trainer = Trainer(tmp_path, config)
    params = trainer._initial().params
    own = Source(trainer.env)
    longer = Source(replace(trainer.env, episode_seconds=3.0, reward_weights=MOVEMENT_WEIGHTS))
    env_state, obs, _ = mix_episodes(own, [longer], 0.25, jax.random.key(1))
    parts = rollout_parts(own, [longer], 0.25)
    key = jax.random.key(2)
    x, *_, rewards, _stats = trainer._collect(params, env_state, obs, key, parts=parts)
    assert np.asarray(rewards).shape == (30, 8)
    # The short episodes stop after their 20 steps; the long ones play all 30.
    assert not np.asarray(x)[20:, :6].any()
    assert np.asarray(x)[20:, 6:].any()
    # Each part plays as a rollout of that part alone, for its own steps.
    alone = level0env.episode_leaves(lambda a: a[:6], env_state)
    x_alone, *_ = trainer._collect(params, alone, jax.tree.map(lambda a: a[:6], obs), key, 20)
    np.testing.assert_array_equal(np.asarray(x)[:20, :6], np.asarray(x_alone))
    new, _, logged = trainer._ppo_step(
        params, trainer.ppo_optimizer.init(params), env_state, obs, key, steps=30, parts=parts
    )
    assert all(np.isfinite(float(v)) for v in logged.values())
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(new), jax.tree.leaves(params), strict=True))


@dataclass
class _Recorder:
    """A trainer that records the arguments of its PPO step."""

    config: TrainConfig
    calls: list[dict[str, Any]] = field(default_factory=list)

    def _ppo_step(self, *args: Any, **kwargs: Any) -> tuple[Any, Any, Any]:
        self.calls.append(kwargs)
        return None, None, {}


@pytest.mark.parametrize(("own_lengths", "expected"), [(False, None), (True, ((6, 20), (2, 30)))])
def test_the_own_lengths_switch_rolls_out_the_parts_on_their_own(
    own_lengths: bool, expected: tuple[tuple[int, int], ...] | None
) -> None:
    @dataclass
    class Stage(Source, Rehearsing):
        pass

    stage = Stage(_config(AIM_WEIGHTS, seconds=2.0))
    stage.rehearse_with(0.25, [Source(_config(MOVEMENT_WEIGHTS, seconds=3.0))])
    trainer = _Recorder(TrainConfig(rehearsal_own_lengths=own_lengths))
    ppo_on_mix(stage, trainer, None, None, jax.random.key(0), iteration=4)
    batch = {"steps": 30, "parts": expected, "own_episodes": 6, "sources": (6, 2)}
    assert trainer.calls == [{"iteration": 4, "critic_only": False, **batch}]


@dataclass
class Rehearsed(Synthetic, Rehearsing):
    """A synthetic stage that also draws episodes, recording what the trainer set up."""

    sets: list[tuple[float, int]] = field(default_factory=list)

    def episode_config(self) -> Level0Config:
        return _config(AIM_WEIGHTS, batch=16)

    def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
        return level0env.reset(key, config)

    def rehearse_with(self, share: float, earlier: Any) -> None:
        super().rehearse_with(share, earlier)
        self.sets.append((share, len(earlier)))


def _run(folder: Path, share: float | None, first_scores: list[float]) -> tuple[Rehearsed, Rehearsed, Path]:
    one, two = Rehearsed(first_scores), Rehearsed([0.9, 0.9, 0.9])
    stages = (_stage("one"), _stage("two", "one"))
    CurriculumTrainer(
        folder,
        {"one": one, "two": two},
        stages=stages,
        checkpoint_every=EVERY,
        rehearsal_share=0.0 if share is None else share,
    ).run()
    return one, two, folder


def test_the_second_stage_rehearses_the_first_stage_that_passed_and_the_status_says_so(tmp_path: Path) -> None:
    one, two, folder = _run(tmp_path, 0.25, [0.5, 0.75, 0.9375, 0.875, 0.90625])
    assert one.sets == [(0.25, 0)]
    assert two.sets == [(0.25, 1)]
    status = _status(folder)
    assert "rehearsal" not in status["one"]
    assert status["two"]["rehearsal"] == {"share": 0.25, "stages": ["one"], "episodes": {"one": 4}}


def test_a_stage_that_did_not_pass_is_never_rehearsed(tmp_path: Path) -> None:
    # Still improving, below the line, to the cap: a stalled stage would end before its cap instead.
    one, two = Rehearsed([0.3 + 0.01 * i for i in range(20)]), Rehearsed([0.9, 0.9, 0.9])
    stages = (_stage("one"), _stage("two", "one"))
    CurriculumTrainer(
        tmp_path, {"one": one, "two": two}, stages=stages, checkpoint_every=EVERY, continue_after_cap=True
    ).run()
    assert not _status(tmp_path)["one"]["passed"]
    assert two.sets == [(0.0, 0)]
    assert "rehearsal" not in _status(tmp_path)["two"]


def test_a_failed_stage_the_run_advanced_past_is_rehearsed(tmp_path: Path) -> None:
    one, two = Rehearsed([0.5, 0.5, 0.5]), Rehearsed([0.9, 0.9, 0.9])
    stages = (_stage("one"), _stage("two", "one"))
    CurriculumTrainer(
        tmp_path,
        {"one": one, "two": two},
        stages=stages,
        checkpoint_every=EVERY,
        advance_on_fail=True,
        rehearsal_share=0.25,
    ).run()
    status = _status(tmp_path)
    assert not status["one"]["passed"]
    assert two.sets == [(0.25, 1)]
    assert status["two"]["rehearsal"] == {"share": 0.25, "stages": ["one"], "episodes": {"one": 4}}


def test_zero_share_writes_the_same_bytes_as_a_run_without_the_key(tmp_path: Path) -> None:
    scores = [0.5, 0.75, 0.9375, 0.875, 0.90625]
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
    _run(tmp_path / "a", 0.0, scores)
    _run(tmp_path / "b", None, scores)
    names = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    assert names
    for name in names:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    assert "rehearsal" not in _status(tmp_path / "a")["two"]


def test_a_share_of_one_or_more_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CurriculumError):
        CurriculumTrainer(tmp_path, {}, rehearsal_share=1.0)


def test_the_stage_page_names_the_rehearsed_stages() -> None:
    html = site._retention_section(
        {"rehearsal": {"share": 0.25, "stages": ["level0-1-movement"], "episodes": {"level0-1-movement": 4}}}
    )
    assert "4 per batch" in html
    assert "earlier stages" in html
    assert site._retention_section({}) == ""


@pytest.mark.parametrize("rays", [0, 8])
def test_stages_whose_map_tables_have_different_sizes_stack_in_one_mixed_batch(rays: int) -> None:
    # One stage pads its tables wider than the other's maps need, as a stage with its own region set does.
    own = Source(_config(AIM_WEIGHTS, rays=rays))
    wide = Source(_config(MOVEMENT_WEIGHTS, rays=rays, min_areas=40, min_degree=9))
    narrow_areas, narrow_degree = level0tables.table_shape(own.config)
    assert (narrow_areas, narrow_degree) < (40, 9)
    for first, second in ((own, wide), (wide, own)):
        state, obs, _ = mix_episodes(first, [second], 0.25, jax.random.key(3))
        assert state.visible.shape[1:] == (40, 40)
        assert state.centers.shape[1:] == (40, 3)
        assert state.step.shape[0] == obs.time.shape[0] == 8


def test_stages_with_different_gun_modes_stack_with_the_mixing_stage_gun_tables() -> None:
    own = Source(_config(AIM_WEIGHTS, guns="aim"))
    movement = Source(_config(MOVEMENT_WEIGHTS))
    state, obs, _steps = mix_episodes(own, [movement], 0.25, jax.random.key(3))
    assert state.gun_table is not None
    assert state.step.shape[0] == obs.time.shape[0] == 8
    assert np.asarray(state.gun_unlimited).tolist() == [True] * 8


def test_a_gunless_stage_rehearsed_with_a_drawn_weapon_is_sized_as_it_is_drawn() -> None:
    # The movement part is drawn with the aim stage's gun, which with the weapon draw adds the rack time: its
    # route points and steps are those of the drawn configuration, not of the movement stage's own.
    loadout = {"target_health": True, "episode_loadout": True, "weapon_draw": True}
    own = Source(_config(AIM_WEIGHTS, guns="aim", **loadout))
    movement = Source(_config(MOVEMENT_WEIGHTS, seconds=3.0, **loadout))
    drawn = replace(movement.config, guns="aim")
    points = level0env.route_points(drawn)
    assert points > level0env.route_points(movement.config)
    assert drawn.steps > max(movement.config.steps, own.config.steps)
    state, obs, steps = mix_episodes(own, [movement], 0.25, jax.random.key(3))
    assert steps == drawn.steps
    assert np.asarray(state.steps).tolist() == [own.config.steps] * 6 + [drawn.steps] * 2
    assert rollout_parts(own, [movement], 0.25) == ((6, own.config.steps), (2, drawn.steps))
    # Every episode carries its drawn loadout and gun.
    for leaf in (state.loadout_ammo, state.loadout_armour, state.loadout_weapon, state.drawn_gun_table, obs.own_weapon):
        assert leaf is not None
        assert jax.tree.leaves(leaf)[0].shape[0] == 8
    # Every per-episode array (the route, the buffers, the loadout) and the observation have the shapes of an
    # ordinary batch of the stage with the drawn movement's route points.
    plain, plain_obs = own.draw_episodes(jax.random.key(4), replace(own.config, min_route_points=points))
    for name in Level0State._fields:
        if name not in level0env.SHARED_FIELDS:
            mixed_shapes = [leaf.shape for leaf in jax.tree.leaves(getattr(state, name))]
            assert mixed_shapes == [leaf.shape for leaf in jax.tree.leaves(getattr(plain, name))], name
    assert [leaf.shape for leaf in jax.tree.leaves(obs)] == [leaf.shape for leaf in jax.tree.leaves(plain_obs)]


def test_stages_that_play_different_gun_tables_do_not_mix() -> None:
    own = Source(_config(AIM_WEIGHTS, guns="aim", weapon="weapon_m4a1"))
    other = Source(_config(MOVEMENT_WEIGHTS, guns="aim", weapon="weapon_m249"))
    with pytest.raises(ValueError, match="gun_table"):
        mix_episodes(own, [other], 0.25, jax.random.key(3))


def test_own_return_scores_only_the_stage_own_episodes_of_a_mixed_batch(tmp_path: Path) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=8, episode_seconds=2.0, ppo_epochs=1)
    trainer = Trainer(tmp_path, config)
    state = trainer._initial()
    # The own episodes pay path error on every step, so their return is never 0. The trainer's own weights pay
    # outcomes only, which an untrained policy rarely earns in a 2 s episode.
    own = Source(replace(trainer.env, reward_weights={"path_error": 0.1, "hit": 1.0}))
    silent = Source(replace(trainer.env, reward_weights={"path_error": 0.0, "hit": 0.0}))
    env_state, obs, steps = mix_episodes(own, [silent], 0.25, jax.random.key(1))
    assert steps is None
    # Two of the eight episodes are rehearsed and earn nothing, so the batch mean is three quarters of the own mean.
    _, _, logged = trainer._ppo_step(
        state.params,
        trainer.ppo_optimizer.init(state.params),
        env_state,
        obs,
        jax.random.key(2),
        own_episodes=6,
    )
    assert float(logged["own_return"]) != 0.0
    assert float(logged["return"]) == pytest.approx(0.75 * float(logged["own_return"]), rel=1e-4)
    # With no split given, every episode counts as the stage's own.
    _, _, whole = trainer._ppo_step(
        state.params, trainer.ppo_optimizer.init(state.params), env_state, obs, jax.random.key(2)
    )
    assert float(whole["own_return"]) == pytest.approx(float(whole["return"]))


def test_stages_with_and_without_a_scenario_setup_mix_with_orders_on() -> None:
    # The aim stage draws its episodes through a scenario setup and the movement stage does not: both must give
    # every per-episode field the same structure, or the mix cannot concatenate them.
    from mapgen.sim import aimexam  # noqa: PLC0415

    aim_config = aimexam.aim_config(_config(AIM_WEIGHTS, orders=True, order_stage="aim"))

    @dataclass
    class SetupSource(Source):
        def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
            kinds = jax.numpy.arange(config.batch) % len(aimexam.KINDS)
            return aimexam.reset_kinds(key, replace(self.config, batch=config.batch, guns=config.guns), kinds)

    own = SetupSource(aim_config)
    movement = Source(_config(MOVEMENT_WEIGHTS, orders=True, order_stage="movement", guns="aim"))
    state, obs, _ = mix_episodes(own, [movement], 0.25, jax.random.key(3))
    assert state.placed_side.shape == (8,)
    assert state.step.shape[0] == obs.time.shape[0] == 8


def test_a_field_one_stage_leaves_off_is_named_when_the_stages_cannot_mix() -> None:
    @dataclass
    class Bare(Source):
        def draw_episodes(self, key: jax.Array, config: Level0Config) -> tuple[Level0State, Observation]:
            state, obs = level0env.reset(key, config)
            return state._replace(placed_side=None), obs

    own = Source(_config(AIM_WEIGHTS, orders=True))
    with pytest.raises(ValueError, match="placed_side"):
        mix_episodes(own, [Bare(_config(MOVEMENT_WEIGHTS, orders=True))], 0.25, jax.random.key(3))


def _plays_its_maps(state: Level0State, maps: tuple[Any, ...]) -> bool:
    """Whether the batch's map tables hold `maps` in order and each episode's route starts on an area centre of
    the map its `map_id` names."""
    centers = np.asarray(state.centers)
    held = all(np.allclose(centers[i][: len(m.centers)], np.asarray(m.centers, np.float32)) for i, m in enumerate(maps))
    starts = np.asarray(state.route)[:, 0]
    ids = np.asarray(state.map_id)
    return held and all(
        np.isclose(np.asarray(maps[m].centers, np.float32), start, atol=1e-3).all(axis=1).any()
        for m, start in zip(ids, starts, strict=True)
    )


@pytest.mark.parametrize("split", [2, 3])
def test_stages_that_play_different_maps_each_play_their_own_in_a_mixed_batch(split: int) -> None:
    # Movement plays its own region set (with ladder training, more regions than the later stages): the mixed
    # batch holds both stages' maps, and every episode reads the maps it was drawn on.
    maps = tuple(Level0Config().maps())
    assert len(maps) >= 2 + split
    own = Source(_config(AIM_WEIGHTS, fixed_maps=maps[:2]))
    movement = Source(_config(MOVEMENT_WEIGHTS, fixed_maps=maps[2 : 2 + split]))
    state, _, _ = mix_episodes(own, [movement], 0.5, jax.random.key(3))
    assert state.visible.shape[0] == state.centers.shape[0] == 2 + split
    map_ids = np.asarray(state.map_id).tolist()
    assert all(0 <= m < 2 for m in map_ids[:4])
    assert all(2 <= m < 2 + split for m in map_ids[4:])
    assert _plays_its_maps(state, maps[: 2 + split])
    # The joined tables are reused while the stages' tables stay the same.
    again, _, _ = mix_episodes(own, [movement], 0.5, jax.random.key(4))
    assert again.visible is state.visible


def test_stages_that_play_the_same_maps_keep_one_copy_of_the_tables() -> None:
    own = Source(_config(AIM_WEIGHTS))
    movement = Source(_config(MOVEMENT_WEIGHTS, seconds=3.0))
    maps = tuple(own.config.maps())
    state, _, _ = mix_episodes(own, [movement], 0.25, jax.random.key(3))
    assert state.visible.shape[0] == len(maps)
    assert _plays_its_maps(state, maps)


def test_a_gunless_stage_mixes_into_a_gun_stage_whose_weapon_draw_lengthens_the_episodes() -> None:
    own = Source(_config(AIM_WEIGHTS, guns="aim", weapon_draw=True, episode_loadout=True, target_health=True))
    movement = Source(
        _config(MOVEMENT_WEIGHTS, seconds=6.0, weapon_draw=True, episode_loadout=True, target_health=True)
    )
    drawn = replace(movement.config, guns="aim")
    assert level0env.route_points(drawn) > level0env.route_points(movement.config)
    state, obs, steps = mix_episodes(own, [movement], 0.25, jax.random.key(3))
    assert state.step.shape[0] == obs.time.shape[0] == 8
    assert steps == drawn.steps


def test_advantages_are_standardised_within_each_source_of_a_mixed_batch() -> None:
    from mapgen.sim.trainer import _standardise, _standardise_by_source  # noqa: PLC0415

    rng = np.random.default_rng(0)
    small = rng.normal(size=(10, 6)) * 0.003 + 0.1
    large = rng.normal(size=(10, 2)) * 1.0 + 5.0  # about 300 times the scale
    advantages = jnp.asarray(np.concatenate([small, large], axis=1), jnp.float32)
    valid = jnp.ones_like(advantages)
    out = np.asarray(_standardise_by_source(advantages, valid, (6, 2), False)).reshape(10, 8)
    for block in (out[:, :6], out[:, 6:]):
        assert block.mean() == pytest.approx(0.0, abs=1e-4)
        assert block.std() == pytest.approx(1.0, abs=1e-3)
    # Batch-wide standardising leaves the small source near zero.
    whole = np.asarray(_standardise(advantages.reshape(-1), None)).reshape(10, 8)
    assert whole[:, :6].std() < 0.05


def test_advantages_of_padded_episodes_do_not_count_in_their_source() -> None:
    from mapgen.sim.trainer import _standardise_by_source  # noqa: PLC0415

    advantages = jnp.asarray([[1.0, 100.0], [3.0, 300.0], [999.0, 999.0]], jnp.float32)
    valid = jnp.asarray([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]], jnp.float32)
    out = np.asarray(_standardise_by_source(advantages, valid, (1, 1), True)).reshape(3, 2)
    np.testing.assert_allclose(out[:2, 0], [-1.0, 1.0], atol=1e-4)
    np.testing.assert_allclose(out[:2, 1], [-1.0, 1.0], atol=1e-4)


def test_a_stage_without_rehearsal_standardises_over_the_whole_batch_as_before(tmp_path: Path) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=8, episode_seconds=2.0, ppo_epochs=1)
    trainer = Trainer(tmp_path, config)
    state = trainer._initial()
    own = Source(replace(trainer.env, reward_weights={"path_error": 0.1, "hit": 1.0}))
    env_state, obs, _ = mix_episodes(own, [], 0.0, jax.random.key(1))
    opt = trainer.ppo_optimizer.init(state.params)
    plain, _, _ = trainer._ppo_step(state.params, opt, env_state, obs, jax.random.key(2))
    one, _, _ = trainer._ppo_step(state.params, opt, env_state, obs, jax.random.key(2), sources=(8,))
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(one), strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))


def test_the_update_standardises_each_source_on_its_own_when_given_the_sources(tmp_path: Path) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=8, episode_seconds=2.0, ppo_epochs=1)
    trainer = Trainer(tmp_path, config)
    state = trainer._initial()
    # The own episodes pay a small path error each step; the rehearsed ones pay a reward about 300 times larger.
    own = Source(replace(trainer.env, reward_weights={"path_error": 0.001, "hit": 0.0}))
    loud = Source(replace(trainer.env, reward_weights={"path_error": 0.3, "hit": 0.0}))
    env_state, obs, _ = mix_episodes(own, [loud], 0.25, jax.random.key(1))
    opt = trainer.ppo_optimizer.init(state.params)
    key = jax.random.key(2)
    whole, _, _ = trainer._ppo_step(state.params, opt, env_state, obs, key, own_episodes=6)
    split, _, _ = trainer._ppo_step(state.params, opt, env_state, obs, key, own_episodes=6, sources=(6, 2))
    differs = [
        not np.allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-8)
        for a, b in zip(jax.tree.leaves(whole), jax.tree.leaves(split), strict=True)
    ]
    assert any(differs)
