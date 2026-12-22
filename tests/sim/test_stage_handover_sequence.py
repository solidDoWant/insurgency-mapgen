"""The hand-over over the stages the level-0 curriculum builds, with the switches of the gate run's config
(`trainer/config.yaml`) and tiny sizes: each stage loads the checkpoint of the one before it, warms its critic, takes
one PPO step, runs its exam and saves."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import trainer as trainer_module
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.rehearsal import ppo_on_mix, warm_pending_critic
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.skillsources import LEVEL0_SOURCES, starts_group
from mapgen.sim.trainer import TrainConfig, features, level0_checkpoint, read_config
from tests.conftest import trim_heap
from tests.sim.level0_shared import quick_compiles

# The rounds of the critic on one batch, and the least share of each source's variance it explains after them.
ROUNDS = 20
EXPLAINED = 0.1
GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
TINY = {
    "hidden": 8,
    # Enough that each of the three earlier stages has five episodes at the gate's rehearsal share.
    "rollout_episodes": 64,
    "exam_episodes": 4,
    "episode_seconds": 3.0,
    "critic_warmup_iterations": 2,
    # An untrained bot hits nothing. These make it earn something in every source of so small a batch: more episodes of
    # each earlier stage, and pay for the goal and the time as well as for hits.
    "rehearsal_share": 0.5,
    "exam_rewards": True,
    "ppo_learning_rate": 3e-3,
    "ppo_iterations": 2,
    "aim_iterations": 2,
    "shoot_iterations": 2,
    "positional_iterations": 2,
}


def gate_config() -> TrainConfig:
    """The gate run's config with sizes small enough for CPU JAX; every switch is the gate's."""
    return read_config(GATE_CONFIG).model_copy(update=TINY)


def _free_programs() -> None:
    """Drop the programs a stage compiled. Kept over the whole sequence they fill a CI pod's memory."""
    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
    trim_heap()


def _leave_out_the_scripted_bots(env: Any) -> None:
    """Give the exam of `env` the learner's own scores in the place of the scripted bots'. Those bots read nothing that
    a hand-over passes on, and compiling their games takes most of an exam's time here."""
    scores: dict[bool, Any] = {}
    score = env._score

    def scored(policy: Any, holdout: bool, seed: int) -> Any:
        result = score(policy, holdout, seed)
        scores.setdefault(holdout, result)
        return result

    env._score = scored
    env._scripted = SimpleNamespace(get=lambda split, *_args, **_context: scores[split == "holdout"])


def _actor_outputs(env: Any, params: Any, obs: Any) -> tuple[np.ndarray, np.ndarray]:
    x = features(obs, env.config.senses)
    mean, logits, _, _ = env.trainer._apply(params, x)
    return np.asarray(mean), np.asarray(logits)


def _explained_by_source(env: Any, params: Any, key: Any) -> list[list[float]]:
    """How much of each source's variance the critic explains while it trains alone on one batch of the stage's mix, at
    every tenth round. The batch stays the same: at this size, new episodes pay too seldom to tell a critic that learns
    from one that does not. A critic that cannot tell the sources apart, or that a hand-over left with the values of
    another stage, stays at or below 0 for one of them."""
    opt_state = env.trainer.ppo_optimizer.init(params)
    history = []
    for iteration in range(ROUNDS + 1):
        params, opt_state, logged = ppo_on_mix(env, env.trainer, params, opt_state, key, iteration=0, critic_only=True)
        if iteration % 10 == 0:
            history.append([float(logged[f"unseen_explained_{i}"]) for i in range(1 + len(env.rehearsed))])
    return history


def _critic_moved(before: Any, after: Any) -> bool:
    """Whether a parameter differs. The warm-up leaves the actor's alone, which the actor's outputs show."""
    pairs = zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True)
    return any(not np.array_equal(a, b) for a, b in pairs)


def _log_std(params: Any) -> np.ndarray:
    return np.asarray(params["params"]["log_std"])


@pytest.fixture(scope="module")
def sequence(tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[dict[str, Any]]]:
    with quick_compiles():
        yield _hand_over(tmp_path_factory.mktemp("movement"))


def _hand_over(folder: Path) -> list[dict[str, Any]]:
    config = gate_config()
    movement = MovementEnvironment(config, folder)
    stages: list[Any] = [
        movement,
        AimEnvironment(config),
        MoveAndShootEnvironment(config),
        PositionalEnvironment(config),
    ]
    saved = movement.save(movement.start(None))
    done: list[Any] = [movement]
    records: list[dict[str, Any]] = [{"env": movement, "saved": saved, "previous": None}]
    for env in stages[1:]:
        env.rehearse_with(config.rehearsal_share, done)
        # Every earlier stage is a source of the mix, or the critic is not tested on it.
        counts = env.episode_counts(config.rollout_episodes)
        assert len(counts) == len(done)
        assert min(counts) >= 1
        state = env.start(saved)
        assert state.step == 0
        key = jax.random.key(7)
        obs = env.draw_episodes(key, env.episode_config())[1]
        # What the stage before computes with its own network, so a load that changes the actor shows.
        carried = done[-1].trainer.params_from_bytes(level0_checkpoint(saved))
        before = _actor_outputs(done[-1], carried, obs)
        at_load = _actor_outputs(env, state.params, obs)
        warmed = warm_pending_critic(env, state, key)
        warm_history = env.warm_history
        explained = _explained_by_source(env, state.params, key)
        after_warm_up = _actor_outputs(env, warmed.params, obs)
        stepped = env.step(warmed, 0)
        _leave_out_the_scripted_bots(env)
        exam = env.exam(stepped)
        previous = saved
        saved = env.save(stepped)
        records.append(
            {
                "env": env,
                "saved": saved,
                "previous": previous,
                "before": before,
                "at_load": at_load,
                "after_warm_up": after_warm_up,
                "after_step": _actor_outputs(env, stepped.params, obs),
                "warm_history": warm_history,
                "critic_moved": _critic_moved(state.params, warmed.params),
                "explained": explained,
                "carried_log_std": _log_std(carried),
                "start_log_std": _log_std(state.params),
                "exam": exam,
            }
        )
        done.append(env)
        _free_programs()
    return records


def test_each_stage_keeps_the_actor_it_loads_while_the_critic_warms(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        for name in ("at_load", "after_warm_up"):
            for want, got in zip(record["before"], record[name], strict=True):
                np.testing.assert_array_equal(got, want)


def test_each_stage_warms_its_critic_on_every_source(sequence: list[dict[str, Any]]) -> None:
    for position, record in enumerate(sequence[1:], start=1):
        assert len(record["warm_history"]) == position + 1
        assert all(len(source) > 0 for source in record["warm_history"])
        assert record["critic_moved"]


def test_each_stage_trains_the_actor_after_the_warm_up(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        assert not np.array_equal(record["after_step"][0], record["after_warm_up"][0])


def test_the_first_stage_of_a_group_starts_with_the_initial_noise(sequence: list[dict[str, Any]]) -> None:
    initial = gate_config().initial_log_std
    for record in sequence[2:]:  # the movement stage here saves its untrained noise, which is the initial one
        assert not np.allclose(record["carried_log_std"], initial, atol=1e-6)
        np.testing.assert_allclose(record["start_log_std"], initial)


def test_a_later_stage_of_a_group_keeps_the_noise_it_loads(
    sequence: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    one_group = tuple(replace(s, group="aim") if s.name == "move-and-shoot" else s for s in LEVEL0_SOURCES)
    monkeypatch.setattr(trainer_module, "starts_group", partial(starts_group, sources=one_group))
    record = sequence[2]
    start = trainer_module.stage_start(record["env"].trainer, "shoot", record["previous"])
    np.testing.assert_array_equal(_log_std(start.params), record["carried_log_std"])


def test_each_stage_runs_its_exam_and_saves_a_checkpoint_the_next_stage_loads(sequence: list[dict[str, Any]]) -> None:
    for record in sequence[1:]:
        assert set(record["exam"]) >= {"training", "holdout"}
        assert record["saved"] != record["previous"]


def test_the_critic_explains_variance_on_every_source(sequence: list[dict[str, Any]]) -> None:
    for position, record in enumerate(sequence[1:], start=1):
        explained = record["explained"]
        # The stage's own episodes and those of every stage before it.
        assert len(explained[0]) == position + 1
        # A source whose episodes all paid the same stays at 0 and fails here too.
        assert min(explained[-1]) > EXPLAINED, explained
