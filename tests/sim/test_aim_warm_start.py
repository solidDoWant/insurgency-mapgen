"""The aim stage clones the scripted teacher before its PPO, whatever stage it starts from."""

from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import aimstage
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.trainer import TrainConfig

SMALL = TrainConfig(hidden=8, bc_steps=3, bc_episodes=4, bc_batch=16, rollout_episodes=4, episode_seconds=1.0)


def _leaves(params: object) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(params)]


def test_the_aim_stage_clones_the_teacher_before_ppo_from_a_new_network() -> None:
    cloned = AimEnvironment(SMALL).start(None)
    plain = AimEnvironment(SMALL.model_copy(update={"aim_bc_steps": 0})).start(None)
    assert any(not np.array_equal(a, b) for a, b in zip(_leaves(cloned.params), _leaves(plain.params), strict=True))
    assert cloned.step == 0


def test_a_resumed_aim_stage_is_not_cloned_again() -> None:
    env = AimEnvironment(SMALL)
    first = env.start(None)
    resumed = env.start(env.save(first))
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(resumed.params), _leaves(first.params), strict=True))


def test_the_aim_cloning_stops_early_when_the_plateau_rule_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SMALL.model_copy(
        update={"aim_bc_steps": 6, "bc_plateau_exams": 1, "checkpoint_every": 2, "exam_episodes": 4}
    )
    env = AimEnvironment(config)
    counts: list[int] = []
    real = env.trainer.train_steps

    def counted(state: Any, base: Any, count: int) -> Any:
        counts.append(count)
        return real(state, base, count)

    monkeypatch.setattr(env.trainer, "train_steps", counted)
    monkeypatch.setattr(
        aimstage, "warm_up_plateau", lambda exams, checks, steps, key: "flat" if len(exams) == 2 else None
    )
    env.start(None)
    assert counts == [2, 2]  # stopped after the second exam, not run to 6
    assert "flat" in env.exam(env.start(None))["warm_up_stop"]


def test_the_aim_cloning_runs_on_while_the_hit_rate_in_sight_still_rises(monkeypatch: pytest.MonkeyPatch) -> None:
    # The hold-out return is the route's, flat after a few steps; the rule must judge the aim by its hits.
    config = SMALL.model_copy(update={"aim_bc_steps": 8, "bc_plateau_exams": 1, "checkpoint_every": 2})
    env = AimEnvironment(config)
    counts: list[int] = []

    def counted(state: Any, base: Any, count: int) -> Any:
        counts.append(count)
        state.step += count
        return state, None, None

    def exam(state: Any) -> dict[str, Any]:
        policy = {"return": -5.0, "hit_rate_in_sight_static": 0.1 * state.step}
        return {"holdout": {"policy": policy}}

    monkeypatch.setattr(env.trainer, "train_steps", counted)
    monkeypatch.setattr(env, "exam", exam)
    monkeypatch.setattr(env.trainer, "_release_cloning_data", lambda: None)
    env.warm_start(env.trainer._initial().params)
    assert counts == [2, 2, 2, 2]
    assert env.warm_up_stop is None
