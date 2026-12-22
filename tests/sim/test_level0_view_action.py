"""The level-0 policy's learned aim: what it sees of the target and its view, its action layout, the refusal of
checkpoints of the older layout and a few training steps of every level-0 stage."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen, serialization

from mapgen.sim import grenadeenv, level0env, trainer
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment
from tests.sim.level0_shared import SMALL, play, quick_compiles
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

LAG = 0.25
DT = 0.1


def _played(lag: float) -> level0env.Observation:
    ranges = {"reaction_time": (0.2, 0.2), "aim_spread": (0.0, 0.0), "tracking_lag": (lag, lag)}
    env = replace(SMALL, knob_ranges={**ranges, "decision_noise": (0.0, 0.0)}, dt=DT)
    return play(5, env, level0env.scripted_policy).observations


def _at(times: np.ndarray, points: np.ndarray, when: float) -> np.ndarray:
    return np.array([np.interp(when, times, points[:, axis]) for axis in range(3)])


def test_the_features_hold_the_targets_velocity_relative_to_the_bot_as_seen_tracking_lag_ago() -> None:
    seen = _played(LAG)
    target = seen.target_position  # steps x batch x 3, where it really is
    bot, yaw, pitch = seen.position, seen.yaw, seen.pitch
    played = np.asarray(jax.jit(jax.vmap(trainer.features))(seen))
    times = np.arange(len(played)) * DT
    lagged_any = False
    for k in range(1, len(played)):
        x = played[k]
        for b in range(target.shape[1]):
            when = times[k] - LAG
            now = _at(times[: k + 1], target[: k + 1, b], when)
            before = _at(times[: k + 1], target[: k + 1, b], when - DT)
            relative = (now - before) / DT - (bot[k, b] - bot[k - 1, b]) / DT
            rate = np.array([(yaw[k, b] - yaw[k - 1, b] + 180.0) % 360.0 - 180.0, pitch[k, b] - pitch[k - 1, b]]) / DT
            assert np.allclose(x[b, -7:-4] * RUN_SPEED, relative, atol=0.1)
            assert np.allclose(x[b, -4:-2] * trainer.VIEW_RATE_SCALE, rate, atol=0.05)
            assert np.allclose(x[b, 6:9] * trainer.SCALE, now - bot[k, b], atol=0.05)
            lagged_any |= not np.allclose(now, target[k, b], atol=1.0)
    assert lagged_any  # the target moved, so the lagged position is not where it is now


class _OldLevel0Net(linen.Module):
    """The level-0 network before the learned aim: no velocities in, an aim choice and no view change out."""

    hidden: int

    @linen.compact
    def __call__(self, x: Any) -> tuple[Any, Any, Any, Any]:
        actor = linen.tanh(linen.Dense(self.hidden)(linen.tanh(linen.Dense(self.hidden)(x))))
        mean, logits = linen.Dense(3)(actor), linen.Dense(5)(actor)
        critic = linen.tanh(linen.Dense(self.hidden)(linen.tanh(linen.Dense(self.hidden)(x))))
        log_std = self.param("log_std", linen.initializers.constant(-1.5), (3,))
        return mean, logits, log_std, linen.Dense(1)(critic)[..., 0]


CONFIG = trainer.TrainConfig(
    seed=3,
    hidden=8,
    ppo_iterations=2,
    rollout_episodes=2,
    ppo_epochs=1,
    episode_seconds=0.5,
    exam_episodes=2,
)


def _old_params() -> Any:
    return jax.jit(_OldLevel0Net(hidden=CONFIG.hidden).init)(jax.random.key(0), jnp.zeros((1, 18)))


def test_a_stage_refuses_a_checkpoint_of_the_older_network_layout() -> None:
    old = serialization.to_bytes({"params": _old_params()})
    with pytest.raises(trainer.TrainerError, match="another network layout"):
        AimEnvironment(CONFIG).start(old)


def test_a_run_refuses_to_resume_from_a_checkpoint_of_the_older_network_layout(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / trainer.CHECKPOINT_DIR).mkdir(parents=True)
    (run / trainer.CONFIG_NAME).write_text(CONFIG.model_dump_json(), encoding="utf-8")
    t = trainer.Trainer(run)
    params = _old_params()
    data = serialization.to_bytes({"params": params, "opt_state": t.ppo_optimizer.init(params), "step": 0})
    (run / trainer.CHECKPOINT_DIR / "step-00000000.msgpack").write_bytes(data)
    with pytest.raises(trainer.TrainerError, match="another network layout"):
        t.run()


def _changed(before: Any, after: Any) -> bool:
    return any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after), strict=True))


def _movement_checkpoint(run_dir: Path) -> bytes:
    """The movement stage trained through its behaviour-cloning and PPO steps: its checkpoint."""
    movement = MovementEnvironment(CONFIG, run_dir)
    first = movement.start(None)
    state = first
    for step in range(CONFIG.steps):
        state = movement.step(state, step)
    assert _changed(first.params, state.params)
    return movement.save(state)


@pytest.fixture(scope="module")
def movement_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """One trained movement checkpoint shared by the stages that start from it: training it is most of their time."""
    with quick_compiles():
        return _movement_checkpoint(tmp_path_factory.mktemp("movement"))


@pytest.mark.xdist_group("movement-checkpoint")
@pytest.mark.parametrize("stage", [AimEnvironment, MoveAndShootEnvironment, PositionalEnvironment, GrenadeEnvironment])
def test_every_stage_trains_a_few_steps_from_the_movement_checkpoint(
    stage: Any, movement_checkpoint: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = stage(CONFIG)
    paid: list[float] = []
    if stage is not GrenadeEnvironment:
        # A new stage's critic starts at 0 and these tiny episodes pay no hits, so the stage alone has nothing to
        # learn from; its rehearsal of the movement stage pays the goal reward, as in the curriculum.
        env.rehearse_with(0.5, [MovementEnvironment(CONFIG, tmp_path)])
    if stage is GrenadeEnvironment:  # throws need a region with a collision mesh: the one-wall test region
        # It learns from how the rewards of one step's throws differ: of two throws, often neither is paid.
        env.train_config = replace(_config(FLOOR, WALL), batch=64)
        throw = grenadeenv.throw

        def watched(*arguments: Any) -> Any:
            result = throw(*arguments)
            paid.append(float(np.mean(np.asarray(result.reward) > 0.0)))
            return result

        monkeypatch.setattr(grenadeenv, "throw", watched)
    with quick_compiles():
        state = env.start(movement_checkpoint)
        started = state.params
        for step in range(2):
            state = env.step(state, step)
    if stage is GrenadeEnvironment:
        assert len(paid) == 2
        assert max(paid) > 0.0, "no throw was paid, so there was nothing to learn from"
    assert _changed(started, state.params)
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(state.params))
