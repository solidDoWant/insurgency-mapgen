"""Whether a level-0 skill can be learned in this simulator, measured on CPU in minutes.

`probe` trains a few new networks on a skill (`mapgen.sim.level0skills`) with the trainer's own PPO and a small batch,
each from its own seed, and gives three measurements of the skill:

- the share of episodes that a new network's policy, with its exploration noise, is paid for: with none, PPO has
  nothing to climb;
- how the advantage correlates with how far the bot's actions went the way the skill has to learn (turning toward the
  point, walking toward the move point), under that same policy: at 0, the reward says nothing about the action it
  should teach. The aim skills take it over steps. The walking skills take the return and the way over episodes
  (`BY_EPISODE`);
- the skill's main exam metric of each network before and after the training, on the same episodes of the exam (none
  of them easy).

`learned` judges them. It is not an exam: it says that a skill is learnable here, not that a policy is good enough.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io, level0orderinput, level0skills
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0skills import Skill
from mapgen.sim.trainer import TrainConfig, Trainer, _episode_ends, _greedy, features, initial_params, to_intent

# How many standard errors a measurement must be above "nothing" to count.
SIGMAS: Final = 3.0
# The fewest episodes the new networks must be paid for, over all of them.
MIN_PAID: Final = 30
# The batches each new network plays for those two measurements: rewards are rare at the start and playing is cheap.
FIRST_BATCHES: Final = 8
# The columns of `level0io.level0_features` with the view error of the order's aim point, in units of a view output.
_AIM: Final = level0io.OWN_FEATURES - level0io.VIEW_ERROR_FEATURES
_AIM_TURN: Final = slice(_AIM + 3, _AIM + 5)
_TARGET_TURN: Final = slice(_AIM - 3, _AIM - 1)
# The ground axes of a move.
_GROUND: Final = 2


@dataclass(frozen=True)
class Probe:
    """What `probe` measured of one skill. Arrays have one entry (`before`, `after`: one row of episodes) for each
    seed."""

    skill: str
    paid: np.ndarray  # episodes the new network's sampled policy was paid for
    correlation: float  # of the advantage with the key action, over every seed's first batches
    samples: int  # the steps or episodes that correlation comes from
    before: np.ndarray  # seeds x episodes: the main metric of the new network
    after: np.ndarray  # seeds x episodes: the same episodes after the training

    def gains(self) -> tuple[np.ndarray, np.ndarray]:
        """Each seed's gain of the metric and its standard error, paired over the episodes."""
        gain = self.after - self.before
        return gain.mean(axis=1), gain.std(axis=1, ddof=1) / np.sqrt(gain.shape[1])


def failures(result: Probe, *, least_gain: float) -> list[str]:
    """Why the skill does not count as learnable (empty: it does): too few paid episodes, an advantage that does not
    point to the key action, or a seed whose gain is inside the noise band or under `least_gain`."""
    found = []
    if result.paid.sum() < MIN_PAID:
        found.append(f"the new networks were paid for {int(result.paid.sum())} episodes")
    band = SIGMAS / np.sqrt(result.samples)
    if not result.correlation > band:
        found.append(f"the advantage does not follow the key action: {result.correlation:.3f}, noise {band:.3f}")
    for seed, (gain, error) in enumerate(zip(*result.gains(), strict=True)):
        if not gain > max(SIGMAS * error, least_gain):
            found.append(f"seed {seed} gained {gain:.3f} (standard error {error:.3f}, asked {least_gain})")
    return found


def _way(offset: Any) -> Any:
    """The direction of `offset` (last axis), 0 for none."""
    return offset / jnp.maximum(jnp.linalg.norm(offset, axis=-1, keepdims=True), 1e-6)


def _toward_view(columns: slice) -> Callable[[Any, Any, Any], Any]:
    def key_action(x: Any, action: Any, mean: Any) -> Any:
        way = _way(x[..., columns])
        return jnp.sum(way * (action - mean)[..., level0io.MOVE : level0io.GAUSSIAN], axis=-1)

    return key_action


def _toward_move_point(x: Any, action: Any, mean: Any) -> Any:
    del mean
    start = x.shape[-1] - level0orderinput.ORDER_FEATURES
    offset = _way(x[..., start + 1 : start + 1 + _GROUND])
    # The motor walks toward the point the network names at the ordered speed, so only the direction counts.
    return jnp.sum(offset * _way(action[..., :_GROUND]), axis=-1)


# The skills whose correlation is taken over episodes: one step of a walk changes the end of it too little to show, and
# how far a whole walk went toward the point does show. It is compared with the return, not with an advantage, because
# the critic of a new network adds only noise to a whole episode. The others take it over steps, against the step's
# own noise.
BY_EPISODE: Final = ("walk", "ladders")
# How far an action went the way the skill has to learn, from the input, the sampled action and the policy's mean.
KEY_ACTIONS: Final[dict[str, Callable[[Any, Any, Any], Any]]] = {
    "walk": _toward_move_point,
    "ladders": _toward_move_point,
    "turn": _toward_view(_AIM_TURN),
    "static-fire": _toward_view(_TARGET_TURN),
    "track": _toward_view(_TARGET_TURN),
}


# The PPO steps a probe trains each skill for, and the least gain of its main metric it asks of every seed: about half
# of what the slowest seed gained when the probe was set.
ITERATIONS: Final[dict[str, int]] = {"walk": 120, "ladders": 120, "turn": 40, "static-fire": 40, "track": 40}
LEAST_GAINS: Final[dict[str, float]] = {"walk": 0.1, "ladders": 0.1, "turn": 0.2, "static-fire": 0.1, "track": 0.1}


def report(result: Probe) -> str:
    """The measurements of a probe on one line."""
    gains, errors = result.gains()
    seeds = ", ".join(
        f"{before:.3f} -> {after:.3f} (+{gain:.3f}, standard error {error:.3f})"
        for before, after, gain, error in zip(
            result.before.mean(axis=1), result.after.mean(axis=1), gains, errors, strict=True
        )
    )
    return (
        f"{result.skill}: {seeds}; paid episodes at the start {result.paid.tolist()}; advantage and key action "
        f"{result.correlation:.3f} (noise {SIGMAS / np.sqrt(result.samples):.3f})"
    )


def probe_config(**changes: Any) -> TrainConfig:
    """The trainer's configuration of a probe: a small batch, and a larger step and more noise than a long run's."""
    small: dict[str, Any] = {
        "orders": True,
        "rollout_episodes": 256,
        "ppo_learning_rate": 3e-3,
        "initial_log_std": -0.5,
    }
    return TrainConfig(**{**small, **changes})


def _first_batch(skill: Skill, trainer: Trainer, params: Any, start: tuple[Any, Any], key: Any) -> tuple[Any, ...]:
    """One batch of a new network's play from `start` (the state and the observation): the episodes it is paid for,
    and the advantage (or the return), the way of the key action and whether they count, by step or by episode."""
    (state, obs), c, steps = start, trainer.config, trainer.env.steps
    x, actions, _, values, rewards, *_ = trainer._collect_whole(params, state, obs, key, steps)
    inside = jnp.arange(steps)[:, None] < state.steps
    mean = trainer._apply(params, x)[0]
    toward = KEY_ACTIONS[skill.name](x, actions[..., : level0io.GAUSSIAN], mean)
    returns = jnp.sum(rewards * inside, axis=0)
    if skill.name in BY_EPISODE:
        # Time costs until the bot is there, so a step without a reward comes after its arrival.
        going = inside & (rewards != 0.0)
        toward = jnp.sum(toward * going, axis=0) / jnp.maximum(going.sum(axis=0), 1)
        return jnp.sum(returns > 0.0), returns, toward, jnp.ones_like(returns)
    valid, scaled, discounts = _episode_ends(state.steps, rewards, c.gamma, steps)
    advantages = trainer._advantages(scaled, discounts, values / c.return_scale)
    return jnp.sum(returns > 0.0), advantages, toward, valid


def _correlation(advantages: Any, toward: Any, counted: Any) -> tuple[float, int]:
    """The correlation of the two over the entries that count, and how many those are. Each network (the first axis)
    is taken from its own mean: one that walks another way than the others and is paid more says nothing about the
    actions of either."""
    pairs = []
    for used, *both in zip(np.asarray(counted, bool), np.asarray(advantages), np.asarray(toward), strict=True):
        pairs.append(np.stack([value[used] - value[used].mean() for value in both]))
    joined = np.concatenate(pairs, axis=1)
    return float(np.corrcoef(joined)[0, 1]), joined.shape[1]


def probe(
    skill: Skill,
    *,
    seeds: int = 3,
    iterations: int = 40,
    exam_episodes: int = 512,
    config: TrainConfig | None = None,
    seen: Callable[[Any], Any] = lambda x: x,
) -> Probe:
    """Train `seeds` new networks on `skill` for `iterations` PPO steps and measure it. `seen` changes the network's
    input (a control hides what the skill needs and must fail)."""
    c = probe_config() if config is None else config
    c = c.model_copy(update={"ladder_training": bool(skill.config.get("ladder_training", False))})
    base = Level0Config(batch=c.rollout_episodes, map_seeds=2, falling=True)
    env = skill.environment(base)
    exam = skill.environment(replace(base, batch=exam_episodes), exam=True)
    with tempfile.TemporaryDirectory() as folder:
        trainer = Trainer(Path(folder), c)
    trainer.env = env
    tables = level0env.map_tables(env)
    apply = trainer._apply
    trainer._apply = lambda params, x: apply(params, seen(x))  # type: ignore[method-assign]

    def episodes(key: Any, played: Level0Config) -> tuple[Any, Any]:
        state, obs = level0skills.draw(skill, key, played, tables)
        return level0env.with_tables(state, tables), obs

    def starts(params: Any, key: Any) -> tuple[Any, ...]:
        paid, *rest = jax.lax.map(
            lambda k: _first_batch(skill, trainer, params, episodes(k, env), k), jax.random.split(key, FIRST_BATCHES)
        )
        return paid.sum(), *rest

    def train(params: Any, opt_state: Any, key: Any) -> Any:
        def step(carry: Any, i: Any) -> tuple[Any, None]:
            k = jax.random.fold_in(key, i)
            state, obs = episodes(k, env)
            params, opt_state, _ = trainer._ppo(*carry, state, obs, k, iteration=i, steps=env.steps)
            return (params, opt_state), None

        (params, _), _ = jax.lax.scan(step, (params, opt_state), jnp.arange(iterations))
        return params

    def examine(params: Any, key: Any) -> Any:
        state, obs = episodes(key, exam)

        def step(carry: Any, _: Any) -> tuple[Any, Any]:
            state, obs = carry
            action = _greedy(*trainer._apply(params, features(obs, c.senses))[:2])
            result = level0env.step(state, to_intent(obs, action))
            return (result.state, result.observation), result.info

        _, info = jax.lax.scan(step, (state, obs), None, length=exam.steps)
        return skill.measure(info)

    nets = [initial_params(trainer.net, c.model_copy(update={"seed": seed})) for seed in range(seeds)]
    params = jax.tree.map(lambda *leaves: jnp.stack(leaves), *nets)
    opt_state = jax.vmap(trainer.ppo_optimizer.init)(params)
    keys = jax.random.split(jax.random.key(c.seed), seeds)
    scored = jax.jit(jax.vmap(examine, in_axes=(0, None)))
    paid, *followed = jax.jit(jax.vmap(starts))(params, keys)
    correlation, samples = _correlation(*followed)
    before = np.asarray(scored(params, jax.random.key(c.exam_seed)), np.float64)
    trained = jax.jit(jax.vmap(train))(params, opt_state, keys)
    after = np.asarray(scored(trained, jax.random.key(c.exam_seed)), np.float64)
    return Probe(skill.name, np.asarray(paid), correlation, samples, before, after)


__all__ = [
    "ITERATIONS",
    "KEY_ACTIONS",
    "LEAST_GAINS",
    "MIN_PAID",
    "SIGMAS",
    "Probe",
    "failures",
    "probe",
    "probe_config",
    "report",
]
