"""The level-1 trainer: a behaviour-cloning warm start from the scripted policy, then PPO against the league.

The policy is `AreaNet` (`mapgen.sim.level1areanet`): each learner scores the rows of its area set and moves to the
area of the chosen row. Level 0 is the scripted one, or a pinned level-0 network (`train`'s `level0`), and it stays
frozen: no gradient reaches it.

1. **Warm start.** Rounds are played with the scripted level-1 policy on both sides (`Demonstrator`). Each step of
   a learner gives one example: its observation, and the row of the area the scripted policy sends it to. The score
   head learns it by cross-entropy and the value head the discounted return of the scripted rounds.
2. **PPO.** `mapgen.sim.level1league.run_league_training` draws each episode's opponent from the league (self-play,
   the warm start, a past checkpoint or the scripted benchmark). The learner samples its rows (`Sampler`), the
   rounds are recorded, and one PPO update runs between iterations.

The reward counts outcomes only, per bot and decision step: the health it took from enemies, the health it lost,
the health of teammates it took, the time spent, and a bonus at the end of a round whose goal the learner reached
while the other side did not (a win; the same for every bot, outside the team share). In the many-v-many stages each
bot also gets a fixed share of the mean damage terms of its living teammates (`Rewards.team_share`). A death
ends the life's stream: nothing bootstraps across it. No term reads a position, a stance or a manoeuvre. The first
order of each round (the goal of the task) is scripted: it is the task, not a tactic, never an example.

Everything is seeded: the same config, regions and seed give the same checkpoint bytes on one machine.
"""

from __future__ import annotations

import functools
import json
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.sim import fingerprint, level0order, level1handover
from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.hostparts import LEVEL1, host_lines
from mapgen.sim.jaxbatch import unkeyed_hooks
from mapgen.sim.league import INITIAL_POLICY_NAME as INITIAL_NAME
from mapgen.sim.league import League, LeagueConfig
from mapgen.sim.level1areanet import AreaNet, critic_width_of, head_on, reads_guns
from mapgen.sim.level1cache import cache_round, is_cache_stage
from mapgen.sim.level1concentration import Concentration
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Level1Config,
    Level1Env,
    Level1Episode,
)
from mapgen.sim.level1exam import (
    LiveLevel0,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    give_orders,
    group_inputs,
    live_arguments,
    opponent_policy,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1heads import (
    HEAD_SIZES,
    heads_terms,
)
from mapgen.sim.level1league import EpisodeResult, Games, Pair, run_league_training
from mapgen.sim.level1learn import Batch, Rewards, Rollout, learning
from mapgen.sim.level1learned import critic_input, network_input
from mapgen.sim.level1loop import play_whole
from mapgen.sim.level1players import Network
from mapgen.sim.level1policy import IdleLevel1Policy, Level1Policy, ScriptedLevel1Policy, Seat
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP
from mapgen.sim.rehearsal import stopped_rising
from mapgen.sim.rl_league import HERStrategy, her_relabel
from mapgen.sim.rl_norm import (
    PopArtState,
    RunningStats,
    init_popart,
    init_running_stats,
    normalize_obs,
    popart_denormalize,
    popart_normalize,
    popart_update,
    twohot_decode,
    twohot_encode,
    update_running_stats,
)
from mapgen.sim.rl_ppo import (
    PPOBatch,
    PPOHyperParams,
    cast_bf16,
    cast_fp32,
    ppo_minibatch_update,
)
from mapgen.sim.settings import OWNER_SERVER, GameSettings

SCHEMA_NAME: Final = "level1_train"
SCHEMA_VERSION: Final = 2
CHECKPOINT_DIR: Final = "checkpoints"
# The key of the level 0 a checkpoint was trained over in its fingerprint file (`level0_identity`).
LEVEL0_CHECKPOINT_KEY: Final = "level0_checkpoint"
CHECKPOINT_SUFFIX: Final = ".msgpack"
METRICS_FILE: Final = "metrics.jsonl"
RESUME_FILE: Final = "resume.msgpack"
SUMMARY_FILE: Final = level1handover.SUMMARY_FILE
# The run folder's own copy of the checkpoint the stage started from, so a resumed run needs no other folder.
START_FILE: Final = f"start{CHECKPOINT_SUFFIX}"
# The phase of a `metrics.jsonl` line: an update of the whole network, or one of the value layer alone.
PPO: Final = "ppo"
CRITIC: Final = "critic"
# A return with less variance than this has nothing for a critic to explain.
NO_VARIANCE: Final = 1e-7


if TYPE_CHECKING:
    from mapgen.sim.level1rollouts import RolloutPool
    from mapgen.sim.level1team import Shipped


class Level1TrainError(ValueError):
    """A training run that failed."""


class Level1InputError(Level1TrainError):
    """A configuration, region set or resume request the trainer refuses before it plays; the run did not fail."""


def discount_for(horizon_seconds: float, step_seconds: float = DECISION_STEP) -> float:
    """The per-step discount for a horizon in seconds. At the reference step (`DECISION_STEP`) it is
    `1 - step / horizon`; at another step it keeps the same discount per second, so the horizon does not depend on
    the length of the decision step."""
    if not horizon_seconds > DECISION_STEP:
        raise Level1InputError(f"a horizon must be longer than the decision step ({DECISION_STEP} s)")
    return float((1.0 - DECISION_STEP / horizon_seconds) ** (step_seconds / DECISION_STEP))


def gae_lambda_for(horizon_seconds: float, step_seconds: float = DECISION_STEP) -> float:
    """The GAE lambda for an advantage horizon in seconds, converted as `discount_for` converts the discount."""
    return discount_for(horizon_seconds, step_seconds)


# The discount looks 10 s ahead; lambda is set from 2 s (gamma x lambda then reaches about 1.7 s).
# The p90 fight length of scripted bots (1.5 s one v one, 2.13 s many v many) is not used: they kill on first
# sight, so those fights are shorter than a learned policy's, and sizing from them would cut off the value of a kill
# (the hits it spares for the rest of the fight).
DISCOUNT_HORIZON_SECONDS: Final = 10.0
ADVANTAGE_HORIZON_SECONDS: Final = 2.0


@dataclass(frozen=True)
class Level1TrainConfig:
    seed: int = 0
    # PPO: `iterations` rounds of `episodes_per_iteration` groups against the league, one update after each.
    iterations: int = 4
    # Groups of rounds per iteration. Each setup is played as a seat-swapped pair, so this is twice the setups and even.
    episodes_per_iteration: int = 2
    checkpoint_every: int = 2
    ppo_epochs: int = 2
    ppo_learning_rate: float = 3e-4
    gamma: float = discount_for(DISCOUNT_HORIZON_SECONDS)
    gae_lambda: float = gae_lambda_for(ADVANTAGE_HORIZON_SECONDS)
    clip: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    # With the heads: the entropy the throw head keeps. A PPO loss term of `throw_entropy_weight * max(0, floor -
    # entropy)` keeps the head from collapsing onto "none".
    throw_entropy_floor: float = 0.1
    throw_entropy_weight: float = 1.0
    # The share of the setups whose goal is a weapon cache instead of an area (`mapgen.sim.level1cache`), in a run with
    # the heads and frags on. A model choice.
    cache_share: float = 0.25
    # A stage that starts from the checkpoint of an earlier one trains its new value layer alone first, for at most
    # `critic_warmup_iterations` of its `iterations`: until the best explained variance of the last
    # `critic_warmup_patience` ones is less than `critic_warmup_min_gain` above the best one before them.
    critic_warmup_iterations: int = 30
    critic_warmup_min_gain: float = 0.01
    critic_warmup_patience: int = 5
    # The share of the setups that have another goal than a cache in which the bots have a place for a new kit, and some
    # start with little ammunition (`mapgen.sim.level1supply`), in a combat run with the contract on. A model choice.
    supply_share: float = 0.1
    # The share of the setups of a stage with a cache in every round where nobody guards it, so that a policy learns to
    # destroy a cache before it learns to do so under fire. A model choice.
    unguarded_share: float = 0.25
    # Optional RL upgrade controls (defaults preserve legacy single-batch FP32 updates).
    num_minibatches: int = 1
    value_clip: float | None = None
    target_kl: float | None = None
    use_bf16: bool = False
    donate_buffers: bool = False
    use_obs_norm: bool = False
    obs_clip: float = 10.0
    use_popart: bool = False
    popart_beta: float | None = None
    use_symlog_value: bool = False
    twohot_bins: int = 255
    twohot_low: float = -20.0
    twohot_high: float = 20.0
    gru_hidden: int = 0
    rewards: Rewards = field(default_factory=Rewards)
    league: LeagueConfig = field(default_factory=LeagueConfig)

    def _validate_rl_options(self) -> None:
        if self.num_minibatches < 1:
            raise Level1InputError("num_minibatches must be at least 1")
        if self.value_clip is not None and self.value_clip <= 0.0:
            raise Level1InputError("value_clip must be positive when set")
        if self.target_kl is not None and self.target_kl <= 0.0:
            raise Level1InputError("target_kl must be positive when set")
        if self.obs_clip <= 0.0:
            raise Level1InputError("obs_clip must be positive")
        if self.twohot_bins < 2 or self.twohot_high <= self.twohot_low:
            raise Level1InputError("twohot_bins must be >= 2 and twohot_high > twohot_low")
        if self.gru_hidden < 0:
            raise Level1InputError("gru_hidden must be non-negative")

    def __post_init__(self) -> None:
        if self.ppo_epochs < 1:
            raise Level1InputError("ppo_epochs must be at least 1")
        if self.episodes_per_iteration < 2 or self.episodes_per_iteration % 2:
            raise Level1InputError(
                "episodes_per_iteration must be even and at least 2: each setup is played as a seat-swapped pair"
            )
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise Level1InputError("gamma and gae_lambda must be in [0, 1]")
        if not 0.0 <= self.cache_share <= 1.0:
            raise Level1InputError("cache_share must be in [0, 1]")
        if self.critic_warmup_iterations < 1 or self.critic_warmup_patience < 1 or self.critic_warmup_min_gain <= 0.0:
            raise Level1InputError("critic_warmup_iterations, _patience and _min_gain must be above 0")
        if not 0.0 <= self.supply_share <= 1.0:
            raise Level1InputError("supply_share must be in [0, 1]")
        if not 0.0 <= self.unguarded_share <= 1.0:
            raise Level1InputError("unguarded_share must be in [0, 1]")
        self._validate_rl_options()

    def ppo_hyperparams(self) -> PPOHyperParams:
        """Build the matching `rl_ppo.PPOHyperParams` bundle."""
        v_clip = self.value_clip if self.value_clip is not None else self.clip
        return PPOHyperParams(
            clip_eps=self.clip,
            value_clip_eps=v_clip,
            value_coef=self.value_coefficient,
            entropy_coef=self.entropy_coefficient,
            target_kl=self.target_kl,
            num_minibatches=self.num_minibatches,
            num_epochs=self.ppo_epochs,
            max_grad_norm=self.max_grad_norm,
            use_bf16=self.use_bf16,
        )


# Who can sit in a seat of a game, by their places in its `Seat`.
_LEARNER, _LEARNED, _SCRIPTED, _IDLE = range(4)


def _seated(
    env: Level1Env, tasks: tuple[Task, Task], learner: PolicyFactory, other: PolicyFactory, swapped: bool
) -> tuple[tuple[Level1Policy, Level1Policy], bool]:
    """The policies of the two teams, and whether each is a seat in a program that holds everybody who can sit there:
    the learner, a frozen network, the scripted benchmark and, in a stage with a cache, nobody. So neither the seating
    nor the opponent compiles anything. Where a policy is none of these, or the teams differ in size, they are just the
    two that play."""
    if swapped:
        plays = opponent_policy(env, tasks[0], other), learner(env, tasks[1])
    else:
        plays = learner(env, tasks[0]), opponent_policy(env, tasks[1], other)
    if len(env._team_players(LEARNER_TEAM)) != len(env._team_players(OPPONENT_TEAM)):
        return plays, False
    learns = plays[int(swapped)]
    if not isinstance(learns, Network) or learns.key is None:
        return plays, False
    seats: list[Level1Policy] = []
    for at, task in enumerate(tasks):
        mine = learns if (at == 1) == swapped else learner(env, task)
        assert isinstance(mine, Network)
        rival = plays[at] if (at == 1) != swapped and task.guarded else other(env, task)
        if isinstance(rival, Network) and rival.key is None and rival.net == mine.net:
            frozen, which = rival, _LEARNED
        elif type(rival) is ScriptedLevel1Policy:
            frozen, which = Network(mine.opening, mine.net, mine.params), _SCRIPTED
        else:
            return plays, False
        people: tuple[Any, ...] = (mine, frozen, scripted_benchmark(env, task))
        if is_cache_stage(env.config) and env.config.heads:
            people = (*people, IdleLevel1Policy(env))
        if (at == 1) == swapped:
            which = _LEARNER
        elif not task.guarded:
            which = _IDLE
        seats.append(Seat(people, which))
    return (seats[0], seats[1]), True


def play_recorded(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    learner: PolicyFactory,
    other: PolicyFactory,
    tasks: tuple[Task, Task],
    episode: Level1Episode,
    seed: int,
    tables: ExplosiveTables | None,
    rewards: Rewards,
    swapped: bool = False,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 1.0,
    level0: LiveLevel0 | None = None,
) -> Rollout:
    """Play one group as `play_group` does, in one call, with what the learner keeps of its decisions. All of it stays
    on the device (`mapgen.sim.level1learn`). With `swapped` the learner and `other` change seats, as in `play_group`:
    the learner has the second seat's goal and team, and its score, kills and deaths are its own.

    With `Level1Config.contract`, each bot pays the time weight of its order's urgency, a death with the goal
    undone adds the death time charge (`level1learn.death_time_charge`, discounted by `gamma`), and a bot gets
    `utility_done` once, at the decision after which its utility order is done."""
    round_map, config = cache_round(sim_map, replace(config, opponents="goals"), tasks)
    env = Level1Env(
        round_map, config, seed, episode=episode, explosive_tables=tables, **live_arguments(level0, sim_map)
    )
    if unkeyed := unkeyed_hooks(env.batch):
        raise Level1TrainError(f"these hooks have no trace_key, so every play would compile again: {unkeyed}")
    give_orders(env, tasks, seed)
    seat = OPPONENT_TEAM if swapped else LEARNER_TEAM
    (first, second), either = _seated(env, tasks, learner, other, swapped)
    keep, finish = learning(env, tasks, seat, rewards, gamma=gamma, gae_lambda=gae_lambda, either=either)
    policies = {LEARNER_TEAM: first, OPPONENT_TEAM: second}
    rollout: Rollout = play_whole(env, policies, seat, keep=keep, finish=finish, either=either)
    return rollout


def _once_per_play(rollout: Rollout) -> tuple[Games, np.ndarray[Any, Any] | None]:
    """What the host gets of a play: the score, kills and deaths of each round and the damage by ratio."""
    score, kills, deaths, damage = jax.device_get((rollout.score, rollout.kills, rollout.deaths, rollout.damage))
    return (score.astype(np.float64), kills.astype(np.float64), deaths.astype(np.float64)), damage


@functools.partial(jax.jit, static_argnums=1)
def _joined(batches: Sequence[Batch], size: int) -> Batch:
    """The examples of some games as one batch, steps and rounds folded into one axis (N*R x L ...). The first axis is
    filled up to `size` rows with copies of the first row, marked invalid so that no loss term reads them. A batch
    that is already larger is rounded up to a multiple of `size`."""
    batch: Batch = jax.tree.map(lambda *parts: jnp.concatenate([x.reshape(-1, *x.shape[2:]) for x in parts]), *batches)
    n = batch.valid.shape[0]
    more = size * math.ceil(n / size) - n
    if not more:
        return batch
    filled: Batch = jax.tree.map(lambda x: jnp.concatenate([x, jnp.repeat(x[:1], more, axis=0)]), batch)
    return filled._replace(valid=filled.valid.at[n:].set(False))


def _ppo_loss(net: AreaNet, params: Any, b: Batch, cfg: Level1TrainConfig) -> tuple[Any, dict[str, Any]]:
    scores, value, *extra = net.apply(params, b.areas, b.mask, b.flat, b.critic)
    logp_all = jax.nn.log_softmax(scores, axis=-1)
    logp = jnp.take_along_axis(logp_all, b.row[..., None], axis=-1)[..., 0]
    heads = heads_terms(extra[0], b.choice, b.head_mask) if net.action_heads else None
    if heads is not None:
        logp = logp + heads.log_prob
    weight = b.valid.astype(jnp.float32)
    n = jnp.maximum(weight.sum(), 1.0)
    ratio = jnp.exp(logp - b.log_prob)
    adv = b.advantage
    mean = (adv * weight).sum() / n
    std = jnp.sqrt((((adv - mean) ** 2) * weight).sum() / n)
    adv = (adv - mean) / (std + 1e-8)
    policy = -(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv) * weight).sum() / n
    critic = (((value - b.target) ** 2) * weight).sum() / n
    probs = jnp.exp(logp_all)
    entropy = -(jnp.where(b.mask, probs * logp_all, 0.0).sum(-1) * weight).sum() / n
    terms = {"policy_loss": policy, "value_loss": critic, "entropy": entropy}
    loss = policy + cfg.value_coefficient * critic - cfg.entropy_coefficient * entropy
    if heads is not None:
        head_entropy = (heads.entropy * weight).sum() / n
        throw = (heads.throw_entropy * weight).sum() / n
        loss = loss - cfg.entropy_coefficient * head_entropy
        loss = loss + cfg.throw_entropy_weight * jnp.maximum(cfg.throw_entropy_floor - throw, 0.0)
        terms.update({"head_entropy": head_entropy, "throw_entropy": throw})
    return loss, terms


def _critic_loss(net: AreaNet, params: Any, b: Batch, cfg: Level1TrainConfig) -> tuple[Any, dict[str, Any]]:
    """The value loss with a gradient for the value layer alone: the policy reads every other layer, so it stays."""
    layers = {
        name: layer if name == level1handover.VALUE_LAYER else jax.lax.stop_gradient(layer)
        for name, layer in params["params"].items()
    }
    _, value, *_ = net.apply({**params, "params": layers}, b.areas, b.mask, b.flat, b.critic)
    weight = b.valid.astype(jnp.float32)
    n = jnp.maximum(weight.sum(), 1.0)

    def variance(x: Any) -> Any:
        return (((x - (x * weight).sum() / n) ** 2) * weight).sum() / n

    paid = variance(b.target)
    explained = jnp.where(paid > NO_VARIANCE, 1.0 - variance(b.target - value) / jnp.maximum(paid, NO_VARIANCE), 0.0)
    loss = (((value - b.target) ** 2) * weight).sum() / n
    return cfg.value_coefficient * loss, {"value_loss": loss, "value_explained": explained}


def _optimizer(cfg: Level1TrainConfig, rate: float) -> optax.GradientTransformation:
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(rate))


def _clone_distinct_buffers[T](tree: T) -> T:
    """Copy every JAX array leaf so donated parameter and optimizer leaves never alias."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _pad_to_multiple(batch: PPOBatch, divisor: int) -> PPOBatch:
    """Pad leading axis of a `PPOBatch` with invalid rows so it divides evenly by `divisor`."""
    n = int(batch.old_log_probs.shape[0])
    rem = n % divisor
    if rem == 0:
        return batch
    extra = divisor - rem

    def _pad_leaf(leaf: Any) -> Any:
        if leaf is None:
            return None
        return jnp.concatenate([leaf, jnp.repeat(leaf[:1], extra, axis=0)], axis=0)

    mask = jnp.ones((n,), dtype=jnp.bool_) if batch.valid_mask is None else batch.valid_mask.astype(jnp.bool_)
    padded_mask = jnp.concatenate([mask, jnp.zeros((extra,), dtype=jnp.bool_)], axis=0)
    return PPOBatch(
        obs=jax.tree.map(_pad_leaf, batch.obs),
        actions=jax.tree.map(_pad_leaf, batch.actions),
        old_log_probs=_pad_leaf(batch.old_log_probs),
        old_values=_pad_leaf(batch.old_values),
        advantages=_pad_leaf(batch.advantages),
        returns=_pad_leaf(batch.returns),
        valid_mask=padded_mask,
    )


def _area_eval_fn(net: AreaNet, params: Any, obs: Any, actions: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate flattened `(N, ...)` level-1 transitions for `rl_ppo.ppo_minibatch_update`."""
    areas, mask, flat, critic = obs
    row, choice, head_mask = actions
    areas_in = areas[:, None, ...]
    mask_in = mask[:, None, ...]
    flat_in = flat[:, None, ...]
    critic_in = None if critic is None else critic[:, None, ...]
    scores, value, *extra = cast(tuple[Any, ...], net.apply(params, areas_in, mask_in, flat_in, critic_in))
    logp_all = jax.nn.log_softmax(scores.astype(jnp.float32), axis=-1)
    logp = jnp.take_along_axis(logp_all, row[:, None, None], axis=-1)[:, 0, 0]
    probs = jnp.exp(logp_all)
    ent = -jnp.sum(jnp.where(mask_in, probs * logp_all, 0.0), axis=-1)[:, 0]
    if net.action_heads:
        choice_in = None if choice is None else jax.tree.map(lambda c: c[:, None, ...], choice)
        head_mask_in = None if head_mask is None else jax.tree.map(lambda m: m[:, None, ...], head_mask)
        heads = heads_terms(extra[0], choice_in, head_mask_in)
        logp = logp + heads.log_prob[:, 0].astype(jnp.float32)
        ent = ent + heads.entropy[:, 0].astype(jnp.float32)
    val = value[:, 0].astype(jnp.float32)
    return logp, val, ent


def _symlog_minibatch_loss(
    net: AreaNet,
    p_fp32: Any,
    mb: PPOBatch,
    hp: PPOHyperParams,
    *,
    num_bins: int,
    low: float,
    high: float,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Clipped PPO objective with two-hot symlog value loss and optional bf16 compute."""
    if hp.use_bf16:
        new_lp_r, v_logits_r, ent_r = _area_eval_fn(net, cast_bf16(p_fp32), cast_bf16(mb.obs), cast_bf16(mb.actions))
    else:
        new_lp_r, v_logits_r, ent_r = _area_eval_fn(net, p_fp32, mb.obs, mb.actions)
    new_lp = new_lp_r.astype(jnp.float32)
    v_logits = v_logits_r.astype(jnp.float32)
    ent = ent_r.astype(jnp.float32)
    w = jnp.ones_like(new_lp) if mb.valid_mask is None else mb.valid_mask.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(w), 1.0)
    log_ratio = new_lp - mb.old_log_probs
    ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    pg = jnp.maximum(-mb.advantages * ratio, -mb.advantages * jnp.clip(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps))
    pg_loss = jnp.sum(pg * w) / n
    target_probs = twohot_encode(mb.returns, num_bins=num_bins, low=low, high=high, use_symlog=True)
    v_ce = -jnp.sum(target_probs * jax.nn.log_softmax(v_logits, axis=-1), axis=-1)
    v_loss = jnp.sum(v_ce * w) / n
    ent_mean = jnp.sum(ent * w) / n
    approx_kl = jnp.sum(((ratio - 1.0) - log_ratio) * w) / n
    clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > hp.clip_eps).astype(jnp.float32) * w) / n
    return pg_loss + hp.value_coef * v_loss - hp.entropy_coef * ent_mean, (
        pg_loss,
        v_loss,
        ent_mean,
        approx_kl,
        clip_frac,
    )


def _to_ppo_batch(b: Batch, *, old_values: jax.Array, returns: jax.Array, divisor: int) -> PPOBatch:
    """Flatten `(N, L, ...)` or `(N, ...)` level-1 batch into a `(flat_n, ...)` `PPOBatch` padded for `divisor`."""
    lead_ndim = b.valid.ndim
    flat_n = math.prod(int(d) for d in b.valid.shape)

    def _flat(x: Any) -> Any:
        return None if x is None else x.reshape((flat_n, *x.shape[lead_ndim:]))

    obs = (
        _flat(b.areas),
        _flat(b.mask),
        _flat(b.flat),
        _flat(b.critic),
    )
    actions = (
        _flat(b.row),
        None if b.choice is None else jax.tree.map(_flat, b.choice),
        None if b.head_mask is None else jax.tree.map(_flat, b.head_mask),
    )
    batch = PPOBatch(
        obs=obs,
        actions=actions,
        old_log_probs=_flat(b.log_prob).astype(jnp.float32),
        old_values=old_values.reshape((flat_n,)).astype(jnp.float32),
        advantages=_flat(b.advantage).astype(jnp.float32),
        returns=returns.reshape((flat_n,)).astype(jnp.float32),
        valid_mask=_flat(b.valid).astype(jnp.bool_),
    )
    return _pad_to_multiple(batch, divisor)


def _update_impl(  # noqa: PLR0917
    net: AreaNet, loss: Callable[..., Any], optimizer: Any, cfg: Level1TrainConfig, params: Any, state: Any, b: Batch
) -> tuple[Any, Any, dict[str, Any]]:
    def _loss_wrap(p: Any) -> tuple[Any, dict[str, Any]]:
        if cfg.use_bf16:
            return loss(net, cast_bf16(p), cast_bf16(b), cfg)
        return loss(net, p, b, cfg)

    (value, terms), grads = jax.value_and_grad(_loss_wrap, has_aux=True)(params)
    grads_fp32 = cast_fp32(grads)
    updates, state = optimizer.update(grads_fp32, state, params)
    return (
        optax.apply_updates(params, updates),
        state,
        {"loss": value, "grad_norm": optax.global_norm(grads_fp32), **terms},
    )


@functools.partial(jax.jit, static_argnames=("net", "loss", "optimizer", "cfg"))
def _update(  # noqa: PLR0917
    net: AreaNet, loss: Callable[..., Any], optimizer: Any, cfg: Level1TrainConfig, params: Any, state: Any, b: Batch
) -> tuple[Any, Any, dict[str, Any]]:
    return _update_impl(net, loss, optimizer, cfg, params, state, b)


@functools.partial(jax.jit, static_argnames=("net", "loss", "optimizer", "cfg"), donate_argnums=(4, 5))
def _update_donated(  # noqa: PLR0917
    net: AreaNet, loss: Callable[..., Any], optimizer: Any, cfg: Level1TrainConfig, params: Any, state: Any, b: Batch
) -> tuple[Any, Any, dict[str, Any]]:
    return _update_impl(net, loss, optimizer, cfg, params, state, b)


def _minibatch_impl(
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    *,
    net: AreaNet,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    return ppo_minibatch_update(
        key,
        params,
        opt_state,
        optimizer,
        batch,
        eval_fn=lambda p, o, a: _area_eval_fn(net, p, o, a),
        hp=hp,
    )


@functools.partial(jax.jit, static_argnames=("net", "optimizer", "hp"))
def _ppo_minibatch_update_jit(  # noqa: PLR0917
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    net: AreaNet,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    return _minibatch_impl(key, params, opt_state, batch, net=net, optimizer=optimizer, hp=hp)


@functools.partial(jax.jit, static_argnames=("net", "optimizer", "hp"), donate_argnums=(1, 2))
def _ppo_minibatch_update_donated(  # noqa: PLR0917
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    net: AreaNet,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    return _minibatch_impl(key, params, opt_state, batch, net=net, optimizer=optimizer, hp=hp)


@functools.partial(jax.jit, static_argnames=("net", "optimizer", "hp", "num_bins", "low", "high"))
def _ppo_symlog_minibatch_jit(  # noqa: PLR0917
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    net: AreaNet,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
    num_bins: int,
    low: float,
    high: float,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    n = int(batch.old_log_probs.shape[0])
    mb_size = n // hp.num_minibatches
    w = jnp.ones((n,), jnp.float32) if batch.valid_mask is None else batch.valid_mask.astype(jnp.float32)
    adv_mean = jnp.sum(batch.advantages * w) / jnp.maximum(jnp.sum(w), 1.0)
    adv_var = jnp.sum(jnp.square(batch.advantages - adv_mean) * w) / jnp.maximum(jnp.sum(w), 1.0)
    adv_norm = (batch.advantages - adv_mean) / jnp.sqrt(jnp.maximum(adv_var, 0.0) + 1e-8)
    loss_and_grad = jax.value_and_grad(
        lambda p, mb: _symlog_minibatch_loss(net, p, mb, hp, num_bins=num_bins, low=low, high=high),
        has_aux=True,
    )
    use_stop = jnp.asarray(hp.target_kl is not None and hp.target_kl > 0.0, jnp.bool_)
    target_kl = jnp.asarray(hp.target_kl if hp.target_kl is not None and hp.target_kl > 0.0 else 0.0, jnp.float32)

    def _take(leaf: Any, idx: jax.Array) -> Any:
        return None if leaf is None else leaf[idx]

    def _mb(carry: tuple[Any, Any], idx: jax.Array) -> tuple[tuple[Any, Any], tuple[jax.Array, ...]]:
        p, opt_s = carry
        mb = PPOBatch(
            obs=jax.tree.map(lambda x: _take(x, idx), batch.obs),
            actions=jax.tree.map(lambda x: _take(x, idx), batch.actions),
            old_log_probs=batch.old_log_probs[idx],
            old_values=batch.old_values[idx],
            advantages=adv_norm[idx],
            returns=batch.returns[idx],
            valid_mask=None if batch.valid_mask is None else batch.valid_mask[idx],
        )
        (_, aux), grads = loss_and_grad(p, mb)
        updates, new_opt_s = optimizer.update(cast_fp32(grads), opt_s, p)
        return (optax.apply_updates(p, updates), new_opt_s), aux

    def _run_epoch(c: tuple[Any, ...]) -> tuple[Any, ...]:
        rng, p, opt_s, _, ran, sums = c
        rng, pk = jax.random.split(rng)
        perm = jax.random.permutation(pk, n).reshape((hp.num_minibatches, mb_size))
        (new_p, new_opt_s), aux = jax.lax.scan(_mb, (p, opt_s), perm)
        means = tuple(jnp.mean(x) for x in aux)
        new_sums = tuple(s + m for s, m in zip(sums, means, strict=True))
        return (rng, new_p, new_opt_s, use_stop & (means[3] > target_kl), ran + 1.0, new_sums)

    zero = jnp.asarray(0.0, jnp.float32)
    init = (key, params, opt_state, jnp.asarray(False), zero, (zero, zero, zero, zero, zero))
    (_, out_p, out_opt, _, ran, sums), _ = jax.lax.scan(
        lambda c, _: (jax.lax.cond(c[3], lambda x: x, _run_epoch, c), None),
        init,
        xs=None,
        length=hp.num_epochs,
    )
    denom = jnp.maximum(ran, 1.0)
    return (
        out_p,
        out_opt,
        {
            "policy_loss": sums[0] / denom,
            "value_loss": sums[1] / denom,
            "entropy": sums[2] / denom,
            "approx_kl": sums[3] / denom,
            "clip_fraction": sums[4] / denom,
            "epochs_run": ran,
        },
    )


def relabel_batch_her(
    key: jax.Array,
    achieved_goals: jax.Array,
    desired_goals: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    *,
    strategy: HERStrategy = "future",
    relabel_prob: float = 0.8,
    goal_tolerance: float = 1e-3,
    achieved_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply sparse outcome-only HER relabeling (`rl_league.her_relabel`) to a level-1 rollout."""
    return her_relabel(
        key,
        achieved_goals,
        desired_goals,
        rewards,
        dones,
        strategy=strategy,
        relabel_prob=relabel_prob,
        goal_tolerance=goal_tolerance,
        achieved_fn=achieved_fn,
    )


def params_bytes(params: Any) -> bytes:
    return bytes(flax.serialization.to_bytes(jax.tree.map(np.asarray, params)))


def save_params(path: Path, params: Any) -> None:
    """Write the network weights (a checkpoint holds nothing else)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(path, params_bytes(params))


def load_params(path: Path) -> Any:
    """The weights of a checkpoint written by `save_params`."""
    return jax.tree.map(jnp.asarray, flax.serialization.msgpack_restore(path.read_bytes()))


def policy_factory(params: Any, net: AreaNet | None = None) -> PolicyFactory:
    """The exam's view of a checkpoint: a factory of the greedy learned policy, with the task's goal as its first
    order (what the exam gives every policy as the goal)."""
    net = net or AreaNet(critic_width=critic_width_of(params), guns=reads_guns(params))
    return lambda env, task: Network(ScriptedLevel1Policy(env, task.area), net, params)


def param_bytes(params: Any) -> int:
    """The bytes of the weights (what the league's pool keeps per frozen member)."""
    return int(sum(np.asarray(x).nbytes for x in jax.tree.leaves(params)))


def level0_identity(level0: LiveLevel0 | None) -> dict[str, str]:
    """Which level 0 a level-1 network plays over: the `path` and `sha256` of a pinned level-0 checkpoint, or the
    scripted level 0. Each level-1 checkpoint's fingerprint file (under `LEVEL0_CHECKPOINT_KEY`) and the resume
    file record it."""
    if level0 is None or level0.checkpoint is None:
        return {"source": "scripted"}
    return {"source": "checkpoint", "path": level0.checkpoint["path"], "sha256": level0.checkpoint["sha256"]}


def checkpoint_level0(path: Path) -> dict[str, str]:
    """The level 0 that the level-1 checkpoint at `path` was trained over (`level0_identity`), read from its
    fingerprint file. A checkpoint whose file records none was trained before a learned level 0 could play
    under level 1, so over the scripted one."""
    stored = fingerprint.read_sidecar(path) or {}
    recorded = stored.get(LEVEL0_CHECKPOINT_KEY)
    return dict(recorded) if isinstance(recorded, Mapping) else {"source": "scripted"}


def level0_difference(saved: Mapping[str, Any], now: Mapping[str, Any]) -> str | None:
    """Why the level 0 `saved` with a level-1 network is not the level 0 `now` (both `level0_identity`), or None
    when it is the same: the same source and, for a checkpoint, the same sha256 (a moved file is the same level 0)."""
    if saved.get("source") == now.get("source") and saved.get("sha256") == now.get("sha256"):
        return None

    def name(identity: Mapping[str, Any]) -> str:
        if identity.get("source") != "checkpoint":
            return "the scripted level 0"
        return f"level-0 checkpoint {identity.get('path')} (sha256 {identity.get('sha256')})"

    return f"it was trained over {name(saved)}, not {name(now)}"


class _Trainer:
    def __init__(
        self,
        config: Level1TrainConfig,
        level1: Level1Config,
        run_dir: Path | None,
        net: AreaNet,
        level0: LiveLevel0 | None = None,
    ) -> None:
        self.cfg, self.level1, self.run_dir, self.net = config, level1, run_dir, net
        self.level0 = level0_identity(level0)
        # The pinned file was hashed before the run, so its fingerprint file is the one the pin checked.
        self.level0_fingerprint = (
            fingerprint.read_sidecar(Path(self.level0["path"])) if self.level0["source"] == "checkpoint" else None
        )
        self.params: Any = None
        # The stage started from the checkpoint of an earlier one.
        self.carried = False
        self.optimizer = _optimizer(config, config.ppo_learning_rate)
        self.state: Any = None
        self.obs_stats: RunningStats | None = None
        self.popart_state: PopArtState | None = init_popart(()) if config.use_popart else None
        self.pending: list[Batch] = []
        self.updates = 0
        # The last finished iteration and the pool after it: what a stop saves.
        self.done = -1
        self.pool: Mapping[str, Any] = {}
        self.log: list[dict[str, Any]] = []
        # Every PPO update sees this many rows, so `_update` compiles once: a round has at most one step per
        # decision step of the episode, plus the scripted first order and a margin for rounding.
        steps = math.ceil(level1.episode_seconds / DECISION_STEP) + 2
        self.update_rows = config.episodes_per_iteration * level1.rounds * steps
        # The distinct setups of the iteration being played: each is one seat-swapped pair.
        self.setups: set[tuple[Any, ...]] = set()
        self.damage = Concentration()  # the damage of the games since the last update
        # With worker processes: the pool that plays the games and the regions its pairs index.
        self.rollouts: RolloutPool | None = None
        self.regions: Sequence[SimMap] = ()

    def record(self, line: dict[str, Any]) -> None:
        """Log `line`; the numbers that are still on the device are read here, all at once."""
        line = {n: v.item() if isinstance(v, np.ndarray | np.generic) else v for n, v in jax.device_get(line).items()}
        self.log.append(line)
        if self.run_dir is not None:
            with (self.run_dir / METRICS_FILE).open("a", encoding="utf-8") as out:
                out.write(json.dumps(line, sort_keys=True) + "\n")

    def start_metrics(self) -> None:
        """A fresh run starts an empty `metrics.jsonl`."""
        if self.run_dir is not None:
            (self.run_dir / METRICS_FILE).write_text("", encoding="utf-8")
            for name in (RESUME_FILE, START_FILE, fingerprint.sidecar_path(Path(START_FILE)).name):
                (self.run_dir / name).unlink(missing_ok=True)

    def take_over(self, start: Path, fresh: Any) -> Any:
        """The network of the checkpoint `start` with the value layer of `fresh` (`level1handover.take_over`)."""
        try:
            saved = load_params(start)
            difference = level0_difference(checkpoint_level0(start), self.level0)
            if difference is not None:
                raise level1handover.HandoverError(f"the stage cannot start from {start}: {difference}")
            taken = level1handover.take_over(start, saved, fresh, self.level1, self.level0_fingerprint)
        except (level1handover.HandoverError, KeyError, TypeError, ValueError, OSError) as error:
            raise Level1InputError(str(error) or f"{start} is not a level-1 checkpoint") from error
        self.carried = True
        return taken

    def keep_start(self, start: Path) -> None:
        """Keep a copy of the checkpoint `start` and of its fingerprint file in the run folder."""
        if self.run_dir is None:
            return
        kept = self.run_dir / START_FILE
        write_bytes_atomic(kept, start.read_bytes())
        write_bytes_atomic(fingerprint.sidecar_path(kept), fingerprint.sidecar_path(start).read_bytes())

    def warms_critic(self) -> bool:
        """Whether the next update trains the value layer alone. The lines of `metrics.jsonl` say how far the warm-up
        is, so a resumed run goes on with it."""
        if not self.carried or any(line["phase"] == PPO for line in self.log):
            return False
        history = [line["value_explained"] for line in self.log]
        return len(history) < self.cfg.critic_warmup_iterations and not stopped_rising(
            history, self.cfg.critic_warmup_min_gain, self.cfg.critic_warmup_patience
        )

    # --- restarting ---
    def save_resume(self, league: League) -> None:
        """Write what a restart needs after `self.done`: weights, optimiser, league, pool, update count."""
        if self.run_dir is None:
            return
        data = {
            "iteration": self.done,
            "updates": self.updates,
            "log_lines": len(self.log),
            "fire_rows": self.level1.fire_rows,
            "footsteps": self.level1.footsteps,
            "kit_stats": self.level1.kit_stats,
            "armour_classes": self.level1.armour_classes,
            "drawn_kits": self.level1.drawn_kits,
            "level0_state": self.level1.level0_state,
            "player_slots": self.level1.player_slots,
            "conflict_rows": level0order.ROW_WIDTH,
            "team_counts": self.level1.team_counts,
            "team_critic": self.level1.team_critic,
            "respawn_lives": self.level1.respawn_lives,
            "contract": self.level1.contract,
            "params": jax.tree.map(np.asarray, self.params),
            "optimizer": jax.tree.map(np.asarray, flax.serialization.to_state_dict(self.state)),
            "pool": jax.tree.map(np.asarray, dict(self.pool)),
            "league": json.dumps(league.state(), sort_keys=True),
            "level0": json.dumps(self.level0, sort_keys=True),
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(self.run_dir / RESUME_FILE, bytes(flax.serialization.msgpack_serialize(data)))

    def load_resume(self, league: League) -> int:
        """Restore a run from `RESUME_FILE`. Returns the first iteration to play; the pool is set on the trainer."""
        if self.run_dir is None or not (self.run_dir / RESUME_FILE).is_file():
            raise Level1InputError("there is nothing to resume: the run folder has no resume file")
        state = flax.serialization.msgpack_restore((self.run_dir / RESUME_FILE).read_bytes())
        # A resume file without the key was saved before a learned level 0 could play under level 1.
        difference = level0_difference(json.loads(state.get("level0", '{"source": "scripted"}')), self.level0)
        if difference is not None:
            raise Level1InputError(
                f"the run folder cannot resume: {difference}; pin the level 0 it was trained over, or start a new run"
            )
        saved_slots = int(state.get("player_slots", 0))
        if saved_slots != self.level1.player_slots:
            raise Level1InputError(
                f"the run folder was saved with player_slots {saved_slots} and the config has "
                f"{self.level1.player_slots}: the network input has another width; start a new run"
            )
        for switch in (
            "fire_rows",
            "footsteps",
            "kit_stats",
            "armour_classes",
            "drawn_kits",
            "level0_state",
            "team_counts",
            "respawn_lives",
            "contract",
            "team_critic",
        ):
            saved, now = bool(state.get(switch, False)), bool(getattr(self.level1, switch))
            if saved != now:
                raise Level1InputError(
                    f"the run folder was saved with Level1Config.{switch} {'on' if saved else 'off'}: the network "
                    f"input has another width, so it cannot resume with it {'on' if now else 'off'}; start a new run"
                )
        if self.level1.level0_state and int(state.get("conflict_rows", 0)) != level0order.ROW_WIDTH:
            raise Level1InputError(
                f"the run folder was saved with {int(state.get('conflict_rows', 0))} conflict rows and the code has "
                f"{level0order.ROW_WIDTH}: the network input has another width, so it cannot resume; start a new run"
            )
        self.params = jax.tree.map(jnp.asarray, state["params"])
        missing = sorted(set(_head_layers(self.net)) - set(self.params["params"]))
        if missing:
            raise Level1InputError(
                f"the run folder was saved without the layers {', '.join(missing)}: it cannot resume with "
                "Level1Config.heads or urgency on; start a new run"
            )
        self.state = jax.tree.map(
            jnp.asarray, flax.serialization.from_state_dict(self.optimizer.init(self.params), state["optimizer"])
        )
        self.updates = int(state["updates"])
        league.restore(json.loads(state["league"]))
        path = self.run_dir / METRICS_FILE
        kept = path.read_text(encoding="utf-8").splitlines()[: int(state["log_lines"])]
        path.write_text("".join(f"{x}\n" for x in kept), encoding="utf-8")
        self.log = [json.loads(x) for x in kept]
        self.done = int(state["iteration"])
        self.pool = {n: jax.tree.map(jnp.asarray, p) for n, p in state["pool"].items()}
        return self.done + 1

    def finish_iteration(self, league: League, iteration: int, pool: Mapping[str, Any]) -> None:
        if self.pending:
            self.update()
        self.done, self.pool = iteration, pool
        if (iteration + 1) % self.cfg.checkpoint_every == 0:
            self.save_resume(league)

    def _knobs(self, seed: int) -> tuple[Any, ...]:
        learners, opponents = self.level1.team_sizes()
        return (*skill_knobs("mid", learners, seed), *skill_knobs("mid", opponents, seed + 1))

    # --- PPO ---
    def play(  # noqa: PLR0917
        self,
        sim_map: SimMap,
        config: Level1Config,
        _current: PolicyFactory,
        other: PolicyFactory,
        tasks: tuple[Task, Task],
        episode: Level1Episode,
        seed: int,
        tables: ExplosiveTables | None,
        swapped: bool = False,
        level0: LiveLevel0 | None = None,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        self.setups.add((id(sim_map), seed, *tasks))
        key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(self.cfg.seed + 2), seed), int(swapped))
        params = self.params
        rollout = play_recorded(
            sim_map,
            config,
            lambda env, task: Network(ScriptedLevel1Policy(env, task.area), self.net, params, key),
            other,
            tasks,
            episode,
            seed,
            tables,
            self.cfg.rewards,
            swapped,
            gamma=self.cfg.gamma,
            gae_lambda=self.cfg.gae_lambda,
            level0=level0,
        )
        self.pending.append(rollout.batch)
        games, damage = _once_per_play(rollout)
        return self.absorb(games, damage)

    def absorb(self, games: Games, damage: np.ndarray[Any, Any] | None) -> Games:
        if damage is not None:
            self.damage.totals += damage
        return games

    def play_pairs(self, iteration: int, params: Any, pairs: Sequence[Pair]) -> list[tuple[Games, Games]]:
        """The games of `pairs` played by the worker processes and kept as `play` keeps them, in the serial order."""
        assert self.rollouts is not None
        out: list[tuple[Games, Games]] = []
        for pair, games in zip(pairs, self.rollouts.play(iteration, params, self.pool, pairs), strict=True):
            self.setups.add((id(self.regions[pair.region]), pair.seed, *pair.tasks))
            scored: list[Games] = []
            for game in games:
                self.pending.append(jax.tree.map(jnp.asarray, game.batch))
                scored.append(self.absorb(game.games, game.damage))
            out.append((scored[0], scored[1]))
        return out

    def learner(self, _iteration: int) -> Any:
        return self.params

    def _uses_minibatch_ppo(self) -> bool:
        c = self.cfg
        return (
            c.num_minibatches > 1
            or c.use_bf16
            or c.value_clip is not None
            or c.target_kl is not None
            or c.use_obs_norm
            or c.use_popart
            or c.use_symlog_value
        )

    def _prepare_minibatch_data(self, data: Batch) -> tuple[Batch, jax.Array, jax.Array]:
        c = self.cfg
        if c.use_obs_norm:
            if self.obs_stats is None:
                self.obs_stats = init_running_stats(data.flat.shape[-1:])
            flat_norm = normalize_obs(data.flat, self.obs_stats, clip=c.obs_clip)
            self.obs_stats = update_running_stats(self.obs_stats, data.flat)
            data = data._replace(flat=flat_norm)
        _, raw_val, *_ = cast(
            tuple[Any, ...], self.net.apply(self.params, data.areas, data.mask, data.flat, data.critic)
        )
        old_values = (
            twohot_decode(raw_val, low=c.twohot_low, high=c.twohot_high, from_logits=True, use_symlog=True)
            if c.use_symlog_value and self.net.value_bins > 0
            else (
                popart_denormalize(raw_val, self.popart_state)
                if c.use_popart and self.popart_state is not None
                else jnp.asarray(raw_val, dtype=jnp.float32)
            )
        )
        targets = data.target.astype(jnp.float32)
        if c.use_popart and not c.use_symlog_value:
            if self.popart_state is None:
                self.popart_state = init_popart(())
            inner = self.params["params"]
            v_layer = inner["value"]
            new_pa, new_k, new_b = popart_update(
                self.popart_state,
                v_layer["kernel"],
                v_layer["bias"],
                targets,
                beta=c.popart_beta,
            )
            self.popart_state = new_pa
            new_inner = {**inner, "value": {**v_layer, "kernel": new_k, "bias": new_b}}
            self.params = {**self.params, "params": new_inner}
            old_values = popart_normalize(old_values, new_pa)
            targets = popart_normalize(targets, new_pa)
        return data, old_values, targets

    def update(self) -> None:
        data = _joined(self.pending, self.update_rows)
        self.pending = []
        setups, self.setups = len(self.setups), set()
        concentration, self.damage = self.damage.flat(), Concentration()
        logged: dict[str, Any] = {}
        warms = self.warms_critic()
        unseen: dict[str, Any] = {}
        if not warms and self._uses_minibatch_ppo():
            data, old_values, targets = self._prepare_minibatch_data(data)
            hp = self.cfg.ppo_hyperparams()
            ppo_batch = _to_ppo_batch(data, old_values=old_values, returns=targets, divisor=hp.num_minibatches)
            key = jax.random.fold_in(jax.random.PRNGKey(self.cfg.seed + 11), self.updates)
            if self.cfg.use_symlog_value and self.net.value_bins > 0:
                self.params, self.state, logged = _ppo_symlog_minibatch_jit(
                    key,
                    self.params,
                    self.state,
                    ppo_batch,
                    self.net,
                    self.optimizer,
                    hp,
                    self.net.value_bins,
                    self.cfg.twohot_low,
                    self.cfg.twohot_high,
                )
            elif self.cfg.donate_buffers:
                p_in = _clone_distinct_buffers(self.params)
                s_in = _clone_distinct_buffers(self.state)
                self.params, self.state, logged = _ppo_minibatch_update_donated(
                    key, p_in, s_in, ppo_batch, self.net, self.optimizer, hp
                )
            else:
                self.params, self.state, logged = _ppo_minibatch_update_jit(
                    key, self.params, self.state, ppo_batch, self.net, self.optimizer, hp
                )
        else:
            update_fn = _update_donated if self.cfg.donate_buffers else _update
            for _ in range(self.cfg.ppo_epochs):
                p_in = _clone_distinct_buffers(self.params) if self.cfg.donate_buffers else self.params
                s_in = _clone_distinct_buffers(self.state) if self.cfg.donate_buffers else self.state
                self.params, self.state, logged = update_fn(
                    self.net, _critic_loss if warms else _ppo_loss, self.optimizer, self.cfg, p_in, s_in, data
                )
                if warms:
                    # What it explains of games it has not trained on yet: the first epoch reads it before its step.
                    unseen = unseen or {"value_explained": logged["value_explained"]}
        logged = {**logged, **unseen}
        self.record(
            {
                "phase": CRITIC if warms else PPO,
                "step": self.updates,
                "examples": data.valid.sum(),
                "setups": setups,
                **concentration,
                **logged,
            }
        )
        self.updates += 1
        if warms and not self.warms_critic():
            self.state = self.optimizer.init(self.params)
        if self.run_dir is not None:
            path = self.run_dir / CHECKPOINT_DIR / f"level1-{self.updates:05d}{CHECKPOINT_SUFFIX}"
            save_params(path, self.params)
            self.write_sidecar(path, self.params)

    def write_sidecar(self, path: Path, params: Any) -> None:
        """The fingerprint file of the level-1 checkpoint at `path`, with the level 0 it was trained over. Over a
        pinned level-0 checkpoint, the fingerprint's level-0 model is that checkpoint's own fingerprint."""
        stored = fingerprint.level1_fingerprint(self.level1, self.level0_fingerprint, params)
        fingerprint.write_sidecar(
            path, {**stored, LEVEL0_CHECKPOINT_KEY: self.level0, level1handover.STAGE_NAME_KEY: self.level1.stage.name}
        )


@dataclass(frozen=True)
class TrainResult:
    params: Any
    initial: Any
    episodes: list[EpisodeResult]
    metrics: list[dict[str, Any]]
    stopped: bool = False


def initial_params(  # noqa: PLR0917
    regions: Sequence[SimMap],
    level1: Level1Config,
    net: AreaNet,
    seed: int,
    level0: LiveLevel0 | None = None,
    tables_for: TablesFor = _no_tables,
) -> Any:
    """The weights a run starts from, and the league's reference member: `net`'s initialization under `seed`, with the
    input shapes read from the first observation of the first region. Deterministic in its arguments."""
    sim_map, tasks, gseed = group_inputs(regions, level1, 0, seed + 1)
    round_map, config = cache_round(sim_map, replace(level1, opponents="goals"), tasks)
    env = Level1Env(round_map, config, gseed, explosive_tables=tables_for(sim_map), **live_arguments(level0, sim_map))
    give_orders(env, tasks, gseed)
    obs = env.observation(LEARNER_TEAM)
    return net.init(
        jax.random.PRNGKey(seed),
        obs.area_features,
        obs.area_mask,
        network_input(obs),
        critic_input(obs),
    )


def _check_net(level1: Level1Config, net: AreaNet) -> None:
    if (
        level1.heads != net.action_heads
        or (level1.urgency and not net.urgency)
        or (level1.heads and level1.contract) != net.pickup
    ):
        raise Level1TrainError(
            "Level1Config.heads, urgency and contract must match the network's heads, urgency and pickup head"
        )


def _check_workers(workers: int, shipped: Shipped | None, level0: LiveLevel0 | None) -> None:
    if workers < 1:
        raise Level1InputError(f"workers must be at least 1, not {workers}")
    if workers > 1 and shipped is None:
        raise Level1InputError("a pool of workers needs `shipped`, what each worker is started with")
    if workers > 1 and level0 is not None:
        raise Level1InputError("workers above 1 do not play over a pinned level 0 yet: set workers to 1")


def _start_pool(workers: int, shipped: Shipped | None, config: Level1TrainConfig, initial: Any) -> RolloutPool | None:
    """The pool that plays the league games, or None to play them in this process."""
    if workers == 1 or shipped is None:
        return None
    from mapgen.sim.level1rollouts import RolloutPool  # noqa: PLC0415

    return RolloutPool(
        workers,
        shipped,
        train_seed=config.seed,
        rewards=config.rewards,
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
        warm=initial,
    )


def default_net(
    level1: Level1Config,
    *,
    gru_hidden: int = 0,
    symlog_obs: bool = False,
    value_bins: int = 0,
    twohot_low: float = -20.0,
    twohot_high: float = 20.0,
) -> AreaNet:
    """The network that `train` builds for `level1` when it is given none."""
    return AreaNet(
        urgency=level1.urgency,
        action_heads=level1.heads,
        pickup=level1.heads and level1.contract,
        switch=level1.heads and level1.switches_guns,
        gun_orders=level1.heads and level1.contract,
        guns=level1.sees_guns,
        critic_width=level1.critic_width(),
        gru_hidden=gru_hidden,
        symlog_obs=symlog_obs,
        value_bins=value_bins,
        twohot_low=twohot_low,
        twohot_high=twohot_high,
    )


def _head_layers(net: AreaNet) -> list[str]:
    """The names of the output layers that `net`'s switches add to the plain network."""
    if net.action_heads:
        return [
            f"head_{n}"
            for n in HEAD_SIZES
            if head_on(n, urgency=net.urgency, pickup=net.pickup, switch=net.switch, gun_orders=net.gun_orders)
        ]
    return ["urgency"] if net.urgency else []


def _check_inputs(regions: Sequence[SimMap], level1: Level1Config, run_dir: Path | None, resume: bool) -> None:
    if level1.area_rows < 1:
        raise Level1InputError("the level-1 policy reads the area set: Level1Config.area_rows must be at least 1")
    if level1.urgency and not level1.heads:
        raise Level1InputError("the urgency head trains with the other heads: turn Level1Config.heads on")
    if not regions:
        raise Level1InputError("training needs at least one region")
    if resume and run_dir is None:
        raise Level1InputError("a run can resume only from a run folder")


def _start_checkpoint(
    config: Level1TrainConfig, run_dir: Path | None, start_from: Path | None, resume: bool
) -> Path | None:
    """The checkpoint the run starts from: the one `start_from` names, or a resumed run's own copy of it."""
    if resume and run_dir is not None:
        kept = run_dir / START_FILE
        if kept.is_file():
            return kept
        if start_from is not None:
            raise Level1InputError(f"the run folder cannot resume: it did not start from {start_from}")
        return None
    if start_from is None:
        return None
    if config.critic_warmup_iterations >= config.iterations:
        raise Level1InputError(
            f"critic_warmup_iterations ({config.critic_warmup_iterations}) must be below iterations "
            f"({config.iterations}), or the policy of the stage may never train"
        )
    try:
        return level1handover.checkpoint_at(start_from)
    except level1handover.HandoverError as error:
        raise Level1InputError(str(error)) from error


def _finish(
    trainer: _Trainer,
    league: League,
    iteration: int,
    held: Mapping[str, Any],
    after_update: Callable[[int], None] | None,
) -> None:
    trainer.finish_iteration(league, iteration, held)
    if after_update is not None:
        after_update(iteration)


def train(
    regions: Sequence[SimMap],
    level1: Level1Config,
    config: Level1TrainConfig,
    run_dir: Path | None = None,
    *,
    net: AreaNet | None = None,
    settings: GameSettings = OWNER_SERVER,
    tables_for: TablesFor = _no_tables,
    resume: bool = False,
    stop: threading.Event | None = None,
    after_update: Callable[[int], None] | None = None,
    on_training: Callable[[int], None] | None = None,
    level0: LiveLevel0 | None = None,
    workers: int = 1,
    shipped: Shipped | None = None,
    start_from: Path | None = None,
) -> TrainResult:
    """Train with PPO against the league, from the initialized policy, on `regions`.

    `start_from` is the checkpoint of an earlier level-1 stage, or the folder of its finished run. The run then starts
    from that network with a new value layer and trains this layer alone first (`level1handover`; the lines of phase
    `critic` in `metrics.jsonl`). The network it starts from is then the league's reference member. A missing
    checkpoint, or one that does not fit the stage, raises `Level1InputError` before anything trains. The run folder
    keeps a copy (`start.msgpack`), which a resumed run reads.

    With a `run_dir` the run writes `metrics.jsonl` (one line per PPO update), the weights of each update
    (`checkpoints/level1-<n>.msgpack`), `exams/league.json` and `level1_train.json`. A checkpoint is the network
    weights; `load_params` reads it and `policy_factory` makes the exam's policy from it. No warm-start checkpoint is
    written: the league's reference member is the initialized policy, rebuilt from the seed.

    Each PPO update is padded to a fixed number of rows, so it compiles once. After every iteration the run also
    writes `resume.msgpack` (weights, optimiser state, league and pool). `resume=True` continues from it:
    `metrics.jsonl` keeps its lines up to the saved iteration and grows from there, and the run ends in the same
    state as an unbroken one (`TrainResult.episodes` then holds only the iterations played now).
    Without `resume` the run starts fresh and empties `metrics.jsonl`. `after_update(iteration)` is called when an
    iteration's PPO update and checkpoint are done (the run's memory line is read there). `on_training(start)` is called
    before the PPO iterations, with the number of updates already done (non-zero when resuming). A `level0` plays
    both teams through the motor in every league game (none: the batch's own walk). Each checkpoint's
    fingerprint file and the resume file record which level 0 that is (`level0_identity`); a resume over another
    level 0 raises `Level1InputError`.

    With `workers` above 1 the games of each PPO iteration are played by that many `spawn` processes
    (`level1rollouts.RolloutPool`), started with `shipped` (the regions, their meshes, the config and the network, as
    `level1team.Shipped`). The rollouts, rewards, results and `exams/league.json` are the serial run's, byte for byte.
    A pinned `level0` is not yet supported with workers."""
    _check_inputs(regions, level1, run_dir, resume)
    _check_workers(workers, shipped, level0)
    net = net or default_net(
        level1,
        gru_hidden=config.gru_hidden,
        symlog_obs=config.use_symlog_value,
        value_bins=config.twohot_bins if config.use_symlog_value else 0,
        twohot_low=config.twohot_low,
        twohot_high=config.twohot_high,
    )
    _check_net(level1, net)
    start_at = _start_checkpoint(config, run_dir, start_from, resume)
    print(*host_lines(LEVEL1), sep="\n", flush=True)
    if run_dir is not None:
        (run_dir / CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    trainer = _Trainer(config, level1, run_dir, net, level0)
    league = League(config.league, seed=config.seed)
    start = 0
    # The policy the run starts from is the league's reference member. It is rebuilt from the seed and the kept start
    # checkpoint, so a resume has it too.
    initial = initial_params(regions, level1, trainer.net, config.seed, level0, tables_for)
    if start_at is not None:
        initial = trainer.take_over(start_at, initial)
    if resume:
        start = trainer.load_resume(league)
    else:
        trainer.start_metrics()
        if start_at is not None:
            trainer.keep_start(start_at)
    if not resume:
        trainer.params = jax.tree.map(jnp.copy, initial)
        trainer.state = trainer.optimizer.init(trainer.params)
    members = {INITIAL_NAME: policy_factory(initial, trainer.net), BENCHMARK_NAME: scripted_benchmark}
    if on_training is not None:
        on_training(start)
    pool = _start_pool(workers, shipped, config, initial)
    trainer.rollouts, trainer.regions = pool, regions
    try:
        episodes = run_league_training(
            league,
            regions,
            level1,
            trainer.learner,
            lambda params: policy_factory(params, trainer.net),
            members,
            iterations=config.iterations,
            episodes_per_iteration=config.episodes_per_iteration,
            checkpoint_every=config.checkpoint_every,
            seed=config.seed,
            run_dir=run_dir,
            settings=settings,
            tables_for=tables_for,
            level0=level0,
            play=trainer.play,
            start=start,
            checkpoint_params=trainer.pool,
            after_iteration=lambda iteration, held: _finish(trainer, league, iteration, held, after_update),
            stop=stop,
            play_pairs=trainer.play_pairs if pool is not None else None,
            cache_share=config.cache_share if level1.heads and level1.stage.features.explosives.frag else 0.0,
            supply_share=config.supply_share if level1.combat and level1.contract else 0.0,
            unguarded_share=config.unguarded_share if is_cache_stage(level1) else 0.0,
        )
    finally:
        if pool is not None:
            pool.close()
    if trainer.done < config.iterations - 1:
        trainer.save_resume(league)
        return TrainResult(trainer.params, initial, episodes, trainer.log, stopped=True)
    if run_dir is not None:
        document = {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "config": asdict(config),
            "param_bytes": param_bytes(trainer.params),
            "ppo_updates": trainer.updates,
        }
        (run_dir / SUMMARY_FILE).write_bytes(dumps(document))
    return TrainResult(trainer.params, initial, episodes, trainer.log)


__all__ = [
    "LEVEL0_CHECKPOINT_KEY",
    "Level1InputError",
    "Level1TrainConfig",
    "Level1TrainError",
    "Rewards",
    "TrainResult",
    "checkpoint_level0",
    "level0_difference",
    "level0_identity",
    "load_params",
    "param_bytes",
    "policy_factory",
    "relabel_batch_her",
    "save_params",
    "train",
]
