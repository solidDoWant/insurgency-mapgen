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
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.sim import fingerprint, level0order, startup
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.league import WARM_START_NAME, League, LeagueConfig
from mapgen.sim.level1areanet import AreaNet, head_on
from mapgen.sim.level1concentration import Concentration
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Action,
    Level1Config,
    Level1Env,
    Level1Episode,
    Observation,
)
from mapgen.sim.level1exam import (
    WILSON_Z,
    LiveLevel0,
    Outcome,
    PlayPool,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    give_orders,
    goal_done,
    group_inputs,
    live_arguments,
    play_cell,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1heads import (
    HEAD_NAMES,
    HEAD_SIZES,
    choose,
    head_masks,
    heads_terms,
    orders_from_choices,
    pack_choices,
    pack_masks,
    scripted_choices,
    urgency_values,
)
from mapgen.sim.level1league import EpisodeResult, Games, Pair, run_league_training
from mapgen.sim.level1learned import action_for_rows, critic_input, network_input
from mapgen.sim.level1policy import Level1Policy, ScriptedLevel1Policy
from mapgen.sim.map import SimMap
from mapgen.sim.policy import DECISION_STEP
from mapgen.sim.settings import ROUND_SERVER, GameSettings

SCHEMA_NAME: Final = "level1_train"
SCHEMA_VERSION: Final = 2
CHECKPOINT_DIR: Final = "checkpoints"
# The key of the level 0 a checkpoint was trained over in its fingerprint file (`level0_identity`).
LEVEL0_CHECKPOINT_KEY: Final = "level0_checkpoint"
CHECKPOINT_SUFFIX: Final = ".msgpack"
METRICS_FILE: Final = "metrics.jsonl"
RESUME_FILE: Final = "resume.msgpack"
SUMMARY_FILE: Final = "level1_train.json"


if TYPE_CHECKING:
    from mapgen.sim.level1rollouts import RolloutPool
    from mapgen.sim.level1team import Shipped


class Level1TrainError(ValueError):
    """A training run that failed: the warm start did not pass its check."""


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


SHARE_MODES: Final = ("none", "local", "team")


@dataclass(frozen=True)
class Rewards:
    """The weights of the reward terms (the starting values of the design; a run records them)."""

    dealt: float = 1.0  # per 100 health taken from enemies
    taken: float = -1.0  # per 100 health lost (a death takes the health the bot had left)
    teammates: float = -1.0  # per 100 health taken from teammates
    goal: float = 2.0
    time: float = -0.01  # per game second until the round ends
    # With `Level1Config.contract`: the time weight grows with the urgency u of the bot's order, to
    # `time * (1 + urgency_time * u)` (-0.01 at u = 0, -0.055 at 0.5, -0.1 at 1): urgency is the price of time.
    urgency_time: float = 9.0
    # With `Level1Config.contract`: paid once to a bot when an item of its utility order's kind went off in nav area
    # Y before `ordercontract.UTILITY_DEADLINE` (`Level1Env.utility_done_seconds`). Nothing grades when or from where.
    utility_done: float = 0.5
    team_share: float = 0.5  # the fraction of the team's mean terms each bot also gets, with many v many
    # Whose terms a bot shares in: "none", "local" (a living teammate within `share_radius`, or one that sees or is
    # seen by the bot, or one that sees an enemy the bot sees) or "team" (every living teammate).
    share_mode: str = "team"
    share_radius: float = 1500.0  # units

    def __post_init__(self) -> None:
        if self.share_mode not in SHARE_MODES:
            raise ValueError(f"unknown share_mode {self.share_mode!r}; use one of {SHARE_MODES}")
        if not self.share_radius >= 0.0:
            raise ValueError(f"share_radius must be 0 or more, got {self.share_radius}")


@dataclass(frozen=True)
class Level1TrainConfig:
    seed: int = 0
    # The warm start: rounds played by the scripted policy, then passes over the examples.
    bc_groups: int = 4
    bc_epochs: int = 20
    bc_learning_rate: float = 1e-3
    # The warm start is good enough when its win rate against the scripted policy is within `warm_band` of
    # `warm_target`. It is checked after every `bc_epochs` epochs, over `warm_games` games; cloning goes on until
    # `bc_max_epochs` (a multiple of `bc_epochs`), and the run stops there if the band was not reached. With
    # `warm_games` 0 the count is `warm_check_games(warm_target, warm_band)`: the fewest games whose Wilson
    # interval, around a win rate at the target, fits inside the band. A config that sets it keeps its value.
    bc_max_epochs: int = 100
    warm_games: int = 0
    # Worker processes that play the games of a warm check: 0 takes as many as the host's free cores and memory
    # allow (`startup.auto_workers`), 1 plays in this process.
    warm_workers: int = 0
    warm_target: float = 0.5
    warm_band: float = 0.05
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
    # With the heads: the entropy the throw head keeps. The scripted policy never throws, so its clones teach the head
    # "none"; a PPO loss term of `throw_entropy_weight * max(0, floor - entropy)` keeps it from collapsing there.
    throw_entropy_floor: float = 0.1
    throw_entropy_weight: float = 1.0
    rewards: Rewards = field(default_factory=Rewards)
    league: LeagueConfig = field(default_factory=LeagueConfig)

    def __post_init__(self) -> None:
        if min(self.bc_groups, self.bc_epochs, self.ppo_epochs) < 1:
            raise Level1InputError("bc_groups, bc_epochs and ppo_epochs must each be at least 1")
        if self.episodes_per_iteration < 2 or self.episodes_per_iteration % 2:
            raise Level1InputError(
                "episodes_per_iteration must be even and at least 2: each setup is played as a seat-swapped pair"
            )
        if not 0.0 <= self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise Level1InputError("gamma and gae_lambda must be in [0, 1]")
        if self.warm_workers < 0:
            raise Level1InputError("warm_workers must be at least 0 (0: as many as the host allows)")
        if self.bc_max_epochs < self.bc_epochs or self.bc_max_epochs % self.bc_epochs or self.warm_games < 0:
            raise Level1InputError(
                "bc_max_epochs must be a multiple of bc_epochs (at least one) and warm_games at least 0"
            )
        if not 0.0 <= self.warm_target <= 1.0 or self.warm_band < 0.0:
            raise Level1InputError("warm_target must be in [0, 1] and warm_band at least 0")
        if self.warm_games == 0 and not 0.0 < self.warm_band < 1.0:
            raise Level1InputError("warm_games 0 computes the count from warm_band, which must be in (0, 1)")

    def games_per_check(self) -> int:
        """The games of one warm check: `warm_games`, or the count the band needs when that is 0."""
        return self.warm_games or warm_check_games(self.warm_target, self.warm_band)


def _wilson_edges(rate: float, games: int, z: float) -> tuple[float, float]:
    denominator = 1.0 + z * z / games
    centre = rate + z * z / (2.0 * games)
    spread = z * math.sqrt(rate * (1.0 - rate) / games + z * z / (4.0 * games * games))
    return (centre - spread) / denominator, (centre + spread) / denominator


def warm_check_games(target: float, band: float, z: float = WILSON_Z) -> int:
    """The fewest games for which the Wilson interval (at `z`, the confidence of the exams) of a win rate that
    sits at `target` lies inside `target` plus or minus `band`: a policy exactly on target is then decided
    to be inside the band, and one at the edge of the band is decided to be at or beyond it. Depends only on the
    two numbers; no game is played to find it."""

    def decides(games: int) -> bool:
        low, high = _wilson_edges(target, games, z)
        return target - low <= band + 1e-9 and high - target <= band + 1e-9

    top = 1
    while not decides(top):
        top *= 2
    bottom = top // 2
    while top - bottom > 1:
        middle = (bottom + top) // 2
        if decides(middle):
            top = middle
        else:
            bottom = middle
    return top


def warm_start_ready(win_rate: float, target: float, band: float) -> bool:
    """Whether a warm start's win rate is within `band` of `target` (the edge counts)."""
    return abs(win_rate - target) <= band + 1e-9


class Step(NamedTuple):
    """One decision step of the learners of every round (R x L ...)."""

    areas: np.ndarray[Any, Any]
    mask: np.ndarray[Any, Any]
    flat: np.ndarray[Any, Any]
    row: np.ndarray[Any, Any]
    log_prob: np.ndarray[Any, Any]
    value: np.ndarray[Any, Any]
    valid: np.ndarray[Any, Any]
    # With the heads: the choice of each head (R x L x heads) and the masks it was made under (R x L x choices).
    choice: np.ndarray[Any, Any] | None = None
    head_mask: np.ndarray[Any, Any] | None = None
    # With `Level1Config.team_critic`: the true team state the value head reads (R x L x width).
    critic: np.ndarray[Any, Any] | None = None


class Batch(NamedTuple):
    """The examples of some groups, steps stacked on the first axis (N x R x L ...)."""

    areas: Any
    mask: Any
    flat: Any
    row: Any
    log_prob: Any
    advantage: Any
    target: Any
    valid: Any
    choice: Any = None
    head_mask: Any = None
    critic: Any = None


@functools.partial(jax.jit, static_argnums=0)
def _forward(net: AreaNet, params: Any, obs: Observation) -> tuple[Any, Any, Any, Any]:
    flat = network_input(obs)
    scores, value, *extra = net.apply(params, obs.area_features, obs.area_mask, flat, critic_input(obs))
    return flat, scores, value, (extra[0] if net.action_heads else None)


def _critic(obs: Observation) -> np.ndarray[Any, Any] | None:
    """The critic's input of `obs` as numpy, or None without the team critic."""
    seen = critic_input(obs)
    return None if seen is None else np.asarray(seen)


class _Recorder:
    """A policy that records what its learners saw and chose, one `Step` per call."""

    def __init__(self, env: Level1Env, task: Task) -> None:
        self.steps: list[Step] = []
        self._opening = ScriptedLevel1Policy(env, task.area)
        self._calls = 0

    def __call__(self, obs: Observation) -> Action:
        raise NotImplementedError

    @staticmethod
    def _no_heads(obs: Observation) -> tuple[Any, Any]:
        """The choice and mask fields of a step that holds none (zeros where the heads are on)."""
        if obs.magazine_capacity is None:
            return None, None
        shape = np.asarray(obs.alive).shape
        return np.zeros((*shape, len(HEAD_NAMES)), np.int32), np.zeros((*shape, sum(HEAD_SIZES.values())), np.bool_)

    def _first(self, obs: Observation) -> Action | None:
        """The first order is the task's goal; the call is recorded as an invalid step."""
        if self._calls > 0:
            return None
        self._calls = 1
        shape = np.asarray(obs.alive).shape
        step = Step(
            np.asarray(obs.area_features),
            np.asarray(obs.area_mask),
            np.asarray(network_input(obs)),
            np.zeros(shape, np.int32),
            np.zeros(shape, np.float32),
            np.zeros(shape, np.float32),
            np.zeros(shape, np.bool_),
            *self._no_heads(obs),
            _critic(obs),
        )
        self.steps.append(step)
        return self._opening(obs)


class Sampler(_Recorder):
    """The learned policy, sampling its rows; the learner of a PPO rollout."""

    def __init__(self, env: Level1Env, task: Task, net: AreaNet, params: Any, key: Any) -> None:
        super().__init__(env, task)
        self.net, self.params, self.key = net, params, key

    def __call__(self, obs: Observation) -> Action:
        opening = self._first(obs)
        if opening is not None:
            return opening
        flat, scores, value, logits = _forward(self.net, self.params, obs)
        step_key = jax.random.fold_in(self.key, self._calls)
        row = jax.random.categorical(step_key, scores, axis=-1)
        self._calls += 1
        log_prob = jnp.take_along_axis(jax.nn.log_softmax(scores, axis=-1), row[..., None], axis=-1)[..., 0]
        choice = head_mask = None
        if logits is None:
            action = action_for_rows(obs, row)
        else:
            choices = choose(obs, logits, jax.random.fold_in(step_key, 1))
            choice, head_mask = pack_choices(choices), pack_masks(head_masks(obs))
            log_prob = log_prob + heads_terms(logits, choice, head_mask).log_prob
            action = action_for_rows(obs, row, urgency_values(choices.urgency) if self.net.urgency else None)
            action = action._replace(orders=orders_from_choices(obs, choices, row))
        self.steps.append(
            Step(
                np.asarray(obs.area_features),
                np.asarray(obs.area_mask),
                np.asarray(flat),
                np.asarray(row, np.int32),
                np.asarray(log_prob, np.float32),
                np.asarray(value, np.float32),
                np.asarray(obs.alive) & np.asarray(obs.area_mask).any(-1),
                None if choice is None else np.asarray(choice),
                None if head_mask is None else np.asarray(head_mask),
                _critic(obs),
            )
        )
        return action


class Demonstrator(_Recorder):
    """The scripted policy, recording the row of the area it chooses; the teacher of the warm start."""

    def __init__(self, env: Level1Env, task: Task) -> None:
        super().__init__(env, task)
        self._script = ScriptedLevel1Policy(env, task.area)

    def __call__(self, obs: Observation) -> Action:
        opening = self._first(obs)
        if opening is not None:
            return opening
        action = self._script(obs)
        self._calls += 1
        ids = np.asarray(obs.area_ids)
        hit = (ids == np.asarray(action.area)[..., None]) & np.asarray(obs.area_mask)
        choice = head_mask = None
        if obs.magazine_capacity is not None:
            choice = np.asarray(pack_choices(scripted_choices(obs)))
            head_mask = np.asarray(pack_masks(head_masks(obs)))
        self.steps.append(
            Step(
                np.asarray(obs.area_features),
                np.asarray(obs.area_mask),
                np.asarray(network_input(obs)),
                hit.argmax(axis=-1).astype(np.int32),
                np.zeros(hit.shape[:-1], np.float32),
                np.zeros(hit.shape[:-1], np.float32),
                np.asarray(obs.alive) & hit.any(axis=-1),
                choice,
                head_mask,
                _critic(obs),
            )
        )
        return action


def _same_fight(info: Any, radius: float) -> np.ndarray[Any, Any]:
    """R x L x L: bot i and teammate j are in one fight when j is within `radius` of i, or either sees the other,
    or both see a common enemy. Reads only the world (positions and sight), never the round result."""
    pos = np.asarray(info.positions, np.float64)
    near = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1) <= radius
    mates = np.asarray(info.sees_mate, bool)
    foes = np.asarray(info.sees_enemy, bool)
    common = (foes[:, :, None, :] & foes[:, None, :, :]).any(axis=-1)
    result: np.ndarray[Any, Any] = near | mates | mates.transpose(0, 2, 1) | common
    return result


def time_weight(rewards: Rewards, urgency: Any) -> np.ndarray[Any, Any]:
    """The time weight per game second of a bot whose order has `urgency` (any shape): the price of time."""
    weight: np.ndarray[Any, Any] = rewards.time * (1.0 + rewards.urgency_time * np.asarray(urgency, np.float64))
    return weight


def bot_rewards(info: Any, rewards: Rewards, *, many: bool, urgency: Any = None) -> np.ndarray[Any, Any]:
    """R x L: each learner's reward terms of one step (without the goal bonus). The damage terms are each bot's own;
    with `many`, each bot also gets `team_share` of the mean damage terms of its living teammates (not itself).
    `share_mode` picks which teammates count.
    The time term is never shared. Without `urgency` it is the same for every bot; with it (R x L, the urgency of
    each bot's order), each bot pays the time weight of its own urgency (`time_weight`)."""
    damage = (
        rewards.dealt * np.asarray(info.dealt)
        + rewards.taken * np.asarray(info.taken)
        + rewards.teammates * np.asarray(info.to_teammates)
    ) / FULL_HEALTH
    own = damage
    if many and rewards.share_mode != "none":
        living = np.asarray(info.alive, bool)
        others = living[:, None, :] & ~np.eye(damage.shape[1], dtype=bool)[None]
        if rewards.share_mode == "local":
            others = others & living[:, :, None] & _same_fight(info, rewards.share_radius)
        total = (damage[:, None, :] * others).sum(axis=2)
        count = others.sum(axis=2)
        own = damage + rewards.team_share * np.where(count > 0, total / np.maximum(count, 1), 0.0)
    time = rewards.time if urgency is None else time_weight(rewards, urgency)
    result: np.ndarray[Any, Any] = (own + time * DECISION_STEP).astype(np.float32)
    return result


def death_time_charge(  # noqa: PLR0917
    died: np.ndarray[Any, Any],
    alive: np.ndarray[Any, Any],
    undone: np.ndarray[Any, Any],
    weight: np.ndarray[Any, Any],
    gamma: float,
    cut: int,
) -> np.ndarray[Any, Any]:
    """T x R x L: the time charge a death adds, once, at its step, so a death is never cheaper than living on
    without progress.

    `died` and `alive` (whether a learner was alive when the step began) are T x R x L, `undone` (whether the goal
    of the learner's side was not done at the step's end) T x R, `weight` the learner's time weight per game second
    at the step (T x R x L). A death at step t with the goal undone adds `weight * step * sum(gamma^k)` for k = 1 to
    K, the steps it would have been charged: those before the bot's respawn (the first later step it begins alive;
    from there its new life pays the time itself), else those to the episode cut, the `cut`-th step."""
    steps = died.shape[0]
    charge = np.zeros(died.shape, np.float64)
    for t, r, i in zip(*np.nonzero(died & undone[:, :, None]), strict=True):
        back = np.flatnonzero(alive[t + 1 :, r, i])
        end = t + 1 + int(back[0]) if back.size else max(cut, steps)
        k = np.arange(1, end - t)
        charge[t, r, i] = weight[t, r, i] * DECISION_STEP * float((gamma**k).sum())
    return charge.astype(np.float32)


def play_recorded(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    learner: Callable[[Level1Env, Task], _Recorder],
    other: PolicyFactory,
    tasks: tuple[Task, Task],
    episode: Level1Episode,
    seed: int,
    tables: ExplosiveTables | None,
    rewards: Rewards,
    swapped: bool = False,
    concentrated: Concentration | None = None,
    *,
    gamma: float = 1.0,
    level0: LiveLevel0 | None = None,
) -> tuple[
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
    list[Step],
    np.ndarray[Any, Any],
    np.ndarray[Any, Any],
]:
    """Play one group as `play_group` does, with the learner recording. Returns the score, kills and deaths of each
    round, the learner's steps, the reward of each step, round and learner (T x R x L) and where a learner's life
    ended (T x R x L). With `swapped` the learner and `other` change seats, as in `play_group`: the learner has the
    second seat's goal and team, and its score, kills and deaths are its own.

    With `Level1Config.contract`, each bot pays the time weight of its order's urgency, a death with the goal
    undone adds the death time charge (`death_time_charge`, discounted by `gamma`), and a bot gets `utility_done`
    once, at the step its utility order is done."""
    config = replace(config, opponents="goals")
    env = Level1Env(sim_map, config, seed, episode=episode, explosive_tables=tables, **live_arguments(level0, sim_map))
    give_orders(env, tasks, seed)
    seat = OPPONENT_TEAM if swapped else LEARNER_TEAM
    if swapped:
        enemy, own = other(env, tasks[0]), learner(env, tasks[1])
    else:
        own, enemy = learner(env, tasks[0]), other(env, tasks[1])
    outcome = Outcome(env, *tasks)
    reward: list[np.ndarray[Any, Any]] = []
    live: list[np.ndarray[Any, Any]] = []
    lives: list[np.ndarray[Any, Any]] = []
    ended = np.zeros(config.rounds, np.bool_)
    last = np.zeros(config.rounds, np.int64)
    priced = _TimePrice(env, tasks[1] if swapped else tasks[0], seat, rewards) if config.contract else None
    utility_paid = np.zeros(env.utility_done_seconds(seat).shape, bool)
    watch = None if concentrated is None else concentrated.watch(env, seat)
    while not env.done:
        mine: Action = own(env.observation(seat))
        theirs: Action = enemy(env.observation(LEARNER_TEAM if swapped else OPPONENT_TEAM))
        if watch is not None:
            watch.before()
        info = env.step(theirs, mine, seat) if swapped else env.step(mine, theirs)
        if watch is not None:
            watch.after()
        outcome.watch()
        # A round that ended before this step pays and learns nothing more.
        urgency = None if priced is None else priced.record(info)
        step = bot_rewards(info, rewards, many=config.learners > 1 and config.opponents_count > 1, urgency=urgency)
        if priced is not None:
            done = ~np.isnan(env.utility_done_seconds(seat))
            step = (step + rewards.utility_done * (done & ~utility_paid)).astype(np.float32)
            utility_paid |= done
        reward.append(np.where(ended[:, None], 0.0, step).astype(np.float32))
        lives.append(np.asarray(info.died) & ~ended[:, None])
        live.append(~ended)
        last = np.where(ended, last, len(reward) - 1)
        ended = ended | np.asarray(info.done)
    if watch is not None:
        watch.finish()
    score, kills, deaths = outcome.scores()
    if swapped:
        score, kills, deaths = 1.0 - score, deaths, kills
    table = np.stack(reward)
    for r in range(config.rounds):
        if score[r] == 1.0:
            table[last[r], r] += rewards.goal
    deaths_table = np.stack(lives)
    if priced is not None:
        table = table + priced.charge(deaths_table, gamma)
    steps = [s._replace(valid=s.valid & live[t][:, None]) for t, s in enumerate(own.steps)]
    return score, kills, deaths, steps, table, deaths_table


class _TimePrice:
    """What the urgency price reads of a recorded game, step by step: each bot's urgency and time weight, whether
    it began the step alive, and whether its side's goal was undone at the step's end."""

    def __init__(self, env: Level1Env, task: Task, team: int, rewards: Rewards) -> None:
        self.env, self.task, self.team, self.rewards = env, task, team, rewards
        self.weights: list[np.ndarray[Any, Any]] = []
        self.began: list[np.ndarray[Any, Any]] = []
        self.undone: list[np.ndarray[Any, Any]] = []

    def record(self, info: Any) -> np.ndarray[Any, Any]:
        """Record the step just played and return the urgency of each bot's order (R x L)."""
        urgency = self.env.order_urgency(self.team)
        self.weights.append(time_weight(self.rewards, urgency))
        self.began.append(np.asarray(info.alive, bool))
        self.undone.append(~_goal_done_now(self.env, self.task, self.team))
        return urgency

    def charge(self, died: np.ndarray[Any, Any], gamma: float) -> np.ndarray[Any, Any]:
        """The death time charge of the recorded steps (T x R x L)."""
        cut = math.ceil(self.env.config.episode_seconds / DECISION_STEP - 1e-9)
        return death_time_charge(died, np.stack(self.began), np.stack(self.undone), np.stack(self.weights), gamma, cut)


def _goal_done_now(env: Level1Env, task: Task, team: int) -> np.ndarray[Any, Any]:
    """R: whether the goal of `task` is done now for `team`. A hold is never done: it lasts while the bot lives."""
    if task.kind == "hold":
        return np.zeros(env.config.rounds, np.bool_)
    batch = env.batch
    return goal_done(
        task.kind, task.area, np.asarray(batch.area_ids), np.asarray(batch.state["alive"]), batch.team == team
    )


def _per_learner(reward: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The reward as T x R x L (a round's reward T x R is every learner's)."""
    return reward if reward.ndim == 3 else reward[:, :, None]


def _advantages(
    steps: Sequence[Step],
    reward: np.ndarray[Any, Any],
    cfg: Level1TrainConfig,
    ends: np.ndarray[Any, Any] | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Generalised advantage estimates and the return targets (T x R x L). `reward[t]` is paid after step t; a
    learner's stream ends at its last valid step."""
    values = np.stack([s.value for s in steps])
    valid = np.stack([s.valid for s in steps])
    reward = _per_learner(reward)
    ends = np.zeros(values.shape, bool) if ends is None else ends
    adv = np.zeros_like(values)
    carry = np.zeros(values.shape[1:], np.float32)
    following = np.zeros(values.shape[1:], np.float32)
    for t in range(len(steps) - 1, -1, -1):
        # A death ends the life: the value and the advantage of the next life do not flow back into it.
        cut = np.where(ends[t], 0.0, 1.0)
        delta = reward[t] + cfg.gamma * cut * following - values[t]
        carry = np.where(valid[t], delta + cfg.gamma * cfg.gae_lambda * cut * carry, 0.0)
        adv[t] = carry
        following = np.where(valid[t], values[t], 0.0)
    return adv, adv + values


def _returns(
    steps: Sequence[Step], reward: np.ndarray[Any, Any], gamma: float, ends: np.ndarray[Any, Any] | None = None
) -> np.ndarray[Any, Any]:
    """The discounted return after each step (T x R x L); a learner's stream ends at its last valid step, as in
    `_advantages`."""
    reward = _per_learner(reward)
    ends = np.zeros(reward.shape, bool) if ends is None else ends
    out = np.zeros((len(steps), *steps[0].row.shape), np.float32)
    total = np.zeros(steps[0].row.shape, np.float32)
    for t in range(len(steps) - 1, -1, -1):
        total = np.where(steps[t].valid, reward[t] + gamma * np.where(ends[t], 0.0, total), 0.0).astype(np.float32)
        out[t] = total
    return out


def _stack(steps: Sequence[Step], adv: np.ndarray[Any, Any], target: np.ndarray[Any, Any]) -> Batch:
    return Batch(
        np.stack([s.areas for s in steps]),
        np.stack([s.mask for s in steps]),
        np.stack([s.flat for s in steps]),
        np.stack([s.row for s in steps]),
        np.stack([s.log_prob for s in steps]),
        adv,
        target,
        np.stack([s.valid for s in steps]),
        None if steps[0].choice is None else np.stack([s.choice for s in steps if s.choice is not None]),
        None if steps[0].head_mask is None else np.stack([s.head_mask for s in steps if s.head_mask is not None]),
        None if steps[0].critic is None else np.stack([s.critic for s in steps if s.critic is not None]),
    )


def _concat(batches: Sequence[Batch]) -> Batch:
    return Batch(*(None if parts[0] is None else np.concatenate(parts) for parts in zip(*batches, strict=True)))


def _pad(batch: Batch, size: int) -> Batch:
    """Fill the first axis up to `size` rows with copies of the first row, marked invalid so that no loss term reads
    them. A batch that is already larger is rounded up to a multiple of `size`."""
    n = batch.valid.shape[0]
    target = size * math.ceil(n / size)
    if target == n:
        return batch
    padded = Batch(*(None if x is None else np.concatenate([x, np.repeat(x[:1], target - n, axis=0)]) for x in batch))
    return padded._replace(
        valid=np.concatenate([batch.valid, np.zeros((target - n, *batch.valid.shape[1:]), np.bool_)])
    )


def _flatten(batch: Batch) -> Batch:
    """Fold the step and round axes into one, so the network sees N*R x L ..."""
    return Batch(*(None if x is None else x.reshape(-1, *x.shape[2:]) for x in batch))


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


def _bc_loss(net: AreaNet, params: Any, b: Batch, cfg: Level1TrainConfig) -> tuple[Any, dict[str, Any]]:
    scores, value, *extra = net.apply(params, b.areas, b.mask, b.flat, b.critic)
    logp = jnp.take_along_axis(jax.nn.log_softmax(scores, axis=-1), b.row[..., None], axis=-1)[..., 0]
    weight = b.valid.astype(jnp.float32)
    n = jnp.maximum(weight.sum(), 1.0)
    clone = -(logp * weight).sum() / n
    critic = (((value - b.target) ** 2) * weight).sum() / n
    loss = clone + cfg.value_coefficient * critic
    terms = {"bc_loss": clone, "value_loss": critic}
    if net.action_heads:
        nll = heads_terms(extra[0], b.choice, b.head_mask).nll
        per_head = {f"bc_{name}": (x * weight).sum() / n for name, x in nll.items()}
        loss = loss + sum(per_head.values())
        terms.update(per_head)
    return loss, terms


def _optimizer(cfg: Level1TrainConfig, rate: float) -> optax.GradientTransformation:
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(rate))


@functools.partial(jax.jit, static_argnames=("net", "loss", "optimizer", "cfg"))
def _update(  # noqa: PLR0917
    net: AreaNet, loss: Callable[..., Any], optimizer: Any, cfg: Level1TrainConfig, params: Any, state: Any, b: Batch
) -> tuple[Any, Any, dict[str, Any]]:
    (value, terms), grads = jax.value_and_grad(lambda p: loss(net, p, b, cfg), has_aux=True)(params)
    updates, state = optimizer.update(grads, state, params)
    return optax.apply_updates(params, updates), state, {"loss": value, "grad_norm": optax.global_norm(grads), **terms}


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
    from mapgen.sim.level1learned import LearnedLevel1Policy  # noqa: PLC0415

    def make(env: Level1Env, task: Task) -> Level1Policy:
        learned = LearnedLevel1Policy(params, net)
        opening = ScriptedLevel1Policy(env, task.area)
        calls = 0

        def play(obs: Observation) -> Action:
            nonlocal calls
            calls += 1
            return opening(obs) if calls == 1 else learned(obs)

        return play

    return make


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
        self.optimizer = _optimizer(config, config.ppo_learning_rate)
        self.state: Any = None
        self.pending: list[Batch] = []
        self.updates = 0
        # The last finished iteration and the pool after it: what a stop saves.
        self.done = -1
        self.pool: Mapping[str, Any] = {}
        # Where the warm start stands: the epochs played and whether it is over.
        self.bc_epoch = 0
        self.warm_started = False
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
        self.log.append(line)
        if self.run_dir is not None:
            with (self.run_dir / METRICS_FILE).open("a", encoding="utf-8") as out:
                out.write(json.dumps(line, sort_keys=True) + "\n")

    def start_metrics(self) -> None:
        """A fresh run starts an empty `metrics.jsonl`."""
        if self.run_dir is not None:
            (self.run_dir / METRICS_FILE).write_text("", encoding="utf-8")
            (self.run_dir / RESUME_FILE).unlink(missing_ok=True)

    # --- restarting ---
    def save_resume(self, league: League, state: Any = None) -> None:
        """Write what a restart needs after `self.done`: weights, optimiser, league, pool, update count and where
        the warm start stands. `state` is the optimiser's state when it is not the PPO one (a stop in the warm
        start)."""
        if self.run_dir is None:
            return
        data = {
            "iteration": self.done,
            "warm_started": self.warm_started,
            "bc_epoch": self.bc_epoch,
            "updates": self.updates,
            "log_lines": len(self.log),
            "fire_rows": self.level1.fire_rows,
            "kit_stats": self.level1.kit_stats,
            "level0_state": self.level1.level0_state,
            "conflict_rows": level0order.ROW_WIDTH,
            "team_counts": self.level1.team_counts,
            "team_critic": self.level1.team_critic,
            "respawn_lives": self.level1.respawn_lives,
            "contract": self.level1.contract,
            "params": jax.tree.map(np.asarray, self.params),
            "optimizer": jax.tree.map(
                np.asarray, flax.serialization.to_state_dict(self.state if state is None else state)
            ),
            "pool": jax.tree.map(np.asarray, dict(self.pool)),
            "league": json.dumps(league.state(), sort_keys=True),
            "level0": json.dumps(self.level0, sort_keys=True),
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(self.run_dir / RESUME_FILE, bytes(flax.serialization.msgpack_serialize(data)))

    def load_resume(self, league: League) -> int:
        """Restore a run from `RESUME_FILE`. Returns the first iteration to play; the warm start's flag and epoch and
        the pool are set on the trainer."""
        if self.run_dir is None or not (self.run_dir / RESUME_FILE).is_file():
            raise Level1InputError("there is nothing to resume: the run folder has no resume file")
        state = flax.serialization.msgpack_restore((self.run_dir / RESUME_FILE).read_bytes())
        # A resume file without the key was saved before a learned level 0 could play under level 1.
        difference = level0_difference(json.loads(state.get("level0", '{"source": "scripted"}')), self.level0)
        if difference is not None:
            raise Level1InputError(
                f"the run folder cannot resume: {difference}; pin the level 0 it was trained over, or start a new run"
            )
        for switch in (
            "fire_rows",
            "kit_stats",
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
        self.warm_started = bool(state["warm_started"])
        self.bc_epoch = int(state["bc_epoch"])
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

    # --- the warm start ---
    def warm_start(
        self,
        regions: Sequence[SimMap],
        tables_for: TablesFor,
        settings: GameSettings,
        league: League,
        stop: threading.Event | None = None,
        *,
        level0: LiveLevel0 | None = None,
    ) -> bool:
        """Play the scripted rounds and clone them. A restart plays the same rounds again (they are seeded) and
        goes on from the epoch it saved. Returns False when `stop` ended it: the state is saved."""
        cfg = self.cfg
        batches: list[Batch] = []
        for group in range(cfg.bc_groups):
            sim_map, tasks, gseed = group_inputs(regions, self.level1, group, cfg.seed + 1)
            with startup.step("demonstrations", f"group {group + 1} of {cfg.bc_groups}"):
                *_, steps, reward, ends = play_recorded(
                    sim_map,
                    self.level1,
                    Demonstrator,
                    scripted_benchmark,
                    tasks,
                    Level1Episode(self._knobs(gseed), settings),
                    gseed,
                    tables_for(sim_map),
                    cfg.rewards,
                    gamma=cfg.gamma,
                    level0=level0,
                )
            batches.append(
                _stack(
                    steps, np.zeros_like(np.stack([x.value for x in steps])), _returns(steps, reward, cfg.gamma, ends)
                )
            )
        data = _flatten(_concat(batches))
        first = data
        optimizer = _optimizer(cfg, cfg.bc_learning_rate)
        if self.params is None:
            self.params = self.net.init(
                jax.random.PRNGKey(cfg.seed),
                first.areas[:1],
                first.mask[:1],
                first.flat[:1],
                None if first.critic is None else first.critic[:1],
            )
            state = optimizer.init(self.params)
        else:
            state = self.state
        jb = Batch(*(None if x is None else jnp.asarray(x) for x in data))
        begin = self.bc_epoch
        while True:
            # Clone up to the next check, then play the warm start against the scripted policy.
            with startup.step("clone", f"epochs {begin} to {(begin // cfg.bc_epochs + 1) * cfg.bc_epochs}"):
                for epoch in range(begin, (begin // cfg.bc_epochs + 1) * cfg.bc_epochs):
                    if stop is not None and stop.is_set():
                        self.bc_epoch = epoch
                        self.save_resume(league, state)
                        return False
                    self.params, state, logged = _update(self.net, _bc_loss, optimizer, cfg, self.params, state, jb)
                    self.record({"phase": "bc", "step": epoch, **{k: float(v) for k, v in logged.items()}})
            begin = epoch = (begin // cfg.bc_epochs + 1) * cfg.bc_epochs
            with startup.step("warm_check", f"epoch {epoch}"):
                rate, games = self.warm_win_rate(regions, tables_for, settings, level0)
            ready = warm_start_ready(rate, cfg.warm_target, cfg.warm_band)
            self.record({"phase": "warm_check", "step": epoch, "win_rate": rate, "games": games, "ready": ready})
            if ready:
                break
            if epoch >= cfg.bc_max_epochs:
                raise Level1TrainError(
                    f"the warm start won {rate:.3f} of its games against the scripted policy after {epoch} epochs, "
                    f"not within {cfg.warm_band} of {cfg.warm_target}; PPO was not started"
                )
        self.state = self.optimizer.init(self.params)
        self.bc_epoch, self.warm_started = 0, True
        return True

    def warm_win_rate(
        self,
        regions: Sequence[SimMap],
        tables_for: TablesFor,
        settings: GameSettings,
        level0: LiveLevel0 | None = None,
    ) -> tuple[float, int]:
        """The win rate of the warm start against the scripted policy on the training regions, and the games
        played (whole groups of rounds, so possibly more than `warm_games`)."""
        cell = play_cell(
            regions,
            self.level1,
            policy_factory(self.params, self.net),
            scripted_benchmark,
            skill="mid",
            settings=settings,
            games=self.cfg.games_per_check(),
            seed=self.cfg.seed + 4,
            tables_for=tables_for,
            level0=level0,
            pool=PlayPool(
                self.cfg.warm_workers or startup.auto_workers(),
                functools.partial(policy_factory, jax.device_get(self.params), self.net),
                scripted_benchmark,
            ),
        )
        return float(cell["win_rate"]), int(cell["games"])

    def warm_summary(self) -> dict[str, Any]:
        """The last warm-start check, from the metrics: the win rate, its games and the epochs cloned."""
        last = [x for x in self.log if x["phase"] == "warm_check"][-1]
        return {"win_rate": last["win_rate"], "games": last["games"], "bc_epochs": last["step"]}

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

        def make(env: Level1Env, task: Task) -> _Recorder:
            return Sampler(env, task, self.net, params, key)

        score, kills, deaths, steps, reward, ends = play_recorded(
            sim_map,
            config,
            make,
            other,
            tasks,
            episode,
            seed,
            tables,
            self.cfg.rewards,
            swapped,
            self.damage if config.bullet_damage else None,
            gamma=self.cfg.gamma,
            level0=level0,
        )
        self.absorb(steps, reward, ends)
        return score, kills, deaths

    def absorb(self, steps: list[Step], reward: np.ndarray[Any, Any], ends: np.ndarray[Any, Any]) -> None:
        """Keep one game's rollout for the next update."""
        adv, target = _advantages(steps, reward, self.cfg, ends)
        self.pending.append(_stack(steps, adv, target))

    def play_pairs(self, iteration: int, params: Any, pairs: Sequence[Pair]) -> list[tuple[Games, Games]]:
        """The games of `pairs` played by the worker processes and kept as `play` keeps them, in the serial order."""
        assert self.rollouts is not None
        out: list[tuple[Games, Games]] = []
        for pair, games in zip(pairs, self.rollouts.play(iteration, params, self.pool, pairs), strict=True):
            self.setups.add((id(self.regions[pair.region]), pair.seed, *pair.tasks))
            scored: list[Games] = []
            for game in games:
                self.absorb(game.steps, game.reward, game.ends)
                if game.damage is not None:
                    self.damage.totals += game.damage
                scored.append((game.score, game.kills, game.deaths))
            out.append((scored[0], scored[1]))
        return out

    def learner(self, _iteration: int) -> Any:
        return self.params

    def update(self) -> None:
        data = _pad(_flatten(_concat(self.pending)), self.update_rows)
        self.pending = []
        setups, self.setups = len(self.setups), set()
        concentration, self.damage = self.damage.flat(), Concentration()
        jb = Batch(*(None if x is None else jnp.asarray(x) for x in data))
        logged: dict[str, Any] = {}
        for _ in range(self.cfg.ppo_epochs):
            self.params, self.state, logged = _update(
                self.net, _ppo_loss, self.optimizer, self.cfg, self.params, self.state, jb
            )
        self.record(
            {
                "phase": "ppo",
                "step": self.updates,
                "examples": int(data.valid.sum()),
                "setups": setups,
                **concentration,
                **{k: float(v) for k, v in logged.items()},
            }
        )
        self.updates += 1
        if self.run_dir is not None:
            path = self.run_dir / CHECKPOINT_DIR / f"level1-{self.updates:05d}{CHECKPOINT_SUFFIX}"
            save_params(path, self.params)
            self.write_sidecar(path, self.params)

    def write_sidecar(self, path: Path, params: Any) -> None:
        """The fingerprint file of the level-1 checkpoint at `path`, with the level 0 it was trained over. Over a
        pinned level-0 checkpoint, the fingerprint's level-0 model is that checkpoint's own fingerprint."""
        stored = fingerprint.level1_fingerprint(self.level1, self.level0_fingerprint, params)
        fingerprint.write_sidecar(path, {**stored, LEVEL0_CHECKPOINT_KEY: self.level0})


@dataclass(frozen=True)
class TrainResult:
    params: Any
    warm_start: Any
    episodes: list[EpisodeResult]
    metrics: list[dict[str, Any]]
    stopped: bool = False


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


def _start_pool(workers: int, shipped: Shipped | None, config: Level1TrainConfig, warm: Any) -> RolloutPool | None:
    """The pool that plays the league games, or None to play them in this process."""
    if workers == 1 or shipped is None:
        return None
    from mapgen.sim.level1rollouts import RolloutPool  # noqa: PLC0415

    return RolloutPool(workers, shipped, train_seed=config.seed, rewards=config.rewards, gamma=config.gamma, warm=warm)


def default_net(level1: Level1Config) -> AreaNet:
    """The network that `train` builds for `level1` when it is given none."""
    return AreaNet(
        urgency=level1.urgency,
        action_heads=level1.heads,
        pickup=level1.heads and level1.contract,
        critic_width=level1.critic_width(),
    )


def _head_layers(net: AreaNet) -> list[str]:
    """The names of the output layers that `net`'s switches add to the plain network."""
    if net.action_heads:
        return [f"head_{n}" for n in HEAD_SIZES if head_on(n, urgency=net.urgency, pickup=net.pickup)]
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
    settings: GameSettings = ROUND_SERVER,
    tables_for: TablesFor = _no_tables,
    resume: bool = False,
    stop: threading.Event | None = None,
    after_update: Callable[[int], None] | None = None,
    on_training: Callable[[int], None] | None = None,
    level0: LiveLevel0 | None = None,
    workers: int = 1,
    shipped: Shipped | None = None,
) -> TrainResult:
    """Warm-start from the scripted policy, then train with PPO against the league, on `regions`.

    With a `run_dir` the run writes `metrics.jsonl` (one line per warm-start epoch and PPO update), the weights of
    the warm start (`checkpoints/warm_start.msgpack`) and of each update (`checkpoints/level1-<n>.msgpack`),
    `exams/league.json` and `level1_train.json`. A checkpoint is the network weights; `load_params` reads it and
    `policy_factory` makes the exam's policy from it.

    Each PPO update is padded to a fixed number of rows, so it compiles once. After every iteration the run also
    writes `resume.msgpack` (weights, optimiser state, league and pool). `resume=True` continues from it: the warm
    start is not played again, `metrics.jsonl` keeps its lines up to the saved iteration and grows from there, and the
    run ends in the same state as an unbroken one (`TrainResult.episodes` then holds only the iterations played now).
    Without `resume` the run starts fresh and empties `metrics.jsonl`. `after_update(iteration)` is called when an
    iteration's PPO update and checkpoint are done (the run's memory line is read there). `on_training(start)` is called
    once the warm start is over, before the PPO iterations, with the number of updates already done (non-zero when
    resuming). A `level0` plays the learners' team through the motor in the warm start, its checks and
    every league game (none: the batch's own walk). Each checkpoint's fingerprint file and the resume file record
    which level 0 that is (`level0_identity`); a resume over another level 0 raises `Level1InputError`.

    With `workers` above 1 the games of each PPO iteration are played by that many `spawn` processes
    (`level1rollouts.RolloutPool`), started with `shipped` (the regions, their meshes, the config and the network, as
    `level1team.Shipped`). The rollouts, rewards, results and `exams/league.json` are the serial run's, byte for byte.
    The warm start and its checks stay in this process, and a pinned `level0` is not yet supported with workers."""
    _check_inputs(regions, level1, run_dir, resume)
    _check_workers(workers, shipped, level0)
    net = net or default_net(level1)
    _check_net(level1, net)
    if run_dir is not None:
        (run_dir / CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    trainer = _Trainer(config, level1, run_dir, net, level0)
    league = League(config.league, seed=config.seed)
    start = 0
    if resume:
        start = trainer.load_resume(league)
    else:
        trainer.start_metrics()
    if not trainer.warm_started:
        if not trainer.warm_start(regions, tables_for, settings, league, stop, level0=level0):
            return TrainResult(trainer.params, trainer.params, [], trainer.log, stopped=True)
        warm = jax.tree.map(jnp.copy, trainer.params)
        if run_dir is not None:
            warm_path = run_dir / CHECKPOINT_DIR / f"{WARM_START_NAME}{CHECKPOINT_SUFFIX}"
            save_params(warm_path, warm)
            trainer.write_sidecar(warm_path, warm)
    else:
        assert run_dir is not None
        warm = load_params(run_dir / CHECKPOINT_DIR / f"{WARM_START_NAME}{CHECKPOINT_SUFFIX}")
    members = {WARM_START_NAME: policy_factory(warm, trainer.net), BENCHMARK_NAME: scripted_benchmark}
    if on_training is not None:
        on_training(start)
    pool = _start_pool(workers, shipped, config, warm)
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
        )
    finally:
        if pool is not None:
            pool.close()
    if trainer.done < config.iterations - 1:
        trainer.save_resume(league)
        return TrainResult(trainer.params, warm, episodes, trainer.log, stopped=True)
    if run_dir is not None:
        document = {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "config": asdict(config),
            "param_bytes": param_bytes(trainer.params),
            "ppo_updates": trainer.updates,
            "warm_start": trainer.warm_summary(),
        }
        (run_dir / SUMMARY_FILE).write_bytes(dumps(document))
    return TrainResult(trainer.params, warm, episodes, trainer.log)


__all__ = [
    "LEVEL0_CHECKPOINT_KEY",
    "Level1InputError",
    "Level1TrainConfig",
    "Level1TrainError",
    "Rewards",
    "TrainResult",
    "bot_rewards",
    "checkpoint_level0",
    "death_time_charge",
    "level0_difference",
    "level0_identity",
    "load_params",
    "param_bytes",
    "policy_factory",
    "save_params",
    "time_weight",
    "train",
    "warm_start_ready",
]
