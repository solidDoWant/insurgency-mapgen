"""What a training play of level 1 leaves for the learner, worked out on the device: rewards, the price of time, the
advantages, the examples of the PPO step and the score of the rounds.

`Learning` is the `Finish` rule of a compiled play (`mapgen.sim.level1loop`), so all of it is part of the call that
plays. A table has the decisions on its first axis (T x R x L: decisions, rounds, learners)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.level1cache import attacks_cache
from mapgen.sim.level1concentration import RATIOS
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM
from mapgen.sim.level1loop import Finish, Keep, Played
from mapgen.sim.level1players import Row
from mapgen.sim.policy import DECISION_STEP

if TYPE_CHECKING:
    from mapgen.sim.level1env import Level1Env
    from mapgen.sim.level1exam import Task

SHARE_MODES: Final = ("none", "local", "team")
GOAL_KINDS: Final = ("move", "take", "leave", "hold")
MOVE, TAKE, LEAVE, HOLD = range(4)
SEATS: Final = (LEARNER_TEAM, OPPONENT_TEAM)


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
    share_mode: str = "local"
    share_radius: float = 1500.0  # units

    def __post_init__(self) -> None:
        if self.share_mode not in SHARE_MODES:
            raise ValueError(f"unknown share_mode {self.share_mode!r}; use one of {SHARE_MODES}")
        if not self.share_radius >= 0.0:
            raise ValueError(f"share_radius must be 0 or more, got {self.share_radius}")


class Batch(NamedTuple):
    """The examples of some groups, decisions stacked on the first axis (N x R x L ...)."""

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


def _same_fight(info: Any, radius: float) -> Any:
    """... x L x L: bot i and teammate j are in one fight when j is within `radius` of i, or either sees the other,
    or both see a common enemy. Reads only the world (positions and sight), never the round result."""
    pos, mates, foes = (
        jnp.asarray(info.positions),
        jnp.asarray(info.sees_mate, bool),
        jnp.asarray(info.sees_enemy, bool),
    )
    near = jnp.linalg.norm(pos[..., :, None, :] - pos[..., None, :, :], axis=-1) <= radius
    common = (foes[..., :, None, :] & foes[..., None, :, :]).any(axis=-1)
    return near | mates | jnp.swapaxes(mates, -1, -2) | common


def time_weight(rewards: Rewards, urgency: Any) -> np.ndarray[Any, Any]:
    """The time weight per game second of a bot whose order has `urgency` (any shape): the price of time."""
    weight: np.ndarray[Any, Any] = rewards.time * (1.0 + rewards.urgency_time * np.asarray(urgency, np.float64))
    return weight


def bot_rewards(info: Any, rewards: Rewards, *, many: bool, price: Any = None) -> Any:
    """... x R x L: each learner's reward terms of one decision (without the goal bonus). The damage terms are each
    bot's own; with `many`, each bot also gets `team_share` of the mean damage terms of its living teammates (not
    itself). `share_mode` picks which teammates count. The time term is never shared: `price` is the time weight of
    each bot (`time_weight` of its order's urgency), without one that of no urgency."""
    damage = (
        rewards.dealt * jnp.asarray(info.dealt)
        + rewards.taken * jnp.asarray(info.taken)
        + rewards.teammates * jnp.asarray(info.to_teammates)
    ) / FULL_HEALTH
    own = damage
    if many and rewards.share_mode != "none":
        living = jnp.asarray(info.alive, bool)
        others = living[..., None, :] & ~jnp.eye(damage.shape[-1], dtype=bool)
        if rewards.share_mode == "local":
            others = others & living[..., :, None] & _same_fight(info, rewards.share_radius)
        total, count = (damage[..., None, :] * others).sum(axis=-1), others.sum(axis=-1)
        own = damage + rewards.team_share * jnp.where(count > 0, total / jnp.maximum(count, 1), 0.0)
    time = rewards.time if price is None else jnp.asarray(price, jnp.float32)
    return (own + time * DECISION_STEP).astype(jnp.float32)


def discounted_steps(gamma: float, most: int) -> np.ndarray[Any, Any]:
    """`sum(gamma^k)` for k = 1 to n, for every n from 0 to `most`."""
    return np.concatenate([[0.0], np.cumsum(gamma ** np.arange(1, most + 1, dtype=np.float64))]).astype(np.float32)


def death_time_charge(died: Any, alive: Any, undone: Any, price: Any, sums: Any, last: Any) -> Any:  # noqa: PLR0917
    """T x R x L: the time charge a death adds, once, at its decision, so a death is never cheaper than living on
    without progress.

    `died` and `alive` (whether a learner was alive when the decision began) are T x R x L, `undone` (whether the goal
    of the learner's side was not done at its end) T x R, `price` (R x L) the learner's time weight per game second.
    A death at decision t with the goal undone adds `price * step * sum(gamma^k)` for k = 1 to K, the decisions it
    would have been charged: those before the bot's respawn (the first later one it begins alive; from there its new
    life pays the time itself), else those to decision `last`. `sums` are the `discounted_steps`."""
    at = jnp.arange(died.shape[0], dtype=jnp.int32)[:, None, None]
    begins = jnp.where(alive, at, last)
    back = jax.lax.cummin(begins, axis=0, reverse=True)
    back = jnp.concatenate([back[1:], jnp.broadcast_to(jnp.asarray(last, back.dtype), back[:1].shape)])
    charge = price * DECISION_STEP * sums[jnp.maximum(back - at - 1, 0)]
    return jnp.where(died & undone[..., None], charge, 0.0).astype(jnp.float32)


def advantages(  # noqa: PLR0917
    value: Any, valid: Any, reward: Any, ends: Any, gamma: float, gae_lambda: float
) -> tuple[Any, Any]:
    """Generalised advantage estimates and the return targets (T x R x L). `reward[t]` is paid after decision t; a
    learner's stream ends at its last valid decision."""

    def back(later: tuple[Any, Any], x: tuple[Any, ...]) -> tuple[tuple[Any, Any], Any]:
        carry, following = later
        value, valid, reward, ends = x
        # A death ends the life: the value and the advantage of the next life do not flow back into it.
        cut = jnp.where(ends, 0.0, 1.0)
        delta = reward + gamma * cut * following - value
        carry = jnp.where(valid, delta + gamma * gae_lambda * cut * carry, 0.0)
        return (carry, jnp.where(valid, value, 0.0)), carry

    zero = jnp.zeros(value.shape[1:], jnp.float32)
    _, adv = jax.lax.scan(back, (zero, zero), (value, valid, reward, ends), reverse=True)
    return adv, adv + value


def goal_done(kind: Any, area: Any, ids: Any, alive: Any, mine: Any) -> Any:
    """Whether each round's goal of `kind` (`GOAL_KINDS`) on `area` is done now for the side `mine` (a mask of the
    agents). `ids` and `alive` are ... x A. Move to: a bot of the side is alive in the area. Take: one is alive in it
    and no enemy is. Leave: one is alive and not in it. A hold is never done: it lasts while the bot lives."""
    inside = (ids == area) & alive
    own_in, enemy_in = (inside & mine).any(axis=-1), (inside & ~mine).any(axis=-1)
    out = (alive & ~inside & mine).any(axis=-1)
    return jnp.select([kind == MOVE, kind == TAKE, kind == LEAVE], [own_in, own_in & ~enemy_in, out], False)


class Goals(NamedTuple):
    """The tasks of the two teams (the learners' team's first) as arrays of two."""

    kind: Any
    area: Any
    cache: Any  # the goal is a weapon cache
    attacks: Any  # and the side must destroy it


def goals_of(tasks: Sequence[Task]) -> Goals:
    return Goals(
        np.asarray([GOAL_KINDS.index(t.kind) for t in tasks], np.int32),
        np.asarray([t.area for t in tasks], np.int32),
        np.asarray([t.cache for t in tasks], bool),
        np.asarray([attacks_cache(t) for t in tasks], bool),
    )


class Sides(NamedTuple):
    """What the rules read of the rounds: the area id and the life of every agent, and whether the cache stands."""

    ids: Any
    alive: Any
    stands: Any


def sides_of(frame: Mapping[str, Any], ids: Any, has_cache: Any) -> Sides:
    left = frame.get("left")
    stands = has_cache if left is None else has_cache & (left > 0.0)
    return Sides(ids[frame["area_index"]], frame["alive"], jnp.broadcast_to(stands, frame["alive"].shape[:-1]))


def task_done(goals: Goals, side: int, now: Sides, mine: Any) -> Any:
    """Whether the task of `side` is done now for the agents `mine`: `goal_done`, or for a cache whether it is
    destroyed or, for its defenders, stands."""
    area = goal_done(goals.kind[side], goals.area[side], now.ids, now.alive, mine)
    return jnp.where(goals.cache[side], jnp.where(goals.attacks[side], ~now.stands, now.stands), area)


def score_of(goals: Goals, each: Sides, end: Sides, played: Any, team: Any) -> Any:
    """R: the score of the first team (1, 0.5, 0). `each` has the state after every decision, `end` the last one,
    `team` is each agent's team. A side holds its area when the other one never took it and it has a living bot."""
    done = []
    for side, seat in enumerate(SEATS):
        mine = team == seat
        took = goal_done(TAKE, goals.area[0], each.ids, each.alive, ~mine) & played[:, None]
        held = ~took.any(axis=0) & (end.alive & mine).any(axis=-1)
        holds = (goals.kind[side] == HOLD) & ~goals.cache[side]
        done.append(jnp.where(holds, held, task_done(goals, side, end, mine)))
    mine, other = done
    return jnp.where(mine & ~other, 1.0, jnp.where(other & ~mine, 0.0, 0.5))


def damage_by_ratio(before: Mapping[str, Any], after: Mapping[str, Any], played: Any, side: Any) -> Any:
    """2 x ratios x 2: the damage of each side by the ratio of living players at the start of the decision, split by
    whether the victim died of it later (`level1concentration`). `before` and `after` hold alive, health and respawns
    of each decision (T x R x A) and `side` (A) is 0 for the learner's side."""
    dealers, ratios = jnp.arange(2)[:, None, None], jnp.arange(len(RATIOS))

    def step(on_record: Any, x: tuple[Any, ...]) -> tuple[Any, Any]:
        was, now, played = x
        alive, health = was["alive"], was["health"]
        # A death and its respawn can happen in one decision, so a player counts as dead when it is not alive now or
        # its respawn count went up. Such a player lost all the health it had.
        died = alive & (~now["alive"] | (now["respawns"] > was["respawns"])) & played
        lost = jnp.where(died, health, jnp.maximum(health - jnp.maximum(now["health"], 0.0), 0.0))
        lost = jnp.where(alive & played, lost, 0.0)
        counts = jnp.stack([(alive & (side == s)).sum(axis=1) for s in (0, 1)])
        ratio = jnp.sign(counts - counts[::-1]) + 1  # dealing side x R
        victims = side[None, None, :] != dealers
        on_record = on_record + jnp.where(victims & (ratio[..., None] == ratios[:, None, None, None]), lost, 0.0)
        # A player that died keeps no damage on record, so a respawn starts clean.
        return jnp.where(died, 0.0, on_record), jnp.where(died, on_record, 0.0).sum(axis=(-1, -2))

    shape = (len(RATIOS), 2, *before["alive"].shape[1:])
    rest, into_dead = jax.lax.scan(step, jnp.zeros(shape, jnp.float32), (before, after, played))
    return jnp.stack([rest.sum(axis=(-1, -2)), into_dead.sum(axis=0)], axis=-1).transpose(1, 0, 2)


class Rollout(NamedTuple):
    """A training play on the device."""

    batch: Batch
    score: Any  # R: of the learner
    kills: Any
    deaths: Any
    damage: Any  # `damage_by_ratio`; None without combat
    reward: Any  # T x R x L
    ends: Any  # T x R x L: a learner's life ended


@dataclass(frozen=True)
class Learning:
    """The `Finish` rule of a training play."""

    rewards: Rewards
    gamma: float
    gae_lambda: float
    many: bool
    contract: bool
    combat: bool
    learner: int | None  # the learner's team; None: it is an input (`t["side"]`), and both seatings share the rule

    def __call__(self, t: dict[str, Any], p: Played) -> Rollout:
        rewards, info, rows = self.rewards, p.info, p.rows
        # Either a number of the program or an input.
        side: Any = t["side"] if self.learner is None else self.learner
        seat: Any = jnp.where(side == SEATS[0], 0, 1) if self.learner is None else SEATS.index(self.learner)
        over = jax.lax.cummax((info.done | ~p.played[:, None]).astype(jnp.int32), axis=0) > 0
        # A round that ended before this decision pays and learns nothing more.
        ended = jnp.concatenate([jnp.zeros_like(over[:1]), over[:-1]])[..., None]
        reward = bot_rewards(info, rewards, many=self.many, price=t["price"])
        if self.contract:
            given = [p.frames[f"utility.{team}.done"] for team in (SEATS if self.learner is None else (self.learner,))]
            done = jnp.where(seat == 0, given[0], given[-1]) >= 0
            new = done & ~jnp.concatenate([jnp.zeros_like(done[:1]), done[:-1]])
            reward = reward + rewards.utility_done * new
        reward = jnp.where(ended, 0.0, reward).astype(jnp.float32)
        ends = info.died & ~ended

        mine = t["team"] == side
        each, end = (sides_of(frame, t["ids"], t["has_cache"]) for frame in (p.frames, p.end))
        first = score_of(t["goals"], each, end, p.played, t["team"])
        points = jnp.where(seat == 0, first, 1.0 - first)
        last = jnp.arange(reward.shape[0])[:, None] == (~ended[..., 0]).sum(axis=0) - 1
        reward = reward + rewards.goal * (last & (points == 1.0))[..., None]
        if self.contract:
            goals = t["goals"]
            undone = ~task_done(goals, seat, each, mine) | (goals.kind[seat] == HOLD)
            final = jnp.maximum(t["cut"], p.played.sum())
            reward = reward + death_time_charge(ends, info.alive, undone, t["price"], t["sums"], final)
        valid = rows.valid & ~ended
        adv, target = advantages(rows.value, valid, reward, ends, self.gamma, self.gae_lambda)
        damage = None
        if self.combat:
            names = ("alive", "health", "respawns")
            after = {n: p.frames[n] for n in names}
            before = {n: jnp.concatenate([p.start[n][None], after[n][:-1]]) for n in names}
            damage = damage_by_ratio(before, after, p.played, jnp.where(mine, 0, 1))
        deaths = p.deaths
        return Rollout(
            self._batch(p, valid, adv, target),
            points,
            jnp.where(mine, 0, deaths).sum(axis=1),
            jnp.where(mine, deaths, 0).sum(axis=1),
            damage,
            reward,
            ends,
        )

    @staticmethod
    def _batch(p: Played, valid: Any, adv: Any, target: Any) -> Batch:
        # A decision that was not played is a copy of the first one, marked invalid.
        rows: Row = jax.tree.map(lambda x: jnp.where(p.played.reshape(-1, *[1] * (x.ndim - 1)), x, x[:1]), p.rows)
        return Batch(
            rows.areas,
            rows.mask,
            rows.flat,
            rows.row,
            rows.log_prob,
            adv,
            target,
            valid,
            rows.choice,
            rows.head_mask,
            rows.critic,
        )


def learning(
    env: Level1Env,
    tasks: Sequence[Task],
    team: int,
    rewards: Rewards,
    *,
    gamma: float,
    gae_lambda: float,
    either: bool = False,
) -> tuple[Keep, Finish]:
    """What a training play of `env` keeps, and the rule that makes the examples of the learner's `team` of it. With
    `either` the team is an input of the rule (`level1loop.play_whole`)."""
    config, batch = env.config, env.batch
    learners = batch.team == team
    entries: list[tuple[str | int, str]] = [("core", n) for n in ("alive", "area_index", "health", "respawns")]
    if env._cache_health is not None:
        entries.append((batch.hooks.index(env._cache_health), "left"))
    price = np.full((config.rounds, int(learners.sum())), rewards.time)
    if config.contract:
        entries += [("memory", f"utility.{side}.done") for side in (SEATS if either else (team,))]
        price = time_weight(rewards, env.order_urgency(team))
    cut = math.ceil(config.episode_seconds / DECISION_STEP - 1e-9)
    inputs = {
        "price": price.astype(np.float32),
        "goals": goals_of(tasks),
        "team": np.asarray(batch.team, np.int32),
        "side": np.int32(team),
        "ids": np.asarray(batch.geometry.ids, np.int32),
        "has_cache": env._stage_cache()[1] >= 0,
        "cut": np.int32(cut),
        # No play has more decisions than its ticks.
        "sums": discounted_steps(gamma, max(cut, batch.limit_ticks) + 1),
    }
    many = config.learners > 1 and config.opponents_count > 1
    rule = Learning(rewards, gamma, gae_lambda, many, config.contract, config.combat, None if either else team)
    return Keep(tuple(entries)), Finish(rule, inputs)


__all__ = [
    "Batch",
    "Finish",
    "Learning",
    "Rewards",
    "Rollout",
    "advantages",
    "bot_rewards",
    "damage_by_ratio",
    "death_time_charge",
    "discounted_steps",
    "goal_done",
    "goals_of",
    "learning",
    "score_of",
    "sides_of",
    "task_done",
    "time_weight",
]
