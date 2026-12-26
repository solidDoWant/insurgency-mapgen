"""The level-2 stages in the curriculum trainer (`mapgen.sim.curriculum_trainer`): the learned attack commander.

The first stage starts from the initialized policy. Every stage trains with PPO against the scripted defenders over
the frozen level-1 skills (the scripted skills of the environment until a trained checkpoint of level 1 is plugged in
there), each stage starting from the best checkpoint of the one before it.

One model plays both sides: the side is an input, and the episodes alternate sides. The reward is the
environment's: outcomes only (objectives, the round, lives). The team-spirit ramp blends it for each bot:
tau times the team's reward plus (1 - tau) times the credit of the bot's group (the lives its members took and
lost and the objectives they took; `Level2Env.spirit_credit`). tau is 0.2 at the start of the first stage,
1.0 at the end of the second and 1.0 after that.

The opponent of each episode is drawn from a mix by the seed: `SELF_SHARE` the current model on the other
side, `HALL_SHARE` a past checkpoint of the hall of fame (one joins every `HALL_EVERY` updates), and the rest
the fixed benchmark (the scripted commander of the other side). `MID_SHARE` of the episodes start mid-round
from the scripted rounds of the training maps.

In the last stage the commander also picks the class and the kit of each of its bots (`mapgen.sim.level2kits`). Its kit
head has weights in every stage, untrained until then. That stage trains the whole network, the head with its own
decisions, values and advantages, from the same reward. The scripted opponents and the stock bots keep drawn kits.

The exam of a stage with an objective is `mapgen.sim.level2exam` on the hold-out maps, written to
`exams/level2_exam.json` of the run folder. The first stage has no objective: its exam measure is the lives
ratio (enemy lives taken per own life lost), also through `level2exam`. The
hold-out maps are never loaded for training: a map named in both lists is an error.

`metrics.jsonl` of the run folder gets one line per PPO update. A checkpoint holds the network weights only.
Every draw is a function of the seed and the step, so a run gives the same checkpoints each time.
"""

from __future__ import annotations

import functools
import gc
import json
import math
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from mapgen.sim import breakage, fingerprint, foliage, hostparts, level2exam, level2kits, level2pin, sprinklers, startup
from mapgen.sim.constants import TICK
from mapgen.sim.countedareas import lost_starts
from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.inferbench import LEVEL_RATES, TICK_RATE
from mapgen.sim.jaxbatch import forget_stacked_inputs
from mapgen.sim.jaxscripted import AttackTables, DefendTables, defend_tables
from mapgen.sim.kit_items import Shop
from mapgen.sim.kit_table import KIT_ROWS
from mapgen.sim.level2commanders import SECOND_TICKS, Either, PlayLog, Whole, prepare_whole
from mapgen.sim.level2env import (
    GOAL_HOLD,
    GOAL_NONE,
    GOAL_TAKE,
    KIT_STAGE,
    LEVEL2_STAGES,
    MAX_GROUPS,
    SIDES,
    UTILITY_NONE,
    CommanderObs,
    Level2Config,
    Level2Env,
    Orders,
    RewardWeights,
    Side,
    join_level2_maps,
    scripted_commander,
    start_time,
)
from mapgen.sim.level2memory import MEMBER_SCORES, score_reward
from mapgen.sim.level2pin import LowerLevels, environment_of
from mapgen.sim.level2policy import (
    CONTEXT,
    ENEMY_TOKEN,
    SOUND_TOKEN,
    Inputs,
    Masks,
    Net,
    bc_loss,
    decode_orders,
    features,
    greedy,
    head_share_counts,
    log_prob,
    masks_of,
    open_masks,
    ppo_loss,
    sample,
    token_width,
)
from mapgen.sim.level2policy import entropy as policy_entropy
from mapgen.sim.map import MOVEMENT_CLASSES, SimMap
from mapgen.sim.mapshare import MapGroup
from mapgen.sim.reach import stages_without_route
from mapgen.sim.rl_league import PFSPMode, pfsp_sample, pfsp_weights
from mapgen.sim.rl_norm import (
    PopArtState,
    RunningStats,
    init_popart,
    init_running_stats,
    normalize_obs,
    popart_denormalize,
    popart_normalize,
    popart_update,
    update_running_stats,
)
from mapgen.sim.rl_ppo import PPOBatch, PPOHyperParams, cast_bf16, cast_fp32, ppo_minibatch_update
from mapgen.sim.routes import DEFAULT_PARAMS, ScriptedParams
from mapgen.sim.sidebyside import Playing, play_wholes_side_by_side
from mapgen.sim.sight import require_walls
from mapgen.sim.sightings import KNOWN_ENEMY_SLOTS
from mapgen.sim.soundreport import SOUND_SLOTS
from mapgen.sim.trainer import TrainConfig, TrainerError

DISCOUNT_PER_SECOND: Final = 0.995
SPIRIT_START: Final = 0.2
TIMING_REPEATS: Final = 20
SELF_SHARE: Final = 0.5
HALL_SHARE: Final = 0.2
HALL_EVERY: Final = 50
MID_SHARE: Final = 0.5
STOCK_SHARE: Final = 0.5  # of the attackers' benchmark opponents
_FIELDS: Final = ("position", "command", "policy_value", "policy_top_actions", "policy_entropy", "objective_state")

_RATIO: Final = StageMetric("lives_ratio", "Lives ratio (taken per lost)", "higher")
_SUCCESS: Final = StageMetric("objective_success", "Objectives taken", "higher")
_WIN: Final = StageMetric("win_rate", "Round win rate", "higher")
_BAR: Final = f"{level2exam.ATTACK_FACTOR:g} times the scripted commander's"
_LEAD: Final = StageMetric(level2exam.ATTACK_LEAD, f"Attack, above {_BAR}", "higher")
_STOCK_LEAD: Final = StageMetric(level2exam.STOCK_LEAD, f"Attack on the stock bots, above {_BAR}", "higher")
_DEFEND_LEAD: Final = StageMetric(
    level2exam.DEFEND_LEAD,
    f"Defence, objectives lost under {level2exam.DEFEND_FACTOR:g} times the scripted defenders'",
    "higher",
)
_HELD: Final = StageMetric(level2exam.RULES_HELD, "Share of the exam's rules that hold", "higher")


def _declare(index: int, name: str, starts_from: str | None) -> StageDeclaration:
    """A stage passes when its exams hold every rule (`level2exam.pass_rules` and the defend exam's), the learning rule
    of the design among them: the leads say how far the measures are past its bars. A tie with the scripted commander
    is no pass."""
    objective = LEVEL2_STAGES[index].features.objectives != "none"
    leads = (_LEAD, _STOCK_LEAD, *((_DEFEND_LEAD,) if objective else ()))
    metrics = (*((_SUCCESS, _WIN) if objective else (_RATIO,)), *leads, _HELD)
    rules = (*(ExamRule(m.key, "value", 0.0) for m in leads), ExamRule(_HELD.key, "value", 1.0))
    return StageDeclaration(LEVEL2_STAGES[index], 2, metrics, rules, _FIELDS, starts_from=starts_from)


LEVEL2: Final[tuple[StageDeclaration, ...]] = tuple(
    _declare(i, s.name, None if i == 0 else LEVEL2_STAGES[i - 1].name) for i, s in enumerate(LEVEL2_STAGES)
)


@dataclass
class _State:
    params: Any
    opt_state: Any
    step: int
    hall: tuple[Any, ...] = ()
    # PFSP win/game tracking for hall-of-fame opponents (same length as `hall`).
    hall_wins: tuple[float, ...] = ()
    hall_games: tuple[float, ...] = ()
    obs_stats: RunningStats | None = None
    popart_state: PopArtState | None = None


@jax.jit
def _defend_orders(tables: DefendTables, obs: CommanderObs, rotate_seconds: Any, round_ids: Any = None) -> Orders:
    """The orders of `scripted_defend_commander`: one compiled program for every map. `round_ids` (R) number the rounds
    of `obs`; None: they are all the rounds, in order."""
    rounds, players = obs.alive.shape

    def full(value: float, dtype: Any) -> Any:
        return jnp.full((rounds, players), value, dtype)

    # The picks are a function of the round, the bot and its turn. The knobs and settings are drawn per episode, so
    # their bits make each episode's picks its own.
    episode = jnp.concatenate([obs.knobs, obs.settings], axis=-1).astype(jnp.float32).view(jnp.int32).sum(axis=-1)

    def places(round_: Any, bits: Any, time: Any, stage: Any) -> Any:
        key = jax.random.fold_in(jax.random.fold_in(jax.random.key(0), round_), bits)
        phase = jax.random.uniform(key, (players,))
        turn = jnp.floor(time / rotate_seconds + phase).astype(jnp.int32)
        keys = jax.vmap(lambda b, t: jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(key, stage), b), t))(
            jnp.arange(players), turn
        )
        count = tables.counts[stage]
        index = jnp.floor(jax.vmap(jax.random.uniform)(keys) * count).astype(jnp.int32)
        return jnp.where(count > 0, tables.holds[stage, jnp.clip(index, 0, jnp.maximum(count, 1) - 1)], -1)

    numbers = jnp.arange(rounds) if round_ids is None else round_ids
    held = jax.vmap(places)(numbers, episode, obs.time, obs.stage)
    objective = jnp.broadcast_to(tables.objective[obs.stage][:, None], (rounds, players))
    # Hold a place with urgency 0.5; in a counterattack, take the objective with urgency 1. No watch.
    counter = jnp.broadcast_to(obs.counterattack[:, None], (rounds, players)) & (objective >= 0)
    area = jnp.where(counter, objective, held)
    return Orders(
        full(0, jnp.int32),
        area.astype(jnp.int32),
        full(-1, jnp.int32),
        full(0.0, jnp.float32),
        full(-1, jnp.int32),
        full(UTILITY_NONE, jnp.int32),
        full(-1, jnp.int32),
        jnp.where(area >= 0, jnp.where(counter, GOAL_TAKE, GOAL_HOLD), GOAL_NONE).astype(jnp.int32),
        jnp.where(counter, 1.0, 0.5).astype(jnp.float32),
        full(-1, jnp.int32),
        full(-1, jnp.int32),
    )


def scripted_defend_commander(sim: SimMap, params: ScriptedParams = DEFAULT_PARAMS) -> Any:
    """The scripted defenders' commander, by the rule of the scripted defenders the exam plays
    (`jaxscripted.defend_commander`): each bot holds a place within `hold_radius` of the objective and takes another
    every `rotate_seconds`, each bot at its own time; in a counterattack all take the objective."""
    return ScriptedDefend(jax.tree.map(jnp.asarray, defend_tables(sim, params)), params.rotate_seconds)


@dataclass(frozen=True)
class _DecideDefend:
    """`_defend_orders` as the part of a program (`mapgen.sim.level2commanders`)."""

    rotate_seconds: float

    def __call__(
        self, tables: DefendTables, obs: CommanderObs, rounds: Any, call: Any
    ) -> tuple[Orders, dict[str, Any]]:
        orders: Orders = _defend_orders(tables, obs, self.rotate_seconds, rounds)
        return orders, {}


@dataclass(frozen=True, eq=False)
class ScriptedDefend:
    """`scripted_defend_commander`'s policy: a compiled commander."""

    tables: DefendTables
    rotate_seconds: float

    def __call__(self, obs: CommanderObs) -> Orders:
        orders: Orders = _defend_orders(self.tables, obs, self.rotate_seconds)
        return orders

    def compiled(self) -> tuple[_DecideDefend, DefendTables]:
        return _DecideDefend(self.rotate_seconds), self.tables


def scripted_of(side: Side, sim: SimMap, tables: AttackTables) -> Any:
    """The scripted commander of `side`: the benchmark and the opponent of some training rounds. `sim` is the map the
    environment plays (`Level2Env.sim_map`)."""
    if side == "attack":
        return scripted_commander(sim, tables=tables)
    return scripted_defend_commander(sim)


def _load(maps: tuple[str, ...], exported: Path | None = None, *, jumping: bool = False) -> dict[str, SimMap]:
    """The maps of a run by name: from the compiled map files `maps`, or with `exported`, a folder that
    `mapgen sim export-regions` wrote, from its maps of these names. With `jumping` their jump links are open."""
    from mapgen.sim.jumplinks import with_jump_links  # noqa: PLC0415 - heavy import, only a level-2 run needs it
    from mapgen.sim.level0tables import map_world  # noqa: PLC0415 - heavy import, only a level-2 run needs it
    from mapgen.sim.map import models_folder, sim_cache_dir  # noqa: PLC0415
    from mapgen.sim.regions import load_exported_maps, with_checked_links  # noqa: PLC0415
    from mapgen.sim.screen import load_sim_map  # noqa: PLC0415

    if exported is None:
        # Props and player clip block the hull.
        built = {Path(p).stem: load_sim_map(Path(p)) for p in maps}
        read = {name: (sim, sim.collision_mesh(player_clip=True)) for name, sim in built.items()}
        linked = with_checked_links(read, sim_cache_dir())
        read = {name: (linked[name], mesh) for name, (_, mesh) in read.items()}
        facts = {Path(p).stem: breakage.facts_of_bsp(Path(p)) for p in maps}
        read = {name: (sim, breakage.with_facts(sim, mesh, facts[name])) for name, (sim, mesh) in read.items()}
        bsps = {Path(p).stem: Path(p) for p in maps}
        for name, (_, mesh) in read.items():
            foliage.attach_compiled({name: mesh}, bsps, models_folder(bsps[name]))
    else:
        read = load_exported_maps(exported, maps)
        read = {
            name: (sim, breakage.with_exported_facts(sim, mesh, exported, name)) for name, (sim, mesh) in read.items()
        }
        foliage.attach_exported({name: mesh for name, (_, mesh) in read.items()}, exported)
        sprinklers.learn(exported, list(read))
    worlds: dict[str, SimMap] = {}
    for name, (sim, mesh) in read.items():
        if jumping:
            sim = with_jump_links(sim, mesh, exported or sim_cache_dir())  # noqa: PLW2901
        with startup.step("hull_field", name):
            worlds[name] = map_world(sim, mesh)
    return worlds


def refuse_routeless_stages(maps: Mapping[str, SimMap], accepted: Mapping[str, Collection[int]]) -> None:
    """Refuse maps with a stage whose objective no attacker can walk to, unless `accepted` names the stage: nobody
    can take that objective, so every round that gets there stalls and the exam's full score is out of reach."""
    cut = {
        name: missing
        for name, sim in sorted(maps.items())
        if (missing := [k for k in stages_without_route(sim) if k not in accepted.get(name, ())])
    }
    if cut:
        listed = "; ".join(f"{name} stage {', '.join(map(str, stages))}" for name, stages in cut.items())
        raise TrainerError(
            f"no route from the attackers' spawn to the objective (stages count from 0): {listed}. Fix the map, or "
            f"name the stages this run accepts in level2_routeless_stages, for example {cut}"
        )


def refuse_circles(maps: Mapping[str, SimMap]) -> None:
    """Refuse maps where a bot that follows the walk table from a spawn area of the attackers walks in a circle and
    never gets to the objective (`mapgen.sim.countedareas`): its round stalls without a word."""
    found = [
        f"{name} stage {lost.stage} ({movement}): {len(lost.circles)} of {lost.starts} spawn areas, such as "
        + ", ".join(map(str, lost.circles[:3]))
        for name, sim in sorted(maps.items())
        for movement in MOVEMENT_CLASSES
        for lost in lost_starts(sim, movement)
        if lost.circles
    ]
    if found:
        raise TrainerError(f"the walk to the objective goes in a circle: {'; '.join(found)}. The walk tables are wrong")


def _stock_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The training and the hold-out maps of the calibration's split of the stock maps."""
    from mapgen.sim.calibrate import LEFT_OUT_MAPS  # noqa: PLC0415
    from mapgen.sim.regions import CALIBRATION_HELD_OUT_MAPS, STOCK_MAPS  # noqa: PLC0415

    names = [n for n in sorted(STOCK_MAPS) if n not in LEFT_OUT_MAPS]
    held = CALIBRATION_HELD_OUT_MAPS
    return tuple(n for n in names if n not in held), tuple(n for n in names if n in held)


def _stock_paths(corpus: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The map files of `_stock_names` in the corpus folder."""
    train, held = _stock_names()
    return tuple(str(corpus / n / f"{n}.bsp") for n in train), tuple(str(corpus / n / f"{n}.bsp") for n in held)


def _decide(  # noqa: PLR0917
    net: Net, params: Any, tables: AttackTables, limit: float, obs: CommanderObs, key: Any, explore: bool
) -> tuple[Orders, Any, Any, Any, Inputs, Masks]:
    inputs = features(obs, limit)
    masks = masks_of(tables, obs)
    logits, value = net.apply(params, inputs, obs.alive, masks)
    actions = sample(key, logits) if explore else greedy(logits)
    return (
        decode_orders(actions, tables, obs),
        actions,
        log_prob(logits, actions),
        value,
        inputs,
        masks,
    )


_decide_jit = jax.jit(_decide, static_argnames=("net", "limit", "explore"))


def kit_net_of(net: Net) -> level2kits.KitNet:
    """The kit head beside a commander's network."""
    return level2kits.KitNet(width=net.width)


@dataclass(frozen=True)
class _DecideNet:
    """A network commander as the part of a program (`mapgen.sim.level2commanders`), over (parameters, map tables, the
    key of its draws, whether it draws: else it is greedy). `rounds_drawn` is the number of rounds of the environment:
    the draws of one round are its row of what `sample` draws for all of them. 0: it never draws, like in an exam."""

    net: Net
    limit: float
    rounds_drawn: int

    def __call__(
        self, inputs: tuple[Any, ...], obs: CommanderObs, rounds: Any, call: Any
    ) -> tuple[Orders, dict[str, Any]]:
        params, tables, base, draws = inputs
        x = features(obs, self.limit)
        masks = masks_of(tables, obs)
        logits, value = self.net.apply(params, x, obs.alive, masks)
        key = jax.random.fold_in(jax.random.wrap_key_data(base), call)
        keys = jax.random.split(key, len(logits))
        actions = greedy(logits)
        if self.rounds_drawn:
            drawn = []
            for k, head in zip(keys, logits, strict=True):
                noise = jax.random.gumbel(k, (self.rounds_drawn, *head.shape[1:]), head.dtype)
                drawn.append(jnp.argmax(noise[rounds] + head, axis=-1))
            # Greedy and drawn are one program.
            actions = jnp.where(draws, jnp.stack(drawn, axis=-1), actions)
        orders = decode_orders(actions, tables, obs)
        row = {
            **x._asdict(),
            "alive": obs.alive,
            **{f"mask_{name}": value_ for name, value_ in masks._asdict().items()},
            "actions": actions,
            "logp": log_prob(logits, actions),
            "value": value,
        }
        return orders, row


@dataclass(frozen=True, eq=False)
class NetCommander:
    """The commander of a network on a map, a compiled commander: greedy, or with the draws of `key`."""

    net: Net
    params: Any
    tables: AttackTables
    limit: float
    rounds: int = 0
    key: Any = None

    def __call__(self, obs: CommanderObs) -> Orders:
        orders: Orders = _decide_jit(self.net, self.params, self.tables, self.limit, obs, jax.random.key(0), False)[0]
        return orders

    def compiled(self) -> tuple[_DecideNet, tuple[Any, ...]]:
        # A typed key is no input of a step: its bits are.
        key = jax.random.key_data(jax.random.key(0) if self.key is None else self.key)
        return _DecideNet(self.net, self.limit, self.rounds), (self.params, self.tables, key, self.key is not None)


def commander_of(net: Net, params: Any, tables: AttackTables, limit: float, shop: Shop | None = None) -> Any:
    """The greedy commander of a network on a map, as a `CommanderPolicy`. With the `shop` of the environment it also
    chooses kits."""

    policy = NetCommander(net, params, tables, limit)
    if shop is None:
        return policy
    return level2kits.KitCommander(policy, level2kits.policy_of(kit_net_of(net), params, shop, limit))


@dataclass(frozen=True)
class _ExamCommanders:
    """Builds a commander for a map by `kind`, for the exam's worker processes: a module-level object, so that it
    pickles (a closure over the trained parameters does not). `net` and `params` are used by `learned` only."""

    kind: Literal["learned", "scripted_defend", "scripted_attack"]
    env: Level2Config
    net: Any = None
    params: Any = None
    limit: float = 0.0

    def __call__(self, sim: SimMap) -> Any:
        # Only the map's tables are read, which no lower level changes.
        env = Level2Env(sim, replace(self.env, lower=None), 0)
        tables = env.tables
        if self.kind == "learned":
            return commander_of(self.net, self.params, tables, self.limit, env.shop)
        if self.kind == "scripted_defend":
            return scripted_of("defend", env.sim_map, tables)
        return scripted_commander(sim, tables=tables)


# The random stream of the kit head beside those of the commander's calls, which count from 0.
_KIT_STREAM: Final = 2**31 - 1


def lower_levels(config: TrainConfig) -> LowerLevels | None:
    """The learned lower levels that the `level2:` mapping of a run names; None when both are scripted."""
    lower = level2pin.parse_lower_levels(config.level2)
    return None if lower == LowerLevels() else lower


# The sets of drawn kits that the training rollouts over learned lower levels share, about 1,000 kits each
# (`Level2Config.kit_sets`).
KIT_SETS: Final = 16
# The most kit decisions, as a share, that may find no training row (`level2kits.POOL_ROWS`).
KIT_DROPPED_MOST: Final = 0.001
PROGRESS_SECONDS = 30.0


def _clone_distinct_buffers[T](tree: T) -> T:
    """Copy every JAX array leaf so donated parameter and optimizer leaves never alias."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _pfsp_win_rates(hall_wins: tuple[float, ...], hall_games: tuple[float, ...], count: int) -> jax.Array:
    """Compute per-opponent learner win rates in `[0, 1]` with Laplace prior `0.5` for unplayed members."""
    wins = jnp.asarray(hall_wins[:count] + (0.0,) * max(0, count - len(hall_wins)), dtype=jnp.float32)
    games = jnp.asarray(hall_games[:count] + (0.0,) * max(0, count - len(hall_games)), dtype=jnp.float32)
    # Learner win rate against each hall opponent (neutral 0.5 prior when games == 0).
    return jnp.where(games > 0.0, wins / jnp.maximum(games, 1.0), 0.5)


# The arrays of a rollout with an axis of bots, the second one.
_PER_BOT: Final = (
    "tokens",
    "alive",
    "actions",
    "logp",
    "value",
    "advantage",
    "target",
    "mask_here",
    "mask_here_features",
)


@jax.jit
def _joined(rows: list[dict[str, Any]]) -> dict[str, Any]:
    most = max(f["alive"].shape[1] for f in rows)

    def filled(name: str, values: Any) -> Any:
        if name not in _PER_BOT:
            return values
        return jnp.pad(values, [(0, 0), (0, most - values.shape[1]), *[(0, 0)] * (values.ndim - 2)])

    return {k: jnp.concatenate([filled(k, f[k]) for f in rows]) for k in rows[0]}


def _one_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The rows of several rollouts as one batch, on the device. The two sides have teams of other sizes, so the smaller
    team is filled up with bots that are not alive, which the network and the loss leave out."""
    joined: dict[str, Any] = _joined(rows)
    return joined


@jax.jit
def _normalized(advantage: Any, alive: Any) -> Any:
    """The advantages with the mean and the spread of the bots that played: the slots of absent and dead bots would
    shrink both."""
    played = alive.astype(bool)
    count = jnp.maximum(played.sum(), 1)
    mean = jnp.where(played, advantage, 0.0).sum() / count
    std = jnp.sqrt(jnp.where(played, (advantage - mean) ** 2, 0.0).sum() / count)
    return (advantage - mean) / (std + 1e-6)


@functools.partial(jax.jit, static_argnames=("players", "defends", "weights"))
def _credit(
    brought: dict[str, Any],
    groups: Any,
    spirit: Any,
    *,
    players: tuple[int, ...],
    defends: bool,
    weights: RewardWeights,
) -> Any:
    """What each bot of `players` is credited with for each second of a play (R x S x P, `Level2Env.spirit_credit`)."""
    attack = score_reward({f"score.{name}": value for name, value in brought.items()}, weights)
    team = -attack if defends else attack
    mine = np.asarray(players)
    kills, lost, took = (brought[name][:, :, mine] for name in MEMBER_SCORES)
    group = jnp.clip(groups, 0, MAX_GROUPS - 1)
    member = jax.nn.one_hot(group, MAX_GROUPS) > 0
    own = weights.life * jnp.where(member, (kills - lost)[..., None], 0).sum(axis=2) + weights.objective * jnp.where(
        member, took[..., None], 0
    ).max(axis=2)
    return spirit * team[..., None] + (1.0 - spirit) * jnp.take_along_axis(own, group, axis=2)


@functools.partial(jax.jit, static_argnames=("players", "defends", "weights", "every", "objectives"))
def _learned_rows(  # noqa: PLR0917 - what a play left on the device
    brought: dict[str, Any],
    groups: Any,
    kept: Any,
    value: Any,
    clock: tuple[Any, Any],
    stages_done: Any,
    numbers: tuple[Any, Any],
    *,
    players: tuple[int, ...],
    defends: bool,
    weights: RewardWeights,
    every: int,
    objectives: int,
) -> tuple[Any, Any, dict[str, Any]]:
    """The advantages and value targets of a play from what it left on the device, by second (R x S x P; only the
    seconds that `kept` marks are decisions), and its outcomes. A decision is credited with the seconds up to the next
    one (`Level2Env.spirit_credit`), and discounted by the time between the two."""
    first, end = clock
    spirit, lam = numbers
    credit = _credit(brought, groups, spirit, players=players, defends=defends, weights=weights)
    starts = first + jnp.arange(kept.shape[1]) * every

    def back(carry: tuple[Any, ...], at: tuple[Any, ...]) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        summed, adv, after, later, decided = carry
        brought_now, values, decision, tick = at
        summed = summed + brought_now
        # From this second's start to the next decision's, or for the last one to the end of the play, at least 1 s.
        since = jnp.where(decided, (later - tick) * TICK, jnp.maximum((end - tick) * TICK, 1.0))
        g = DISCOUNT_PER_SECOND ** since[:, None]
        new = summed + g * after - values + g * lam * adv
        now = decision[:, None]
        carry = (
            jnp.where(now, 0.0, summed),
            jnp.where(now, new, adv),
            jnp.where(now, values, after),
            jnp.where(decision, tick, later),
            decided | decision,
        )
        return carry, (jnp.where(now, new, 0.0), jnp.where(now, new + values, 0.0), jnp.where(now, summed, 0.0))

    zero = jnp.zeros(credit[:, 0].shape)
    rounds = zero.shape[0]
    start = (zero, zero, zero, jnp.zeros(rounds, jnp.int32), jnp.zeros(rounds, bool))
    each = (
        credit.swapaxes(0, 1),
        value.swapaxes(0, 1),
        kept.swapaxes(0, 1),
        jnp.broadcast_to(starts[:, None], (kept.shape[1], rounds)),
    )
    _, (adv, target, reward) = jax.lax.scan(back, start, each, reverse=True)
    done = stages_done.astype(jnp.float32)
    outcomes = {
        "return": reward.sum(axis=0).mean(),
        "objectives": done.mean(),
        "win_rate": (done >= max(objectives, 1)).mean() if objectives else jnp.float32(0.0),
    }
    return adv.swapaxes(0, 1), target.swapaxes(0, 1), outcomes


@functools.partial(jax.jit, static_argnames=("width",))
def _training_rows(rows: dict[str, Any], kept: Any, width: int) -> dict[str, Any]:
    """The rows (R x S x P x ...) of every second of a play as one batch of S x R decisions of `width` bots. A second
    that was no decision (not in `kept`, S) has nobody alive in it, so the network and the loss leave it out as they do
    the dead. The number of decisions changes from play to play; as a shape it would make every update compile again."""

    def one(name: str, value: Any) -> Any:
        value = value.swapaxes(0, 1)
        # What was never written allows no choice, and its log-probabilities would not be finite: there it allows all.
        blank = jnp.asarray(name.startswith("mask_"), value.dtype)
        value = jnp.where(kept.reshape(-1, *[1] * (value.ndim - 1)), value, blank)
        value = value.reshape(value.shape[0] * value.shape[1], *value.shape[2:])
        if name not in _PER_BOT:
            return value
        return jnp.pad(value, [(0, 0), (0, width - value.shape[1]), *[(0, 0)] * (value.ndim - 2)])

    return {name: one(name, value) for name, value in rows.items()}


def _once_per_play(whole: Whole, log: PlayLog, outcomes: dict[str, Any]) -> tuple[np.ndarray[Any, Any], Any]:
    """What a rollout tells the host, after its play: which seconds were decisions, and the outcomes."""
    whole.read_back()
    kept, found = jax.device_get((log.kept[0], outcomes))
    return np.flatnonzero(kept), {name: float(value) for name, value in found.items()}


def _play_whole_rollout(
    env: Level2Env, learner: Either, opponent: Either | None, spirit: float, lam: float
) -> Playing[tuple[dict[str, Any] | None, dict[str, float]]]:
    """A rollout in one call: the training rows of the learner's decisions, on the device, and the outcomes."""
    numbers = (jnp.float32(spirit), jnp.float32(lam))
    whole = prepare_whole(env, learner, opponent, record=True)
    log: PlayLog = yield whole
    side = env.config.learner
    team = env._sides[side].team
    adv, target, outcomes = _learned_rows(
        log.brought,
        log.groups[team],
        log.kept,
        log.rows["value"],
        (log.first, log.end),
        log.stages_done,
        numbers,
        players=tuple(int(p) for p in env._players(side)),
        defends=side == "defend",
        weights=env.config.reward,
        every=log.every,
        objectives=env._objectives,
    )
    decisions, found = _once_per_play(whole, log, outcomes)
    found["decisions"] = float(len(decisions))
    rows = _training_rows(
        {**log.rows, "advantage": adv, "target": target}, log.kept[0], max(env.config.attackers, env.config.defenders)
    )
    if log.kits:
        credit = _credit(
            log.brought,
            log.groups[team],
            numbers[0],
            players=tuple(int(p) for p in env._players(side)),
            defends=side == "defend",
            weights=env.config.reward,
        )
        rows["kits"] = level2kits.pool_rows(log.kits, credit.swapaxes(0, 1), DISCOUNT_PER_SECOND, numbers[1])
    return rows, found


def _spirit(stage: int, fraction: float) -> float:
    """The weight of the team's reward: 0.2 to 1.0 over the first two stages, then 1.0."""
    if stage >= 2:
        return 1.0
    return float(SPIRIT_START + (1.0 - SPIRIT_START) * (stage + min(max(fraction, 0.0), 1.0)) / 2.0)


class LoadedMaps:
    """The maps of a run, each list of names loaded once, for all of its stages. The compiled programs belong to the
    objects of a map (`Level0Hook.trace_key`), so a stage that loaded its own copy would compile every one again."""

    def __init__(self) -> None:
        self._loaded: dict[Any, dict[str, SimMap]] = {}

    def get(self, maps: tuple[str, ...], exported: Path | None, *, jumping: bool) -> dict[str, SimMap]:
        key = (tuple(maps), exported, jumping)
        if key not in self._loaded:
            self._loaded[key] = _load(maps, exported, jumping=jumping)
        return self._loaded[key]


class _EpochsSpec:
    """Immutable static specification for the module-level level-2 PPO epochs `jax.jit` function."""

    __slots__ = (
        "clip_epsilon",
        "entropy_coef",
        "key",
        "kit_net",
        "net",
        "num_minibatches",
        "optimizer",
        "ppo_epochs",
        "target_kl",
        "use_bf16",
        "use_k3_kl",
        "value_clip",
        "value_coef",
    )

    def __init__(  # noqa: PLR0917 - explicit positional fields
        self,
        net: Net,
        kit_net: level2kits.KitNet,
        optimizer: optax.GradientTransformation,
        clip_epsilon: float,
        value_coef: float,
        entropy_coef: float,
        value_clip: float | None,
        target_kl: float | None,
        ppo_epochs: int,
        num_minibatches: int = 1,
        use_bf16: bool = False,
        use_k3_kl: bool = False,
    ) -> None:
        self.net = net
        self.kit_net = kit_net
        self.optimizer = optimizer
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.value_clip = value_clip
        self.target_kl = target_kl
        self.ppo_epochs = ppo_epochs
        self.num_minibatches = max(1, num_minibatches)
        self.use_bf16 = use_bf16
        self.use_k3_kl = use_k3_kl
        self.key = (
            net,
            kit_net,
            optimizer,
            clip_epsilon,
            value_coef,
            entropy_coef,
            value_clip,
            target_kl,
            ppo_epochs,
            self.num_minibatches,
            self.use_bf16,
            self.use_k3_kl,
        )

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _EpochsSpec) and self.key == other.key


class _BoundJit:
    """Binds a static spec to a module-level `jax.jit` function while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


def _level2_update(
    spec: _EpochsSpec, params: Any, opt_state: Any, batch: Any, shop_items: Any = None
) -> tuple[Any, Any, Any]:
    kits = batch.get("kits")

    def objective(p: Any) -> Any:
        loss, stats = ppo_loss(
            spec.net,
            p,
            {k: v for k, v in batch.items() if k != "kits"},
            clip=spec.clip_epsilon,
            value_coef=spec.value_coef,
            entropy_coef=spec.entropy_coef,
            value_clip=spec.value_clip,
            use_bf16=spec.use_bf16,
            use_k3_kl=spec.use_k3_kl,
        )
        if kits is None:
            return loss, stats
        more, kit_stats = level2kits.loss(
            spec.kit_net,
            level2kits.weights(cast_bf16(p) if spec.use_bf16 else p),
            shop_items,
            kits,
            clip=spec.clip_epsilon,
            value_coef=spec.value_coef,
            entropy_coef=spec.entropy_coef,
        )
        return loss + more, {**stats, **kit_stats}

    (_, stats), grads = jax.value_and_grad(objective, has_aux=True)(params)
    grads_fp32 = cast_fp32(grads)
    updates, new_state = spec.optimizer.update(grads_fp32, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    # The KL of the parameters this epoch starts from: past the target, the epoch is skipped.
    kl_key = "approx_kl_k3" if spec.use_k3_kl else "approx_kl"
    kl = jnp.maximum(stats[kl_key], stats.get("kit_approx_kl", -jnp.inf))
    stopped = jnp.asarray(False) if spec.target_kl is None else kl > spec.target_kl
    new_params = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_params, params)
    new_state = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_state, opt_state)
    stats = {**stats, "grad_norm": optax.global_norm(grads_fp32), "updated": 1.0 - stopped.astype(jnp.float32)}
    return new_params, new_state, stats


def _epochs_impl(spec: _EpochsSpec, params: Any, opt_state: Any, batch: Any, shop_items: Any = None) -> tuple[Any, ...]:
    """The update's epochs, until one is skipped (`_level2_update`): the parameters, the optimizer's state, the last
    epoch's numbers and how many updated."""
    shapes = jax.eval_shape(_level2_update, spec, params, opt_state, batch, shop_items)[2]
    none = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)

    def more(c: tuple[Any, ...]) -> Any:
        return (c[0] < spec.ppo_epochs) & c[1]

    def epoch(c: tuple[Any, ...]) -> tuple[Any, ...]:
        i, _, epochs, p, opt_s, _ = c
        p, opt_s, stats = _level2_update(spec, p, opt_s, batch, shop_items)
        went = stats["updated"] > 0
        return i + 1, went, epochs + went, p, opt_s, stats

    start = (jnp.int32(0), jnp.bool_(True), jnp.int32(0), params, opt_state, none)
    _, _, epochs, params, opt_state, stats = jax.lax.while_loop(more, epoch, start)
    return params, opt_state, stats, epochs


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_epochs(spec: _EpochsSpec, params: Any, opt_state: Any, batch: Any, shop_items: Any = None) -> tuple[Any, ...]:
    return _epochs_impl(spec, params, opt_state, batch, shop_items)


@functools.partial(jax.jit, static_argnums=(0,), donate_argnums=(1, 2))
def _jit_epochs_donated(
    spec: _EpochsSpec, params: Any, opt_state: Any, batch: Any, shop_items: Any = None
) -> tuple[Any, ...]:
    return _epochs_impl(spec, params, opt_state, batch, shop_items)


def _level2_eval_fn(net: Net, params: Any, obs: Any, actions: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate flattened `(N, P, ...)` level-2 decisions for `rl_ppo.ppo_minibatch_update`."""
    tokens, context, enemies, sounds, alive, masks = obs
    logits, value = cast(
        tuple[Any, jax.Array],
        net.apply(params, Inputs(tokens, context, enemies, sounds), alive, masks),
    )
    lp = log_prob(tuple(h.astype(jnp.float32) for h in logits), actions)
    ent = policy_entropy(tuple(h.astype(jnp.float32) for h in logits))
    w = alive.astype(jnp.float32)
    denom = jnp.maximum(w.sum(axis=-1), 1.0)
    return (
        (lp * w).sum(axis=-1) / denom,
        (value.astype(jnp.float32) * w).sum(axis=-1) / denom,
        (ent * w).sum(axis=-1) / denom,
    )


def _level2_minibatch_impl(
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    *,
    net: Net,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    return ppo_minibatch_update(
        key,
        params,
        opt_state,
        optimizer,
        batch,
        eval_fn=lambda p, o, a: _level2_eval_fn(net, p, o, a),
        hp=hp,
        normalize_advantages=False,
    )


@functools.partial(jax.jit, static_argnames=("net", "optimizer", "hp"))
def _jit_level2_minibatch_ppo(  # noqa: PLR0917
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    net: Net,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    return _level2_minibatch_impl(key, params, opt_state, batch, net=net, optimizer=optimizer, hp=hp)


@functools.partial(jax.jit, static_argnames=("net", "optimizer", "hp"), donate_argnums=(1, 2))
def _jit_level2_minibatch_ppo_donated(  # noqa: PLR0917
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: PPOBatch,
    net: Net,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    return _level2_minibatch_impl(key, params, opt_state, batch, net=net, optimizer=optimizer, hp=hp)


def _batch_to_ppo_batch(batch: dict[str, Any], divisor: int) -> PPOBatch:
    """Convert a level-2 decision dict into a `PPOBatch` padded to a multiple of `divisor`."""
    alive = batch["alive"].astype(jnp.bool_)
    w = alive.astype(jnp.float32)
    denom = jnp.maximum(w.sum(axis=-1), 1.0)
    masks = Masks(*(batch[f"mask_{name}"] for name in Masks._fields))
    obs = (batch["tokens"], batch["context"], batch["enemies"], batch["sounds"], alive, masks)
    old_lp = (batch["logp"].astype(jnp.float32) * w).sum(axis=-1) / denom
    old_v = (batch["value"].astype(jnp.float32) * w).sum(axis=-1) / denom
    adv = (batch["advantage"].astype(jnp.float32) * w).sum(axis=-1) / denom
    ret = (batch["target"].astype(jnp.float32) * w).sum(axis=-1) / denom
    valid = alive.any(axis=-1)
    n = int(valid.shape[0])
    rem = n % divisor
    if rem == 0:
        return PPOBatch(obs, batch["actions"], old_lp, old_v, adv, ret, valid)
    extra = divisor - rem

    def _pad(x: Any) -> Any:
        return jnp.concatenate([x, jnp.repeat(x[:1], extra, axis=0)], axis=0)

    return PPOBatch(
        jax.tree.map(_pad, obs),
        _pad(batch["actions"]),
        _pad(old_lp),
        _pad(old_v),
        _pad(adv),
        _pad(ret),
        jnp.concatenate([valid, jnp.zeros((extra,), jnp.bool_)], axis=0),
    )


def level2_minibatch_ppo_update(
    key: jax.Array,
    params: Any,
    opt_state: Any,
    batch: dict[str, Any],
    *,
    net: Net,
    optimizer: optax.GradientTransformation,
    hp: PPOHyperParams,
    donate_buffers: bool = False,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    """Run shuffled-minibatch PPO via `rl_ppo.ppo_minibatch_update` on a level-2 rollout batch."""
    ppo_batch = _batch_to_ppo_batch(batch, hp.num_minibatches)
    if donate_buffers:
        return _jit_level2_minibatch_ppo_donated(
            key, _clone_distinct_buffers(params), _clone_distinct_buffers(opt_state), ppo_batch, net, optimizer, hp
        )
    return _jit_level2_minibatch_ppo(key, params, opt_state, ppo_batch, net, optimizer, hp)


@functools.partial(jax.jit, static_argnames=("net", "optimizer", "use_bf16"))
def _jit_bc_step(  # noqa: PLR0917
    net: Net,
    optimizer: optax.GradientTransformation,
    params: Any,
    opt_state: Any,
    batch: dict[str, Any],
    use_bf16: bool,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    (_, stats), grads = jax.value_and_grad(
        lambda p: bc_loss(net, p, batch, use_bf16=use_bf16),
        has_aux=True,
    )(params)
    grads_fp32 = cast_fp32(grads)
    updates, new_opt_state = optimizer.update(grads_fp32, opt_state, params)
    return optax.apply_updates(params, updates), new_opt_state, {**stats, "grad_norm": optax.global_norm(grads_fp32)}


def bc_warm_start(
    net: Net,
    params: Any,
    batch: dict[str, Any],
    *,
    steps: int = 1,
    learning_rate: float = 3e-4,
    max_grad_norm: float = 0.5,
    use_bf16: bool = False,
) -> tuple[Any, dict[str, float]]:
    """Behavior-cloning warm-start helper for the commander policy."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    optimizer = optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(learning_rate))
    opt_state = optimizer.init(params)
    stats: dict[str, jax.Array] = {}
    for _ in range(steps):
        params, opt_state, stats = _jit_bc_step(net, optimizer, params, opt_state, batch, use_bf16)
    return params, {k: float(v) for k, v in jax.device_get(stats).items()}


@functools.partial(jax.jit, static_argnames=("optimizer", "logits_fn", "task_loss_fn", "kl_coef", "use_bf16"))
def _jit_co_finetune_step(  # noqa: PLR0917
    optimizer: optax.GradientTransformation,
    logits_fn: Callable[[Any, Any], jax.Array],
    task_loss_fn: Callable[[Any, Any], jax.Array],
    lower_params: Any,
    lower_opt_state: Any,
    ref_params: Any,
    obs: Any,
    kl_coef: float,
    use_bf16: bool,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    ref_logits = jax.lax.stop_gradient(logits_fn(cast_bf16(ref_params) if use_bf16 else ref_params, obs)).astype(
        jnp.float32
    )
    ref_logp = jax.nn.log_softmax(ref_logits, axis=-1)

    def _loss(p: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        p_comp = cast_bf16(p) if use_bf16 else p
        cur_logits = logits_fn(p_comp, obs).astype(jnp.float32)
        cur_logp = jax.nn.log_softmax(cur_logits, axis=-1)
        cur_p = jnp.exp(cur_logp)
        kl = jnp.mean(jnp.sum(cur_p * (cur_logp - ref_logp), axis=-1))
        t_loss = task_loss_fn(p_comp, obs).astype(jnp.float32)
        return t_loss + kl_coef * kl, (t_loss, kl)

    (total, (t_loss, kl)), grads = jax.value_and_grad(_loss, has_aux=True)(lower_params)
    grads_fp32 = cast_fp32(grads)
    updates, new_opt_state = optimizer.update(grads_fp32, lower_opt_state, lower_params)
    new_params = optax.apply_updates(lower_params, updates)
    return new_params, new_opt_state, {"loss": total, "task_loss": t_loss, "kl_to_ref": kl}


def co_finetune_lower_level(
    lower_params: Any,
    lower_opt_state: Any,
    ref_params: Any,
    obs: Any,
    *,
    logits_fn: Callable[[Any, Any], jax.Array],
    task_loss_fn: Callable[[Any, Any], jax.Array],
    learning_rate: float = 1e-5,
    kl_coef: float = 0.1,
    max_grad_norm: float = 0.5,
    use_bf16: bool = False,
    optimizer: optax.GradientTransformation | None = None,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    """Periodic low-LR KL-regularized lower-level co-fine-tuning step."""
    opt = optimizer or optax.chain(optax.clip_by_global_norm(max_grad_norm), optax.adam(learning_rate))
    return _jit_co_finetune_step(
        opt, logits_fn, task_loss_fn, lower_params, lower_opt_state, ref_params, obs, kl_coef, use_bf16
    )


class Level2Environment:
    """A `StageEnvironment` for one level-2 stage. The stages of a run share `loaded`."""

    def __init__(self, config: TrainConfig, run_dir: Path, index: int, loaded: LoadedMaps | None = None) -> None:
        self._loaded = loaded or LoadedMaps()
        self._scripted = ScriptedReference()
        self.config, self.run_dir, self.index = config, run_dir, index
        self._exported = None if config.region_files is None else Path(config.region_files)
        train, hold = config.level2_train_maps, config.level2_holdout_maps
        if not (train or hold):
            if config.corpus is not None:
                train, hold = _stock_paths(Path(config.corpus))
            elif self._exported is not None:
                train, hold = _stock_names()
        if not train or not hold:
            raise TrainerError(
                "a level-2 run needs training maps and hold-out maps (level2_train_maps, level2_holdout_maps), or the "
                "stock maps in corpus or region_files"
            )
        if self._exported is not None and (files := [m for m in (*train, *hold) if Path(m).suffix or "/" in m]):
            raise TrainerError(f"with region_files the level-2 maps are names of the export, not files: {files}")
        names = {Path(p).stem for p in train} & {Path(p).stem for p in hold}
        if names:
            raise TrainerError(f"a hold-out map is also a training map: {sorted(names)}")
        self._paths = (train, hold)
        self._maps: tuple[dict[str, SimMap], dict[str, SimMap]] | None = None
        self._joined: MapGroup | None = None
        self.stage = LEVEL2_STAGES[index]
        switches: dict[str, Any] = {"drawn_kits": True, **environment_of(config.level2)}
        lower = lower_levels(config)
        if lower is not None and switches.get("choose_kits", switches["drawn_kits"]):
            # Said at the start of the run, not when its last stage begins.
            raise TrainerError("no commander chooses kits over learned lower levels yet: set `choose_kits: false`")
        # The switch is for the stage that teaches it.
        switches["choose_kits"] = self.stage.name == KIT_STAGE and switches.get("choose_kits", switches["drawn_kits"])
        self.env = Level2Config(
            stage=self.stage,
            attackers=config.level2_attackers,
            defenders=config.level2_defender_range[1],
            defender_range=config.level2_defender_range,
            most_defenders_share=config.level2_most_defenders_share,
            rounds=config.level2_rounds,
            time_limit=config.level2_seconds,
            # Environments with tables of one size can play in one loop.
            kit_rows=KIT_ROWS,
            **switches,
            lower=lower,
        )
        self.net = Net(width=config.hidden)
        self.kit_net = kit_net_of(self.net)
        self.base = jax.random.key(config.seed + 3)
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.ppo_learning_rate)
        )
        self.pfsp_mode: PFSPMode = "hard"
        self.use_bf16: bool = bool(getattr(config, "use_bf16", False))
        self.donate_buffers: bool = bool(getattr(config, "donate_buffers", False))
        self.use_k3_kl: bool = self.config.target_kl is not None
        self.use_obs_norm: bool = bool(getattr(config, "use_obs_norm", False))
        self.use_popart: bool = bool(getattr(config, "use_popart", False))
        self.co_finetune_hook: Callable[[_State, int], None] | None = None
        self.co_finetune_every: int = 0
        self._epochs_spec = _EpochsSpec(
            self.net,
            self.kit_net,
            self.optimizer,
            config.clip_epsilon,
            config.value_coef,
            config.entropy_coef,
            config.value_clip,
            config.target_kl,
            config.ppo_epochs,
            num_minibatches=config.ppo_minibatches,
            use_bf16=self.use_bf16,
            use_k3_kl=self.use_k3_kl,
        )
        self._epochs = _BoundJit(_jit_epochs_donated if self.donate_buffers else _jit_epochs, self._epochs_spec)
        self._exam_p99 = 0.0
        self._pool: Any = None
        self._settled = False  # whether `_let_go` has run
        self._last_hall_picks: list[int] = []

    # -- maps

    def maps(self) -> tuple[dict[str, SimMap], dict[str, SimMap]]:
        if self._maps is None:
            jumping = self.env.jumping
            train, hold = (self._loaded.get(paths, self._exported, jumping=jumping) for paths in self._paths)
            # The links as the stage plays them, without those through glass or a door that no player opens. Every
            # objective stays in, so the message numbers the stages of the map.
            whole = replace(self.stage.features, objectives="all", stages=None)
            played = {name: whole.play_map(sim) for name, sim in {**train, **hold}.items()}
            refuse_routeless_stages(played, self.config.level2_routeless_stages)
            refuse_circles(played)
            self._maps = (train, hold)
            if self.config.level2_group_size > 1 and self.config.rollout_workers <= 1 and self.env.lower is None:
                # Environments on different training maps then play in one loop too.
                self._joined = join_level2_maps([train[name] for name in sorted(train)], self.env)
        return self._maps

    @functools.cached_property
    def _shop(self) -> Shop:
        features_ = self.stage.features
        return level2kits.shop_of(replace(features_.explosives, flash=features_.flash).kinds())

    def _init(self) -> Any:
        masks = open_masks(1, 2)
        params = self.net.init(
            jax.random.key(self.config.seed),
            Inputs(
                jnp.zeros((1, 2, token_width(kit_stats=self.env.kit_stats))),
                jnp.zeros((1, CONTEXT)),
                jnp.zeros((1, KNOWN_ENEMY_SLOTS, ENEMY_TOKEN)),
                jnp.zeros((1, SOUND_SLOTS, SOUND_TOKEN)),
            ),
            jnp.ones((1, 2), bool),
            masks,
        )
        key = jax.random.fold_in(jax.random.key(self.config.seed), 1)
        head = level2kits.initial(self.kit_net, self._shop.items, key, kit_stats=self.env.kit_stats)
        return {**params, "params": {**params["params"], level2kits.KIT_HEAD: head}}

    # -- the StageEnvironment protocol

    def start(self, checkpoint: bytes | None) -> _State:
        play = hostparts.LEVEL2 if self.env.choose_kits else hostparts.LEVEL2_SCRIPTED
        play = hostparts.LEVEL2_LEARNED if self.env.learned_below else play
        print(*hostparts.host_lines(play), sep="\n", flush=True)
        params = self._init()
        if checkpoint is not None:
            saved = serialization.msgpack_restore(checkpoint)
            if isinstance(saved, dict) and "resume" in saved:
                if saved["resume"].get("stage") == self.stage.name:
                    fresh = self.optimizer.init(params)
                    target = {
                        "params": params,
                        "resume": {"stage": self.stage.name, "opt_state": fresh, "iteration": 0},
                    }
                    loaded = serialization.from_bytes(target, checkpoint)
                    kept, opt_state = jax.device_put((loaded["params"], loaded["resume"]["opt_state"]))
                    return _State(kept, opt_state, int(loaded["resume"]["iteration"]))
                params = serialization.from_bytes({"params": params, "resume": saved["resume"]}, checkpoint)["params"]
            else:
                params = serialization.from_bytes(params, checkpoint)
        params = jax.device_put(params)
        return _State(params, self.optimizer.init(params), 0)

    def _log(self, row: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, sort_keys=True) + "\n")

    def _update_fn(self, params: Any, opt_state: Any, batch: Any) -> tuple[Any, Any, Any]:
        shop_items = self._shop.items if "kits" in batch else None
        return _level2_update(self._epochs_spec, params, opt_state, batch, shop_items)

    def _epochs_fn(self, params: Any, opt_state: Any, batch: Any) -> tuple[Any, ...]:
        """The update's epochs, until one is skipped (`_update_fn`): the parameters, the optimizer's state, the last
        epoch's numbers and how many updated."""
        shop_items = self._shop.items if "kits" in batch else None
        return _jit_epochs(self._epochs_spec, params, opt_state, batch, shop_items)

    def _draw(self, step: int, i: int, salt: int) -> float:
        return float(np.random.default_rng(np.random.SeedSequence([self.config.seed, step, i, salt])).random())

    def _either(self, env: Level2Env, side: Side, params: Any, which: int, key: Any = None) -> Any:
        """The commander of `side` in a play in one call: the scripted one (`which` 0) or the network's of `params` (1).
        Both are in the program, and so is the choice of kits, which only the network's makes."""
        limit = float(self.env.time_limit or 0.0)
        net = NetCommander(self.net, params, env.tables, limit, env.config.rounds, key)
        both = Either((scripted_of(side, env.sim_map, env.tables), net), which)
        if env.shop is None:
            return both
        kit_key = None if key is None else jax.random.fold_in(key, _KIT_STREAM)
        head = level2kits.policy_of(kit_net_of(self.net), params, env.shop, limit, kit_key)
        return level2kits.KitCommander(both, head, choosing=which == 1)

    def _kind(self, state: _State, step: int, i: int, side: Side) -> str:
        """Who leads the other side, drawn from the mix by the seed: the current model (self-play), a checkpoint
        of the hall of fame, or a fixed benchmark. The attackers' benchmark is the scripted defenders or the
        stock-defender policy, half each, as the exam plays them; the defenders' is the scripted attack commander."""
        draw = self._draw(step, i, 7)
        if draw < SELF_SHARE:
            return "model"
        if draw < SELF_SHARE + HALL_SHARE and state.hall:
            return "hall"
        if side == "attack" and self._draw(step, i, 10) < STOCK_SHARE:
            return "stock"
        return "scripted"

    def _pick(self, state: _State, step: int, i: int) -> int:
        """Select a hall-of-fame opponent index via PFSP (`rl_league.pfsp_sample`)."""
        rates = _pfsp_win_rates(state.hall_wins, state.hall_games, len(state.hall))
        key = jax.random.fold_in(jax.random.fold_in(self.base, step * 1009 + i), 8)
        idx = int(pfsp_sample(key, rates, mode=self.pfsp_mode))
        self._last_hall_picks.append(idx)
        return idx

    def pfsp_probabilities(self, state: _State) -> jax.Array:
        """Return the current PFSP sampling distribution over `state.hall`."""
        rates = _pfsp_win_rates(state.hall_wins, state.hall_games, len(state.hall))
        return pfsp_weights(rates, mode=self.pfsp_mode)

    def _episode(  # noqa: PLR0917
        self, sim: SimMap, side: Side, seed: int, state: _State, step: int, i: int
    ) -> Playing[tuple[Level2Env, Any]]:
        """The environment of one rollout (a fresh round, or `MID_SHARE` of the time a scripted round of the
        training map, saved some seconds in) and the opponent's commander (none for the benchmark defenders)."""
        other: Side = "defend" if side == "attack" else "attack"
        kind = self._kind(state, step, i, side)
        # The attackers' benchmark opponents are policies of their own, the ones the exam plays. Over learned lower
        # levels the scripted defenders' commander leads bots that play those levels too.
        alone = side == "attack" and (kind == "stock" or (kind == "scripted" and not self.env.learned_below))
        config = replace(
            self.env,
            learner=side,
            opponent_commanded=not alone,
            stock_defenders=kind == "stock",
            stock_settings="drawn",
            device_kits=not self.env.learned_below,
            kit_sets=KIT_SETS if self.env.learned_below else 0,
        )
        require_walls(sim)
        env = Level2Env(sim, config, seed)
        limit = float(self.env.time_limit or 0.0)
        if self._draw(step, i, 9) < MID_SHARE and limit > 2.0:
            began = min(start_time(seed, limit), limit) - 1e-6
            seconds = math.ceil((began - env.time) / (SECOND_TICKS * TICK))
            if seconds > 0:
                whole = prepare_whole(
                    env,
                    self._either(env, side, state.params, 0),
                    None if alone else self._either(env, other, state.params, 0),
                    count=seconds * SECOND_TICKS,
                )
                yield whole
                whole.read_back()
        if alone:
            return env, None
        if kind == "hall":
            return env, self._either(env, other, state.hall[self._pick(state, step, i)], 1)
        return env, self._either(env, other, state.params, int(kind == "model"))

    def _rollout(
        self, state: _State, step: int, i: int, spirit: float
    ) -> Playing[tuple[dict[str, Any] | None, dict[str, float]]]:
        """Episode `i` of an iteration: its training rows (none for an episode with no decision) and its outcomes.
        Everything it draws comes from the seed, the step and `i`, so where it is played does not change it."""
        c = self.config
        train, _ = self.maps()
        names = sorted(train)
        key = jax.random.fold_in(self.base, step)
        sim = train[names[(step * c.rollout_episodes + i) % len(names)]]
        side: Side = SIDES[i % 2]
        seed = c.seed * 100_003 + step * 997 + i
        env, opponent = yield from self._episode(sim, side, seed, state, step, i)
        learner = self._either(env, side, state.params, 1, jax.random.fold_in(key, i))
        found = yield from _play_whole_rollout(env, learner, opponent, spirit, c.gae_lambda)
        found[1]["side"] = float(side == "defend")
        return found

    def close(self) -> None:
        """Stop the rollout workers, if any started."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def _rollouts(
        self, state: _State, step: int, spirit: float
    ) -> list[tuple[dict[str, Any] | None, dict[str, float]]]:
        """Run every episode of the iteration directly via on-device batched evaluation."""
        count = self.config.rollout_episodes
        began = last = time.monotonic()

        def progress(ended: int) -> None:
            nonlocal last
            now = time.monotonic()
            if now - last >= PROGRESS_SECONDS:
                last = now
                print(f"[{self.stage.name}] step {step + 1}: {ended}/{count} episodes, {now - began:.0f}s", flush=True)

        group_size = max(self.config.level2_group_size, min(self.config.rollout_workers, count))
        plays = [self._rollout(state, step, i, spirit) for i in range(count)]
        return play_wholes_side_by_side(plays, group_size, progress)

    def _let_go(self) -> None:
        """Free the environments of the rollouts that ended, with their arrays on the device. An environment and its
        hooks refer to each other, so only the collector frees them, and beside the millions of objects of the maps it
        would run every few hundred steps. What is there after the first step stays, and is not looked at again."""
        forget_stacked_inputs()
        if not self._settled:
            gc.unfreeze()  # what an earlier stage left there
        gc.collect()
        if not self._settled:
            gc.freeze()
            self._settled = True

    def _apply_step_norm(
        self, state: _State, batch: dict[str, Any]
    ) -> tuple[Any, dict[str, Any], RunningStats | None, PopArtState | None]:
        obs_stats = state.obs_stats
        if self.use_obs_norm:
            raw_tokens = batch["tokens"]
            if obs_stats is None:
                obs_stats = init_running_stats(raw_tokens.shape[-1:])
            batch["tokens"] = normalize_obs(raw_tokens, obs_stats)
            obs_stats = update_running_stats(obs_stats, raw_tokens)
        popart_state = state.popart_state
        params_in = state.params
        if self.use_popart and self.net.value_bins == 0:
            old_pa = init_popart(()) if popart_state is None else popart_state
            inner = params_in["params"]
            v_layer = inner["value"]
            popart_state, new_k, new_b = popart_update(old_pa, v_layer["kernel"], v_layer["bias"], batch["target"])
            params_in = {**params_in, "params": {**inner, "value": {**v_layer, "kernel": new_k, "bias": new_b}}}
            batch["value"] = popart_normalize(popart_denormalize(batch["value"], old_pa), popart_state)
            batch["target"] = popart_normalize(batch["target"], popart_state)
        return params_in, batch, obs_stats, popart_state

    def _run_step_update(
        self, step: int, params_in: Any, opt_in: Any, batch: dict[str, Any], shop_items: Any
    ) -> tuple[Any, Any, dict[str, Any], Any]:
        if self.donate_buffers:
            params_in = _clone_distinct_buffers(params_in)
            opt_in = _clone_distinct_buffers(opt_in)
        if self.config.ppo_minibatches > 1 and "kits" not in batch:
            v_clip = self.config.value_clip if self.config.value_clip is not None else self.config.clip_epsilon
            hp = PPOHyperParams(
                clip_eps=self.config.clip_epsilon,
                value_clip_eps=v_clip,
                value_coef=self.config.value_coef,
                entropy_coef=self.config.entropy_coef,
                target_kl=self.config.target_kl,
                num_minibatches=self.config.ppo_minibatches,
                num_epochs=self.config.ppo_epochs,
                max_grad_norm=self.config.max_grad_norm,
                use_bf16=self.use_bf16,
            )
            mb_key = jax.random.fold_in(self.base, step * 37 + 13)
            params, opt_state, stats = level2_minibatch_ppo_update(
                mb_key,
                params_in,
                opt_in,
                batch,
                net=self.net,
                optimizer=self.optimizer,
                hp=hp,
                donate_buffers=self.donate_buffers,
            )
            return params, opt_state, stats, stats.get("epochs_run", jnp.int32(hp.num_epochs))
        return self._epochs(params_in, opt_in, batch, shop_items)

    def _update_hall(
        self, state: _State, params: Any, returns: list[dict[str, float]]
    ) -> tuple[tuple[Any, ...], tuple[float, ...], tuple[float, ...]]:
        hall = state.hall
        hall_wins = list(state.hall_wins) + [0.0] * max(0, len(hall) - len(state.hall_wins))
        hall_games = list(state.hall_games) + [0.0] * max(0, len(hall) - len(state.hall_games))
        mean_win = float(np.mean([r["win_rate"] for r in returns])) if returns else 0.5
        for picked in self._last_hall_picks:
            if 0 <= picked < len(hall):
                hall_wins[picked] += mean_win
                hall_games[picked] += 1.0
        if (state.step + 1) % HALL_EVERY == 0:
            hall = (*hall, params)
            hall_wins.append(0.0)
            hall_games.append(0.0)
        return hall, tuple(hall_wins), tuple(hall_games)

    def step(self, state: _State, step: int) -> _State:
        fraction = state.step / max(LEVEL2[self.index].step_cap, 1)
        spirit = _spirit(self.index, fraction)
        self._last_hall_picks = []
        results = self._rollouts(state, step, spirit)
        self._let_go()
        returns = [r for f, r in results if f is not None and r.get("decisions", 1)]
        flat = [f for f, _ in results if f is not None] if returns else []
        if not flat:
            return _State(
                state.params,
                state.opt_state,
                state.step + 1,
                state.hall,
                state.hall_wins,
                state.hall_games,
                state.obs_stats,
                state.popart_state,
            )
        kits = [f.pop("kits") for f in flat if "kits" in f]
        batch: dict[str, Any] = _one_batch(flat)
        batch["advantage"] = _normalized(batch["advantage"], batch["alive"])
        params_in, batch, obs_stats, popart_state = self._apply_step_norm(state, batch)
        if kits:
            batch["kits"] = level2kits.training_batch(kits)
        shop_items = self._shop.items if "kits" in batch else None
        params, opt_state, stats, epochs = self._run_step_update(step, params_in, state.opt_state, batch, shop_items)
        counts = [(f["asked"], f["dropped"]) for f in kits]
        self._training_log(step, spirit, returns, batch, stats, epochs, counts, first=state.step == 0)
        hall, hall_wins, hall_games = self._update_hall(state, params, returns)
        next_state = _State(params, opt_state, state.step + 1, hall, hall_wins, hall_games, obs_stats, popart_state)
        if (
            self.co_finetune_hook is not None
            and self.co_finetune_every > 0
            and next_state.step % self.co_finetune_every == 0
        ):
            self.co_finetune_hook(next_state, next_state.step)
        return next_state

    def _training_log(  # noqa: PLR0917 - the parts of one line of the log
        self,
        step: int,
        spirit: float,
        returns: list[dict[str, float]],
        batch: dict[str, Any],
        stats: dict[str, Any],
        epochs: Any,
        counts: list[tuple[Any, Any]],
        *,
        first: bool,
    ) -> None:
        """The line of one training step: its one read of the update. A first step whose play had too few training rows
        for the kit decisions (`KIT_DROPPED_MOST`) stops the training. `counts` are the decisions and the ones left
        without a row, of each episode."""
        shares = head_share_counts(batch["actions"], batch["alive"])
        stats, shares, epochs, counts = jax.device_get((stats, shares, epochs, counts))
        choices, left = (int(sum(np.sum(c[i]) for c in counts)) for i in (0, 1))
        # The update is made and then thrown away with the run: the first step is the start-up check.
        if first and left > KIT_DROPPED_MOST * choices:
            raise TrainerError(
                f"{left} of {choices} kit decisions found no training row: raise level2kits.POOL_ROWS "
                f"({level2kits.POOL_ROWS} for each round)"
            )
        self._log(
            {
                "step": step + 1,
                "stage": self.stage.name,
                "phase": "ppo",
                "episode_return": round(float(np.mean([r["return"] for r in returns])), 6),
                "objectives_per_round": round(float(np.mean([r["objectives"] for r in returns])), 6),
                "win_rate": round(float(np.mean([r["win_rate"] for r in returns])), 6),
                "team_spirit": round(spirit, 6),
                "entropy": round(float(stats["entropy"]), 6),
                "approx_kl": round(float(stats["approx_kl"]), 6),
                "value_loss": round(float(stats["value_loss"]), 6),
                "clip_fraction": round(float(stats["clip_fraction"]), 6),
                "grad_norm": round(float(stats.get("grad_norm", 0.0)), 6),
                "epochs": int(epochs),
                "defend_share": round(float(np.mean([r["side"] for r in returns])), 6),
                **{name: round(float(v), 6) for name, v in shares.items()},
                **({k: round(float(v), 6) for k, v in stats.items() if k.startswith("kit_")}),
                **({"kit_choices": choices, "kit_dropped": left} if choices else {}),
            }
        )

    def fingerprint(self, state: _State) -> dict[str, Any]:
        """What this stage's checkpoint was trained against, for the sidecar `CurriculumTrainer` writes."""
        return fingerprint.level2_fingerprint(self.env, state.params)

    def save(self, state: _State) -> bytes:
        resume = {"stage": self.stage.name, "opt_state": state.opt_state, "iteration": state.step}
        return bytes(serialization.to_bytes({"params": state.params, "resume": resume}))

    # -- the exam

    def _inference_ms(self, params: Any, sim: SimMap) -> float:
        """p99 of the commander's call on the exam's team, as milliseconds per tick (it runs once a second)."""
        env = Level2Env(sim, replace(self.env, lower=None), 0)
        policy = commander_of(self.net, params, env.tables, float(self.env.time_limit or 0.0))
        obs = env.observation()
        np.asarray(policy(obs).group)
        samples = []
        for _ in range(TIMING_REPEATS):
            start = time.perf_counter()
            np.asarray(policy(obs).group)
            samples.append((time.perf_counter() - start) * 1000.0)
        return float(np.percentile(samples, 99)) * LEVEL_RATES["L2"] / TICK_RATE

    def _exam_config(self, defenders: int) -> Level2Config:
        """The environment of an exam: the training one, with `defenders` defenders in every round."""
        return replace(self.env, defenders=defenders, defender_range=None)

    def _exam_places(self) -> tuple[int, int]:
        """Where the cells of an exam play, as (worker processes, cells in one loop): on a GPU in this process,
        `level2_group_size` in one loop, as the training plays do. A host without one spreads them over its
        processors."""
        if jax.default_backend() == "cpu":
            return startup.auto_workers(), 1
        return 1, self.config.level2_group_size

    def _defend_exam(self, params: Any, hold: dict[str, SimMap]) -> dict[str, Any]:
        """The policy's defenders against the scripted attackers, next to the scripted defenders."""
        c = self.config
        limit = float(c.level2_exam_seconds)
        workers, group = self._exam_places()
        host = jax.device_get(params)

        def play(defenders: int) -> dict[str, Any]:
            return level2exam.run_defend(
                _ExamCommanders("learned", self.env, self.net, host, limit),
                _ExamCommanders("scripted_defend", self.env),
                _ExamCommanders("scripted_attack", self.env),
                maps=hold,
                stage_index=self.index,
                rounds=c.level2_exam_rounds,
                seconds=c.level2_exam_seconds,
                seed=c.exam_seed,
                config=self._exam_config(defenders),
                workers=workers,
                group=group,
                rule_rounds=c.level2_exam_rule_rounds,
            )

        report = level2exam.at_defender_counts(c.level2_exam_defenders, play)
        level2exam.write_defend(report, self.run_dir)
        return report

    def exam(self, state: _State) -> dict[str, Any]:
        _, hold = self.maps()
        c = self.config
        p99 = self._inference_ms(state.params, hold[sorted(hold)[0]])
        limit = float(self.env.time_limit or 0.0)
        workers, group = self._exam_places()
        learned = _ExamCommanders("learned", self.env, self.net, jax.device_get(state.params), limit)

        def play(defenders: int) -> dict[str, Any]:
            return level2exam.run(
                None,
                policy_for=learned,
                maps=hold,
                inference_p99_ms=p99,
                stage_index=self.index,
                rounds=c.level2_exam_rounds,
                seconds=c.level2_exam_seconds,
                seed=c.exam_seed,
                config=self._exam_config(defenders),
                reference=self._scripted,
                workers=workers,
                group=group,
                rule_rounds=c.level2_exam_rule_rounds,
            )

        report = level2exam.at_defender_counts(c.level2_exam_defenders, play)
        level2exam.write(report, self.run_dir)
        defend = self._defend_exam(state.params, hold) if self.stage.features.objectives != "none" else None
        return {
            "holdout": level2exam.scores_over_counts(report, defend),
            "rules": report["rules"] | (defend["rules"] if defend else {}),
            "passed_exam": report["passed"] and (defend is None or defend["passed"]),
        }


def train_level2_stage(
    run_dir: Path,
    config: TrainConfig,
    *,
    maps: Any = None,
    sim_backend: Literal["core", "legacy"] | None = None,
) -> Any:
    """Dispatch level-2 training onto the unified ``core`` backend when requested."""
    backend = config.sim_backend if sim_backend is None else sim_backend
    if backend != "core":
        raise ValueError("legacy level-2 stages run through curriculum_run.train_curriculum")
    from mapgen.sim.core.train_runner import (  # noqa: PLC0415
        core_config_from_train_config,
        train_level2_core,
    )

    core_cfg = core_config_from_train_config(config, level="level2")
    return train_level2_core(maps, run_dir, core_cfg)


__all__ = [
    "LEVEL2",
    "Level2Environment",
    "LoadedMaps",
    "bc_warm_start",
    "co_finetune_lower_level",
    "commander_of",
    "level2_minibatch_ppo_update",
    "train_level2_stage",
]
