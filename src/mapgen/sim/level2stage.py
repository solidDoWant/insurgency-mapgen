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

import contextlib
import functools
import json
import math
import multiprocessing
import time
import weakref
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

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
    advantages,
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
from mapgen.sim.map import MOVEMENT_CLASSES, SimMap
from mapgen.sim.mapshare import MapGroup
from mapgen.sim.reach import stages_without_route
from mapgen.sim.routes import DEFAULT_PARAMS, ScriptedParams
from mapgen.sim.sidebyside import Playing, play_alone, play_side_by_side, play_wholes_side_by_side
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


@dataclass
class _Rollout:
    """The decisions of one environment: T x R x P arrays (R x P for the per-round ones are stacked in time)."""

    tokens: Any
    context: Any
    enemies: Any
    sounds: Any
    alive: Any
    masks: dict[str, Any]  # `Masks` by field
    actions: Any
    logp: Any
    value: Any
    stage: Any
    reward: Any  # T x R x P, the team-spirit blend
    seconds: Any  # T
    final: Any  # R x P: the value after the last decision
    outcomes: dict[str, float]
    # Kit choices: none, a learned lower level takes no chosen kit.
    kits: dict[str, Any] | None = None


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
    the draws of one round are its row of what `sample` draws for all of them."""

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
        drawn = []
        for k, head in zip(keys, logits, strict=True):
            noise = jax.random.gumbel(k, (self.rounds_drawn, *head.shape[1:]), head.dtype)
            drawn.append(jnp.argmax(noise[rounds] + head, axis=-1))
        # Greedy and drawn are one program.
        actions = jnp.where(draws, jnp.stack(drawn, axis=-1), greedy(logits))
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


class _Recorder:
    """A commander that remembers what it saw and chose, for the update."""

    def __init__(  # noqa: PLR0917
        self,
        net: Net,
        params: Any,
        tables: AttackTables,
        limit: float,
        key: Any,
        explore: bool,
    ) -> None:
        self.args = (net, params, tables, limit)
        self.key, self.explore = key, explore
        self.calls: list[tuple[Any, ...]] = []
        self.stages: list[Any] = []
        self.alive: list[Any] = []

    def __call__(self, obs: CommanderObs) -> Orders:
        key = jax.random.fold_in(self.key, len(self.calls))
        orders: Orders
        orders, actions, logp, value, inputs, masks = _decide_jit(*self.args, obs, key, self.explore)
        self.calls.append((*inputs, *masks, actions, logp, value))
        self.stages.append(obs.stage)
        self.alive.append(obs.alive)
        return orders


# The random stream of the kit head beside those of the commander's calls, which count from 0.
_KIT_STREAM: Final = 2**31 - 1


def lower_levels(config: TrainConfig) -> LowerLevels | None:
    """The learned lower levels that the `level2:` mapping of a run names; None when both are scripted."""
    lower = level2pin.parse_lower_levels(config.level2)
    return None if lower == LowerLevels() else lower


# The most kit decisions, as a share, that may find no training row (`level2kits.POOL_ROWS`).
KIT_DROPPED_MOST: Final = 0.001
PROGRESS_SECONDS = 30.0
_WORKER: Level2Environment | None = None


def _worker_init(config: TrainConfig, run_dir: Path, index: int) -> None:
    """A rollout worker holds its own copy of the stage."""
    global _WORKER  # noqa: PLW0603 - one stage per worker process
    # The workers run on the CPU, whatever the host has: the parent keeps the GPU for the update, and the envs
    # copy the game state to the host every tick. Set before this process starts a backend.
    jax.config.update("jax_platforms", "cpu")
    _WORKER = Level2Environment(config, run_dir, index)


def _play_job(job: tuple[_State, int, int, float]) -> tuple[dict[str, Any] | None, dict[str, float]]:
    assert _WORKER is not None
    state, step, i, spirit = job
    rows, outcomes = play_alone(_WORKER._rollout(state, step, i, spirit))
    return jax.device_get(rows), outcomes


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
    if not len(decisions):
        return None, found

    def flat(values: Any) -> Any:
        picked = values[:, decisions].swapaxes(0, 1)
        return picked.reshape(picked.shape[0] * picked.shape[1], *picked.shape[2:])

    rows = {name: flat(value) for name, value in log.rows.items()}
    rows |= {"advantage": flat(adv), "target": flat(target)}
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


def _play(  # noqa: PLR0917
    env: Level2Env,
    recorder: _Recorder,
    opponent: Any,
    spirit: float,
    limit: float,
    lam: float = 0.95,
) -> Playing[_Rollout]:
    """One rollout of the learner's side of `env` against `opponent` (a commander policy of the other side)."""
    side = env.config.learner
    team: list[np.ndarray[Any, Any]] = []
    seconds: list[float] = []
    each_second: list[np.ndarray[Any, Any]] = []
    began = env.time
    while not env.done and env.time < limit - 1e-6:
        calls = len(recorder.calls)
        start = env.time  # when a decision of this second is made
        yield from env.playing(recorder, opponent)
        credit = env.spirit_credit(spirit, side)
        each_second.append(credit)
        if len(recorder.calls) > calls:
            if seconds:
                seconds[-1] = start - began
            team.append(np.zeros((env.config.rounds, len(env._players(side)))))
            seconds.append(0.0)
            began = start
        if team:
            team[-1] += credit
    if seconds:
        seconds[-1] = max(env.time - began, 1.0)
    count = len(recorder.calls)
    players = len(env._players(side))
    final = np.zeros((env.config.rounds, players))
    if not env.done and count:
        # The cut is not the end of the round: the last state is valued by the network.
        final = np.asarray(_decide_jit(*recorder.args, env.observation(side), recorder.key, False)[3])
    done = np.asarray(env.batch.state["stages_done"], np.float64)
    objectives = max(env._objectives, 1)
    won = float(np.mean(done >= objectives)) if env._objectives else 0.0
    if not count:
        # A saved round that was over before the learner's first decision: it has outcomes and no rows.
        outcomes = {"return": 0.0, "objectives": float(done.mean()), "win_rate": won}
        empty: list[Any] = [np.zeros(0)] * 13
        return _Rollout(*empty, outcomes)
    stack = [np.stack([np.asarray(c[k]) for c in recorder.calls]) for k in range(len(recorder.calls[0]))]
    tokens, context, enemies, sounds, *masks, actions, logp, value = stack
    blend = np.stack(team)
    return _Rollout(
        tokens,
        context,
        enemies,
        sounds,
        np.stack([np.asarray(a) for a in recorder.alive]),
        dict(zip(Masks._fields, masks, strict=True)),
        actions,
        logp,
        value,
        np.stack([np.asarray(s) for s in recorder.stages]),
        blend,
        np.asarray(seconds[:count], np.float64),
        final,
        {"return": float(blend.sum(axis=0).mean()), "objectives": float(done.mean()), "win_rate": won},
        None,
    )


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
        self._epochs = jax.jit(self._epochs_fn)
        self._exam_p99 = 0.0
        self._pool: Any = None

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

    @property
    def _whole(self) -> bool:
        """Whether a rollout is one call to the device: over the scripted skills."""
        return self.env.lower is None

    # -- the StageEnvironment protocol

    def start(self, checkpoint: bytes | None) -> _State:
        play = hostparts.LEVEL2 if self.env.choose_kits else hostparts.LEVEL2_SCRIPTED
        play = play if self._whole else hostparts.LEVEL2_LEARNED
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
        c = self.config

        kits = batch.get("kits")

        def objective(p: Any) -> Any:
            loss, stats = ppo_loss(
                self.net,
                p,
                {k: v for k, v in batch.items() if k != "kits"},
                clip=c.clip_epsilon,
                value_coef=c.value_coef,
                entropy_coef=c.entropy_coef,
                value_clip=c.value_clip,
            )
            if kits is None:
                return loss, stats
            more, kit_stats = level2kits.loss(
                self.kit_net,
                level2kits.weights(p),
                self._shop.items,
                kits,
                clip=c.clip_epsilon,
                value_coef=c.value_coef,
                entropy_coef=c.entropy_coef,
            )
            return loss + more, {**stats, **kit_stats}

        (_, stats), grads = jax.value_and_grad(objective, has_aux=True)(params)
        updates, new_state = self.optimizer.update(grads, opt_state)
        new_params = optax.apply_updates(params, updates)
        # The KL of the parameters this epoch starts from: past the target, the epoch is skipped.
        kl = jnp.maximum(stats["approx_kl"], stats.get("kit_approx_kl", -jnp.inf))
        stopped = jnp.asarray(False) if c.target_kl is None else kl > c.target_kl
        new_params = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_params, params)
        new_state = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_state, opt_state)
        stats = {**stats, "grad_norm": optax.global_norm(grads), "updated": 1.0 - stopped.astype(jnp.float32)}
        return new_params, new_state, stats

    def _epochs_fn(self, params: Any, opt_state: Any, batch: Any) -> tuple[Any, ...]:
        """The update's epochs, until one is skipped (`_update_fn`): the parameters, the optimizer's state, the last
        epoch's numbers and how many updated."""
        shapes = jax.eval_shape(self._update_fn, params, opt_state, batch)[2]
        none = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), shapes)

        def more(c: tuple[Any, ...]) -> Any:
            return (c[0] < self.config.ppo_epochs) & c[1]

        def epoch(c: tuple[Any, ...]) -> tuple[Any, ...]:
            i, _, epochs, params, opt_state, _ = c
            params, opt_state, stats = self._update_fn(params, opt_state, batch)
            went = stats["updated"] > 0
            return i + 1, went, epochs + went, params, opt_state, stats

        start = (jnp.int32(0), jnp.bool_(True), jnp.int32(0), params, opt_state, none)
        _, _, epochs, params, opt_state, stats = jax.lax.while_loop(more, epoch, start)
        return params, opt_state, stats, epochs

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
        """Which checkpoint of the hall of fame an episode plays against."""
        seed = np.random.SeedSequence([self.config.seed, step, i, 8])
        return int(np.random.default_rng(seed).integers(len(state.hall)))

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
        )
        require_walls(sim)
        env = Level2Env(sim, config, seed)
        limit = float(self.env.time_limit or 0.0)
        if self._draw(step, i, 9) < MID_SHARE and limit > 2.0:
            scripted = scripted_of(side, env.sim_map, env.tables)
            foe = None if alone else scripted_of(other, env.sim_map, env.tables)
            began = min(start_time(seed, limit), limit) - 1e-6
            if self._whole:
                seconds = math.ceil((began - env.time) / (SECOND_TICKS * TICK))
                if seconds > 0:
                    whole = prepare_whole(
                        env,
                        self._either(env, side, state.params, 0),
                        None if foe is None else self._either(env, other, state.params, 0),
                        count=seconds * SECOND_TICKS,
                    )
                    yield whole
                    whole.read_back()
            while not self._whole and env.time < began and not env.done:
                yield from env.playing(scripted, foe)
        if alone:
            return env, None
        if self._whole:
            if kind == "hall":
                params = state.hall[self._pick(state, step, i)]
                return env, self._either(env, other, params, 1)
            return env, self._either(env, other, state.params, int(kind == "model"))
        if kind == "model":
            return env, commander_of(self.net, state.params, env.tables, limit, env.shop)
        if kind == "hall":
            pick = self._pick(state, step, i)
            return env, commander_of(self.net, state.hall[pick], env.tables, limit, env.shop)
        return env, scripted_of(other, env.sim_map, env.tables)

    def _rollout(
        self, state: _State, step: int, i: int, spirit: float
    ) -> Playing[tuple[dict[str, Any] | None, dict[str, float]]]:
        """Episode `i` of an iteration: its training rows (none for an episode with no decision) and its outcomes.
        Everything it draws comes from the seed, the step and `i`, so where it is played does not change it."""
        c = self.config
        train, _ = self.maps()
        names = sorted(train)
        limit = float(self.env.time_limit or 0.0)
        key = jax.random.fold_in(self.base, step)
        sim = train[names[(step * c.rollout_episodes + i) % len(names)]]
        side: Side = SIDES[i % 2]
        seed = c.seed * 100_003 + step * 997 + i
        env, opponent = yield from self._episode(sim, side, seed, state, step, i)
        if self._whole:
            learner = self._either(env, side, state.params, 1, jax.random.fold_in(key, i))
            found = yield from _play_whole_rollout(env, learner, opponent, spirit, c.gae_lambda)
            found[1]["side"] = float(side == "defend")
            return found
        recorder = _Recorder(self.net, state.params, env.tables, limit, jax.random.fold_in(key, i), True)
        roll = yield from _play(env, recorder, opponent, spirit, limit, c.gae_lambda)
        roll.outcomes["side"] = float(side == "defend")
        if not len(roll.seconds):
            return None, roll.outcomes
        discount = DISCOUNT_PER_SECOND ** np.repeat(roll.seconds[:, None], self.env.rounds, axis=1)
        adv, target = advantages(roll.reward, roll.value, roll.final, discount, c.gae_lambda)
        t, r = roll.alive.shape[:2]
        rows = t * r
        rows_of = {
            "tokens": roll.tokens.reshape(rows, *roll.tokens.shape[2:]),
            "context": roll.context.reshape(rows, -1),
            "enemies": roll.enemies.reshape(rows, *roll.enemies.shape[2:]),
            "sounds": roll.sounds.reshape(rows, *roll.sounds.shape[2:]),
            "alive": roll.alive.reshape(rows, -1),
            **{f"mask_{name}": x.reshape(rows, *x.shape[2:]) for name, x in roll.masks.items()},
            "actions": roll.actions.reshape(rows, roll.actions.shape[2], -1),
            "logp": roll.logp.reshape(rows, -1),
            "value": roll.value.reshape(rows, -1),
            "advantage": adv.reshape(rows, -1),
            "target": target.reshape(rows, -1),
        }
        # Plain arrays, so a worker can send them to the parent.
        out: dict[str, Any] = {k: np.asarray(v) for k, v in rows_of.items()}
        return out if roll.kits is None else {**out, "kits": roll.kits}, roll.outcomes

    def close(self) -> None:
        """Stop the rollout workers, if any started."""
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def _rollouts(
        self, state: _State, step: int, spirit: float
    ) -> list[tuple[dict[str, Any] | None, dict[str, float]]]:
        """Every episode of the iteration, in episode order: in this process, where those on one map play side by side
        in groups of `level2_group_size`, or across `rollout_workers` worker processes, each holding its own copy of
        this stage and sent the parameters with each episode. A progress line prints every `PROGRESS_SECONDS`."""
        count = self.config.rollout_episodes
        began = last = time.monotonic()
        out: list[tuple[dict[str, Any] | None, dict[str, float]]] = []

        def progress(ended: int) -> None:
            nonlocal last
            now = time.monotonic()
            if now - last >= PROGRESS_SECONDS:
                last = now
                print(f"[{self.stage.name}] step {step + 1}: {ended}/{count} episodes, {now - began:.0f}s", flush=True)

        if min(self.config.rollout_workers, count) <= 1:
            plays = [self._rollout(state, step, i, spirit) for i in range(count)]
            if self._whole:
                return play_wholes_side_by_side(plays, self.config.level2_group_size, progress)
            if self.config.level2_group_size > 1:
                return play_side_by_side(plays, self.config.level2_group_size, progress)
            for playing in plays:
                out.append(play_alone(playing))
                progress(len(out))
            return out
        if self._pool is None:
            # Not forked: a process forked after JAX has run can hang in its thread pool.
            self._pool = multiprocessing.get_context("spawn").Pool(
                self.config.rollout_workers, _worker_init, (self.config, self.run_dir, self.index)
            )
            # The workers end with this stage, or with the run if nothing closed it before.
            weakref.finalize(self, self._pool.terminate)
        sent = _State(jax.device_get(state.params), None, state.step, jax.device_get(state.hall))
        pending = self._pool.imap(_play_job, [(sent, step, i, spirit) for i in range(count)])
        while len(out) < count:
            with contextlib.suppress(multiprocessing.TimeoutError):
                out.append(pending.next(timeout=PROGRESS_SECONDS))
            progress(len(out))
        return out

    def step(self, state: _State, step: int) -> _State:
        fraction = state.step / max(LEVEL2[self.index].step_cap, 1)
        spirit = _spirit(self.index, fraction)
        results = self._rollouts(state, step, spirit)
        flat = [f for f, _ in results if f is not None]
        returns = [r for f, r in results if f is not None]
        if not flat:
            return _State(state.params, state.opt_state, state.step + 1, state.hall)
        kits = [f.pop("kits") for f in flat if "kits" in f]
        batch: dict[str, Any] = _one_batch(flat)
        batch["advantage"] = _normalized(batch["advantage"], batch["alive"])
        if kits:
            batch["kits"] = level2kits.training_batch(kits)
        params, opt_state, stats, epochs = self._epochs(state.params, state.opt_state, batch)
        # The decisions of each episode and those without a row, still on the device: the log reads them.
        counts = [(f["asked"], f["dropped"]) for f in kits]
        self._training_log(step, spirit, returns, batch, stats, epochs, counts, first=state.step == 0)
        hall = state.hall
        if (state.step + 1) % HALL_EVERY == 0:
            hall = (*hall, params)
        return _State(params, opt_state, state.step + 1, hall)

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
                "grad_norm": round(float(stats["grad_norm"]), 6),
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

    def _defend_exam(self, params: Any, hold: dict[str, SimMap]) -> dict[str, Any]:
        """The policy's defenders against the scripted attackers, next to the scripted defenders."""
        c = self.config
        limit = float(c.level2_exam_seconds)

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
                workers=startup.auto_workers(),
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
                workers=startup.auto_workers(),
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


__all__ = ["LEVEL2", "Level2Environment", "LoadedMaps", "commander_of"]
