"""The level-2 stages in the curriculum trainer (`mapgen.sim.curriculum_trainer`): the learned attack commander.

Training has two parts. The first stage starts with a behaviour-cloning warm start: the network copies the
scripted attack commander (`mapgen.sim.level2env.scripted_commander`, written in the order vocabulary of
`mapgen.sim.level2policy`) on scripted rounds of the training maps, with the knobs and settings sampled as in
training, and stops when the loss on a held-back tenth of the decisions stops falling. Every stage then trains
with PPO against the scripted defenders over the frozen level-1 skills (the scripted skills of the environment
until a trained checkpoint of level 1 is plugged in there), each stage starting from the best checkpoint of the
one before it.

One model plays both sides: the side is an input, and the episodes alternate sides. The reward is the
environment's: outcomes only (objectives, the round, lives). The team-spirit ramp blends it for each bot:
tau times the team's reward plus (1 - tau) times the credit of the bot's group (the lives its members took and
lost and the objectives they took; `Level2Env.spirit_credit`). tau is 0.2 at the start of the first stage,
1.0 at the end of the second and 1.0 after that.

The opponent of each episode is drawn from a mix by the seed: `SELF_SHARE` the current model on the other
side, `HALL_SHARE` a past checkpoint of the hall of fame (one joins every `HALL_EVERY` updates), and the rest
the fixed benchmark (the scripted commander of the other side). `MID_SHARE` of the episodes start mid-round
from the scripted rounds of the training maps.

The exam of a stage with an objective is `mapgen.sim.level2exam` on the hold-out maps, written to
`exams/level2_exam.json` of the run folder. The first stage has no objective: its exam measure is the lives
ratio (enemy lives taken per own life lost), also through `level2exam`. The
hold-out maps are never loaded for training: a map named in both lists is an error.

`metrics.jsonl` of the run folder gets one line per PPO update. A checkpoint holds the network weights only.
Every draw is a function of the seed and the step, so a run gives the same checkpoints each time.
"""

from __future__ import annotations

import functools
import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization

from mapgen.sim import fingerprint, level2exam
from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.inferbench import LEVEL_RATES, TICK_RATE
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level2env import (
    GOAL_HOLD,
    GOAL_NONE,
    GOAL_TAKE,
    LEVEL2_STAGES,
    POSTURE_AGGRESSIVE,
    POSTURE_HOLD,
    POSTURE_NONE,
    SIDES,
    UTILITY_NONE,
    CommanderObs,
    Level2Config,
    Level2Env,
    Orders,
    Side,
    scripted_commander,
    start_time,
)
from mapgen.sim.level2policy import (
    CONTEXT,
    TOKEN,
    Masks,
    Net,
    advantages,
    clone_loss,
    decode_orders,
    encode_orders,
    features,
    greedy,
    log_prob,
    masks_of,
    ppo_loss,
    sample,
)
from mapgen.sim.map import SimMap
from mapgen.sim.trainer import TrainConfig, TrainerError
from mapgen.sim.weapon_stats import KIT_WIDTH

DISCOUNT_PER_SECOND: Final = 0.995
SPIRIT_START: Final = 0.2
HELD_BACK: Final = 0.1
CLONE_PATIENCE: Final = 3
CLONE_CHECK: Final = 10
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


def _declare(index: int, name: str, starts_from: str | None) -> StageDeclaration:
    objective = LEVEL2_STAGES[index].features.objectives != "none"
    metrics = (_SUCCESS, _WIN) if objective else (_RATIO,)
    rules = (
        (ExamRule("objective_success", "scripted", 0.0),) if objective else (ExamRule("lives_ratio", "scripted", 0.0),)
    )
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
    alive: Any
    mask_area: Any
    mask_route: Any
    actions: Any
    logp: Any
    value: Any
    stage: Any
    reward: Any  # T x R x P, the team-spirit blend
    seconds: Any  # T
    final: Any  # R x P: the value after the last decision
    outcomes: dict[str, float]


@functools.partial(jax.jit, static_argnames=("contract",))
def _defend_orders(tables: AttackTables, obs: CommanderObs, contract: bool = False) -> Orders:
    """The orders of `scripted_defend_commander`: one compiled program for every map."""
    rounds, players = obs.alive.shape

    def full(value: float, dtype: Any) -> Any:
        return jnp.full((rounds, players), value, dtype)

    objective = jnp.where(tables.zone_counts[obs.stage] > 0, tables.zone[obs.stage, 0], -1)
    posture = jnp.where(obs.counterattack, POSTURE_AGGRESSIVE, POSTURE_HOLD)
    orders = Orders(
        full(0, jnp.int32),
        jnp.broadcast_to(objective[:, None], (rounds, players)).astype(jnp.int32),
        full(-1, jnp.int32),
        jnp.broadcast_to(posture[:, None], (rounds, players)).astype(jnp.int32),
        full(0.0, jnp.float32),
        full(-1, jnp.int32),
        full(UTILITY_NONE, jnp.int32),
        full(-1, jnp.int32),
    )
    if not contract:
        return orders
    # The warm start's mapping: hold X with urgency 0.5; in a counterattack, take X with urgency 1. No watch.
    counter = jnp.broadcast_to(obs.counterattack[:, None], (rounds, players))
    has = jnp.broadcast_to((objective >= 0)[:, None], (rounds, players))
    return orders._replace(
        posture=full(POSTURE_NONE, jnp.int32),
        goal_kind=jnp.where(has, jnp.where(counter, GOAL_TAKE, GOAL_HOLD), GOAL_NONE).astype(jnp.int32),
        urgency=jnp.where(counter, 1.0, 0.5).astype(jnp.float32),
        watch_group=full(-1, jnp.int32),
        watch_area=full(-1, jnp.int32),
    )


def scripted_defend_commander(tables: AttackTables) -> Any:
    """The scripted defenders' commander: every defender in one group holds the objective's first area, and
    goes aggressive in a counterattack."""
    return lambda obs: _defend_orders(tables, obs)


def contract_defend_commander(tables: AttackTables) -> Any:
    """`scripted_defend_commander` in the contract's orders: "hold X" with urgency 0.5, and "take X" with urgency
    1 in a counterattack, with no watch."""
    return lambda obs: _defend_orders(tables, obs, True)


def scripted_of(side: Side, sim: SimMap, tables: AttackTables, *, contract: bool = False) -> Any:
    """The scripted commander of `side`: the benchmark and the warm-start source."""
    if side == "attack":
        return scripted_commander(sim, tables=tables, contract=contract)
    return contract_defend_commander(tables) if contract else scripted_defend_commander(tables)


def _load(paths: tuple[str, ...]) -> dict[str, SimMap]:
    from mapgen.sim.hullroutes import with_hull_links  # noqa: PLC0415 - heavy import, only a level-2 run needs it
    from mapgen.sim.map import sim_cache_dir  # noqa: PLC0415
    from mapgen.sim.screen import load_sim_map  # noqa: PLC0415

    maps: dict[str, SimMap] = {}
    for p in paths:
        sim = load_sim_map(Path(p))
        # A corpus folder holds `models/`, so the props block the hull; player clip blocks it too.
        models = Path(p).parent.parent
        mesh = sim.collision_mesh(models if (models / "models").is_dir() else None, player_clip=True)
        maps[Path(p).stem] = with_hull_links(sim, mesh, sim_cache_dir())
    return maps


def _stock_paths(corpus: Path) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The training and the hold-out map files of the calibration's split of the stock maps."""
    from mapgen.sim.calibrate import LEFT_OUT_MAPS  # noqa: PLC0415
    from mapgen.sim.regions import STOCK_MAPS, held_out_maps  # noqa: PLC0415

    names = [n for n in sorted(STOCK_MAPS) if n not in LEFT_OUT_MAPS]
    held = held_out_maps(names)
    return (
        tuple(str(corpus / n / f"{n}.bsp") for n in names if n not in held),
        tuple(str(corpus / n / f"{n}.bsp") for n in names if n in held),
    )


def _decide(  # noqa: PLR0917
    net: Net, params: Any, tables: AttackTables, limit: float, obs: CommanderObs, key: Any, explore: bool
) -> tuple[Orders, Any, Any, Any, Any, Any, Masks]:
    tokens, context = features(obs, limit)
    masks = masks_of(tables, obs.stage)
    logits, value = net.apply(params, tokens, context, obs.alive, masks)
    actions = sample(key, logits) if explore else greedy(logits)
    return (
        decode_orders(actions, tables, obs.stage, contract=net.contract),
        actions,
        log_prob(logits, actions),
        value,
        tokens,
        context,
        masks,
    )


_decide_jit = jax.jit(_decide, static_argnames=("net", "limit", "explore"))


def commander_of(net: Net, params: Any, tables: AttackTables, limit: float) -> Any:
    """The greedy commander of a network on a map, as a `CommanderPolicy`."""

    def policy(obs: CommanderObs) -> Orders:
        orders: Orders = _decide_jit(net, params, tables, limit, obs, jax.random.key(0), False)[0]
        return orders

    return policy


class _Recorder:
    """A commander that remembers what it saw and chose, for the update."""

    def __init__(  # noqa: PLR0917
        self, net: Net, params: Any, tables: AttackTables, limit: float, key: Any, explore: bool
    ) -> None:
        self.args = (net, params, tables, limit)
        self.key, self.explore = key, explore
        self.calls: list[tuple[Any, ...]] = []
        self.stages: list[Any] = []
        self.alive: list[Any] = []

    def __call__(self, obs: CommanderObs) -> Orders:
        key = jax.random.fold_in(self.key, len(self.calls))
        orders: Orders
        orders, actions, logp, value, tokens, context, masks = _decide_jit(*self.args, obs, key, self.explore)
        self.calls.append((tokens, context, masks.area, masks.route, actions, logp, value))
        self.stages.append(obs.stage)
        self.alive.append(obs.alive)
        return orders


def _spirit(stage: int, fraction: float) -> float:
    """The weight of the team's reward: 0.2 to 1.0 over the first two stages, then 1.0."""
    if stage >= 2:
        return 1.0
    return float(SPIRIT_START + (1.0 - SPIRIT_START) * (stage + min(max(fraction, 0.0), 1.0)) / 2.0)


def _play(
    env: Level2Env,
    recorder: _Recorder,
    opponent: Any,
    spirit: float,
    limit: float,
) -> _Rollout:
    """One rollout of the learner's side of `env` against `opponent` (a commander policy of the other side)."""
    side = env.config.learner
    team: list[np.ndarray[Any, Any]] = []
    seconds: list[float] = []
    began = env.time
    while not env.done and env.time < limit - 1e-6:
        calls = len(recorder.calls)
        env.step(recorder, opponent)
        if len(recorder.calls) > calls:
            if seconds:
                seconds[-1] = env.time - began
            team.append(np.zeros((env.config.rounds, len(env._players(side)))))
            seconds.append(0.0)
            began = env.time - 1.0
        if team:
            team[-1] += env.spirit_credit(spirit, side)
    if seconds:
        seconds[-1] = max(env.time - began, 1.0)
    count = len(recorder.calls)
    players = len(env._players(side))
    final = np.zeros((env.config.rounds, players))
    if not env.done and count:
        # The cut is not the end of the round: the last state is valued by the network.
        final = np.asarray(_decide_jit(*recorder.args, env.observation(side), recorder.key, False)[3])
    stack = [np.stack([np.asarray(c[k]) for c in recorder.calls]) for k in range(7)]
    tokens, context, mask_area, mask_route, actions, logp, value = stack
    blend = np.stack(team)
    done = np.asarray(env.batch.state["stages_done"], np.float64)
    objectives = max(env._objectives, 1)
    won = float(np.mean(done >= objectives)) if env._objectives else 0.0
    return _Rollout(
        tokens,
        context,
        np.stack([np.asarray(a) for a in recorder.alive]),
        mask_area,
        mask_route,
        actions,
        logp,
        value,
        np.stack([np.asarray(s) for s in recorder.stages]),
        blend,
        np.asarray(seconds[:count], np.float64),
        final,
        {"return": float(blend.sum(axis=0).mean()), "objectives": float(done.mean()), "win_rate": won},
    )


class Level2Environment:
    """A `StageEnvironment` for one level-2 stage."""

    def __init__(self, config: TrainConfig, run_dir: Path, index: int) -> None:
        self.config, self.run_dir, self.index = config, run_dir, index
        if config.corpus is not None and not (config.level2_train_maps or config.level2_holdout_maps):
            train, hold = _stock_paths(Path(config.corpus))
        else:
            train, hold = config.level2_train_maps, config.level2_holdout_maps
        if not train or not hold:
            raise TrainerError(
                "a level-2 run needs training maps and hold-out maps (level2_train_maps, level2_holdout_maps)"
            )
        names = {Path(p).stem for p in train} & {Path(p).stem for p in hold}
        if names:
            raise TrainerError(f"a hold-out map is also a training map: {sorted(names)}")
        if config.level2_attackers != config.level2_defenders:
            raise TrainerError("one model plays both sides: level2_attackers and level2_defenders must be equal")
        self._paths = (train, hold)
        self._maps: tuple[dict[str, SimMap], dict[str, SimMap]] | None = None
        self.stage = LEVEL2_STAGES[index]
        self.env = Level2Config(
            stage=self.stage,
            attackers=config.level2_attackers,
            defenders=config.level2_defenders,
            rounds=config.level2_rounds,
            time_limit=config.level2_seconds,
            contract=config.level2_contract,
        )
        self.net = Net(width=config.hidden, contract=self.env.contract)
        self.base = jax.random.key(config.seed + 3)
        self.optimizer = optax.chain(
            optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.ppo_learning_rate)
        )
        self._update = jax.jit(self._update_fn)
        self._exam_p99 = 0.0

    # -- maps

    def maps(self) -> tuple[dict[str, SimMap], dict[str, SimMap]]:
        if self._maps is None:
            self._maps = (_load(self._paths[0]), _load(self._paths[1]))
        return self._maps

    def _init(self) -> Any:
        masks = Masks(jnp.ones((1, 9), bool), jnp.ones((1, 9), bool))
        return self.net.init(
            jax.random.key(self.config.seed),
            jnp.zeros((1, 2, TOKEN + (KIT_WIDTH if self.env.kit_stats else 0))),
            jnp.zeros((1, CONTEXT)),
            jnp.ones((1, 2), bool),
            masks,
        )

    # -- the warm start

    def _scripted_data(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """The scripted commander's decisions on scripted rounds of the training maps: training and held-back parts."""
        c = self.config
        train, _ = self.maps()
        names = sorted(train)
        rows: list[dict[str, Any]] = []
        for i in range(c.bc_episodes):
            sim = train[names[i % len(names)]]
            side: Side = SIDES[(i // len(names)) % 2]
            other: Side = "defend" if side == "attack" else "attack"
            config = replace(self.env, learner=side, opponent_commanded=True)
            env = Level2Env(sim, config, c.seed + i)
            tables = env.tables
            contract = self.env.contract
            scripted = scripted_of(side, sim, tables, contract=contract)
            opponent = scripted_of(other, sim, tables, contract=contract)
            seen: list[tuple[Any, ...]] = []

            def recording(
                obs: CommanderObs, scripted: Any = scripted, tables: Any = tables, seen: Any = seen
            ) -> Orders:
                orders: Orders = scripted(obs)
                tokens, context = features(obs, self.env.time_limit or 0.0)
                masks = masks_of(tables, obs.stage)
                seen.append(
                    (tokens, context, obs.alive, masks.area, masks.route, encode_orders(orders, tables, obs.stage))
                )
                return orders

            limit = self.env.time_limit or 0.0
            while not env.done and env.time < limit - 1e-6:
                env.step(recording, opponent)
            rows.append(
                {
                    k: np.concatenate([np.asarray(s[j]) for s in seen])
                    for j, k in enumerate(("tokens", "context", "alive", "mask_area", "mask_route", "target"))
                }
            )
        data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        count = len(data["tokens"])
        held = max(1, int(count * HELD_BACK))
        order = np.random.default_rng(c.seed).permutation(count)
        return ({k: v[order[held:]] for k, v in data.items()}, {k: v[order[:held]] for k, v in data.items()})

    def _warm_ratio(self, params: Any) -> float:
        """The cloned commander's measure over the scripted commander's on the training maps, against the
        scripted defenders (the objectives per round, or the lives ratio on a stage with no objective). 1 when
        the scripted commander scores nothing."""
        train, _ = self.maps()
        limit = float(self.env.time_limit or 0.0)
        cell = ("mid", "mid", level2exam.centre_settings(self.env.settings))
        seed = self.config.exam_seed
        learned = scripted = 0.0
        for name in sorted(train):
            sim = train[name]
            tables = Level2Env(sim, self.env, 0).tables
            net = commander_of(self.net, params, tables, limit)
            learned += level2exam.play_cell(sim, self.env, net, cell, seed)["measure"]
            benchmark = scripted_commander(sim, tables=tables, contract=self.env.contract)
            scripted += level2exam.play_cell(sim, self.env, benchmark, cell, seed)["measure"]
        return learned / scripted if scripted > 0.0 else 1.0

    def _clone(self, params: Any) -> Any:
        c = self.config
        fit, held = self._scripted_data()
        optimizer = optax.adam(c.learning_rate)
        opt_state = optimizer.init(params)

        def loss(p: Any, d: Any) -> Any:
            logits, _ = self.net.apply(p, d["tokens"], d["context"], d["alive"], Masks(d["mask_area"], d["mask_route"]))
            return clone_loss(logits, d["target"], d["alive"].astype(jnp.float32))

        grad = jax.jit(jax.value_and_grad(loss))
        measure = jax.jit(loss)
        held_batch = {k: jnp.asarray(v) for k, v in held.items()}
        rng = np.random.default_rng(c.seed + 1)
        best, best_params, waited = math.inf, params, 0
        for step in range(c.bc_steps):
            pick = rng.integers(0, len(fit["tokens"]), min(c.bc_batch, len(fit["tokens"])))
            _, grads = grad(params, {k: jnp.asarray(v[pick]) for k, v in fit.items()})
            updates, opt_state = optimizer.update(grads, opt_state)
            params = optax.apply_updates(params, updates)
            if (step + 1) % CLONE_CHECK and step + 1 < c.bc_steps:
                continue
            now = float(measure(params, held_batch))
            if now < best - 1e-6:
                best, best_params, waited = now, params, 0
            else:
                waited += 1
                if waited >= CLONE_PATIENCE:
                    break
        ratio = self._warm_ratio(best_params)
        self._log(
            {
                "step": 0,
                "stage": self.stage.name,
                "phase": "clone",
                "held_loss": round(best, 6),
                "warm_start_ratio": round(ratio, 6),
            }
        )
        if ratio < c.level2_warm_start_floor:
            raise TrainerError(
                f"the warm start reaches {ratio:.3f} of the scripted commander's result on the training maps, "
                f"under the floor of {c.level2_warm_start_floor}"
            )
        return best_params

    # -- the StageEnvironment protocol

    def start(self, checkpoint: bytes | None) -> _State:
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
                    return _State(loaded["params"], loaded["resume"]["opt_state"], int(loaded["resume"]["iteration"]))
                params = serialization.from_bytes({"params": params, "resume": saved["resume"]}, checkpoint)["params"]
            else:
                params = serialization.from_bytes(params, checkpoint)
        elif self.index == 0:
            params = self._clone(params)
        return _State(params, self.optimizer.init(params), 0)

    def _log(self, row: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, sort_keys=True) + "\n")

    def _update_fn(self, params: Any, opt_state: Any, batch: Any) -> tuple[Any, Any, Any]:
        c = self.config

        def objective(p: Any) -> Any:
            return ppo_loss(
                self.net,
                p,
                batch,
                clip=c.clip_epsilon,
                value_coef=c.value_coef,
                entropy_coef=c.entropy_coef,
                value_clip=c.value_clip,
            )

        (_, stats), grads = jax.value_and_grad(objective, has_aux=True)(params)
        updates, new_state = self.optimizer.update(grads, opt_state)
        new_params = optax.apply_updates(params, updates)
        # The KL of the parameters this epoch starts from: past the target, the epoch is skipped.
        stopped = jnp.asarray(False) if c.target_kl is None else stats["approx_kl"] > c.target_kl
        new_params = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_params, params)
        new_state = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_state, opt_state)
        stats = {**stats, "grad_norm": optax.global_norm(grads), "updated": 1.0 - stopped.astype(jnp.float32)}
        return new_params, new_state, stats

    def _draw(self, step: int, i: int, salt: int) -> float:
        return float(np.random.default_rng(np.random.SeedSequence([self.config.seed, step, i, salt])).random())

    def _kind(self, state: _State, step: int, i: int, side: Side) -> str:
        """Who leads the other side, drawn from the mix by the seed: the current model (self-play), a checkpoint
        of the hall of fame, or a fixed benchmark. The attackers' benchmark is the scripted defenders or the
        stock-defender policy, half each; the defenders' is the scripted attack commander."""
        draw = self._draw(step, i, 7)
        if draw < SELF_SHARE:
            return "model"
        if draw < SELF_SHARE + HALL_SHARE and state.hall:
            return "hall"
        if side == "attack" and self._draw(step, i, 10) < STOCK_SHARE:
            return "stock"
        return "scripted"

    def _episode(  # noqa: PLR0917
        self, sim: SimMap, side: Side, seed: int, state: _State, step: int, i: int
    ) -> tuple[Level2Env, Any]:
        """The environment of one rollout (a fresh round, or `MID_SHARE` of the time a scripted round of the
        training map, saved some seconds in) and the opponent's commander (none for the stock defenders)."""
        other: Side = "defend" if side == "attack" else "attack"
        kind = self._kind(state, step, i, side)
        stock = kind == "stock"
        config = replace(self.env, learner=side, opponent_commanded=not stock, stock_defenders=stock)
        probe = Level2Env(sim, config, seed)
        limit = float(self.env.time_limit or 0.0)
        env = probe
        if self._draw(step, i, 9) < MID_SHARE and limit > 2.0:
            scripted = scripted_of(side, sim, probe.tables, contract=self.env.contract)
            foe = None if stock else scripted_of(other, sim, probe.tables, contract=self.env.contract)
            while probe.time < min(start_time(seed, limit), limit) - 1e-6 and not probe.done:
                probe.step(scripted, foe)
            env = Level2Env.from_state(sim, config, probe.save())
        if stock:
            return env, None
        if kind == "model":
            return env, commander_of(self.net, state.params, env.tables, limit)
        if kind == "hall":
            pick = int(
                np.random.default_rng(np.random.SeedSequence([self.config.seed, step, i, 8])).integers(len(state.hall))
            )
            return env, commander_of(self.net, state.hall[pick], env.tables, limit)
        return env, scripted_of(other, sim, env.tables, contract=self.env.contract)

    def step(self, state: _State, step: int) -> _State:
        c = self.config
        train, _ = self.maps()
        names = sorted(train)
        fraction = state.step / max(LEVEL2[self.index].step_cap, 1)
        spirit = _spirit(self.index, fraction)
        key = jax.random.fold_in(self.base, step)
        limit = float(self.env.time_limit or 0.0)
        flat: list[dict[str, Any]] = []
        returns: list[dict[str, float]] = []
        for i in range(c.rollout_episodes):
            sim = train[names[(step * c.rollout_episodes + i) % len(names)]]
            side: Side = SIDES[i % 2]
            seed = c.seed * 100_003 + step * 997 + i
            env, opponent = self._episode(sim, side, seed, state, step, i)
            recorder = _Recorder(self.net, state.params, env.tables, limit, jax.random.fold_in(key, i), True)
            roll = _play(env, recorder, opponent, spirit, limit)
            roll.outcomes["side"] = float(side == "defend")
            if not len(roll.seconds):
                continue
            discount = DISCOUNT_PER_SECOND ** np.repeat(roll.seconds[:, None], self.env.rounds, axis=1)
            adv, target = advantages(roll.reward, roll.value, roll.final, discount, c.gae_lambda)
            t, r = roll.alive.shape[:2]
            rows = t * r
            flat.append(
                {
                    "tokens": roll.tokens.reshape(rows, *roll.tokens.shape[2:]),
                    "context": roll.context.reshape(rows, -1),
                    "alive": roll.alive.reshape(rows, -1),
                    "mask_area": roll.mask_area.reshape(rows, -1),
                    "mask_route": roll.mask_route.reshape(rows, -1),
                    "actions": roll.actions.reshape(rows, roll.actions.shape[2], -1),
                    "logp": roll.logp.reshape(rows, -1),
                    "value": roll.value.reshape(rows, -1),
                    "advantage": adv.reshape(rows, -1),
                    "target": target.reshape(rows, -1),
                }
            )
            returns.append(roll.outcomes)
        if not flat:
            return _State(state.params, state.opt_state, state.step + 1, state.hall)
        batch = {k: jnp.asarray(np.concatenate([f[k] for f in flat])) for k in flat[0]}
        mean, std = batch["advantage"].mean(), batch["advantage"].std()
        batch["advantage"] = (batch["advantage"] - mean) / (std + 1e-6)
        params, opt_state, stats = state.params, state.opt_state, {}
        epochs = 0
        for _ in range(c.ppo_epochs):
            params, opt_state, stats = self._update(params, opt_state, batch)
            if not float(stats["updated"]):
                break
            epochs += 1
        actions = np.asarray(batch["actions"])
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
                "epochs": epochs,
                "defend_share": round(float(np.mean([r["side"] for r in returns])), 6),
                "groups_mean": round(float(np.mean([len(set(row)) for row in actions[:, :, 0].tolist()])), 6),
                "sync_share": round(float(np.mean(actions[:, :, 5] > 0)), 6),
                "utility_share": round(float(np.mean(actions[:, :, 6] > 0)), 6),
            }
        )
        hall = state.hall
        if (state.step + 1) % HALL_EVERY == 0:
            hall = (*hall, params)
        return _State(params, opt_state, state.step + 1, hall)

    def fingerprint(self, state: _State) -> dict[str, Any]:
        """What this stage's checkpoint was trained against, for the sidecar `CurriculumTrainer` writes."""
        return fingerprint.level2_fingerprint(self.env, state.params)

    def save(self, state: _State) -> bytes:
        resume = {"stage": self.stage.name, "opt_state": state.opt_state, "iteration": state.step}
        return bytes(serialization.to_bytes({"params": state.params, "resume": resume}))

    # -- the exam

    def _inference_ms(self, params: Any, sim: SimMap) -> float:
        """p99 of the commander's call on the exam's team, as milliseconds per tick (it runs once a second)."""
        env = Level2Env(sim, self.env, 0)
        policy = commander_of(self.net, params, env.tables, float(self.env.time_limit or 0.0))
        obs = env.observation()
        np.asarray(policy(obs).group)
        samples = []
        for _ in range(TIMING_REPEATS):
            start = time.perf_counter()
            np.asarray(policy(obs).group)
            samples.append((time.perf_counter() - start) * 1000.0)
        return float(np.percentile(samples, 99)) * LEVEL_RATES["L2"] / TICK_RATE

    def _defend_exam(self, params: Any, hold: dict[str, SimMap]) -> None:
        """The policy's defenders against the scripted attackers, next to the scripted defenders."""
        c = self.config
        limit = float(c.level2_exam_seconds)

        def tables(sim: SimMap) -> AttackTables:
            return Level2Env(sim, self.env, 0).tables

        report = level2exam.run_defend(
            lambda sim: commander_of(self.net, params, tables(sim), limit),
            lambda sim: scripted_of("defend", sim, tables(sim), contract=self.env.contract),
            lambda sim: scripted_commander(sim, tables=tables(sim), contract=self.env.contract),
            maps=hold,
            stage_index=self.index,
            rounds=c.level2_exam_rounds,
            seconds=c.level2_exam_seconds,
            seed=c.exam_seed,
            config=replace(self.env, attackers=c.level2_attackers, defenders=c.level2_defenders),
        )
        level2exam.write_defend(report, self.run_dir)

    def exam(self, state: _State) -> dict[str, Any]:
        _, hold = self.maps()
        c = self.config
        p99 = self._inference_ms(state.params, hold[sorted(hold)[0]])
        limit = float(self.env.time_limit or 0.0)
        report = level2exam.run(
            None,
            policy_for=lambda sim: commander_of(self.net, state.params, Level2Env(sim, self.env, 0).tables, limit),
            maps=hold,
            inference_p99_ms=p99,
            stage_index=self.index,
            rounds=c.level2_exam_rounds,
            seconds=c.level2_exam_seconds,
            seed=c.exam_seed,
            config=replace(self.env, attackers=c.level2_attackers, defenders=c.level2_defenders),
        )
        level2exam.write(report, self.run_dir)
        if self.stage.features.objectives != "none":
            self._defend_exam(state.params, hold)
        name = "objective_success" if self.stage.features.objectives != "none" else "lives_ratio"
        summary = {
            who: {
                name: round(level2exam.mean_cross(report["results"][who]), 6),
                "win_rate": round(
                    float(
                        np.mean([v["win_rate"] for n, v in report["results"][who].items() if n.startswith("cross/")])
                    ),
                    6,
                ),
            }
            for who in ("policy", "benchmark")
        }
        return {
            "holdout": {"policy": summary["policy"], "scripted": summary["benchmark"]},
            "rules": report["rules"],
            "passed_exam": report["passed"],
        }


__all__ = ["LEVEL2", "Level2Environment", "commander_of"]
