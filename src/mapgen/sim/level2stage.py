"""The level-2 stages in the curriculum trainer (`mapgen.sim.curriculum_trainer`): the learned attack commander.

Training has two parts. The first stage starts with a behaviour-cloning warm start: the network copies the
scripted attack commander (`mapgen.sim.level2env.scripted_commander`, written in the order vocabulary of
`mapgen.sim.level2policy`) on scripted rounds of the training maps, with the knobs and settings sampled as in
training, and stops when the loss on a held-back tenth of the decisions stops falling. Every stage then trains
with PPO against the scripted defenders over the frozen level-1 skills (the scripted skills of the environment
until a trained checkpoint of level 1 is plugged in there), each stage starting from the best checkpoint of the
one before it.

The reward is the environment's: outcomes only (objectives, the round, lives). The team-spirit ramp blends it
for each attacker: tau times the team's reward plus (1 - tau) times that attacker's own, which is its lives lost.
tau is 0.2 at the start of the first stage, 1.0 at the end of the second and 1.0 after that.

The exam of a stage with an objective is `mapgen.sim.level2exam` on the hold-out maps, written to
`exams/level2_exam.json` of the run folder. The first stage has no objective: its exam is the return of the
hold-out rounds (lives only), against the scripted commander, written to `exams/level2_return_exam.json`. The
hold-out maps are never loaded for training: a map named in both lists is an error.

`metrics.jsonl` of the run folder gets one line per PPO update. A checkpoint holds the network weights only.
Every draw is a function of the seed and the step, so a run gives the same checkpoints each time.
"""

from __future__ import annotations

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

from mapgen.analyze.output import dumps
from mapgen.sim import level2exam
from mapgen.sim.curriculum import ExamRule, StageDeclaration, StageMetric
from mapgen.sim.inferbench import LEVEL_RATES, TICK_RATE
from mapgen.sim.jaxscripted import AttackTables
from mapgen.sim.level2env import (
    LEVEL2_STAGES,
    CommanderObs,
    Level2Config,
    Level2Env,
    Orders,
    scripted_commander,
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

DISCOUNT_PER_SECOND: Final = 0.995
SPIRIT_START: Final = 0.2
HELD_BACK: Final = 0.1
CLONE_PATIENCE: Final = 3
CLONE_CHECK: Final = 10
TIMING_REPEATS: Final = 20
_FIELDS: Final = ("position", "command", "policy_value", "policy_top_actions", "policy_entropy", "objective_state")

_RETURN: Final = StageMetric("return", "Return (lives)", "higher")
_SUCCESS: Final = StageMetric("objective_success", "Objectives taken", "higher")
_WIN: Final = StageMetric("win_rate", "Round win rate", "higher")


def _declare(index: int, name: str, starts_from: str | None) -> StageDeclaration:
    objective = LEVEL2_STAGES[index].features.objectives != "none"
    metrics = (_SUCCESS, _WIN) if objective else (_RETURN,)
    rules = (ExamRule("objective_success", "scripted", 0.0),) if objective else (ExamRule("return", "scripted", 0.0),)
    return StageDeclaration(LEVEL2_STAGES[index], 2, metrics, rules, _FIELDS, starts_from=starts_from)


LEVEL2: Final[tuple[StageDeclaration, ...]] = tuple(
    _declare(i, s.name, None if i == 0 else LEVEL2_STAGES[i - 1].name) for i, s in enumerate(LEVEL2_STAGES)
)


@dataclass
class _State:
    params: Any
    opt_state: Any
    step: int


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


def _load(paths: tuple[str, ...]) -> dict[str, SimMap]:
    from mapgen.sim.screen import load_sim_map  # noqa: PLC0415 - heavy import, only a level-2 run needs it

    maps: dict[str, SimMap] = {}
    for p in paths:
        maps[Path(p).stem] = load_sim_map(Path(p))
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
    return decode_orders(actions, tables, obs.stage), actions, log_prob(logits, actions), value, tokens, context, masks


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


def _play(  # noqa: PLR0917
    sim_map: SimMap, config: Level2Config, recorder: _Recorder, seed: int, spirit: float, limit: float
) -> _Rollout:
    env = Level2Env(sim_map, config, seed)
    players = env._players()
    life = config.reward.life
    team: list[np.ndarray[Any, Any]] = []
    own: list[np.ndarray[Any, Any]] = []
    seconds: list[float] = []
    began = 0.0
    while not env.done and env.time < limit - 1e-6:
        before = np.asarray(env.batch.state["alive"])[:, players]
        calls = len(recorder.calls)
        reward = env.step(recorder)
        after = np.asarray(env.batch.state["alive"])[:, players]
        if len(recorder.calls) > calls:
            if seconds:
                seconds[-1] = env.time - began
            team.append(np.zeros(config.rounds))
            own.append(np.zeros((config.rounds, len(players))))
            seconds.append(0.0)
            began = env.time - 1.0
        team[-1] += reward.attack
        own[-1] -= life * (before & ~after)
    if seconds:
        seconds[-1] = max(env.time - began, 1.0)
    count = len(recorder.calls)
    final = np.zeros((config.rounds, len(players)))
    if not env.done and count:
        # The cut is not the end of the round: the last state is valued by the network.
        final = np.asarray(_decide_jit(*recorder.args, env.observation(), recorder.key, False)[3])
    stack = [np.stack([np.asarray(c[k]) for c in recorder.calls]) for k in range(7)]
    tokens, context, mask_area, mask_route, actions, logp, value = stack
    blend = spirit * np.stack(team)[:, :, None] + (1.0 - spirit) * np.stack(own)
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
        self._paths = (train, hold)
        self._maps: tuple[dict[str, SimMap], dict[str, SimMap]] | None = None
        self.net = Net(width=config.hidden)
        self.stage = LEVEL2_STAGES[index]
        self.env = Level2Config(
            stage=self.stage,
            attackers=config.level2_attackers,
            defenders=config.level2_defenders,
            rounds=config.level2_rounds,
            time_limit=config.level2_seconds,
        )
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
            jnp.zeros((1, 2, TOKEN)),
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
            scripted = scripted_commander(sim)
            env = Level2Env(sim, self.env, c.seed + i)
            tables = env.tables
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

            env.play(recording, seconds=self.env.time_limit)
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
        self._log({"step": 0, "stage": self.stage.name, "phase": "clone", "held_loss": round(best, 6)})
        return best_params

    # -- the StageEnvironment protocol

    def start(self, checkpoint: bytes | None) -> _State:
        params = self._init()
        if checkpoint is not None:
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
                self.net, p, batch, clip=c.clip_epsilon, value_coef=c.value_coef, entropy_coef=c.entropy_coef
            )

        (_, stats), grads = jax.value_and_grad(objective, has_aux=True)(params)
        updates, opt_state = self.optimizer.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, stats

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
            tables = Level2Env(sim, self.env, 0).tables
            recorder = _Recorder(self.net, state.params, tables, limit, jax.random.fold_in(key, i), True)
            seed = c.seed * 100_003 + step * 997 + i
            roll = _play(sim, self.env, recorder, seed, spirit, limit)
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
                    "advantage": adv.reshape(rows, -1),
                    "target": target.reshape(rows, -1),
                }
            )
            returns.append(roll.outcomes)
        if not flat:
            return _State(state.params, state.opt_state, state.step + 1)
        batch = {k: jnp.asarray(np.concatenate([f[k] for f in flat])) for k in flat[0]}
        mean, std = batch["advantage"].mean(), batch["advantage"].std()
        batch["advantage"] = (batch["advantage"] - mean) / (std + 1e-6)
        params, opt_state, stats = state.params, state.opt_state, {}
        for _ in range(c.ppo_epochs):
            params, opt_state, stats = self._update(params, opt_state, batch)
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
                "groups_mean": round(float(np.mean([len(set(row)) for row in actions[:, :, 0].tolist()])), 6),
                "sync_share": round(float(np.mean(actions[:, :, 5] > 0)), 6),
                "utility_share": round(float(np.mean(actions[:, :, 6] > 0)), 6),
            }
        )
        return _State(params, opt_state, state.step + 1)

    def save(self, state: _State) -> bytes:
        return bytes(serialization.to_bytes(state.params))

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

    def _return_exam(self, params: Any, hold: dict[str, SimMap]) -> dict[str, Any]:
        """The first stage has no objective: the return of the hold-out rounds (lives only), policy and scripted."""
        out: dict[str, list[float]] = {"policy": [], "scripted": []}
        limit = float(self.env.time_limit or 0.0)
        for name in sorted(hold):
            sim = hold[name]
            tables = Level2Env(sim, self.env, 0).tables
            for who, commander in (
                ("policy", commander_of(self.net, params, tables, limit)),
                ("scripted", scripted_commander(sim)),
            ):
                env = Level2Env(sim, self.env, self.config.exam_seed)
                total = np.zeros(self.env.rounds)
                while not env.done and env.time < limit - 1e-6:
                    total += env.step(commander).attack
                out[who].append(float(total.mean()))
        result = {who: {"return": round(float(np.mean(v)), 6)} for who, v in out.items()}
        path = self.run_dir / "exams" / "level2_return_exam.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            dumps(
                {
                    "schema": "level2_return_exam",
                    "schema_version": 1,
                    "stage": self.stage.name,
                    "maps": sorted(hold),
                    "results": result,
                }
            )
        )
        return {"holdout": result}

    def exam(self, state: _State) -> dict[str, Any]:
        _, hold = self.maps()
        if self.stage.features.objectives == "none":
            return self._return_exam(state.params, hold)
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
        summary = {
            who: {
                "objective_success": round(level2exam.mean_cross(report["results"][who]), 6),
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
