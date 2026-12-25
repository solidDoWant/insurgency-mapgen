"""A play in one call (`mapgen.sim.level1loop`) against the same play step by step on the host: the same keys must give
the same orders, the same memory and the same end."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import explosives, level1trainer
from mapgen.sim.enemyevents import DEATH, HIT
from mapgen.sim.explosive_use import C4
from mapgen.sim.jaxexplosives import LYING, NO_CHARGE
from mapgen.sim.level0hook import scripted_level0
from mapgen.sim.level1cache import cache_sites
from mapgen.sim.level1env import CUT_COLUMNS, LEARNER_TEAM, OPPONENT_TEAM, Level0Plug, Level1Env, sample_episode
from mapgen.sim.level1exam import Task, cache_round, give_orders, opponent_policy, scripted_benchmark
from mapgen.sim.level1learned import critic_input, network_input
from mapgen.sim.level1loop import Keep, play_whole
from mapgen.sim.level1players import Network
from mapgen.sim.level1policy import CompiledPolicy, ScriptedLevel1Policy
from mapgen.sim.level1run import settings_of, stage_mappings
from mapgen.sim.trainer import read_config
from tests.sim.support import load_world
from tests.sim.test_final_configs import BSP, MESH, TRAINER

# The numbers that go into the network and come out of it, which the compiled program may round otherwise than the
# step by step play: XLA turns a division by a constant into a product and fuses across rules. Everything else (orders,
# chosen rows, state, memory) is equal to the byte.
# `log_prob` is a sum over the heads, of which the last bit at the size of 10 is 1e-6: two of them.
ROUNDING = dict.fromkeys(("row.flat", "row.critic", "row.value"), 1e-6) | {"row.log_prob": 2e-6}


def _differences(name: str, want: Any, got: Any) -> dict[str, float]:
    """The entries that differ, each with the largest difference (inf: another shape or type, or only in one)."""
    found: dict[str, float] = {}
    for key in want.keys() | got.keys():
        a, b = (np.asarray(t[key]) if key in t else None for t in (want, got))
        if a is None or b is None or a.dtype != b.dtype or a.shape != b.shape:
            found[f"{name}.{key}"] = np.inf
        elif a.tobytes() != b.tobytes():
            same = np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
            found[f"{name}.{key}"] = 0.0 if same else float(np.nanmax(np.abs(a.astype(float) - b.astype(float))))
    return found


def _params(net: Any, env: Level1Env) -> Any:
    obs = env.observation()
    return net.init(jax.random.key(3), obs.area_features, obs.area_mask, network_input(obs), critic_input(obs))


class Play(NamedTuple):
    """One comparison: a game, who plays it and what has to happen in it for the comparison to mean something."""

    stage: int  # of trainer/level1.yaml
    bots: int
    seconds: float
    goals: tuple[str, str]  # of the learners' team and of the other one
    network: bool  # the learners play the network; else the script
    must: tuple[str, ...]
    cache: bool = False
    supply: bool = False
    team_critic: bool = False
    level0: bool = False
    c4: bool = False  # off in every stage of the curriculum
    # Server settings set on top of the episode's draw: (field of `GameSettings`, value).
    settings: tuple[tuple[str, float], ...] = ()


PLAYS = {
    "network": Play(3, 2, 6.0, ("take", "hold"), True, ("deaths", "critic"), team_critic=True),
    "cache": Play(
        1,
        6,
        60.0,
        ("take", "hold"),
        False,
        ("deaths", "hits", "sounds", "items", "lying", "charges", "flight"),
        cache=True,
        c4=True,
    ),
    "supply": Play(2, 4, 40.0, ("move", "hold"), False, ("resupplied", "items"), supply=True),
    "level0": Play(0, 2, 6.0, ("take", "hold"), True, ("level0",), level0=True),
}
# A server that runs other values than the default: both ways to play must take them from the same place.
PLAYS["settings"] = PLAYS["cache"]._replace(
    settings=(("preround_time", 2.0), ("spawn_protect_time", 4.0), ("friendly_fire_damage", 1.0))
)


@dataclass(frozen=True)
class _DecideCharge:
    """The decisions of `inner`; with them every bot throws its charge at an area in reach or plants it, and sets it
    off after `FUSE` decisions of the play."""

    inner: Any

    def __call__(self, inputs: Any, state: Any, obs: Any, call: Any) -> tuple[Any, Any, Any]:
        action, state, _row = self.inner(inputs, state, obs, call)
        reach = obs.charge_reach[..., :-1] & obs.area_mask
        carries = (obs.explosives_held[..., C4] > 0) & obs.alive
        throws = carries & reach.any(axis=-1)
        where = jnp.take_along_axis(jnp.asarray(obs.area_ids), reach.argmax(axis=-1)[..., None], axis=-1)[..., 0]
        orders = action.orders._replace(
            throw_kind=jnp.where(throws, C4, -1).astype(jnp.int32),
            throw_area=jnp.where(throws, where, -1).astype(jnp.int32),
            plant=carries & ~throws,
            detonate=obs.own_charge & (call > FUSE),
            throw_only=jnp.ones_like(carries),
        )
        # Whom the script's run from a lying charge moves (`chargeuse.charge_flight`), so that both plays show it.
        return action._replace(orders=orders), state, _Flees(state["to"])


class _Flees(NamedTuple):
    """What the script's decisions keep of each: `critic` is None, as of every script."""

    flees: Any
    critic: Any = None


FUSE = 25


class _LaysCharges(CompiledPolicy):
    def __init__(self, inner: CompiledPolicy) -> None:
        self._inner = inner

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        decide, inputs, state = self._inner.compiled(bots)
        return _DecideCharge(decide), inputs, state


def _only_charges(env: Level1Env) -> None:
    """One charge and no other explosive for every learner."""
    own = env.batch.hook_state[env.batch.hooks.index(env._explosives)]
    for state, name in ((own, "count"), (env.batch.state, "explosive_count")):
        held = np.array(state[name])
        held[:, env._team_players(LEARNER_TEAM)] = np.arange(held.shape[-1]) == C4
        state[name] = held


def _lay_ahead(env: Level1Env) -> None:
    """A charge of the first opponent lies ahead of the first learner, for the script to run from."""
    learner, enemy = (env._team_players(team)[0] for team in (LEARNER_TEAM, OPPONENT_TEAM))
    core = env.batch.state
    yaw = np.asarray(core["view_yaw"])[:, learner]
    ahead = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
    own = env.batch.hook_state[env.batch.hooks.index(env._explosives)]
    values = (
        ("charge_state", LYING),
        ("charge_at", np.asarray(core["positions"])[:, learner] + 100.0 * ahead),
        ("charge_area", np.asarray(core["area_index"])[:, learner]),
    )
    for name, value in values:
        held = np.array(own[name])
        held[:, enemy] = value
        own[name] = held


class Game(NamedTuple):
    """How to make the environment of a play, and its policies."""

    made: Callable[[], Level1Env]
    policies: Callable[[Level1Env], dict[int, Any]]


class Steps(NamedTuple):
    """A play step by step: what `Level1Env.step` gave, what the learners' policy kept and the state after each
    decision, the environment at its end and the kinds of event that happened."""

    infos: list[Any]
    rows: list[Any]
    frames: list[dict[str, Any]]
    env: Level1Env
    seen: set[str]


def _entries(env: Level1Env) -> dict[str, str | int]:
    """The entries of the state that a play can keep after each decision, and where each is. A name that is in two
    places counts for the first; the end of the play compares both."""
    states = ("memory", env.remembers), ("core", env.batch.state), *enumerate(env.batch.hook_state)
    entries: dict[str, str | int] = {}
    for where, state in states:
        for name in state:
            entries.setdefault(name, where)
    return entries


def _frame(env: Level1Env) -> dict[str, Any]:
    held = {"memory": env.remembers, "core": env.batch.state}
    return {
        name: np.array((held[where] if isinstance(where, str) else env.batch.hook_state[where])[name])
        for name, where in _entries(env).items()
    }


def _happened(env: Level1Env, before: dict[str, Any], now: dict[str, Any], seen: set[str]) -> None:
    """Adds the events that a decision of a step by step play shows."""
    if np.asarray(env.death_counts).any():
        seen.add("deaths")
    for team in (LEARNER_TEAM, OPPONENT_TEAM):
        at, was = now[f"event.{team}.at"], before[f"event.{team}.at"]
        # A hit that somebody noticed on an enemy who lived on.
        if ((at[..., HIT] > was[..., HIT]) & (at[..., HIT] != at[..., DEATH])).any():
            seen.add("hits")
    if "resupplied" in now and now["resupplied"].any():
        seen.add("resupplied")
    if "charge_state" in now and (now["charge_state"] != NO_CHARGE).any():
        seen.add("charges")
    for kind, prefix in (("sounds", "heard."), ("items", "item."), ("lying", "known.")):
        if any(n.startswith(prefix) and now[n].tobytes() != before[n].tobytes() for n in now):
            seen.add(kind)
    if env._level0_hook is not None:
        seen.add("level0")


def game_of(play: Play) -> Game:
    level1, _ = settings_of(stage_mappings(read_config(TRAINER / "level1.yaml").level1)[play.stage])
    small = replace(
        level1,
        learners=play.bots,
        opponents_count=play.bots,
        rounds=2,
        episode_seconds=play.seconds,
        opponents="goals",
        team_critic=play.team_critic,
    )
    if play.c4:
        features = small.stage.features
        explosive = replace(features.explosives, c4=True)
        small = replace(small, stage=replace(small.stage, features=replace(features, explosives=explosive)))
    sim = load_world(BSP)
    tables = explosives.build_tables(sim, MESH)
    area = cache_sites(sim)[0] if play.cache else sorted(a.id for a in sim.areas)[-1]
    first, second = (Task(goal, area, cache=play.cache, supply=play.supply) for goal in play.goals)
    tasks = first, second
    round_map, config = cache_round(sim, small, tasks)
    episode = sample_episode(config, 5, config.learners + config.opponents_count)
    if play.settings:
        changed = replace(episode.settings, **dict(play.settings))
        assert changed != episode.settings
        episode = replace(episode, settings=changed)
    plug = Level0Plug(scripted_level0) if play.level0 else None

    def made() -> Level1Env:
        env = Level1Env(round_map, config, 5, episode=episode, explosive_tables=tables, level0=plug)
        give_orders(env, tasks, 5)
        if play.c4:
            _only_charges(env)
            _lay_ahead(env)
        return env

    key = jax.random.key(11)
    net: Any = level1trainer.default_net(config) if play.network else None
    params: Any = _params(net, made()) if play.network else None

    def policies(env: Level1Env) -> dict[int, Any]:
        mine: Any = scripted_benchmark(env, tasks[0])
        if play.network:
            mine = Network(ScriptedLevel1Policy(env, tasks[0].area), net, params, key)
        elif play.c4:
            mine = _LaysCharges(mine)
        return {LEARNER_TEAM: mine, OPPONENT_TEAM: opponent_policy(env, tasks[1], scripted_benchmark)}

    return Game(made, policies)


def step_by_step(game: Game) -> Steps:
    env = game.made()
    learner, other = game.policies(env).values()
    steps = Steps([], [], [], env, set())
    before = _frame(env)
    while not env.done:
        mine, theirs = learner(env.observation()), other(env.observation(OPPONENT_TEAM))
        steps.rows.append(learner.row)
        steps.infos.append(env.step(mine, theirs))
        steps.frames.append(_frame(env))
        _happened(env, before, steps.frames[-1], steps.seen)
        if isinstance(learner.row, _Flees) and (np.asarray(learner.row.flees) >= 0).any():
            steps.seen.add("flight")
        before = steps.frames[-1]
        if (row := learner.row) and row.critic is not None and row.critic.shape[-1] > CUT_COLUMNS:
            steps.seen.add("critic")
    return steps


def gaps_of(game: Game, steps: Steps) -> dict[str, float]:
    """What the play in one call has otherwise than `steps`: each entry with its largest difference."""
    env, whole = steps.env, game.made()
    keep = Keep(tuple((where, name) for name, where in _entries(whole).items()))
    played = play_whole(whole, game.policies(whole), keep=keep)
    played = jax.tree.map(np.asarray, played)
    assert int(played.played.sum()) == len(steps.infos) > 10
    assert int(played.tick) == int(env.batch.tick)
    found: dict[str, float] = {}
    counts: Counter[str] = Counter()
    for t, info in enumerate(steps.infos):
        there = _differences("info", info._asdict(), {n: v[t] for n, v in played.info._asdict().items()})
        there |= _differences("after", steps.frames[t], {n: v[t] for n, v in played.frames.items()})
        if step := steps.rows[t]:
            now = {n: v[t] for n, v in played.rows._asdict().items() if v is not None}
            there |= _differences("row", {n: v for n, v in step._asdict().items() if v is not None}, now)
        for entry, gap in there.items():
            counts[entry] += 1
            if entry not in found:
                print(f"first at decision {t}: {entry} by {gap}")
            found[entry] = max(found.get(entry, 0.0), gap)
    found |= _differences("memory", env.remembers, whole.remembers)
    found |= _differences("core", env.batch.state, whole.batch.state)
    for i, (want, got) in enumerate(zip(env.batch.hook_state, whole.batch.hook_state, strict=True)):
        found |= _differences(f"hook{i}", want, got)
    print(f"{len(steps.infos)} decisions, deaths {np.asarray(env.death_counts).sum()}, seen {sorted(steps.seen)}")
    print("rounded", {k: (v, counts[k]) for k, v in sorted(found.items()) if v <= ROUNDING.get(k, -1.0)})
    return {k: v for k, v in found.items() if not v <= ROUNDING.get(k, -1.0)}


@pytest.mark.parametrize("name", PLAYS)
def test_a_play_in_one_call_is_the_play_step_by_step(name: str) -> None:
    game = game_of(PLAYS[name])
    steps = step_by_step(game)
    found = gaps_of(game, steps)
    assert not found, "; ".join(f"{k} by {v}" for k, v in sorted(found.items()))
    assert set(PLAYS[name].must) <= steps.seen, steps.seen
