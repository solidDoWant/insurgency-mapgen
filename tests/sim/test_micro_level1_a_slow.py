"""Consolidated micro-tests: level1 a slow."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level1draws, level1env, level1exam, level1trainer
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.jaxresupply import QUICK_COUNT
from mapgen.sim.league import LeagueConfig
from mapgen.sim.level1cache import cache_round, cache_sites
from mapgen.sim.level1env import OPPONENT_TEAM, Action, Level1Config, Level1Env, Observation, drawn_clocks, no_action
from mapgen.sim.level1exam import Task, scripted_benchmark
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.level1trainer import Level1TrainConfig, default_net, load_params, policy_factory, train
from mapgen.sim.settings import ROUND_SERVER, SETTING_RANGES
from tests.sim import test_level1_cache, test_level1_input_fields
from tests.sim.level0_shared import quick_compiles
from tests.sim.test_level1_cache_stage import STAGE, _stage_config
from tests.sim.test_level1env import _config, _region_map, _region_world, _tables

# --- test_level1_blocking ---

RESPAWNS = 2

CONTACT_SLACK = 17.0


@pytest.mark.xdist_group("heavy-sim-files")
def test_two_enemies_walking_at_each_other_stop_at_contact_with_respawns_on() -> None:
    config = Level1Config(stage=LEVEL1[RESPAWNS].stage, learners=1, opponents_count=1, rounds=1, episode_seconds=30.0)
    env = Level1Env(_region_map(), config, 5, explosive_tables=_tables())
    batch = env.batch
    team = batch.team
    mine, theirs = (int(np.flatnonzero(team != OPPONENT_TEAM)[0]), int(np.flatnonzero(team == OPPONENT_TEAM)[0]))
    centers = {a.id: np.array(a.center[:2]) for a in env.sim_map.areas}
    edges = [(e.source, e.target) for e in env.sim_map.edges]
    start, goal = max(edges, key=lambda e: float(np.linalg.norm(centers[e[0]] - centers[e[1]])))
    assert float(np.linalg.norm(centers[start] - centers[goal])) > 4 * HULL_HALF_WIDTH
    mask = np.zeros((1, len(team)), dtype=bool)
    mask[0, [mine, theirs]] = True
    areas = np.zeros((1, len(team)), dtype=np.int64)
    areas[0, mine], areas[0, theirs] = (start, goal)
    batch.place(mask, areas)
    places = np.asarray(batch.state["positions"]).copy()
    places[0, mine] = next(a.center for a in env.sim_map.areas if a.id == start)
    places[0, theirs] = next(a.center for a in env.sim_map.areas if a.id == goal)
    batch.state["positions"] = places
    batch.state["health"] = jnp.full_like(batch.state["health"], 1000000.0)
    assert batch.set_route(0, mine, goal)
    assert batch.set_route(0, theirs, start)
    gaps, sides = ([], [])
    axis = centers[goal] - centers[start]
    for _ in range(120):
        batch.step()
        p = batch.positions[0]
        gaps.append(float(np.linalg.norm(p[mine, :2] - p[theirs, :2])))
        sides.append(float(np.dot(p[theirs, :2] - p[mine, :2], axis)))
    assert np.asarray(batch.state["alive"])[0, [mine, theirs]].all()
    assert min(gaps) >= 2 * HULL_HALF_WIDTH - 0.01
    assert min(gaps) <= 2 * HULL_HALF_WIDTH + CONTACT_SLACK
    assert min(sides) > 0


# --- test_level1_cache_training ---


def _even_games(sim_map: Any, config: Level1Config, *_args: Any, **_kw: Any) -> Any:
    return (np.full(config.rounds, 0.5), np.zeros(config.rounds), np.zeros(config.rounds))


def test_the_stage_trains_and_its_exam_plays_the_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.level1env.CACHE_KIT", ())
    config = _stage_config(1.0, kit=(("frag", 2),))
    training = Level1TrainConfig(
        seed=5, iterations=1, episodes_per_iteration=2, checkpoint_every=1, unguarded_share=1.0, league=LeagueConfig()
    )
    drawn = []
    real = level1trainer.play_recorded

    def recorded(*args: Any, **kw: Any) -> Any:
        drawn.append([t for a in args if isinstance(a, tuple) for t in a if isinstance(t, Task)])
        return real(*args, **kw)

    monkeypatch.setattr(level1trainer, "play_recorded", recorded)
    regions = [_region_world()]
    with quick_compiles():
        train(regions, config, training, tmp_path, tables_for=lambda _m: _tables())
        assert drawn
        assert all((attack.cache and (not guard.guarded) for attack, guard in drawn))
        monkeypatch.setattr(level1exam, "play_group", _even_games)
        monkeypatch.setattr(level1exam, "order_cells", lambda *_args, **_kw: {})
        report = level1exam.run(
            policy_factory(load_params(tmp_path / "checkpoints" / "level1-00001.msgpack"), default_net(config)),
            warm_start=scripted_benchmark,
            regions=regions,
            inference_p99_ms=0.5,
            config=config,
            episodes=2,
            elo_games=2,
            tables_for=lambda _m: _tables(),
        )
    assert report["stage"] == STAGE.name
    assert set(report[level1exam.CACHE_KEY]["rules"]) <= set(report["rules"])
    assert set(report["setup_balance"][regions[0].map_name]) == {"take vs hold"}


# --- test_level1_input_ranges ---


def test_the_clocks_of_training_cover_those_of_level_2() -> None:
    seconds = Level1Config().episode_seconds
    clocks = drawn_clocks(3, 0, 2000, seconds)
    assert clocks.min() - seconds < 0.02 * ROUND_SERVER.round_time
    assert clocks.max() > 0.95 * SETTING_RANGES["round_time"].high >= ROUND_SERVER.round_time
    low = (clocks < ROUND_SERVER.round_time / 3).mean()
    assert 0.15 < low < 0.35
    assert np.array_equal(drawn_clocks(3, 5, 2, seconds), clocks[5:7])


def test_the_attackers_of_a_cache_round_have_the_protection_and_the_resupply_of_level_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(level1env, "sample_settings", lambda _seed, base: base)
    assert Level1TrainConfig().cache_share > 0.0
    site = cache_sites(_region_map())[-1]
    tasks = (Task("take", site, 0.5, cache=True), Task("hold", site, 0.5, cache=True))
    config = _config(0, heads=True, contract=True, area_rows=6, opponents="goals")
    config = replace(config, episode_seconds=30.0)
    sim, config = cache_round(_region_map(), config, tasks)
    with quick_compiles():
        env = Level1Env(sim, config, 5, explosive_tables=_tables())
        held = ROUND_SERVER.spawn_protect_time - ROUND_SERVER.preround_time
        assert np.asarray(env.observation().own_protected).all()
        assert not np.asarray(env.observation(OPPONENT_TEAM).own_protected).any()
        timers = env.batch.hook_state[env.batch.hooks.index(env._resupply)]
        timers["count"] = np.full_like(np.asarray(timers["count"]), QUICK_COUNT)
        timers["last_tick"] = np.zeros_like(np.asarray(timers["last_tick"]))
        env.step(None)
        wait = np.asarray(env.observation().resupply_in)
        assert (wait > 0.9 * ROUND_SERVER.resupply_delay).all()
        assert (wait <= ROUND_SERVER.resupply_delay).all()
        while env.time <= held:
            env.step(None)
    assert not np.asarray(env.observation().own_protected).any()


# --- test_level1_motor ---


@pytest.mark.xdist_group("heavy-sim-files")
def test_without_a_learned_level_0_every_bot_of_both_teams_is_moved_by_the_motor() -> None:
    config = Level1Config(stage=LEVEL1[0].stage, learners=2, opponents_count=2, rounds=1, episode_seconds=30.0)
    env = Level1Env(_region_map(), config, 5, explosive_tables=_tables())
    assert np.asarray(env.batch.state["motor_driven"]).all()
    base = no_action(env.learners)
    idle = Action(*(np.broadcast_to(np.asarray(v), (1, *np.shape(v))) for v in base[:4]))
    for _ in range(3):
        env.step(idle)
    assert not np.isnan(np.asarray(env.batch.state["view"])[0]).any()


# --- test_level1draws ---

SEED = 7

ROUNDS = 64

AGENTS = 32

TICKS = range(0, 640, 64)

SHARES = 10

SIGMAS = 5.0


def _normals(rounds: int, tick: int) -> dict[str, Any]:
    keys = level1draws.round_keys(SEED, rounds)
    record = level1draws.record_draws(keys, tick, tick // 64, agents=AGENTS)
    return {
        "slow": level1draws.slow_errors(keys, tick + 17, team=2, shape=(AGENTS, AGENTS, 3), look_ticks=64),
        "call error": level1draws.call_draws(keys, tick, agents=AGENTS)[:, 2:5],
        "spoken": record.spoken,
        "seen": record.seen,
    }


def _uniforms(rounds: int, tick: int) -> dict[str, Any]:
    keys = level1draws.round_keys(SEED, rounds)
    record = level1draws.record_draws(keys, tick, tick // 64, agents=AGENTS)
    call = level1draws.call_draws(keys, tick, agents=AGENTS)
    return {
        "call chance": call[:, 0],
        "call delay": call[:, 1],
        "mark chance": call[:, 5],
        "glance": record.glance,
        "tracker": level1draws.tracker_draws(keys, tick, team=2, shape=(AGENTS, AGENTS)),
    }


def _many(draws: Any, name: str) -> np.ndarray[Any, Any]:
    return np.concatenate([np.asarray(draws(ROUNDS, tick)[name], np.float64).ravel() for tick in TICKS])


def _check(
    values: np.ndarray[Any, Any], mean: float, variance: float, spread_of_square: float, edges: list[float]
) -> None:
    """The mean, the variance and the share of each of the `SHARES` equally likely parts, within `SIGMAS` standard
    errors of a sample of this size."""
    n = values.size
    assert n > 10000
    assert abs(values.mean() - mean) < SIGMAS * np.sqrt(variance / n)
    assert abs(((values - mean) ** 2).mean() - variance) < SIGMAS * np.sqrt(spread_of_square / n)
    shares = np.bincount(np.searchsorted(edges, values, side="right"), minlength=SHARES) / n
    p = 1.0 / SHARES
    assert np.abs(shares - p).max() < SIGMAS * np.sqrt(p * (1 - p) / n), shares


@pytest.mark.parametrize("name", ["slow", "call error", "spoken", "seen"])
def test_the_errors_are_standard_normals(name: str) -> None:
    edges = [NormalDist().inv_cdf(k / SHARES) for k in range(1, SHARES)]
    for values in (_many(_normals, name), np.random.default_rng(SEED).standard_normal(1000000)):
        _check(values, 0.0, 1.0, 2.0, edges)


@pytest.mark.parametrize("name", ["call chance", "call delay", "mark chance", "glance", "tracker"])
def test_the_chances_are_uniform(name: str) -> None:
    edges = [k / SHARES for k in range(1, SHARES)]
    for values in (_many(_uniforms, name), np.random.default_rng(SEED).random(1000000)):
        assert values.min() >= 0.0
        assert values.max() < 1.0
        _check(values, 0.5, 1 / 12, 1 / 180, edges)


@pytest.mark.parametrize("draws", [_normals, _uniforms])
def test_a_round_draws_the_same_beside_any_number_of_rounds(draws: Any) -> None:
    alone, few, many = (draws(rounds, 128) for rounds in (1, 3, 8))
    for name, value in alone.items():
        a, b, c = (np.asarray(x) for x in (value, few[name], many[name]))
        assert a.tobytes() == b[:1].tobytes() == c[:1].tobytes(), name
        assert b.tobytes() == c[:3].tobytes(), name
        assert b[0].tobytes() != b[1].tobytes(), name


# --- test_reference_inputs_level1 ---

DERIVED = {"area", "area_ids", "time"}

HIDDEN = sorted(test_level1_input_fields.HOST_ONLY - DERIVED)


def _played(env: Level1Env, obs: Observation, cache: bool) -> list[np.ndarray[Any, Any]]:
    """What a fresh benchmark orders: the goals, and the throws where it orders one."""
    action = ScriptedLevel1Policy(env, attacks_cache=cache)(obs)
    orders = action.orders
    assert orders is not None
    only = np.asarray(orders.throw_only)
    throws = [np.where(only, np.asarray(x), -1) for x in (orders.throw_kind, orders.throw_area)]
    given = (
        action.kind,
        action.area,
        action.point,
        action.waypoints,
        action.urgency,
        orders.active,
        orders.detonate,
        orders.plant,
    )
    return [np.asarray(x) for x in (*given, only, *throws) if x is not None]


def _another(value: Any) -> Any:

    def one(x: Any) -> Any:
        x = jnp.asarray(x)
        return ~x if x.dtype == jnp.bool_ else x + 1

    return jax.tree.map(one, value)


@pytest.mark.parametrize("cache", [False, True])
def test_the_benchmark_orders_the_same_whatever_only_the_host_reads(cache: bool) -> None:
    env = test_level1_cache._env() if cache else test_level1_input_fields._full()
    obs = env.observation()
    before = _played(env, obs, cache)
    changed = []
    for name in HIDDEN:
        value = getattr(obs, name)
        if value is None:
            continue
        after = _played(env, obs._replace(**{name: _another(value)}), cache)
        if not all((np.array_equal(a, b) for a, b in zip(before, after, strict=True))):
            changed.append(name)
    assert changed == []
    moved = _played(env, obs._replace(position=obs.position + 5000.0, order_kind=None, alive=~obs.alive), cache)
    assert cache is False or not all((np.array_equal(a, b) for a, b in zip(before, moved, strict=True)))
