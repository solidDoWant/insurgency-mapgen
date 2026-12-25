"""The level-2 training environment: stage flags, determinism, and orders that reach the bots' goals."""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest

from mapgen.sim import bullet_damage, fingerprint, level1env, level2env, theater_values, weapon_stats
from mapgen.sim.armour import HIT_GROUPS
from mapgen.sim.features import FeaturesError
from mapgen.sim.guns import Gun
from mapgen.sim.jaxbatch import JaxEngagement, clear_loop_cache, step_traces
from mapgen.sim.jaxdrops import FREE
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, defender_weapons, insurgent_vest, kit_guns
from mapgen.sim.level2env import (
    KNOB_NAMES,
    LEVEL2_STAGES,
    UTILITY_NONE,
    CommanderKnobs,
    CommanderObs,
    Level2Config,
    Level2Env,
    Level2EnvError,
    Orders,
    draw_defenders,
    order_fields,
    sample_episode,
    scripted_commander,
)
from mapgen.sim.level2memory import score_reward
from mapgen.sim.level2orders import departures
from mapgen.sim.level2policy import features, token_width
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_NONE, GOAL_TAKE
from mapgen.sim.screen import load_sim_map
from mapgen.sim.settings import SETTING_RANGES
from tests.sim.level2_score import scores_of
from tests.sim.servers import drawn_servers

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
ONE = LEVEL2_STAGES[1]
CONFIG = Level2Config(stage=ONE, attackers=3, defenders=3, rounds=2)


@functools.cache
def _sim() -> SimMap:
    return load_sim_map(BSP)


def _bytes(env: Level2Env) -> bytes:
    return env.batch.positions.tobytes() + repr(env.outcomes()).encode()


def test_a_short_run_of_a_stage_is_the_same_bytes_for_a_seed() -> None:
    def run(seed: int) -> bytes:
        env = Level2Env(_sim(), CONFIG, seed)
        env.play(scripted_commander(env.sim_map), seconds=6.0)
        return _bytes(env)

    assert run(5) == run(5)
    assert run(5) != run(6)


def test_every_bot_of_both_teams_moves_through_the_motor() -> None:
    env = Level2Env(_sim(), CONFIG, 5)
    start = env.batch.positions.copy()
    env.play(scripted_commander(env.sim_map), seconds=3.0)
    assert np.asarray(env.batch.state["motor_driven"]).all()
    # The motor moved the bots: the attackers walk their route from the first decision on.
    attackers = env.batch.team == env.attack_team
    assert (np.linalg.norm(env.batch.positions - start, axis=-1)[:, attackers] > 1.0).any()


def test_the_stage_names_are_unique_and_each_stage_has_its_own_flags() -> None:
    names = [s.name for s in LEVEL2_STAGES]
    assert len(set(names)) == len(names)
    flags = {s.name: s.features for s in LEVEL2_STAGES}
    assert flags["level2-one-checkpoint"].stages == 1
    assert flags["level2-caches"].objectives == "cache"
    assert flags["level2-counterattacks"].counterattacks
    assert not flags["level2-several-checkpoints"].counterattacks
    assert all(s.features.respawns and s.features.teammates for s in LEVEL2_STAGES)


def test_an_environment_plays_with_the_switches_its_stage_declares() -> None:
    sim = _sim()
    none = Level2Env(sim, replace(CONFIG, stage=LEVEL2_STAGES[0]), 1)
    assert all(s.objective is None for s in none.sim_map.stages)
    assert none.settings.counterattack_disable
    one = Level2Env(sim, CONFIG, 1)
    assert len(one.sim_map.stages) == 1
    assert one.settings.counterattack_disable
    assert one.settings.capture_respawns
    assert one.rules.waves is None
    last = Level2Env(sim, replace(CONFIG, stage=LEVEL2_STAGES[4]), 1)
    assert len(last.sim_map.stages) == len(sim.stages)
    assert last.settings.counterattack_disable is False


def test_in_a_stage_with_objectives_the_dead_come_back_when_the_point_is_taken_and_not_before() -> None:
    env = Level2Env(_sim(), replace(CONFIG, stage=LEVEL2_STAGES[2]), 1)
    first, second = env.sim_map.stages[:2]
    assert first.objective is not None
    assert second.attacker_spawn is not None
    assert second.defender_spawn is not None
    zone = first.objective.nav_areas[0]
    # Attacker 0 stands in the zone; attacker 1 and defender 0 (agent 3) are dead.
    env.batch.place(np.array([[True] + [False] * 5] * 2), np.full((2, 6), zone))
    down = np.array(env.batch.state["alive"])
    down[:, [1, 3]] = False
    env.batch.state["alive"] = down
    for _ in range(20):
        env.tick()
    assert not np.asarray(env.batch.state["alive"])[:, [1, 3]].any()
    assert (np.asarray(env.batch.state["stage"]) == 0).all()
    # A capture needs an attacker in the zone and no defender: attacker 0 walked on, and the other defenders fell to it.
    env.batch.place(np.array([[True] + [False] * 5] * 2), np.full((2, 6), zone))
    down = np.array(env.batch.state["alive"])
    down[:, [4, 5]] = False
    env.batch.state["alive"] = down
    index = env.batch.hooks.index(env.rules)
    env.batch.hook_state[index]["progress"] = np.full(2, 0.9999, np.float32)
    stood = np.array(env.batch.positions)
    env.tick()
    assert (np.asarray(env.batch.state["stage"]) == 1).all()
    assert np.asarray(env.batch.state["alive"])[:, [1, 3]].all()
    ids = np.asarray(env.batch.area_ids)
    assert set(ids[:, 1].tolist()) <= set(second.attacker_spawn.nav_areas)
    assert set(ids[:, 3].tolist()) <= set(second.defender_spawn.nav_areas)
    # The living attacker is where it was, give or take one tick of walking.
    assert np.linalg.norm(env.batch.positions[:, 0] - stood[:, 0], axis=-1).max() < 30.0


def test_a_stage_with_no_cache_on_a_map_without_one_is_refused() -> None:
    if any(s.objective is not None and s.objective.kind == "cache" for s in _sim().stages):
        pytest.skip("the fixture has a cache")
    with pytest.raises(FeaturesError):
        Level2Env(_sim(), replace(CONFIG, stage=LEVEL2_STAGES[3]), 1)


def test_the_environments_of_the_tests_play_the_server_of_their_configuration() -> None:
    assert sample_episode(CONFIG, 3).settings == CONFIG.settings
    assert level1env.sample_episode(level1env.Level1Config(), 3, 2).settings == level1env.Level1Config().settings
    with drawn_servers():
        assert sample_episode(CONFIG, 3).settings != CONFIG.settings


@pytest.mark.drawn_server
def test_an_episode_samples_skills_settings_and_knobs_inside_their_ranges() -> None:
    seen = set()
    for seed in range(40):
        ep = sample_episode(CONFIG, seed)
        seen.add(ep.composition)
        for name, r in SETTING_RANGES.items():
            assert r.low - 1e-6 <= getattr(ep.settings, name) <= r.high + 1e-6, name
        for name, (low, high) in CONFIG.knob_ranges.items():
            assert low - 1e-6 <= getattr(ep.knobs, name) <= high + 1e-6
        assert len(ep.skill) == 6
    assert len(seen) == 5
    assert sample_episode(CONFIG, 3) == sample_episode(CONFIG, 3)


def test_the_commander_knobs_are_inputs_of_the_observation() -> None:
    env = Level2Env(_sim(), CONFIG, 2)
    obs = env.observation()
    assert obs.knobs.shape == (2, len(KNOB_NAMES))
    assert np.allclose(np.asarray(obs.knobs[0]), env.episode.knobs.vector())
    assert obs.skill.shape == (2, 3)
    assert "enemy_skill" not in obs._fields


def _full(value: float, dtype: Any) -> Any:
    return jnp.full((2, 3), value, dtype)


def _orders(
    goal: int, *, area: int = -1, route: int = -1, group: int = 0, sync: int = -1, delay: float = 0.0
) -> Orders:
    return Orders(
        jnp.broadcast_to(jnp.asarray(group, jnp.int32), (2, 3)),
        _full(area, jnp.int32),
        _full(route, jnp.int32),
        _full(delay, jnp.float32),
        _full(sync, jnp.int32),
        _full(UTILITY_NONE, jnp.int32),
        _full(-1, jnp.int32),
        _full(goal, jnp.int32),
        _full(1.0, jnp.float32),
        _full(-1, jnp.int32),
        _full(-1, jnp.int32),
    )


def test_a_changed_order_changes_the_bots_goals_at_the_next_level_one_step() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.tick()
    areas = sorted(a.id for a in env.sim_map.areas)
    env.set_orders(_orders(GOAL_TAKE, area=areas[-1]))
    env.tick()
    toward_far = env.move_areas()
    env.set_orders(_orders(GOAL_TAKE, area=areas[0]))
    env.tick()
    toward_near = env.move_areas()
    assert (toward_far != toward_near).any()
    assert (toward_far == areas[-1]).any()
    assert (toward_near == areas[0]).any()


def test_with_no_order_the_bots_stay_put_and_with_a_route_they_walk() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.set_orders(_orders(GOAL_NONE))
    env.tick()
    # No goal: each bot stays in the area it is in.
    assert (env.move_areas() == env.batch.area_ids[:, :3]).all()
    env.set_orders(_orders(GOAL_TAKE, route=0))
    env.tick()
    assert (env.move_areas() != env.batch.area_ids[:, :3]).any()


def test_a_synced_group_leaves_so_that_it_arrives_with_the_group_it_names() -> None:
    orders = Orders(
        np.array([0, 1]),
        np.array([5, 6]),
        np.array([-1, -1]),
        np.array([10.0, 0.0]),
        np.array([-1, 0]),
        np.array([0, 0]),
        np.array([-1, -1]),
        np.array([GOAL_TAKE] * 2),
        np.array([1.0, 1.0]),
        np.array([-1, -1]),
        np.array([-1, -1]),
    )
    # Group 0 leaves at 100 + 10 and walks 2 s: it arrives at 112. Group 1 walks 1 s, so it leaves at 111.
    travel = np.array([2.0, 1.0])
    none = np.zeros(2)
    assert departures(orders, travel, 100.0, none).tolist() == [110.0, 111.0]
    # A start delay later than the sync time is kept.
    late = orders._replace(start_delay=np.array([10.0, 30.0]))
    assert departures(late, travel, 100.0, none).tolist() == [110.0, 130.0]
    # The jitter shifts only the synced bot.
    assert departures(orders, travel, 100.0, np.array([0.5, -0.5])).tolist() == [110.0, 110.5]


def test_the_walk_time_of_a_bot_to_its_goal_area_is_the_walk_tables() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    graph: nx.DiGraph[int] = nx.DiGraph()
    for _, edge in env.sim_map.usable_edges("human"):
        graph.add_edge(edge.source, edge.target, seconds=edge.seconds)
    ids = sorted(a.id for a in env.sim_map.areas)
    far = ids[-1]
    here = np.array(ids[:3])
    env._goals |= {far}
    tables = env._order_tables()
    rows = np.asarray(tables.row_of)[here]
    got = np.asarray(tables.walks)[np.asarray(tables.goal_of)[env._area_index[far]], rows]
    for b, area in enumerate(here):
        expected = nx.shortest_path_length(graph, int(area), far, weight="seconds") if area != far else 0.0
        assert got[b] == pytest.approx(expected)


def test_the_utility_order_is_masked_off() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    on = _orders(GOAL_TAKE, route=0)._replace(utility=_full(3, jnp.int32))
    env.set_orders(on)
    assert (np.asarray(env.standing_orders().utility) == UTILITY_NONE).all()


def test_an_unchanged_order_keeps_its_start_time_and_a_changed_one_gets_a_new_one() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.set_orders(_orders(GOAL_TAKE, route=0, delay=5.0))
    first = np.asarray(
        env.batch.hook_state[0][f"state.{env.attack_team}.{len(order_fields(env.standing_orders()))}"]
    ).copy()
    assert np.allclose(first, 5.0)
    for _ in range(10):
        env.tick()
    env.set_orders(_orders(GOAL_TAKE, route=0, delay=5.0))
    kept = np.asarray(env.batch.hook_state[0][f"state.{env.attack_team}.{len(order_fields(env.standing_orders()))}"])
    assert np.allclose(kept, 5.0)
    env.set_orders(_orders(GOAL_TAKE, route=0, delay=7.0))
    moved = np.asarray(env.batch.hook_state[0][f"state.{env.attack_team}.{len(order_fields(env.standing_orders()))}"])
    assert np.allclose(moved, env.time + 7.0)


def test_rewards_are_outcomes_and_zero_sum() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.tick()
    w = CONFIG.reward

    def two_defenders_and_an_attacker_die(core: dict[str, Any], _: Any) -> None:
        core["alive"][0, 3:5] = False
        core["alive"][0, 0] = False

    reward = score_reward(scores_of(env, two_defenders_and_an_attacker_die), w)
    assert reward[0] == pytest.approx(w.life * (2 - 1))
    assert reward[1] == 0.0

    def the_last_objective_falls(core: dict[str, Any], _: Any) -> None:
        core["stages_done"][0] += 1

    # The last objective taken adds its term and the round won.
    env.batch.state["stages_done"][:] = env._objectives - 1
    reward = score_reward(scores_of(env, the_last_objective_falls), w)
    assert reward[0] == pytest.approx(w.objective + w.win)
    assert reward[1] == 0.0


def test_the_sides_of_a_step_are_paid_the_opposite_and_the_score_counts_on() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    real = env.memory.after

    def after(*args: Any, **kw: Any) -> Any:
        owns = real(*args, **kw)
        # An objective falls in every tick.
        owns[env._memory]["score.objectives"] += 1
        return owns

    clear_loop_cache()
    env.memory.after = after  # type: ignore[method-assign]
    try:
        for _ in range(2):
            before = env._score()
            reward = env.step()
            now = env._score()
            # The bots shoot each other in these seconds.
            lives = [now[name] - before[name] for name in ("score.taken", "score.lost")]
            paid = 10 * CONFIG.reward.objective + CONFIG.reward.life * (lives[0] - lives[1])
            assert reward.attack == pytest.approx(paid)
            assert (reward.defend == -reward.attack).all()
    finally:
        clear_loop_cache()
    assert (np.asarray(env.batch.hook_state[env._memory]["score.objectives"]) == 20).all()


def test_the_group_limit_knob_puts_every_bot_on_one_route() -> None:
    env = Level2Env(_sim(), replace(CONFIG, attackers=6), 9)
    obs = env.observation()
    knobs = np.asarray(obs.knobs).copy()
    knobs[:, KNOB_NAMES.index("max_groups")] = 1.0
    orders = scripted_commander(env.sim_map)(obs._replace(knobs=jnp.asarray(knobs)))
    assert (np.asarray(orders.group) == 0).all()


def test_an_objective_kept_through_its_counterattack_is_rewarded_unless_retaken() -> None:
    env = Level2Env(_sim(), CONFIG, 4)
    env.tick()
    env.batch.state["counterattack"][0] = True

    def the_counterattack_ends(core: dict[str, Any], _: Any) -> None:
        core["counterattack"][0] = False

    reward = score_reward(scores_of(env, the_counterattack_ends), CONFIG.reward)
    assert reward[0] == pytest.approx(CONFIG.reward.kept)
    assert reward[1] == 0.0

    def the_defenders_retake_the_objective(core: dict[str, Any], rules: dict[str, Any]) -> None:
        core["counterattack"][0] = False
        rules["outcome"][0] = 2

    # That ends the counterattack too, but the objective is not kept.
    assert score_reward(scores_of(env, the_defenders_retake_the_objective), CONFIG.reward)[0] == 0.0


def _pinned(**knobs: float) -> Level2Config:
    """A config whose knobs are all fixed: the information knobs as given, the others at their defaults."""
    base = CommanderKnobs()
    ranges = {name: (getattr(base, name),) * 2 for name in KNOB_NAMES}
    ranges.update({name: (value, value) for name, value in knobs.items()})
    return replace(CONFIG, knob_ranges=ranges)


def _walker(obs: Any) -> Orders:
    return _orders(GOAL_TAKE, route=0)


def _first_order(env: Level2Env, seconds: int) -> float:
    """The game time at which the bots first get the commander's orders. The bots' moves are not the measure: they
    fire real rounds, and a bot that fights holds its ground whatever its order says."""
    given: list[float] = []
    frames = env.batch.frames

    def watched(count: int) -> Iterator[int]:
        # Orders come into force inside a call, so each tick is played on its own and looked at.
        for _ in range(count):
            for tick in list(frames(1)):
                if not given and (np.asarray(env.standing_orders().goal_kind) != GOAL_NONE).any():
                    given.append(env.time)
                yield tick

    env.batch.frames = watched  # type: ignore[method-assign]
    for _ in range(seconds):
        env.step(_walker)
        if given:
            return given[0]
    raise AssertionError("no order was given")


@pytest.mark.parametrize("latency", [1.0, 2.0])
def test_an_order_takes_effect_a_latency_after_the_decision(latency: float) -> None:
    plain = _first_order(Level2Env(_sim(), _pinned(), 4), 10)
    late = _first_order(Level2Env(_sim(), _pinned(latency=latency), 4), 10)
    assert late == pytest.approx(plain + latency, abs=0.3)


def _outlast(env: Level2Env, team: int | None = None) -> None:
    """The bots of `team` (all without one) survive every hit, so that a round lasts long enough to test."""
    health = env.batch.state["health"]
    kept = np.ones_like(np.asarray(env.batch.team), np.bool_) if team is None else np.asarray(env.batch.team) == team
    env.batch.state["health"] = jnp.where(jnp.asarray(kept), 1e6, health).astype(health.dtype)


def _reports(config: Level2Config, seconds: int) -> list[tuple[float, Any, Any]]:
    seen: list[tuple[float, Any, Any]] = []

    def commander(obs: CommanderObs) -> Orders:
        seen.append((float(obs.time[0]), np.asarray(obs.sees_enemy), np.asarray(obs.alive)))
        return _orders(GOAL_TAKE, route=0)

    env = Level2Env(_sim(), config, 1)
    _outlast(env)
    env.play(commander, seconds=seconds)
    return seen


def test_a_report_loss_of_one_removes_every_report() -> None:
    open_ = _reports(_pinned(), 40)
    assert any(s.any() for _, s, _ in open_), "the run must have sightings to lose"
    lost = _reports(_pinned(report_drop=1.0), 40)
    assert not any(s.any() for _, s, _ in lost)
    assert all(a.all() for _, _, a in lost)


def test_reports_arrive_a_delay_late() -> None:
    now = {t: (s, a) for t, s, a in _reports(_pinned(), 40)}
    late = {t: (s, a) for t, s, a in _reports(_pinned(report_delay=3.0), 40)}
    checked = 0
    for t, (sees, alive) in late.items():
        if t - 3.0 in now:
            assert (sees == now[t - 3.0][0]).all()
            assert (alive == now[t - 3.0][1]).all()
            checked += 1
    assert checked > 10
    assert any((now[t][0] != late[t][0]).any() for t in late if t in now)


def test_with_no_latency_delay_or_loss_the_bytes_are_those_of_giving_the_orders_directly() -> None:
    def stepped() -> bytes:
        env = Level2Env(_sim(), _pinned(), 1)
        env.play(_walker, seconds=8.0)
        return _bytes(env)

    def direct() -> bytes:
        env = Level2Env(_sim(), _pinned(), 1)
        while env.time < 8.0 - 1e-6 and not env.done:
            env.set_orders(_walker(env.observation()))
            env._decisions += 1
            env.step()
        return _bytes(env)

    assert stepped() == direct()


def test_the_information_knobs_give_the_same_bytes_for_a_seed() -> None:
    def run() -> bytes:
        env = Level2Env(_sim(), _pinned(latency=2.0, report_delay=2.0, report_drop=0.4), 1)
        env.play(_walker, seconds=8.0)
        return _bytes(env)

    assert run() == run()


def test_a_second_env_reuses_the_compiled_steps_and_plays_the_same_bytes() -> None:
    def run() -> bytes:
        env = Level2Env(_sim(), CONFIG, 3)
        env.play(scripted_commander(env.sim_map), seconds=3.0)
        return _bytes(env) + b"".join(np.asarray(v).tobytes() for _, v in sorted(env.batch.state.items()))

    clear_loop_cache()
    fresh = run()
    traced = step_traces()
    reused = run()
    assert traced > 0
    assert step_traces() == traced
    assert reused == fresh


def test_an_env_with_other_settings_plays_the_same_bytes_after_another_env_filled_the_step_cache() -> None:
    # The capture time is a constant of the rules' trace; the shapes of the two batches are the same.
    episode = sample_episode(CONFIG, 2)
    slower = replace(episode, settings=replace(episode.settings, capture_time=episode.settings.capture_time * 2))

    def run(chosen: Any) -> bytes:
        env = Level2Env(_sim(), CONFIG, 2, episode=chosen)
        _outlast(env, env.attack_team)
        env.play(scripted_commander(env.sim_map), seconds=30.0)
        return _bytes(env) + b"".join(np.asarray(v).tobytes() for _, v in sorted(env.batch.state.items()))

    clear_loop_cache()
    alone = run(episode)
    clear_loop_cache()
    assert run(slower) != alone
    assert run(episode) == alone


def _moved_env(**knobs: float) -> Level2Env:
    env = Level2Env(_sim(), _pinned(**knobs), 4)
    for _ in range(8):
        env.step(_walker)
    return env


def test_the_commander_sees_where_its_bots_were_a_report_delay_ago() -> None:
    now = _moved_env()
    late = _moved_env(report_delay=5.0)
    assert not np.array_equal(np.asarray(now.observation().position), np.asarray(late.observation().position))
    fresh = np.asarray(now.observation().position)
    assert np.allclose(fresh, now.batch.positions[:, :3])
    assert np.array_equal(np.asarray(now.observation().area), now.batch.area_ids[:, :3])


def test_a_lost_report_leaves_the_commander_the_last_position_it_got() -> None:
    env = Level2Env(_sim(), _pinned(report_drop=1.0), 4)
    for _ in range(6):
        env.step(_walker)
    obs = env.observation()
    assert (np.asarray(obs.area) == -1).all()
    assert (np.asarray(obs.position) == 0.0).all()


def test_a_moved_bot_changes_the_observation_only_through_a_report() -> None:
    quiet, moved = Level2Env(_sim(), _pinned(report_drop=1.0), 4), Level2Env(_sim(), _pinned(report_drop=1.0), 4)
    positions = np.array(moved.batch.state["positions"])
    positions[:, :3] += 500.0
    moved.batch.state["positions"] = (
        jnp.asarray(positions) if not isinstance(moved.batch.state["positions"], np.ndarray) else positions
    )
    a, b = quiet.observation(), moved.observation()
    for name in ("position", "area"):
        assert np.asarray(getattr(a, name)).tobytes() == np.asarray(getattr(b, name)).tobytes()


def test_a_death_that_a_wave_undoes_in_the_same_tick_is_rewarded() -> None:
    clear_loop_cache()
    plain = Level2Env(_sim(), CONFIG, 4)
    plain.tick()
    clear_loop_cache()
    env = Level2Env(_sim(), CONFIG, 4)
    victim = int(np.flatnonzero(env.batch.team != env.attack_team)[0])
    real = env.rules.tick
    done: list[bool] = []

    def tick(batch: Any, core: Any, own: Any, **kw: Any) -> Any:
        core, own = real(batch, core, own, **kw)
        if not done:
            done.append(True)
            # The defender died and a wave put it back on its feet in the same tick.
            core = {**core, "respawns": core["respawns"].at[victim].add(1)}
        return core, own

    env.rules.tick = tick  # type: ignore[method-assign]
    env.tick()
    assert done
    assert np.asarray(env.batch.state["alive"])[:, victim].all()
    assert env._reward[0] - plain._reward[0] == pytest.approx([CONFIG.reward.life] * 2)
    clear_loop_cache()


def _played_scaled(scale: dict[str, Any], value: float) -> float:
    lo, hi = math.log1p(scale["lo"]), math.log1p(scale["hi"])
    return 2.0 * (math.log1p(value) - lo) / (hi - lo) - 1.0


def test_each_bot_fires_its_own_guns_cycle_and_magazine() -> None:
    env = Level2Env(_sim(), CONFIG, 3)
    weapons = [*attacker_weapons(CONFIG.attackers), *defender_weapons(CONFIG.defenders)]
    assert env.weapons == weapons
    guns = kit_guns(weapons)
    assert len({(g.cycle, g.magazine) for g in guns}) > 1
    engagement = env.batch.hooks[env._engage]
    assert isinstance(engagement, JaxEngagement)
    assert engagement.guns is not None
    assert [(g.cycle, g.magazine) for g in engagement.guns] == [(g.cycle, g.magazine) for g in guns]
    assert engagement.team_kill_credit
    clip = np.asarray(env.batch.hook_state[env._engage]["gun_clip"])
    assert (clip == np.array([g.magazine for g in guns])).all()
    for _ in range(200):
        env.tick()
    fired = np.asarray(env.batch.hook_state[env._engage]["gun_clip"])
    assert (fired < clip).any()
    # A reload of a gun with a round in the chamber leaves the magazine plus that round.
    assert (fired <= clip + np.array([int(g.chamber) for g in guns])).all()


def test_a_round_takes_health_by_hit_group_so_a_hit_bot_can_live_on_wounded() -> None:
    # Without armour a chest round kills, so enough rounds that some first land on a limb.
    env = Level2Env(_sim(), replace(CONFIG, rounds=32), 3)
    wounded = np.zeros(np.shape(env.batch.state["health"]), bool)
    for _ in range(300):
        env.tick()
        health = np.asarray(env.batch.state["health"])
        wounded |= np.asarray(env.batch.state["alive"]) & (health > 0.0) & (health < 100.0)
    # A kill by a chance per round takes no health: a bot is either whole or dead.
    assert wounded.any()


# The armour classes (none, light, heavy) that the stock classes of each weapon wear, read off the theater by hand.
WEAPON_ARMOUR = {
    "weapon_m16a4": {1, 2},
    "weapon_m590": {1, 2},
    "weapon_m4a1": {1},
    "weapon_sterling": {0},
    "weapon_mp5": {0},
    "weapon_rpk": {2},
}


def _armour_env(seed: int = 3, **changes: Any) -> Level2Env:
    config = replace(CONFIG, rounds=12, attackers=6, defenders=6, armour_classes=True, **changes)
    return Level2Env(_sim(), config, seed)


def test_a_bots_drawn_armour_is_one_of_the_classes_of_its_weapon() -> None:
    env = _armour_env()
    drawn = env.armour_class
    assert drawn is not None
    checked = 0
    for a, weapon in enumerate(env.weapons):
        if weapon in WEAPON_ARMOUR:
            checked += 1
            assert set(drawn[:, a].tolist()) <= WEAPON_ARMOUR[weapon]
    assert checked >= 2
    # A weapon with two classes of different armour wears both over the episodes.
    both = [a for a, w in enumerate(env.weapons) if len(WEAPON_ARMOUR.get(w, ())) == 2]
    assert both
    assert any(len(set(drawn[:, a].tolist())) == 2 for a in both)


def test_the_armour_draw_follows_the_seed_and_the_switch() -> None:
    first, again = _armour_env(5).armour_class, _armour_env(5).armour_class
    assert first is not None
    assert again is not None
    assert first.tobytes() == again.tobytes()
    off = Level2Env(_sim(), replace(CONFIG, rounds=12, attackers=6, defenders=6), 5)
    assert off.armour_class is None
    assert not np.asarray(off.batch.hook_state[off._memory]["kit.armour"]).any()
    worn = np.asarray(_armour_env(5).batch.hook_state[off._memory]["kit.armour"])
    assert (worn == first).all()


def test_the_armour_the_engagement_plays_follows_the_drawn_class() -> None:
    env = _armour_env()
    engagement = env.batch.hooks[env._engage]
    assert isinstance(engagement, JaxEngagement)
    factors = np.asarray(engagement.armour_rounds)
    # A heavier class takes less from a chest round than none does.
    chest = HIT_GROUPS.index("chest")
    assert env.armour_class is not None
    none = factors[env.armour_class == 0][:, chest]
    heavy = factors[env.armour_class == 2][:, chest]
    assert heavy.size
    assert (heavy < 1.0).all()
    assert none.size == 0 or (none == 1.0).all()


def test_every_level_2_bot_fires_bullets_that_hit_by_hit_group() -> None:
    env = Level2Env(_sim(), CONFIG, 3)
    engagement = env.batch.hooks[env._engage]
    assert isinstance(engagement, JaxEngagement)
    assert engagement.guns is not None
    assert engagement.team_kill_credit
    assert engagement._bullets is not None


def _expected_host(table: dict[str, Any], gun: Any) -> dict[str, float]:
    scales = {n: dict(zip(("kind", "lo", "hi"), s, strict=True)) for n, s in weapon_stats.SCALES.items()}
    if gun.round_by_round:
        loads = gun.first_round + gun.per_round * (gun.magazine - 1)
        empty, tactical, spares = loads + (gun.chamber_time or 0.0), loads, 0.0
    else:
        empty, tactical = gun.empty, gun.tactical
        spares = _played_scaled(scales["spare_magazines"], gun.spares)
    return {
        "fire_cycle": _played_scaled(scales["fire_cycle"], gun.cycle),
        "magazine": _played_scaled(scales["magazine"], gun.magazine),
        "spare_magazines": spares,
        "reload_empty": _played_scaled(scales["reload_empty"], empty),
        "reload_tactical": _played_scaled(scales["reload_tactical"], tactical),
        **{name: _played_scaled(scales[name], value) for name, value in weapon_stats._other_reloads(gun).items()},
        "chamber": 1.0 if gun.chamber else -1.0,
        "drop_partial": 1.0 if gun.drop_partial else -1.0,
    }


@pytest.mark.parametrize("side", ["attack", "defend"])
def test_the_commanders_kit_columns_are_the_scaled_played_gun_rows_and_nothing_else(side: str) -> None:
    config = replace(CONFIG, kit_stats=True, learner=side)  # type: ignore[arg-type]
    env = Level2Env(_sim(), config, 3)
    table = weapon_stats.load()
    kit = np.asarray(env.observation(side).kit)  # type: ignore[arg-type]
    assert kit.shape == (CONFIG.rounds, 3, weapon_stats.KIT_WIDTH)
    weapons = attacker_weapons(3) if side == "attack" else defender_weapons(3)
    # The spare magazines include those of the worn vest.
    vests = [SECURITY_VEST if side == "attack" else insurgent_vest(w) for w in weapons]
    played = set(weapon_stats.played_columns(bullet_damage=True))
    width = len(weapon_stats.LAYOUT)
    theater = theater_values.load()
    for bot, (weapon, gun) in enumerate(zip(weapons, kit_guns(weapons, vests=vests), strict=True)):
        want = _expected_host(table, gun)
        # The rounds hit by hit group, so the damage columns are played: the health lost, scaled to -1 to 1.
        for name in weapon_stats.PLAYED_DAMAGE:
            group, distance = name.split("_")[1], int(name.rsplit("_", 1)[1])
            lost = (
                bullet_damage.health_lost(theater, weapon, group, distance, "tug")
                if distance <= (gun.cutoff or math.inf)
                else 0
            )
            want[name] = lost / 50 - 1
        spread = math.log1p(math.degrees(gun.spread))
        _, low, high = weapon_stats.scaled_bounds("spread")
        want["spread"] = 2.0 * (spread - low) / (high - low) - 1.0
        want["projectile_pellets"] = weapon_stats.pellet_descriptor(gun.pellets)
        # The guns of the class kits are bare.
        want |= {"ability_silencer": 0.0, "ability_flashlight": 0.0, "ability_laser": 0.0}
        assert set(want) == played
        for block in kit[:, bot]:
            assert block[0] == 1.0
            assert block[1 + width] == 1.0
            assert not block[2 + width : 2 + 2 * width].any()
            assert block[2 + 2 * width] == 1.0  # level 2 gives no secondary: the none row
            assert not block[3 + 2 * width :].any()
            host = dict(zip(weapon_stats.LAYOUT, block[1 : 1 + width].tolist(), strict=True))
            for name, value in host.items():
                assert value == pytest.approx(want.get(name, 0.0), abs=1e-6), name
    assert Level2Env(_sim(), CONFIG, 3).observation().kit is None


@pytest.mark.parametrize("side", ["attack", "defend"])
def test_the_commander_reads_which_attachment_each_of_its_bots_carries(
    monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # In each team of three: a flashlight, then a laser, then a silencer.
    on = ({"flashlight": True}, {"laser": True}, {"silenced": True})

    def fitted(*args: Any, **kw: Any) -> list[Gun]:
        return [replace(gun, **on[i % 3]) for i, gun in enumerate(kit_guns(*args, **kw))]

    monkeypatch.setattr(level2env, "kit_guns", fitted)
    config = replace(CONFIG, kit_stats=True, learner=side)  # type: ignore[arg-type]
    kit = np.asarray(Level2Env(_sim(), config, 3).observation(side).kit)  # type: ignore[arg-type]
    columns = [
        1 + weapon_stats.LAYOUT.index(name) for name in ("ability_flashlight", "ability_laser", "ability_silencer")
    ]
    for block in kit:
        assert np.array_equal(block[:, columns], np.eye(3))


def test_the_kit_columns_follow_the_bot_to_the_network_token() -> None:
    on = Level2Env(_sim(), replace(CONFIG, kit_stats=True), 3).observation()
    off = Level2Env(_sim(), CONFIG, 3).observation()
    assert features(on, 100.0)[0].shape[-1] == features(off, 100.0)[0].shape[-1] + weapon_stats.KIT_WIDTH
    assert features(off, 100.0)[0].shape[-1] == token_width(kit_stats=False)


def test_a_checkpoint_without_the_kit_columns_reads_retrain() -> None:
    plain = fingerprint.level2_fingerprint(CONFIG)
    kits = fingerprint.level2_fingerprint(replace(CONFIG, kit_stats=True))
    assert "fire_cycle" in kits["layout"]["observation"]["kit_stats"]["played"]
    assert fingerprint.compare(plain, kits) == fingerprint.Verdict("retrain", ("observation",))
    assert fingerprint.compare(kits, kits) == fingerprint.Verdict("ok")


def test_a_checkpoint_that_read_other_server_settings_reads_retrain(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import settings  # noqa: PLC0415

    now = fingerprint.level2_fingerprint(CONFIG)
    monkeypatch.setattr(settings, "SETTING_TABLE", settings.SETTING_TABLE[:-1])
    before = fingerprint.level2_fingerprint(CONFIG)
    assert fingerprint.compare(before, now) == fingerprint.Verdict("retrain", ("observation",))


def test_a_new_gun_model_re_examines_a_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import model_versions  # noqa: PLC0415

    plain = fingerprint.level2_fingerprint(CONFIG)
    monkeypatch.setattr(model_versions, "GUN_VERSION", model_versions.GUN_VERSION + 1)
    assert fingerprint.compare(plain, fingerprint.level2_fingerprint(CONFIG)) == fingerprint.Verdict(
        "reexamine", ("gun",)
    )


def test_a_checkpoint_trained_with_armour_reads_retrain_without_it() -> None:
    plain = fingerprint.level2_fingerprint(CONFIG)
    worn = fingerprint.level2_fingerprint(replace(CONFIG, armour_classes=True))
    assert plain != worn
    assert fingerprint.level2_fingerprint(CONFIG) == plain


def _down(env: Level2Env, agents: list[int]) -> None:
    alive, health = np.array(env.batch.state["alive"]), np.array(env.batch.state["health"])
    alive[:, agents], health[:, agents] = False, 0.0
    env.batch.state["alive"], env.batch.state["health"] = alive, health


def _full_zone(env: Level2Env) -> None:
    env.batch.hook_state[env.batch.hooks.index(env.rules)]["progress"] = np.full(2, 0.9999, np.float32)


@pytest.mark.parametrize(("fewest", "most"), [(15, 15), (2, 9)])
def test_every_capture_gives_a_round_its_own_number_of_defenders_again(fewest: int, most: int) -> None:
    config = replace(CONFIG, stage=LEVEL2_STAGES[2], attackers=6, defenders=15, defender_range=(fewest, most))
    env = Level2Env(_sim(), config, 3)
    count = np.array(draw_defenders(config, 3))
    assert ((count >= fewest) & (count <= most)).all()
    present = np.array(env.batch.state["alive"])
    assert present[:, :6].all()
    assert present[:, 6:].sum(axis=1).tolist() == count.tolist()
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    env.batch.place(np.array([[True] + [False] * 20] * 2), np.full((2, 21), objective.nav_areas[0]))
    # Every defender is down but the ones that never came; the point falls.
    _down(env, list(range(6, 21)))
    env.tick()
    assert not np.asarray(env.batch.state["alive"])[:, 6:].any()
    _full_zone(env)
    env.tick()
    assert (np.asarray(env.batch.state["stage"]) == 1).all()
    assert (np.asarray(env.batch.state["alive"]) == present).all()


def test_a_defender_that_a_round_plays_without_leaves_no_trace() -> None:
    config = replace(CONFIG, stage=LEVEL2_STAGES[2], attackers=6, defenders=15, defender_range=(2, 9))
    env = Level2Env(_sim(), config, 3)
    absent = ~np.array(env.batch.state["alive"])
    assert absent[:, 6:].any(axis=1).all()
    env.batch.state["protected"] = np.ones_like(np.asarray(env.batch.state["protected"]))
    env.tick()
    items = env.batch.hook_state[env._engage]
    # Nobody died, so nothing lies in the world and nobody has a kill or a loss.
    assert (np.asarray(env.batch.state["alive"]) == ~absent).all()
    assert (np.asarray(items["item_kind"]) == FREE).all()
    assert not np.asarray(items["kills"]).any()
    assert not env._credit.any()
    assert not env._reward.any()


def test_all_21_bots_of_an_exam_round_play() -> None:
    config = replace(CONFIG, attackers=6, defenders=15, opponent_commanded=True)
    env = Level2Env(_sim(), config, 5)
    env.play(scripted_commander(env.sim_map), seconds=1.0)
    assert np.asarray(env.batch.state["motor_driven"]).all()
    assert env.observation("defend").alive.shape == (2, 15)


def test_in_a_round_of_25_defenders_all_play_with_a_gun_of_their_own_and_hold_orders() -> None:
    config = replace(CONFIG, stage=LEVEL2_STAGES[2], attackers=6, defenders=25, defender_range=(5, 25))
    config = replace(config, most_defenders_share=1.0, opponent_commanded=True, drawn_kits=True)
    env = Level2Env(_sim(), config, 3)
    assert draw_defenders(config, 3) == (25, 25)
    assert np.asarray(env.batch.state["alive"])[:, 6:].tolist() == [[True] * 25] * 2
    assert env.kits is not None
    assert (env.kits.kit_guns[np.asarray(env.batch.state["kit_row"])[:, 6:], 0] >= 0).all()
    # The attackers get no order and would die at their spawn before the defenders' orders are in force.
    env.batch.state["health"] = np.full_like(np.asarray(env.batch.state["health"]), 1e6)
    commander = scripted_commander(env.sim_map)
    for _ in range(5):
        env.step(None, commander)
    assert not env.done
    assert np.asarray(env.batch.state["alive"])[:, 6:].all()
    assert env.observation("defend").alive.shape == (2, 25)
    objective = env.sim_map.stages[0].objective
    assert objective is not None
    orders = env.standing_orders("defend")
    assert np.asarray(orders.area).tolist() == [[objective.nav_areas[0]] * 25] * 2


def test_the_count_of_defenders_is_the_most_in_half_of_the_rounds_and_else_any_under_it() -> None:
    config = replace(CONFIG, defenders=25, defender_range=(5, 25), rounds=400)
    counts = draw_defenders(config, 1)
    assert counts is not None
    assert counts != draw_defenders(config, 2)
    drawn = np.array([n for seed in range(50) for n in draw_defenders(config, seed) or ()])
    assert set(drawn) == set(range(5, 26))
    assert 0.48 < (drawn == 25).mean() < 0.52
    # The other half lies evenly over 5 to 24: a fortieth of all rounds each.
    under = np.bincount(drawn, minlength=26)[5:25] / len(drawn)
    assert ((under > 0.02) & (under < 0.03)).all(), under
    for share, lowest, highest in ((0.0, 0.0, 0.0), (0.2, 0.18, 0.22), (1.0, 1.0, 1.0)):
        other = np.array(draw_defenders(replace(config, most_defenders_share=share, rounds=4000), 1))
        assert lowest <= (other == 25).mean() <= highest
    with pytest.raises(Level2EnvError, match="most_defenders_share"):
        replace(config, most_defenders_share=1.2)
    with pytest.raises(Level2EnvError, match="defender_range"):
        replace(CONFIG, defenders=3, defender_range=(2, 4))
