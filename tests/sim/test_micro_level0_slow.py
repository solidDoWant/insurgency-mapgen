"""Consolidated micro-tests: level0 slow."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core as jcore

from mapgen.sim import aimexam, level0env, positionalexam, ranges, sightfield, trainer, wallslide
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam, next_power_of_two
from mapgen.sim.jaxdrops import FIREARM, GRENADE
from mapgen.sim.jaxmotor import EYE_HEIGHT, IntentArrays, idle_intents
from mapgen.sim.jaxskills import idle_skill_intents, jax_skill_params, skill_state
from mapgen.sim.kits import attacker_weapons, kit_guns
from mapgen.sim.level0env import (
    LEARNER,
    Level0Config,
    Level0State,
    Observation,
    Rollout,
    _walk,
    placed,
    reset,
    rollout,
    scripted_policy,
    step,
)
from mapgen.sim.level0hook import Level0Hook
from mapgen.sim.level0tables import GROUND_HALF_WIDTH
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    OPPONENT_TEAM,
    ROUTE_WIDTH,
    GoalState,
    LearnerState,
    _learners,
    _opponents,
    no_action,
)
from mapgen.sim.sightfield import grid_of
from mapgen.sim.skill_params import SkillParams
from tests.sim import parity_world as world
from tests.sim.test_level0_device_loops import CONFIG as REGION_CONFIG
from tests.sim.test_level0_device_loops import CONFIG as _level0_branch_outputs_CONFIG
from tests.sim.test_step_together import _region

# --- test_level0_branch_outputs ---

BATCH = 8

MOST_BYTES_PER_EPISODE = 32


def _branch_results(jaxpr: Any) -> Iterator[int]:
    """The bytes each `cond` in `jaxpr` (and the jaxprs inside it) returns."""
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "cond":
            yield sum(int(np.prod(v.aval.shape)) * v.aval.dtype.itemsize for v in eqn.outvars)
        for sub in jcore.jaxprs_in_params(eqn.params):
            yield from _branch_results(sub)


@pytest.mark.parametrize("with_target", [True, False], ids=["target", "parked"])
def test_no_branch_of_a_level0_step_returns_more_than_a_few_bytes_per_episode(with_target: bool) -> None:
    config = replace(_level0_branch_outputs_CONFIG, batch=BATCH, with_target=with_target)
    state, obs = reset(jax.random.key(0), config)
    action = scripted_policy(obs, jax.random.key(1))
    results = list(_branch_results(jax.make_jaxpr(step)(state, action).jaxpr))
    assert results, "the step has no branch left to check"
    assert max(results) <= MOST_BYTES_PER_EPISODE * BATCH


# --- test_level0_ended_episode ---

_level0_ended_episode_CONFIG = Level0Config(
    batch=16,
    episode_seconds=3.0,
    map_seeds=2,
    guns="aim",
    falling=True,
    target_fires=True,
    knob_ranges={**Level0Config().knob_ranges, "aim_spread": (0.0, 0.0), "reaction_time": (0.2, 0.2)},
)


@pytest.fixture(scope="module")
def played() -> tuple[Rollout, np.ndarray]:
    """A rollout whose bots die of the target's first hit, and which bots a frozen step would have let hit on."""
    state, obs = level0env.reset(jax.random.key(3), _level0_ended_episode_CONFIG)
    state = state._replace(fall_lost=state.fall_lost.at[:, level0env.LEARNER].set(99.0))
    kept: list[tuple[Any, Any, Any, Any]] = []
    ghost = np.zeros(_level0_ended_episode_CONFIG.batch, bool)
    for key in jax.random.split(jax.random.key(4), _level0_ended_episode_CONFIG.steps):
        action = level0env.scripted_policy(obs, key)._replace(fire=jnp.ones(_level0_ended_episode_CONFIG.batch, bool))
        result = level0env.step(state, action)
        alive = level0env.step(state._replace(fall_lost=jnp.zeros_like(state.fall_lost)), action)
        ghost |= np.asarray(alive.info.hit & ~result.info.running)
        kept.append((obs, action, result.reward, result.info))
        state, obs = (result.state, result.observation)
    observations, actions, rewards, info = (
        jax.tree.map(lambda *x: np.stack([np.asarray(leaf) for leaf in x]), *part) for part in zip(*kept, strict=True)
    )
    return (Rollout(observations, actions, rewards, info), ghost)


def _cut(played: Rollout) -> Rollout:
    """The steps of each episode up to its death, one after the other as one long episode."""
    alive = np.asarray(played.info.running)
    return jax.tree.map(
        lambda leaf: np.concatenate([leaf[alive[:, i], i] for i in range(alive.shape[1])])[:, None], played
    )


def test_the_scores_count_only_the_steps_while_the_bot_is_alive(played: tuple[Rollout, np.ndarray]) -> None:
    whole, ghost = played
    assert ghost.any()
    dead = ~np.asarray(whole.info.running)
    assert dead.any()
    cut = _cut(whole)
    for score in (
        lambda p: level0env.scores(p, _level0_ended_episode_CONFIG.dt),
        aimexam.style_hit_rates,
        lambda p: {
            k: v
            for k, v in aimexam.aim_scores(p, _level0_ended_episode_CONFIG).items()
            if k not in ("return", "time_to_first_hit")
        },
        lambda p: {
            k: v
            for k, v in positionalexam.positional_scores(p, _level0_ended_episode_CONFIG).items()
            if k not in ("return", "exposed_seconds")
        },
    ):
        assert score(whole) == pytest.approx(score(cut), rel=1e-05, nan_ok=True)
    seconds = (
        positionalexam.positional_scores(whole, _level0_ended_episode_CONFIG)["exposed_seconds"]
        * _level0_ended_episode_CONFIG.batch
    )
    assert seconds == pytest.approx(
        positionalexam.positional_scores(cut, _level0_ended_episode_CONFIG)["exposed_seconds"]
    )
    episodes = ranges.from_rollout(whole, _level0_ended_episode_CONFIG.dt)
    assert sum(e.hits for e in episodes) == int(np.asarray(cut.info.hit & cut.info.counted).sum())
    assert sum(e.counted for e in episodes) == int(np.asarray(cut.info.counted).sum())


def test_an_ended_episode_gives_the_shot_price_nothing(played: tuple[Rollout, np.ndarray]) -> None:
    whole, _ = played
    stats = np.asarray(trainer._aim_stats(whole.info))
    assert not stats[~np.asarray(whole.info.running)].any()
    assert stats.any()


def test_an_info_without_the_running_steps_counts_every_step() -> None:
    info = level0env.StepInfo(np.asarray([[1.0], [3.0]]), *[None] * 8)
    assert level0env.mean_path_error(info) == 2.0
    assert level0env.mean_path_error(replace_running(info)) == 1.0


def replace_running(info: level0env.StepInfo) -> level0env.StepInfo:
    return info._replace(running=np.asarray([[True], [False]]))


# --- test_level0_ground_cost ---

_level0_ground_cost_STEPS = 3


def _nav_ground_runs(config: Level0Config, monkeypatch: pytest.MonkeyPatch) -> int:
    runs: list[int] = []
    original = level0env.on_ground

    def counted(state: Any, point: Any) -> Any:
        jax.debug.callback(lambda: runs.append(1))
        return original(state, point)

    monkeypatch.setattr(level0env, "on_ground", counted)
    state, obs = reset(jax.random.key(0), config)
    stepper = jax.jit(step)
    for k in range(_level0_ground_cost_STEPS):
        result = stepper(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = (result.state, result.observation)
    jax.block_until_ready(state)
    jax.effects_barrier()
    return len(runs)


def test_a_step_where_every_episode_has_a_hull_skips_the_nav_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _nav_ground_runs(REGION_CONFIG, monkeypatch) == 0


def test_a_step_on_micro_maps_moves_on_the_nav_ground(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _nav_ground_runs(replace(REGION_CONFIG, region_sources=None, region_count=0), monkeypatch) > 0


# --- test_level0_line_of_fire ---

UP = (48.0, 48.0, world.PLATEAU)

EYE = np.asarray((0.0, 0.0, EYE_HEIGHT), np.float32)

OPEN, BACK = (12, 16)

PATH = np.asarray([[460.0 - 20.0 * max(k - OPEN, 0), 48.0, 0.0] for k in range(OPEN + BACK)], np.float32)


def test_a_hit_needs_an_open_line_between_the_eyes() -> None:
    source = world.yard(sees=True)
    field = world.field_of(source)
    grid = grid_of(field)
    config = level0env.Level0Config(
        batch=2,
        episode_seconds=12.0,
        knob_ranges=world.GUN_NO_ERROR,
        guns="full",
        target_health=True,
        region_sources={"parity_coop": source},
        region_count=1,
        held_out=(),
    )
    start = level0env.reset(jax.random.key(3), config)
    full = jnp.full(2, 1000000.0, jnp.float32)

    def play(now: Any, place: jax.Array) -> tuple[Any, Any]:
        """One step from the learner at `UP` that aims at the target at `place` and holds its trigger."""
        state, obs = now
        motors, way = (state.motors, place - jnp.asarray(UP))
        yaw = jnp.degrees(jnp.arctan2(way[1], way[0]))
        pitch = jnp.degrees(jnp.arctan2(way[2], jnp.hypot(way[0], way[1])))
        state = state._replace(
            motors=motors._replace(
                position=jnp.broadcast_to(jnp.stack([jnp.asarray(UP), place]), (2, 2, 3)),
                yaw=motors.yaw.at[:, 0].set(yaw),
                pitch=motors.pitch.at[:, 0].set(pitch),
                reaction_time=jnp.zeros_like(motors.reaction_time),
            ),
            steps=jnp.full_like(state.steps, len(PATH) + 1),
            target_health=full,
            has_target=jnp.ones_like(state.has_target),
            gun_unlimited=jnp.ones_like(state.gun_unlimited),
        )
        action = level0env.scripted_policy(obs, jax.random.key(0))._replace(
            fire=jnp.ones(2, jnp.bool_),
            aim_at=jnp.full(2, level0env.TARGET, jnp.int32),
            view_change=jnp.zeros((2, 2), jnp.float32),
            has_move_point=jnp.zeros(2, jnp.bool_),
            move_to=jnp.full(2, -1, jnp.int32),
            crouch=jnp.zeros(2, jnp.bool_),
        )
        result = level0env.step(state, action)
        return ((result.state, result.observation), (result.state.target_health < full, result.state.motors.position))

    _, (hit, places) = jax.jit(lambda now: jax.lax.scan(play, now, jnp.asarray(PATH)))((start[0], start[1]))
    free = jax.vmap(lambda pair: level0env.sight_clear(grid, pair[0], pair[1]))(places.reshape(-1, 2, 3) + EYE)
    hit, free = (np.asarray(hit).reshape(-1), np.asarray(free))
    assert 0 < free.sum() < len(free)
    assert hit.any()
    assert not (hit & ~free).any()


# --- test_level0_parked_target_cost ---

_level0_parked_target_cost_STEPS = 3


def _step(state: Level0State, action: Any) -> Any:
    return step(state, action)


def _counted_step(config: Level0Config, monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], list[int]]:
    """The number of bots of each hull move and the number of eye lines traced, over `STEPS` steps."""
    moved: list[int] = []
    sights: list[int] = []
    wall_moves, line_clear = (wallslide.moves, sightfield.line_clear)

    def counted_moves(*args: Any) -> Any:
        bots = args[4].shape[0]
        jax.debug.callback(lambda: moved.append(bots))
        return wall_moves(*args)

    def counted_sight(*args: Any) -> Any:
        jax.debug.callback(lambda: sights.append(1))
        return line_clear(*args)

    state, obs = reset(jax.random.key(0), config)
    monkeypatch.setattr(wallslide, "moves", counted_moves)
    monkeypatch.setattr(sightfield, "line_clear", counted_sight)
    jax.clear_caches()
    stepper = jax.jit(_step)
    for k in range(_level0_parked_target_cost_STEPS):
        result = stepper(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = (result.state, result.observation)
    jax.block_until_ready(state)
    jax.effects_barrier()
    jax.clear_caches()
    return (moved, sights)


def test_a_step_with_no_target_moves_only_the_learners_and_traces_no_eye_line(monkeypatch: pytest.MonkeyPatch) -> None:
    moved, sights = _counted_step(replace(REGION_CONFIG, with_target=False), monkeypatch)
    assert moved == [REGION_CONFIG.batch] * _level0_parked_target_cost_STEPS
    assert sights == []


def test_a_step_with_targets_moves_both_bots_and_traces_the_eye_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    moved, sights = _counted_step(REGION_CONFIG, monkeypatch)
    assert moved == [2 * REGION_CONFIG.batch] * _level0_parked_target_cost_STEPS
    assert sights != []


def _learner_view(state: Level0State, result: Any) -> list[bytes]:
    """Everything a step gives the learner, from the second episode on: the state and the observation without
    the target's position, the reward, `done` and the step's info."""
    kept = state._replace(motors=state.motors._replace(position=state.motors.position[:, LEARNER]))
    seen = result.observation._replace(target_position=result.observation.position)
    leaves = jax.tree.leaves((kept, seen, result.reward, result.done, result.info))
    return [
        np.asarray(jax.random.key_data(leaf) if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key) else leaf)[1:].tobytes()
        for leaf in leaves
    ]


def test_skipping_the_parked_targets_leaves_the_learners_steps_unchanged() -> None:
    state, obs = reset(jax.random.key(0), replace(REGION_CONFIG, with_target=False))
    full_state = state._replace(has_target=state.has_target.at[0].set(True))
    full_obs = obs
    stepper = jax.jit(_step)
    for k in range(_level0_parked_target_cost_STEPS):
        skipped = stepper(state, scripted_policy(obs, jax.random.key(k)))
        full = stepper(full_state, scripted_policy(full_obs, jax.random.key(k)))
        assert _learner_view(skipped.state, skipped) == _learner_view(full.state, full)
        state, obs = (skipped.state, skipped.observation)
        full_state, full_obs = (full.state, full.observation)


# --- test_level0_picked_kind ---

LEARNERS, OPPONENTS = (1, 1)

IDS = (1, 2, 5, 9, 10)

_PARAMS = jax_skill_params(SkillParams())


def _recording_level0(carry: Any, own: Any, order: Any) -> tuple[Any, Any]:
    """Looks straight down and keeps the `picked_kind` it was given (-1 when it is None) as its carry."""
    intents = idle_intents(1)
    intents = jax.tree.map(lambda leaf: leaf[0], intents)
    intents = intents._replace(view_change=jnp.stack([jnp.float32(0.0), jnp.clip(-90.0 - own.view[1], -5.0, 5.0)]))
    kind = jnp.int32(-2) if own.picked_kind is None else jnp.asarray(own.picked_kind, jnp.int32)
    return (intents, kind)


_LEVEL0 = _recording_level0


def _batch(*, drops: bool) -> tuple[JaxBatch, Level0Hook]:
    sim = _region(IDS)
    ordered = sorted(sim.areas, key=lambda a: a.id)
    size = next_power_of_two(len(ordered))
    lookup = np.full(size, np.iinfo(np.int32).max, np.int32)
    lookup[: len(ordered)] = [a.id for a in ordered]
    centers = np.zeros((size, 3), np.float32)
    centers[: len(ordered)] = [a.center for a in ordered]
    learners = functools.partial(_learners, (jnp.asarray(lookup), jnp.asarray(centers), None))

    def init(players: int) -> LearnerState:
        goals = GoalState(*no_action(players))
        return LearnerState(goals, skill_state(players, LEARNERS + OPPONENTS, ROUTE_WIDTH), idle_skill_intents(players))

    teams = {
        LEARNER_TEAM: JaxTeam(learners, init, _PARAMS),
        OPPONENT_TEAM: JaxTeam(
            functools.partial(_opponents, False), lambda p: skill_state(p, LEARNERS + OPPONENTS, 1), _PARAMS
        ),
    }
    policies = JaxPolicies(sim, teams, [a.id for a in ordered], fire_perception=True)
    hook = Level0Hook(policies, LEARNER_TEAM, _LEVEL0, jnp.int32(-1), latency=1)
    every = [a.id for a in sim.areas]
    agents = [
        AgentSpec(t, tuple((i,) for i in every)) for t in (LEARNER_TEAM,) * LEARNERS + (OPPONENT_TEAM,) * OPPONENTS
    ]
    guns = kit_guns(attacker_weapons(len(agents)))
    engagement = JaxEngagement(
        ["rifle"] * len(agents), reactions=[0.1] * len(agents), rate_scales=[0.0] * len(agents), guns=guns, drops=drops
    )
    batch = JaxBatch(
        sim,
        agents,
        seed=7,
        rounds=1,
        time_limit=30.0,
        hooks=(hook, engagement),
        ends_on_arrival=False,
        bucket=next_power_of_two,
    )
    return (batch, hook)


def _carried(batch: JaxBatch, hook: Level0Hook) -> np.ndarray:
    own = batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])
    carried: np.ndarray = np.asarray(tree["carry"])[0]
    return carried


def _put_item_at_feet(batch: JaxBatch, kind: int) -> None:
    own = batch.hook_state[1]
    bot = np.asarray(batch.state["positions"])[0, 0]
    for name, value in (("kind", kind), ("gun", 0), ("rounds", 5), ("count", 1)):
        own["item_" + name] = np.asarray(own["item_" + name]).copy()
        own["item_" + name][0, 0] = value
    own["item_pos"] = np.asarray(own["item_pos"]).copy()
    own["item_pos"][0, 0] = bot
    own["item_area"] = np.asarray(own["item_area"]).copy()
    own["item_area"][0, 0] = np.asarray(batch.state["area_index"])[0, 0]


def _level0_picked_kind_play(batch: JaxBatch, hook: Level0Hook, ticks: int, *, press: bool) -> list[int]:
    seen = []
    for _ in range(ticks):
        if "use_press" in batch.state:
            batch.state["use_press"][0, 0] = press
        batch.step()
        seen.append(int(_carried(batch, hook)[0]))
    return seen


def test_the_kind_of_the_item_taken_reaches_level_0_at_the_next_tick() -> None:
    for kind in (FIREARM, GRENADE):
        batch, hook = _batch(drops=True)
        _level0_picked_kind_play(batch, hook, 40, press=False)
        _put_item_at_feet(batch, kind)
        pressed = _level0_picked_kind_play(batch, hook, 1, press=True)
        assert pressed == [-1]
        assert _level0_picked_kind_play(batch, hook, 1, press=False) == [kind]
        assert _level0_picked_kind_play(batch, hook, 1, press=False) == [-1]


def test_a_tick_without_a_use_press_gives_no_kind() -> None:
    batch, hook = _batch(drops=True)
    _level0_picked_kind_play(batch, hook, 40, press=False)
    _put_item_at_feet(batch, FIREARM)
    assert set(_level0_picked_kind_play(batch, hook, 3, press=False)) == {-1}


def test_without_drops_level_0_gets_no_picked_kind() -> None:
    batch, hook = _batch(drops=False)
    assert set(_level0_picked_kind_play(batch, hook, 5, press=False)) == {-2}
    assert "picked_kind" not in batch.state


# --- test_level0_rollout_scan ---

_level0_rollout_scan_CONFIG = Level0Config(batch=4, episode_seconds=0.5, map_seeds=2)


def _wrapped(obs: Any, key: Any) -> Any:
    return scripted_policy(obs, key)


def _leaves(played: object) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(played)]


def test_scanned_rollout_matches_the_step_by_step_loop() -> None:

    def unscanned(obs: Any, key: Any) -> Any:
        return scripted_policy(obs, key)

    scanned = _leaves(rollout(jax.random.key(3), _level0_rollout_scan_CONFIG, scripted_policy))
    looped = _leaves(rollout(jax.random.key(3), _level0_rollout_scan_CONFIG, unscanned))
    assert len(scanned) == len(looped)
    for a, b in zip(scanned, looped, strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a.astype(np.float64), b.astype(np.float64), rtol=1e-06, atol=0.0001)


def test_scanned_rollout_is_byte_identical_across_runs() -> None:
    first = _leaves(rollout(jax.random.key(5), _level0_rollout_scan_CONFIG, scripted_policy))
    second = _leaves(rollout(jax.random.key(5), _level0_rollout_scan_CONFIG, scripted_policy))
    assert all((a.tobytes() == b.tobytes() for a, b in zip(first, second, strict=True)))


def test_scripted_rollout_compiles_one_scan_and_a_custom_policy_does_not() -> None:
    scan: Any = level0env._scan_steps
    scan.clear_cache()
    rollout(jax.random.key(1), _level0_rollout_scan_CONFIG, _wrapped)
    assert scan._cache_size() == 0
    rollout(jax.random.key(1), _level0_rollout_scan_CONFIG, scripted_policy)
    assert scan._cache_size() == 1


# --- test_level0_route_walk ---

LINKS = jnp.asarray([[1, -1, -1], [0, 2, 3], [1, -1, -1], [1, -1, -1], [-1, -1, -1]], jnp.int32)

_level0_route_walk_STEPS = 40


def _walks(start: int) -> np.ndarray:
    keys = jax.random.split(jax.random.key(7), 32)
    return np.asarray(jax.jit(jax.vmap(lambda k: _walk(k, jnp.int32(start), LINKS, _level0_route_walk_STEPS)))(keys))


def _loops() -> int:
    program = jax.jit(lambda k: _walk(k, jnp.int32(0), LINKS, _level0_route_walk_STEPS)).lower(jax.random.key(0))
    return program.as_text().count("stablehlo.while")


def test_the_gpu_walks_the_areas_the_cpu_walks(monkeypatch: pytest.MonkeyPatch) -> None:
    on_cpu = [_walks(start) for start in range(len(LINKS))]
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    on_gpu = [_walks(start) for start in range(len(LINKS))]
    for cpu, gpu in zip(on_cpu, on_gpu, strict=True):
        np.testing.assert_array_equal(cpu, gpu)
    assert len({walk.tobytes() for walk in on_cpu[0]}) > 1
    assert (on_cpu[4] == 4).all()


def test_only_the_gpu_program_unrolls_the_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    on_cpu = _loops()
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert _loops() == on_cpu - 1


# --- test_level0_unseen_target ---

_level0_unseen_target_CONFIG = Level0Config(batch=4, episode_seconds=2.0, map_seeds=2)


def _walled(state: Level0State) -> Level0State:
    return state._replace(sight=jnp.zeros_like(state.sight), visible=jnp.zeros_like(state.visible))


def _open(state: Level0State) -> Level0State:
    return state._replace(sight=jnp.ones_like(state.sight), visible=jnp.ones_like(state.visible))


def _level0_unseen_target_play(
    state: Level0State, obs: Observation, steps: int
) -> tuple[Level0State, list[Observation]]:
    seen = []
    for _ in range(steps):
        result = step(state, scripted_policy(obs, jax.random.key(0)))
        state, obs = (result.state, result.observation)
        seen.append(obs)
    return (state, seen)


def _without_target(state: Level0State) -> Level0State:
    return state._replace(has_target=jnp.zeros_like(state.has_target))


def _mirrored_target(state: Level0State) -> Level0State:
    """The target and its route on the other side of the bot."""
    own, target = (state.motors.position[:, 0], state.motors.position[:, 1])
    shift = (2.0 * (own - target)).at[:, 2].set(0.0)
    motors = state.motors._replace(position=state.motors.position.at[:, 1].add(shift))
    return state._replace(motors=motors, target_route=state.target_route + shift[:, None])


def test_a_target_behind_a_wall_is_unknown_and_the_view_does_not_depend_on_it() -> None:
    state, first = reset(jax.random.key(3), _level0_unseen_target_CONFIG)
    _, observed = _level0_unseen_target_play(placed(_walled(state)), first, 6)
    for obs in observed:
        assert bool(np.all(np.asarray(obs.target_never_seen)))
        np.testing.assert_array_equal(np.asarray(obs.target_seen), np.asarray(obs.position))
    way = np.asarray(observed[-2].waypoint) - np.asarray(observed[-1].position)
    off = np.asarray(observed[-1].yaw) - np.degrees(np.arctan2(way[:, 1], way[:, 0]))
    np.testing.assert_allclose((off + 180.0) % 360.0 - 180.0, 0.0, atol=1.0)
    for other in (_mirrored_target, _without_target):
        _, changed = _level0_unseen_target_play(placed(_walled(other(state))), first, 6)
        for obs, expected in zip(changed, observed, strict=True):
            np.testing.assert_array_equal(np.asarray(obs.yaw), np.asarray(expected.yaw))
            np.testing.assert_array_equal(np.asarray(obs.pitch), np.asarray(expected.pitch))
    _, seen = _level0_unseen_target_play(placed(_open(state)), first, 6)
    _, seen_mirrored = _level0_unseen_target_play(placed(_open(_mirrored_target(state))), first, 6)
    assert not np.array_equal(np.asarray(seen[-1].yaw), np.asarray(seen_mirrored[-1].yaw))


def test_the_target_appears_when_it_comes_into_sight_and_the_memory_holds_once_it_hides() -> None:
    state, obs = reset(jax.random.key(3), _level0_unseen_target_CONFIG)
    state, _ = _level0_unseen_target_play(placed(_walled(state)), obs, 3)
    result = step(_open(state), scripted_policy(obs, jax.random.key(0)))
    state, obs = (result.state, result.observation)
    assert not bool(np.any(np.asarray(obs.target_never_seen)))
    np.testing.assert_allclose(np.asarray(obs.target_seen), np.asarray(obs.target_position), atol=0.001)
    np.testing.assert_allclose(np.asarray(obs.target_age), 0.0, atol=1e-06)
    last_seen = np.asarray(obs.target_position)
    state, later = _level0_unseen_target_play(_walled(state), obs, 4)
    for k, hidden in enumerate(later, start=1):
        np.testing.assert_allclose(np.asarray(hidden.target_seen), last_seen, atol=0.001)
        np.testing.assert_allclose(np.asarray(hidden.target_age), k * float(state.dt[0]), atol=0.0001)
        assert not bool(np.any(np.asarray(hidden.target_never_seen)))
    assert not np.allclose(np.asarray(later[-1].target_position), last_seen)


def _off_the_ground(obs: Observation, key: jax.Array) -> IntentArrays:
    batch = obs.time.shape[0]
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_), move_point=obs.position + jnp.asarray([0.0, 600.0, 0.0])
    )


def test_a_bot_pushed_toward_empty_space_stays_on_the_ground_of_its_map() -> None:
    config = Level0Config(batch=8, episode_seconds=4.0, map_seeds=2)
    played = rollout(jax.random.key(5), config, _off_the_ground)
    maps = config.maps()
    position = np.asarray(played.observations.position)[:, :, :2]
    moved = 0.0
    for episode, map_id in enumerate(np.asarray(played.info.map_id)[0]):
        m = maps[int(map_id)]
        spans = sorted(
            (
                float(np.linalg.norm(m.centers[a][:2] - m.centers[b][:2]))
                for a, near in enumerate(m.neighbors)
                for b in near
            )
        )
        width = GROUND_HALF_WIDTH * spans[len(spans) // 2]
        segments = [(m.centers[a][:2], m.centers[b][:2]) for a, near in enumerate(m.neighbors) for b in near]
        for p in position[:, episode]:
            distance = min((_to_segment(p, a, b) for a, b in segments))
            assert distance <= width + 0.01
        moved += float(np.abs(np.diff(position[:, episode], axis=0)).sum())
    assert moved > 0.0


def _to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    along = b - a
    t = float(np.clip(np.dot(p - a, along) / max(float(np.dot(along, along)), 1e-09), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + along * t)))
