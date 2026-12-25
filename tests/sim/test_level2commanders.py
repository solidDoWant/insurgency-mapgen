"""A whole play of level 2 in one call gives what the play second by second gives, and a training rollout in one call
the rows that the rollout through the host gives."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import level2env, level2stage
from mapgen.sim.level2commanders import PlayLog, Whole, play_whole, prepare_whole
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES
from mapgen.sim.level2pin import LowerLevels
from mapgen.sim.map import SimObjective
from mapgen.sim.screen import load_sim_map
from mapgen.sim.sidebyside import play_alone
from tests.sim.lower_levels import level0_checkpoint, level1_checkpoint
from tests.sim.rollout_by_steps import rollout_by_steps
from tests.sim.support import load_world
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level2lowerrun import _named
from tests.sim.test_level2stage import _config

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
ROUNDS = 2


def _env(
    sim: Any, seed: int = 3, latency: float = 1.25, replan: float = 2.5, lower: Any = None, *, led: bool = True
) -> Any:
    config = level2env.Level2Config(
        stage=level2env.LEVEL2_STAGES[-1],
        attackers=6,
        defenders=4,
        rounds=ROUNDS,
        opponent_commanded=led,
        stock_defenders=not led,
        time_limit=12.0,
        lower=lower,
        knob_ranges={**level2env.KNOB_RANGES, "latency": (latency, latency), "replan_interval": (replan, replan)},
    )
    env = level2env.Level2Env(sim, config, seed, hull_field=None if lower is None else _fixture_field())
    attack = level2env.scripted_commander(env.sim_map, tables=env.tables)
    return env, attack, level2stage.scripted_defend_commander(env.sim_map)


def _with_cache(sim: Any) -> Any:
    """The map with a cache where its first point is."""
    first = sim.stages[0]
    cache = SimObjective("cache", first.objective.position, first.objective.nav_areas)
    return replace(sim, stages=(replace(first, objective=cache), *sim.stages[1:]))


def _states(env: Any) -> dict[str, np.ndarray[Any, Any]]:
    batch = env.batch
    states = {"core": batch.state, **{f"hook{i}": own for i, own in enumerate(batch.hook_state)}}
    return {f"{at}.{name}": np.asarray(own[name]) for at, own in states.items() for name in own}


def test_a_scripted_group_keeps_its_route_for_the_whole_stage() -> None:
    env, attack, defend = _env(load_sim_map(BSP), replan=1.0)
    given: list[tuple[Any, Any]] = []

    def watch(obs: Any) -> Any:
        orders = attack(obs)
        given.append((np.asarray(obs.stage), np.asarray(orders.route)))
        return orders

    seen = env.observation("attack")
    while not env.done:
        env.step(watch, defend)
    assert len(given) > 5
    routes: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    for stages, drawn in given:
        for r, stage in enumerate(stages.tolist()):
            routes.setdefault((r, stage), set()).add(tuple(drawn[r].tolist()))
    assert {key: len(drawn) for key, drawn in routes.items()} == dict.fromkeys(routes, 1)
    # The rounds draw apart: over many keys each route of the stage is taken.
    drawn = [
        np.asarray(attack(seen._replace(round_key=jax.random.split(jax.random.key(k), ROUNDS))).route)
        for k in range(20)
    ]
    assert len(np.unique(drawn)) > 1


@pytest.mark.parametrize(("cache", "latency"), [(False, 1.25), (True, 0.0)], ids=["capture", "cache, no delay"])
def test_a_play_in_one_call_is_the_play_by_seconds(cache: bool, latency: float) -> None:
    sim = load_sim_map(BSP)
    if cache:
        sim = _with_cache(sim)
    env, attack, defend = _env(sim, latency=latency)
    scores: list[dict[str, np.ndarray[Any, Any]]] = [env._score()]
    while not env.done:
        env.step(attack, defend)
        scores.append(env._score())
    old = _states(env)

    env, attack, defend = _env(sim, latency=latency)
    assert env._is_cache[0] == cache
    log = play_whole(env, attack, defend)
    new = _states(env)

    seconds = len(scores) - 1
    assert seconds > 5
    assert np.asarray(log.seconds).tolist() == [seconds] * ROUNDS
    for name in (*ROUND_SCORES, *MEMBER_SCORES):
        total = np.stack([score[f"score.{name}"] for score in scores], axis=1)
        np.testing.assert_array_equal(np.asarray(log.brought[name])[:, :seconds], np.diff(total, axis=1), err_msg=name)
    assert sorted(old) == sorted(new)
    differ = [name for name in old if old[name].tobytes() != new[name].tobytes()]
    assert not differ, {name: int((old[name] != new[name]).sum()) for name in differ}


def _learned(root: Path) -> LowerLevels:
    level0 = level0_checkpoint(root)
    return LowerLevels(level1=level1_checkpoint(root, level0=level0, player_slots=8), level0=level0)


@pytest.mark.parametrize("led", [True, False], ids=["both sides led", "against stock bots"])
def test_a_play_over_learned_levels_in_one_call_is_the_play_by_seconds(tmp_path: Path, led: bool) -> None:
    lower = _learned(tmp_path)
    old: dict[str, np.ndarray[Any, Any]] = {}
    ends, seconds = [], 0
    for whole in (False, True):
        env, attack, defend = _env(_with_cache(load_world(BSP)), lower=lower, led=led)
        assert env.level1 is not None
        defend = defend if led else None
        if whole:
            log = play_whole(env, attack, defend)
            assert np.asarray(log.seconds).tolist() == [seconds] * ROUNDS
        else:
            while not env.done:
                env.step(attack, defend)
                seconds += 1
        found = _states(env) | {f"level1.{name}": np.asarray(v) for name, v in env.level1.remembers.items()}
        ends.append((env.batch.tick, env._decisions, env.outcomes()))
        old = old or found
    assert ends[0] == ends[1]
    assert sorted(old) == sorted(found)
    differ = {n: int((old[n] != found[n]).sum()) for n in old if old[n].tobytes() != found[n].tobytes()}
    print("DIFFER", differ)
    # The bots had orders, and both sides walked.
    assert (found[f"level1.held.{env.attack_team}.kind"] >= 0).any()
    assert not differ


def _bytes(log: PlayLog) -> dict[str, tuple[Any, bytes]]:
    leaves = jax.tree_util.tree_flatten_with_path(log)[0]
    return {jax.tree_util.keystr(path): (np.shape(leaf), np.asarray(leaf).tobytes()) for path, leaf in leaves}


def test_plays_in_one_loop_are_the_plays_alone() -> None:
    sim = load_sim_map(BSP)
    # Each environment with a seed, a delay of its orders and a time between decisions of its own.
    own = [(3, 1.25, 2.5), (4, 0.0, 2.5), (5, 2.5, 3.5)]
    alone = []
    for settings in own:
        env, attack, defend = _env(sim, *settings)
        log = play_whole(env, attack, defend)
        alone.append((_states(env), _bytes(log), env.batch.tick))

    envs = [_env(sim, *settings) for settings in own]
    wholes = [prepare_whole(env, attack, defend) for env, attack, defend in envs]
    logs = Whole.together(wholes)
    for whole, log, (env, _, _), (states, was, tick) in zip(wholes, logs, envs, alone, strict=True):
        whole.read_back()
        assert env.batch.tick == tick
        new = _states(env)
        assert not [name for name in states if states[name].tobytes() != new[name].tobytes()]
        found = _bytes(log)
        assert not [name for name in was if was[name] != found[name]]
    # The environments did not play the same.
    assert len({b"".join(states[n].tobytes() for n in sorted(states)) for states, _, _ in alone}) == len(own)


# What is worked out in 64 bits through the host and in 32 on the device: the largest difference that is allowed.
ROUNDED = {"advantage": 1e-5, "target": 1e-5, "logp": 1e-4, "value": 1e-5}


def _decided(rows: dict[str, Any], outcomes: dict[str, float]) -> dict[str, np.ndarray[Any, Any]]:
    """The rows of a rollout's decisions. A rollout in one call hands over every second, so that an update has one
    shape; the seconds without a decision must hold nobody alive, which is what leaves them out of the update."""
    found: dict[str, np.ndarray[Any, Any]] = {name: np.asarray(value) for name, value in jax.device_get(rows).items()}
    seconds = found["context"].reshape(-1, ROUNDS, found["context"].shape[-1]).any(axis=(1, 2))
    assert seconds.sum() == outcomes["decisions"]
    kept = np.repeat(seconds, ROUNDS)
    for name in ("alive", "advantage", "target"):
        assert not found[name][~kept].any(), name
    return {name: value[kept] for name, value in found.items()}


@pytest.mark.parametrize("over", ["scripted", "learned"])
@pytest.mark.parametrize("mid_round", [False, True], ids=["from the start", "from the middle"])
def test_a_rollout_in_one_call_gives_the_rows_of_the_rollout_through_the_host(
    mid_round: bool, over: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(level2stage, "MID_SHARE", 1.0 if mid_round else 0.0)
    level2: dict[str, Any] = {"choose_kits": False}
    if over == "learned":
        lower = _learned(tmp_path)
        level2 |= {"level0": _named(lower.level0), "level1": _named(lower.level1)}
    config = _config(tmp_path, level2=level2).model_copy(update={"level2_seconds": 12.0})
    stage = level2stage.Level2Environment(config, tmp_path / "run", len(level2stage.LEVEL2) - 1)
    state = stage.start(None)
    differ: dict[str, float] = {}
    for episode in range(2):  # the learner attacks in the first and defends in the second
        new, outcomes = play_alone(stage._rollout(state, 0, episode, 0.4))
        old, expected = rollout_by_steps(stage, state, 0, episode, 0.4)
        assert new is not None
        assert old is not None
        assert sorted(new) == sorted(old)
        for name, value in _decided(new, outcomes).items():
            was = old[name]
            assert value.shape == was.shape, name
            if value.tobytes() != was.astype(value.dtype).tobytes():
                differ[f"{episode}.{name}"] = float(np.abs(value.astype(np.float64) - was.astype(np.float64)).max())
        assert outcomes == pytest.approx(expected, abs=1e-6)
    print("DIFFER", differ)
    assert not [n for n, size in differ.items() if not size <= ROUNDED.get(n.split(".")[1], 0.0)], differ


def test_rollouts_in_groups_give_the_rows_of_the_rollouts_one_by_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path, level2={"choose_kits": False}, level2_group_size=4).model_copy(
        update={"level2_seconds": 12.0, "rollout_episodes": 4}
    )
    stage = level2stage.Level2Environment(config, tmp_path / "run", len(level2stage.LEVEL2) - 1)
    state = stage.start(None)
    sizes: list[int] = []
    together = Whole.together

    def counted(wholes: Any, most: int) -> Any:
        sizes.append(len(wholes))
        return together(wholes, most)

    monkeypatch.setattr(Whole, "together", staticmethod(counted))
    grouped = stage._rollouts(state, 0, 0.4)
    assert max(sizes) > 1
    monkeypatch.undo()
    differ: dict[str, float] = {}
    for i, (rows, outcomes) in enumerate(grouped):
        alone, expected = play_alone(stage._rollout(state, 0, i, 0.4))
        assert rows is not None
        assert alone is not None
        assert sorted(rows) == sorted(alone)
        for name, value in jax.device_get(rows).items():
            was = np.asarray(alone[name])
            assert value.shape == was.shape, name
            if value.tobytes() != was.tobytes():
                differ[f"{i}.{name}"] = float(np.abs(value.astype(np.float64) - was.astype(np.float64)).max())
        assert outcomes == pytest.approx(expected, abs=1e-6)
    print("DIFFER", differ)
    assert not [n for n, size in differ.items() if not size <= ROUNDED.get(n.split(".")[1], 0.0)], differ
    print("GROUPS", sizes)


def test_a_round_that_is_over_first_cuts_no_row_of_the_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every second that asks a commander gives a row of every round, over or not, as through the host."""
    monkeypatch.setattr(level2stage, "MID_SHARE", 0.0)
    config = _config(tmp_path, level2={"choose_kits": False}).model_copy(update={"level2_seconds": 12.0})
    stage = level2stage.Level2Environment(config, tmp_path / "run", len(level2stage.LEVEL2) - 1)
    state = stage.start(None)

    def ended(env: Any) -> Any:
        batch = env.batch
        batch.state["round_over"] = np.array([True, False])
        return env

    prepare = level2stage.prepare_whole
    monkeypatch.setattr(level2stage, "prepare_whole", lambda env, *a, **k: prepare(ended(env), *a, **k))
    new, outcomes = play_alone(stage._rollout(state, 0, 0, 0.4))
    old, _ = rollout_by_steps(stage, state, 0, 0, 0.4, first=ended)
    assert new is not None
    assert old is not None
    new = _decided(new, outcomes)
    print("ROWS new", len(new["logp"]), "old", len(old["logp"]))
    assert len(new["logp"]) == len(old["logp"])
    assert len(old["logp"]) % 2 == 0
    for name in ("alive", "actions"):
        np.testing.assert_array_equal(new[name], old[name].astype(new[name].dtype), err_msg=name)
