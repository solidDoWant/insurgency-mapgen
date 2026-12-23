"""A whole play of level 2 in one call gives what the play second by second gives."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from mapgen.sim import level2env, level2stage
from mapgen.sim.level2commanders import play_whole
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
ROUNDS = 2


def _env(sim: Any) -> Any:
    config = level2env.Level2Config(
        stage=level2env.LEVEL2_STAGES[-1],
        attackers=6,
        defenders=4,
        rounds=ROUNDS,
        opponent_commanded=True,
        time_limit=12.0,
        knob_ranges={**level2env.KNOB_RANGES, "latency": (1.25, 1.25), "replan_interval": (2.5, 2.5)},
    )
    env = level2env.Level2Env(sim, config, 3)
    attack = level2env.scripted_commander(env.sim_map, tables=env.tables)
    return env, attack, level2stage.scripted_defend_commander(env.sim_map)


def _states(env: Any) -> dict[str, np.ndarray[Any, Any]]:
    batch = env.batch
    states = {"core": batch.state, **{f"hook{i}": own for i, own in enumerate(batch.hook_state)}}
    return {f"{at}.{name}": np.asarray(own[name]) for at, own in states.items() for name in own}


def test_a_play_in_one_call_is_the_play_by_seconds() -> None:
    sim = load_sim_map(BSP)
    env, attack, defend = _env(sim)
    scores: list[dict[str, np.ndarray[Any, Any]]] = [env._score()]
    while not env.done:
        env.step(attack, defend)
        scores.append(env._score())
    old = _states(env)

    env, attack, defend = _env(sim)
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
