"""The team alive counts of the level-1 observation: the own count from the scoreboard, the enemy count from the
kill feed, so late by `CHANNELS.kill_feed_delay`."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim.level1learned import flat_input
from mapgen.sim.teamchannels import CHANNELS
from tests.sim.test_level1env import _env


def _kill(env: Any, agent: int) -> None:
    alive = np.array(env.batch.state["alive"])
    alive[:, agent] = False
    state = env.batch.state
    state["alive"] = type(state["alive"])(alive) if not isinstance(state["alive"], np.ndarray) else alive


def _counts(env: Any) -> tuple[float, float]:
    obs = env.observation()
    return float(np.asarray(obs.own_alive_count)[0, 0]), float(np.asarray(obs.enemy_alive_count)[0, 0])


def test_the_counts_are_absent_unless_switched_on_and_the_input_width_follows() -> None:
    # A fight has an input of its own, the suppression, so neither of the two plays one.
    off, on = _env(1, combat=False), _env(1, team_counts=True, combat=False)
    assert off.observation().own_alive_count is None
    assert off.observation().enemy_alive_count is None
    seen = on.observation()
    before = np.asarray(flat_input(seen))
    assert before.shape[-1] == flat_input(off.observation()).shape[-1] + 2
    # Each count has a column of its own.
    columns = []
    for name in ("own_alive_count", "enemy_alive_count"):
        after = np.asarray(flat_input(seen._replace(**{name: getattr(seen, name) + 1.0})))
        columns.append(np.flatnonzero((after != before).any(axis=(0, 1))).tolist())
    assert [len(c) for c in columns] == [1, 1]
    assert columns[0] != columns[1]


def test_the_own_count_follows_the_scoreboard_at_once() -> None:
    env = _env(1, team_counts=True, combat=False)
    own, enemy = _counts(env)
    assert (own, enemy) == (2.0, 2.0)
    _kill(env, 1)
    assert _counts(env)[0] == own - 1


def test_the_enemy_count_drops_in_the_step_of_the_death_with_no_kill_feed_delay() -> None:
    env = _env(1, team_counts=True, combat=False)
    env.step(None)
    assert _counts(env)[1] == 2.0
    _kill(env, 3)
    assert CHANNELS.kill_feed_delay == 0.0
    assert CHANNELS.kill_feed_show == 6.0
    seen = []
    for _ in range(3):
        env.step(None)
        seen.append(_counts(env)[1])
    assert seen == [1.0, 1.0, 1.0]  # shown in the first step after the death, not later


def test_an_enemy_death_changes_no_observed_field_before_the_kill_feed_shows_it() -> None:
    plain, changed = _env(1, team_counts=True, combat=False), _env(1, team_counts=True, combat=False)
    for env in (plain, changed):
        env.step(None)
    _kill(changed, 3)
    before, after = plain.observation(), changed.observation()
    for field, a, b in zip(before._fields, before, after, strict=True):
        if a is not None:
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes(), field
