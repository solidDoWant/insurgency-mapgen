"""The server's respawn hints in level 1's observation: "Total enemies alive" every 30 s (alive plus the pool of
lives), the kill-feed deaths since it, and the reinforcement countdown and arrival messages."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.level1env import OPPONENT_TEAM, Level1Config, Level1Env
from mapgen.sim.level1hints import NEVER_AGO, silent
from mapgen.sim.level1learned import flat_input
from tests.sim.hints_by_hand import Compiled as EnemyHints
from tests.sim.test_level1env import _env, _region_map, _tables

RESPAWN_STAGE = next(i for i, s in enumerate(LEVEL1) if s.stage.features.respawns)
NO_RESPAWN_STAGE = next(i for i, s in enumerate(LEVEL1) if not s.stage.features.respawns)


def _values(**kw: Any) -> dict[str, np.ndarray[Any, Any]]:
    base: dict[str, Any] = {
        "alive": 4,
        "pool": 10,
        "countdown": 1e9,
        "running": False,
        "feed_deaths": 0,
    }
    base.update(kw)
    values = {k: np.array([v]) for k, v in base.items()}
    values["receives"] = np.array([[kw.get("receives", True)]])
    return values


def _feed(h: EnemyHints, tick: int, **kw: Any) -> None:
    h.update(tick, **_values(**kw))


def test_the_hint_changes_only_every_thirty_seconds_and_holds_between() -> None:
    h = EnemyHints(1, 1)
    _feed(h, 0, alive=4, pool=10)
    assert h.reading(0, np.array([0]))["enemy_alive_count"][0, 0] == 14
    _feed(h, 100, alive=3, pool=10)  # a death and no respawn yet
    _feed(h, 299, alive=4, pool=9)  # the respawn took a life: the sum moved, the hint did not
    assert h.reading(299, np.array([0]))["enemy_alive_count"][0, 0] == 14
    _feed(h, 300, alive=4, pool=9)
    reading = h.reading(300, np.array([0]))
    assert reading["enemy_alive_count"][0, 0] == 13
    assert reading["enemy_hint_age"][0, 0] == 0.0
    assert h.reading(350, np.array([0]))["enemy_hint_age"][0, 0] == pytest.approx(5.0)


def test_a_learner_dead_at_the_hint_keeps_its_older_reading() -> None:
    h = EnemyHints(1, 1)
    _feed(h, 0, alive=4, pool=10)
    _feed(h, 300, alive=2, pool=5, receives=False)
    reading = h.reading(310, np.array([0]))
    assert reading["enemy_alive_count"][0, 0] == 14
    assert reading["enemy_hint_age"][0, 0] == pytest.approx(31.0)
    _feed(h, 600, alive=2, pool=5, receives=True)
    assert h.reading(600, np.array([0]))["enemy_alive_count"][0, 0] == 7


def test_the_defender_seat_keeps_the_kill_feed_count_and_is_shown_no_hint() -> None:
    env = _env(RESPAWN_STAGE, team_counts=True, respawn_lives=True, combat=False)
    for _ in range(30):
        env.step(None)
    seat = env.observation(OPPONENT_TEAM)
    assert float(np.asarray(seat.enemy_alive_count)[0, 0]) <= 2.0  # the learners: the kill feed's count of 2 at most
    assert np.asarray(seat.enemy_hint_age).tolist() == [[NEVER_AGO] * 2] * 2
    assert np.asarray(seat.enemy_deaths_since_hint).sum() == 0
    assert np.asarray(seat.reinforce_hint).sum() == 0
    assert np.asarray(seat.reinforce_hint_age).tolist() == [[NEVER_AGO] * 2] * 2
    assert np.asarray(seat.reinforce_arrived_ago).tolist() == [[NEVER_AGO] * 2] * 2
    assert flat_input(seat).shape[-1] == flat_input(env.observation()).shape[-1]


def test_kill_feed_deaths_count_up_from_the_hint() -> None:
    h = EnemyHints(1, 1)
    _feed(h, 0, feed_deaths=2)
    assert h.reading(10, np.array([2]))["enemy_deaths_since_hint"][0, 0] == 0
    assert h.reading(20, np.array([5]))["enemy_deaths_since_hint"][0, 0] == 3
    _feed(h, 300, feed_deaths=6)
    assert h.reading(310, np.array([7]))["enemy_deaths_since_hint"][0, 0] == 1


def test_the_countdown_is_announced_at_the_listed_seconds_only() -> None:
    h = EnemyHints(1, 1)
    shown = [float(h.countdown_hint[0])]
    for tick in range(1, 1500):
        _feed(h, tick, countdown=150.0 - tick * 0.1, running=True)
        if float(h.countdown_hint[0]) != shown[-1]:
            shown.append(float(h.countdown_hint[0]))
    assert shown == [0.0, 140.0, 70.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    _feed(h, 1500, countdown=300.0, running=True)  # the countdown ended and restarted: the 0 was passed
    assert float(h.countdown_hint[0]) == 0.0
    assert h.reading(1499, np.array([0]))["reinforce_hint_age"][0, 0] < NEVER_AGO


def test_nothing_is_announced_before_the_first_message() -> None:
    h = EnemyHints(1, 1)
    _feed(h, 0)
    reading = h.reading(5, np.array([0]))
    assert reading["reinforce_hint"][0, 0] == 0
    assert reading["reinforce_hint_age"][0, 0] == NEVER_AGO
    assert reading["reinforce_arrived_ago"][0, 0] == NEVER_AGO


def test_arrival_is_shown_only_when_the_pool_was_empty() -> None:
    h = EnemyHints(1, 1)
    _feed(h, 1, pool=5)
    _feed(h, 2, pool=5 + 7)  # a top-up of a pool that was not empty
    assert h.reading(3, np.array([0]))["reinforce_arrived_ago"][0, 0] == NEVER_AGO
    _feed(h, 4, pool=0)
    _feed(h, 10, pool=7)
    assert h.reading(30, np.array([0]))["reinforce_arrived_ago"][0, 0] == pytest.approx(2.0)


def test_a_respawn_never_moves_the_enemy_reading_between_hints() -> None:
    config = Level1Config(
        stage=LEVEL1[RESPAWN_STAGE].stage,
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=40.0,
        team_counts=True,
        respawn_lives=True,
        combat=False,
        contract=False,  # a stage with drops needs combat under the contract
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    first = float(np.asarray(env.observation().enemy_alive_count)[0, 0])
    assert first == 2 + 15 * 2  # two opponents alive and 15 lives for each of the two learners
    assert env.rules is not None
    seen = []
    for _ in range(290):
        env.step(None)
        seen.append(float(np.asarray(env.observation().enemy_alive_count)[0, 0]))
    state = env.rules.respawn_state(env.batch)
    assert int(state["defenders_pool"][0]) < 30  # opponents died and came back, taking lives
    assert set(seen) == {first}
    while int(env.batch.tick) < 300:
        env.step(None)
    assert int(env.batch.tick) == 300
    after = env.observation()
    state = env.rules.respawn_state(env.batch)
    assert float(np.asarray(after.enemy_alive_count)[0, 0]) == state["defenders_alive"][0] + state["defenders_pool"][0]
    assert float(np.asarray(after.enemy_alive_count)[0, 0]) != first
    assert float(np.asarray(after.enemy_hint_age)[0, 0]) < 1.0
    assert float(np.asarray(after.enemy_deaths_since_hint)[0, 0]) == 0.0


def test_a_learner_dead_at_the_hint_tick_keeps_its_first_hint_in_the_env() -> None:
    config = Level1Config(
        stage=LEVEL1[RESPAWN_STAGE].stage,
        learners=2,
        opponents_count=2,
        rounds=2,
        episode_seconds=40.0,
        team_counts=True,
        respawn_lives=True,
        combat=False,
        contract=False,  # a stage with drops needs combat under the contract
    )
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    first = np.asarray(env.observation().enemy_alive_count)
    # The first round has no attacker wave left, so a dead learner stays dead; the second round still has them and
    # brings the learner back at once.
    index = env.batch.hooks.index(env.rules)
    waves = np.array(env.batch.hook_state[index]["waves"])
    waves[0, 0] = 0
    env.batch.hook_state[index]["waves"] = waves
    for _ in range(300):
        if int(env.batch.tick) >= 290:  # learner 0 is shot dead
            down = np.array(env.batch.state["alive"])
            down[:, 0] = False
            env.batch.state["alive"] = down
        env.step(None)
    assert int(env.batch.tick) == 300
    after = env.observation()
    alive = np.asarray(env.batch.state["alive"])[:, :2]
    count, age = np.asarray(after.enemy_alive_count), np.asarray(after.enemy_hint_age)
    assert (~alive).any()  # a learner of the first round is dead at the hint
    assert alive.any()  # and another is alive
    assert np.allclose(age[alive], 0.0)  # the living got the new hint
    assert np.allclose(age[~alive], 30.0, atol=0.2)  # the dead keep the hint of the start
    assert (count[~alive] == first[~alive]).all()


def test_kill_feed_deaths_count_up_between_hints_in_the_env() -> None:
    env = _env(RESPAWN_STAGE, team_counts=True, respawn_lives=True, combat=False)
    counts = []
    for _ in range(40):
        env.step(None)
        counts.append(float(np.asarray(env.observation().enemy_deaths_since_hint)[0, 0]))
    assert counts == sorted(counts)
    assert counts[0] == 0.0
    assert counts[-1] == env.death_counts[0, 2:].sum() > 0  # every enemy death, once the feed delay has passed


def test_lives_off_keeps_the_kill_feed_reading_and_the_old_width() -> None:
    waves = _env(RESPAWN_STAGE, team_counts=True, combat=False)
    obs = waves.observation()
    assert obs.enemy_hint_age is None
    assert obs.reinforce_hint is None
    lives = _env(RESPAWN_STAGE, team_counts=True, respawn_lives=True, combat=False)
    assert flat_input(lives.observation()).shape[-1] == flat_input(obs).shape[-1] + 5


def test_lives_without_team_counts_adds_no_input() -> None:
    env = _env(RESPAWN_STAGE, respawn_lives=True, combat=False)
    assert env.observation().enemy_alive_count is None
    assert env.observation().enemy_hint_age is None


def test_a_stage_without_respawns_shows_the_hints_of_a_server_that_gave_none() -> None:
    # The first stage plays one against one, so the rows of the players need one number in both.
    switches: dict[str, Any] = {"team_counts": True, "respawn_lives": True, "combat": False, "player_slots": 2}
    without, lives = _env(NO_RESPAWN_STAGE, **switches), _env(RESPAWN_STAGE, **switches)
    without.step(None)
    obs = without.observation()
    assert flat_input(obs).shape[-1] == flat_input(lives.observation()).shape[-1]
    never = silent((1,))
    for name, value in never.items():
        assert (np.asarray(getattr(obs, name)) == value).all(), name
