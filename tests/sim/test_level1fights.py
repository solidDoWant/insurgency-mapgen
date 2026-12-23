"""Fight lengths: the seconds from first contact to the end of the engagement."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mapgen.sim import level1fights
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config
from mapgen.sim.level1fights import contact_to_end_seconds, fight_seconds, percentile
from mapgen.sim.level1observations import Recorder, Recording
from mapgen.sim.level1trainer import Level1InputError, Level1TrainConfig, discount_for, gae_lambda_for
from tests.sim.film_by_steps import FilmSteps
from tests.sim.support import load_world

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _recording(
    sight_steps: set[int],
    death_steps: set[int],
    steps: int = 20,
    step_seconds: float = 0.5,
    over_at: int | None = None,
) -> Recording:
    """Two bots on opposite teams; `sight_steps` are the steps at which they see each other and `death_steps` the
    steps at which the second one dies."""
    alive = np.ones((steps, 2), np.bool_)
    for t in range(steps):
        alive[t, 1] = not any(d <= t for d in death_steps)
    sight = np.zeros((steps, 2, 2), np.bool_)
    for t in sight_steps:
        sight[t, 0, 1] = True
    zeros = np.zeros((steps, 2), np.bool_)
    return Recording(
        step_seconds=step_seconds,
        learner=np.array([True, False]),
        alive=alive,
        area=np.zeros((steps, 2), np.int64),
        sight=sight,
        fired=zeros,
        reload_started=zeros,
        throws=np.zeros((steps, 2), np.int64),
        goal_kind="take",
        goal_area=0,
        round_over=None if over_at is None else np.arange(steps) >= over_at,
    )


def test_a_fight_runs_from_first_contact_to_the_last_step_in_sight() -> None:
    assert fight_seconds(_recording({3, 4, 9}, set())) == (9 - 3) * 0.5


def test_a_death_after_contact_ends_the_fight_later_than_the_last_sight() -> None:
    assert fight_seconds(_recording({3, 4}, {12})) == (12 - 3) * 0.5


def test_a_round_without_contact_has_no_fight() -> None:
    assert fight_seconds(_recording(set(), {5})) is None


def test_the_percentile_interpolates_between_lengths() -> None:
    assert percentile([0.0, 10.0], 90.0) == pytest.approx(9.0)
    assert percentile([], 90.0) == 0.0


def test_contact_to_end_stops_at_the_rounds_own_end() -> None:
    assert contact_to_end_seconds(_recording({3}, set(), over_at=12)) == (12 - 3) * 0.5


def test_sight_after_the_round_is_over_is_not_part_of_the_fight() -> None:
    assert fight_seconds(_recording({3, 4, 5, 15, 16}, set(), over_at=12)) == (5 - 3) * 0.5
    assert fight_seconds(_recording({13, 14}, set(), over_at=12)) is None


def test_contact_to_end_runs_to_the_last_step_of_the_round() -> None:
    assert contact_to_end_seconds(_recording({3, 4}, set())) == (19 - 3) * 0.5
    assert contact_to_end_seconds(_recording(set(), set())) is None


def test_the_default_horizons_give_the_discount_and_lambda_of_the_decision_step() -> None:
    cfg = Level1TrainConfig()
    assert cfg.gamma == 0.99
    assert cfg.gae_lambda == 0.95


@pytest.mark.parametrize("horizon", [2.0, 10.0, 20.0])
def test_a_horizon_gives_the_same_discount_per_second_whatever_the_step(horizon: float) -> None:
    per_second = discount_for(horizon, 0.1) ** 10
    for step in (0.05, 0.2, 0.5):
        assert discount_for(horizon, step) ** (1.0 / step) == pytest.approx(per_second)
    assert gae_lambda_for(horizon, 0.25) == discount_for(horizon, 0.25)


def test_the_measurement_is_the_same_bytes_twice() -> None:
    config = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=3.0)
    sim = load_world(BSP)
    first = level1fights.measure([sim], config, groups=1, tables_for=level1fights._tables)
    second = level1fights.measure([sim], config, groups=1, tables_for=level1fights._tables)
    assert first == second
    assert first["schema_version"] == level1fights.SCHEMA_VERSION
    assert first["rounds"] == 2
    assert len(first["contact_to_end_seconds"]) == first["fights"]
    assert first["seconds"] == sorted(first["seconds"])


def test_a_horizon_not_longer_than_the_decision_step_is_refused() -> None:
    with pytest.raises(Level1InputError):
        discount_for(0.1)


def test_the_recorder_marks_each_rounds_own_end() -> None:
    """Three rounds of a stub batch end at steps 2, 5 and never; the batch is done only when all are over."""
    rounds, agents, steps = 3, 2, 8
    ends = [2, 5, steps + 1]
    batch = SimpleNamespace(
        team=np.array([LEARNER_TEAM, OPPONENT_TEAM]),
        area_ids=np.zeros((rounds, agents), np.int64),
        state={"alive": np.ones((rounds, agents), bool), "area_index": np.zeros((rounds, agents), np.int64)},
        hook_state=[],
        geometry=SimpleNamespace(ids=np.zeros(1, np.int64)),
        tick=0,
        pair_sight=lambda state, tick: np.zeros((agents, agents), bool),
    )
    batch.state["round_over"] = np.zeros(rounds, bool)
    env = SimpleNamespace(batch=batch, remembers={}, config=SimpleNamespace(combat=False))
    recorder = Recorder(env, LEARNER_TEAM, "take", 0)
    played = FilmSteps(env, recorder.entries, sight=True)
    truth = [batch.state["round_over"].copy()]
    for t in range(1, steps + 1):
        batch.state["round_over"] = np.array([t >= end for end in ends])
        played.step()
        truth.append(batch.state["round_over"].copy())
    expected = np.stack(truth)  # T x R
    assert len({int(np.argmax(expected[:, r])) for r in range(rounds)}) > 1
    for r, rec in enumerate(recorder.recordings(played.film())):
        assert rec.round_over is not None
        np.testing.assert_array_equal(rec.round_over, expected[:, r])
        assert not rec.round_over[0]
        assert not (rec.round_over[:-1] & ~rec.round_over[1:]).any()
