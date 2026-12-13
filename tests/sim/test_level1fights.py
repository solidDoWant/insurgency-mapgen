"""Fight lengths: the seconds from first contact to the end of the engagement, and the discount sized from them."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mapgen.sim import level1fights
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.level1env import Level1Config
from mapgen.sim.level1fights import fight_seconds, percentile
from mapgen.sim.level1observations import Recording
from mapgen.sim.level1trainer import Level1TrainConfig, discount_for, gae_lambda_for
from mapgen.sim.screen import load_sim_map

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"


def _recording(sight_steps: set[int], death_steps: set[int], steps: int = 20, step_seconds: float = 0.5) -> Recording:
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


@pytest.mark.parametrize("horizon", [2.0, 8.0, 20.0])
def test_the_discount_reaches_one_over_e_at_the_horizon_whatever_the_step(horizon: float) -> None:
    for step in (0.05, 0.1, 0.4):
        assert discount_for(horizon, step) ** (horizon / step) == pytest.approx(math.exp(-1.0))


def test_the_advantage_credit_decays_by_one_over_e_over_its_horizon() -> None:
    gamma = discount_for(12.0)
    lam = gae_lambda_for(6.0, gamma)
    assert (gamma * lam) ** (6.0 / 0.1) == pytest.approx(math.exp(-1.0))
    assert gae_lambda_for(30.0, gamma) == 1.0


def test_the_default_discount_covers_a_fight_of_the_measured_length() -> None:
    cfg = Level1TrainConfig()
    assert cfg.gamma == pytest.approx(discount_for(level1fights_horizon()))
    assert cfg.gamma ** (level1fights_horizon() / 0.1) == pytest.approx(math.exp(-1.0))


def level1fights_horizon() -> float:
    from mapgen.sim.level1trainer import DISCOUNT_HORIZON_SECONDS  # noqa: PLC0415

    return DISCOUNT_HORIZON_SECONDS


def test_the_measurement_is_the_same_bytes_twice() -> None:
    config = Level1Config(stage=LEVEL1_1V1.stage, rounds=2, episode_seconds=3.0)
    sim = load_sim_map(BSP)
    first = level1fights.measure([sim], config, groups=1, tables_for=level1fights._tables)
    second = level1fights.measure([sim], config, groups=1, tables_for=level1fights._tables)
    assert first == second
    assert first["schema_version"] == level1fights.SCHEMA_VERSION
    assert first["rounds"] == 2
    assert first["seconds"] == sorted(first["seconds"])
