"""Exam results by the range at which an episode began."""

import pytest

from mapgen.sim import movementexam
from mapgen.sim.ranges import RangeEpisode, bucket_of, summarise


@pytest.mark.parametrize(
    ("distance", "bucket"),
    [
        (0.0, "close"),
        (299.9, "close"),
        (300.0, "mid"),
        (999.9, "mid"),
        (1000.0, "long"),
        (2999.9, "long"),
        (3000.0, None),
    ],
)
def test_a_distance_falls_in_the_bucket_at_its_edges(distance: float, bucket: str | None) -> None:
    assert bucket_of(distance) == bucket


def test_each_bucket_reports_its_hand_computed_results() -> None:
    episodes = [
        RangeEpisode(100.0, hits=2, counted=10, first_hit=1.0, reached=True),
        RangeEpisode(200.0, hits=0, counted=10, first_hit=None, reached=False),
        RangeEpisode(500.0, hits=3, counted=12, first_hit=2.0, reached=True),
        RangeEpisode(5000.0, hits=9, counted=9, first_hit=0.1, reached=True),
    ]
    out = summarise(episodes, 6.0, reach=True)
    assert out["episodes_close"] == 2.0
    assert out["hit_rate_close"] == 0.1  # 2 hits over 20 counted steps
    assert out["time_to_first_hit_close"] == 3.5  # (1.0 + the 6 s episode with no hit) / 2
    assert out["reach_rate_close"] == 0.5
    assert out["episodes_mid"] == 1.0
    assert out["hit_rate_mid"] == 0.25
    assert out["time_to_first_hit_mid"] == 2.0
    assert out["reach_rate_mid"] == 1.0


def test_a_bucket_with_no_episode_has_a_zero_count_and_no_rates() -> None:
    out = summarise([RangeEpisode(100.0, hits=1, counted=4, first_hit=0.5)], 6.0, reach=True)
    assert out["episodes_long"] == 0.0
    assert out["hit_rate_long"] is None
    assert out["time_to_first_hit_long"] is None
    assert out["reach_rate_long"] is None


def test_an_exam_without_hits_reports_no_hit_keys() -> None:
    out = summarise([RangeEpisode(100.0, reached=True)], 6.0, hits=False, reach=True)
    assert not any(k.startswith(("hit_rate", "time_to_first_hit")) for k in out)
    assert out["reach_rate_close"] == 1.0


def test_the_movement_scores_count_episodes_by_goal_distance() -> None:
    episode = {
        "kind": "flat",
        "reached": True,
        "time": 1.0,
        "fell": False,
        "fall_lost": 0.0,
        "goal_distance": 600.0,
        "final_distance": 1.0,
        "closest_distance": 1.0,
    }
    out = movementexam.scores(
        [
            {**episode, "start_distance": 250.0},
            {**episode, "start_distance": 350.0, "reached": False},
            {**episode, "start_distance": 400.0},
        ]
    )
    assert out["episodes_close"] == 1.0
    assert out["episodes_mid"] == 2.0
    assert out["reach_rate_mid"] == 0.5
    assert "reach_rate_long" not in out
    assert out["episodes_long"] == 0.0


def test_the_hit_rate_in_sight_counts_only_the_steps_in_sight() -> None:
    out = summarise([RangeEpisode(1500.0, hits=2, counted=20, first_hit=1.0, seen=8)], 6.0)
    assert out["hit_rate_in_sight_long"] == 0.25
    assert out["hit_rate_long"] == 0.1
    assert out["hit_rate_in_sight_mid"] is None


def test_the_in_sight_hit_rate_counts_only_the_hits_among_the_steps_in_sight() -> None:
    # Three hits in all, one of them on a step the target was not in sight: 1 hit over 2 steps in sight.
    episodes = [RangeEpisode(100.0, hits=3, counted=10, seen=2, seen_hits=1)]
    out = summarise(episodes, 6.0)
    assert out["hit_rate_in_sight_close"] == 0.5
    assert out["hit_rate_close"] == 0.3
