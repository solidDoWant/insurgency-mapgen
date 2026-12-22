"""The movement exam records how near the bot stopped to its goal."""

import numpy as np

from mapgen.sim.movementexam import scores, stopping_distances


def _episode(kind: str, final: float, closest: float, goal: float = 100.0) -> dict[str, object]:
    return {
        "kind": kind,
        "reached": True,
        "time": 1.0,
        "fell": False,
        "fall_lost": 0.0,
        "start_distance": goal,
        "final_distance": final,
        "closest_distance": closest,
    }


def test_scores_give_final_and_closest_distance_per_kind() -> None:
    episodes = [_episode("flat", d, d / 2) for d in (10.0, 20.0, 30.0, 40.0, 50.0)]
    episodes.append(_episode("drop", 7.0, 3.0, goal=500.0))
    out = scores(episodes)
    assert out["final_distance_flat"] == 30.0
    assert out["final_distance_p90_flat"] == 46.0
    assert out["closest_distance_flat"] == 15.0
    assert out["final_distance_drop"] == 7.0
    assert out["final_distance"] == 25.0  # median of 7, 10, 20, 30, 40, 50
    assert out["reach_radius"] == 64.0
    assert out["start_distance_p90_flat"] == 100.0
    assert out["start_distance_p90_drop"] == 500.0
    assert out["start_distance_p90"] == 300.0  # linear interpolation between the 5th and 6th sorted values


def test_an_episode_that_passes_the_goal_and_moves_away_has_a_closest_distance_below_its_final() -> None:
    steps = np.array([[50.0, 30.0], [10.0, 30.0], [40.0, 30.0]])  # episode 0 passes close, episode 1 never moves
    final, closest = stopping_distances(steps)
    assert final.tolist() == [40.0, 30.0]
    assert closest.tolist() == [10.0, 30.0]
