"""Replays of the exam episodes of a core run."""

from __future__ import annotations

from typing import Any

import numpy as np

from mapgen.sim import core_replays


def _lane(ticks: int, end: int) -> tuple[dict[str, Any], dict[str, Any]]:
    agents = 2
    state = {
        "pos": np.zeros((agents, 3), np.float32),
        "vel": np.zeros((agents, 3), np.float32),
        "yaw": np.zeros(agents, np.float32),
        "pitch": np.zeros(agents, np.float32),
        "stance": np.zeros(agents, np.int8),
        "health": np.full(agents, 100.0, np.float32),
        "alive": np.ones(agents, bool),
        "weapon": np.zeros(agents, np.int32),
        "clip": np.full(agents, 30, np.int16),
        "reserve": np.full(agents, 90, np.int16),
        "stage": np.int16(0),
        "progress": np.float32(0.0),
        "outcome": np.int8(0),
    }
    frames = {k: np.repeat(np.asarray(v)[None], ticks, axis=0) for k, v in state.items()}
    frames["kills"] = np.zeros((ticks, agents), np.int32)
    frames["deaths"] = np.zeros((ticks, agents), np.int32)
    frames["damage"] = np.zeros((ticks, agents), np.float32)
    frames["captured"] = np.zeros(ticks, bool)
    frames["reward"] = np.zeros(ticks, np.float32)
    frames["outcome"][end:] = 2
    first = state | {"team": np.array([2, 3], np.int8), "active": np.ones(agents, bool)}
    return first, frames


def test_an_episode_ends_with_the_round_is_thinned_and_lies_in_world_coordinates() -> None:
    first, frames = _lane(ticks=20, end=10)
    frames["clip"][4:, 1] = 29  # one round fired at tick 5
    frames["deaths"][4, 0] = 1
    frames["alive"][4:, 0] = False

    one = core_replays.episode(first, frames, (1000.0, -500.0), max_frames=7)

    assert (one["stride"], one["picked"]) == (3, [0, 3, 6, 9, 11])
    assert one["track"][0, 0].tolist() == [1000.0, -500.0, 0.0]
    assert one["shot"][:, 1].tolist() == [0, 0, 1, 0, 0]
    assert one["alive"][:, 0].tolist() == [1, 1, 0, 0, 0]
    assert one["outcome"] == "defenders won"
    assert {"type": "death", "tick": 2, "bot": 0} in one["events"]
