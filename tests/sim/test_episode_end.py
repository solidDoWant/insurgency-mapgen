import numpy as np
import pytest

from mapgen.sim.trainer import _episode_end


def _done(ticks: int, first: int | None) -> np.ndarray:
    flags = np.zeros(ticks, bool)
    if first is not None:
        flags[first:] = True
    return flags


@pytest.mark.parametrize(
    ("first", "expected"),
    [
        (15, {"tick": 16, "kind": "goal"}),  # the bots first stand at the goal on the frame after the ending step
        (0, {"tick": 1, "kind": "goal"}),
        (89, {"tick": 89, "kind": "goal"}),  # ended on the last step: the last frame
        (None, {"tick": 89, "kind": "time"}),
    ],
)
def test_an_episode_ends_the_frame_after_its_goal_step_or_at_the_time_limit(
    first: int | None, expected: dict[str, object]
) -> None:
    assert _episode_end(_done(90, first)) == expected
