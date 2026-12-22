"""A bot gains nothing in an exam from hits that it scores while its order says to hold fire."""

from types import SimpleNamespace
from typing import Any

import numpy as np

from mapgen.sim import level0env, ranges

STEPS, EPISODES = 10, 4
HOLDS = np.arange(EPISODES) % 2 == 1  # every second episode orders no fire


def _played(hit: np.ndarray, order_fire: np.ndarray | None) -> Any:
    shape = (STEPS, EPISODES)
    on = np.ones(shape, np.bool_)
    values = dict.fromkeys(level0env.StepInfo._fields)
    info = level0env.StepInfo(**{**values, "counted": on, "in_sight": on, "hit": hit, "reached": on})  # type: ignore[arg-type]
    spot = np.zeros((*shape, 3))
    seen = SimpleNamespace(position=spot, target_position=spot + 100.0)
    return SimpleNamespace(observations=seen, info=info._replace(order_fire=order_fire))


def _rates(played: Any) -> tuple[Any, ...]:
    sight = level0env.sight_scores(played.info, 0.1)
    near = ranges.summarise(ranges.from_rollout(played, 0.1), STEPS * 0.1)
    names = ("hit_rate_in_sight_close", "time_to_first_hit_close")
    return (sight["hit_rate_in_sight"], sight["hits_per_visible_second"], *(near[n] for n in names))


def test_a_bot_that_fires_against_its_order_scores_as_one_that_obeys() -> None:
    order = np.broadcast_to(~HOLDS, (STEPS, EPISODES))
    always = np.broadcast_to((np.arange(STEPS) % 2 == 1)[:, None], (STEPS, EPISODES))
    obeys = _rates(_played(always & order, order))
    assert _rates(_played(always, order)) == obeys
    assert obeys[0] == 0.5
    # Without orders every hit counts, and half of the episodes without a hit lower the rate.
    assert _rates(_played(always & order, None))[0] == 0.25


def test_a_bot_that_misses_when_ordered_to_fire_is_not_saved_by_its_other_hits() -> None:
    order = np.broadcast_to(~HOLDS, (STEPS, EPISODES))
    assert _rates(_played(~order, order))[:3] == (0.0, 0.0, 0.0)
