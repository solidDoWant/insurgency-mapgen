"""Level 2 discounts a decision by the time to the next one, worked out by hand from known rewards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level2stage
from mapgen.sim.constants import TICK
from mapgen.sim.level2env import RewardWeights
from mapgen.sim.level2memory import MEMBER_SCORES, ROUND_SCORES

D = level2stage.DISCOUNT_PER_SECOND
EVERY = level2stage.SECOND_TICKS
SECOND = EVERY * TICK


def test_the_rows_of_a_play_in_one_call_are_discounted_by_the_time_between_decisions() -> None:
    """Five seconds, the last one cut in half. Decisions at seconds 0, 2 and 4; the first bot kills at seconds 1, 3
    and 4, each worth 1. The values are 0 and lambda is 1, so the targets are the discounted returns."""
    brought = {name: jnp.zeros((1, 5), jnp.int32) for name in ROUND_SCORES}
    brought |= {name: jnp.zeros((1, 5, 2), jnp.int32) for name in MEMBER_SCORES}
    brought["member_kills"] = brought["member_kills"].at[0, jnp.asarray([1, 3, 4]), 0].set(1)
    _, target, _ = level2stage._learned_rows(
        brought,
        jnp.zeros((1, 5, 2), jnp.int32),
        jnp.asarray([[True, False, True, False, True]]),
        jnp.zeros((1, 5, 2), jnp.float32),
        (jnp.int32(0), jnp.int32(4 * EVERY + EVERY // 2)),
        jnp.zeros(1),
        (jnp.float32(0.0), jnp.float32(1.0)),
        players=(0, 1),
        defends=False,
        weights=RewardWeights(life=1.0),
        every=EVERY,
        objectives=1,
    )
    last = 1.0
    middle = 1.0 + D ** (2 * SECOND) * last
    first = 1.0 + D ** (2 * SECOND) * middle
    np.testing.assert_allclose(np.asarray(target)[0, [0, 2, 4], 0], [first, middle, last], rtol=1e-6)


class _Env:
    """What `_play` reads of an environment: two bots, one round, five seconds of play."""

    def __init__(self) -> None:
        self.time = 0.0
        self.config = SimpleNamespace(learner="attack", rounds=1)
        self.batch = SimpleNamespace(state={"stages_done": np.zeros(1)})
        self._objectives = 1

    @property
    def done(self) -> bool:
        return self.time >= 5.0

    def playing(self, recorder: Any, opponent: Any) -> Any:
        if self.time in (0.0, 2.0, 4.0):
            row = [np.zeros((1, 2)) for _ in range(10)]
            recorder.calls.append(row)
            recorder.alive.append(np.ones((1, 2), bool))
            recorder.stages.append(np.zeros(1))
        self.time += 1.0
        yield from ()

    def spirit_credit(self, spirit: float, side: str) -> np.ndarray[Any, Any]:
        return np.zeros((1, 2))

    def _players(self, side: str) -> np.ndarray[Any, Any]:
        return np.arange(2)


def test_the_rows_of_a_play_through_the_host_hold_the_time_between_decisions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(level2stage, "_kit_rows", lambda *args: None)
    recorder = SimpleNamespace(calls=[], kit_calls=[], alive=[], stages=[])
    playing = level2stage._play(_Env(), recorder, None, 0.0, 60.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(StopIteration) as end:
        next(playing)
    np.testing.assert_array_equal(end.value.value.seconds, [2.0, 2.0, 1.0])
