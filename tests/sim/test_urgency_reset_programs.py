"""Episodes drawn at different fixed urgencies come from one compiled reset."""

from dataclasses import replace
from typing import Any

import jax
import numpy as np

from mapgen.sim import level0env


def test_resets_at_different_fixed_urgencies_share_one_compiled_program() -> None:
    base = level0env.Level0Config(batch=3, urgency=True)
    before = len(level0env._RESETS)
    for value in (0.25, 0.5, 0.75):
        state, _ = level0env.reset(jax.random.key(1), replace(base, urgency_value=value))
        np.testing.assert_array_equal(np.asarray(state.urgency), np.full(3, value, np.float32))
    assert len(level0env._RESETS) - before == 1
    program: Any = level0env._compiled_reset(replace(base, urgency_value=0.5))
    assert program._cache_size() == 1
