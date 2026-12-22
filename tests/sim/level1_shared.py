"""Shared pieces for tests that build level-1 environments.

A `Level1Env` keeps its compiled ticks for the next env whose hooks have equal settings, about eight programs that take
15 s to compile and 3 s to load. A plugged level 0 is one of those settings, and `Level1Env` wraps it in new functions
for each env, so no two envs over a level 0 share a program. `one_program_per_level0` makes them share.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any

import jax
import pytest

from mapgen.sim import level1env


@pytest.fixture(autouse=True, scope="module")
def one_program_per_level0() -> Iterator[None]:
    """For a module that imports it: envs over the same level 0 (the same function and the same parameter arrays) get
    the same wrapped function, and so share their compiled ticks. The two wrappers are pure functions of their
    arguments. A level 0 made anew for each env still compiles for each."""
    ruled, freeze = functools.cache(level1env.under_order_rules), level1env.frozen_level0
    # The parameters are held, so an id is not used again while its entry is here.
    kept: dict[Any, tuple[Any, Callable[..., Any]]] = {}

    def frozen(level0: Any, params: Any) -> Callable[..., Any]:
        leaves, tree = jax.tree.flatten(params)
        key = (level0, tree, tuple(id(leaf) for leaf in leaves))
        if key not in kept:
            kept[key] = (leaves, freeze(level0, params))
        return kept[key][1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level1env, "under_order_rules", ruled)
        patch.setattr(level1env, "frozen_level0", frozen)
        yield
