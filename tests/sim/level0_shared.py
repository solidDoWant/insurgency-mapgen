"""Shared level-0 episodes for tests: each one costs a compile of its reset and its steps, so tests that only read
an episode take it from here, and tests that need a policy of their own play it as one compiled scan.

docs/dev/README.md (Cheap simulator tests) says when to use what.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest import mock

import jax
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.level0env import Level0Config, Level0State, Policy, Rollout

# Eight short episodes. Two configurations that differ in anything but their knob ranges compile their own reset
# (about 6 s), and most differences also compile their own step (about 4 s), so a test uses this one unless it needs
# another. The time is long enough for the bot and the target to see each other in some episodes.
SMALL = Level0Config(batch=8, episode_seconds=3.0, map_seeds=2)

# The finished episodes kept, as NumPy arrays: a few hundred KiB each.
_KEPT_EPISODES = 8
_played: OrderedDict[tuple[str, int, Policy], Rollout] = OrderedDict()


@contextmanager
def quick_compiles() -> Generator[None]:
    """Compile with most of XLA's optimisations off: about a third less compile time without a warm cache, the same
    with one. The values can differ in the last digits from those of the programs the simulator really runs, and a
    test then no longer sees what the optimiser does. So use it only where a test asks if training runs at all, never
    where it pins values, compares bytes or measures time."""
    before = jax.config.read("jax_disable_most_optimizations")
    jax.config.update("jax_disable_most_optimizations", True)
    try:
        yield
    finally:
        jax.config.update("jax_disable_most_optimizations", before)


def tree_bytes(tree: object) -> bytes:
    """Every array of `tree` as bytes, in order."""
    return b"".join(np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(tree))


def _frozen(leaf: Any) -> np.ndarray:
    out = np.array(leaf)
    out.setflags(write=False)
    return out


def play(seed: int, config: Level0Config, policy: Policy) -> Rollout:
    """`level0env.rollout` from `seed`, played now, with NumPy arrays. A policy that is a plain function of its two
    arguments plays inside one compiled scan, as the scripted ones do, not step by step from Python. The program is
    kept by the function, so pass a module's function, not one made in the test."""
    known = level0env._SCANNABLE_POLICIES | {policy}
    with mock.patch.object(level0env, "_SCANNABLE_POLICIES", known):
        played = level0env.rollout(jax.random.key(seed), config, policy)
    return jax.tree.map(_frozen, played)


def episode(seed: int, config: Level0Config, policy: Policy) -> Rollout:
    """`play`, kept for the next test that asks for the same episode. Its arrays are read-only, so no test can change
    what another one reads. A test that compares two runs calls `play` twice instead."""
    # `gun` and the maps given as objects are not in the configuration's text.
    if config.fixed_maps is not None or config.region_sources is not None:
        raise ValueError("a configuration with its own maps has no name to keep its episode by: use play")
    key = (repr(config) + f"|gun={config.gun!r}", seed, policy)
    if key not in _played:
        _played[key] = play(seed, config, policy)
        while len(_played) > _KEPT_EPISODES:
            _played.popitem(last=False)
    _played.move_to_end(key)
    return _played[key]


def reset_shapes(config: Level0Config) -> tuple[Level0State, Any]:
    """The state and the observation `level0env.reset` gives for `config`, as shapes and types without values: traced,
    not compiled (about 0.3 s, not 6 s). Enough for a test that asks how large an array is or how often a function
    is called."""
    state, obs, _ = jax.eval_shape(lambda k: level0env.reset_counted(k, config), jax.random.key(0))
    return state, obs
