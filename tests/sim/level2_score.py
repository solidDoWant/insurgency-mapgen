"""What level 2's memory counts of a made-up tick."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxbatch import device_tree
from mapgen.sim.level2env import Level2Env
from mapgen.sim.level2memory import SCORE_READ


def scores_of(env: Level2Env, change: Callable[[dict[str, Any], dict[str, Any]], None]) -> dict[str, Any]:
    """What a tick of `env` adds to each score when `change` is all that happens in it. `change` writes to the core
    state and the rules' state (NumPy arrays, rounds first). `env` itself stays as it is."""
    batch = env.batch
    rules = batch.hooks.index(env.rules)
    states = [device_tree(batch.state), *(device_tree(own) for own in batch.hook_state)]
    core, *owns = [{name: np.array(value) for name, value in state.items()} for state in states]
    tick = batch.tick + 1
    _, owns = jax.vmap(lambda c, o: env.memory.before(batch, c, o, tick=tick))(core, owns)
    owns = [{name: np.array(value) for name, value in own.items()} for own in owns]
    change(core, owns[rules])
    sight = jnp.zeros((*core["alive"].shape, core["alive"].shape[1]), bool)
    after = jax.vmap(lambda c, o, s: env.memory.after(batch, c, o, seen={"sight": s}, tick=tick))(core, owns, sight)
    return {name: np.asarray(after[env._memory][name]) - owns[env._memory][name] for name in SCORE_READ}
