"""Learners for tests of level 1's training plays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim.level1cache import attacks_cache
from mapgen.sim.level1env import Level1Env, Observation
from mapgen.sim.level1exam import Task
from mapgen.sim.level1heads import head_masks, pack_choices, pack_masks, scripted_choices
from mapgen.sim.level1learned import critic_input, network_input
from mapgen.sim.level1players import Row
from mapgen.sim.level1policy import CompiledPolicy, ScriptedLevel1Policy


@dataclass(frozen=True)
class _Demonstrates:
    script: Any

    def __call__(self, inputs: Any, state: Any, obs: Observation, call: Any) -> tuple[Any, Any, Any]:
        action, state, _ = self.script(inputs, state, obs, call)
        hit = (jnp.asarray(obs.area_ids) == action.area[..., None]) & obs.area_mask
        heads = obs.magazine_capacity is not None
        zero = jnp.zeros(hit.shape[:-1], jnp.float32)
        made = {
            "row": hit.argmax(axis=-1).astype(jnp.int32),
            "log_prob": zero,
            "value": zero,
            "valid": obs.alive & hit.any(axis=-1),
            "choice": pack_choices(scripted_choices(obs)) if heads else None,
            "head_mask": pack_masks(head_masks(obs)) if heads else None,
        }
        # The first order is the goal of the task: it teaches nothing.
        made = jax.tree.map(lambda x: jnp.where(call == 0, jnp.zeros_like(x), x), made)
        row = Row(obs.area_features, obs.area_mask, network_input(obs), critic=critic_input(obs), **made)
        return action, state, row


class Demonstrator(CompiledPolicy):
    """The scripted policy, which records the row of the area it chooses; a fixed learner for checks of the rewards and
    the loss."""

    def __init__(self, env: Level1Env, task: Task) -> None:
        self._script = ScriptedLevel1Policy(env, task.area, attacks_cache=attacks_cache(task))

    def compiled(self, bots: int) -> tuple[Any, Any, Any]:
        decide, inputs, state = self._script.compiled(bots)
        return _Demonstrates(decide), inputs, state
