"""The policies of level 1 that decide with a network, inside a compiled play (`mapgen.sim.level1loop`) or step by step:
the goal of the task as the first order, and then the learned network, sampled from a key or greedy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import Action, Observation
from mapgen.sim.level1heads import (
    choose,
    head_masks,
    heads_terms,
    orders_from_choices,
    pack_choices,
    pack_masks,
    urgency_values,
)
from mapgen.sim.level1learned import action_for_rows, critic_input, network_input
from mapgen.sim.level1policy import CompiledPolicy, ScriptedLevel1Policy


class Row(NamedTuple):
    """What the learner keeps of a decision: rounds and learners first (R x L ...)."""

    areas: Any
    mask: Any
    flat: Any
    row: Any
    log_prob: Any
    value: Any
    valid: Any
    # With the heads: the choice of each head (R x L x heads) and the masks it was made under (R x L x choices).
    choice: Any = None
    head_mask: Any = None
    # What only the value head reads (`level1learned.critic_input`, R x L x width).
    critic: Any = None


@dataclass(frozen=True)
class _DecideNetwork:
    net: AreaNet
    script: Any
    greedy: bool

    def __call__(self, inputs: dict[str, Any], state: Any, obs: Observation, call: Any) -> tuple[Any, Any, Any]:
        opening, _ = self.script.play(inputs["script"], state, obs)
        action, row = self._learned(inputs, obs, call)
        first = call == 0
        # The first order is the goal of the task, and the decision teaches nothing.
        blank = row._replace(**{n: jnp.zeros_like(v) for n, v in self._made(row).items()})
        pick = lambda a, b: jnp.where(first, a, b)  # noqa: E731
        return _merged(first, opening, action), state, jax.tree.map(pick, blank, row)

    @staticmethod
    def _made(row: Row) -> dict[str, Any]:
        names = ("row", "log_prob", "value", "valid", "choice", "head_mask")
        return {n: getattr(row, n) for n in names if getattr(row, n) is not None}

    def _learned(self, inputs: dict[str, Any], obs: Observation, call: Any) -> tuple[Action, Row]:
        """The network's decision and what the learner keeps of it."""
        flat = network_input(obs)
        # Only training reads the value, so a policy that plays greedily fits a game without the critic's team state.
        critic = None if self.greedy else critic_input(obs)
        scores, value, *extra = self.net.apply(inputs["params"], obs.area_features, obs.area_mask, flat, critic)
        key = jax.random.fold_in(jax.random.wrap_key_data(inputs["key"]), call)
        row = jnp.argmax(scores, axis=-1) if self.greedy else jax.random.categorical(key, scores, axis=-1)
        log_prob = jnp.take_along_axis(jax.nn.log_softmax(scores, axis=-1), row[..., None], axis=-1)[..., 0]
        choice = mask = None
        if self.net.action_heads:
            choices = choose(obs, extra[0], None if self.greedy else jax.random.fold_in(key, 1))
            choice, mask = pack_choices(choices), pack_masks(head_masks(obs))
            log_prob = log_prob + heads_terms(extra[0], choice, mask).log_prob
            action = action_for_rows(obs, row, urgency_values(choices.urgency) if self.net.urgency else None)
            action = action._replace(orders=orders_from_choices(obs, choices, row))
        else:
            action = action_for_rows(obs, row)
        valid = obs.alive & obs.area_mask.any(axis=-1)
        kept = Row(
            obs.area_features,
            obs.area_mask,
            flat,
            row.astype(jnp.int32),
            jnp.asarray(log_prob, jnp.float32),
            jnp.asarray(value, jnp.float32),
            valid,
            choice,
            mask,
            critic,
        )
        return action, kept


def _merged(first: Any, a: Any, b: Any) -> Any:
    """Every field of `a` where `first`, else of `b`. A field that one of them leaves out is 0 there."""
    if a is None and b is None:
        return None
    if hasattr(a, "_fields") or hasattr(b, "_fields"):
        some = a if a is not None else b
        return type(some)(*(_merged(first, getattr(a, n, None), getattr(b, n, None)) for n in some._fields))
    a = jnp.zeros_like(b) if a is None else a
    b = jnp.zeros_like(a) if b is None else b
    return jnp.where(first, a, b)


class Network(CompiledPolicy):
    """The learned policy: the goal of `opening` as its first order, then `net` with `params`, sampled from `key`
    (None: greedy)."""

    def __init__(self, opening: ScriptedLevel1Policy, net: AreaNet, params: Any, key: Any = None) -> None:
        self.opening, self.net, self.params, self.key = opening, net, params, key

    def compiled(self, bots: int) -> tuple[_DecideNetwork, dict[str, Any], Any]:
        decide, inputs, state = self.opening.compiled(bots)
        key = jax.random.key(0) if self.key is None else self.key
        data = jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key
        given = {"script": inputs, "params": self.params, "key": data}
        return _DecideNetwork(self.net, decide, self.key is None), given, state


__all__ = ["Network", "Row"]
