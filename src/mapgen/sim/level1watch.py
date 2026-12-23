"""The watch over level 1's utility orders, as compiled functions of the flat state `utility.TEAM.*` in
`Level1Env.remembers`, rounds on axis 0: `setup` before the first tick, `hold` when orders are given, `watch` after
each step. When an order is done is the one rule of `mapgen.sim.utilityorder`.

Each bot has the ordered kind (an `explosive_use.ALL_KINDS` index, -1 for no order), the area Y (an id), the tick the
order arrived, the tick its item went off in Y in time (-1: not yet) and why it failed."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import C4
from mapgen.sim.ordercontract import CHARGE_DEADLINE, UTILITY_DEADLINE
from mapgen.sim.utilityorder import item_went_off

# Why a utility order failed: it did not; no item of the ordered kind at its arrival, or the stage has that kind off;
# the deadline passed before its item went off in Y.
UTILITY_NOT_FAILED, UTILITY_NO_KIT, UTILITY_LATE = 0, 1, 2
_STATE: Final = ("kind", "area", "since", "done", "failed")
_FILL: Final = {"kind": -1, "area": -1, "since": 0, "done": -1, "failed": UTILITY_NOT_FAILED}
# The entries of the explosives' state that the rule reads.
OWN_KEYS: Final = (
    "command_state",
    "command_tick",
    "command_kind",
    "command_target",
    "blast_tick",
    "drop_area",
    "drop_tick",
    "local",
    "charge_blast_tick",
    "charge_near",
)


def setup(rounds: int, team: int, players: int) -> dict[str, np.ndarray[Any, Any]]:
    """The state of one team with no order."""
    return {
        f"utility.{team}.{name}": np.full((rounds, players), _FILL[name], np.int8 if name == "failed" else np.int32)
        for name in _STATE
    }


def deadline_ticks(seconds: float) -> int:
    """The most ticks from an order's arrival that are at most `seconds`: the deadline is compared in whole ticks."""
    bound = seconds + 1e-6
    ticks = int(bound / TICK)
    while ticks * TICK > bound:
        ticks -= 1
    while (ticks + 1) * TICK <= bound:
        ticks += 1
    return ticks


@jax.jit
def charge_order(wanted: Any, players: Any, kind: Any, area: Any) -> Any:
    """The explosives' `charge_order` (R x A, the area id that each agent's charge order names, -1 for none) after the
    orders `kind` and `area` (R x L) of the agents `players`: they judge a charge's blast by it at that moment."""
    return wanted.at[:, players].set(jnp.where(kind == C4, area, -1).astype(wanted.dtype))


@jax.jit
def _hold(  # noqa: PLR0917 - the parts of one order
    old: Mapping[str, Any], new: Any, kind: Any, area: Any, tick: Any, counts: Any, on: Any
) -> dict[str, Any]:
    # A stage without fire holds no counts of the fire kinds: such an order fails like one for any kind that is off.
    counts = jnp.pad(counts, ((0, 0), (0, 0), (0, on.shape[0] - counts.shape[-1])))
    first = jnp.maximum(kind, 0)
    carried = jnp.take_along_axis(counts, first[..., None], axis=2)[..., 0] > 0
    failed = jnp.where((kind < 0) | (on[first] & carried), UTILITY_NOT_FAILED, UTILITY_NO_KIT)
    value = {"kind": kind, "area": area, "since": jnp.full_like(kind, tick), "done": jnp.full_like(kind, -1)}
    value["failed"] = failed
    return {name: jnp.where(new, value[name], old[name]).astype(old[name].dtype) for name in _STATE}


def hold(
    memory: Mapping[str, Any], *, team: int, new: Any, kind: Any, area: Any, tick: Any, counts: Any, on: Any
) -> dict[str, Any]:
    """`memory` with the orders given at `tick` to the bots of `new` (R x L): `kind` and `area` (R x L, -1 for an
    order with no utility). `counts` (R x L x K) are the explosives each bot carries, `on` the switch of each kind of
    `ALL_KINDS`."""
    old = {name: memory[f"utility.{team}.{name}"] for name in _STATE}
    got = _hold(old, new, kind, area, tick, counts, on)
    return {**memory, **{f"utility.{team}.{name}": value for name, value in got.items()}}


@functools.partial(jax.jit, static_argnames=("agents",))
def _watch(  # noqa: PLR0917 - what one tick shows
    state: Mapping[str, Any],
    own: Mapping[str, Any],
    ids: Any,
    players: Any,
    areas: Any,
    tick: Any,
    limits: tuple[Any, Any],
    agents: int,
) -> tuple[Any, Any]:
    kind, since, done, failed = state["kind"], state["since"], state["done"], state["failed"]
    # The ticks each order has from its arrival: a charge's and any other's.
    limit = jnp.where(kind == C4, limits[0], limits[1])
    open_ = (done < 0) & (failed == UTILITY_NOT_FAILED) & (kind >= 0)
    if own:
        each = jax.vmap(item_went_off, in_axes=(0, None, None, None, 0, 0, 0, 0))
        went, blast = each(own, ids, agents, players, areas, since, kind, state["area"])
        hit = went & open_ & (blast - since <= limit)
        done = jnp.where(hit, blast, done).astype(done.dtype)
        open_ &= ~hit
    late = open_ & (tick - since > limit)
    return done, jnp.where(late, UTILITY_LATE, failed).astype(failed.dtype)


def watch(
    memory: Mapping[str, Any],
    *,
    team: int,
    tick: Any,
    own: Mapping[str, Any],
    ids: Any,
    players: Any,
    areas: Any,
    agents: int,
) -> dict[str, Any]:
    """`memory` after the items that went off: each order whose item went off in Y in time is done, and each one still
    pending once the deadline has passed is late. `own` are the `OWN_KEYS` entries of the explosives' state (empty
    without explosives), `ids` the nav area id of each area row, `players` (L) the agent indices of the team, `areas`
    (R x L) the area id each of them stands in and `agents` the number of agents."""
    state = {name: memory[f"utility.{team}.{name}"] for name in _STATE}
    limits = (deadline_ticks(CHARGE_DEADLINE), deadline_ticks(UTILITY_DEADLINE))
    done, failed = _watch(state, own, ids, players, areas, tick, limits, agents)
    return {**memory, f"utility.{team}.done": done, f"utility.{team}.failed": failed}


__all__ = [
    "OWN_KEYS",
    "UTILITY_LATE",
    "UTILITY_NOT_FAILED",
    "UTILITY_NO_KIT",
    "charge_order",
    "deadline_ticks",
    "hold",
    "setup",
    "watch",
]
