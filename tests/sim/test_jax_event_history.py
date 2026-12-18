"""The batched team observation carries each player's last events, as the one-round observation lists them."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, JaxTeam
from mapgen.sim.policy import DECISION_STEP, EVENT_HISTORY, EVENT_KINDS, Event, TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# The decision steps (a decision is every fourth tick at most) from which the counterattack holds.
FROM_TICK = 40


class _Counterattack:
    """Raises the counterattack flag from `FROM_TICK` on, as the checkpoint rules do."""

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        return {}

    def tick(self, batch: JaxBatch, core: Any, own: Any, *, sight: Any, key: Any, tick: Any) -> tuple[Any, Any]:
        return {**core, "counterattack": tick >= FROM_TICK}, own


def _watch(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    return orders, jnp.stack([obs.event_kind.astype(jnp.float32), obs.event_time])


def _batch(rounds: int = 2) -> JaxBatch:
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    teams = {ATTACK: JaxTeam(_watch, lambda players: jnp.zeros((2, players, EVENT_HISTORY)), jnp.float32(0))}
    return JaxBatch(
        corridor_map(),
        agents,
        seed=3,
        rounds=rounds,
        time_limit=30.0,
        hooks=(_Counterattack(), JaxPolicies(corridor_map(), teams, [1])),
        ends_on_arrival=False,
    )


def _own(batch: JaxBatch) -> dict[str, np.ndarray[Any, Any]]:
    own = batch.hook_state[1]
    return {
        k.split(".")[0]: np.asarray(v) for k, v in own.items() if k.startswith("event_") and k.endswith(f".{ATTACK}")
    }


def test_the_history_holds_the_counterattack_events_newest_first_with_empty_slots_after_them() -> None:
    batch = _batch()
    for _ in range(FROM_TICK - 1):
        batch.step()
    empty = _own(batch)
    assert np.all(empty["event_kind"] == -1)
    for _ in range(40):
        batch.step()
    own = _own(batch)
    kind = own["event_kind"][0, 0]
    times = own["event_time"][0, 0]
    counter = EVENT_KINDS.index(Event("counterattack", 0.0).kind)
    assert kind[0] == counter
    assert np.all(kind == counter)  # more decisions than slots: the history is full
    assert np.allclose(-np.diff(times), DECISION_STEP)  # newest first, one a decision step
    assert np.all(np.isnan(own["event_position"][0, 0]))
    assert np.all(own["event_source"][0, 0] == -1)
    # The newest event carries the time of the last decision, as the one-round observation stamps its event.
    assert 0 <= batch.time - times[0] < DECISION_STEP
    assert len(kind) == EVENT_HISTORY


def test_the_policy_observes_the_history_the_state_keeps() -> None:
    batch = _batch()
    for _ in range(FROM_TICK + 30):
        batch.step()
    seen = np.asarray(batch.hook_state[1][f"state.{ATTACK}.0"])  # R x 2 x P x N
    own = _own(batch)
    # The policy saw the history one decision before the last push at most: its first slots are filled.
    assert np.all(seen[:, 0, 0, 1:] == own["event_kind"][:, 0, 1:])


def test_the_same_seed_gives_the_same_history_bytes() -> None:
    def play() -> bytes:
        batch = _batch()
        for _ in range(FROM_TICK + 30):
            batch.step()
        return b"".join(v.tobytes() for _, v in sorted(_own(batch).items()))

    assert play() == play()
