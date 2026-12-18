"""The team's recent fire per area is built only from the fire its own players perceived, and fades out."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# Each area sees the areas up to 4 away: the shooter in area 10 sees the target in area 6.
SHOOTER, TARGET, OBSERVER, FAR = 10, 6, 3, 1


def _idle(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    return orders, state


def _batch(attackers: tuple[int, ...], *, summary: bool = True) -> JaxBatch:
    agents = [AgentSpec(ATTACK, ((a,),)) for a in attackers] + [AgentSpec(DEFEND, ((SHOOTER,),))]
    sim_map = corridor_map(sight=4)
    init = lambda players: jnp.zeros(players, jnp.float32)  # noqa: E731
    teams = {ATTACK: JaxTeam(_idle, init, jnp.float32(0)), DEFEND: JaxTeam(_idle, init, jnp.float32(0))}
    return JaxBatch(
        sim_map,
        agents,
        seed=5,
        rounds=2,
        time_limit=30.0,
        hooks=(
            JaxEngagement(["rifle"] * len(agents), rate_scales=[0.0] * len(agents)),
            JaxPolicies(sim_map, teams, [OBSERVER], fire_perception=True, recent_fire=summary),
        ),
        ends_on_arrival=False,
    )


def _fire(batch: JaxBatch, team: int = ATTACK) -> np.ndarray[Any, Any]:
    for _ in range(40):
        batch.step()
    return np.asarray(batch.hook_state[1][f"area_fire.{team}"])  # R x areas


def test_fire_that_a_player_of_the_team_perceived_is_in_the_summary_of_its_area() -> None:
    batch = _batch((TARGET, OBSERVER))
    fire = _fire(batch)
    # The observer sees the impact at the target; area ids run 1 to 10, so the target's index is 5.
    assert np.all(fire[:, TARGET - 1] > 0.0)
    assert np.all(fire >= 0.0)


def test_fire_that_no_player_of_the_team_perceived_is_not_in_the_summary() -> None:
    # The shooter has no one in sight, so it fires at no one: nothing is perceived anywhere.
    batch = _batch((FAR,))
    assert not np.any(np.asarray(batch.state["fired_at"]) >= 0)
    assert not np.any(_fire(batch))


def test_with_the_summary_off_the_state_has_no_recent_fire() -> None:
    batch = _batch((TARGET, OBSERVER), summary=False)
    for _ in range(5):
        batch.step()
    assert not any(k.startswith("area_fire.") for k in batch.hook_state[1])


def test_old_fire_fades_out() -> None:
    amount = fireperception.observe_area_fire(
        fireperception.empty_area_fire(3), dt=0.0, areas=jnp.asarray([1, -1], jnp.int32)
    )
    assert np.asarray(amount).tolist() == [0.0, 1.0, 0.0]
    later = fireperception.observe_area_fire(amount, dt=1.0, areas=jnp.asarray([-1], jnp.int32))
    assert 0.0 < float(later[1]) < 1.0
    gone = fireperception.observe_area_fire(amount, dt=60.0, areas=jnp.asarray([-1], jnp.int32))
    assert float(gone[1]) == 0.0


def test_the_same_seed_gives_the_same_summary_bytes() -> None:
    assert _fire(_batch((TARGET, OBSERVER))).tobytes() == _fire(_batch((TARGET, OBSERVER))).tobytes()
