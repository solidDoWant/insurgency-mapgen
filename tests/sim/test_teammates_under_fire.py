"""In the batch, a player sees the suppression level and the recent hits of the teammates it can see, and
nothing of a teammate out of its sight."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import fireperception
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.map import SimMap
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# Each area sees the areas up to 4 away: the shooter in area 10 sees the target in area 6 and no other
# attacker; the watcher in area 3 sees the target, the far attacker in area 1 does not.
TARGET, WATCHER, FAR, SHOOTER = 6, 3, 1, 10
# The attackers in id order: the target, the watcher, the far one. Then the shooter.
T, W, F, S = 0, 1, 2, 3
# The health of a player that no fire kills in the scene.
TOUGH = 10_000.0


def _with_the_watcher_off_the_line(sim_map: SimMap) -> SimMap:
    """The map with the watcher's area moved aside: a round goes through a body, so a watcher in the line from the
    shooter through the target would be hit by the shooter's rounds. Sight comes from the matrices, which stay."""
    areas = list(sim_map.areas)
    index = next(i for i, area in enumerate(areas) if area.id == WATCHER)
    area = areas[index]
    x, y, z = area.center
    a, b, c, d = ((px, py + 400.0, pz) for px, py, pz in area.corners)
    areas[index] = replace(area, center=(x, y + 400.0, z), corners=(a, b, c, d))
    return replace(sim_map, areas=tuple(areas))


def _record(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    """Keep, for each player and teammate, the highest suppression level and the newest hit time seen."""
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    if obs.teammate_suppression is None:
        return orders, state
    level, hit = state
    return orders, (jnp.fmax(level, obs.teammate_suppression), jnp.fmax(hit, obs.teammate_hit_time[..., 0]))


def _batch(*, suppression: bool, seed: int = 10, rounds: int = 2) -> JaxBatch:
    gun = GUNS["weapon_m4a1"]
    agents = [
        AgentSpec(ATTACK, ((TARGET,),)),
        AgentSpec(ATTACK, ((WATCHER,),)),
        AgentSpec(ATTACK, ((FAR,),)),
        AgentSpec(DEFEND, ((SHOOTER,),)),
    ]
    sim_map = _with_the_watcher_off_the_line(corridor_map(sight=4))

    def init(players: int) -> Any:
        empty = jnp.full((players, players), jnp.nan, jnp.float32)
        return (empty, empty)

    teams = {
        ATTACK: JaxTeam(_record, init, jnp.float32(0)),
        DEFEND: JaxTeam(_record, init, jnp.float32(0)),
    }
    batch = JaxBatch(
        sim_map,
        agents,
        seed=seed,
        rounds=rounds,
        time_limit=30.0,
        hooks=(
            JaxPolicies(sim_map, teams, [WATCHER]),
            JaxEngagement(
                ["rifle"] * 4,
                reactions=[0.1] * 4,
                rate_scales=[0.0] * 4,
                guns=[gun] * 4,
                bullet_weapons=["weapon_m4a1"] * 4,
                suppression=suppression,
            ),
        ),
        ends_on_arrival=False,
    )
    # Rounds at the legs wound before they kill, so the target lives on suppressed after its first hit in most rounds.
    aim = batch.hook_state[1]["aim_group"]
    batch.hook_state[1]["aim_group"] = np.full_like(np.asarray(aim), HIT_GROUPS.index("leftleg"))
    return batch


def _play(batch: JaxBatch, ticks: int = 40) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    for _ in range(ticks):
        batch.step()
    own = batch.hook_state[0]
    return np.asarray(own[f"state.{ATTACK}.0"]), np.asarray(own[f"state.{ATTACK}.1"])  # R x P x P each


def test_a_player_sees_the_suppression_and_hits_of_a_teammate_in_its_sight() -> None:
    batch = _batch(suppression=True, rounds=16)
    # The target shoots back. A shooter that it kills first fires nothing.
    health = np.asarray(batch.state["health"]).copy()
    health[:, [T, S]] = TOUGH
    batch.state["health"] = health
    level, hit = _play(batch)
    assert np.all(level[:, W, T] > 0.0)
    assert np.all(level[:, W, T] <= 100.0)
    # The shooter misses as a person does, so not every round has a hit.
    health = np.asarray(batch.state["health"])[:, T]
    assert np.asarray(batch.state["alive"])[:, [T, S]].all()
    wounded, whole = health < TOUGH, health == TOUGH
    assert wounded.sum() >= 2
    assert np.all(hit[wounded, W, T] >= 0.0)
    assert np.all(np.isnan(hit[whole, W, T]))


def test_a_player_gets_nothing_of_a_teammate_out_of_its_sight() -> None:
    level, hit = _play(_batch(suppression=True))
    assert np.all(np.isnan(level[:, F, T]))
    assert np.all(np.isnan(hit[:, F, T]))


def test_the_teammates_are_unhit_and_unsuppressed_when_no_one_shoots_them() -> None:
    level, hit = _play(_batch(suppression=True))
    # The watcher is never shot: the target sees it unsuppressed and never hit.
    assert np.all(level[:, T, W] == 0.0)
    assert np.all(np.isnan(hit[:, T, W]))


def test_hits_older_than_the_recent_window_are_forgotten() -> None:
    hits = fireperception.empty_teammate_hits(2)
    sees = jnp.asarray([[False, True], [True, False]])
    hit = jnp.asarray([False, True])
    hits = fireperception.observe_teammates(hits, now=1.0, sees=sees, hit=hit, alive=jnp.ones(2, bool))
    assert float(hits[0, 1, 0]) == 1.0
    assert np.all(np.isnan(np.asarray(hits[1])))
    edge = 1.0 + fireperception.RECENT_SECONDS
    kept = fireperception.observe_teammates(hits, now=edge, sees=sees, hit=~hit, alive=jnp.ones(2, bool))
    assert float(kept[0, 1, 0]) == 1.0
    gone = fireperception.observe_teammates(hits, now=edge + 0.1, sees=sees, hit=~hit, alive=jnp.ones(2, bool))
    assert np.all(np.isnan(np.asarray(gone[0])))


def test_with_suppression_off_the_observation_and_the_state_have_no_teammate_fields() -> None:
    batch = _batch(suppression=False)
    level, hit = _play(batch)
    assert np.all(np.isnan(level))
    assert np.all(np.isnan(hit))
    assert not any(k.startswith("teammates.") for k in batch.hook_state[0])
    assert "hit" not in batch.state


def test_the_same_seed_gives_the_same_teammate_bytes() -> None:
    def play() -> bytes:
        level, hit = _play(_batch(suppression=True, seed=9))
        return level.tobytes() + hit.tobytes()

    assert play() == play()
