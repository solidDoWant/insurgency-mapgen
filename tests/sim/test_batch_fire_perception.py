"""In the batch, the policies perceive the engagement model's gunfire: a hidden shooter's fire at a teammate
is heard and its impact seen by a player facing it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim import weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.fireperception import NEAR_MISS
from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.jaxbatch import JaxBatch, JaxEngagement, JaxPolicies, JaxTeam
from mapgen.sim.map import SimMap
from mapgen.sim.policy import TeamObservations, TeamOrders
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map

# Each area sees the areas up to 4 away: the shooter in area 10 sees the target in area 6, not the observer
# in area 3; the observer sees area 6 and faces east, towards it.
SHOOTER, TARGET, OBSERVER = 10, 6, 3


def _record(obs: TeamObservations, state: Any, params: Any, key: Any) -> tuple[TeamOrders, Any]:
    count = obs.alive.shape[0]
    orders = TeamOrders(
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, jnp.int32),
        jnp.full(count, -1, jnp.int32),
        jnp.zeros(count, bool),
    )
    if obs.heard_time is None:
        return orders, state
    return orders, jnp.stack([obs.heard_time, obs.seen_fire_time])


def _stretched(factor: float, sight: int) -> SimMap:
    """The corridor with every area `factor` times as far along it; an area sees `sight` areas each way."""
    sim_map = corridor_map(sight=sight)

    def far(p: tuple[float, float, float]) -> tuple[float, float, float]:
        return (p[0] * factor, p[1], p[2])

    areas = tuple(replace(a, center=far(a.center), corners=tuple(far(c) for c in a.corners)) for a in sim_map.areas)
    return replace(sim_map, areas=areas)


def _batch(
    *, perceive: bool, observer: int = OBSERVER, sim_map: SimMap | None = None, guns: list[Gun] | None = None
) -> JaxBatch:
    agents = [
        AgentSpec(ATTACK, ((TARGET,),)),
        AgentSpec(ATTACK, ((observer,),)),
        AgentSpec(DEFEND, ((SHOOTER,),)),
    ]
    sim_map = sim_map or corridor_map(sight=4)
    # A ray matrix cast on a mesh holds no cell for an area and itself.
    count = len(sim_map.areas)
    assert sim_map.ray_visibility is not None
    bits = np.unpackbits(sim_map.ray_visibility, axis=1, count=count) * (1 - np.eye(count, dtype=np.uint8))
    sim_map = replace(sim_map, ray_visibility=np.packbits(bits, axis=1))
    init = lambda players: jnp.full((2, players, 4), jnp.nan, jnp.float32)  # noqa: E731
    teams = {
        ATTACK: JaxTeam(_record, init, jnp.float32(0)),
        DEFEND: JaxTeam(_record, init, jnp.float32(0)),
    }
    return JaxBatch(
        sim_map,
        agents,
        seed=5,
        rounds=2,
        time_limit=30.0,
        hooks=(
            JaxEngagement(["rifle"] * 3, rate_scales=[0.0] * 3, guns=guns),
            JaxPolicies(sim_map, teams, [OBSERVER], fire_perception=perceive),
        ),
        ends_on_arrival=False,
    )


def _seen_by_attackers(batch: JaxBatch) -> np.ndarray[Any, Any]:
    return np.asarray(batch.hook_state[1][f"state.{ATTACK}.0"])  # R x 2 x P x SLOTS


def test_a_player_facing_the_target_hears_the_hidden_shooter_and_sees_the_impact() -> None:
    batch = _batch(perceive=True)
    for _ in range(40):
        batch.step()
    record = _seen_by_attackers(batch)
    observer = 1  # the attackers in id order: the target, then the observer
    assert np.all(~np.isnan(record[:, 0, observer, 0]))  # heard
    assert np.all(~np.isnan(record[:, 1, observer, 0]))  # seen: the impact at the target
    # The target is hit from behind its view: it sees no impact, but it hears the rounds that reach it.
    own = batch.hook_state[1]
    seen = ~np.isnan(np.asarray(own[f"perceived.seen_fire_time.{ATTACK}"])[:, 0])
    kinds = np.asarray(own[f"perceived.seen_fire_kind.{ATTACK}"])[:, 0]
    assert np.all(seen.sum(axis=1) == 1)
    assert np.all(kinds[seen] == NEAR_MISS)
    fired = np.asarray(batch.state["fired_at"])
    assert np.all(fired[:, 2] == 0)  # the shooter fires at the target


def test_a_player_sees_an_impact_in_its_own_area() -> None:
    batch = _batch(perceive=True, observer=TARGET)
    batch.step()
    # The observer stands beside the target, in the same area, and looks at it. The route follower puts both on the
    # center of the area, so the observer is marked as an agent that keeps the place it was given.
    positions = np.asarray(batch.state["positions"]).copy()
    positions[:, 1] = positions[:, 0] - np.array([40.0, 0.0, 0.0], np.float32)
    batch.state["positions"] = positions
    batch.state["motor_driven"] = np.broadcast_to(np.arange(3) == 1, (2, 3)).copy()
    for _ in range(40):
        batch.step()
    assert np.array_equal(np.asarray(batch.state["positions"])[:, 1], positions[:, 1])
    assert np.all(np.asarray(batch.state["area_index"])[:, 0] == np.asarray(batch.state["area_index"])[:, 1])
    assert np.all(np.asarray(batch.state["fired_at"])[:, 2] == 0)  # the shooter fires at the target
    # Its teammate's own rounds land on the shooter, four areas away, so the place of the impact tells them apart.
    seen = np.asarray(batch.hook_state[1][f"perceived.seen_fire_position.{ATTACK}"])[:, 1]  # R x SLOTS x 3
    target = np.asarray(batch.state["positions"])[:, 0]
    at_target = np.linalg.norm(seen - target[:, None], axis=-1) < 1.0
    assert at_target.any(axis=1).all()


def _heard_at_7700(*, silenced: bool, sight: int) -> bool:
    """Whether the observer hears the shooter 7 areas and 7700 units away. The others hold empty guns, so its shots
    are the only ones."""
    empty = replace(GUNS["weapon_m4a1"], magazine=0, spares=0)
    gun = replace(GUNS["weapon_m4a1"], silenced=silenced)
    batch = _batch(perceive=True, sim_map=_stretched(11.0, sight), guns=[empty, empty, gun])
    for _ in range(40):
        batch.step()
    assert np.all(np.asarray(batch.hook_state[0]["gun_clip"])[:, 2] < 30)  # it fired
    heard = ~np.isnan(_seen_by_attackers(batch)[:, 0, 1, 0])
    assert heard.all() or not heard.any()
    return bool(heard.all())


def test_a_silenced_shot_is_not_heard_where_a_loud_one_is() -> None:
    # 7700 is inside the 8090 units of a gunshot and outside the 7195 of a silenced one.
    assert _heard_at_7700(silenced=False, sight=8)
    assert not _heard_at_7700(silenced=True, sight=8)


def test_a_wall_hides_a_far_shot_that_is_heard_in_the_open() -> None:
    # 7700 is inside the 8090 units of a gunshot in the open and outside the 7485 of one behind a wall.
    assert _heard_at_7700(silenced=False, sight=8)
    assert not _heard_at_7700(silenced=False, sight=4)


def test_an_asval_is_not_heard_where_a_silenced_rifle_is() -> None:
    # 3010 units away: inside the 7195 of a silenced shot, outside the 1800 of the asval's own quiet sound.
    doc = weapon_stats.load()
    empty = replace(GUNS["weapon_m4a1"], magazine=0, spares=0)
    rifle = replace(GUNS["weapon_m4a1"], silenced=True)
    for quiet in (False, True):
        asval = weapon_stats.gun(doc, weapon_stats.configure(doc, "weapon_asval"))
        gun = replace(rifle, shot_db=asval.shot_db) if quiet else rifle
        batch = _batch(perceive=True, sim_map=_stretched(4.3, 8), guns=[empty, empty, gun])
        for _ in range(40):
            batch.step()
        assert np.all(np.asarray(batch.hook_state[0]["gun_clip"])[:, 2] < 30)  # it fired
        heard = ~np.isnan(_seen_by_attackers(batch)[:, 0, 1, 0])
        assert np.all(heard != quiet)


def test_a_point_is_seen_as_a_player_there_would_be_and_also_in_the_own_area() -> None:
    batch = _batch(perceive=True)
    batch.step()
    state = {k: jnp.asarray(v)[0] for k, v in batch.state.items()}
    areas = state["area_index"]
    seen = np.asarray(batch.point_sight(state, state["positions"], areas, batch.tick))
    apart = ~np.eye(3, dtype=bool)
    assert np.array_equal(seen[apart], np.asarray(batch.pair_sight(state, batch.tick))[apart])
    assert seen.diagonal().all()  # a round that lands beside the bot
    assert not seen.all()


def test_without_fire_perception_the_observation_has_no_fire_fields() -> None:
    batch = _batch(perceive=False)
    for _ in range(40):
        batch.step()
    assert np.all(np.isnan(_seen_by_attackers(batch)))
    assert not any(k.startswith("perceived.") for k in batch.hook_state[1])


def test_the_same_seed_gives_the_same_perception_bytes() -> None:
    def play() -> bytes:
        batch = _batch(perceive=True)
        for _ in range(40):
            batch.step()
        own = batch.hook_state[1]
        return b"".join(np.asarray(own[k]).tobytes() for k in sorted(own) if k.startswith("perceived."))

    assert play() == play()
