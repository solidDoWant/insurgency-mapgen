"""The stock-defender policy: hold picks, hunts, stage changes, and play inside the JAX core."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.jaxbatch import (
    TICK,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    agent_squared_distances,
    clear_loop_cache,
    loop_traces,
)
from mapgen.sim.jaxstock import (
    FIT_PARAMETERS,
    HOLD_MAX,
    HUNT_LIMIT,
    HURRY_OVER,
    StockState,
    fit_inputs,
    hold_candidates,
    stock_defenders,
    stock_params,
    stock_policies,
    stock_state,
    stock_tables,
)
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, SimZone, visibility_matrix
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.policy import TeamObservations
from mapgen.sim.settings import ROUND_SERVER, EngagementParams
from tests.sim.jax_support import ATTACK, DEFEND, corridor_map, wide_corridor_map
from tests.sim.support import with_rays_like_nav

# Area id -> the x of its centre. Areas 1 to 6 form a corridor; area 7 is near the first objective but has
# no edge, so no spawn reaches it. Area 5 is exactly `HOLD_MAX` from the first objective, area 6 one more.
CENTRES = {1: 0.0, 2: 1000.0, 3: 2000.0, 4: 3000.0, 5: HOLD_MAX, 6: HOLD_MAX + 1, 7: 500.0}
DEFENDERS = (1, 2, 3)
ATTACKER = 0


def _area(i: int) -> SimArea:
    x = CENTRES[i]
    corners = ((x - 40, -40.0, 0.0), (x + 40, -40.0, 0.0), (x + 40, 40.0, 0.0), (x - 40, 40.0, 0.0))
    return SimArea(i, (x, 0.0, 0.0), 0, corners, None)


def _stage(index: int, zone: int, attack_spawn: int, defend_spawn: int) -> SimStage:
    return SimStage(
        index,
        SimObjective("capture_zone", (CENTRES[zone], 0.0, 0.0), (zone,)),
        SimZone("a", ATTACK, ((CENTRES[attack_spawn], 0.0, 0.0),), (attack_spawn,)),
        SimZone("d", DEFEND, ((CENTRES[defend_spawn], 0.0, 0.0),), (defend_spawn,)),
    )


def _hold_map() -> SimMap:
    areas = tuple(_area(i) for i in sorted(CENTRES))
    edges = tuple(
        SimEdge(s, t, abs(CENTRES[s] - CENTRES[t]), abs(CENTRES[s] - CENTRES[t]) / 220, "walk")
        for s in range(1, 7)
        for t in (s - 1, s + 1)
        if 1 <= t <= 6
    )
    ids = [a.id for a in areas]
    sees = {i: [j for j in ids if j != i] for i in ids}
    stages = (_stage(0, 1, 6, 2), _stage(1, 6, 1, 6))
    return with_rays_like_nav(SimMap("hold_map", ATTACK, areas, edges, visibility_matrix(ids, sees), stages))


def _obs(time: float, nav: list[int], *, stage: int = 0, seen_by: tuple[int, ...] = (), attacker_x: float = 9e3) -> Any:
    positions = np.zeros((4, 3), np.float32)
    positions[ATTACKER, 0] = attacker_x
    for p, area in zip(DEFENDERS, nav, strict=True):
        positions[p, 0] = CENTRES[area]
    enemies = np.zeros((3, 4), bool)
    for p in seen_by:
        enemies[p, ATTACKER] = True
    return TeamObservations(
        time=jnp.float32(time),
        players=jnp.asarray(DEFENDERS, jnp.int32),
        active=jnp.bool_(True),
        alive=jnp.ones(3, bool),
        positions=jnp.asarray(positions),
        nav_area=jnp.asarray(nav, jnp.int32),
        enemies=jnp.asarray(enemies),
        squared_distance=agent_squared_distances(jnp.asarray(positions))[jnp.asarray(DEFENDERS)],
        objective_index=jnp.int32(stage),
        counterattack=jnp.bool_(False),
    )


class _Bots:
    """The stock defenders of one round, called one decision at a time."""

    def __init__(self, sim: SimMap, seed: int = 0, **params: float) -> None:
        self.fn = jax.jit(stock_defenders(stock_tables(sim)))
        self.params = stock_params(**params)
        self.state: StockState = stock_state(3)
        self.key = jax.random.key(seed)

    def call(self, obs: Any) -> Any:
        orders, self.state = self.fn(obs, self.state, self.params, jax.random.fold_in(self.key, int(obs.time * 10)))
        return orders

    def holding(self, time: float) -> list[int]:
        """Pick holds, then stand in them."""
        self.call(_obs(time, [2, 2, 2]))
        nav = [int(a) for a in self.state.area]
        self.call(_obs(time + 0.1, nav))
        return nav


def test_hold_candidates_are_reached_areas_within_the_hold_limit() -> None:
    found = [area for area, _ in hold_candidates(_hold_map(), 0)]
    assert found == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("seed", range(8))
def test_teammates_pick_different_hold_areas_while_one_is_free(seed: int) -> None:
    bots = _Bots(_hold_map(), seed)
    bots.call(_obs(0.0, [2, 2, 2]))
    picked = [int(a) for a in bots.state.area]
    assert set(picked) <= {1, 2, 3, 4, 5}
    assert len(set(picked)) == 3


def test_every_held_bot_that_sees_no_attacker_hunts_at_the_first_sighting_with_chance_one() -> None:
    bots = _Bots(_hold_map(), hunt_chance=1.0, hold_seconds=1e4)
    nav = bots.holding(0.0)
    bots.call(_obs(1.0, nav, seen_by=(0,)))
    assert list(np.asarray(bots.state.mode)) == [1, 1, 1]
    bots.call(_obs(1.0 + SHARE_DELAY, nav, seen_by=(0,)))
    assert list(np.asarray(bots.state.mode)) == [1, 2, 2]


def test_no_bot_hunts_with_chance_zero() -> None:
    bots = _Bots(_hold_map(), hunt_chance=0.0, hold_seconds=1e4)
    nav = bots.holding(0.0)
    bots.call(_obs(1.0, nav, seen_by=(0,)))
    bots.call(_obs(1.0 + SHARE_DELAY, nav, seen_by=(0,)))
    assert list(np.asarray(bots.state.mode)) == [1, 1, 1]


def test_attackers_starting_a_capture_send_hunters_to_the_objective() -> None:
    bots = _Bots(_hold_map(), hunt_chance=1.0, hold_seconds=1e4)
    nav = bots.holding(0.0)
    bots.call(_obs(1.0, nav, attacker_x=CENTRES[1]))
    assert list(np.asarray(bots.state.mode)) == [2, 2, 2]
    assert list(np.asarray(bots.state.area)) == [1, 1, 1]


def test_a_hunt_ends_after_the_hunt_limit() -> None:
    bots = _Bots(_hold_map(), hunt_chance=1.0, hold_seconds=1e4)
    nav = bots.holding(0.0)
    start = 1.0 + SHARE_DELAY
    bots.call(_obs(1.0, nav, seen_by=(0,)))
    bots.call(_obs(start, nav, seen_by=(0,)))
    # The hunters stay where they stood, so only the limit can end the hunt.
    bots.call(_obs(start + HUNT_LIMIT - 0.1, nav))
    assert list(np.asarray(bots.state.mode))[1:] == [2, 2]
    bots.call(_obs(start + HUNT_LIMIT, nav))
    assert list(np.asarray(bots.state.mode))[1:] == [1, 1]


def test_every_bot_picks_a_hold_of_the_new_stage_when_the_objective_falls() -> None:
    sim = _hold_map()
    bots = _Bots(sim, hunt_chance=1.0, hold_seconds=1e4)
    nav = bots.holding(0.0)
    bots.call(_obs(1.0, nav, attacker_x=CENTRES[1]))
    assert 2 in list(np.asarray(bots.state.mode))
    bots.call(_obs(1.1, nav, stage=1))
    second = {area for area, _ in hold_candidates(sim, 1)}
    assert list(np.asarray(bots.state.mode)) == [1, 1, 1]
    assert {int(a) for a in bots.state.area} <= second
    assert list(np.asarray(bots.state.stage)) == [1, 1, 1]


def test_defender_reaction_and_rate_scale_reach_the_engagement() -> None:
    sim = corridor_map()
    agents = [AgentSpec(ATTACK, ((1,),)), AgentSpec(DEFEND, ((10,),))]
    engagement = JaxEngagement(["rifle", "rifle"], reactions=[0.1, 50.0], rate_scales=[1000.0, 1000.0])
    batch = JaxBatch(sim, agents, seed=1, rounds=2, time_limit=5.0, hooks=(engagement,), ends_on_arrival=False)
    batch.run()
    assert batch.alive[:, 0].all()
    assert not batch.alive[:, 1].any()


MIDDLE = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]


def _play(vector: list[float], seed: int = 5, sim: SimMap | None = None, time_limit: float = 120.0) -> bytes:
    sim = corridor_map() if sim is None else sim
    inputs = fit_inputs(vector)
    teams = [ATTACK] * 4 + [DEFEND] * 3
    stage = sim.stages[0]
    assert stage.attacker_spawn is not None
    assert stage.defender_spawn is not None
    spawn = {ATTACK: stage.attacker_spawn.nav_areas[0], DEFEND: stage.defender_spawn.nav_areas[0]}
    agents = [AgentSpec(t, ((spawn[t],),)) for t in teams]
    rules = JaxCheckpointRules(sim, ROUND_SERVER)
    hooks = (
        stock_policies(sim, attackers=ATTACK, defenders=DEFEND, attack=inputs.attack, defend=inputs.defend),
        JaxEngagement(
            ["rifle"] * len(teams),
            inputs.engagement,
            reactions=inputs.reactions(teams, DEFEND),
            rate_scales=inputs.rate_scales(teams, DEFEND),
        ),
        rules,
    )
    batch = JaxBatch(sim, agents, seed=seed, rounds=3, time_limit=time_limit, hooks=hooks, ends_on_arrival=False)
    batch.run()
    return dumps({"rounds": batch.document()["rounds"], "rules": rules.document(batch)["rounds"]})


def test_a_round_with_stock_defenders_gives_the_same_bytes_twice() -> None:
    assert _play(MIDDLE) == _play(MIDDLE)


def test_two_fit_vectors_play_one_after_the_other_with_one_compile() -> None:
    _play(MIDDLE)
    before = loop_traces()
    other = [lo + (hi - lo) * 0.25 for _, lo, hi in FIT_PARAMETERS]
    assert _play(other) != _play(MIDDLE)
    assert loop_traces() == before


def test_a_map_of_the_same_shapes_reuses_the_loop_of_another_map_and_plays_as_with_its_own() -> None:
    # Different geometry, objectives and time limit; equal table shapes and team sizes.
    clear_loop_cache()
    alone = _play(MIDDLE, sim=wide_corridor_map(), time_limit=40.0)
    clear_loop_cache()
    first = _play(MIDDLE, time_limit=120.0)
    before = loop_traces()
    shared = _play(MIDDLE, sim=wide_corridor_map(), time_limit=40.0)
    assert loop_traces() == before
    assert shared == alone
    assert shared != first


def test_the_fit_vector_holds_one_engagement_correction_and_the_five_stock_bot_parameters() -> None:
    bounds = {name: (lo, hi) for name, lo, hi in FIT_PARAMETERS}
    assert bounds == {
        "engagement_correction": (0.5, 2.0),
        "defender_reaction": (0.1, 1.5),
        "defender_rate_scale": (0.2, 5.0),
        "hold_scale": (100.0, 4000.0),
        "hold_seconds": (5.0, 180.0),
        "hunt_chance": (0.0, 1.0),
    }


def test_the_attackers_play_the_puppets_reaction_and_the_default_route_spread_and_aggression_for_every_vector() -> None:
    low = fit_inputs([lo for _, lo, _ in FIT_PARAMETERS])
    high = fit_inputs([hi for _, _, hi in FIT_PARAMETERS])
    for inputs in (low, high):
        # The puppets' configured reaction time (`mapgen_puppet_reaction_time`, AimKnobs' default).
        assert inputs.attacker_reaction == inputs.attack.reaction == inputs.engagement.reaction_time == 0.3
        assert (inputs.attack.spread, inputs.attack.aggression) == (0.7, 0.6)


@pytest.mark.parametrize("correction", [0.5, 1.0, 2.0])
def test_the_engagement_correction_scales_every_kill_rate_and_leaves_the_half_distances(correction: float) -> None:
    vector = [(lo + hi) / 2 for _, lo, hi in FIT_PARAMETERS]
    vector[0] = correction
    inputs = fit_inputs(vector)
    base = EngagementParams()
    assert inputs.engagement.base_rate == tuple((w, v * correction) for w, v in base.base_rate)
    assert inputs.engagement.half_distance == base.half_distance


def _shortcut_map(*, stock_bots: bool) -> SimMap:
    """The defenders spawn in area 1. The nav leads to area 3 through area 2; an inferred link goes there directly."""
    spots = {1: (0.0, 0.0), 2: (0.0, 600.0), 3: (600.0, 0.0), 4: (3000.0, 0.0)}
    areas = tuple(
        SimArea(
            i,
            (x, y, 0.0),
            0,
            ((x - 40, y - 40, 0), (x + 40, y - 40, 0), (x + 40, y + 40, 0), (x - 40, y + 40, 0)),
            None,
        )
        for i, (x, y) in spots.items()
    )
    lengths = {(1, 2): 600.0, (2, 3): 849.0, (3, 4): 2400.0}
    nav = [SimEdge(a, b, d, d / 220, "walk") for (s, t), d in lengths.items() for a, b in ((s, t), (t, s))]
    added = [SimEdge(a, b, 600.0, 600 / 220, "walk", stock_bots, True) for a, b in ((1, 3), (3, 1))]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (600.0, 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, ((3000.0, 0.0, 0.0),), (4,)),
        SimZone("d", DEFEND, ((0.0, 0.0, 0.0),), (1,)),
    )
    sees: dict[int, list[int]] = {i: [] for i in spots}
    return with_rays_like_nav(
        SimMap("shortcut", ATTACK, areas, (*nav, *added), visibility_matrix(list(spots), sees), (stage,))
    )


@pytest.mark.parametrize("stock_bots", [False, True])
def test_a_stock_bot_walks_the_nav_way_round_and_never_an_inferred_link(stock_bots: bool) -> None:
    # The second case is the control: the same link opened to stock bots is the way they take.
    sim = _shortcut_map(stock_bots=stock_bots)
    agents = [AgentSpec(ATTACK, ((4,),)), *(AgentSpec(DEFEND, ((1,),)) for _ in range(3))]
    policies = stock_policies(sim, attackers=ATTACK, defenders=DEFEND)
    batch = JaxBatch(sim, agents, seed=3, rounds=4, time_limit=20.0, hooks=(policies,), ends_on_arrival=False)
    steps = set()
    before = batch.area_ids[:, 1:]
    for _ in range(100):
        batch.step()
        now = batch.area_ids[:, 1:]
        steps |= set(zip(before.ravel().tolist(), now.ravel().tolist(), strict=True))
        before = now
    assert ((1, 3) in steps) is stock_bots
    assert ((1, 2) in steps and (2, 3) in steps) or stock_bots


def _long_map() -> SimMap:
    """The one defender spawns 2,500 units from the objective, on a straight way."""
    places, half = {1: 0.0, 2: 1250.0, 3: 2500.0, 4: 3750.0}, 625
    areas = tuple(
        SimArea(
            i, (x, 0.0, 0.0), 0, ((x - half, -40, 0), (x + half, -40, 0), (x + half, 40, 0), (x - half, 40, 0)), None
        )
        for i, x in places.items()
    )
    edges = [
        SimEdge(a, b, abs(places[a] - places[b]), abs(places[a] - places[b]) / RUN_SPEED, "walk")
        for s, t in ((1, 2), (2, 3), (3, 4))
        for a, b in ((s, t), (t, s))
    ]
    stage = SimStage(
        0,
        SimObjective("capture_zone", (places[3], 0.0, 0.0), (3,)),
        SimZone("a", ATTACK, ((places[4], 0.0, 0.0),), (4,)),
        SimZone("d", DEFEND, ((places[1], 0.0, 0.0),), (1,)),
    )
    sees: dict[int, list[int]] = {i: [] for i in places}
    return with_rays_like_nav(
        SimMap("long", ATTACK, areas, tuple(edges), visibility_matrix(list(places), sees), (stage,))
    )


def test_a_stock_bot_sprints_until_its_goal_is_1400_units_away_and_runs_the_rest() -> None:
    agents = [AgentSpec(ATTACK, ((4,),)), AgentSpec(DEFEND, ((1,),))]
    # With this short scale it holds at the objective.
    policies = stock_policies(_long_map(), attackers=ATTACK, defenders=DEFEND, defend=stock_params(hold_scale=20.0))
    batch = JaxBatch(_long_map(), agents, seed=3, rounds=1, time_limit=20.0, hooks=(policies,), ends_on_arrival=False)
    places = []
    for _ in range(150):
        batch.step()
        places.append(float(np.asarray(batch.positions)[0, 1, 0]))
    speeds, left = np.diff(places) / TICK, 2500.0 - np.asarray(places[:-1])
    # The first decisions and the step across the limit are neither.
    far, near = left[5:] > 1400.0 + 30.0, (left[5:] < 1400.0) & (left[5:] > 30.0)
    assert far.sum() > 20
    assert near.sum() > 50
    np.testing.assert_allclose(speeds[5:][far], SPRINT_SPEED, rtol=1e-3)
    np.testing.assert_allclose(speeds[5:][near], RUN_SPEED, rtol=1e-3)


def test_a_stock_bot_that_sees_an_attacker_does_not_sprint() -> None:
    bots = _Bots(_hold_map())
    orders = bots.call(_obs(0.0, [2, 2, 2], seen_by=(2,)))
    assert orders.hurry_over.tolist() == [HURRY_OVER, HURRY_OVER, np.inf]
    assert orders.fire.tolist() == [False, False, True]
