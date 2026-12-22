"""The scripted policies as three levels: team commander, skills and motor control.

Each level is checked on its own, through its public interface.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from mapgen.sim.commander import AttackCommander, DefendCommander, FollowRoute, HoldArea, MoveTo, Order
from mapgen.sim.map import SimMap, build_sim_map, visibility_matrix
from mapgen.sim.motor import Intent, command
from mapgen.sim.policy import (
    AimAgent,
    Command,
    Contact,
    Event,
    ObjectiveState,
    Observation,
    PathToArea,
    StageState,
    team_step,
)
from mapgen.sim.routes import RouteBook, stage_routes
from mapgen.sim.scripted import ScriptedAttackerFactory, ScriptedParams
from mapgen.sim.settings import OWNER_SERVER
from mapgen.sim.skills import FollowRouteSkill, go_to
from tests.sim.support import with_rays_like_nav
from tests.sim.test_scripted import ATTACK, two_route_map

FIXTURES = Path(__file__).parents[1] / "fixtures"
SIDE = 6
# Counterattacks on, so the defenders' counterattack goal is played too.
SETTINGS = replace(OWNER_SERVER, counterattack_always=True)
PARAMS = ScriptedParams(aggression=0.3, rotate_seconds=5.0)


def _checkpoint_map() -> SimMap:
    return with_rays_like_nav(build_sim_map(FIXTURES / "fixture_checkpoint" / "fixture_checkpoint.bsp"))


def _open_two_route_map() -> SimMap:
    """Every area sees every other, so the agents fight, die and respawn."""
    sim = two_route_map()
    ids = [a.id for a in sim.areas]
    return replace(sim, ray_visibility=visibility_matrix(ids, dict.fromkeys(ids, ids)))


MAPS = {"fixture_checkpoint": _checkpoint_map, "open_two_routes": _open_two_route_map}


def _observation(
    player: int, time: float, area: int, *, enemies: tuple[Contact, ...] = (), **extra: Any
) -> Observation:
    return Observation(
        time=time,
        player=player,
        position=(50.0, 100.0, 0.0),
        nav_area=area,
        view=(0.0, 0.0),
        health=100,
        enemies=enemies,
        objective=ObjectiveState(0, (450.0, 100.0, 0.0), 0.0, False),
        **extra,
    )


def test_the_attack_commander_gives_every_bot_an_assault_role_and_a_route_to_the_objective() -> None:
    sim = two_route_map()
    params = ScriptedParams(group_size=2, spacing_seconds=3.0, spread=0.0)
    commander = AttackCommander(sim, RouteBook(params), np.random.default_rng(1))
    orders = commander.orders([_observation(p, 10.0, 1) for p in (4, 0, 2)])
    assert sorted(orders) == [0, 2, 4]
    assert stage_routes(sim, 0)[0] == (1, 2, 3, 4, 8)
    for player, depart in ((0, 10.0), (2, 13.0), (4, 10.0)):
        order = orders[player]
        assert order.role == "assault"
        assert isinstance(order.goal, FollowRoute)
        assert order.goal.stage == 0
        assert order.goal.route == 0
        # Every third area of the upper lane and the objective.
        assert order.goal.waypoints == (1, 4, 8)
        assert order.goal.depart_at == depart


def test_the_defend_commander_holds_near_the_objective_and_counterattacks_onto_it() -> None:
    sim = two_route_map()
    commander = DefendCommander(sim, ScriptedParams(hold_radius=150.0), np.random.default_rng(1))
    holding = commander.orders([_observation(p, 0.0, 8) for p in (6, 7)])
    for order in holding.values():
        assert order.role == "hold"
        assert isinstance(order.goal, HoldArea)
        assert order.goal.area in commander.holds(0)
    counter = commander.orders([_observation(6, 1.0, 8, events=(Event("counterattack", 1.0),))])
    assert counter[6] == Order("counterattack", MoveTo(8))


def test_the_route_skill_waits_for_its_departure_then_walks_and_stops_when_engaged() -> None:
    goal = FollowRoute(0, 0, (1, 3, 8), depart_at=2.0)
    skill = FollowRouteSkill(ScriptedParams(reaction=0.3, aggression=0.0), np.random.default_rng(1))
    assert skill.intent(_observation(0, 1.0, 1), goal) == Intent(move_to=1)
    assert skill.intent(_observation(0, 2.0, 1), goal) == Intent(move_to=3)
    enemy = (Contact(7, (450.0, 100.0, 0.0)),)
    # It wants to fire at once: how long a bot takes to react is the engagement's to say, not the skill's.
    assert skill.intent(_observation(0, 2.1, 3, enemies=enemy), goal) == Intent(move_to=8, aim_at=7, fire=True)
    assert skill.intent(_observation(0, 2.5, 3, enemies=enemy), goal) == Intent(
        move_to=3, crouch=True, aim_at=7, fire=True
    )


def test_the_go_to_skill_holds_crouched_under_fire_and_moves_upright() -> None:
    enemy = (Contact(1, (60.0, 100.0, 0.0)), Contact(0, (400.0, 100.0, 0.0)))
    seen = _observation(6, 1.0, 8, enemies=enemy)
    assert go_to(seen, HoldArea(4)) == Intent(move_to=4, crouch=True, aim_at=1, fire=True)
    assert go_to(seen, MoveTo(8)) == Intent(move_to=8, aim_at=1, fire=True)
    assert go_to(_observation(6, 1.0, 8), HoldArea(4)) == Intent(move_to=4)
    assert go_to(_observation(6, 1.0, 8), None) == Intent()


def test_motor_control_passes_an_intent_through_as_a_command() -> None:
    assert command(Intent(move_to=4, crouch=True, aim_at=2, fire=True)) == Command(
        move=PathToArea(4), stance="crouch", aim=AimAgent(2), fire=True
    )
    assert command(Intent()) == Command()


def test_a_bot_that_starts_a_stage_while_engaged_draws_its_route_before_its_reaction_in_both_forms() -> None:
    sim = two_route_map()
    params = ScriptedParams(group_size=1, spread=1.0, reaction=0.0, aggression=0.5)
    factory = ScriptedAttackerFactory(params)
    enemy = (Contact(7, (450.0, 100.0, 0.0)),)
    steps = [[_observation(p, 0.1 * t, 1, enemies=enemy) for p in range(3)] for t in range(3)]
    seeds = list(range(20))
    batch = factory.batch(sim, StageState(0), seeds, ATTACK)
    one_round = [factory(sim, StageState(0), seed, ATTACK) for seed in seeds]
    for observations in steps:
        commands = batch.act_batch(team_step([observations] * len(seeds), range(3), 8))
        for r, policy in enumerate(one_round):
            assert [commands.command(r, p) for p in range(3)] == list(policy.act(observations))
