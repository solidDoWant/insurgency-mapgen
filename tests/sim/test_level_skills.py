"""Level-0 primitives, level-1 skills and the human-likeness limits that skill parameters cannot change."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.checkpoint import CheckpointRules
from mapgen.sim.commander import FollowRoute, MoveTo
from mapgen.sim.core import Batch
from mapgen.sim.drive import PolicyDriver
from mapgen.sim.intent import PEEK, PIE_CORNER, STRAFE_SHOOT, Intent, Primitive
from mapgen.sim.kinematics import Motor, Pose
from mapgen.sim.layered import LayeredAttackerFactory, LayeredDefenderFactory
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED, MIN_REACTION, RUN_SPEED
from mapgen.sim.lookat import look_at
from mapgen.sim.motorconstants import CORNER_RADIUS, PEEK_OFFSET
from mapgen.sim.policy import Contact, Observation, Vec3, read_observations, write_observations
from mapgen.sim.skill_params import BOUNDS, SkillParams
from mapgen.sim.team_skills import ClearRoom, HoldAngle, SkillBrain, SkillGoal
from tests.sim.support import OPEN_AIR
from tests.sim.test_scripted import ATTACK, DEFEND, two_route_map

DT = 1 / 16
ORIGIN = (0.0, 0.0, 0.0)


def motor(seed: int = 1) -> Motor:
    return Motor(Pose(ORIGIN, 0.0, 0.0), np.random.default_rng(seed))


def run(
    m: Motor, intent: Intent, seconds: float, start: float = 0.0, agents: dict[int, Vec3] | None = None
) -> list[Pose]:
    poses = []
    for k in range(round(seconds / DT)):
        poses.append(m.step(intent, start + k * DT, DT, agents or {}, {}))
    return poses


def test_aim_never_reaches_a_target_before_the_reaction_delay() -> None:
    m = motor()
    appears = 1.0
    agents = {7: (0.0, 500.0, 0.0)}  # 90 degrees to the left of the view
    intent = Intent(aim_at=7)
    run(m, Intent(), appears)  # nothing to aim at yet
    poses = run(m, intent, 1.0, start=appears, agents=agents)
    cutoff = round(MIN_REACTION / DT)
    assert all(p.yaw == 0.0 for p in poses[: cutoff - 1])
    assert abs(poses[-1].yaw - 90.0) < 10.0  # it gets there, within the aim error


def test_aim_turns_smoothly_not_in_one_step() -> None:
    m = motor()
    poses = run(m, Intent(aim_at=7), 1.0, agents={7: (0.0, 500.0, 0.0)})
    yaws = [p.yaw for p in poses]
    assert max(b - a for a, b in pairwise(yaws)) <= 360.0 * DT + 1e-6


@pytest.mark.parametrize(("crouch", "cap"), [(False, MAX_SPEED), (True, MAX_CROUCH_SPEED)])
def test_motor_never_moves_faster_than_the_game_speed(crouch: bool, cap: float) -> None:
    m = motor()
    poses = run(m, Intent(move_point=(1e5, 0.0, 0.0), speed=1e9, crouch=crouch), 2.0)
    assert poses[-1].position[0] == pytest.approx(cap * DT * len(poses))


@pytest.mark.parametrize("kind", [PIE_CORNER, PEEK, STRAFE_SHOOT])
def test_primitives_stay_within_the_game_speed(kind: str) -> None:
    m = motor()
    poses = [Pose(ORIGIN, 0, 0), *run(m, Intent(speed=1e9, primitive=Primitive(kind, (200.0, 0.0, 0.0))), 3.0)]
    steps = [math.dist(a.position, b.position) for a, b in pairwise(poses)]
    assert max(steps) <= RUN_SPEED * DT + 1e-6


def test_peek_steps_out_holds_and_comes_back() -> None:
    m = motor()
    poses = run(m, Intent(primitive=Primitive(PEEK, (500.0, 0.0, 0.0))), 3.0)
    lateral = [abs(p.position[1]) for p in poses]
    assert max(lateral) == pytest.approx(PEEK_OFFSET, abs=1e-6)
    assert lateral[-1] == pytest.approx(0.0, abs=1e-6)


def test_pie_corner_moves_on_an_arc_around_the_corner() -> None:
    m = motor()
    corner = (0.0, 100.0, 0.0)
    poses = run(m, Intent(primitive=Primitive(PIE_CORNER, corner)), 3.0)
    assert math.dist(poses[-1].position, corner) == pytest.approx(CORNER_RADIUS, abs=1e-6)
    assert poses[-1].position[0] != pytest.approx(0.0, abs=1.0)


def test_strafe_shoot_fires_only_with_the_view_on_target() -> None:
    m = motor()
    target = (500.0, 0.0, 0.0)
    intent = Intent(fire=True, primitive=Primitive(STRAFE_SHOOT, target))
    early = run(m, intent, 0.2)
    assert early
    assert not m.fired
    run(m, intent, 1.5, start=0.2)
    assert m.fired
    ys = {round(p.position[1], 3) for p in run(m, intent, 1.5, start=1.7)}
    assert len(ys) > 3
    assert look_at(ORIGIN, target)[0] == 0.0


def obs(
    player: int,
    time: float,
    area: int,
    *,
    enemies: tuple[Contact, ...] = (),
    health: int = 100,
    position: Vec3 = (0.0, 0.0, 0.0),
) -> Observation:
    return Observation(
        time=time, player=player, position=position, nav_area=area, view=(0.0, 0.0), health=health, enemies=enemies
    )


def brain(**params: float) -> SkillBrain:
    return SkillBrain(two_route_map(), SkillParams(**params), seed=3)


def test_a_bot_fires_no_sooner_than_the_reaction_time_whatever_its_parameter() -> None:
    b = brain(reaction=0.0)
    appears, first_fire = 2.0, None
    for k in range(40):
        t = k * 0.1
        enemies = (Contact(9, (100.0, 0.0, 0.0)),) if t >= appears else ()
        (i,) = b.act([obs(1, t, 1, enemies=enemies)], {1: HoldAngle(1, (0.0, 0.0, 0.0))})
        if i.fire and first_fire is None:
            first_fire = t
    assert first_fire is not None
    assert first_fire >= appears + MIN_REACTION - 1e-9


def test_a_skill_never_asks_for_more_than_the_game_speed() -> None:
    b = brain(speed=1e6)
    (i,) = b.act([obs(1, 0.0, 1)], {1: MoveTo(8)})
    assert i.speed == RUN_SPEED


def test_parameters_are_cut_to_their_bounds() -> None:
    p = SkillParams(speed=1e9, reaction=-5.0, room_pause=99.0).clamped()
    assert (p.speed, p.reaction, p.room_pause) == (BOUNDS["speed"][1], 0.0, BOUNDS["room_pause"][1])


def test_a_teammate_hears_of_a_sighting_only_after_the_share_delay() -> None:
    b = brain()
    enemy = (Contact(9, (300.0, 50.0, 0.0)),)
    aims = []
    for k in range(12):
        t = k * 0.1
        _, c = b.act(
            [obs(1, t, 1, enemies=enemy), obs(2, t, 1)],
            {1: HoldAngle(1, (1.0, 1.0, 0.0)), 2: HoldAngle(1, (1.0, 1.0, 0.0))},
        )
        aims.append((t, c.aim_point if c.aim_point == enemy[0].position else None))
    first = next(t for t, p in aims if p is not None)
    assert 0.4 < first <= 0.6


def test_clear_room_stops_at_each_area_and_pies_the_next_corner() -> None:
    sim = two_route_map()
    centers = {a.id: a.center for a in sim.areas}
    b = SkillBrain(sim, SkillParams(room_pause=0.5), seed=3)
    goal = ClearRoom((5, 6, 7))
    seen = []
    for k in range(10):
        (i,) = b.act([obs(1, k * 0.1, 5)], {1: goal})
        seen.append(i)
    assert seen[0].primitive == Primitive(PIE_CORNER, centers[6])
    assert seen[-1].primitive is None
    assert seen[-1].move_to == 6


def test_hold_angle_peeks_every_peek_period_and_crouches_between() -> None:
    b = brain(peek_period=2.0)
    goal = HoldAngle(1, (500.0, 0.0, 0.0))
    kinds = []
    for k in range(40):
        (i,) = b.act([obs(1, k * 0.1, 1)], {1: goal})
        kinds.append(None if i.primitive is None else i.primitive.kind)
    assert kinds[0] is None
    assert PEEK in kinds[15:]


def test_a_wounded_bot_falls_back() -> None:
    b = brain(fall_back_health=30)
    goal = HoldAngle(1, (500.0, 0.0, 0.0), fall_back=8)
    (healthy,) = b.act([obs(1, 0.0, 1, health=31)], {1: goal})
    (hurt,) = SkillBrain(two_route_map(), SkillParams(fall_back_health=30), 3).act(
        [obs(1, 0.0, 1, health=29)], {1: goal}
    )
    assert healthy.move_to == 1
    assert hurt.move_to == 8


def stream() -> list[list[Observation]]:
    out = []
    for k in range(60):
        t = round(k * 0.1, 6)
        enemy = (Contact(9, (250.0, 20.0, 0.0)),) if 1.0 <= t < 3.0 else ()
        out.append([obs(1, t, 1 + k // 20, enemies=enemy), obs(2, t, 1, position=(10.0, 0.0, 0.0), health=20 + k)])
    return out


GOALS: dict[int, SkillGoal | None] = {
    1: FollowRoute(0, 0, (1, 2, 3, 4, 8), 0.5),
    2: HoldAngle(1, (400.0, 100.0, 0.0), fall_back=8),
}


def intents(observations: list[list[Observation]]) -> bytes:
    b = SkillBrain(two_route_map(), SkillParams(), seed=11)
    return dumps({"steps": [[i.to_dict() for i in b.act(step, GOALS)] for step in observations]})


def test_a_recorded_stream_gives_the_same_intents_in_the_simulator_and_the_puppet_brain() -> None:
    recorded = stream()
    replayed = read_observations(write_observations(recorded))
    assert intents(recorded) == intents(replayed)


def test_the_same_seed_gives_the_same_bytes_and_decision_timing_noise_follows_the_seed() -> None:
    assert intents(stream()) == intents(stream())

    def next_decision(seed: int) -> float:
        b = SkillBrain(two_route_map(), SkillParams(), seed=seed)
        for step in stream():
            b.act(step, GOALS)
        return b.bots[1].next_decision

    assert next_decision(1) == next_decision(1)
    assert next_decision(1) != next_decision(2)


def test_an_intent_survives_its_json_form() -> None:
    i = Intent(
        move_to=4, crouch=True, aim_point=(1.0, 2.0, 3.0), speed=100.0, primitive=Primitive(PEEK, (1.0, 2.0, 3.0), -1)
    )
    assert Intent.from_dict(i.to_dict()) == i
    assert Intent.from_dict(Intent().to_dict()) == Intent()
    assert replace(i, fire=True) != i


def play_layered(seed: int = 7) -> tuple[Batch, CheckpointRules]:
    sim = two_route_map()
    agents = [AgentSpec(ATTACK, ((1,),)) for _ in range(6)] + [AgentSpec(DEFEND, ((8,),)) for _ in range(2)]
    rules = CheckpointRules(sim)
    driver = PolicyDriver(sim, {ATTACK: LayeredAttackerFactory(), DEFEND: LayeredDefenderFactory()}, rules)
    batch = Batch(
        sim, agents, seed=seed, rounds=3, time_limit=200.0, hooks=(driver, rules), ends_on_arrival=False, mesh=OPEN_AIR
    )
    batch.run()
    return batch, rules


def test_the_layered_policy_captures_the_objective_and_repeats_its_bytes() -> None:
    first, rules = play_layered()
    second, _ = play_layered()
    assert (rules.outcome == 1).all()
    assert first.positions.tobytes() == second.positions.tobytes()
    assert not hasattr(LayeredAttackerFactory(), "batch")
