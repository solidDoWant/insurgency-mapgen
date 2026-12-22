"""The level-0 motor's hit model: where a round lands becomes a hit group and the health it takes."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage, bullet_hits, theater_values
from mapgen.sim.jaxmotor import (
    AIM_AGENT,
    AIM_NONE,
    MotorState,
    body_yaw,
    hit_model,
    idle_intents,
    motor_state,
    motor_step,
)
from mapgen.sim.settings import Level0Knobs

DT = 1 / 16
WEAPON = "weapon_m4a1"
DISTANCE = 400.0
HEAVY = "ins_heavy_armor"
_motor_step = jax.jit(motor_step, static_argnames="dt")


def _step(model: object, punch: tuple[float, float], *, fire: bool = True) -> MotorState:
    state = motor_state((0.0, 0.0, 0.0), knobs=Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0))
    state = state._replace(punch=jnp.asarray(punch, jnp.float32))
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    one = one._replace(aim_at=jnp.int32(1), fire=jnp.bool_(fire), view_change=jnp.zeros(2, jnp.float32))
    agents = np.array([[0.0, 0.0, 0.0], [DISTANCE, 0.0, 0.0]], np.float32)
    present = np.ones(2, bool)
    key = jax.random.key(3)
    out: MotorState = _motor_step(
        state, one, 0.0, DT, agents, present, jnp.zeros(3, jnp.float32), False, key, hits=model
    )
    return out


def _pitch_to(up: float, aim: float) -> float:
    return math.degrees(math.atan2(up - aim, DISTANCE))


def _expected(group: str, armour_name: str) -> float:
    worn = None if armour_name == "none" else armour_name
    return bullet_damage.health_lost(theater_values.load(), WEAPON, group, DISTANCE, "tug", armour=worn)


@pytest.mark.parametrize("group", ["head", "chest", "stomach"])
@pytest.mark.parametrize("armour_name", ["none", HEAVY])
def test_damage_of_a_landing_point_is_the_health_lost_in_the_armour(group: str, armour_name: str) -> None:
    hit_map = bullet_hits.committed_map()
    model = hit_model(WEAPON, armour=armour_name)
    punch = (0.0, _pitch_to(hit_map.middle("stand", group), hit_map.middle("stand", "chest")))
    landing = np.asarray(_step(model, punch).landing)
    assert int(landing[0]) == bullet_damage.HIT_GROUPS.index(group)
    assert landing[1] == pytest.approx(_expected(group, armour_name), abs=1e-3)


def test_the_motor_agrees_with_the_numpy_round_damage() -> None:
    hit_map = bullet_hits.committed_map()
    aim = hit_map.middle("stand", "chest")
    for pitch in (-12.0, -3.0, 0.0, 2.0, 5.0, 9.0):
        landing = np.asarray(_step(hit_model(WEAPON), (0.0, pitch)).landing)
        group, lost = bullet_hits.round_damage(
            hit_map,
            bullet_hits.damage_table([WEAPON]),
            shooter=np.array([0]),
            stance=np.array([0]),
            distance=np.array([DISTANCE]),
            aim_height=np.array([aim]),
            yaw_error=np.array([0.0]),
            pitch_error=np.array([math.radians(pitch)]),
        )
        assert int(landing[0]) == int(group[0])
        assert landing[1] == pytest.approx(float(lost[0]), abs=1e-3)


def test_a_head_aim_does_more_damage_than_a_chest_aim_against_heavy_chest_armour() -> None:
    hit_map = bullet_hits.committed_map()
    chest = hit_map.middle("stand", "chest")
    head = hit_map.middle("stand", "head")
    model = hit_model(WEAPON, armour=HEAVY)
    at_head = np.asarray(_step(model, (0.0, _pitch_to(head, chest))).landing)
    at_chest = np.asarray(_step(model, (0.0, 0.0)).landing)
    assert at_head[1] > at_chest[1] > 0.0


def test_a_round_that_leaves_the_body_takes_nothing_and_no_round_has_no_landing() -> None:
    model = hit_model(WEAPON)
    wide = np.asarray(_step(model, (45.0, 0.0)).landing)
    assert int(wide[0]) == bullet_hits.MISS
    assert wide[1] == 0.0
    idle = np.asarray(_step(model, (0.0, 0.0), fire=False).landing)
    assert idle[1] == 0.0


def test_without_a_hit_model_the_motor_state_has_the_same_structure_as_before() -> None:
    start = motor_state((0.0, 0.0, 0.0))
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    args = (
        one,
        0.0,
        DT,
        np.zeros((2, 3), np.float32),
        np.ones(2, bool),
        jnp.zeros(3, jnp.float32),
        False,
        jax.random.key(0),
    )
    after = jax.jit(motor_step, static_argnames="dt")(start, *args)
    assert after.landing is None
    assert str(jax.tree.structure(after)) == str(jax.tree.structure(start))
    lowered = jax.jit(motor_step, static_argnames="dt").lower(start, *args).as_text()
    with_model = jax.jit(motor_step, static_argnames="dt").lower(start, *args, hits=hit_model(WEAPON)).as_text()
    assert len(with_model) > len(lowered)


def test_a_round_inside_the_hit_disc_but_off_the_silhouette_is_not_a_hit() -> None:
    from mapgen.sim.jaxmotor import hit_box_offset  # noqa: PLC0415

    hit_map = bullet_hits.committed_map()
    aim = hit_map.middle("stand", "chest")
    table = bullet_hits.damage_table([WEAPON])
    inside_miss, inside_hit = None, None
    for yaw in np.linspace(-6.0, 6.0, 25):
        for pitch in np.linspace(-10.0, 10.0, 41):
            if float(hit_box_offset(yaw, pitch, DISTANCE)) > 1.0:
                continue
            group, _ = bullet_hits.round_damage(
                hit_map,
                table,
                shooter=np.array([0]),
                stance=np.array([0]),
                distance=np.array([DISTANCE]),
                aim_height=np.array([aim]),
                yaw_error=np.array([math.radians(yaw)]),
                pitch_error=np.array([math.radians(pitch)]),
            )
            if int(group[0]) < 0 and inside_miss is None:
                inside_miss = (float(yaw), float(pitch))
            if int(group[0]) >= 0 and inside_hit is None:
                inside_hit = (float(yaw), float(pitch))
    assert inside_miss is not None
    assert inside_hit is not None
    for point, expect in ((inside_miss, False), (inside_hit, True)):
        # The punch is the round's turn off the aim point.
        out = _step(hit_model(WEAPON), (point[0], point[1]))
        assert bool(out.fired) is expect
        assert (int(np.asarray(out.landing)[0]) >= 0) is expect


def off_the_chest_to_the_leg() -> tuple[float, float]:
    """The turn (degrees) from the chest of a prone target with its left side to the shooter to its lower left leg, 40
    units behind the target's origin."""
    across, up = bullet_hits.committed_map().aim_point("prone", "chest", "side")
    return math.degrees(math.atan2(-40.0 - across, DISTANCE)), _pitch_to(3.0, up)


@pytest.mark.parametrize(("facing", "group"), [(90.0, "leftleg"), (0.0, None), (180.0, None), (-90.0, "leftarm")])
def test_a_round_beside_a_prone_target_hits_its_leg_only_when_the_leg_lies_there(
    facing: float, group: str | None
) -> None:
    # The shooter looks along +x, so a target that faces +y has its legs on the shooter's right. One that faces -y has
    # its arms there, and both sides share the measured left one.
    model = hit_model(WEAPON, stance="prone")._replace(facing=jnp.float32(facing))
    landing = np.asarray(_step(model, off_the_chest_to_the_leg()).landing)
    assert int(landing[0]) == (bullet_hits.MISS if group is None else bullet_damage.HIT_GROUPS.index(group))


@pytest.mark.parametrize(
    ("aims", "walks", "prone", "body", "faces"),
    [
        ((True, True), True, False, 45.0, 90.0),
        # Its target died in this step: its body does not turn to its way while it still looks there.
        ((True, False), True, False, 90.0, 90.0),
        ((False, False), True, False, 90.0, 0.0),
        # It stands: its body stays as it was. Before its first step it faced where it looks.
        ((False, False), False, False, 45.0, 45.0),
        ((False, False), False, False, np.nan, 90.0),
        ((False, False), False, True, 45.0, 30.0),
    ],
)
def test_a_body_turns_with_an_aim_or_on_a_walk_and_else_stays(
    aims: tuple[bool, bool], walks: bool, prone: bool, body: float, faces: float
) -> None:
    # `aims`: in the step before and in this one. The bot looks north, its last move went east, and when prone it lies
    # at 30 degrees.
    before = motor_state([0.0, 0.0, 0.0])._replace(
        yaw=jnp.float32(90.0),
        aim_kind=jnp.int32(AIM_AGENT if aims[0] else AIM_NONE),
        stance=jnp.int32(bullet_hits.STANCES.index("prone" if prone else "stand")),
        prone_yaw=jnp.float32(30.0),
    )
    after = before._replace(
        aim_kind=jnp.int32(AIM_AGENT if aims[1] else AIM_NONE),
        position=jnp.asarray([17.0 * walks, 0.0, 0.0], jnp.float32),
    )
    assert float(body_yaw(after, before, jnp.float32(body))) == pytest.approx(faces)
