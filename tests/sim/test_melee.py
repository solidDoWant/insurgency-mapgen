"""A melee weapon is a weapon class of the stat table: its own stats, one swing each cycle, a box hit test."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import kit_values, level0env, theater_reads
from mapgen.sim import weapon_stats as ws
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import idle_intents, is_behind, motor_state, motor_step
from mapgen.sim.settings import DEFAULT_KNOBS

KNIVES = ("weapon_gurkha", "weapon_kabar")
# Measured in the game with the kabar and the view on the chest, units between the feet: hits at 75 and 80, none at 82,
# 85, 90 and 95.
REACH, TOO_FAR = 80.0, 82.0
# Measured in the game with the kabar and the attack held: one swing each 56 ticks. The view models of all three melee
# weapons have a swing of 26 frame steps at 30 a second, and the game takes the next swing when it ends.
SWING_SECONDS = 56 / 64
# Steps of 0.1 s in which the bot turns to the target before it attacks, then the steps of the attack (fewer than one
# swing lasts).
AIM_STEPS = 10
STEPS = 8


@pytest.mark.parametrize("knife", KNIVES)
def test_the_stat_table_and_vector_hold_the_knifes_own_stats(knife: str) -> None:
    doc = ws.load()
    read = theater_reads.load()["weapons"][knife]["melee"]
    played = ws.gun(doc, ws.configure(doc, knife))
    assert (played.melee_range, played.melee_damage, played.melee_behind, played.cycle) == (
        read["MeleeRange"]["value"],
        read["MeleeDamage"]["value"],
        read["MeleeDamageBehindBonus"]["value"],
        SWING_SECONDS,
    )
    vector = dict(zip(ws.LAYOUT, ws.vector(doc, knife).tolist(), strict=True))
    rifle = dict(zip(ws.LAYOUT, ws.vector(doc, "weapon_m4a1").tolist(), strict=True))
    assert (vector["class_melee"], rifle["class_melee"]) == (1.0, -1.0)
    assert (vector["melee_range"], rifle["melee_range"]) == (1.0, -1.0)
    assert (vector["melee_damage"], rifle["melee_damage"]) == (1.0, -1.0)
    assert vector["magazine"] == 0.0


def _swing(distance: float, yaw: float = 0.0) -> tuple[bool, float]:
    """One motor step of a bot that holds its view (`yaw` degrees off the target) and attacks a target `distance`
    ahead: whether the swing fired and the damage it lands."""
    state = motor_state(np.zeros(3), yaw, 0.0, replace(DEFAULT_KNOBS, reaction_time=0.0, aim_spread=0.0))
    intent = idle_intents(1)
    intent = jax.tree.map(lambda a: a[0], intent)._replace(
        aim_at=jnp.int32(0), fire=jnp.bool_(True), view_change=jnp.zeros(2, jnp.float32)
    )
    after = motor_step(
        state,
        intent,
        jnp.float32(1.0),
        TICK,
        jnp.asarray([[distance, 0.0, 0.0]], jnp.float32),
        jnp.ones(1, jnp.bool_),
        jnp.zeros(3),
        jnp.bool_(False),
        jax.random.PRNGKey(0),
        melee=jnp.asarray([75.0, 60.0], jnp.float32),
    )
    # A new target is aimed at from this step on; the swing is read on the next one.
    after = motor_step(
        after,
        intent,
        jnp.float32(1.0 + TICK),
        TICK,
        jnp.asarray([[distance, 0.0, 0.0]], jnp.float32),
        jnp.ones(1, jnp.bool_),
        jnp.zeros(3),
        jnp.bool_(False),
        jax.random.PRNGKey(0),
        melee=jnp.asarray([75.0, 60.0], jnp.float32),
    )
    return bool(after.fired), float(after.landing[1])


def test_the_motor_hits_up_to_the_reach_and_not_past_it() -> None:
    assert _swing(REACH) == (True, 60.0)
    assert _swing(TOO_FAR) == (False, 0.0)


@pytest.mark.parametrize("yaw", [0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0])
def test_a_swing_beside_the_target_hits_at_every_angle_measured_in_the_game(yaw: float) -> None:
    # Measured with the kabar at 60 units.
    assert _swing(60.0, yaw=yaw) == (True, 60.0)
    assert _swing(60.0, yaw=-yaw) == (True, 60.0)


def test_the_motor_misses_outside_the_arc_of_the_swing() -> None:
    # The library sweeps 45 degrees each way. At 80 units the widths of the box and the hull add 14.04 degrees.
    assert _swing(80.0, yaw=59.0)[0]
    assert not _swing(80.0, yaw=59.1)[0]


def _level0_attack(distance: float, steps: int = STEPS, *, turned: float = 180.0) -> tuple[float, int]:
    """The target's health lost and the swings made by a level-0 knife bot that attacks a target put `distance`
    ahead of it, over `steps` steps. The target looks `turned` degrees off the bot's own view (180: at the bot)."""
    config = level0env.Level0Config(
        batch=1, episode_seconds=6.0, map_seeds=1, weapon="weapon_kabar", guns="full", target_health=True
    )
    state, _ = level0env.reset(jax.random.key(3), config)
    motors = state.motors
    learner = motors.position[:, level0env.LEARNER]
    # Along the line to the drawn target, which is open ground: a point off the map would be moved back onto it.
    way = motors.position[:, level0env.TARGET] - learner
    way = way / jnp.linalg.norm(way, axis=-1, keepdims=True)
    target = learner + distance * way
    heading = jnp.degrees(jnp.arctan2(way[:, 1], way[:, 0]))
    motors = motors._replace(
        yaw=jnp.stack([heading, heading + turned], axis=1),
        pitch=jnp.zeros_like(motors.pitch),
        reaction_time=jnp.zeros_like(motors.reaction_time),
        aim_spread=jnp.zeros_like(motors.aim_spread),
        tracking_lag=jnp.zeros_like(motors.tracking_lag),
    )
    state = state._replace(motors=motors, has_target=jnp.ones(1, jnp.bool_))
    aim = idle_intents(1)._replace(aim_at=jnp.full(1, level0env.TARGET, jnp.int32))
    swings = 0
    for step in range(AIM_STEPS + steps):
        # The target stays put: it would otherwise walk its route out of the test's distance.
        state = state._replace(
            motors=state.motors._replace(
                position=state.motors.position.at[:, level0env.TARGET].set(target),
                yaw=state.motors.yaw.at[:, level0env.TARGET].set(heading + turned),
            )
        )
        state = level0env.step(state, aim._replace(fire=jnp.full(1, step >= AIM_STEPS))).state
        swings += int(state.motors.fired[0, level0env.LEARNER])
    # The target holds still within one step's walk of where it was put.
    apart = float(jnp.linalg.norm(state.motors.position[0, level0env.TARGET] - learner[0]))
    assert abs(apart - distance) < 20.0
    return float(FULL_HEALTH - state.target_health[0]), swings


def test_a_level0_knife_bot_hurts_a_target_in_reach_once_each_cycle_and_no_other() -> None:
    # The attack is shorter than one swing, so one swing lands.
    lost, swings = _level0_attack(50.0)
    assert (lost, swings) == (60.0, 1)
    assert _level0_attack(200.0)[0] == 0.0
    # Past the cycle the knife swings again: it has no ammunition to run out of.
    assert _level0_attack(50.0, steps=2 * STEPS)[1] == 2


@pytest.mark.parametrize(
    "options",
    [
        {"guns": "full", "target_health": True, "episode_loadout": True},
        {"guns": "full", "target_health": True, "episode_loadout": True, "weapon_draw": True},
        {"guns": "full", "launcher_mix": ("weapon_at4",)},
        {"guns": "full", "target_health": True, "falling": True, "target_fires": True},
    ],
    ids=["episode_loadout", "weapon_draw", "launcher_mix", "target_fires"],
)
def test_a_level0_knife_bot_refuses_what_only_a_firearm_plays(options: dict[str, Any]) -> None:
    with pytest.raises(level0env.Level0EnvError, match="a melee weapon plays without"):
        level0env.Level0Config(weapon="weapon_kabar", **options)


@pytest.mark.parametrize("knife", KNIVES)
def test_a_level0_knife_bot_refuses_a_stage_with_no_gun(knife: str) -> None:
    with pytest.raises(level0env.Level0EnvError, match="a melee weapon needs guns"):
        level0env.Level0Config(weapon=knife)


def test_a_level0_knife_bot_weighs_what_the_default_primary_carries(monkeypatch: pytest.MonkeyPatch) -> None:
    # The stock kits weigh 0 in the server's theater, so the two weights are set apart here.
    monkeypatch.setattr(kit_values, "weapon_kit_weight", lambda _, weapon: 64.0 if weapon == "weapon_kabar" else 320.0)

    def fields(**options: Any) -> tuple[np.ndarray, np.ndarray]:
        config = level0env.Level0Config(batch=1, episode_seconds=6.0, map_seeds=1, guns="full", **options)
        state, _ = level0env.reset(jax.random.key(3), config)
        return np.asarray(state.weight_motion), np.asarray(state.weight_input)

    knife = fields(weapon="weapon_kabar", own_weight=True)
    default = fields(own_weight=True)
    np.testing.assert_allclose(knife[0], default[0], rtol=1e-6)
    np.testing.assert_allclose(knife[1], default[1], rtol=1e-6)
    np.testing.assert_allclose(knife[1], 0.5, rtol=1e-6)


@pytest.mark.parametrize(
    ("turned", "damage"), [(0.0, 260.0), (45.0, 260.0), (95.0, 60.0), (135.0, 60.0), (180.0, 60.0)]
)
def test_a_swing_from_behind_does_the_damage_measured_in_the_game(turned: float, damage: float) -> None:
    # Measured with the kabar, no armour, at these angles between the two views (95 stands for the measured 90, which
    # is the edge of the rule).
    assert _level0_attack(50.0, turned=turned)[0] == damage


@pytest.mark.parametrize(
    ("yaw", "target_yaw", "behind"),
    [
        (0.0, 0.0, True),
        (59.0, 0.0, True),
        (61.0, 0.0, False),
        (0.0, 89.0, True),
        (0.0, 91.0, False),
        # Both look within their limits of the line between them, but too far from each other.
        (-50.0, 50.0, True),
        (-50.0, 60.0, False),
        (0.0, 180.0, False),
    ],
)
def test_a_swing_is_from_behind_inside_the_angles_of_the_game(yaw: float, target_yaw: float, behind: bool) -> None:
    here, there = jnp.zeros(3), jnp.array([50.0, 0.0, 0.0])
    assert bool(is_behind(here, jnp.float32(yaw), there, jnp.float32(target_yaw))) is behind
