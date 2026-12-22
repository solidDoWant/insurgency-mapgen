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
from mapgen.sim.jaxmotor import idle_intents, motor_state, motor_step
from mapgen.sim.settings import DEFAULT_KNOBS

KNIVES = ("weapon_gurkha", "weapon_kabar")
# The theater's melee range is 75. The swept box adds the half widths of the box (4) and of a player's hull (16).
REACH = 95.0
# Steps in which the bot turns to the target before it attacks, then the steps of the attack (fewer than the knife's
# 2 s cycle lasts).
AIM_STEPS = 10
STEPS = 15


@pytest.mark.parametrize("knife", KNIVES)
def test_the_stat_table_and_vector_hold_the_knifes_own_stats(knife: str) -> None:
    doc = ws.load()
    read = theater_reads.load()["weapons"][knife]["melee"]
    played = ws.gun(doc, ws.configure(doc, knife))
    assert (played.melee_range, played.melee_damage, played.cycle) == (
        read["MeleeRange"]["value"],
        read["MeleeDamage"]["value"],
        read["MeleeWeaponIdleTime"]["value"],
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
    assert _swing(REACH + 1.0) == (False, 0.0)


def test_the_motor_misses_outside_the_cone_of_the_swept_box() -> None:
    # At 80 units the widths of the box and the hull subtend 14.04 degrees each way.
    assert _swing(80.0, yaw=14.0)[0]
    assert not _swing(80.0, yaw=14.1)[0]


def _level0_attack(distance: float, steps: int = STEPS) -> tuple[float, int]:
    """The target's health lost and the swings made by a level-0 knife bot that attacks a target put `distance`
    ahead of it, over `steps` steps."""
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
        yaw=jnp.broadcast_to(heading[:, None], motors.yaw.shape),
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
            motors=state.motors._replace(position=state.motors.position.at[:, level0env.TARGET].set(target))
        )
        state = level0env.step(state, aim._replace(fire=jnp.full(1, step >= AIM_STEPS))).state
        swings += int(state.motors.fired[0, level0env.LEARNER])
    # The target holds still within one step's walk of where it was put.
    apart = float(jnp.linalg.norm(state.motors.position[0, level0env.TARGET] - learner[0]))
    assert abs(apart - distance) < 20.0
    return float(FULL_HEALTH - state.target_health[0]), swings


def test_a_level0_knife_bot_hurts_a_target_in_reach_once_each_cycle_and_no_other() -> None:
    # The attack lasts less than the knife's 2 s cycle, so one swing lands.
    lost, swings = _level0_attack(50.0)
    assert (lost, swings) == (60.0, 1)
    assert _level0_attack(200.0)[0] == 0.0
    # Past the cycle the knife swings again: it has no ammunition to run out of.
    assert _level0_attack(50.0, steps=STEPS + 15)[1] == 2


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
