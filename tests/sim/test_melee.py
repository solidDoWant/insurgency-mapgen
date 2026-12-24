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
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import idle_intents, is_behind, motor_state, motor_step
from mapgen.sim.settings import DEFAULT_KNOBS
from tests.sim.knife_scenes import STEPS, level0_attack

KNIVES = ("weapon_gurkha", "weapon_kabar")
# Measured in the game with the kabar and the view on the chest, units between the feet: hits at 75 and 80, none at 82,
# 85, 90 and 95.
REACH, TOO_FAR = 80.0, 82.0
# Measured in the game with the kabar and the attack held: one swing each 56 ticks. The view models of all three melee
# weapons have a swing of 26 frame steps at 30 a second, and the game takes the next swing when it ends.
SWING_SECONDS = 56 / 64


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
    # Fixed scales with room for items to come, not the largest of today's: an added weapon moves no other's input.
    # A firearm has 0, which is the low end of each.
    for name, key in (("melee_range", "MeleeRange"), ("melee_damage", "MeleeDamage")):
        _, low, high = ws.SCALES[name]
        scaled = 2 * (read[key]["value"] - low) / (high - low) - 1
        assert (vector[name], rifle[name]) == pytest.approx((scaled, -1.0)), name
        assert vector[name] > rifle[name], name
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


def test_a_level0_knife_bot_hurts_a_target_in_reach_once_each_cycle_and_no_other() -> None:
    # The attack is shorter than one swing, so one swing lands.
    lost, swings = level0_attack(50.0)
    assert (lost, swings) == (60.0, 1)
    assert level0_attack(200.0)[0] == 0.0
    # Past the cycle the knife swings again: it has no ammunition to run out of.
    assert level0_attack(50.0, steps=2 * STEPS)[1] == 2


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
    assert level0_attack(50.0, turned=turned)[0] == damage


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
