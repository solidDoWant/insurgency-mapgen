"""The view punch: a hit, a blast and a landing throw the view a learner sees off for a moment, and not its bullets."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_damage, level0env, level0recoil, viewpunch
from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import idle_intents
from tests.sim import parity_world as world
from tests.sim.jax_support import corridor_map
from tests.sim.test_explosive_use import ALL_ON, FRAG_FUSE, _batch
from tests.sim.test_fire_burn import _room
from tests.sim.test_level0env_target_fire import CONFIG


@pytest.mark.parametrize(
    ("group", "damage", "degrees"),
    [("head", 10.0, 5.0), ("head", 60.0, 12.0), ("chest", 10.0, 1.0), ("stomach", 35.0, 3.5), ("chest", 90.0, 4.0)],
)
def test_a_bullet_throws_the_view_up_by_its_damage_and_the_place_it_hits(
    group: str, damage: float, degrees: float
) -> None:
    pitch = viewpunch.hit_pitch(bullet_damage.HIT_GROUPS.index(group), damage)
    assert float(pitch) == pytest.approx(degrees)


@pytest.mark.parametrize("group", ["leftarm", "rightarm", "leftleg", "rightleg"])
def test_a_bullet_in_an_arm_or_a_leg_does_not_move_the_view(group: str) -> None:
    assert math.isnan(float(viewpunch.hit_pitch(bullet_damage.HIT_GROUPS.index(group), 50.0)))


def test_a_blast_throws_the_view_up_by_its_damage_to_four_degrees() -> None:
    assert np.asarray(viewpunch.blast_pitch(np.array([10.0, 90.0]))) == pytest.approx([2.0, 4.0])
    assert math.isnan(float(viewpunch.blast_pitch(0.0)))


@pytest.mark.parametrize(
    ("speed", "pitch", "side", "measured_side"),
    [
        # Measured in the game, five drops each. The view starts still.
        (275.0, -0.75, 0.1875, 0.18),
        (562.5, 4.875, 1.219, 0.87),
        # The rule on both sides of the narrow band in which the view goes up.
        (150.0, -0.75, 0.1875, 0.0),
        (559.0, -0.75, 1.21, 0.0),
        (577.0, -0.75, 1.255, 0.0),
        (632.0, -0.75, 1.393, 0.0),
    ],
)
def test_a_landing_throws_the_view_as_measured(speed: float, pitch: float, side: float, measured_side: float) -> None:
    still = jnp.zeros(2, jnp.float32)
    right, left = (viewpunch.step(still, 0.0, landed=speed, side=s, struck=jnp.nan) for s in (1.0, -1.0))
    assert np.asarray(right) == pytest.approx([side, pitch], abs=0.01)
    assert np.asarray(left) == pytest.approx([-side, pitch], abs=0.01)
    assert measured_side <= side


@pytest.mark.parametrize("play", [world.landing_view_level0, world.landing_view_level1])
def test_a_high_fall_throws_the_view_of_a_learner_down(play: Callable[..., float]) -> None:
    down = play((96.0, 0.0, world.PLATEAU), world.FLOOR_START, 40)
    assert down == pytest.approx(0.75, abs=0.01)


def test_the_punch_is_a_quarter_after_an_eighth_of_a_second_and_a_hit_or_a_landing_sets_its_pitch() -> None:
    start = jnp.asarray([1.0, 4.0], jnp.float32)
    still = viewpunch.step(start, 0.125, landed=0.0, side=1.0, struck=jnp.nan)
    assert np.asarray(still) == pytest.approx([0.2528, 1.0113], abs=1e-3)
    landed = viewpunch.step(start, 0.125, landed=200.0, side=-1.0, struck=jnp.nan)
    assert np.asarray(landed) == pytest.approx([0.2528 - 0.1875, -0.75], abs=1e-3)
    struck = viewpunch.step(start, 0.125, landed=0.0, side=0.0, struck=0.5)
    assert np.asarray(struck) == pytest.approx([0.2528, 0.5], abs=1e-3)


def test_a_learner_that_is_shot_sees_its_view_thrown_up_while_its_aim_stays() -> None:
    state, _ = level0env.reset(jax.random.key(3), CONFIG)
    # A hit takes a tenth of its damage, so the learner lives to see it. The view moves by the whole damage.
    state = state._replace(bot_scale=jnp.full_like(state.bot_scale, 0.1))
    seen, aim, taken = [], [], []
    for _ in range(40):
        result = level0env.step(state, idle_intents(CONFIG.batch))
        state = result.state
        seen.append(np.asarray(result.observation.pitch))
        aim.append(np.asarray(state.motors.pitch)[:, 0])
        taken.append(np.asarray(result.info.taken))
    off, hurt = np.array(seen) - np.array(aim), np.array(taken)
    first = hurt.cumsum(axis=0) == hurt
    alive = first & (hurt > 0.0) & (hurt < 100.0)
    assert alive.any()
    pitches = [np.asarray(viewpunch.hit_pitch(np.full(alive.sum(), group), 10.0 * hurt[alive])) for group in range(7)]
    allowed = np.nan_to_num(np.array(pitches), nan=0.0)
    assert np.abs(allowed - off[alive]).min(axis=0) == pytest.approx(0.0, abs=1e-3)
    assert off[alive].max() > 1.0
    # Before the first round the view is where the aim is.
    assert np.abs(off[hurt.cumsum(axis=0) == 0.0]).max() == 0.0


def test_the_bullets_of_the_engagement_give_the_punch_of_the_damage_they_take() -> None:
    bullets = BulletHits(["weapon_m4a1"] * 2, [0.1] * 2, aim_spread=[0.0] * 2)
    args: dict[str, Any] = {
        "key": jax.random.key(3),
        "shots": jnp.array([1, 0]),
        "target": jnp.array([1, 0]),
        "distance": jnp.full(2, 300.0, jnp.float32),
        "stance": jnp.zeros(2, jnp.int32),
        "aim_group": jnp.full(2, bullet_damage.HIT_GROUPS.index("chest"), jnp.int32),
        "spread_tan": jnp.zeros(2, jnp.float32),
    }
    through = {
        "positions": jnp.asarray([[0.0, 0.0, 0.0], [300.0, 0.0, 0.0]], jnp.float32),
        "bodies": jnp.array([[False, True], [False, False]]),
    }
    for extra in ({}, through):
        hits = bullets.tick(**args, **extra)
        lost, punch = hits.lost, hits.punch
        assert float(lost[1]) > 0.0
        assert float(punch[1]) == pytest.approx(min(0.1 * float(lost[1]), 4.0))
        assert math.isnan(float(punch[0]))


def test_a_blast_writes_the_punch_of_the_damage_it_takes() -> None:
    batch, _ = _batch(
        "jax", corridor_map(), (1, 6), [{"frag": 1}, {}], [ExplosiveCommand(0, 1, 0, "frag", 6)], features=ALL_ON
    )
    batch.state["blast_punch"] = np.full(batch.alive.shape, np.nan, np.float32)
    punches = []
    for _ in range(FRAG_FUSE + 2):
        batch.step()
        punches.append(np.asarray(batch.state["blast_punch"])[0].copy())
    # The frag goes off on the victim, and its reach takes in the thrower: both take the most a blast gives, and only
    # on that tick.
    seen = np.array(punches)
    assert np.nanmax(seen, axis=0) == pytest.approx([4.0, 4.0])
    assert np.isfinite(seen).any(axis=1).sum() == 1


def test_a_fire_grenade_hurts_and_does_not_throw_the_view() -> None:
    batch = _room(set(), {1: 6})
    batch.state["blast_punch"] = np.full(batch.alive.shape, np.nan, np.float32)
    for _ in range(3):
        batch.step()
        assert np.isnan(np.asarray(batch.state["blast_punch"])).all()
    assert float(np.asarray(batch.state["health"])[0, 1]) < 100.0


@pytest.mark.parametrize("cause", ["bullet_punch", "blast_punch"])
def test_a_hit_in_level_1_reaches_what_the_level_0_of_the_learner_sees(cause: str) -> None:
    env = world.level1_env(world.yard(), world.FLOOR_START, world.watch_view, carry=world.NO_VIEW_SEEN)
    stay = world.move_to_area(env, world.nearest_area(world.yard(), world.FLOOR_START))
    env.step(stay)
    assert world.highest_view(env) == 0.0
    env.batch.state[cause] = np.asarray([[4.0, np.nan]], np.float32)
    env.step(stay)
    env.step(stay)
    assert world.highest_view(env) == pytest.approx(4.0)
    # The view that aims stays where it was.
    assert float(np.asarray(env.batch.state["view"])[0, 0, 1]) == 0.0


def test_the_view_that_level_0_reads_goes_up_with_the_aim_punch_of_its_own_rounds() -> None:
    state, _ = level0env.reset(jax.random.key(3), CONFIG)
    read = jax.jit(jax.vmap(lambda s: level0env.knowledge(s, False).own.pitch, in_axes=(level0env.EPISODE_AXES,)))
    risen = state._replace(recoil=state.recoil._replace(pitch=jnp.full_like(state.recoil.pitch, 10.0)))
    lift = np.asarray(read(risen)) - np.asarray(read(state))
    assert lift == pytest.approx(10.0 * level0recoil.SCREEN_PUNCH, abs=1e-4)
    # The view that aims stays where it was.
    np.testing.assert_array_equal(risen.motors.pitch, state.motors.pitch)


def test_the_view_that_the_level_0_of_a_level_1_learner_reads_goes_up_with_its_aim_punch() -> None:
    env = world.level1_env(world.yard(), world.FLOOR_START, world.watch_view, carry=world.NO_VIEW_SEEN)
    stay = world.move_to_area(env, world.nearest_area(world.yard(), world.FLOOR_START))
    env.step(stay)
    assert world.highest_view(env) == 0.0
    world.set_own_punch(env, 10.0)
    env.step(stay)
    left = world.own_punch(env)
    assert 1.0 < left <= 10.0
    assert world.highest_view(env) == pytest.approx(level0recoil.SCREEN_PUNCH * left, rel=1e-4)
    assert float(np.asarray(env.batch.state["view"])[0, 0, 1]) == 0.0


def test_without_falls_or_rounds_a_level_0_episode_has_no_punch() -> None:
    state, _ = level0env.reset(jax.random.key(3), replace(CONFIG, falling=False, target_fires=False))
    assert state.view_punch is None
