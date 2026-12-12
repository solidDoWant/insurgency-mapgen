"""Enemy bots block each other as walls do; teammates pass through each other."""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env
from mapgen.sim.hullfield import HULL_HALF_WIDTH, STANCE_HEIGHTS, build_field, hull_moves, players_move
from mapgen.sim.jaxmotor import idle_intents
from tests.sim.test_hullfield import GROUND, _boxes

STAND = STANCE_HEIGHTS[0]
# A corridor along x, 48 units wide between two walls: two hulls (34 wide) cannot pass side by side in it.
CORRIDOR = (
    (-300.0, 24.0, 0.0, 300.0, 60.0, 120.0),
    (-300.0, -60.0, 0.0, 300.0, -24.0, 120.0),
)
# Units a bot walks in a tick (a run at about 200 units a second, 32 ticks a second).
STRIDE = 6.0


def _corridor_world() -> Callable[[jax.Array, jax.Array], jax.Array]:
    field = build_field(_boxes(GROUND, *CORRIDOR), np.array([-200.0, -200.0, 200.0, 200.0]), (-100.0, 300.0))
    floors, free, origin = (jnp.asarray(a) for a in (field.floors, field.free, field.origin))

    def world(starts: jax.Array, ends: jax.Array) -> jax.Array:
        batch, bots = starts.shape[:2]
        moved = hull_moves(
            floors[None],
            free[None],
            jnp.zeros(batch * bots, jnp.int32),
            jnp.broadcast_to(origin, (batch * bots, 2)),
            starts.reshape(-1, 3),
            ends.reshape(-1, 3),
            jnp.full(batch * bots, STAND, jnp.float32),
            jnp.ones(batch * bots, jnp.bool_),
        )
        return moved.reshape(batch, bots, 3)

    return world


def _walk(start_gap: float, teams: tuple[int, int], ticks: int, toward: float = 1.0) -> np.ndarray:
    """Two bots in the corridor, `start_gap` apart in x, each walking toward the other (`toward` 1) or away
    from it (-1) for `ticks` ticks; their places at every tick (ticks + 1 x 2 x 3)."""
    world = _corridor_world()
    step = jax.jit(
        lambda here: players_move(
            here,
            here + jnp.array([[[toward * STRIDE, 0.0, 0.0], [-toward * STRIDE, 0.0, 0.0]]], jnp.float32),
            jnp.full((1, 2), STAND, jnp.float32),
            jnp.array([teams], jnp.int32),
            jnp.ones((1, 2), jnp.bool_),
            world=world,
        )
    )
    here = jnp.array([[[-start_gap / 2, 0.0, 0.0], [start_gap / 2, 0.0, 0.0]]], jnp.float32)
    path = [np.asarray(here[0])]
    for _ in range(ticks):
        here = step(here)
        path.append(np.asarray(here[0]))
    return np.stack(path)


def _overlap(path: np.ndarray) -> np.ndarray:
    """How deep the two boxes overlap on the ground at each tick (0 when apart)."""
    depth = 2 * HULL_HALF_WIDTH - np.abs(path[:, 0, :2] - path[:, 1, :2])
    return np.where(np.all(depth > 0.0, axis=-1), depth.min(axis=-1), 0.0)


def test_enemy_bots_walking_into_each_other_in_a_corridor_never_overlap() -> None:
    path = _walk(200.0, (2, 3), 40)
    assert np.all(_overlap(path) == 0.0)
    # They stop face to face, the first still on its side of the second.
    gap = path[-1, 1, 0] - path[-1, 0, 0]
    assert 2 * HULL_HALF_WIDTH <= gap < 2 * HULL_HALF_WIDTH + STRIDE * 2
    assert np.allclose(path[:, :, 2], 0.0)


def test_teammates_walking_into_each_other_in_a_corridor_pass_through() -> None:
    path = _walk(200.0, (2, 2), 40)
    assert path[-1, 0, 0] > path[-1, 1, 0] + 2 * HULL_HALF_WIDTH
    assert np.any(_overlap(path) > 0.0)


def test_enemy_bots_that_start_inside_each_other_walk_no_deeper_and_may_walk_out() -> None:
    # Two bots 27.6 units apart, inside two hull widths, as two players were seen clipped into each other.
    into = _walk(27.6, (2, 3), 10)
    assert np.allclose(into[:, :, 0], into[0, :, 0])
    out = _walk(27.6, (2, 3), 10, toward=-1.0)
    assert out[-1, 1, 0] - out[-1, 0, 0] >= 2 * HULL_HALF_WIDTH
    assert np.all(np.diff(_overlap(out)) <= 0.0)


def test_a_bot_that_is_not_solid_neither_blocks_nor_is_blocked() -> None:
    world = _corridor_world()
    here = jnp.array([[[-40.0, 0.0, 0.0], [40.0, 0.0, 0.0]]], jnp.float32)
    ends = jnp.array([[[40.0, 0.0, 0.0], [-40.0, 0.0, 0.0]]], jnp.float32)
    moved = players_move(
        here,
        ends,
        jnp.full((1, 2), STAND, jnp.float32),
        jnp.array([[2, 3]], jnp.int32),
        jnp.array([[True, False]]),
        world=world,
    )
    np.testing.assert_allclose(np.asarray(moved), np.asarray(ends), atol=1e-4)


def test_an_enemy_one_floor_up_does_not_block() -> None:
    def world(starts: jax.Array, ends: jax.Array) -> jax.Array:
        return ends

    here = jnp.array([[[0.0, 0.0, 0.0], [40.0, 0.0, STAND]]], jnp.float32)
    ends = jnp.array([[[40.0, 0.0, 0.0], [40.0, 0.0, STAND]]], jnp.float32)
    moved = players_move(
        here, ends, jnp.full((1, 2), STAND, jnp.float32), jnp.array([[2, 3]]), jnp.ones((1, 2), jnp.bool_), world=world
    )
    np.testing.assert_allclose(np.asarray(moved), np.asarray(ends))


def test_the_scripted_learner_and_its_target_never_overlap_in_the_level0_env() -> None:
    # The learner walks at the target it hunts, and the target walks its own route: both go through the
    # environment's one mover, so neither ends a step inside the other.
    state, obs = level0env.reset(
        jax.random.key(1), level0env.Level0Config(batch=64, episode_seconds=6.0, map_seeds=2, bot_collision=True)
    )
    closest = np.inf
    for k in range(40):
        state, obs = level0env.step(state, level0env.scripted_policy(obs, jax.random.key(k)))[:2]
        at = np.asarray(state.motors.position)
        apart = np.abs(at[:, 0, :2] - at[:, 1, :2]).max(axis=-1)
        # Two hulls this near in height overlap whatever their stance.
        level = np.abs(at[:, 0, 2] - at[:, 1, 2]) < STANCE_HEIGHTS[2]
        closest = min(closest, float(np.min(apart[np.asarray(state.has_target) & level], initial=np.inf)))
    assert 2 * HULL_HALF_WIDTH - 1e-3 <= closest < 2 * HULL_HALF_WIDTH + STRIDE


def test_a_bot_whose_world_move_turns_into_an_enemy_stays_where_it_was() -> None:
    # The cut move stops short of the enemy, but the world carries the bot further (a slide along a wall that
    # turns toward him): the bot keeps its place rather than end inside him.
    def world(starts: jax.Array, ends: jax.Array) -> jax.Array:
        return ends + jnp.array([20.0, 0.0, 0.0], jnp.float32)

    here = jnp.array([[[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]]], jnp.float32)
    ends = jnp.array([[[10.0, 0.0, 0.0], [60.0, 0.0, 0.0]]], jnp.float32)
    moved = players_move(
        here, ends, jnp.full((1, 2), STAND, jnp.float32), jnp.array([[2, 3]]), jnp.ones((1, 2), jnp.bool_), world=world
    )
    np.testing.assert_allclose(np.asarray(moved[0, 0]), [0.0, 0.0, 0.0])


def test_enemies_overlapping_almost_centre_to_centre_do_not_walk_through_each_other() -> None:
    path = _walk(2.0, (2, 3), 10)
    assert np.all(path[:, 0, 0] < path[:, 1, 0])
    assert np.all(np.diff(_overlap(path)) <= 0.0)


# The digest of the bots' places (rounded to a thousandth of a unit) over 20 steps of the scripted policy, in
# episodes whose learner walks into its target, taken on the mover before bots blocked each other.
PLACES_WITHOUT_BOT_COLLISION = "19f216b008279af43da4d88caf6bfd7a89a5ff519e027d71581fc96740001a2e"


def test_with_bot_collision_off_a_target_batch_moves_as_before() -> None:
    config = level0env.Level0Config(batch=64, episode_seconds=6.0, map_seeds=2)
    assert not config.bot_collision
    state, obs = level0env.reset(jax.random.key(1), config)
    digest = hashlib.sha256()
    for k in range(20):
        state, obs = level0env.step(state, level0env.scripted_policy(obs, jax.random.key(k)))[:2]
        digest.update(np.round(np.asarray(state.motors.position), 3).tobytes())
    assert digest.hexdigest() == PLACES_WITHOUT_BOT_COLLISION


def _gaps_after_walking_into_the_target() -> tuple[np.ndarray, np.ndarray]:
    """The x gaps from the learner to a target standing still 40 units ahead of it, after 12 steps of the learner
    walking at the target's place, with bot collision on: the episodes with a living target, then those whose
    target is dead from the start (every second episode)."""
    config = level0env.Level0Config(
        batch=16, episode_seconds=6.0, map_seeds=2, bot_collision=True, target_health=True, min_sight_share=0.0
    )
    state, _obs = level0env.reset(jax.random.key(1), config)
    dead = jnp.arange(16) % 2 == 1
    here = state.motors.position[:, 0]
    there = here + jnp.array([40.0, 0.0, 0.0], jnp.float32)
    position = state.motors.position.at[:, 1].set(there)
    route = jnp.broadcast_to(there[:, None, :], state.target_route.shape)
    state = state._replace(
        motors=state.motors._replace(position=position),
        target_route=route,
        target_next=jnp.zeros_like(state.target_next),
        has_target=~dead,
        target_health=jnp.where(dead, 0.0, state.target_health),
    )
    intent = idle_intents(16)._replace(has_move_point=jnp.ones(16, jnp.bool_), move_point=there)
    for _ in range(12):
        state = level0env.step(state, intent)[0]
    at = np.asarray(state.motors.position)
    gap = at[:, 1, 0] - at[:, 0, 0]
    return gap[::2], gap[1::2]


def test_a_living_target_blocks_the_learner() -> None:
    alive, _ = _gaps_after_walking_into_the_target()
    assert np.all(alive >= 2 * HULL_HALF_WIDTH - 1e-3)


def test_a_dead_target_does_not_block_the_learner() -> None:
    _, dead = _gaps_after_walking_into_the_target()
    assert np.all(dead < 2 * HULL_HALF_WIDTH - 1.0)


def test_a_falling_bot_just_over_an_enemys_head_is_held_when_its_step_would_end_inside_him() -> None:
    # The bot walks off a ledge 5 units over the enemy's head; the world drops it to a floor far below, and the
    # fall of the step takes it 80 units, so its box would end inside his.
    def world(starts: jax.Array, ends: jax.Array) -> jax.Array:
        return ends.at[:, 0, 2].set(-200.0)

    here = jnp.array([[[10.0, 0.0, STAND + 5.0], [0.0, 0.0, 0.0]]], jnp.float32)
    ends = here
    moved = players_move(
        here,
        ends,
        jnp.full((1, 2), STAND, jnp.float32),
        jnp.array([[2, 3]]),
        jnp.ones((1, 2), jnp.bool_),
        world=world,
        air_height=lambda i, z, floor: z - 80.0,
    )
    np.testing.assert_allclose(np.asarray(moved[0, 0]), [10.0, 0.0, STAND + 5.0])
