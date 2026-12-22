"""A blast and a flash deafen the players near them: they hear less for a while, and they know it."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import deafness
from mapgen.sim import fireperception as fp
from mapgen.sim import grenadeperception as grenades
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ExplosiveCommand
from mapgen.sim.level1learned import flat_input
from tests.sim.jax_support import corridor_map
from tests.sim.test_explosive_use import ALL_ON, FRAG_FUSE, _batch
from tests.sim.test_fire_burn import _room
from tests.sim.test_live_grenades import _env, _facing, _listen, _offset, _throw


def _hearing_ear(agents: int) -> deafness.Deafness:
    return deafness.Deafness(np.zeros(agents, np.int32), np.zeros(agents, np.int32), np.ones(agents, np.float32))


def _heard(deaf: deafness.Deafness, tick: int) -> np.ndarray:
    return np.asarray(deafness.hearing(np, dict(zip(deafness.KEYS, deaf, strict=True)), tick))


def test_a_flash_deafens_by_the_distance_as_the_game_does() -> None:
    distance = np.array([100.0, 599.0, 700.0, 900.0, 1001.0, 100.0])
    reached = np.array([True, True, True, True, True, False])
    deaf = deafness.after_flash(np, _hearing_ear(6), distance, reached, 50)
    assert (_heard(deaf, 50) == 1.0).all(), "the effect comes a quarter of a second after the flash"
    assert _heard(deaf, 54).tolist() == pytest.approx([0.0, 0.0, 0.5, 0.5, 1.0, 1.0])
    seconds = (np.array([_heard(deaf, t) for t in range(50, 100)]) < 1.0).sum(axis=0) * TICK
    assert seconds == pytest.approx([1.6, 1.6, 1.0, 1.5, 0.0, 0.0])


def test_a_blast_deafens_those_it_hurts_for_three_seconds_and_a_second_one_starts_it_again() -> None:
    hurt = np.array([True, False])
    deaf = deafness.after_blast(np, _hearing_ear(2), hurt, 10)
    first = np.array([_heard(deaf, t) for t in range(80)])
    assert first[:13, 0].tolist() == [1.0] * 13
    assert first[13:43, 0].tolist() == [0.5] * 30
    assert first[43:, 0].tolist() == [1.0] * 37
    assert (first[:, 1] == 1.0).all()
    again = deafness.after_blast(np, deaf, hurt, 30)
    second = np.array([_heard(again, t) for t in range(30, 80)])
    assert second[:33, 0].tolist() == [0.5] * 33, "no gap while the second effect is on its way"
    assert (second[33:, 0] == 1.0).all()


def test_a_deafened_player_hears_a_shot_at_half_its_gain_and_one_with_only_a_ringing_hears_none() -> None:
    reach = float(fp.gunshot_range(fp.UNSILENCED_DB, 0.5))
    full = float(fp.gunshot_gain(fp.UNSILENCED_DB, reach))
    assert full == pytest.approx(2.0 * fp.HEARD_GAIN, rel=1e-3)
    players = jnp.arange(1, 5)
    # Players 1 and 2 stand a little inside the range at half the gain, 3 a little outside it, 4 on the shooter.
    positions = jnp.asarray([[x, 0.0, 0.0] for x in (0.0, 0.99 * reach, 0.99 * reach, 1.01 * reach, 0.0)], jnp.float32)
    out = fp.observe_fire(
        fp.empty_buffers(4),
        fp.shots_of(jnp.arange(5) == 0, positions, jnp.tile(positions[1], (5, 1)), fp.UNSILENCED_DB),
        now=1.0,
        players=players,
        positions=positions,
        yaw=jnp.zeros(4),
        alive=jnp.ones(4, bool),
        impact_visible=jnp.zeros((4, 5), bool),
        origin_visible=jnp.zeros((4, 5), bool),
        key=jax.random.key(0),
        hearing=jnp.asarray([1.0, 0.5, 0.5, 0.0]),
    )
    assert (~np.isnan(np.asarray(out.heard_time)[:, 0])).tolist() == [True, True, False, False]


def test_a_frag_deafens_the_agent_it_hurts_and_not_the_one_out_of_its_reach() -> None:
    # The frag goes off 300 units from its thrower and 800 from the other agent; its radius is 750.
    batch, _ = _batch(
        "jax", corridor_map(), (5, 10), [{"frag": 1}, {}], [ExplosiveCommand(0, 1, 0, "frag", 2)], features=ALL_ON
    )
    for _ in range(FRAG_FUSE + 6):
        batch.step()
    hears = np.asarray(
        jax.vmap(lambda s: deafness.hearing(jnp, s, batch.tick - 1))(
            {k: jnp.asarray(batch.state[k]) for k in deafness.KEYS}
        )
    )[0]
    health = np.asarray(batch.state["health"])[0]
    assert 0.0 < health[0] < 100.0 == health[1]
    assert hears.tolist() == [0.5, 1.0]


def test_a_molotov_hurts_and_deafens_nobody() -> None:
    batch = _room(set(), {1: 6})
    for _ in range(6):
        batch.step()
    assert float(np.asarray(batch.state["health"])[0, 1]) < 100.0
    assert np.asarray(batch.state["deaf_share"]).min() == 1.0


def test_a_deafened_bot_loses_the_far_landing_from_its_input_and_knows_that_it_is_deaf() -> None:
    env = _env()
    spot = _throw(env, thrower=1, target=0, landed_ago=3)
    far = 0.75 * float(fp.hearing_range(grenades.LANDING_DB))
    _facing(env, 0, _offset(spot, 0.0), area=0, back=-far)
    _listen(env, 3)
    obs = env.observation()
    assert np.asarray(obs.grenade_heard_known)[0, 0].any()
    assert np.asarray(obs.own_deaf)[0, 0] == 0.0
    before = np.asarray(flat_input(obs))[0, 0]
    # Deaf since before the landing, which is before tick 0.
    for key, value in zip(deafness.KEYS, (-10, 10_000, 0.5), strict=True):
        leaf = np.array(env.batch.state[key])
        leaf[:, 0] = value
        env.batch.state[key] = leaf
    # The same landing again, to deaf ears.
    _listen(env, 3)
    obs = env.observation()
    assert not np.asarray(obs.grenade_heard_known)[0, 0].any()
    assert np.asarray(obs.own_deaf)[0, 0] == pytest.approx(0.5)
    assert (np.asarray(flat_input(obs))[0, 0] != before).any()
