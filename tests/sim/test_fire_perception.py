"""A bot hears and sees fire near it from a hidden shooter, and perceives nothing out of range."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import fireperception as fp
from mapgen.sim.policy import TeamObservations

# Agents: 0 is the hidden shooter, 1 faces the doorway, 2 is out of range, 3 stands near 1.
POSITIONS = np.array([[0, 0, 0], [600, 100, 0], [9000, 0, 0], [700, -100, 0]], np.float32)
DOORWAY = np.array([1000.0, 0.0, 0.0], np.float32)


def _shots(*, db: float = fp.UNSILENCED_DB, kind: int = fp.IMPACT, tracer: bool = False) -> fp.Shots:
    return fp.Shots(
        live=jnp.array([True, False]),
        shooter=jnp.array([0, 0]),
        origin=jnp.array([POSITIONS[0], POSITIONS[0]]),
        impact=jnp.array([DOORWAY, DOORWAY]),
        level_db=jnp.array([db, db]),
        kind=jnp.array([kind, 0]),
        tracer=jnp.array([tracer, False]),
    )


def _observe(
    shots: fp.Shots,
    buffers: fp.FireBuffers | None = None,
    *,
    now: float = 1.0,
    yaw: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sees: tuple[bool, bool, bool] = (True, False, True),
    seed: int = 0,
) -> fp.FireBuffers:
    players = jnp.array([1, 2, 3])
    visible = jnp.array([[s, s] for s in sees])
    return fp.observe_fire(
        buffers or fp.empty_buffers(3),
        shots,
        now=now,
        players=players,
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.array(yaw, jnp.float32),
        alive=jnp.ones(3, bool),
        impact_visible=visible,
        origin_visible=jnp.zeros((3, 2), bool),
        key=jax.random.PRNGKey(seed),
    )


def test_a_round_that_ends_in_the_own_body_is_not_seen_and_one_beside_it_is() -> None:
    for offset, seen in ((0.0, False), (30.0, True)):
        spot = jnp.asarray(POSITIONS[1] + np.array([offset, 0.0, 0.0], np.float32))
        after = _observe(_shots()._replace(impact=jnp.stack([spot, spot])))
        assert bool(~jnp.isnan(after.seen_fire_time[0, 0])) is seen


def test_hearing_range_follows_the_sound_level() -> None:
    # 2000 / attenuation, with attenuation 20 / (dB - 50) above 50 dB and 4 at or below it.
    assert float(fp.hearing_range(75.0)) == pytest.approx(2500.0)
    assert float(fp.hearing_range(94.0)) == pytest.approx(4400.0)
    assert float(fp.hearing_range(110.0)) == pytest.approx(6000.0)
    assert float(fp.hearing_range(50.0)) == pytest.approx(500.0)
    assert float(fp.hearing_range(40.0)) == pytest.approx(500.0)
    assert np.isinf(float(fp.hearing_range(0.0)))


def test_a_gunshot_is_heard_as_far_as_the_client_plays_it() -> None:
    """The gain of the client at its default settings, worked out by hand from its formula, and the range where it
    falls to 0.01."""
    distances = jnp.array([3000.0, 6000.0])
    assert np.asarray(fp.gunshot_gain(94.0, distances)) == pytest.approx([0.1902, 0.0301], abs=1e-4)
    assert float(fp.gunshot_gain(60.0, 1000.0)) == pytest.approx(0.0245, abs=1e-4)
    assert float(fp.gunshot_range(fp.UNSILENCED_DB)) == pytest.approx(8090.0, abs=2.0)
    assert float(fp.gunshot_range(fp.SILENCED_DB)) == pytest.approx(7195.0, abs=2.0)


def test_a_bot_facing_the_doorway_hears_and_sees_the_hidden_shooter_fire_there() -> None:
    b = _observe(_shots())
    assert float(b.heard_time[0, 0]) == 1.0
    # The shooter is due west of the bot at (600, 100): about 170 degrees, give or take the noise.
    assert abs(abs(float(b.heard_yaw[0, 0])) - 170.5) < 60
    assert abs(float(b.heard_distance[0, 0]) - 608.3) < 608.3 * 0.5
    assert float(b.seen_fire_time[0, 0]) == 1.0
    assert int(b.seen_fire_kind[0, 0]) == fp.IMPACT
    assert np.asarray(b.seen_fire_position[0, 0]).tolist() == DOORWAY.tolist()


def test_a_bot_out_of_hearing_range_perceives_nothing() -> None:
    b = _observe(_shots())
    assert np.isnan(np.asarray(b.heard_time[1])).all()
    assert (np.asarray(b.seen_fire_kind[1]) == -1).all()


def test_a_bot_facing_away_hears_but_does_not_see_the_impact() -> None:
    b = _observe(_shots(), yaw=(180.0, 0.0, 0.0))
    assert float(b.heard_time[0, 0]) == 1.0
    assert (np.asarray(b.seen_fire_kind[0]) == -1).all()


def test_an_impact_behind_cover_is_not_seen() -> None:
    b = _observe(_shots(), sees=(False, False, False))
    assert (np.asarray(b.seen_fire_kind[0]) == -1).all()
    assert float(b.heard_time[0, 0]) == 1.0


def test_a_silenced_shot_is_heard_over_a_shorter_range() -> None:
    # 7700 units away: inside the unsilenced range (8090), outside the silenced one (7195).
    moved = POSITIONS.copy()
    moved[0] = [-7100, 100, 0]

    def heard(db: float) -> bool:
        shots = _shots(db=db)._replace(origin=jnp.array([moved[0], moved[0]]))
        out = fp.observe_fire(
            fp.empty_buffers(3),
            shots,
            now=1.0,
            players=jnp.array([1, 2, 3]),
            positions=jnp.asarray(moved),
            yaw=jnp.zeros(3),
            alive=jnp.ones(3, bool),
            impact_visible=jnp.zeros((3, 2), bool),
            origin_visible=jnp.zeros((3, 2), bool),
            key=jax.random.PRNGKey(0),
        )
        return not np.isnan(float(out.heard_time[0, 0]))

    assert heard(fp.UNSILENCED_DB)
    assert not heard(fp.SILENCED_DB)


def test_a_tracer_is_seen_from_its_origin_when_the_impact_is_out_of_view() -> None:
    shots = _shots(tracer=True)
    players = jnp.array([1, 2, 3])
    out = fp.observe_fire(
        fp.empty_buffers(3),
        shots,
        now=1.0,
        players=players,
        positions=jnp.asarray(POSITIONS),
        yaw=jnp.array([180.0, 0.0, 0.0]),
        alive=jnp.ones(3, bool),
        impact_visible=jnp.zeros((3, 2), bool),
        origin_visible=jnp.array([[True, True]] * 3),
        key=jax.random.PRNGKey(0),
    )
    assert int(out.seen_fire_kind[0, 0]) == fp.IMPACT


def test_events_are_forgotten_after_the_recent_window_and_the_newest_comes_first() -> None:
    b = _observe(_shots(), now=1.0)
    b = _observe(_shots(), b, now=2.0)
    assert [float(t) for t in b.heard_time[0, :2]] == [2.0, 1.0]
    quiet = _shots()._replace(live=jnp.array([False, False]))
    b = _observe(quiet, b, now=2.0 + fp.RECENT_SECONDS + 0.5)
    assert np.isnan(np.asarray(b.heard_time[0])).all()
    assert (np.asarray(b.seen_fire_kind[0]) == -1).all()


def test_the_buffers_keep_a_fixed_number_of_events() -> None:
    b = fp.empty_buffers(3)
    for i in range(fp.SLOTS + 3):
        b = _observe(_shots(), b, now=1.0 + 0.1 * i)
    assert b.heard_time.shape == (3, fp.SLOTS)
    assert float(b.heard_time[0, 0]) == pytest.approx(1.0 + 0.1 * (fp.SLOTS + 2))


def plain_obs() -> TeamObservations:
    return TeamObservations(
        time=0.0, players=0, active=True, alive=0, positions=0, nav_area=0, enemies=0, squared_distance=0,
        objective_index=0, counterattack=False,
    )  # fmt: skip


def test_the_fields_fit_the_team_observation_and_default_to_none() -> None:
    b = _observe(_shots())
    fields = fp.observation_fields(b)
    obs = TeamObservations(
        time=0.0, players=0, active=True, alive=0, positions=0, nav_area=0, enemies=0, squared_distance=0,
        objective_index=0, counterattack=False, **fields,
    )  # fmt: skip
    assert obs.heard_time is b.heard_time
    # None fields are not pytree leaves: level-0 inputs and the frozen weights that read them are unchanged.
    assert len(jax.tree_util.tree_leaves(obs)) - len(jax.tree_util.tree_leaves(plain_obs())) == len(fields)
    assert plain_obs().heard_time is None


def test_the_same_inputs_give_the_same_bytes() -> None:
    a, b = _observe(_shots(), seed=7), _observe(_shots(), seed=7)
    assert all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(a, b, strict=True))
