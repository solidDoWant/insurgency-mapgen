"""A player hears the steps of others by their speed, their distance and the walls between, and never whose they are."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import stepperception as steps
from mapgen.sim.constants import TICK
from mapgen.sim.fireperception import WALL_DB, gunshot_gain
from mapgen.sim.level1env import Level1Env
from mapgen.sim.level1learned import flat_input
from mapgen.sim.limits import MAX_CROUCH_SPEED
from mapgen.sim.movement import CROUCH_WALK_SPEED, RUN_SPEED, SPRINT_SPEED, WALK_SPEED
from tests.sim.test_level1env import _config, _goto, _region_map, _tables


def _volume(speed: float, *, up: float = 0.0, climbs: bool = False, **stance: bool) -> Any:
    flags = {"crouched": False, "prone": False, "aims": False, "climbing": climbs, **stance}
    velocity = jnp.asarray([[speed, 0.0, up]])
    return float(steps.step_volume(velocity, **{k: jnp.asarray([v]) for k, v in flags.items()})[0])


def test_the_steps_have_the_volumes_and_pauses_of_the_game() -> None:
    golden = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())
    read = next(r["expected"] for r in golden["static_reads"] if r["name"] == "sound.footsteps")
    quiet, pause = read["quiet_volume"], read["pause_seconds"]
    # On a ladder every speed counts, so it shows where the sound starts.
    climbs = [_volume(0.0, up=read["ladder_speed"] * v, climbs=True) for v in (quiet - 0.01, quiet + 0.01, 1.0)]
    assert climbs == pytest.approx([0.0, quiet + 0.01, 1.0], abs=1e-5)
    assert _volume(RUN_SPEED) == pytest.approx(RUN_SPEED / SPRINT_SPEED)
    assert (pause["low"], pause["run"], pause["sprint"]) == (steps.LOW_PAUSE, steps.RUN_PAUSE, steps.SPRINT_PAUSE)
    ends = [float(steps.step_pause(jnp.float32(v))) for v in (0.0, 1.0)]
    assert ends == pytest.approx([pause["run"], pause["sprint"]], abs=1e-5)
    silent = {
        "walk": _volume(WALK_SPEED),
        "crouched walk": _volume(CROUCH_WALK_SPEED, crouched=True),
        "prone": _volume(RUN_SPEED, prone=True),
        "crouched with the sights up": _volume(MAX_CROUCH_SPEED, crouched=True, aims=True),
        "in the air": _volume(RUN_SPEED, airborne=True),
    }
    assert silent == dict.fromkeys(read["silent"], 0.0)


def test_the_volume_of_a_step_is_the_speed_over_the_sprint_speed() -> None:
    assert _volume(SPRINT_SPEED) == 1.0
    assert _volume(RUN_SPEED) == pytest.approx(RUN_SPEED / SPRINT_SPEED)
    assert _volume(MAX_CROUCH_SPEED, crouched=True) == pytest.approx(MAX_CROUCH_SPEED / SPRINT_SPEED)


def test_walking_lying_standing_and_a_respawn_make_no_step() -> None:
    assert _volume(WALK_SPEED) == 0.0
    assert _volume(CROUCH_WALK_SPEED, crouched=True) == 0.0
    assert _volume(RUN_SPEED, prone=True) == 0.0
    # The raised sights make a crouched walker silent, and no other.
    assert _volume(0.6 * MAX_CROUCH_SPEED, crouched=True) > 0.0
    assert _volume(0.6 * MAX_CROUCH_SPEED, crouched=True, aims=True) == 0.0
    assert _volume(0.6 * RUN_SPEED, aims=True) == pytest.approx(0.6 * RUN_SPEED / SPRINT_SPEED)
    assert _volume(0.0) == 0.0
    assert _volume(5000.0) == 0.0


def test_a_climber_is_as_loud_as_it_is_fast_up_to_120_units_a_second() -> None:
    assert _volume(0.0, up=-60.0, climbs=True) == 0.5
    assert _volume(0.0, up=240.0, climbs=True) == 1.0


def test_the_pause_between_steps_goes_through_the_values_of_the_server() -> None:
    assert float(steps.step_pause(0.0)) == pytest.approx(0.74)
    assert float(steps.step_pause(1.0)) == pytest.approx(0.34)
    # The spline of the game at a half: 0.54 + (0.125 x -0.16) - (0.125 x -0.4).
    assert float(steps.step_pause(0.5)) == pytest.approx(0.57)


def test_a_sprinter_steps_every_034_seconds_and_a_walker_never() -> None:
    volume = jnp.asarray([1.0, 0.0])
    left, made = jnp.zeros(2), np.zeros(2, int)
    for _ in range(round(3.4 / TICK)):
        now, left = steps.steps_made(left, volume, jnp.ones(2, bool))
        made += np.asarray(now)
    assert abs(made[0] - 10) <= 1
    assert made[1] == 0


def test_a_step_is_heard_down_to_the_same_gain_at_every_volume() -> None:
    for share in (1.0, 0.59, 0.375, 0.1):
        reach = float(steps.step_range(share))
        assert share * float(gunshot_gain(steps.STEP_DB, reach)) == pytest.approx(steps.STEP_GAIN, rel=0.01)


WALKER, LISTENER, OTHER = 0, 1, 2


def _hear(distance: float, *, walled: bool = False, hearing: float = 1.0, alive: bool = True, seed: int = 0) -> Any:
    """What the listener and a player beside the walker keep of one sprint step."""
    players = jnp.asarray([LISTENER, WALKER])
    return steps.hear_steps(
        steps.empty_buffers(2, 3),
        made=jnp.asarray([True, False, False]),
        volume=jnp.asarray([1.0, 0.0, 0.0]),
        climbing=jnp.zeros(3, bool),
        now=7.0,
        players=players,
        positions=jnp.asarray([[distance, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 50.0, 0.0]]),
        alive=jnp.asarray([alive, True]),
        walled=jnp.full((2, 3), walled),
        key=jax.random.PRNGKey(seed),
        hearing=jnp.full(2, hearing),
    )


def _heard(distance: float, **kw: Any) -> bool:
    return not np.isnan(np.asarray(_hear(distance, **kw).time)[0, WALKER])


def test_walls_and_deafness_shorten_the_range_and_nobody_hears_itself() -> None:
    open_, wall = float(steps.step_range(1.0)), float(steps.step_range(10 ** (-WALL_DB / 20)))
    deaf = float(steps.step_range(0.25))
    assert deaf < wall < open_
    for reach, kw in ((open_, {}), (wall, {"walled": True}), (deaf, {"hearing": 0.25})):
        assert _heard(reach * 0.99, **kw)
        assert not _heard(reach * 1.01, **kw)
    assert not _heard(100.0, alive=False)
    assert np.isnan(np.asarray(_hear(100.0).time)[1, WALKER])


def test_the_place_of_a_step_has_the_noise_of_heard_fire() -> None:
    near = [_hear(20.0, seed=s) for s in range(200)]
    yaw = np.asarray([b.yaw[0, WALKER] for b in near])
    distance = np.asarray([b.distance[0, WALKER] for b in near])
    assert yaw.std() == pytest.approx(4.0, rel=0.2)
    assert distance.std() == pytest.approx(20.0 * 0.05, rel=0.2)
    assert distance.mean() == pytest.approx(20.0, abs=0.3)


def test_the_rows_hold_the_newest_steps_and_put_enemies_before_teammates() -> None:
    now = 10.0
    #            mate  mate  enemy  enemy  enemy  old enemy
    time = [9.9, 9.8, 9.7, 9.6, 9.5, 4.9]
    away = [10.0, 20.0, 900.0, 800.0, 700.0, 5.0]
    buffers = steps.StepBuffers(*(np.asarray([[x]], np.float32) for x in (time, [1, 2, 3, 4, 5, 6], away, [0] * 6)))
    got = steps.rows(buffers, now=now, mates=np.asarray([[True, True, False, False, False, False]]))
    assert got.known[0, 0].tolist() == [True] * 4
    assert got.bearing[0, 0].tolist() == [1.0, 3.0, 4.0, 5.0]
    np.testing.assert_allclose(got.ago[0, 0], [0.1, 0.3, 0.4, 0.5], atol=1e-5)
    assert got.distance[0, 0].tolist() == [10.0, 900.0, 800.0, 700.0]
    few = steps.rows(steps.StepBuffers(*(x[..., 4:] for x in buffers)), now=now, mates=np.zeros((1, 2), bool))
    assert few.known[0, 0].tolist() == [True, False, False, False]
    assert few.distance[0, 0].tolist() == [700.0, 0.0, 0.0, 0.0]


def test_a_learner_hears_a_bot_that_runs_in_the_batch_and_the_input_grows_only_with_the_switch() -> None:
    env, off = (
        Level1Env(_region_map(), _config(1, footsteps=on), 3, explosive_tables=_tables()) for on in (True, False)
    )
    assert off.observation().step_heard_known is None
    row = 4 + len(steps.SOUND_CLASSES)
    assert flat_input(env.observation()).shape[-1] - flat_input(off.observation()).shape[-1] == 4 * row
    assert not np.asarray(env.observation().step_heard_known).any()
    seen = False
    for _ in range(12):
        env.step(_goto(env, int(env.sim_map.areas[-1].id)))
        obs = env.observation()
        known = np.asarray(obs.step_heard_known)
        assert (np.asarray(obs.step_heard_ago)[known] <= 5.0).all()
        seen = seen or bool(known.any())
    assert seen


def test_a_jump_and_a_landing_sound_and_the_start_of_a_drop_does_not() -> None:
    # Takes off, walks off a ledge, flies on, lands, stands.
    before = jnp.asarray([False, False, True, True, False])
    airborne = jnp.asarray([True, True, True, False, False])
    rises = jnp.asarray([True, False, True, False, False])
    volume = np.asarray(steps.jump_volume(before, airborne, rises))
    np.testing.assert_allclose(volume, [0.07, 0.0, 0.0, 0.08, 0.0], atol=1e-6)
    assert steps.played_range(steps.TAKE_OFF_VOLUME, steps.LADDER_DB) == pytest.approx(135.0, abs=2.0)
    assert steps.played_range(steps.LANDING_VOLUME, steps.LADDER_DB) == pytest.approx(154.0, abs=2.0)


def test_in_the_batch_only_a_player_close_by_hears_a_landing() -> None:
    env = Level1Env(_region_map(), _config(1, footsteps=True), 3, explosive_tables=_tables())
    state = env.batch.hook_state[0]
    team = int(env.batch.team[0])
    count = env.batch.team.shape[0]
    for away, heard in ((120.0, True), (200.0, False)):
        places = np.zeros((count, 3), np.float32)
        places[:, 0] = 5000.0 + 1000.0 * np.arange(count)
        places[0], places[-1] = 0.0, (away, 0.0, 0.0)
        flying = np.arange(count) == count - 1
        core = {k: jnp.asarray(v)[0] for k, v in env.batch.state.items()}
        core |= {"positions": jnp.asarray(places), "airborne": jnp.zeros(count, bool)}
        own = {k: jnp.asarray(v)[0] for k, v in state.items()}
        own |= {"perceived.view_from": jnp.asarray(places), "steps.airborne": jnp.asarray(flying)}
        policies = env._policy_hook
        out = policies._hear_steps(
            core, own, walled=jnp.zeros((count, count), bool), hearing=None, key=jax.random.PRNGKey(0), now=3.0
        )
        assert bool(np.isfinite(np.asarray(out[f"steps.time.{team}"])[0, -1])) is heard


def test_the_team_places_a_heard_walker_once_where_its_nearest_listener_heard_it() -> None:
    nan = jnp.nan
    # Two listeners, four agents: 0 is heard by both, 1 long ago, 2 is a teammate, 3 by nobody.
    heard = steps.StepBuffers(
        time=jnp.asarray([[9.5, 8.0, 9.9, nan], [9.8, nan, nan, nan]]),
        yaw=jnp.asarray([[0.0, 0.0, 0.0, 0.0], [90.0, 0.0, 0.0, 0.0]]),
        distance=jnp.asarray([[500.0, 10.0, 10.0, 0.0], [200.0, 0.0, 0.0, 0.0]]),
        sound=jnp.asarray([[0, 1, 2, 0], [3, 0, 0, 0]], jnp.int8),
    )
    at = jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 8.0]])
    skip = jnp.asarray([False, False, True, False])
    found, sound = steps.heard_places(heard, at, now=10.0, window=1.0, skip=skip)
    places = np.asarray(found)
    assert int(sound[0]) == 3
    assert np.allclose(places[0], [100.0, 200.0, 8.0], atol=1e-3)
    assert np.isnan(places[1:]).all()
