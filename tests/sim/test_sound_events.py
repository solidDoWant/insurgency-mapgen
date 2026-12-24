"""The sounds of a change of state: lying down, getting up, the sights, a lean, a slide."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import soundevents, stepperception, weightmotion
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import RAISE_SECONDS, SLIDE_SECONDS, SLIDE_THEATER_SECONDS, motor_state
from mapgen.sim.level0hook import gun_down
from mapgen.sim.level1env import Level1Env
from mapgen.sim.movement import RUN_SPEED
from tests.sim.test_level1env import _config, _region_map, _tables


def test_each_change_of_state_is_heard_as_far_as_its_sound_script_says() -> None:
    # A `given` sound has the loudness of the item in hand (`test_gun_sounds`).
    events = [e for e in soundevents.EVENTS if e.change != "given"]
    ranges = {e.name: float(stepperception.step_range(soundevents.share(e))) for e in events}
    assert ranges["prone_down"] == pytest.approx(273.0, abs=3.0)
    assert ranges["sights_up"] == pytest.approx(188.0, abs=3.0)
    env = Level1Env(_region_map(), _config(1, footsteps=True), 3, explosive_tables=_tables())
    policies, team = env._policy_hook, int(env.batch.team[0])
    count = env.batch.team.shape[0]
    mine = {k: jnp.asarray(v)[0] for k, v in env.batch.hook_state[0].items()}
    # The row's state before and after the tick.
    changes = {"rise": (0.0, 1.0), "fall": (1.0, 0.0), "new": (-1.0, 2.0), "flag": (0.0, 1.0)}
    for event in events:
        before, after = changes[event.change]
        for away, heard in ((ranges[event.name] * 0.95, True), (ranges[event.name] * 1.05, False)):
            places = np.zeros((count, 3), np.float32)
            places[:, 0] = 5000.0 + 1000.0 * np.arange(count)
            places[0], places[-1] = 0.0, (away, 0.0, 0.0)
            core = {k: jnp.asarray(v)[0] for k, v in env.batch.state.items()}
            core |= {name: jnp.full(count, value, jnp.float32) for name, value in soundevents.STATES.items()}
            core[event.state] = core[event.state].at[-1].set(after)
            core |= {"positions": jnp.asarray(places), "prone": core["prone"] > 0.0}
            own = dict(mine)
            own |= {f"steps.was.{name}": jnp.full(count, value) for name, value in soundevents.STATES.items()}
            own[f"steps.was.{event.state}"] = own[f"steps.was.{event.state}"].at[-1].set(before)
            own |= {"perceived.view_from": jnp.asarray(places), "steps.walked": jnp.ones(count, bool)}
            out = policies._hear_steps(
                core, own, walled=jnp.zeros((count, count), bool), hearing=None, key=jax.random.PRNGKey(0), now=3.0
            )
            assert bool(np.isfinite(np.asarray(out[f"steps.time.{team}"])[0, -1])) is heard, event.name
            if heard:
                assert int(out[f"steps.sound.{team}"][0, -1]) == event.number, event.name


def test_a_player_that_was_not_alive_a_tick_before_makes_no_sound_by_its_new_state() -> None:
    before = {name: jnp.full(2, value) for name, value in soundevents.STATES.items()}
    before["prone"] = jnp.ones(2)
    loudest, sound, after = soundevents.made({"prone": jnp.zeros(2, bool)}, before, jnp.asarray([True, False]))
    assert loudest[0] > 0.0
    assert loudest[1] == 0.0
    assert stepperception.SOUND_CLASSES[int(sound[0])] == "body"
    assert not np.asarray(after["prone"]).any()


def test_a_listener_is_told_which_kind_of_sound_it_heard() -> None:
    """Three players make a sound: one a step, one a sound of its gun, one is not heard."""
    gun = stepperception.SOUND_CLASSES.index("gun")
    heard = stepperception.hear_steps(
        stepperception.empty_buffers(1, 4),
        made=jnp.asarray([False, True, True, False]),
        volume=jnp.asarray([0.0, 1.0, 0.1, 0.0]),
        sound=jnp.asarray([0, stepperception.STEP_CLASS, gun, gun]),
        climbing=jnp.zeros(4, bool),
        now=7.0,
        players=jnp.asarray([0]),
        positions=jnp.asarray([[0.0, 0.0, 0.0], [90.0, 0.0, 0.0], [0.0, 50.0, 0.0], [0.0, 60.0, 0.0]]),
        alive=jnp.asarray([True]),
        walled=jnp.zeros((1, 4), bool),
        key=jax.random.PRNGKey(0),
    )
    rows = stepperception.rows(heard, now=7.5, mates=np.zeros((1, 4), bool))
    told = np.asarray(rows.sound)[0][np.asarray(rows.known)[0]]
    assert sorted(told.argmax(-1).tolist()) == [stepperception.STEP_CLASS, gun]
    assert (told.sum(-1) == 1).all()
    assert not np.asarray(rows.sound)[0][~np.asarray(rows.known)[0]].any()


def test_every_sound_of_the_table_has_a_class_that_the_inputs_know() -> None:
    assert {e.sound for e in soundevents.EVENTS} <= set(stepperception.SOUND_CLASSES)


def test_a_gun_goes_down_at_a_wall_and_in_a_sprint_and_is_silent_on_its_way_up() -> None:
    now = jnp.float32(5.0)
    down = jnp.float32(5.0 + TICK + RAISE_SECONDS)
    bot = motor_state((0.0, 0.0, 0.0))
    bot = bot._replace(weapon_ready_at=down, wall_blocked=jnp.asarray(False))
    runs = bot._replace(sprint_time=jnp.float32(1.0))
    states = {
        "crawls": (bot, (False, False)),
        "at a wall": (bot._replace(wall_blocked=jnp.asarray(True)), (True, False)),
        "sprints": (runs, (False, True)),
        "sprints before a wall": (runs._replace(wall_blocked=jnp.asarray(True)), (True, False)),
        "raises it": (runs._replace(weapon_ready_at=down - 0.1), (False, False)),
    }
    for name, (moved, wanted) in states.items():
        assert tuple(bool(x) for x in gun_down(moved, now)) == wanted, name


def test_the_gun_of_each_bot_of_many_is_down_as_long_as_the_slide_of_its_weight_goes_on() -> None:
    bots, now = 4, jnp.float32(5.0)
    one = motor_state((0.0, 0.0, 0.0))
    one = one._replace(weapon_ready_at=jnp.float32(5.0 + TICK + RAISE_SECONDS), wall_blocked=jnp.asarray(False))
    many = jax.tree.map(lambda x: jnp.broadcast_to(x, (bots, *jnp.shape(x))), one)
    # A row of curves for each bot; the fifth is the seconds of its slide, shorter or longer than the time gone.
    motion = jnp.zeros((bots, 5)).at[:, 4].set(SLIDE_THEATER_SECONDS + jnp.asarray([-0.5, 0.5, -0.5, 0.5]))
    many = many._replace(
        walk=weightmotion.at_rest(RUN_SPEED, bots),
        motion=motion,
        slide_since=jnp.full(bots, now - SLIDE_SECONDS, jnp.float32),
    )
    assert gun_down(many, now)[1].tolist() == [False, True, False, True]


def test_a_hit_is_heard_also_when_it_kills_and_a_shot_in_the_head_much_farther() -> None:
    ranges = {e.name: float(stepperception.step_range(soundevents.share(e))) for e in soundevents.EVENTS}
    assert ranges["pain_head"] == pytest.approx(1299.0, rel=0.01)
    assert ranges["pain_bullet"] < ranges["pain_blow"] < ranges["pain_head"]
    before = {name: jnp.full(2, value) for name, value in soundevents.STATES.items()}
    core = {"pain_bullet": jnp.asarray([True, True])}
    # The second one died of it: it made the sound, and no other of a living player.
    core["prone"] = jnp.ones(2, bool)
    alive, was_alive = jnp.asarray([True, False]), jnp.ones(2, bool)
    loudest, sound, _ = soundevents.made(core, before, alive, dying=was_alive)
    pain = stepperception.SOUND_CLASSES.index("pain")
    assert int(sound[1]) == pain
    event = next(e for e in soundevents.EVENTS if e.name == "pain_bullet")
    assert float(loudest[1]) == pytest.approx(soundevents.share(event))
