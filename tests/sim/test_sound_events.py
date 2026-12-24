"""The sounds of a change of state: lying down, getting up, the sights, a lean, a slide."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import soundevents, stepperception
from mapgen.sim.level1env import Level1Env
from tests.sim.test_level1env import _config, _region_map, _tables


def test_each_change_of_state_is_heard_as_far_as_its_sound_script_says() -> None:
    ranges = {e.name: stepperception.played_range(e.volume, e.level_db) for e in soundevents.EVENTS}
    assert ranges["prone_down"] == pytest.approx(273.0, abs=3.0)
    assert ranges["sights_up"] == pytest.approx(188.0, abs=3.0)
    env = Level1Env(_region_map(), _config(1, footsteps=True), 3, explosive_tables=_tables())
    policies, team = env._policy_hook, int(env.batch.team[0])
    count = env.batch.team.shape[0]
    mine = {k: jnp.asarray(v)[0] for k, v in env.batch.hook_state[0].items()}
    # The row's state before and after the tick.
    changes = {"rise": (0.0, 1.0), "fall": (1.0, 0.0), "new": (-1.0, 2.0)}
    for event in soundevents.EVENTS:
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


def test_a_player_that_was_not_alive_a_tick_before_makes_no_sound_by_its_new_state() -> None:
    before = {name: jnp.full(2, value) for name, value in soundevents.STATES.items()}
    before["prone"] = jnp.ones(2)
    loudest, after = soundevents.made({"prone": jnp.zeros(2, bool)}, before, jnp.asarray([True, False]))
    assert loudest[0] > 0.0
    assert loudest[1] == 0.0
    assert not np.asarray(after["prone"]).any()
