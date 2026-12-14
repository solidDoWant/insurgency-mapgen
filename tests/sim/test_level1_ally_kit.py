"""Level 1's ally kit columns read the `kit` report events after the share delay of the team channel."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from mapgen.sim.kitreport import ALLIES, KIT_REPORT_WIDTH, KitReports
from mapgen.sim.level1env import Level1Env
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.policy import DECISION_STEP
from tests.sim.test_level1env import _env, _goto, no_action_batch

SMOKE = 1
STEPS_BEFORE_DELIVERY = 4  # 0.4 s of play, less than the share delay
STEPS_AFTER_DELIVERY = 6  # 0.6 s of play, more than the share delay


def _set_smokes(env: Level1Env, count: int) -> None:
    own = env._grenade_hook()[1]
    held = np.array(own["count"])
    held[:, :, SMOKE] = count
    own["count"] = jnp.asarray(held)


def _env_with_smokes(count: int, **kw: Any) -> Level1Env:
    env = _env(1, contract=True, live_grenades=True, **kw)
    _set_smokes(env, count)
    return env


def _play(env: Level1Env, steps: int) -> None:
    for _ in range(steps):
        env.step(no_action_batch(env))


def test_a_teammates_kit_is_unknown_with_age_zero_until_the_share_delay_has_passed() -> None:
    assert STEPS_BEFORE_DELIVERY * DECISION_STEP < SHARE_DELAY < STEPS_AFTER_DELIVERY * DECISION_STEP
    env = _env_with_smokes(2)
    for steps in (0, STEPS_BEFORE_DELIVERY):
        _play(env, steps)
        obs = env.observation()
        assert not np.asarray(obs.ally_known).any()
        assert not np.asarray(obs.ally_report_age).any()
        assert not np.asarray(obs.ally_kit).any()


def test_a_teammates_reported_kit_arrives_after_the_share_delay_with_its_age() -> None:
    env = _env_with_smokes(2)
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    obs = env.observation()
    known = np.asarray(obs.ally_known)
    # Each learner knows the other one, not itself.
    np.testing.assert_array_equal(known, np.broadcast_to(~np.eye(2, dtype=bool), known.shape).astype(np.float32))
    kit = np.asarray(obs.ally_kit)
    assert (kit[:, 0, 1, SMOKE] == 2).all()
    assert (kit[:, 1, 0, SMOKE] == 2).all()
    assert not kit[:, 0, 0].any()
    np.testing.assert_allclose(np.asarray(obs.ally_report_age)[:, 0, 1], env.time - DECISION_STEP, atol=1e-4)
    # The raised count of the first step is a pickup, so the newest report is from that step.
    assert (np.asarray(obs.ally_report_age)[:, 0, 0] == 0).all()


def test_the_ally_rows_show_the_last_report_not_the_true_kit() -> None:
    env = _env_with_smokes(2)
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    _set_smokes(env, 0)
    _play(env, 2)
    assert (np.asarray(env.observation().ally_kit)[:, 0, 1, SMOKE] == 2).all()


def test_a_lost_report_leaves_the_row_unknown_and_the_level_2_draw_decides_which() -> None:
    drop = 0.5
    env = _env(1, contract=True, live_grenades=True, report_drop=drop)
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    # The same seed and side with the same chance make the draw that a level-2 environment makes for its spawn event.
    rounds = env.config.rounds
    twin = KitReports(3, 0, rounds, 2)
    stats, none = np.zeros((rounds, 2, KIT_REPORT_WIDTH), np.float32), np.zeros((rounds, 2), bool)
    twin.send(0.0, stats, none, none, drop)
    got = np.asarray(env.observation().ally_known)[:, 0, 1] > 0
    np.testing.assert_array_equal(got, twin.queue[0][1][:, 1])


def test_every_report_lost_leaves_every_ally_row_unknown() -> None:
    env = _env(1, contract=True, live_grenades=True, report_drop=1.0)
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    assert not np.asarray(env.observation().ally_known).any()


def test_the_report_reader_state_is_part_of_the_env_reports() -> None:
    env = _env_with_smokes(1)
    _play(env, STEPS_BEFORE_DELIVERY + STEPS_AFTER_DELIVERY)
    assert set(env._kit_reports[2].views) == {ALLIES}


def test_without_the_switch_there_is_no_kit_state_and_the_columns_do_not_exist() -> None:
    env = _env(1)
    _play(env, STEPS_AFTER_DELIVERY)
    assert env._kit_reports == {}
    assert env.observation().ally_kit is None


def test_a_walking_run_gives_the_same_bytes_twice() -> None:
    def run() -> bytes:
        env = _env_with_smokes(1)
        target = max(a.id for a in env.sim_map.areas)
        env.play(lambda obs: _goto(env, target), seconds=1.0)
        obs = env.observation()
        return b"".join(np.asarray(x).tobytes() for x in (obs.ally_known, obs.ally_report_age, obs.ally_kit))

    assert run() == run()
