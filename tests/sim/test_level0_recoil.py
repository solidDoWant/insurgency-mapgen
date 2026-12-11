"""Recoil and weapon spread of the level-0 gun: the rules of the design's reading of the game libraries."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0recoil as lr
from mapgen.sim.guns import Gun
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step

KEY = jax.random.key(0)
F = jnp.float32


def _table(**over: Any) -> lr.RecoilTable:
    """Fixed numbers, so each draw is exact: vertical kick 2, aim punch share 0.5, no lateral kick."""
    values: dict[str, Any] = {
        "vertical": jnp.asarray([2.0, 2.0], F),
        "lateral": jnp.asarray([0.0, 0.0], F),
        "aim_punch": jnp.asarray([0.5, 0.5], F),
        "additive_factor": F(0.85),
        "additive_max": F(0.0),
        "rest_rate": F(5.0),
        "rest_add": F(2.5),
        "rest_max_shots": F(5.0),
        "rest_delay": F(0.12),
        "reset_time": F(0.5),
        "spread": F(0.0),
    }
    values.update({k: (jnp.asarray(v, F) if isinstance(v, list) else F(v)) for k, v in over.items()})
    return lr.RecoilTable(**values)


def _state(pitch: float = 0.0, shots: int = 0, since: float = 0.0) -> lr.RecoilState:
    return lr.RecoilState(F(pitch), jnp.int32(shots), F(since))


def test_the_aim_punch_builds_up_over_a_burst_by_the_additive_factor() -> None:
    table, st = _table(), _state()
    pitches = []
    for _ in range(3):
        st, _ = lr.after_shots(table, st, jnp.int32(1), KEY, 0.1)
        pitches.append(float(st.pitch))
    # Each round adds the aim punch share of the vertical kick (1.0) to 0.85 of what is there.
    assert pitches == pytest.approx([1.0, 1.85, 2.5725])
    assert int(st.shots) == 3


def test_the_rest_of_the_kick_turns_the_view_and_a_replaced_kick_turns_it_less() -> None:
    table = _table(lateral=[1.0, 1.0])
    _, one = lr.after_shots(table, _state(), jnp.int32(1), KEY, 0.1)
    # The view gets (1 - 0.5) of the kick: 1.0 up and 0.5 sideways, 1.8496 times.
    assert np.asarray(one).tolist() == pytest.approx([-0.5 * lr.KICK_FULL, 1.0 * lr.KICK_FULL])
    _, two = lr.after_shots(table, _state(), jnp.int32(2), KEY, 0.1)
    assert float(two[1]) == pytest.approx(1.0 * (lr.KICK_REPLACED + lr.KICK_FULL))


def test_the_aim_punch_waits_for_the_delay_then_decays_faster_with_the_shot_count() -> None:
    table = _table()
    held, _ = lr.after_shots(table, _state(6.0, 5, 0.0), jnp.int32(0), KEY, 0.1)
    assert float(held.pitch) == 6.0  # 0.1 s since the last round is under the 0.12 s delay
    later, _ = lr.after_shots(table, held, jnp.int32(0), KEY, 0.1)
    # n = 5: rate 5 + 2.5 * 5 = 17.5 degrees a second, times max(1, (0.2 - 0.12) * 5) = 1, over 0.1 s
    assert float(later.pitch) == pytest.approx(6.0 - 1.75)
    ends, _ = lr.after_shots(table, _state(1.0, 5, 5.0), jnp.int32(0), KEY, 0.1)
    assert float(ends.pitch) == 0.0
    assert int(ends.shots) == 0  # long past the delay and the reset time


def test_the_shot_count_resets_only_after_the_delay_and_the_reset_time() -> None:
    table = _table()
    kept, _ = lr.after_shots(table, _state(0.0, 3, 0.5), jnp.int32(0), KEY, 0.1)  # 0.6 s: under 0.12 + 0.5
    assert int(kept.shots) == 3
    reset_now, _ = lr.after_shots(table, _state(0.0, 3, 0.53), jnp.int32(0), KEY, 0.1)  # 0.63 s
    assert int(reset_now.shots) == 0


def test_a_limit_on_the_carried_punch_holds_it_back() -> None:
    table = _table(additive_max=1.2)
    st = _state(5.0)
    st, _ = lr.after_shots(table, st, jnp.int32(1), KEY, 0.1)
    assert float(st.pitch) == pytest.approx(1.2 + 1.0)


def test_a_bullet_leaves_off_the_view_by_the_aim_punch_and_at_most_the_spread() -> None:
    table = _table(spread=0.22)
    seen = []
    for k in range(200):
        off = lr.bullets_off(table, _state(3.0), jax.random.key(k), False, 0.0)
        seen.append(np.asarray(off) - np.asarray([0.0, 3.0]))
    spread = np.asarray(seen)
    assert np.hypot(spread[:, 0], spread[:, 1]).max() <= 0.22 + 1e-6
    assert np.hypot(spread[:, 0], spread[:, 1]).max() > 0.15
    none = lr.bullets_off(_table(spread=0.0), _state(3.0), KEY, False, 0.0)
    assert np.asarray(none).tolist() == [0.0, 3.0]


def test_the_table_of_a_weapon_holds_its_theater_values() -> None:
    table = lr.table_of("weapon_m4a1")
    assert np.asarray(table.vertical).tolist() == pytest.approx([2.55, 2.85])
    assert np.asarray(table.lateral).tolist() == pytest.approx([-0.8, 1.05])
    assert float(table.spread) == pytest.approx(0.22)
    with pytest.raises(ValueError, match="no recoil values"):
        lr.table_of("weapon_nothing")


CONFIG = Level0Config(
    batch=8,
    episode_seconds=6.0,
    guns="aim",
    gun=Gun(cycle=0.1, magazine=5, spares=0, chamber=False, tactical=1.0, empty=1.0),
    map_seeds=1,
    knob_ranges={
        "reaction_time": (0.0, 0.0),
        "aim_spread": (0.0, 0.0),
        "tracking_lag": (0.0, 0.0),
        "decision_noise": (0.0, 0.0),
    },
)


def _hits(table: lr.RecoilTable | None) -> tuple[int, Any]:
    state, obs = reset(jax.random.key(3), CONFIG)
    if table is not None:
        state = state._replace(recoil_table=table)
    total, pitches = 0, []
    for k in range(60):
        result = step(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = result.state, result.observation
        total += int(np.asarray(result.info.hit).sum())
        pitches.append(np.asarray(state.recoil.pitch))
    return total, np.stack(pitches)


def test_recoil_turns_the_bullets_off_the_target() -> None:
    plain, _ = _hits(_table(vertical=[0.0, 0.0], spread=0.0))
    kicked, pitches = _hits(_table(vertical=[30.0, 30.0], aim_punch=[1.0, 1.0]))
    assert plain > 20
    assert kicked < plain // 2
    assert np.abs(pitches).max() > 0


def test_a_run_with_recoil_twice_gives_the_same_bytes() -> None:
    assert _hits(None)[1].tobytes() == _hits(None)[1].tobytes()
    assert _hits(None)[0] == _hits(None)[0]


def test_a_stage_with_no_gun_has_no_recoil() -> None:
    state, _ = reset(jax.random.key(0), Level0Config(batch=2, episode_seconds=1.0))
    assert state.recoil is None
    assert state.motors.punch is None


def test_a_replaced_kick_turns_the_view_by_the_ticks_of_the_fire_cycle() -> None:
    # Operator's client check, view rise per burst against the full turn: m4a1 1.73, M249 1.43, AKM 1.81.
    assert lr.replaced_turn(6 / 64) == pytest.approx(1.7285, abs=1e-3)
    assert lr.replaced_turn(0.0811) == pytest.approx(1.7285, abs=1e-3)  # m4a1: 5.19 ticks, so 6
    assert lr.replaced_turn(0.0774) == pytest.approx(1.43, rel=0.03)  # M249: 4.95 ticks, so 5
    assert lr.replaced_turn(0.1) == pytest.approx(1.81, rel=0.03)  # AKM: 6.4 ticks, so 7
    assert lr.replaced_turn(0.2) == pytest.approx(lr.KICK_FULL, abs=1e-3)
    assert lr.replaced_turn(6 / 64) < lr.replaced_turn(7 / 64) == pytest.approx(lr.KICK_FULL, abs=1e-3)


def test_the_table_of_a_weapon_takes_the_replaced_turn_from_its_cycle() -> None:
    assert float(lr.table_of("weapon_m249").replaced) == pytest.approx(lr.replaced_turn(0.0774), abs=1e-3)
    two = _table(replaced=1.0, lateral=[1.0, 1.0])
    _, kick = lr.after_shots(two, _state(), jnp.int32(2), KEY, 0.1)
    assert float(kick[1]) == pytest.approx(1.0 + lr.KICK_FULL)
