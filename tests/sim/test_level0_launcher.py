"""Level 0 plays a launcher as a gun: one round, the launcher's reload, and a switch time for each draw."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0guns
from mapgen.sim.launchers import load_table
from mapgen.sim.level0env import Level0Config, Level0EnvError, reset, scripted_policy, step

NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}
RPG = "weapon_rpg7"
UNDERBARREL = "weapon_m203_he+underbarrel_m203_he"
STEPS = 120


def _config(launcher: str | None = RPG) -> Level0Config:
    return Level0Config(
        batch=4,
        episode_seconds=STEPS / 10,
        knob_ranges=NO_ERROR,
        guns="full",
        launcher=launcher,
        map_seeds=1,
    )


def _shots(switch_at: set[int] | None = None, launcher: str | None = RPG) -> np.ndarray[Any, Any]:
    """The rounds fired in each step (steps x episodes) with the trigger held, and a switch asked at `switch_at`."""
    state, obs = reset(jax.random.key(3), _config(launcher))
    fired = []
    for k in range(STEPS):
        action = scripted_policy(obs, jax.random.key(k))
        ask = jnp.full_like(action.fire, k in (switch_at or set()))
        result = step(state, action._replace(fire=jnp.ones_like(action.fire), switch=ask))
        fired.append(np.asarray(result.info.shots))
        state, obs = result.state, result.observation
    return np.stack(fired)


def _first(shots: np.ndarray[Any, Any], start: int = 0) -> int:
    return int(np.argmax(shots[start:].sum(axis=1) > 0)) + start


def _entry(row: str, name: str) -> float:
    return float(load_table()[row]["interim"][name]["value"])


def test_the_launcher_gun_takes_its_numbers_from_the_table() -> None:
    gun = level0guns.launcher_gun(UNDERBARREL)
    assert gun.magazine == 1
    assert gun.cycle == _entry(UNDERBARREL, "reload_time")
    assert gun.empty == gun.cycle
    # No clips at spawn and five carried: the round in the gun and four spares.
    assert gun.spares == 4
    assert gun.spread == math.radians(_entry(UNDERBARREL, "spread_angle"))
    assert level0guns.launcher_gun(RPG).spares == 0


def test_an_unknown_launcher_is_refused() -> None:
    with pytest.raises(Level0EnvError, match="unknown launcher"):
        _config("weapon_nothing")
    with pytest.raises(Level0EnvError, match="needs a gun"):
        Level0Config(guns="off", launcher=RPG)


def test_the_first_round_waits_the_switch_time() -> None:
    shots = _shots()
    first = _first(shots)
    switch = _entry(RPG, "switch_time")
    # The step that ends at `switch` seconds can fire: step k ends at (k + 1) / 10 s.
    assert abs((first + 1) / 10 - switch) <= 0.1 + 1e-6
    assert shots[:first].sum() == 0


def test_a_launcher_fires_one_round_then_waits_its_reload() -> None:
    shots = _shots(launcher=UNDERBARREL)
    first = _first(shots)
    again = _first(shots, first + 1)
    reload = _entry(UNDERBARREL, "reload_time")
    assert shots[first].max() == 1
    assert abs((again - first) / 10 - reload) <= 0.1 + 1e-6


def test_the_rpg_has_one_round() -> None:
    assert _shots().sum(axis=0).max() == 1


def test_switching_away_stops_fire_and_switching_back_charges_the_time() -> None:
    plain = _shots(launcher=UNDERBARREL)
    first = _first(plain)
    away_at = first + 1
    back_at = away_at + 40
    shots = _shots({away_at, back_at}, launcher=UNDERBARREL)
    switch = _entry(UNDERBARREL, "switch_time")
    assert _first(shots) == first
    # Away: no round between the two switches.
    assert shots[away_at : back_at + 1].sum() == 0
    after = _first(shots, back_at + 1)
    assert abs((after - back_at) / 10 - switch) <= 0.1 + 1e-6
