"""The scripted level-0 shooter plays each weapon class by that class's rule.

The scripted bot is the reference every weapon exam is measured against, so each class must be played as a player
plays it: a bolt rifle one round for each bolt cycle, a full-automatic gun at its full rate, a pump shotgun one round
(all its pellets) for each pump cycle and a dry one loaded round by round, and a semi-only rifle one round for each
trigger pull. No class waits for the aim punch, which does not turn the shooter's bullets.
"""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim.guns import GUNS, Gun
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step

SECONDS = 20.0
TICK = 0.1
BATCH = 4
NO_ERROR = {
    "reaction_time": (0.0, 0.0),
    "aim_spread": (0.0, 0.0),
    "tracking_lag": (0.0, 0.0),
    "decision_noise": (0.0, 0.0),
}


def _play(weapon: str, *, empty: bool = False, gun: Gun | None = None) -> dict[str, np.ndarray[Any, Any]]:
    """Play the scripted bot with `weapon`; the rounds fired and the rounds in the gun at the start of each step
    (steps x batch). An `empty` gun plays with orders: the bot reloads only on its
    order, which asks for a reload while the gun is dry."""
    config = Level0Config(
        batch=BATCH,
        episode_seconds=SECONDS,
        knob_ranges=NO_ERROR,
        guns="full",
        weapon=weapon,
        gun=gun,
        map_seeds=1,
        target_health=False,
        orders=empty,
    )
    state, obs = reset(jax.random.key(0), config)
    if empty:
        zero = np.zeros_like(np.asarray(state.gun["clip"]))
        state = state._replace(gun={**state.gun, "clip": zero + 0, "estimate": zero + 0})
        obs = obs._replace(ammo_estimate=np.zeros(BATCH, np.float32))
    shots, clip = [], []
    for i in range(int(SECONDS / config.dt)):
        action = scripted_policy(obs, jax.random.key(i))
        clip.append(np.asarray(state.gun["clip"])[:, 0])
        result = step(state, action)
        shots.append(np.asarray(result.info.shots))
        state, obs = result.state, result.observation
    return {"shots": np.stack(shots), "clip": np.stack(clip)}


def _spacings(shots: np.ndarray[Any, Any], dt: float, first: int | None = None) -> list[float]:
    """Seconds between the steps that fired, per episode, for every round that came after another (the first
    `first` of them with `first`)."""
    out: list[float] = []
    for column in shots.T:
        fired = np.flatnonzero(column > 0)
        out.extend(float(x) * dt for x in np.diff(fired)[:first])
    return out


def test_a_bolt_rifle_fires_one_round_each_bolt_cycle() -> None:
    gun = GUNS["weapon_m40a1"]
    assert gun.cycle is not None
    played = _play("weapon_m40a1")
    assert played["shots"].max() == 1
    # The magazine holds 5: the first four gaps are bolt cycles, with no reload between them.
    spacings = _spacings(played["shots"], TICK, first=4)
    assert len(spacings) == 4 * BATCH
    # Never faster than the bolt cycle, and fires again at the first step the bolt is back: not waiting on the kick.
    assert min(spacings) >= gun.cycle - TICK - 1e-6
    assert max(spacings) <= gun.cycle + 0.1 + 1e-6


def test_a_light_machine_gun_fires_on_every_step_that_it_holds_rounds() -> None:
    gun = GUNS["weapon_m249"]
    played = _play("weapon_m249")
    # The gun fires its first round once it is racked.
    after_start = np.arange(played["shots"].shape[0]) >= 50
    wanted = (played["clip"] > 0) & after_start[:, None]
    assert wanted.sum() > 100
    assert (played["shots"][wanted] > 0).all()
    # A cycle shorter than a step puts more than one round in a step, never more than the step holds.
    assert gun.cycle is not None
    assert played["shots"].max() <= np.ceil(TICK / gun.cycle)


def test_a_pump_shotgun_fires_one_round_each_pump_cycle() -> None:
    gun = GUNS["weapon_m590"]
    assert gun.cycle is not None
    played = _play("weapon_m590")
    assert played["shots"].max() == 1
    spacings = _spacings(played["shots"], TICK)
    assert spacings
    assert min(spacings) >= gun.cycle - TICK - 1e-6


def test_a_dry_round_by_round_shotgun_loads_a_round_and_fires_it() -> None:
    gun = GUNS["weapon_m590"]
    assert gun.round_by_round
    assert gun.first_round is not None
    assert gun.chamber_time is not None
    played = _play("weapon_m590", empty=True)
    first = int(np.flatnonzero((played["shots"] > 0).any(axis=1))[0])
    # No round before the first load can finish, and the first round fires soon after it: the bot does not wait for
    # the tube to fill.
    assert first * 0.1 >= gun.first_round
    assert gun.interrupt is not None
    assert first * 0.1 <= gun.first_round + gun.chamber_time + gun.interrupt + 0.3


@pytest.mark.parametrize("weapon", ["weapon_m1a1", "weapon_sks"])
def test_a_semi_only_rifle_fires_one_round_per_pull(weapon: str) -> None:
    played = _play(weapon)
    assert played["shots"].max() == 1
    gun = GUNS[weapon]
    assert gun.cycle is not None
    spacings = _spacings(played["shots"], TICK, first=4)
    assert min(spacings) >= gun.cycle - TICK - 1e-6
    # It lets go of the trigger for one step after each round, so it goes on firing.
    assert max(spacings) <= 2 * TICK + 1e-6


def test_a_burst_only_gun_fires_a_new_burst_after_each_burst() -> None:
    gun = Gun(
        cycle=0.1,
        magazine=30,
        spares=1,
        chamber=False,
        tactical=1.0,
        empty=1.5,
        burst_rounds=3,
        burst_delay=0.5,
        burst_only=True,
    )
    played = _play("weapon_m4a1", gun=gun)
    # Three rounds, then the delay, for all ten bursts of the magazine.
    assert played["shots"].sum(axis=0).tolist() == [30] * BATCH
    assert max(_spacings(played["shots"], TICK)) == pytest.approx(0.5, abs=TICK + 1e-6)
