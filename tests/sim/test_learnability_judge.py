"""When a skill counts as learnable (`mapgen.sim.learnability.failures`), on made-up measurements."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from mapgen.sim import learnability, level0skills
from mapgen.sim.learnability import KEY_ACTIONS, Probe, failures

EPISODES = 400


def _rate(share: float) -> np.ndarray:
    return (np.arange(EPISODES) < share * EPISODES).astype(float)


GOOD = Probe(
    skill="turn",
    paid=np.array([200, 250, 150]),
    correlation=0.08,
    samples=10_000,
    before=np.stack([_rate(0.01)] * 3),
    after=np.stack([_rate(0.4), _rate(0.5), _rate(0.3)]),
    blind=np.stack([_rate(0.0), _rate(0.02)]),
)


def test_a_clear_rise_from_every_seed_counts_as_learnable() -> None:
    assert failures(GOOD, least_gain=0.1) == []


def test_one_seed_that_stays_where_it_was_fails() -> None:
    stuck = replace(GOOD, after=np.stack([_rate(0.4), _rate(0.01), _rate(0.3)]))
    assert [f[:6] for f in failures(stuck, least_gain=0.1)] == ["seed 1"] * 2


def test_a_score_that_a_blind_network_reaches_too_fails() -> None:
    spun = replace(GOOD, blind=np.stack([_rate(0.02), _rate(0.35)]))
    found = failures(spun, least_gain=0.1)
    assert [f.split(" leads")[0] for f in found] == ["seed 0", "seed 2"]


def test_a_rise_inside_the_noise_or_under_the_asked_gain_fails() -> None:
    # Two episodes more of 400: about 1.4 standard errors.
    noise = replace(GOOD, after=np.stack([_rate(0.015)] * 3))
    assert sum(" gained" in f for f in failures(noise, least_gain=0.0)) == 3
    small = replace(GOOD, after=np.stack([_rate(0.09)] * 3))
    assert failures(small, least_gain=0.0) == []
    assert sum(" gained" in f for f in failures(small, least_gain=0.1)) == 3


def test_an_unpaid_start_and_an_advantage_blind_to_the_key_action_fail() -> None:
    assert len(failures(replace(GOOD, paid=np.array([3, 2, 1])), least_gain=0.1)) == 1
    for correlation in (-0.08, 0.02, float("nan")):
        assert len(failures(replace(GOOD, correlation=correlation), least_gain=0.1)) == 1, correlation


def test_every_skill_has_a_key_action_and_its_own_probe() -> None:
    assert set(KEY_ACTIONS) == set(level0skills.SKILLS) == set(learnability.LEAST_GAINS)


def test_a_bot_that_spins_past_its_target_does_not_follow_it() -> None:
    steps = np.arange(72)
    spinning, holding = np.abs((steps * 25.0 + 180.0) % 360.0 - 180.0), np.where(steps < 36, 90.0, 4.0)
    shares = level0skills.followed(None, np.stack([spinning, holding], axis=1))
    assert float(shares[0]) < 0.05
    assert float(shares[1]) == 0.5
