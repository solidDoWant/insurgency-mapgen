"""Every level-0 stage starts at the full PPO learning rate and decays over its own iterations."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import aimstage, curriculum, grenadestage, positionalstage, shootstage
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

# The three biggest files of their stage (2 to 3.5 GiB each) share one group, so no two run on the workers at once.
pytestmark = pytest.mark.xdist_group("heavy-sim-files")

RATE = 4e-4
FINAL = 0.25
DECAY = 3


def _train_config(**settings: Any) -> TrainConfig:
    base: dict[str, Any] = {
        "hidden": 8,
        "rollout_episodes": 8,
        "exam_episodes": 8,
        "episode_seconds": 1.0,
        "ppo_iterations": 2,
        "ppo_epochs": 1,
        "ppo_learning_rate": RATE,
        "ppo_lr_final_fraction": FINAL,
        "ppo_lr_decay_iterations": DECAY,
    }
    return TrainConfig(**{**base, **settings})


def _rates(env: Any, steps: int) -> list[float]:
    state = env.start(None)
    rates = []
    for step in range(steps):
        state = env.step(state, step)
        rates.append(float(env.logged["learning_rate"]))
    return rates


def _expected(count: int, decay: int = DECAY) -> list[float]:
    return [RATE * (1 - (1 - FINAL) * min(i, decay) / decay) for i in range(count)]


@pytest.mark.parametrize(
    ("module", "name", "prefix"),
    [
        (aimstage, "AimEnvironment", "aim"),
        (shootstage, "MoveAndShootEnvironment", "shoot"),
        (positionalstage, "PositionalEnvironment", "positional"),
    ],
)
def test_a_ppo_stage_starts_at_the_full_rate_and_reaches_the_final_fraction_after_its_decay(
    module: Any, name: str, prefix: str
) -> None:
    rates = _rates(getattr(module, name)(_train_config()), DECAY + 2)
    assert rates == pytest.approx(_expected(DECAY + 2), abs=1e-7)


def test_a_stage_decay_length_overrides_the_shared_one() -> None:
    config = _train_config(aim_lr_decay_iterations=1)
    assert _rates(aimstage.AimEnvironment(config), 3) == pytest.approx(_expected(3, decay=1), abs=1e-7)


def _grenade_update_sizes(config: TrainConfig, steps: int) -> list[float]:
    env = grenadestage.GrenadeEnvironment(config)
    env.train_config = replace(_config(FLOOR, WALL), batch=8)
    state = env.start(None)
    sizes = []
    for step in range(steps):
        new = env.step(state, step)
        delta = jax.tree.map(
            lambda a, b: np.abs(np.asarray(a) - np.asarray(b)).max(), new.params["throw"], state.params["throw"]
        )
        sizes.append(float(max(jax.tree.leaves(delta))))
        state = new
    return sizes


def test_the_grenade_stage_updates_shrink_from_the_full_rate_over_its_decay() -> None:
    sizes = _grenade_update_sizes(_train_config(grenade_lr_decay_iterations=2, ppo_lr_final_fraction=0.1), 4)
    # Adam's first steps move each weight by about the rate, so the size follows the schedule.
    assert sizes[0] == pytest.approx(RATE, rel=0.15)
    assert sizes[3] < 0.5 * sizes[0]


def _rule_exam(stage: curriculum.StageDeclaration, rule: curriculum.ExamRule, shortfall: float, band: float) -> Any:
    metric = next(m for m in stage.metrics if m.key == rule.metric)
    sign = 1.0 if metric.better == "higher" else -1.0
    scripted = 0.5
    # A rule with a margin (a time allowed beyond the benchmark's) puts its line that far from the benchmark.
    policy = scripted + sign * (rule.margin - shortfall)
    scores = {"policy": policy, "scripted": scripted, "spread": band}
    return {rule.split: {who: {rule.metric: value} for who, value in scores.items()}}


def _scripted_rules() -> list[Any]:
    return [
        pytest.param(stage, rule, id=f"{stage.name}-{rule.metric}")
        for stage in curriculum.CURRICULUM
        if stage.level == 0
        for rule in stage.rules
        if rule.reference == "scripted"
    ]


@pytest.mark.parametrize(("stage", "rule"), _scripted_rules())
def test_a_scripted_parity_rule_ties_inside_the_exam_spread_and_fails_outside_it(
    stage: curriculum.StageDeclaration, rule: curriculum.ExamRule
) -> None:
    by_key = {m.key: m for m in stage.metrics}
    # A shortfall under the rule's resolution never counts, so the exam's spread here is wider than that.
    band = max(0.0625, 2.0 * rule.resolution_of())
    inside = rule.achieved(by_key, _rule_exam(stage, rule, band, band), None)
    outside = rule.achieved(by_key, _rule_exam(stage, rule, 1.25 * band, band), None)
    assert inside is not None
    assert outside is not None
    assert inside >= 0
    assert outside < 0
