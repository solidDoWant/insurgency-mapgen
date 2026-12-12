"""The aim, move-and-shoot and positional exams play with the bot collision of the training configuration."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from mapgen.sim import aimexam, positionalexam
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0exam import SETTINGS, exam_config

BUILDERS: dict[str, Callable[[Level0Config], Level0Config]] = {
    "aim": aimexam.aim_config,
    "shoot": lambda config: config,
    "positional": positionalexam.positional_config,
}


@pytest.mark.parametrize("exam", sorted(BUILDERS))
@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("collision", [True, False])
def test_an_exam_environment_has_the_bot_collision_of_training(exam: str, setting: str, collision: bool) -> None:
    training = Level0Config(batch=16, bot_collision=collision)
    assert BUILDERS[exam](exam_config(training, setting, 16)).bot_collision == collision
