from __future__ import annotations

from collections.abc import Iterator

import pytest

from mapgen.sim.examcache import clear_shared_scores


@pytest.fixture(autouse=True)
def forget_shared_scripted_scores() -> Iterator[None]:
    """Each test plays its own scripted references: tests on one worker never reuse another test's scores."""
    clear_shared_scores()
    yield
    clear_shared_scores()


@pytest.fixture(autouse=True)
def small_stage_cloning(monkeypatch: pytest.MonkeyPatch) -> None:
    """The aim, positional and grenade stages clone before their PPO; a test runs a few small steps of it."""
    from mapgen.sim import aimstage, curriculum_run, grenadestage, positionalstage  # noqa: PLC0415
    from mapgen.sim.trainer import Cloning  # noqa: PLC0415

    small = Cloning(steps=2, episodes=4, batch=16)
    for module in (aimstage, curriculum_run, grenadestage, positionalstage):
        monkeypatch.setattr(module, "STAGE_CLONING", small)
