"""The lead rule of the aim exam can be met: a controller that extrapolates the lagged target leads it."""

from __future__ import annotations

from mapgen.sim import aimexam
from mapgen.sim.level0env import Level0Config, scripted_policy
from tests.sim.extrapolating import extrapolating_policy

BATCH = 32


def _mixed_lead(look_ahead: float) -> float | None:
    lead: float | None = aimexam._leads(
        extrapolating_policy(look_ahead), Level0Config(batch=BATCH), BATCH, aimexam.EXAM_SEED
    )["mixed"]
    return lead


def test_an_extrapolating_controller_leads_the_moving_target_on_the_micro_map() -> None:
    lead = _mixed_lead(0.1)
    assert lead is not None
    assert lead > 0.0


def test_the_exam_reports_a_lead_for_the_extrapolating_controller_and_none_for_the_scripted_one() -> None:
    report = aimexam.run(
        extrapolating_policy(0.1),
        benchmark=scripted_policy,
        warm_start=scripted_policy,
        training=Level0Config(batch=BATCH),
        batch=BATCH,
    )
    assert report["leads_moving_target"] is True
    scripted = aimexam.run(
        scripted_policy,
        benchmark=scripted_policy,
        warm_start=scripted_policy,
        training=Level0Config(batch=BATCH),
        batch=BATCH,
    )
    assert scripted["leads_moving_target"] is False
