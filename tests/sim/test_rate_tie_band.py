"""A rate rule counts one missed episode as a tie even though the exam rounds rates to 4 decimals."""

import pytest

from mapgen.sim.curriculum import LEVEL0_STAGE, ExamRule, StageDeclaration, StageMetric
from mapgen.sim.features import CurriculumStage


def _stage(metric: str, better: str) -> StageDeclaration:
    return StageDeclaration(
        CurriculumStage(name="s", features=LEVEL0_STAGE.features),
        0,
        (StageMetric(metric, metric, better),),  # type: ignore[arg-type]
        (ExamRule(metric, "scripted", 0.0, count_key="episodes"),),
        (),
    )


def _exam(metric: str, policy: float, scripted: float, count: int) -> dict[str, dict[str, dict[str, float]]]:
    return {
        "holdout": {
            "policy": {metric: round(policy, 4), "episodes": float(count)},
            "scripted": {metric: round(scripted, 4)},
            "spread": {},
        }
    }


@pytest.mark.parametrize("count", [50, 53, 55, 56, 60, 77])
@pytest.mark.parametrize(
    ("metric", "better", "ref", "sign"),
    [("reach_rate_flat", "higher", 1.0, -1), ("fall_rate", "lower", 0.0, 1), ("hit_rate", "higher", 1.0, -1)],
)
def test_one_missed_episode_is_a_tie_and_two_fail(count: int, metric: str, better: str, ref: float, sign: int) -> None:
    stage = _stage(metric, better)
    (one,) = stage.rule_results(_exam(metric, ref + sign / count, ref, count), None)
    assert one["tie"] is True
    assert one["ok"] is True
    (two,) = stage.rule_results(_exam(metric, ref + 2 * sign / count, ref, count), None)
    assert two["ok"] is False
