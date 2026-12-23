"""The quick push run stays short: its plan, by the recorded times, is under its limit."""

import pytest

from tests.ci import quick_plan as qp
from tests.ci import sim_groups as sg


def test_the_quick_run_is_planned_under_its_limit() -> None:
    planned = qp.planned_seconds()
    assert planned <= qp.LIMIT_SECONDS, (
        f"a quick run is planned to take {planned / 60:.0f} minutes: take files out of {sg.QUICK_FILE}"
    )


@pytest.mark.parametrize(
    ("stages", "seconds"),
    [
        ({"a": (600, 100.0), "b": (300, 50.0)}, 100.0),  # they fit side by side
        ({"a": (600, 100.0), "b": (600, 50.0)}, 150.0),  # the second one waits
        ({"a": (600, 100.0), "b": (600, 50.0), "c": (400, 60.0)}, 150.0),  # a small one goes in beside the first
        ({"a": (2000, 10.0), "b": (100, 5.0)}, 15.0),  # an empty pod takes one stage of any size
        ({}, 0.0),
    ],
)
def test_the_plan_starts_a_stage_when_its_memory_fits(stages: dict[str, tuple[int, float]], seconds: float) -> None:
    assert qp.play(stages, budget=1000) == seconds


def test_every_gated_stage_of_a_quick_run_is_in_the_plan() -> None:
    assert set(qp.quick_stages()) == {
        "lint",
        "unit",
        "solve",
        "sim",
        *(f"sim-{n}" for n in range(2, sg.QUICK_GROUPS + 1)),
    }


def test_a_stage_plays_its_parity_tests_first() -> None:
    parity = {f for f in sg.quick() if f.startswith(sg.PARITY)}
    assert parity
    for files in sg.shard()[: sg.QUICK_GROUPS]:
        first = [f in parity for f in files]
        assert first == sorted(first, reverse=True)
