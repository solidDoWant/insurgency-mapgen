"""The quick push run stays short: its plan, by the recorded times, is under its limit."""

import json

import pytest
import yaml  # type: ignore[import-untyped]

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


def test_the_plan_lets_unit_go_first_and_a_late_stage_ask_after_the_others() -> None:
    stages = {"sim": (600, 100.0), "sim-2": (600, 100.0), "unit": (600, 50.0)}
    # `unit` takes the first place that becomes free, before the bigger stage that waits too.
    assert qp.play(stages, budget=1000, late=frozenset({"unit"})) == 250.0
    assert qp.play(stages, budget=1200, late=frozenset({"unit"})) == 150.0
    assert qp.play(stages, budget=1200) == 150.0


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


def test_the_stages_beside_the_simulator_ask_for_memory_after_the_simulator_groups() -> None:
    stages = yaml.safe_load((sg.ROOT / "ci.yaml").read_text())["stages"]
    for name in json.loads((sg.ROOT / qp.STAGE_FILE).read_text()):
        assert stages[name]["run"].startswith("MEMORY_GATE_SETTLE=30 "), name
    for number in range(1, sg.QUICK_GROUPS + 1):
        assert "MEMORY_GATE_SETTLE" not in stages["sim" if number == 1 else f"sim-{number}"]["run"]
