"""A suspect run (rounds flagged by the sanity rule above the threshold) gives no verdict."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest

from mapgen.sim import calibrate as calibration
from mapgen.sim import evolve, exploit, jaxplay
from mapgen.sim.sanity import JaxSanity, SanitySettings
from mapgen.sim.screen import SimScreen, load_sim_map, play_metrics, thresholds_document
from tests.sim.support import OPEN_AIR
from tests.sim.test_calibrate import NAMES, build, quick, quick_fit
from tests.sim.test_exploit import SMALL, _archive
from tests.sim.test_scripted import two_route_map

pytestmark = pytest.mark.usefixtures("free_compiled_loops_each_test")

BSP = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint" / "fixture_checkpoint.bsp"
VECTOR = [1.0, 1.0, 0.3, 0.5, 0.5, 0.3, 1.0, 1000.0, 30.0, 0.3]
# A stall of a quarter second is hit in every round, so every round is flagged.
STRICT = SanitySettings(stall_seconds=0.25)


# Thresholds no round can reach, for the clean-run tests on toy maps whose rounds do trip the defaults.
LENIENT = SanitySettings(stall_seconds=1e6, idle_seconds=1e6, camp_seconds=1e6)


@pytest.fixture
def lenient(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jaxplay, "JaxSanity", lambda settings: JaxSanity(LENIENT))


@pytest.fixture
def strict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jaxplay, "JaxSanity", lambda settings: JaxSanity(STRICT))


@cache
def _fit() -> dict[str, Any]:
    """One fit for the calibration tests: they check how the report treats flagged rounds, not the fit."""
    with TemporaryDirectory() as root:
        return quick_fit(build(Path(root)))


@cache
def _own_metrics() -> dict[str, Any]:
    """The fixture map's metrics, played once for the tests that build thresholds from them."""
    return play_metrics(load_sim_map(BSP), VECTOR, rounds=2, processes=1)


def _exploit(settings: exploit.ExploitSettings = SMALL) -> dict[str, Any]:
    return exploit.search(evolve.EvolveMap("two", two_route_map(), OPEN_AIR), _archive(), settings)


def test_the_exploit_search_reports_no_finding_from_a_suspect_run_and_lists_the_round_ids() -> None:
    document = _exploit(replace(SMALL, sanity=STRICT))
    assert document["suspect"] is True
    assert document["findings"] == {}
    assert document["sanity"]["stall"]["round_ids"] == list(range(len(document["sanity"]["stall"]["round_ids"])))
    assert document["sanity"]["stall"]["round_ids"]


def test_a_clean_exploit_run_keeps_its_findings_and_only_adds_fields() -> None:
    document = _exploit()
    assert document["suspect"] is False
    assert sorted(document["findings"]) == sorted(exploit.FINDINGS)
    assert document["sanity"]["suspect"] is False


def test_the_screen_neither_passes_nor_fails_a_suspect_run(strict: None) -> None:
    own = _own_metrics()
    # Ranges that no value can meet: a clean run would fail on them.
    thresholds = thresholds_document({"x": {**own, "first_objective_share": 2.0}}, VECTOR, rounds=2, seed=1)
    verdict = SimScreen(thresholds, processes=1).verdict(BSP)
    assert verdict["suspect"] is True
    assert verdict["passed"] is None
    assert verdict["violations"] == []
    assert verdict["sanity"]["stall"]["round_ids"] == [0, 1]


def test_the_screen_still_judges_a_clean_run() -> None:
    own = _own_metrics()
    thresholds = thresholds_document({"x": {**own, "first_objective_share": 2.0}}, VECTOR, rounds=2, seed=1)
    verdict = SimScreen(thresholds, processes=1).verdict(BSP)
    assert verdict["suspect"] is False
    assert verdict["passed"] is False
    assert [v["metric"] for v in verdict["violations"]] == ["first_objective_share"]


def test_a_suspect_calibration_keeps_its_flags_and_still_gives_tau(
    tmp_path: Path, strict: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibration, "tau", lambda a, b: 1.0)  # these toy maps would give none
    report = quick(build(tmp_path), fit_from=_fit())
    assert report["suspect"] is True
    assert sorted(report["suspect_maps"]) == sorted(NAMES)
    assert all(ids for flags in report["suspect_maps"].values() for ids in flags.values())
    for metric in report["rank_agreement"].values():
        assert metric["simulator_vs_engine"] == 1.0


def test_a_clean_calibration_is_not_suspect_and_keeps_its_tau(
    tmp_path: Path, lenient: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(calibration, "tau", lambda a, b: 1.0)
    report = quick(build(tmp_path), fit_from=_fit())
    assert report["suspect"] is False
    assert report["suspect_maps"] == {}
    assert report["rank_agreement"]["objectives_per_round"]["simulator_vs_engine"] == 1.0
