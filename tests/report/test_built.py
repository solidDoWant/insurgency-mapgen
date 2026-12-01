"""The built-map report: targets checked against the corpus range, and findings with spec IDs."""

import json
import shutil
from pathlib import Path

import pytest

from mapgen.analyze.ranges import compute_ranges
from mapgen.cli import main
from mapgen.report.built import (
    Element,
    FoundProblem,
    TargetRow,
    check_targets,
    collect_findings,
    elements_around,
    stuck_clusters,
)
from mapgen.report.html import render_report
from mapgen.spec.model import Target

FIXTURES = Path(__file__).parents[1] / "fixtures"
MAP = "fixture_checkpoint"
BOX = Element("crate", (0.0, 0.0, 0.0), (64.0, 64.0, 64.0))


def doc(name: str, stages: list[dict[str, object]]) -> dict[str, object]:
    return {"schema": {"name": name, "version": 1}, "map": "x", "inputs": [], "results": {"stages": stages}}


def routes(*lengths: float) -> dict[str, object]:
    return doc("routes", [{"stage": i, "attacker": {"length": n}} for i, n in enumerate(lengths)])


RANGES = compute_ranges({"a": [routes(1000, 2000)], "b": [routes(1500)]})


def test_element_is_around_a_point_at_256_units_but_not_at_257() -> None:
    assert elements_around((64.0 + 256.0, 0.0, 0.0), [BOX]) == ("crate",)
    assert elements_around((64.0 + 257.0, 0.0, 0.0), [BOX]) == ()


def test_around_lists_nearest_first_then_by_spec_id() -> None:
    far = Element("a_far", (100.0, 0.0, 0.0), (120.0, 10.0, 10.0))
    twin = Element("b_twin", (-20.0, 0.0, 0.0), (0.0, 10.0, 10.0))
    near = Element("c_near", (-5.0, 0.0, 0.0), (5.0, 10.0, 10.0))
    assert elements_around((0.0, 5.0, 5.0), [far, twin, near]) == ("b_twin", "c_near", "a_far")


def chain(count: int, step: float) -> list[tuple[float, float, float]]:
    return [(i * step, 0.0, 0.0) for i in range(count)]


def test_five_events_linked_at_128_units_make_a_cluster() -> None:
    assert stuck_clusters(chain(5, 128.0)) == [(256.0, 0.0, 0.0)]


def test_four_events_are_not_a_cluster() -> None:
    assert stuck_clusters(chain(4, 10.0)) == []


def test_events_129_units_apart_are_not_linked() -> None:
    assert stuck_clusters(chain(5, 129.0)) == []


def test_clusters_are_sorted_and_independent_of_event_order() -> None:
    events = chain(5, 10.0) + [(x + 5000.0, y, z) for x, y, z in chain(6, 10.0)]
    assert stuck_clusters(events) == stuck_clusters(list(reversed(events)))
    assert len(stuck_clusters(events)) == 2


@pytest.mark.parametrize(
    ("low", "high", "stage", "value", "status"),
    [(1000, 1500, 0, 1000.0, "inside"), (1000, 1500, 0, 1500.0, "inside"), (1001, 1500, 0, 1000.0, "outside")],
)
def test_target_is_checked_against_the_authors_range(
    low: float, high: float, stage: int, value: float, status: str
) -> None:
    rows = check_targets(
        [Target(metric="routes.attacker.length", stage=stage, min=low, max=high)], [routes(value)], RANGES
    )
    assert rows[0].status == status
    assert (rows[0].corpus_min, rows[0].corpus_max) == (1000.0, 2000.0)


def test_target_on_a_stage_the_map_lacks_is_missing() -> None:
    rows = check_targets([Target(metric="routes.attacker.length", stage=3, min=0, max=9)], [routes(1.0)], RANGES)
    assert rows[0].status == "missing"


def test_findings_name_the_elements_around_them() -> None:
    objectives = doc("objectives", [{"stage": 0, "objective": {"position": [0, 0, 0]}}])
    problems = doc("routes", [{"stage": 0, "problems": ["attacker spawn cannot reach the objective on the nav"]}])
    elements = [BOX, Element("far_room", (5000.0, 0.0, 0.0), (5100.0, 10.0, 10.0))]
    stuck = chain(5, 10.0)
    found = collect_findings([objectives, problems], elements, stuck)
    assert [(f.source, f.around) for f in found] == [("analyzer", ("crate",)), ("bot log", ("crate",))]


def test_report_lists_targets_and_findings_and_escapes_them() -> None:
    row = TargetRow("routes.attacker.length", 0, 1000, 1500, 1200.0, 1000.0, 2000.0)
    found = FoundProblem("analyzer", "<b>bad</b>", "0", (1.0, 2.0, 3.0), ("crate", "door_a"))
    page = render_report("m", [routes(1200)], RANGES, {}, {}, targets=[row], findings=[found])
    assert "<td>inside</td>" in page
    assert "<td>1000 to 1500</td>" in page
    assert "<td>crate, door_a</td>" in page
    assert "&lt;b&gt;bad&lt;/b&gt;" in page
    assert "<b>bad</b>" not in page


def test_report_without_built_data_has_no_target_or_finding_sections() -> None:
    page = render_report("m", [routes(1200)], RANGES, {}, {})
    assert "<h2>Targets</h2>" not in page
    assert "<h2>Findings</h2>" not in page


def test_built_report_command_checks_targets_and_places_findings(tmp_path: Path) -> None:
    built = tmp_path / "built"
    shutil.copytree(FIXTURES / MAP, built / MAP)
    ranges = tmp_path / "metrics.json"
    ranges.write_text(json.dumps(RANGES))
    ids = {
        "schema": {"name": "spec-ids", "version": 1},
        "elements": [{"id": "everything", "min": [-99999, -99999, -99999], "max": [99999, 99999, 99999]}],
    }
    (built / MAP / f"{MAP}.ids.json").write_text(json.dumps(ids))
    spec = tmp_path / "spec.yaml"
    spec.write_text(
        "mapspec: 1\nmap: {name: x, sky_height: 512, light: {pitch: -60, yaw: 45, brightness: 200}}\n"
        "targets:\n  - {metric: routes.attacker.length, stage: 0, min: 0, max: 1000000}\n"
    )
    log = tmp_path / "events.json"
    log.write_text(json.dumps({"stuck": [{"position": [i, 0, 0]} for i in range(5)]}))
    out = tmp_path / "out"
    args = ["report", MAP, "--built", str(built), "--spec", str(spec), "--botlog", str(log), "--out", str(out)]
    args += ["--ranges", str(ranges)]
    assert main(args) == 0
    page = (out / MAP / "report.html").read_bytes()
    text = page.decode()
    assert "<h2>Targets</h2>" in text
    assert "<code>routes.attacker.length</code>" in text
    assert '<td class="number">515.06</td><td>0 to 1000000</td><td>1000 to 2000</td><td>inside</td>' in text
    assert "bots got stuck here" in text
    assert "<td>everything</td>" in text
    assert main(args) == 0
    assert (out / MAP / "report.html").read_bytes() == page


def test_built_report_command_rejects_a_bad_ids_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    built = tmp_path / "built"
    shutil.copytree(FIXTURES / MAP, built / MAP)
    ranges = tmp_path / "metrics.json"
    ranges.write_text(json.dumps(RANGES))
    (built / MAP / f"{MAP}.ids.json").write_text("{}")
    assert main(["report", MAP, "--built", str(built), "--ranges", str(ranges), "--out", str(tmp_path / "o")]) == 1
    assert "not a spec-id map" in capsys.readouterr().err
