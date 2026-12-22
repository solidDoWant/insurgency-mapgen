"""The plan critics, on analyzer documents and a corpus-ranges document made in code."""

import pytest

from mapgen.critics.finding import findings_json
from mapgen.critics.plan import plan_findings
from mapgen.generate import corpus_ranges

CORPUS = {
    "metrics": {
        "map": {"sightlines.long_lane_count": {"min": 2.0, "max": 10.0}},
        "stage": {"routes.stages.attacker.length": {"min": 1000.0, "max": 3000.0}},
    }
}


def documents(lanes: float = 5, lengths: tuple[float, ...] = (2000,)) -> list[dict[str, object]]:
    return [
        {"schema": {"name": "sightlines"}, "results": {"long_lane_count": lanes}},
        {
            "schema": {"name": "routes"},
            "results": {
                "stages": [{"stage": str(i + 1), "attacker": {"length": v}} for i, v in enumerate(lengths)],
            },
        },
    ]


def test_values_inside_the_range_give_no_findings() -> None:
    assert plan_findings(documents(), corpus=CORPUS) == []


@pytest.mark.parametrize("lanes", [2, 10])
def test_values_on_the_limit_pass(lanes: float) -> None:
    assert plan_findings(documents(lanes=lanes), corpus=CORPUS) == []


@pytest.mark.parametrize(("lanes", "side"), [(1.9, "below"), (10.1, "above")])
def test_map_metric_outside_the_range_is_a_plan_finding(lanes: float, side: str) -> None:
    (finding,) = plan_findings(documents(lanes=lanes), map_ids=["s1", "s2"], corpus=CORPUS)
    assert finding.severity == "plan"
    assert finding.spec_ids == ("s1", "s2")
    for text in ("sightlines.long_lane_count", "map", str(lanes), side, "2", "10"):
        assert text in finding.message


def test_stage_metric_names_its_stage_and_ids() -> None:
    found = plan_findings(
        documents(lengths=(2000, 3001, 999)), stage_ids={"2": ["st2", "sp2"], "3": ["st3"]}, corpus=CORPUS
    )
    assert [f.spec_ids for f in found] == [("sp2", "st2"), ("st3",)]
    assert "stage 2" in found[0].message
    assert "routes.stages.attacker.length" in found[0].message
    assert "above" in found[0].message
    assert "below" in found[1].message


def test_metrics_without_a_corpus_range_are_ignored() -> None:
    assert plan_findings(documents(), corpus={"metrics": {"map": {}, "stage": {}}}) == []


def test_a_map_metric_is_not_checked_against_the_stage_range() -> None:
    docs = [{"schema": {"name": "routes"}, "results": {"stages": [{"stage": "1", "attacker": {"length": 1}}]}}]
    corpus = {"metrics": {"map": {"routes.stages.attacker.length": {"min": 5, "max": 6}}, "stage": {}}}
    assert plan_findings(docs, corpus=corpus) == []


def test_the_committed_ranges_are_used_by_default() -> None:
    committed = corpus_ranges.committed()["metrics"]
    entry = committed["map"]["sightlines.long_lane_count"]  # ty: ignore[not-subscriptable]
    docs = [{"schema": {"name": "sightlines"}, "results": {"long_lane_count": entry["max"] + 1}}]
    (finding,) = plan_findings(docs)
    assert str(int(entry["max"])) in finding.message


def test_plan_findings_serialize_to_the_same_bytes() -> None:
    first = findings_json(plan_findings(documents(lanes=99, lengths=(1, 9999)), corpus=CORPUS))
    second = findings_json(plan_findings(documents(lanes=99, lengths=(1, 9999)), corpus=CORPUS))
    assert first == second
