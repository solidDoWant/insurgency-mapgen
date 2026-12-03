"""The blocking critics, on build results made in code."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.models import BuildSummary, ObjectiveCheck, ObjectiveStage, RoundResult
from mapgen.build.validate import Finding as ValidationFinding
from mapgen.critics.blocking import BuildEvidence, blocking_findings
from mapgen.critics.finding import MAX_FINDINGS, CriticFinding, findings_document, findings_json, rank
from mapgen.generate.brief import SIZE_LIMITS, Brief, new_brief
from mapgen.spec import parse_spec
from mapgen.spec.lint import load_yaml
from mapgen.spec.model import Finding as LintFinding
from mapgen.spec.model import Spec

FIRST = Path(__file__).resolve().parents[2] / "specs" / "examples" / "first.yaml"
BASELINES = [{"timescale": 4, "stuck_events": 30, "bots": 12, "game_minutes": 45.0}] * 3


def spec_data() -> dict[str, Any]:
    return copy.deepcopy(load_yaml(FIRST.read_text()))


def make_spec(data: dict[str, Any] | None = None) -> Spec:
    spec, _ = parse_spec(data if data is not None else spec_data())
    assert spec is not None
    return spec


def brief_for(stages: int = 3, objectives: list[str] | None = None, size: str = "small") -> Brief:
    objectives = objectives or ["capture", "cache", "capture"]
    base = new_brief(1)
    return base.model_copy(update={"stages": stages, "objectives": objectives, "size": size})


def good_brief() -> Brief:
    return brief_for()


def rounds(kills: int = 5, stuck: int = 0, reached: int | None = 3, count: int = 3) -> list[RoundResult]:
    out = []
    for _ in range(count):
        item = RoundResult(minutes=15, end_reason="time", kills=kills, stuck_events=stuck, bots=12, timescale=4)
        if reached is not None:
            setattr(item, "stages_reached", reached)  # noqa: B010 - the field arrives with the telemetry summary
        out.append(item)
    return out


def summary(**changes: Any) -> BuildSummary:
    fields: dict[str, Any] = {
        "build_id": "b1",
        "map_name": "mg_first_coop",
        "state": "succeeded",
        "rounds": rounds(),
        "timescale": 4,
        **changes,
    }
    return BuildSummary(**fields)


def run(**evidence: Any) -> list[CriticFinding]:
    evidence.setdefault("spec", make_spec())
    evidence.setdefault("baselines", BASELINES)
    return blocking_findings(good_brief(), BuildEvidence(**evidence))


def kinds(found: list[CriticFinding]) -> list[str]:
    return [f.kind for f in found]


def test_a_clean_revision_has_no_findings() -> None:
    assert run(summary=summary()) == []


def test_findings_serialize_to_the_same_bytes() -> None:
    found = run(summary=summary(rounds=rounds(kills=0)))
    assert findings_json(found) == findings_json(list(reversed(found)))
    document = json.loads(findings_json(found))
    assert document["schema_version"] == 1
    assert set(document["findings"][0]) == {"severity", "kind", "message", "spec_ids", "item"}


def test_brief_stage_count_is_blocking_at_item_zero() -> None:
    found = blocking_findings(brief_for(4, ["capture", "cache", "capture", "capture"]), BuildEvidence(spec=make_spec()))
    assert [(f.kind, f.item, f.severity) for f in found] == [("brief_stage_count", 0, "blocking")]


def test_brief_objective_kind_names_the_stage() -> None:
    found = blocking_findings(brief_for(objectives=["capture", "capture", "capture"]), BuildEvidence(spec=make_spec()))
    assert [(f.kind, f.spec_ids) for f in found] == [("brief_objective_kind", ("stage_bunker",))]


@pytest.mark.parametrize("size", ["small", "medium"])
def test_footprint_at_the_limit_passes_and_one_unit_more_fails(size: str) -> None:
    limit = SIZE_LIMITS[size]
    for extra, expected in ((0, []), (1, ["brief_size"])):
        data = spec_data()
        rear = next(a for a in data["areas"] if a["id"] == "rear_yard")
        rear["size"][0] = limit - rear["min"][0] + extra
        found = blocking_findings(brief_for(size=size), BuildEvidence(spec=make_spec(data)))
        assert kinds(found) == expected
        if expected:
            assert found[0].spec_ids == ("rear_yard", "start")


def test_lint_findings_are_blocking_at_item_one() -> None:
    found = run(lint_findings=[LintFinding("grid", ("start",), "off the grid")])
    assert [(f.kind, f.item, f.spec_ids) for f in found] == [("lint_grid", 1, ("start",))]


@pytest.mark.parametrize("failure", ["compile_error", "leak"])
def test_compile_failures_carry_the_mapped_spec_ids(failure: str) -> None:
    found = run(
        summary=summary(state="failed", failure=failure, errors=["boom"], rounds=[]), compile_spec_ids=["plaza"]
    )
    assert [(f.kind, f.item, f.spec_ids) for f in found] == [(failure, 2, ("plaza",))]


@pytest.mark.parametrize("failure", ["nav_failed", "map_load_failed"])
def test_nav_and_map_load_failures_name_no_ids(failure: str) -> None:
    found = run(summary=summary(state="failed", failure=failure, errors=["x"], rounds=[]), compile_spec_ids=["plaza"])
    assert [(f.kind, f.item, f.spec_ids) for f in found] == [(failure, 2, ())]


def test_validation_findings_are_blocking_at_item_three() -> None:
    found = run(validation_findings=[ValidationFinding("spawn-in-wall", ("start",), "stage_plaza", "in a wall")])
    assert [(f.kind, f.item, f.spec_ids) for f in found] == [("validation_spawn-in-wall", 3, ("start",))]


def test_failed_objective_check_names_stage_objective_and_both_spawns() -> None:
    check = ObjectiveCheck(stages=[ObjectiveStage("stage_plaza", True, True), ObjectiveStage("stage_bunker", False)])
    found = run(summary=summary(objective_check=check))
    assert [(f.kind, f.item) for f in found] == [("objective_check_failed", 4)]
    assert found[0].spec_ids == ("bunker", "plaza", "rear_yard", "stage_bunker")


def test_objective_check_reports_spawns_that_did_not_move() -> None:
    check = ObjectiveCheck(stages=[ObjectiveStage("stage_plaza", True, False)])
    found = run(summary=summary(objective_check=check))
    assert found[0].message.endswith("the spawns did not move")


def test_no_kills_over_all_rounds_names_stage_one_spawns_and_objective() -> None:
    found = run(summary=summary(rounds=rounds(kills=0)))
    assert [(f.kind, f.item) for f in found] == [("no_kills", 5)]
    assert found[0].spec_ids == ("plaza", "rear_yard", "stage_plaza", "start")


def test_one_kill_in_total_is_enough() -> None:
    three = rounds(kills=0)
    three[2].kills = 1
    assert run(summary=summary(rounds=three)) == []


def test_stuck_rate_at_the_limit_passes_and_over_it_fails() -> None:
    # Baseline 30 / (12 x 45) = 0.0556, so the limit is the 0.2 floor: 0.2 x 12 x 45 = 108 events in three rounds.
    assert run(summary=summary(rounds=rounds(stuck=36))) == []
    found = run(summary=summary(rounds=rounds(stuck=37)))
    assert [(f.kind, f.item) for f in found] == [("stuck_rate", 5)]


def test_stuck_rate_names_areas_near_each_cluster() -> None:
    found = run(summary=summary(rounds=rounds(stuck=40)), stuck_clusters=[(400.0, 100.0, 0.0)])
    assert found[0].spec_ids == ("hall_north", "hall_south", "start")


def test_stuck_rate_without_a_cluster_names_every_area() -> None:
    found = run(summary=summary(rounds=rounds(stuck=40)))
    assert found[0].spec_ids == tuple(sorted(a.id for a in make_spec().areas))


def test_no_stage_reached_is_not_blocking() -> None:
    found = run(summary=summary(rounds=rounds(reached=0)))
    assert {f.severity for f in found} == {"plan"}
    assert [f.kind for f in found] == ["stage_not_reached"] * 2


def test_later_stages_never_reached_are_not_blocking() -> None:
    found = run(summary=summary(rounds=rounds(reached=1)))
    assert [(f.kind, f.severity, f.spec_ids) for f in found] == [
        ("stage_not_reached", "plan", ("stage_bunker",)),
        ("stage_not_reached", "plan", ("stage_rear",)),
    ]


def test_missing_telemetry_is_said_not_guessed() -> None:
    found = run(summary=summary(rounds=rounds(reached=None)))
    assert [(f.kind, f.severity) for f in found] == [("telemetry_missing", "plan")]
    assert "no stages_reached telemetry" in found[0].message


def test_findings_rank_blocking_first_then_gate_item_then_first_id() -> None:
    plan = CriticFinding("plan", "a", "m", ("a",))
    late = CriticFinding("blocking", "z", "m", ("a",), 5)
    early_b = CriticFinding("blocking", "z", "m", ("b",), 1)
    early_a = CriticFinding("blocking", "z", "m", ("a",), 1)
    code = CriticFinding("blocking", "y", "m", ("a",), 1)
    ranked, dropped = rank([plan, late, early_b, early_a, code])
    assert ranked == [code, early_a, early_b, late, plan]
    assert dropped == 0


def test_ranking_message_breaks_the_last_tie() -> None:
    first = CriticFinding("blocking", "k", "a", ("x",), 1)
    second = CriticFinding("blocking", "k", "b", ("x",), 1)
    assert rank([second, first])[0] == [first, second]


def test_the_list_is_capped_at_twenty_and_counts_what_it_drops() -> None:
    many = [CriticFinding("blocking", "k", f"m{i:02d}", ("x",), 1) for i in range(MAX_FINDINGS + 1)]
    ranked, dropped = rank(many)
    assert len(ranked) == MAX_FINDINGS
    assert dropped == 1
    assert ranked[-1].message == f"m{MAX_FINDINGS - 1:02d}"
    document = findings_document(many)
    assert (len(document["findings"]), document["dropped"]) == (MAX_FINDINGS, 1)
    assert rank(many[:MAX_FINDINGS])[1] == 0


def test_skipped_rounds_read_as_the_failed_objective_check_and_not_a_pipeline_fault() -> None:
    check = ObjectiveCheck(stages=[ObjectiveStage("stage_plaza", True, True), ObjectiveStage("stage_bunker", False)])
    skipped = summary(
        state="failed",
        failure="objective_check_failed",
        rounds_skipped="objective_check_failed",
        errors=["the objective check failed; the bot rounds were skipped"],
        rounds=[],
        objective_check=check,
    )
    found = run(summary=skipped)
    assert [(f.kind, f.item) for f in found] == [("objective_check_failed", 4)]
    assert found[0].spec_ids == ("bunker", "plaza", "rear_yard", "stage_bunker")
