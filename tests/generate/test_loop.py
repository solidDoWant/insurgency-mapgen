"""The generate loop with a scripted or recorded LLM and recorded builds: no LLM, no cluster."""

import io
import json
import tarfile
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.models import BuildSummary, FailureKind
from mapgen.build.remote import pack_request
from mapgen.build.submit import prepare_build
from mapgen.cli import _cost_line, main
from mapgen.generate.brief import Brief, dump_brief, parse_brief
from mapgen.generate.llm import LLMError, LLMResponse, RecordedLLM
from mapgen.generate.loop import (
    BuildOutcome,
    GenerateError,
    RecordedBuilds,
    RunResult,
    Transcript,
    check_map_name,
    generate,
)
from mapgen.generate.plan import (
    AnswerError,
    PlanLink,
    add_rooms_beyond_objectives,
    fenced_yaml,
    parse_plan,
    rooms_beyond_objectives,
)
from tests.spec.test_ring import CROWDED

FIRST = Path(__file__).resolve().parents[2] / "specs" / "examples" / "first.yaml"
BRIEF = "brief: {version: 1}\nname: first\nseed: 7\nstages: 3\nobjectives: [capture, cache, capture]\nsize: medium\n"
PLAN = """layout-plan: {version: 1}
stages:
  - {id: stage_plaza, objective: capture, area: plaza}
  - {id: stage_bunker, objective: cache, area: bunker}
  - {id: stage_rear, objective: capture, area: rear_yard}
areas:
  - {id: start, kind: yard, role: where the attackers start}
  - {id: plaza, kind: yard, role: the first objective}
  - {id: bunker, kind: room, role: the cache}
  - {id: rear_yard, kind: yard, role: the last objective}
routes:
  - {stage: stage_plaza, areas: [start, plaza]}
  - {stage: stage_bunker, areas: [plaza, bunker]}
  - {stage: stage_rear, areas: [bunker, rear_yard]}
pace:
  - {stage: stage_plaza, fight: open, distance: short}
  - {stage: stage_bunker, fight: tight, distance: medium}
  - {stage: stage_rear, fight: open, distance: long}
"""


def fenced(text: str) -> str:
    return f"Here it is.\n\n```yaml\n{text}```\n"


DIRECTOR = fenced(PLAN)
BUILDER = fenced(FIRST.read_text(encoding="utf-8"))


def plaza_height(height: int) -> str:
    """The example spec with the plaza's height changed: a Builder that did touch what a plaza finding names."""
    spec = FIRST.read_text(encoding="utf-8")
    old = "{id: plaza, kind: yard, min: [800, 0, 0], size: [512, 512, 256]}"
    assert old in spec
    return fenced(spec.replace(old, old.replace("256", str(height))))


CHANGED_PLAZA = plaza_height(272)


def brief() -> Brief:
    return parse_brief(BRIEF)


def summary(failure: FailureKind | None = None) -> dict[str, object]:
    state = "succeeded" if failure is None else "failed"
    errors = [] if failure is None else ["Error: brush 4 is not convex"]
    return asdict(
        BuildSummary(build_id="build-1", map_name="mg_first_coop", state=state, failure=failure, errors=errors)
    )


PASS = BuildOutcome(summary(), {"schema_version": 1, "findings": []})
COMPILE_ERROR = BuildOutcome(summary("compile_error"), None, ("plaza",))


class ScriptedLLM:
    """Answers each call with the next scripted text; an exception in the script is raised instead."""

    def __init__(self, answers: Sequence[str | Exception], tokens: int | None = 10) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []
        self.tokens = tokens

    def complete(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        cost = None if self.tokens is None else self.tokens / 100
        return LLMResponse(answer, "claude-sonnet-5-5", self.tokens, self.tokens, self.tokens, self.tokens, cost)


def clock() -> float:
    return 100.0


def run(
    tmp_path: Path, answers: Sequence[str | Exception], builds: Sequence[BuildOutcome], **options: Any
) -> tuple[RunResult, ScriptedLLM]:
    llm = ScriptedLLM(answers)
    result = generate(brief(), llm, RecordedBuilds(builds), tmp_path, clock=clock, **options)
    return result, llm


def test_a_run_writes_the_brief_prompts_responses_specs_summaries_findings_and_run_json(tmp_path: Path) -> None:
    result, _ = run(tmp_path, [DIRECTOR, BUILDER], [PASS])
    folder = tmp_path / "first"
    assert result.folder == folder
    assert sorted(p.name for p in folder.iterdir() if p.is_file()) == [
        "01-director.prompt.md",
        "01-director.response.md",
        "02-builder.prompt.md",
        "02-builder.response.md",
        "brief.yaml",
        "plan.yaml",
        "r01.changes.json",
        "r01.findings.json",
        "r01.plan-stage-1.png",
        "r01.plan-stage-2.png",
        "r01.plan-stage-3.png",
        "r01.spec.yaml",
        "r01.summary.json",
        "r01.validation.json",
        "run.json",
        "transcript.json",
    ]
    assert (folder / "brief.yaml").read_text() == dump_brief(brief())
    assert (folder / "01-director.response.md").read_text() == DIRECTOR
    assert "name: first\n" in (folder / "r01.spec.yaml").read_text()
    assert "mg_first_coop" not in (folder / "r01.spec.yaml").read_text()
    assert json.loads((folder / "r01.summary.json").read_text())["state"] == "succeeded"
    document = json.loads((folder / "run.json").read_text())
    assert set(document) >= {
        "schema",
        "model",
        "claude_version",
        "prompt_versions",
        "seed",
        "brief_sha256",
        "revisions",
        "replans",
        "outcome",
        "wall_seconds",
        "tokens",
    }
    assert document["schema"] == {"name": "generate-run", "version": 1}
    assert (document["outcome"], document["revisions"], document["seed"]) == ("passed", 1, 7)
    assert document["model"] == "claude-sonnet-5-5"


def test_a_clean_revision_stops_the_loop_with_passed(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [COMPILE_ERROR, PASS])
    assert (result.outcome, result.revisions) == ("passed", 2)
    assert llm.answers == []
    findings = json.loads((result.folder / "r01.findings.json").read_text())
    assert findings["blocking_count"] == 1
    assert findings["findings"][0]["kind"] == "compile_error"
    assert json.loads((result.folder / "r02.findings.json").read_text())["blocking_count"] == 0


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_the_loop_fails_after_max_revisions_builder_outputs(tmp_path: Path, limit: int) -> None:
    answers = [DIRECTOR] + [plaza_height(256 + 16 * k) for k in range(limit + 1)]
    result, llm = run(tmp_path, answers, [COMPILE_ERROR] * (limit + 1), max_revisions=limit)
    assert (result.outcome, result.revisions) == ("failed", limit)
    assert len(llm.prompts) == 1 + limit
    assert sorted(p.name for p in result.folder.glob("r*.findings.json"))[-1] == f"r{limit:02d}.findings.json"


def test_the_default_is_three_revisions(tmp_path: Path) -> None:
    result, _ = run(tmp_path, [DIRECTOR] + [plaza_height(256 + 16 * k) for k in range(4)], [COMPILE_ERROR] * 4)
    assert (result.outcome, result.revisions) == ("failed", 3)


@pytest.mark.parametrize(
    "answer",
    [
        "no yaml block at all",
        BUILDER + "\n```yaml\nmapspec: 1\n```\n",
        fenced("mapspec: 1\nmap: {name: first}\n"),
        "```json\n{}\n```\n",
        fenced("[" * 5000 + "]" * 5000 + "\n"),
    ],
    ids=["none", "two", "schema", "not yaml", "deeply nested"],
)
def test_an_answer_without_one_valid_yaml_spec_is_a_blocking_unparseable_revision(tmp_path: Path, answer: str) -> None:
    result, _ = run(tmp_path, [DIRECTOR, answer, answer, answer, BUILDER], [PASS])
    assert (result.outcome, result.revisions) == ("passed", 2)
    findings = json.loads((result.folder / "r01.findings.json").read_text())
    assert [(f["kind"], f["severity"]) for f in findings["findings"]] == [("spec_unparseable", "blocking")]
    assert not (result.folder / "r01.spec.yaml").exists()


BAD_SPEC = fenced("mapspec: 1\nmap: {name: first}\n")


def test_a_spec_that_fails_once_and_then_parses_uses_no_extra_revision(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BAD_SPEC, BUILDER], [PASS])
    assert (result.outcome, result.revisions) == ("passed", 1)
    assert len(llm.prompts) == 3
    repairs = result.run["schema_repairs"]
    assert [(r["revision"], r["attempt"]) for r in repairs] == [(1, 1)]
    assert repairs[0]["error"]


def test_the_schema_error_reaches_the_next_builder_prompt(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BAD_SPEC, BUILDER], [PASS])
    error = result.run["schema_repairs"][0]["error"]
    assert error not in llm.prompts[1]
    assert error in llm.prompts[2]


def test_a_spec_that_fails_three_times_ends_the_revision_as_unparseable(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BAD_SPEC, BAD_SPEC, BAD_SPEC, BUILDER], [PASS])
    assert (result.outcome, result.revisions) == ("passed", 2)
    assert len(llm.prompts) == 5
    assert [(r["revision"], r["attempt"]) for r in result.run["schema_repairs"]] == [(1, 1), (1, 2)]
    findings = json.loads((result.folder / "r01.findings.json").read_text())
    assert [f["kind"] for f in findings["findings"]] == ["spec_unparseable"]


def test_findings_on_a_revision_reach_the_next_builder_prompt(tmp_path: Path) -> None:
    _, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [COMPILE_ERROR, PASS])
    assert "`compile_error` [plaza]" in llm.prompts[2]


@pytest.mark.parametrize(
    ("answers", "builds", "revisions"),
    [
        ([LLMError("usage limit reached")], [], 0),
        ([DIRECTOR, LLMError("transport")], [], 0),
        ([DIRECTOR, BUILDER, LLMError("transport")], [COMPILE_ERROR], 1),
        ([DIRECTOR, BUILDER], [BuildOutcome(summary("infrastructure"))], 0),
        ([DIRECTOR, BUILDER], [BuildOutcome(summary("unknown_map"))], 0),
        ([DIRECTOR, BUILDER], [], 0),
    ],
    ids=["director", "builder", "second builder", "infrastructure", "gate error", "build service"],
)
def test_llm_build_service_and_gate_errors_end_with_error_and_use_no_revision(
    tmp_path: Path, answers: list[str | Exception], builds: list[BuildOutcome], revisions: int
) -> None:
    result, _ = run(tmp_path, answers, builds)
    assert (result.outcome, result.revisions) == ("error", revisions)
    assert json.loads((result.folder / "run.json").read_text())["outcome"] == "error"


def test_an_existing_folder_is_an_error_unless_forced(tmp_path: Path) -> None:
    (tmp_path / "first").mkdir()
    (tmp_path / "first" / "stale.txt").write_text("old")
    with pytest.raises(GenerateError, match="--force"):
        run(tmp_path, [DIRECTOR, BUILDER], [PASS])
    result, _ = run(tmp_path, [DIRECTOR, BUILDER], [PASS], force=True)
    assert result.outcome == "passed"
    assert not (tmp_path / "first" / "stale.txt").exists()


@pytest.mark.parametrize("name", ["../escape", "a/b", "Upper", "", "with space", "dot.ted"])
def test_a_map_name_outside_a_to_z_digits_and_underscore_is_refused(name: str) -> None:
    with pytest.raises(GenerateError):
        check_map_name(name)


def test_wall_time_and_tokens_are_reported(tmp_path: Path) -> None:
    times = iter([10.0, 52.5])
    result = generate(
        brief(), ScriptedLLM([DIRECTOR, BUILDER], tokens=7), RecordedBuilds([PASS]), tmp_path, clock=lambda: next(times)
    )
    assert result.run["wall_seconds"] == 42.5
    assert result.run["tokens"] == {
        "input_tokens": 14,
        "output_tokens": 14,
        "cache_creation_input_tokens": 14,
        "cache_read_input_tokens": 14,
        "total_cost_usd": 0.14,
    }


def test_tokens_are_null_when_claude_reports_none(tmp_path: Path) -> None:
    result = generate(brief(), ScriptedLLM([DIRECTOR, BUILDER], tokens=None), RecordedBuilds([PASS]), tmp_path)
    assert result.run["tokens"] == dict.fromkeys(
        (
            "input_tokens",
            "output_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
            "total_cost_usd",
        )
    )


def test_replaying_a_transcript_gives_byte_identical_records(tmp_path: Path) -> None:
    first, _ = run(tmp_path / "a", [DIRECTOR, BUILDER, BUILDER, DIRECTOR, BUILDER], [COMPILE_ERROR, PASS])
    transcript = Transcript.from_json(json.loads((first.folder / "transcript.json").read_text()))
    again = generate(
        brief(), RecordedLLM(transcript.calls), RecordedBuilds(transcript.builds), tmp_path / "b", clock=clock
    )
    names = sorted(p.name for p in first.folder.iterdir() if p.is_file())
    assert names == sorted(p.name for p in again.folder.iterdir() if p.is_file())
    for name in names:
        assert (first.folder / name).read_bytes() == (again.folder / name).read_bytes(), name


def test_generate_command_replays_a_transcript(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first, _ = run(tmp_path / "recorded", [DIRECTOR, BUILDER], [PASS])
    brief_path = tmp_path / "brief.yaml"
    brief_path.write_text(BRIEF)
    out = tmp_path / "generate"
    status = main(["generate", str(brief_path), "--out", str(out), "--replay", str(first.folder / "transcript.json")])
    assert status == 0
    assert json.loads((out / "first" / "run.json").read_text())["outcome"] == "passed"
    assert (
        main(["generate", str(brief_path), "--out", str(out), "--replay", str(first.folder / "transcript.json")]) == 1
    )
    assert "--force" in capsys.readouterr().err


def test_the_layout_plan_needs_its_schema_and_safe_ids() -> None:
    assert [s.id for s in parse_plan(PLAN).stages] == ["stage_plaza", "stage_bunker", "stage_rear"]
    with pytest.raises(AnswerError):
        parse_plan(PLAN.replace("id: plaza,", "id: Plaza!,"))
    with pytest.raises(AnswerError):
        parse_plan(PLAN.replace("layout-plan: {version: 1}", "layout-plan: {version: 2}"))
    with pytest.raises(AnswerError):
        fenced_yaml("```yaml\na: 1\n```\n```yaml\nb: 2\n```\n")


def test_an_unparseable_director_plan_ends_with_error(tmp_path: Path) -> None:
    result, _ = run(tmp_path, [fenced("layout-plan: {version: 1}\n")] * 3, [])
    assert (result.outcome, result.revisions) == ("error", 0)


BAD_PLAN = fenced("layout-plan: {version: 1}\n")


def test_a_plan_that_fails_once_and_then_parses_produces_its_revision(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [BAD_PLAN, DIRECTOR, BUILDER], [PASS])
    assert (result.outcome, result.revisions) == ("passed", 1)
    assert len(llm.prompts) == 3
    repairs = result.run["schema_repairs"]
    assert [(r["role"], r["revision"], r["attempt"]) for r in repairs] == [("director", 0, 1)]


def test_the_plan_error_reaches_the_next_director_prompt(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [BAD_PLAN, DIRECTOR, BUILDER], [PASS])
    error = result.run["schema_repairs"][0]["error"]
    assert error
    assert error not in llm.prompts[0]
    assert error in llm.prompts[1]


def test_a_plan_that_fails_three_times_ends_the_run_with_error(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [BAD_PLAN, BAD_PLAN, BAD_PLAN, DIRECTOR], [])
    assert (result.outcome, result.revisions) == ("error", 0)
    assert len(llm.prompts) == 3
    assert [r["attempt"] for r in result.run["schema_repairs"]] == [1, 2]
    assert result.run["error"].startswith("the Director's plan:")


def test_a_brief_with_an_unsafe_name_never_becomes_a_path(tmp_path: Path) -> None:
    unsafe = Brief.model_construct(None, **{**brief().__dict__, "name": "../x"})
    with pytest.raises(GenerateError):
        generate(unsafe, ScriptedLLM([]), RecordedBuilds([]), tmp_path / "out")
    assert not (tmp_path / "x").exists()
    assert not (tmp_path / "out").exists()


def test_blocking_findings_with_their_ids_and_the_change_log_and_previous_spec_reach_the_next_builder_prompt(
    tmp_path: Path,
) -> None:
    _, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [COMPILE_ERROR, PASS])
    first, second = llm.prompts[1], llm.prompts[2]
    assert "Findings on the previous spec" not in first
    assert "`compile_error` [plaza]" in second
    assert "## Changes the solvers made" in second
    assert "name: first\n" in second.split("## The spec schema")[0]


def test_an_unchanged_revision_skips_its_build_and_asks_the_director_then_the_builder(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BUILDER, BUILDER, DIRECTOR, BUILDER], [COMPILE_ERROR, PASS])
    assert (result.outcome, result.revisions) == ("passed", 2)
    assert llm.answers == []
    assert result.run["replanned"] == [2]
    assert result.run["replans"] == 1
    assert "Why you are asked again" in llm.prompts[3]
    assert "`compile_error` [plaza]" in llm.prompts[3]
    assert "Why you are asked again" not in llm.prompts[0]
    assert sorted(p.name for p in result.folder.glob("r*.summary.json")) == ["r01.summary.json", "r02.summary.json"]


def test_a_replan_counts_as_one_revision(tmp_path: Path) -> None:
    result, llm = run(
        tmp_path,
        [DIRECTOR, BUILDER, BUILDER, DIRECTOR, BUILDER],
        [COMPILE_ERROR, COMPILE_ERROR],
        max_revisions=2,
    )
    assert (result.outcome, result.revisions) == ("failed", 2)
    assert len(llm.prompts) == 5


def test_a_revision_that_changes_a_blocked_element_does_not_replan(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [COMPILE_ERROR, PASS])
    assert result.run["replanned"] == []
    assert len(llm.prompts) == 3


def test_a_revision_never_replans_when_no_blocking_finding_names_an_id(tmp_path: Path) -> None:
    nameless = BuildOutcome(summary("compile_error"), None, ())
    result, llm = run(tmp_path, [DIRECTOR, BUILDER, BUILDER], [nameless, PASS])
    assert result.run["replanned"] == []
    assert (result.outcome, result.revisions) == ("passed", 2)
    assert len(llm.prompts) == 3


def test_a_revision_replans_only_when_every_blocked_element_is_unchanged(tmp_path: Path) -> None:
    two = BuildOutcome(summary("compile_error"), None, ("plaza", "bunker"))
    result, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [two, PASS])
    assert result.run["replanned"] == []
    assert len(llm.prompts) == 3


class CapturingBuilds(RecordedBuilds):
    """Records what the loop hands to the build runner."""

    def __init__(self, outcomes: Sequence[BuildOutcome]) -> None:
        super().__init__(outcomes)
        self.built: list[Any] = []

    def build(self, built: Any, folder: Path) -> BuildOutcome:
        self.built.append(built)
        return super().build(built, folder)


def test_a_generated_map_has_one_name_in_its_bsp_mode_and_ids_files(tmp_path: Path) -> None:
    builds = CapturingBuilds([PASS])
    generate(brief(), ScriptedLLM([DIRECTOR, BUILDER]), builds, tmp_path, clock=clock)
    built = builds.built[0]
    assert built.name == "mg_first_coop"
    assert json.loads(built.ids)["map"] == "mg_first_coop"
    with tarfile.open(fileobj=io.BytesIO(pack_request(built.name, b"", b"", {})), mode="r:gz") as tar:
        names = sorted(tar.getnames())
    assert names == ["mg_first_coop.txt", "mg_first_coop.vmf", "options.json"]


def test_the_brief_and_the_lint_rules_reach_every_builder_prompt(tmp_path: Path) -> None:
    _, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [COMPILE_ERROR, PASS])
    for prompt in llm.prompts[1:]:
        if "You are the Builder" in prompt:
            assert "seed:" in prompt
            assert "exactly 16 units apart" in prompt


MISSING_FILE = BuildOutcome(
    summary(),
    {
        "schema_version": 1,
        "findings": [
            {"code": "missing_file", "spec_ids": [], "stage": None, "message": "first.nav is not next to the BSP"}
        ],
    },
)


def test_a_pipeline_fault_ends_the_run_with_error_and_calls_the_llm_no_more(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BUILDER], [MISSING_FILE])
    assert (result.outcome, result.revisions) == ("error", 0)
    assert len(llm.prompts) == 2
    fault = json.loads((result.folder / "run.json").read_text())["pipeline_fault"]
    assert fault["revision"] == 1
    assert fault["kind"] == "validation_missing_file"
    assert "first.nav" in fault["message"]


def test_a_design_finding_still_leads_to_the_next_revision(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BUILDER, CHANGED_PLAZA], [COMPILE_ERROR, PASS])
    assert (result.outcome, result.revisions) == ("passed", 2)
    assert len(llm.prompts) == 3
    assert json.loads((result.folder / "run.json").read_text())["pipeline_fault"] is None


class MismatchedBuilds(RecordedBuilds):
    """Sends a map whose script lost its caches through the shared build path, as the remote runner does."""

    def build(self, built: Any, folder: Path) -> BuildOutcome:

        prepare_build(replace(built, script=built.script.replace("obj_weapon_cache", "prop_dynamic")), folder, {})
        return super().build(built, folder)


def test_a_written_map_that_differs_from_the_spec_ends_the_run_as_a_pipeline_fault(tmp_path: Path) -> None:
    llm = ScriptedLLM([DIRECTOR, BUILDER])
    result = generate(brief(), llm, MismatchedBuilds([PASS]), tmp_path, clock=clock)
    assert (result.outcome, result.revisions) == ("error", 0)
    assert len(llm.prompts) == 2
    fault = json.loads((result.folder / "run.json").read_text())["pipeline_fault"]
    assert fault["kind"] == "written_map_mismatch"
    assert "cache" in fault["message"]


def test_a_spec_with_no_hidden_floor_for_ring_points_costs_a_revision_not_a_pipeline_fault(tmp_path: Path) -> None:
    result, _ = run(tmp_path, [DIRECTOR, fenced(CROWDED), BUILDER], [PASS])
    assert json.loads((result.folder / "run.json").read_text())["pipeline_fault"] is None
    assert result.revisions >= 1
    assert "ring-points-short" in (result.folder / "r01.findings.json").read_text()


def test_the_total_cost_line_shows_dollars_or_that_none_was_reported() -> None:
    assert _cost_line(1.5) == "total cost: $1.5000"
    assert _cost_line(None) == "total cost: not reported"


def test_a_deeply_nested_director_plan_ends_with_error(tmp_path: Path) -> None:
    result, _ = run(tmp_path, [fenced("[" * 5000 + "]" * 5000 + "\n")] * 3, [])
    assert result.outcome == "error"
    assert (result.folder / "run.json").exists()


def test_a_spec_with_a_huge_spawn_zone_ends_the_revision_and_writes_run_json(tmp_path: Path) -> None:
    huge = FIRST.read_text(encoding="utf-8").replace(
        "attackers: {area: start, zone: {min: [0, 0, 0], size: [512, 512, 128]}",
        "attackers: {area: start, zone: {min: [0, 0, 0], size: [100000000, 100000000, 128]}",
    )
    assert "100000000" in huge
    result, _ = run(tmp_path, [DIRECTOR, *[fenced(huge)] * 8], [PASS] * 4)
    assert (result.folder / "run.json").is_file()
    assert "out-of-range" in (result.folder / "r01.findings.json").read_text()


def test_a_revision_the_linter_stops_still_has_its_plan_pictures(tmp_path: Path) -> None:
    spec = FIRST.read_text(encoding="utf-8")
    assert "sky_height: 512" in spec
    stopped = fenced(spec.replace("sky_height: 512", "sky_height: 512\n  min_spawn_points: 100000", 1))
    result, _ = run(tmp_path, [DIRECTOR, stopped], [PASS], max_revisions=1)
    assert not (result.folder / "r01.summary.json").exists()
    assert sorted(p.name for p in result.folder.glob("r01.plan-stage-*.png")) == [
        f"r01.plan-stage-{n}.png" for n in (1, 2, 3)
    ]


def test_a_plan_with_no_room_beyond_an_objective_gets_one_for_each_before_the_builder_runs(tmp_path: Path) -> None:
    result, llm = run(tmp_path, [DIRECTOR, BUILDER], [PASS])
    plan = parse_plan((result.folder / "plan.yaml").read_text(encoding="utf-8"))
    assert rooms_beyond_objectives(plan) == []
    assert "beyond_plaza" in llm.prompts[1]
    assert result.run["plan_repairs"] == [
        {"revision": 0, "added_room": room} for room in ("beyond_plaza", "beyond_bunker", "beyond_rear_yard")
    ]


# Each objective's area has its own vault, further from the attackers than the objective.
BEYOND_EVERY_OBJECTIVE = (
    PLAN.replace(
        "areas:\n", "areas:\n" + "".join(f"  - {{id: vault_{n}, kind: room, role: defenders}}\n" for n in range(3))
    )
    + "links:\n"
    + "".join(f"  - {{a: {area}, b: vault_{n}}}\n" for n, area in enumerate(("plaza", "bunker", "rear_yard")))
)


def test_a_plan_with_a_room_beyond_every_objective_is_unchanged() -> None:
    assert add_rooms_beyond_objectives(BEYOND_EVERY_OBJECTIVE) == (BEYOND_EVERY_OBJECTIVE, [])


def test_a_room_beside_the_objective_and_as_near_the_attackers_is_not_beyond_it() -> None:
    # The guard house is the objective; the supply shed joins the gate yard like it does, so it is no further away.
    plan = """layout-plan: {version: 1}
stages:
  - {id: s1, objective: capture, area: guard_house}
areas:
  - {id: spawn_yard, kind: yard, role: start}
  - {id: gate_yard, kind: yard, role: approach}
  - {id: guard_house, kind: room, role: objective}
  - {id: supply_shed, kind: room, role: side}
routes:
  - {stage: s1, areas: [spawn_yard, gate_yard, guard_house]}
pace:
  - {stage: s1, fight: open, distance: short}
links:
  - {a: gate_yard, b: supply_shed}
  - {a: supply_shed, b: guard_house}
"""
    assert rooms_beyond_objectives(parse_plan(plan)) == ["s1"]
    text, added = add_rooms_beyond_objectives(plan)
    assert added == ["beyond_guard_house"]
    assert rooms_beyond_objectives(parse_plan(text)) == []


def test_a_room_off_the_route_and_further_than_the_objective_is_beyond_it() -> None:
    plan = """layout-plan: {version: 1}
stages:
  - {id: s1, objective: capture, area: guard_house}
areas:
  - {id: spawn_yard, kind: yard, role: start}
  - {id: guard_house, kind: room, role: objective}
  - {id: closet, kind: room, role: behind}
routes:
  - {stage: s1, areas: [spawn_yard, guard_house]}
pace:
  - {stage: s1, fight: open, distance: short}
links:
  - {a: guard_house, b: closet}
"""
    assert rooms_beyond_objectives(parse_plan(plan)) == []


def _links_of(plan_text: str, area: str) -> list[PlanLink]:
    return [link for link in parse_plan(plan_text).links if area in (link.a, link.b)]


def test_each_added_room_has_two_exits_and_every_door_into_it_turns() -> None:
    text, added = add_rooms_beyond_objectives(PLAN)
    assert len(added) == 3
    for room in added:
        assert len(_links_of(text, room)) == 2
    assert {link.turn for link in parse_plan(text).links} == {"l-turn"}
    # a room joins its objective only through its halls
    assert all("rear_yard" not in (link.a, link.b) for link in _links_of(text, "beyond_rear_yard"))
    assert len(_links_of(text, "rear_yard")) == 2


def test_adding_a_room_twice_is_byte_identical_and_a_repaired_plan_is_unchanged() -> None:
    first = add_rooms_beyond_objectives(PLAN)
    assert add_rooms_beyond_objectives(PLAN) == first
    assert add_rooms_beyond_objectives(first[0]) == (first[0], [])
