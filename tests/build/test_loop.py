"""The loop runs its steps in order, stops at the first failure and writes one folder-level result."""

import json
from pathlib import Path

from mapgen.build.loop import LOOP_FILE, Step, loop_document, run_steps, write_loop
from mapgen.cli import main


def steps_with(statuses: list[int], ran: list[str]) -> list[Step]:
    def make(name: str, status: int) -> Step:
        def run() -> int:
            ran.append(name)
            return status

        return Step(name, run)

    return [make(f"step{i}", status) for i, status in enumerate(statuses)]


def test_steps_after_a_failure_are_skipped_and_not_run() -> None:
    ran: list[str] = []
    results = run_steps(steps_with([0, 1, 0], ran), lambda message: None)
    assert ran == ["step0", "step1"]
    assert [r["status"] for r in results] == ["passed", "failed", "skipped"]


def test_loop_passes_only_when_every_step_passed() -> None:
    assert loop_document("m", run_steps(steps_with([0, 0], []), lambda m: None))["passed"] is True
    assert loop_document("m", run_steps(steps_with([0, 1], []), lambda m: None))["passed"] is False


def test_loop_json_is_identical_across_runs_and_has_a_schema(tmp_path: Path) -> None:
    def once(folder: Path) -> bytes:
        document = loop_document("m", run_steps(steps_with([0, 1, 0], []), lambda m: None))
        return write_loop(folder, document).read_bytes()

    first, second = once(tmp_path / "a"), once(tmp_path / "b")
    assert first == second
    assert json.loads(first)["schema"] == {"name": "loop", "version": 1}
    assert (tmp_path / "a" / LOOP_FILE).exists()


def test_loop_without_corpus_ranges_stops_before_any_step(tmp_path: Path, capsys: object) -> None:
    out = tmp_path / "out"
    status = main(["loop", "specs/examples/first.yaml", "--out", str(out), "--ranges", str(tmp_path / "none.json")])
    assert status == 1
    assert not out.exists()


def test_loop_with_a_bad_spec_fails_at_lint_and_skips_the_rest(tmp_path: Path) -> None:
    spec = tmp_path / "bad.yaml"
    spec.write_text("not: a spec\n", encoding="utf-8")
    ranges = tmp_path / "ranges.json"
    ranges.write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["loop", str(spec), "--out", str(out), "--ranges", str(ranges)]) == 1
    steps = json.loads((out / LOOP_FILE).read_text(encoding="utf-8"))["steps"]
    assert steps[0] == {"step": "lint", "status": "failed"}
    assert {s["status"] for s in steps[1:]} == {"skipped"}
