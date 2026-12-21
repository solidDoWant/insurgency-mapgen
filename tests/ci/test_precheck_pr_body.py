"""The precheck's PR body check: a `Refs` body that undoes nothing and has no operator step is flagged."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "precheck", Path(__file__).resolve().parents[2] / "scripts" / "agents" / "precheck.py"
)
assert _spec
assert _spec.loader
precheck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(precheck)

H = "#"
REFS_NOTHING = f"Refs {H}12\n\n## Not done\n\nNothing\n\n## Tests\n\nran\n"


def test_refs_with_nothing_undone_and_no_operator_step_is_flagged() -> None:
    assert precheck.orphaning_refs(REFS_NOTHING) == ["12"]


def test_refs_with_empty_operator_section_is_flagged() -> None:
    assert precheck.orphaning_refs(REFS_NOTHING + "\n## After merge (operator)\n\nNothing\n") == ["12"]


@pytest.mark.parametrize(
    "body",
    [
        f"Refs {H}12\n\n## Not done\n\n- the second step\n",
        REFS_NOTHING + "\n## After merge (operator)\n\n- run the compile\n",
        f"Fixes {H}12\n\n## Not done\n\nNothing\n",
        "No issue link\n\n## Not done\n\nNothing\n",
    ],
)
def test_other_bodies_pass(body: str) -> None:
    assert precheck.orphaning_refs(body) == []


def test_fixes_for_the_same_issue_passes() -> None:
    assert precheck.orphaning_refs(f"Refs {H}12\nFixes {H}12\n\n## Not done\n\nNothing\n") == []


def test_refs_beside_a_closing_keyword_for_another_issue_is_flagged() -> None:
    assert precheck.orphaning_refs(f"Refs {H}12\nFixes {H}13\n\n## Not done\n\nNothing\n") == ["12"]


def test_one_not_done_section_listing_a_step_makes_the_body_pass() -> None:
    body = f"Refs {H}12\n\n## Not done\n\nNothing\n\n## Not done\n\n- step 3\n"
    assert precheck.orphaning_refs(body) == []


@pytest.mark.parametrize("text", ["Nothing yet; step 3 remains", "None of the operator steps ran"])
def test_not_done_text_that_only_starts_with_nothing_still_counts_as_undone(text: str) -> None:
    assert precheck.orphaning_refs(f"Refs {H}12\n\n## Not done\n\n{text}\n") == []


def test_nothing_followed_by_a_note_is_still_empty() -> None:
    assert precheck.orphaning_refs(f"Refs {H}12\n\n## Not done\n\nNothing (the tests are in CI)\n") == ["12"]


def _repo_with_docs(tmp_path: Path) -> Path:

    def git(*args: str) -> None:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    shutil.copytree(Path(__file__).resolve().parents[2] / "scripts" / "docs", tmp_path / "scripts" / "docs")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "page.md").write_text("# Page\n\nRun the tool.\n")
    git("add", ".")
    git("commit", "-q", "-m", "base")
    git("update-ref", "refs/remotes/origin/master", "HEAD")
    return tmp_path


def test_docs_style_check_fails_when_a_page_gains_a_violation(tmp_path: Path) -> None:
    root = _repo_with_docs(tmp_path)
    (root / "docs" / "page.md").write_text("# Page\n\nRun the tool. You shouldn't simply leverage it, etc.\n")
    ok, detail = precheck.docs_style_check(["docs/page.md"], root)
    assert not ok
    assert "docs/page.md" in detail


def test_docs_style_check_passes_a_clean_page_change(tmp_path: Path) -> None:
    root = _repo_with_docs(tmp_path)
    (root / "docs" / "page.md").write_text("# Page\n\nRun the tool. Read the log.\n")
    assert precheck.docs_style_check(["docs/page.md"], root) == (True, "")


def test_docs_style_check_is_skipped_without_a_human_facing_page(tmp_path: Path) -> None:
    root = _repo_with_docs(tmp_path)
    ok, detail = precheck.docs_style_check(["src/mapgen/x.py", "docs/agents/a.md"], root)
    assert ok
    assert detail.startswith("skipped:")


def test_timings_fails_without_pr_and_body_file_and_names_the_option() -> None:
    ok, detail = precheck.timings_result(None, "no open PR yet")
    assert not ok
    assert "BODY=" in detail


def test_timings_fails_for_a_body_file_without_a_timings_section() -> None:
    assert not precheck.timings_result("## Summary\n\nx\n", "")[0]


def test_timings_passes_for_a_body_file_with_a_measured_section() -> None:
    assert precheck.timings_result("## Timings\n\nreset: 3.98 s on 1024 envs\n", "")[0]


def test_timings_is_skipped_when_the_pr_cannot_be_read() -> None:
    ok, detail = precheck.timings_result(None, "could not read the PR (gh pr view failed): x")
    assert ok
    assert detail.startswith("skipped")


def test_pr_body_reads_the_body_file_when_no_pr_is_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "body.md"
    f.write_text("## Timings\n\nrun: 2 s\n")

    class Done:
        returncode = 1
        stdout = ""
        stderr = 'no pull requests found for branch "x"'

    monkeypatch.setattr(precheck.subprocess, "run", lambda *a, **k: Done())
    body, reason = precheck.pr_body(str(f))
    assert body == f.read_text()
    assert reason == ""
    assert precheck.pr_body(None) == (None, "no open PR yet")


def test_unreadable_body_file_fails_the_timings_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Done:
        returncode = 1
        stdout = ""
        stderr = 'no pull requests found for branch "x"'

    monkeypatch.setattr(precheck.subprocess, "run", lambda *a, **k: Done())
    body, reason = precheck.pr_body(str(tmp_path / "typo.md"))
    assert body is None
    ok, detail = precheck.timings_result(body, reason)
    assert not ok
    assert "typo.md" in detail


@pytest.mark.parametrize(("code", "accepted"), [(0, True), (5, True), (1, False), (2, False), (4, False), (-1, False)])
def test_changed_test_run_is_accepted_only_when_it_passed_or_collected_nothing(code: int, accepted: bool) -> None:
    assert precheck.pytest_run_ok(code) == accepted
