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
