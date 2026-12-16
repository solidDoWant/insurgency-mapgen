"""The precheck's PR body check: a `Refs` body that undoes nothing and has no operator step is flagged."""

import importlib.util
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
