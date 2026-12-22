import json
import re
import shutil
from pathlib import Path

import pytest

from mapgen.report import live, site

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"
STAGE = "level1-skill-choice"
PAGE = f"stage-{site.slug(STAGE)}.html"


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    shutil.copytree(FIXTURE, run)
    return run


def _set_best(folder: Path, step: int | None, state: str = "training", stage: str = STAGE) -> None:
    doc = json.loads((folder / "stages.json").read_text(encoding="utf-8"))
    entry = doc["stages"][stage]
    entry["state"] = state
    if step is None:
        entry.pop("best_checkpoint", None)
    else:
        entry["best_checkpoint"] = step
    (folder / "stages.json").write_text(json.dumps(doc), encoding="utf-8")


def _marked_rows(html: str) -> list[str]:
    section = html[html.index('class="replays"') :]
    return re.findall(r'<li class="best"[^>]*>.*?checkpoint (\d+)', section)


def test_only_the_best_checkpoint_row_carries_the_badge(folder: Path) -> None:
    _set_best(folder, 4000)
    html = live.render_pages(folder)[PAGE]
    assert _marked_rows(html) == ["4000"]
    assert html.count("best so far") == 1
    assert 'href="#best-replays"' in html


def test_the_badge_follows_the_best_checkpoint_when_stages_json_changes(folder: Path) -> None:
    _set_best(folder, 4000)
    before = live.render_pages(folder)[PAGE]
    _set_best(folder, 3500)
    after = live.render_pages(folder)[PAGE]
    assert _marked_rows(before) == ["4000"]
    assert _marked_rows(after) == ["3500"]
    assert live.progress(folder, 0.0)["revision"] != ""


def test_a_finished_stage_says_handed_on_and_a_failed_one_says_failed_at_best(folder: Path) -> None:
    _set_best(folder, 4000, "passed")
    assert "handed on" in live.render_pages(folder)[PAGE]
    _set_best(folder, 4000, "failed")
    page = live.render_pages(folder)[PAGE]
    assert "failed at best" in page
    assert "best so far" not in page


def test_checkpoints_page_marks_the_best_card_only(folder: Path) -> None:
    _set_best(folder, 4000)
    html = live.render_pages(folder)["checkpoints.html"]
    assert html.count("badge best") == 2  # in the table and on the card
    assert re.findall(r'data-row="(\d+)">(?:(?!</tr>).)*badge best', html) == ["4000"]
    assert re.search(r'class="ckpt best" id="ckpt-4000"', html)


def test_no_badge_or_jump_link_without_a_recorded_best(folder: Path) -> None:
    _set_best(folder, None)
    html = live.render_pages(folder)[PAGE]
    assert "badge best" not in html
    assert "best-replays" not in html


def test_the_badge_tooltip_says_why_it_is_best(folder: Path) -> None:
    _set_best(folder, 4000)
    html = live.render_pages(folder)[PAGE]
    assert re.search(r'class="badge best" title="Best on [^"]+first exam', html)
