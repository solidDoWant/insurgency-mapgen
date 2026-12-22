"""Regression marks: each belongs to one metric of one stage, and they point the way the metric gets worse."""

import html
import json
import re
from pathlib import Path

import pytest

from mapgen.report import site
from mapgen.report.site_charts import Series, line_chart

FIXTURE = Path(__file__).parents[1] / "fixtures" / "synthetic_run"


def test_a_fall_in_a_higher_is_better_metric_is_a_regression_and_a_rise_is_not() -> None:
    assert [r[0] for r in site.regressions_of([(1, 0.8), (2, 0.6)], "higher")] == [2]
    assert site.regressions_of([(1, 0.6), (2, 0.8)], "higher") == []


def test_a_rise_in_a_lower_is_better_metric_is_a_regression_and_a_fall_is_not() -> None:
    assert [r[0] for r in site.regressions_of([(1, 0.2), (2, 0.5)], "lower")] == [2]
    assert site.regressions_of([(1, 0.5), (2, 0.2), (3, 0.0), (4, 0.0)], "lower") == []


def test_a_regression_names_the_best_checkpoint_it_is_measured_against() -> None:
    found = site.regressions_of([(1, 0.5), (2, 0.9), (3, 0.6)], "higher")
    assert found == [(3, 0.6, 2, 0.9)]


def test_a_change_inside_the_five_percent_band_is_not_a_regression() -> None:
    assert site.regressions_of([(1, 1.0), (2, 0.96)], "higher") == []
    assert site.regressions_of([(1, 1.0), (2, 0.94)], "higher") != []


def test_a_flat_line_with_noise_is_not_called_getting_worse() -> None:
    noisy = [0.8015, 0.8005, 0.8025, 0.8010, 0.8008, 0.8012]
    assert site._trend(noisy, "higher") == "has levelled off"
    assert site._trend([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], "higher") == "is getting worse"
    assert site._trend([0.9, 0.8, 0.7, 0.6, 0.5, 0.4], "lower") == "is still improving"


def test_a_chart_marks_carry_what_regressed_and_against_which_checkpoint() -> None:
    chart = line_chart("c", [Series("train", ((1.0, 1.0), (2.0, 0.5)), bad=((2.0, "Reach rate is 0.5"),))], [])
    attr = re.search(r'data-regress="([^"]*)"', chart)
    assert attr is not None
    assert json.loads(attr.group(1).replace("&quot;", '"')) == [{"x": 2.0, "text": "Reach rate is 0.5"}]


@pytest.fixture(scope="module")
def pages(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    out = tmp_path_factory.mktemp("site")
    site.write_site(FIXTURE, out)
    return {p.name: p.read_text(encoding="utf-8") for p in out.glob("stage-*.html")}


def test_a_chart_draws_only_the_marks_of_its_own_metric_and_stage(pages: dict[str, str]) -> None:
    seen = 0
    for name, page in pages.items():
        for figure in re.findall(r'<figure class="chart"[^>]*data-regress="[^"]*".*?</figcaption>', page, re.S):
            marks = json.loads(html.unescape(re.search(r'data-regress="([^"]*)"', figure).group(1)))  # ty: ignore[missing-union-attribute]
            caption = re.search(r"<figcaption>(.*?)</figcaption>", figure).group(1)  # ty: ignore[missing-union-attribute]
            label = html.unescape(caption).split(" is ")[0].split(":")[0]
            for mark in marks:
                seen += 1
                assert mark["text"].startswith(label), (name, label, mark)
                assert f"at step {int(mark['x'])}" in mark["text"]
    assert seen > 0
    # the regression is in the skill-choice stage only
    for name, page in pages.items():
        if "skill-choice" not in name:
            assert "data-regress=" not in page, name
