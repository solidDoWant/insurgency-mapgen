"""The stage page shows each range bucket with its episode count."""

from typing import Any

from mapgen.report import site


def _exam(**policy: float) -> dict[str, Any]:
    return {"holdout": {"policy": policy, "scripted": {"episodes_close": 3.0, "hit_rate_close": 0.5}}}


def test_the_range_table_shows_each_bucket_with_its_count_and_marks_the_unmeasured() -> None:
    html = site._ranges(
        _exam(
            episodes_close=8.0,
            hit_rate_close=0.25,
            time_to_first_hit_close=1.5,
            episodes_mid=0.0,
            episodes_long=2.0,
            hit_rate_long=0.0,
        )
    )
    close = next(r for r in html.split("<tr>") if r.startswith("<td>close") and "policy" in r)
    assert '<td class="num">8</td>' in close
    assert "25.0%" in close
    assert "not measured" in close  # no reach rate for close
    mid = next(r for r in html.split("<tr>") if r.startswith("<td>mid"))
    assert '<td class="num">0</td>' in mid
    assert "0.0%" not in mid
    assert mid.count("not measured") == 3
    long = next(r for r in html.split("<tr>") if r.startswith("<td>long"))
    assert "0.0%" in long  # a measured 0 stays 0


def test_the_range_table_is_byte_identical_across_renders_and_empty_without_ranges() -> None:
    exam = _exam(episodes_close=4.0, hit_rate_close=0.5)
    assert site._ranges(exam) == site._ranges(exam)
    assert site._ranges({"holdout": {"policy": {"return": 1.0}}}) == ""
