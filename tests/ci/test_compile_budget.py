from pathlib import Path

import pytest

from tests import compile_budget
from tests.compile_budget import (
    baseline_is_current,
    load_baseline,
    merge_counts,
    merge_seconds,
    over_budget,
    save_baseline,
    top_lines,
)


def test_top_lines_list_the_slowest_tests_first_and_stop_at_the_count() -> None:
    seconds = {f"t{i}": float(i) for i in range(1, 16)}
    lines = top_lines(seconds)
    assert len(lines) == 10
    assert lines[0].endswith("t15")
    assert lines[-1].endswith("t6")


def test_merge_adds_the_seconds_of_a_worker() -> None:
    total = {"a": 1.0}
    merge_seconds(total, {"a": 2.0, "b": 3.0})
    assert total == {"a": 3.0, "b": 3.0}


def test_budget_allows_exactly_the_limit_and_names_the_test_above_it() -> None:
    baseline = {"a": 5.0, "b": 5.0}
    assert over_budget({"a": 15, "b": 5}, baseline, 10.0) == []
    found = over_budget({"a": 16, "b": 5}, baseline, 10.0)
    assert len(found) == 1
    assert found[0].startswith("a added 11 compiled programs")


def test_a_test_missing_from_the_baseline_passes() -> None:
    assert not over_budget({"new": 500}, {"other": 1.0}, 10.0)


def test_merge_counts_adds_the_counts_of_a_worker() -> None:
    total = {"a": 1}
    merge_counts(total, {"a": 2, "b": 3})
    assert total == {"a": 3, "b": 3}


def test_baseline_round_trips_and_a_missing_or_broken_file_is_empty(tmp_path: Path) -> None:
    path = tmp_path / "x" / "stage.json"
    assert load_baseline(path) == {}
    save_baseline(path, {"b": 2.0, "a": 1.5})
    assert load_baseline(path) == {"a": 1.5, "b": 2.0}
    first = path.read_bytes()
    save_baseline(path, {"a": 1.5, "b": 2.0})
    assert path.read_bytes() == first
    path.write_text("not json")
    assert load_baseline(path) == {}


def test_cache_loads_do_not_count_toward_the_budget_but_misses_do(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compile_budget, "_current_test", "t")
    monkeypatch.setattr(compile_budget, "_counts", {})
    monkeypatch.setattr(compile_budget, "_seconds", {})
    for _ in range(24):
        compile_budget.record(0.01)
    assert compile_budget._counts == {}
    assert compile_budget._seconds["t"] > 0
    compile_budget.record_miss()
    compile_budget.record_miss()
    assert compile_budget._counts == {"t": 2}


def test_counts_from_the_same_commit_are_current() -> None:
    assert baseline_is_current("abc", "abc", None)


def test_counts_are_stale_when_code_changed_since_they_were_saved() -> None:
    assert not baseline_is_current("abc", "def", ["src/mapgen/x.py"])
    assert not baseline_is_current("abc", "def", ["tests/report/test_map3d.py"])
    assert not baseline_is_current("abc", "def", ["uv.lock"])


def test_counts_stay_current_when_only_docs_changed() -> None:
    assert baseline_is_current("abc", "def", ["docs/dev/ci-fast-lane.md"])


def test_counts_with_no_saved_commit_or_unknown_diff_are_stale() -> None:
    assert not baseline_is_current("", "def", [])
    assert not baseline_is_current("abc", "def", None)


def test_a_run_saves_its_cache_hits_and_misses_for_the_memory_gate(tmp_path: Path) -> None:
    path = compile_budget.stats_path(str(tmp_path), "sim-3")
    compile_budget.save_stats(path, 75, 25)
    assert path.read_text() == '{"hits": 75, "misses": 25}\n'
    assert path == tmp_path / "compile-misses" / "sim-3.stats.json"
