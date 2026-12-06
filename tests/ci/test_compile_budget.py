from pathlib import Path

from tests.compile_budget import load_baseline, merge_seconds, over_budget, save_baseline, top_lines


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
    assert over_budget({"a": 25.0, "b": 5.0}, baseline, 20.0) == []
    found = over_budget({"a": 25.1, "b": 5.0}, baseline, 20.0)
    assert len(found) == 1
    assert found[0].startswith("a added 20.1 s")


def test_a_test_missing_from_the_baseline_counts_from_zero() -> None:
    assert over_budget({"new": 20.5}, {}, 20.0)
    assert not over_budget({"new": 20.0}, {}, 20.0)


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
