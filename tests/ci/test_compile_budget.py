from pathlib import Path

import pytest

from tests import compile_budget, conftest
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


@pytest.fixture
def fresh_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compile_budget, "_hits", 0)
    monkeypatch.setattr(compile_budget, "_counts", {})
    monkeypatch.setattr(compile_budget, "_seconds", {})
    monkeypatch.setattr(compile_budget, "_current_test", "")


def test_a_cache_hit_counts_only_while_a_test_runs(fresh_state: None, monkeypatch: pytest.MonkeyPatch) -> None:
    compile_budget.record_hit()
    assert compile_budget._hits == 0
    monkeypatch.setattr(compile_budget, "_current_test", "t::a")
    compile_budget.record_hit()
    compile_budget.record_hit()
    assert compile_budget._hits == 2


def test_the_jax_cache_hit_and_miss_events_reach_the_counters(
    fresh_state: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compile_budget, "_current_test", "t::a")
    conftest._on_jax_event("/jax/compilation_cache/cache_hits")
    conftest._on_jax_event("/jax/compilation_cache/cache_hits")
    conftest._on_jax_event("/jax/compilation_cache/cache_misses")
    assert compile_budget._hits == 2
    assert compile_budget._counts == {"t::a": 1}


class _Node:
    def __init__(self, output: dict[str, object]) -> None:
        self.workeroutput = output


class _Config:
    def __init__(self, workeroutput: dict[str, object] | None = None) -> None:
        if workeroutput is not None:
            self.workeroutput = workeroutput


class _Session:
    def __init__(self, config: _Config) -> None:
        self.config = config
        self.exitstatus = 0


def test_the_controller_adds_up_the_cache_hits_of_every_worker(fresh_state: None) -> None:
    compile_budget.pytest_testnodedown(_Node({"test_cache_hits": 30}), None)
    compile_budget.pytest_testnodedown(_Node({"test_cache_hits": 12}), None)
    assert compile_budget._hits == 42


def test_a_worker_hands_its_cache_hits_to_the_controller(fresh_state: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compile_budget, "_current_test", "t::a")
    compile_budget.record_hit()
    output: dict[str, object] = {}
    compile_budget.pytest_sessionfinish(_Session(_Config(output)), 0)  # type: ignore[arg-type]
    assert output["test_cache_hits"] == 1


def test_the_controller_saves_the_summed_hits_and_misses_in_the_gate_format(
    fresh_state: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("MAPGEN_STAGE_LABEL", "sim-9")
    monkeypatch.delenv("MAPGEN_COMPILE_BUDGET_PROGRAMS", raising=False)
    compile_budget.pytest_testnodedown(
        _Node({"test_cache_hits": 7, "test_compile_counts": {"a": 2}, "test_compile_seconds": {"a": 1.0}}), None
    )
    compile_budget.pytest_testnodedown(
        _Node({"test_cache_hits": 5, "test_compile_counts": {"b": 1}, "test_compile_seconds": {"b": 1.0}}), None
    )
    compile_budget.pytest_sessionfinish(_Session(_Config()), 0)  # type: ignore[arg-type]
    saved = (tmp_path / "compile-misses" / "sim-9.stats.json").read_text()
    assert saved == '{"hits": 12, "misses": 3}\n'
