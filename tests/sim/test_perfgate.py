"""The perf gate decides from rates built in code."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.sim import perfgate
from mapgen.sim.perfgate import PerfGateError, decide, load_budgets, master_rate, record


def test_a_rate_below_its_budget_fails() -> None:
    (v,) = decide({"a": 99.0}, {"a": 100.0}, {})
    assert not v.passed
    assert "below its budget" in v.failures[0]


def test_a_rate_exactly_at_its_budget_passes() -> None:
    (v,) = decide({"a": 100.0}, {"a": 100.0}, {})
    assert v.passed


def test_a_rate_more_than_a_quarter_below_master_fails() -> None:
    (v,) = decide({"a": 74.9}, {}, {"a": [100.0]})
    assert not v.passed
    assert "below master" in v.failures[0]


def test_a_rate_exactly_a_quarter_below_master_passes() -> None:
    (v,) = decide({"a": 75.0}, {}, {"a": [100.0]})
    assert v.passed


def test_no_master_rate_yet_leaves_only_the_budget() -> None:
    assert decide({"a": 1.0}, {}, {})[0].passed
    assert not decide({"a": 1.0}, {"a": 2.0}, {})[0].passed


def test_a_missing_budget_leaves_only_the_master_comparison() -> None:
    assert decide({"a": 90.0}, {"b": 1e9}, {"a": [100.0]})[0].passed
    assert not decide({"a": 10.0}, {"b": 1e9}, {"a": [100.0]})[0].passed


def test_a_run_below_both_limits_reports_both() -> None:
    (v,) = decide({"a": 10.0}, {"a": 50.0}, {"a": [100.0]})
    assert len(v.failures) == 2


def test_master_is_the_median_of_the_last_five_runs() -> None:
    assert master_rate([1000.0, 1.0, 2.0, 3.0, 4.0, 100.0]) == 3.0
    assert master_rate([]) is None


def test_record_keeps_the_last_five_runs() -> None:
    history: dict[str, list[float]] = {}
    for rate in range(1, 8):
        history = record(history, {"a": float(rate)})
    assert history == {"a": [3.0, 4.0, 5.0, 6.0, 7.0]}


def test_history_survives_a_save_and_a_load(tmp_path: Path) -> None:
    path = tmp_path / "perf" / "history.json"
    perfgate.save_history(path, {"b": [1.0], "a": [2.0, 3.0]})
    assert perfgate.load_history(path) == {"a": [2.0, 3.0], "b": [1.0]}
    assert perfgate.load_history(tmp_path / "none.json") == {}


def test_budgets_load_and_a_missing_file_is_no_budgets(tmp_path: Path) -> None:
    assert load_budgets(tmp_path / "none.json") == {}
    path = tmp_path / "b.json"
    path.write_text('{"schema_version": 1, "budgets": {"a": 5}}')
    assert load_budgets(path) == {"a": 5.0}
    path.write_text('{"schema_version": 1, "budgets": {"a": -1}}')
    with pytest.raises(PerfGateError):
        load_budgets(path)


def _fake_run(monkeypatch: pytest.MonkeyPatch, rate: float) -> None:
    from mapgen.sim import perfbench  # noqa: PLC0415

    monkeypatch.setattr(
        perfbench, "run_all", lambda names=(): [{"name": "a", "unit": "x/s", "rates": [rate], "rate": rate}]
    )


def test_the_perf_command_fails_on_a_rate_below_master_and_saves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    history = tmp_path / "history.json"
    perfgate.save_history(history, {"a": [100.0]})
    _fake_run(monkeypatch, 70.0)
    code = main(["sim", "perf", "--budgets", str(tmp_path / "none.json"), "--history", str(history), "--save-history"])
    assert code == 1
    assert "below master" in capsys.readouterr().err
    assert perfgate.load_history(history) == {"a": [100.0]}


def test_the_perf_command_saves_a_passing_rate_when_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.cli import main  # noqa: PLC0415

    history = tmp_path / "history.json"
    perfgate.save_history(history, {"a": [100.0]})
    _fake_run(monkeypatch, 90.0)
    args = ["sim", "perf", "--budgets", str(tmp_path / "none.json"), "--history", str(history)]
    assert main(args) == 0
    assert perfgate.load_history(history) == {"a": [100.0]}
    assert main([*args, "--save-history"]) == 0
    assert perfgate.load_history(history) == {"a": [100.0, 90.0]}
