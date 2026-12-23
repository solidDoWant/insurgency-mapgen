"""The release of compiled JAX loops after a test that leaves the process over the limit (tests/conftest.py)."""

import pytest

from tests import conftest


@pytest.fixture
def released(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Fake memory and release: the list records one entry per release; set `memory` to the RSS readings."""
    calls: list[int] = []
    monkeypatch.setattr(conftest, "_release_compiled_loops", lambda: calls.append(1))
    monkeypatch.setitem(conftest._release_armed, "armed", True)
    monkeypatch.setattr(conftest, "RELEASE_OVER_MIB", 1000)
    return calls


def _memory(monkeypatch: pytest.MonkeyPatch, *readings: int) -> None:
    values = iter(readings)
    monkeypatch.setattr(conftest, "_resident_mib", lambda: next(values))


def test_a_process_over_the_limit_releases_its_loops(monkeypatch: pytest.MonkeyPatch, released: list[int]) -> None:
    # Before, after it handed its freed memory back, after the release.
    _memory(monkeypatch, 1500, 1400, 600)
    assert conftest.release_if_over_limit()
    assert released == [1]


def test_a_process_whose_freed_memory_brings_it_under_the_limit_keeps_its_loops(
    monkeypatch: pytest.MonkeyPatch, released: list[int]
) -> None:
    trims: list[int] = []
    monkeypatch.setattr(conftest, "trim_heap", lambda: trims.append(1))
    _memory(monkeypatch, 1500, 900, 1500, 1200, 600)
    assert not conftest.release_if_over_limit()
    assert (trims, released) == ([1], [])
    # The next one over the limit that stays over it still releases.
    assert conftest.release_if_over_limit()
    assert released == [1]


def test_a_process_under_the_limit_keeps_its_loops(monkeypatch: pytest.MonkeyPatch, released: list[int]) -> None:
    _memory(monkeypatch, 900)
    assert not conftest.release_if_over_limit()
    assert released == []


def test_a_limit_of_0_turns_the_release_off(monkeypatch: pytest.MonkeyPatch, released: list[int]) -> None:
    monkeypatch.setattr(conftest, "RELEASE_OVER_MIB", conftest.release_limit("0"))
    _memory(monkeypatch, 5000)
    assert not conftest.release_if_over_limit()
    assert released == []


def test_a_release_that_leaves_the_process_over_the_limit_waits_until_it_drops_under_it(
    monkeypatch: pytest.MonkeyPatch, released: list[int]
) -> None:
    # Over, still over after the trim and after the release; then over twice (no trim, no release), under once, over
    # again (trim and release).
    _memory(monkeypatch, 1500, 1450, 1200, 1300, 1400, 900, 1500, 1450, 700)
    results = [conftest.release_if_over_limit() for _ in range(5)]
    assert results == [True, False, False, False, True]
    assert released == [1, 1]


def test_each_release_is_logged(
    monkeypatch: pytest.MonkeyPatch, released: list[int], caplog: pytest.LogCaptureFixture
) -> None:
    _memory(monkeypatch, 1600, 1500, 600)
    conftest.release_if_over_limit()
    assert "1500 MiB -> 600 MiB (limit 1000 MiB)" in caplog.text


def test_the_limit_comes_from_the_environment_variable() -> None:
    assert conftest.release_limit("2048") == 2048
    assert conftest.release_limit("0") == 0
    assert conftest.release_limit(None) == conftest.DEFAULT_RELEASE_OVER_MIB


def test_a_limit_that_is_not_a_whole_number_falls_back_to_the_default_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="not a whole number"):
        assert conftest.release_limit("1.5GiB") == conftest.DEFAULT_RELEASE_OVER_MIB
