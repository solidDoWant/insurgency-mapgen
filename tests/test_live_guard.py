"""The guard in tests/conftest.py: `corpus`, `service` and `real_run` tests run only with MAPGEN_LIVE_TESTS=1."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

TESTS = """
import pytest

@pytest.mark.service
def test_service():
    pass

@pytest.mark.corpus
def test_corpus():
    pass

@pytest.mark.real_run
def test_real_run():
    pass

def test_plain():
    pass
"""


def run(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, value: str | None) -> pytest.RunResult:
    if value is None:
        monkeypatch.delenv("MAPGEN_LIVE_TESTS", raising=False)
    else:
        monkeypatch.setenv("MAPGEN_LIVE_TESTS", value)
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parent.parent))
    pytester.makeconftest("from tests.conftest import pytest_collection_modifyitems  # noqa: F401\n")
    pytester.makepyfile(TESTS)
    # `-m ""` selects every test, as the scoreboard does.
    return pytester.runpytest_subprocess("-m", "", "-p", "no:cacheprovider", "-rs")


@pytest.mark.parametrize("value", [None, "0", "", "true", "yes"])
def test_live_tests_skip_unless_the_variable_is_one(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    result = run(pytester, monkeypatch, value)
    result.assert_outcomes(passed=1, skipped=3)
    result.stdout.fnmatch_lines(["*live test: set MAPGEN_LIVE_TESTS=1*"])


def test_live_tests_run_when_the_variable_is_one(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    run(pytester, monkeypatch, "1").assert_outcomes(passed=4)
