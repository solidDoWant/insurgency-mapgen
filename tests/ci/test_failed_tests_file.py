"""The test session writes the IDs of failing tests to the file the CI stage wrapper repeats last."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"
PLUGIN = "\n".join(line for line in CONFTEST.read_text().split("FAILED_TESTS_FILE_ENV =", 1)[1].splitlines())


def run_session(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch, *args: str) -> Path:
    path = pytester.path / "failed.txt"
    monkeypatch.setenv("MAPGEN_FAILED_TESTS_FILE", str(path))
    pytester.makeconftest("import os\nfrom pathlib import Path\nimport pytest\nFAILED_TESTS_FILE_ENV =" + PLUGIN)
    pytester.makepyfile(
        test_sample="""
        import pytest

        @pytest.fixture
        def broken():
            raise RuntimeError("setup")

        def test_passes():
            pass

        def test_fails():
            assert 1 == 2

        def test_errors(broken):
            pass
        """
    )
    pytester.runpytest_subprocess(*args)
    return path


def test_failing_and_erroring_tests_are_written_with_their_node_ids(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = run_session(pytester, monkeypatch)
    assert path.read_text().splitlines() == [
        "FAILED test_sample.py::test_fails",
        "ERROR test_sample.py::test_errors",
    ]


def test_nothing_is_written_when_every_test_passes(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    path = run_session(pytester, monkeypatch, "-k", "test_passes")
    assert not path.exists()


def test_failure_is_written_before_the_session_finishes(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = pytester.path / "failed.txt"
    monkeypatch.setenv("MAPGEN_FAILED_TESTS_FILE", str(path))
    pytester.makeconftest("import os\nfrom pathlib import Path\nimport pytest\nFAILED_TESTS_FILE_ENV =" + PLUGIN)
    pytester.makepyfile(
        test_sample=f"""
        from pathlib import Path

        def test_fails():
            assert 1 == 2

        def test_sees_the_line_while_running():
            assert Path({str(path)!r}).read_text() == "FAILED test_sample.py::test_fails\\n"
        """
    )
    result = pytester.runpytest_subprocess("-p", "no:randomly")
    result.assert_outcomes(passed=1, failed=1)


def test_every_report_duration_is_written_before_the_session_finishes(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = pytester.path / "times.txt"
    monkeypatch.setenv("MAPGEN_TEST_TIMES_FILE", str(path))
    pytester.makeconftest("import os\nfrom pathlib import Path\nimport pytest\nFAILED_TESTS_FILE_ENV =" + PLUGIN)
    pytester.makepyfile(
        test_sample=f"""
        from pathlib import Path

        def test_a():
            pass

        def test_sees_the_first_test_while_running():
            assert "test_sample.py::test_a" in Path({str(path)!r}).read_text()
        """
    )
    result = pytester.runpytest_subprocess("-p", "no:randomly")
    result.assert_outcomes(passed=2)
    lines = path.read_text().splitlines()
    assert {line.split(" ", 1)[1] for line in lines} == {
        "test_sample.py::test_a",
        "test_sample.py::test_sees_the_first_test_while_running",
    }
    assert len(lines) == 6  # setup, call and teardown of each test


def test_the_session_writes_its_exit_status(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1 (some tests failed, every test ran) lets the CI save the files that passed.
    status = pytester.path / "status.txt"
    monkeypatch.setenv("MAPGEN_PYTEST_EXIT_FILE", str(status))
    run_session(pytester, monkeypatch)
    assert status.read_text() == "1\n"
    run_session(pytester, monkeypatch, "-k", "test_passes")
    assert status.read_text() == "0\n"
