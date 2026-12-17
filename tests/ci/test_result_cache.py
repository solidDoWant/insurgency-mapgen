"""The test-result cache: a test file is skipped only when nothing it can depend on changed."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.ci import result_cache as rc
from tests.ci import select_tests as st
from tests.ci import stage_closure as sc


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    files = {
        "tests/__init__.py": "",
        "tests/conftest.py": "",
        "tests/helper.py": "VALUE = 1\n",
        "tests/other.py": "VALUE = 2\n",
        "tests/test_a.py": "from tests.helper import VALUE\n\ndef test_a():\n    open('tests/data/table.json')\n",
        "tests/test_b.py": "from tests.other import VALUE\n\ndef test_b():\n    pass\n",
        "tests/data/table.json": "{}\n",
        "tests/data/unread.json": "{}\n",
        "uv.lock": "lock 1\n",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    monkeypatch.setattr(sc, "ROOT", tmp_path)
    for cached in (rc._forward, rc._data_files, rc._named_data, rc._digest):
        cached.cache_clear()
    return tmp_path


def _key(repo: Path, test: str) -> str:
    for cached in (rc._forward, rc._data_files, rc._named_data, rc._digest):
        cached.cache_clear()
    return rc.key(test)


def test_the_key_is_the_same_when_nothing_changed(repo: Path) -> None:
    assert _key(repo, "tests/test_a.py") == _key(repo, "tests/test_a.py")


def test_the_key_changes_when_an_imported_file_changes(repo: Path) -> None:
    before = _key(repo, "tests/test_a.py")
    (repo / "tests/helper.py").write_text("VALUE = 3\n")
    assert _key(repo, "tests/test_a.py") != before


def test_the_key_changes_when_a_data_file_the_test_names_changes(repo: Path) -> None:
    before = _key(repo, "tests/test_a.py")
    (repo / "tests/data/table.json").write_text('{"a": 1}\n')
    assert _key(repo, "tests/test_a.py") != before


def test_the_key_changes_when_the_lock_file_changes(repo: Path) -> None:
    before = _key(repo, "tests/test_a.py")
    (repo / "uv.lock").write_text("lock 2\n")
    assert _key(repo, "tests/test_a.py") != before


def test_the_key_ignores_files_the_test_cannot_reach(repo: Path) -> None:
    before = _key(repo, "tests/test_a.py")
    (repo / "tests/other.py").write_text("VALUE = 9\n")
    (repo / "tests/data/unread.json").write_text('{"x": 1}\n')
    assert _key(repo, "tests/test_a.py") == before


def test_a_recorded_test_file_is_skipped_until_its_inputs_change(
    repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    store = tmp_path_factory.mktemp("store")
    both = ["tests/test_a.py", "tests/test_b.py"]
    assert rc.filter_passed(store, both) == (both, 0)
    rc._digest.cache_clear()
    rc.record(store, ["tests/test_a.py"])
    assert rc.filter_passed(store, both) == (["tests/test_b.py"], 1)
    (repo / "tests/helper.py").write_text("VALUE = 4\n")
    rc._digest.cache_clear()
    assert rc.filter_passed(store, both) == (both, 0)


def test_a_folder_entry_stands_for_the_test_files_under_it(
    repo: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    assert rc.filter_passed(tmp_path_factory.mktemp("store"), ["tests"])[0] == ["tests/test_a.py", "tests/test_b.py"]


def test_unit_tests_leave_out_the_files_with_their_own_stage() -> None:
    files = rc.unit_tests()
    assert "tests/ci/test_result_cache.py" in files
    assert not [
        f
        for f in files
        if (f.startswith("tests/sim/") and f != "tests/sim/test_metric_help.py")
        or f == "tests/generate/test_solvers.py"
    ]
    assert not [f for f in files if f.startswith("tests/smoke/")]
    assert set(files) >= {f for f in st.affected(["src/mapgen/analyze/doors.py"]) if f.endswith(".py")}


def test_inputs_lists_the_closure_the_named_data_and_the_lock_file_of_another_checkout(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    try:
        assert rc.main(["inputs", str(repo), "tests/test_a.py", "tests/gone.py"]) == 0
    finally:
        for cached in (rc._forward, rc._data_files, rc._named_data, rc._digest):
            cached.cache_clear()
    found = json.loads(capsys.readouterr().out)
    assert found == {
        "tests/test_a.py": sorted(
            [
                "tests/__init__.py",
                "tests/conftest.py",
                "tests/data/table.json",
                "tests/helper.py",
                "tests/test_a.py",
                "uv.lock",
            ]
        )
    }


@pytest.mark.parametrize(("limit", "expected"), [(None, "4"), ("2", "2"), ("1", "1")])
def test_the_workers_command_honours_the_worker_limit_of_the_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], limit: str | None, expected: str
) -> None:
    # Enough tests that, without a limit, the command asks for the most workers.
    monkeypatch.setattr(st, "count_tests", lambda entries: 5000)
    if limit is None:
        monkeypatch.delenv("MAPGEN_MAX_PYTEST_WORKERS", raising=False)
    else:
        monkeypatch.setenv("MAPGEN_MAX_PYTEST_WORKERS", limit)
    rc.main(["workers", "tests/ci"])
    assert capsys.readouterr().out.strip() == expected


def test_the_key_changes_when_a_page_the_test_names_changes(repo: Path) -> None:
    (repo / "docs").mkdir()
    (repo / "docs/page.md").write_text("one\n")
    (repo / "docs/unread.md").write_text("one\n")
    (repo / "tests/test_a.py").write_text("def test_a():\n    open('docs/page.md')\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    before = _key(repo, "tests/test_a.py")
    (repo / "docs/unread.md").write_text("two\n")
    assert _key(repo, "tests/test_a.py") == before
    (repo / "docs/page.md").write_text("two\n")
    assert _key(repo, "tests/test_a.py") != before


def test_after_a_failing_run_the_files_without_a_failed_test_are_the_passed_ones() -> None:
    lines = ["FAILED tests/test_a.py::test_x[1-2]", "ERROR tests/test_a.py::test_y", ""]
    assert rc.passed_files(["tests/test_a.py", "tests/test_b.py"], lines) == ["tests/test_b.py"]


def test_a_failure_outside_the_selected_files_or_no_failed_line_saves_nothing() -> None:
    assert rc.passed_files(["tests/test_a.py", "tests/test_b.py"], ["ERROR tests/conftest.py"]) is None
    assert rc.passed_files(["tests/test_a.py"], []) is None


def _cached_tests(tmp_path: Path, pytest_status: str, save: bool) -> list[str]:
    """Runs scripts/ci/cached-tests.sh with a `make` whose pytest fails one of two files; returns the result-cache
    commands it ran."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    calls = tmp_path / "calls"
    calls.touch()
    fakes = {
        "uv": f'echo "{tmp_path}"',
        "python3": f"""echo "$*" >>"{calls}"
case "$*" in *filter*) shift 4; printf "%s\\n" "$@" ;; *workers*) echo 1 ;; esac""",
        "make": f"""echo "FAILED tests/test_a.py::test_x" >>"$MAPGEN_FAILED_TESTS_FILE"
[ -z "{pytest_status}" ] || echo "{pytest_status}" >"$MAPGEN_PYTEST_EXIT_FILE"
exit 2""",
    }
    for name, body in fakes.items():
        (bin_dir / name).write_text(f"#!/bin/sh\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("MAPGEN_FAILED_TESTS_FILE", "MAPGEN_SAVE_TEST_RESULTS")}
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    if save:
        env["MAPGEN_SAVE_TEST_RESULTS"] = "1"
    script = sc.ROOT / "scripts/ci/cached-tests.sh"
    result = subprocess.run(
        [str(script), "tests/test_a.py", "tests/test_b.py"], check=False, env=env, capture_output=True, text=True
    )
    assert result.returncode == 2, result.stderr
    return [line for line in calls.read_text().splitlines() if "record" in line]


def test_a_master_run_with_a_failed_test_saves_the_files_that_passed(tmp_path: Path) -> None:
    (record,) = _cached_tests(tmp_path, "1", save=True)
    assert record.startswith("-m tests.ci.result_cache record-passed ")
    assert record.endswith(" tests/test_a.py tests/test_b.py")


def test_an_interrupted_session_or_a_pull_request_saves_nothing(tmp_path: Path) -> None:
    assert _cached_tests(tmp_path / "interrupted", "2", save=True) == []
    assert _cached_tests(tmp_path / "killed", "", save=True) == []
    assert _cached_tests(tmp_path / "pull-request", "1", save=False) == []
