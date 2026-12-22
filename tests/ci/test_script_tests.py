"""The `scripts` stage: one list of script tests, and the ones a pull request runs."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.ci import result_cache as rc
from tests.ci import select_tests as st
from tests.ci import stage_closure as sc


def _planned(directory: Path, changed: list[str]) -> list[str]:
    st.write_plan(directory, changed)
    return (directory / "scripts").read_text().splitlines()


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout with two listed script tests, `one` and `two`."""
    files = {
        "Makefile": "SCRIPT_TESTS := scripts/a/one_test.py scripts/two_test.sh\n",
        "scripts/a/one_test.py": "import helper\n",
        "scripts/a/helper.py": "import deeper\n",
        "scripts/a/deeper.py": "",
        "scripts/two_test.sh": "./scripts/two.sh\n# unlike one_test.py\n",
        "scripts/two.sh": "",
        "scripts/unnamed.sh": "",
    }
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setattr(sc, "ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("changed", "test"),
    [
        ("scripts/agents/pytest-remote.sh", "scripts/agents/pytest-remote_test.sh"),
        ("scripts/agents/pytest-remote_test.sh", "scripts/agents/pytest-remote_test.sh"),
        ("scripts/agents/scheduler.py", "scripts/agents/scheduler_test.py"),
        ("scripts/agents/master_guard.py", "scripts/agents/scheduler_test.py"),
        ("scripts/ci/git-fetch-retry.sh", "scripts/ci/git-fetch-retry_test.py"),
    ],
)
def test_a_pull_request_that_changes_a_script_runs_its_test(changed: str, test: str, tmp_path: Path) -> None:
    assert test in _planned(tmp_path, [changed])


def test_a_change_under_src_selects_only_the_script_tests_that_import_it() -> None:
    # The late check test hashes its plugin with the gate's own code.
    late, imported = "scripts/agents/late_checks_test.py", "src/mapgen/build/plugin_source.py"
    assert st.script_tests([imported]) == [late]
    packages = {imported, "src/mapgen/__init__.py", "src/mapgen/build/__init__.py"}
    sources = {str(p.relative_to(sc.ROOT)) for p in (sc.ROOT / "src").rglob("*") if p.is_file()}
    # A source file that shares its name with a script is not that script.
    assert st.script_tests([*sorted(sources - packages), "src/mapgen/scheduler.py"]) == []


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("scripts/a/one_test.py", ["scripts/a/one_test.py"]),
        ("scripts/a/helper.py", ["scripts/a/one_test.py"]),
        ("scripts/a/deeper.py", ["scripts/a/one_test.py"]),
        ("scripts/two.sh", ["scripts/two_test.sh"]),
        ("scripts/unnamed.sh", []),
        ("src/two.sh", []),
    ],
)
def test_a_script_test_runs_when_it_changed_or_imports_or_names_a_changed_script(
    checkout: Path, changed: str, expected: list[str]
) -> None:
    assert st.script_tests([changed]) == expected


def test_a_deleted_script_selects_the_test_that_names_it(checkout: Path) -> None:
    (checkout / "scripts/two.sh").unlink()
    assert st.script_tests(["scripts/two.sh"]) == ["scripts/two_test.sh"]


def test_a_deleted_test_that_is_still_listed_does_not_break_the_plan(checkout: Path) -> None:
    (checkout / "scripts/two_test.sh").unlink()
    assert st.script_tests(["scripts/two_test.sh"]) == []


def test_every_script_test_is_in_the_makefile_list() -> None:
    listed = sc.makefile_tests("SCRIPT_TESTS")
    found = st.script_test_files()
    missing = sorted(set(found) - set(listed))
    assert not missing, f"add to SCRIPT_TESTS in the Makefile: {', '.join(missing)}"
    assert sorted(listed) == found


def test_an_unlisted_script_test_is_found_in_any_folder(checkout: Path) -> None:
    new = ["scripts/deep/er/new_test.rb", "scripts/new_test.sh"]
    for name in [*new, "scripts/a/__pycache__/one_test.cpython-312.pyc"]:
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        (checkout / name).write_text("")
    assert sorted(set(st.script_test_files()) - set(sc.makefile_tests("SCRIPT_TESTS"))) == new


def test_every_script_test_can_be_run_as_a_program() -> None:
    assert [f for f in st.script_test_files() if not os.access(sc.ROOT / f, os.X_OK)] == []


def test_the_result_cache_runs_these_tests_again_when_a_script_test_is_added() -> None:
    # A pull request that adds a script test changes no file these tests import.
    this = str(Path(__file__).relative_to(sc.ROOT))
    assert set(st.script_test_files()) <= rc.inputs(this)


def _run_script_tests(folder: Path, sources: dict[str, str], **env: str) -> subprocess.CompletedProcess[str]:
    """Runs scripts/ci/run-script-tests.sh of a checkout in `folder` that holds only these test files."""
    for name in ("scripts/ci/run-script-tests.sh", "scripts/ci/timed.sh"):
        sources = {**sources, name: (sc.ROOT / name).read_text()}
    for name, text in sources.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
    tests = [f for f in sources if "_test." in f]
    return subprocess.run(
        ["./scripts/ci/run-script-tests.sh", *tests],
        cwd=folder,
        env={**os.environ, **env},
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )


SLOW = ["scripts/agents/scheduler_test.py", "scripts/agents/wait-ci_test.sh", "scripts/ci/memory-gate_test.py"]


def test_the_slow_script_tests_run_at_the_same_time_as_the_rest(tmp_path: Path) -> None:
    # Each slow file waits for the last quick one, which a run one after another would never reach.
    waits = "#!/bin/sh\nuntil [ -e quick-done ]; do sleep 0.1; done\n"
    done = _run_script_tests(
        tmp_path,
        {**dict.fromkeys(SLOW, waits), "scripts/quick_test.sh": "#!/bin/sh\ntouch quick-done\n"},
        SCRIPT_TEST_TIMEOUT="15",
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert all(Path(f).name in done.stdout for f in [*SLOW, "quick_test.sh"])


@pytest.mark.parametrize("failing", [SLOW[0], "scripts/quick_test.sh"])
def test_a_failing_script_test_fails_the_run_and_the_others_still_run(tmp_path: Path, failing: str) -> None:
    names = [SLOW[0], "scripts/quick_test.sh", "scripts/last_test.sh"]
    sources = {f: f"#!/bin/sh\necho RAN {f}\nexit {int(f == failing)}\n" for f in names}
    done = _run_script_tests(tmp_path, sources)
    assert done.returncode == 1
    assert all(f"RAN {f}" in done.stdout for f in names)


@pytest.mark.parametrize("hanging", [SLOW[0], "scripts/quick_test.sh"])
def test_a_script_test_past_its_time_limit_fails_the_run(tmp_path: Path, hanging: str) -> None:
    done = _run_script_tests(tmp_path, {hanging: "#!/bin/sh\nexec sleep 30\n"}, SCRIPT_TEST_TIMEOUT="1")
    assert done.returncode == 1
    assert f"{Path(hanging).name} was stopped by its time limit" in done.stderr
