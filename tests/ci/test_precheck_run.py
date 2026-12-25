"""`precheck.py` in a small repository: the order of its checks, and which test files it does not run again."""

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.ci import passed_store as ps

ROOT = Path(__file__).resolve().parents[2]
LOG = "import os\n\nwith open(os.environ['RAN'], 'a') as log:\n    log.write('{name}\\n')\n"
FILES = {
    ".gitignore": ".venv/\n__pycache__/\nignored.json\n",
    ".venv/pyvenv.cfg": "home = /usr\nversion_info = 3.12.1\n",
    "Makefile": "SIM_TESTS := tests/sim\n",
    "uv.lock": "lock 1\n",
    "docs/page.md": "one\n",
    "docs/other.md": "one\n",
    "src/mapgen/__init__.py": "",
    "src/mapgen/deep.py": "VALUE = 1\n",
    "src/mapgen/middle.py": "from mapgen.deep import VALUE\n",
    "src/mapgen/unnamed.json": "{}\n",
    "tests/__init__.py": "",
    "tests/conftest.py": "",
    "tests/helper.py": "from mapgen.middle import VALUE\n",
    "tests/data/table.json": "{}\n",
    "tests/paused_model_tests.txt": "",
    "tests/sim/test_model_versions.py": "def test_versions():\n    pass\n",
}
TEST_A = (
    "from pathlib import Path\n\nfrom tests.helper import VALUE\nfrom tests.test_shared import SHARED\n"
    + LOG.format(name="a")
    + "\n\ndef test_a():\n    assert VALUE and SHARED\n    assert Path('tests/data/table.json').exists()\n"
    "    assert Path('docs/page.md').exists()\n"
)


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root / "repo"
        self.store = root / "store"
        self.ran_log = root / "ran"
        self.bin = root / "bin"
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("MAPGEN_", "PYTEST_", "GIT_"))}
        self.env |= {
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "PRECHECK_STORE": str(self.store),
            "RAN": str(self.ran_log),
        }
        for name, text in FILES.items():
            self.write(name, text)
        shutil.copytree(ROOT / "scripts" / "docs", self.root / "scripts" / "docs")
        (self.root / "scripts" / "agents").mkdir()
        shutil.copy(ROOT / "scripts" / "agents" / "precheck.py", self.root / "scripts" / "agents")
        (self.root / "tests" / "ci").mkdir()
        for name in ("passed_store.py", "result_cache.py", "select_tests.py", "stage_closure.py", "sim_groups.py"):
            shutil.copy(ROOT / "tests" / "ci" / name, self.root / "tests" / "ci" / name)
        self.script(
            self.root / "scripts/agents/pytest-capped.sh",
            f'PYTHONPATH=src exec "{sys.executable}" -m pytest -p no:cacheprovider -m "not corpus" ${{EXTRA:-}} "$@"',
        )
        self.script(self.bin / "uv", '[ ! -e "$RAN.uv-fails" ] || { echo no; exit 1; }')
        self.script(self.bin / "gh", "echo 'no pull requests found' >&2; exit 1")
        self.git("init", "-q")
        self.commit()
        self.git("update-ref", "refs/remotes/origin/master", "HEAD")
        self.write("tests/test_shared.py", "SHARED = 1\n" + LOG.format(name="shared") + "\n\ndef test_s():\n    pass\n")
        self.write("tests/test_a.py", TEST_A)

    def write(self, name: str, text: str) -> None:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def script(self, path: Path, body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=self.root, check=True, env=self.env
        )

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "x")

    def precheck(self, *args: str, **env: str) -> tuple[int, str]:
        done = subprocess.run(
            [sys.executable, "scripts/agents/precheck.py", *args],
            cwd=self.root,
            check=False,
            env=self.env | env,
            capture_output=True,
            text=True,
        )
        return done.returncode, done.stdout + done.stderr

    def runs_a(self, *args: str, **env: str) -> bool:
        """Runs the changed test files; whether `test_a.py` really ran."""
        self.ran_log.write_text("")
        code, out = self.precheck("--only", "tests", *args, **env)
        assert code == 0, out
        ran = "a" in self.ran_log.read_text().split()
        # test_a.py also counts as passed, by name, when it did not run.
        assert ("tests/test_a.py" in out) is not ran, out
        return ran


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def test_a_file_that_passed_does_not_run_again_after_a_commit(repo: Repo) -> None:
    assert repo.runs_a()
    assert not repo.runs_a()
    repo.commit()
    assert not repo.runs_a()


def _append(name: str) -> Callable[[Repo], None]:
    def change(repo: Repo) -> None:
        path = repo.root / name
        path.write_text(path.read_text() + "\n")

    return change


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_append("tests/test_a.py"), id="the test file"),
        pytest.param(_append("src/mapgen/deep.py"), id="a module imported indirectly"),
        pytest.param(_append("tests/data/table.json"), id="a data file the test names"),
        pytest.param(_append("tests/test_shared.py"), id="another test file it imports"),
        pytest.param(_append("docs/page.md"), id="a page the test names"),
        pytest.param(_append("src/mapgen/unnamed.json"), id="a file that no source names"),
        pytest.param(_append("uv.lock"), id="the lock file"),
        pytest.param(_append(".venv/pyvenv.cfg"), id="nothing that counts in the environment"),
        pytest.param(lambda r: r.write(".venv/pyvenv.cfg", "version_info = 3.12.2\n"), id="the interpreter"),
        pytest.param(lambda r: r.write("src/mapgen/new.json", "{}"), id="a new untracked file"),
        pytest.param(lambda r: (r.root / "src/mapgen/unnamed.json").unlink(), id="a deleted file"),
        pytest.param(lambda r: (r.root / "src/mapgen/deep.py").chmod(0o755), id="a file mode"),
    ],
)
def test_an_uncommitted_change_to_an_input_runs_the_file_again(
    repo: Repo, change: Callable[[Repo], None], request: pytest.FixtureRequest
) -> None:
    repo.commit()
    assert repo.runs_a()
    change(repo)
    counts = "nothing that counts" not in request.node.name
    assert repo.runs_a() is counts


def test_a_change_to_a_page_or_test_file_the_test_does_not_use_does_not_run_it_again(repo: Repo) -> None:
    repo.write("tests/test_b.py", "def test_b():\n    pass\n")
    assert repo.runs_a()
    repo.write("docs/other.md", "two\n")
    repo.write("tests/test_b.py", "def test_b():\n    assert True\n")
    assert not repo.runs_a()


def test_a_variable_the_simulator_reads_is_an_input_and_the_compile_cache_folder_is_not(repo: Repo) -> None:
    assert repo.runs_a()
    assert not repo.runs_a(JAX_COMPILATION_CACHE_DIR="/elsewhere", PYTHONHASHSEED="0")
    assert repo.runs_a(XLA_FLAGS="--xla_other")


def test_fresh_and_an_empty_store_setting_ignore_the_records(repo: Repo) -> None:
    assert repo.runs_a()
    assert repo.runs_a("--fresh")
    assert repo.runs_a(PRECHECK_STORE="")
    assert not repo.runs_a()


def test_an_old_record_runs_the_file_again_and_goes_away(repo: Repo) -> None:
    assert repo.runs_a()
    unrelated = repo.store / "0123"
    unrelated.write_text("{}")
    old = time.time() - ps.MAX_AGE_SECONDS - 1
    for path in repo.store.iterdir():
        os.utime(path, (old, old))
    assert repo.runs_a()
    assert not unrelated.exists()
    assert not repo.runs_a()


def test_a_damaged_record_is_no_pass(repo: Repo) -> None:
    assert repo.runs_a()
    for path in repo.store.iterdir():
        path.write_text("")
    assert repo.runs_a()


@pytest.mark.parametrize(
    "extra",
    [
        "import pytest\n\n\n@pytest.mark.skip\ndef test_more():\n    pass\n",
        "import pytest\n\n\n@pytest.mark.xfail\ndef test_more():\n    raise ValueError\n",
        "import pytest\n\n\n@pytest.mark.corpus\ndef test_more():\n    pass\n",
        "ELSEWHERE = '/workspace/ref'\n",
        "KEPT_OUT_OF_GIT = 'ignored.json'\nfrom tests import ignored\n",
    ],
    ids=["skipped", "expected failure", "deselected", "reads outside the repository", "imports an ignored file"],
)
def test_a_file_without_a_full_pass_or_a_safe_key_always_runs(repo: Repo, extra: str) -> None:
    if "ignored" in extra:
        repo.write(".gitignore", FILES[".gitignore"] + "tests/ignored.py\n")
        repo.write("tests/ignored.py", "")
    repo.write("tests/test_a.py", TEST_A + "\n\n" + extra)
    assert repo.runs_a()
    assert repo.runs_a()


def test_a_run_with_added_pytest_options_records_nothing(repo: Repo) -> None:
    assert repo.runs_a(PYTEST_ADDOPTS="-p no:warnings")
    assert repo.runs_a()


def test_a_failing_run_records_nothing_and_drops_the_record(repo: Repo) -> None:
    assert repo.runs_a()
    code, out = repo.precheck("--only", "tests", "--fresh", EXTRA="--collect-only --bad-option")
    assert code == 1, out
    assert repo.runs_a()


def test_a_checkout_that_changes_during_the_run_records_nothing(repo: Repo) -> None:
    # The change is undone before the run ends: only the file's time shows it.
    rewrite = "\n    page = Path('docs/other.md')\n    page.write_text('two')\n    page.write_text('one\\n')\n"
    repo.write("tests/test_a.py", TEST_A + rewrite)
    assert repo.runs_a()
    assert repo.runs_a()


def test_a_test_that_looks_at_the_repository_runs_again_after_any_change_or_commit(repo: Repo) -> None:
    repo.write("tests/test_a.py", TEST_A + "    assert list(Path('docs').glob('*'))\n")
    assert repo.runs_a()
    assert not repo.runs_a()
    repo.write("docs/other.md", "two\n")
    assert repo.runs_a()
    repo.commit()
    assert repo.runs_a()
    assert not repo.runs_a()


def test_all_fast_failures_show_in_one_run_and_the_tests_do_not_start(repo: Repo) -> None:
    repo.write("src/mapgen/sim/step.py", "")
    repo.write("src/mapgen/sim/ledger/01_movement.yaml", "")
    repo.write("body.txt", f"Refs {'#'}12\n\n## Not done\n\nNothing\n")
    repo.write("docs/page.md", "one\n\nYou shouldn't simply leverage it, etc.\n")
    Path(f"{repo.ran_log}.uv-fails").touch()
    code, out = repo.precheck("--body", "body.txt")
    assert code == 1
    failed = [line for line in out.splitlines() if line.startswith("FAIL: ")]
    names = ["Timings", "closes or explains", "docs style", "ruff", "owners of the ledger"]
    assert [name in line for name, line in zip(names, failed, strict=True)] == [True] * 5
    assert "NOT RUN: models, tests, ci" in out
    assert not repo.ran_log.exists()


def test_only_the_named_checks_run(repo: Repo) -> None:
    code, out = repo.precheck("--only", "ruff,body")
    assert code == 0
    assert out.count("PASS: ") == 3
    assert "docs style" not in out
    assert "Only body, ruff: this is not the full precheck." in out
    code, out = repo.precheck("--only", "fast")
    assert (code, out.count("PASS: ")) == (0, 5)
    code, out = repo.precheck("--only", "rufff")
    assert code == 2
    assert "unknown check rufff" in out
    assert not repo.ran_log.exists()


def test_a_full_run_reports_every_check(repo: Repo) -> None:
    code, out = repo.precheck()
    assert code == 0, out
    order = [
        "Timings",
        "closes or explains",
        "docs style",
        "ruff",
        "ledger",
        "model versions",
        "changed test",
        "tests/ci",
    ]
    lines = [line for line in out.splitlines() if line.startswith("PASS: ")]
    assert [name in line for name, line in zip(order, lines, strict=True)] == [True] * 8
    assert "not the full precheck" not in out


SUMMARY = "===== {} in 3.21s ====="


@pytest.mark.parametrize(
    ("lines", "summary", "passed"),
    [
        (
            ["tests/x/test_a.py::test_a[1 - 2] PASSED   [ 50%]", "tests/test_b.py::test_b PASSED [100%]"],
            "2 passed",
            "ab",
        ),
        (
            ["[gw0] [ 50%] PASSED tests/x/test_a.py::test_a@group", "[gw1] [100%] SKIPPED tests/test_b.py::test_b"],
            "1 passed, 1 skipped, 3 warnings",
            "a",
        ),
        (["[gw0] [ 50%] PASSED tests/x/test_a.py::test_a"], "2 passed", ""),
        (["tests/x/test_a.py::test_a PASSED [100%]"], "1 passed, 1 skipped", ""),
        (["tests/x/test_a.py::test_a PASSED [100%]"], "1 passed, 1 deselected", ""),
    ],
    ids=["one process", "xdist", "a missing line", "a skipped module", "a test left out"],
)
def test_a_file_passed_only_when_its_lines_add_up_to_the_summary(lines: list[str], summary: str, passed: str) -> None:
    names = {"a": "tests/x/test_a.py", "b": "tests/test_b.py"}
    output = "\n".join([*lines, "", SUMMARY.format(summary)])
    assert ps.files_that_passed(output) == {names[p] for p in passed}
    assert ps.files_that_passed("\n".join(lines)) == set()
    assert ps.files_that_passed(f"{output}\n{output}") == set()


def test_writers_at_the_same_time_leave_only_whole_records(repo: Repo) -> None:
    command = [sys.executable, "scripts/agents/precheck.py", "--only", "tests", "--fresh"]
    runs = [
        subprocess.Popen(command, cwd=repo.root, env=repo.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(4)
    ]
    assert [run.wait() for run in runs] == [0] * 4
    records = [json.loads(path.read_text())["test"] for path in repo.store.iterdir()]
    assert sorted(records) == ["tests/test_a.py", "tests/test_shared.py"]
