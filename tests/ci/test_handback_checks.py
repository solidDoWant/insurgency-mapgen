"""The checks a worker runs before a hand-back, on a small repository with a local origin:
scripts/agents/changed-lines.py and mutate.py."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

AGENTS = Path(__file__).resolve().parents[2] / "scripts" / "agents"

MODULE = """\
def double(x):
    return 2 * x


def sign(x):
    if x < 0:
        return -1
    return 1
"""
TESTS = """\
from mod import double, sign


def test_double():
    assert double(3) == 6


def test_sign():
    assert sign(5) == 1
"""


class Repo:
    def __init__(self, base: Path) -> None:
        self.path = base / "work"
        self.throwaway = base / "throwaway"
        self.env = {
            **os.environ,
            "MAPGEN_THROWAWAY_DIR": str(self.throwaway),
            "GIT_CONFIG_GLOBAL": "/dev/null",
            "GIT_AUTHOR_NAME": "a",
            "GIT_AUTHOR_EMAIL": "a@localhost",
            "GIT_COMMITTER_NAME": "a",
            "GIT_COMMITTER_EMAIL": "a@localhost",
        }
        for name in (
            "RUN_QUEUE_WAITS",
            "PYTEST_ADDOPTS",
            "PYTEST_XDIST_WORKER",
            "RUN_CAPPED_SLICE_MAX",
            "PYTEST_MEMORY_MAX",
        ):
            self.env.pop(name, None)
        origin = base / "origin.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "master", str(origin)], check=True, env=self.env)
        subprocess.run(
            ["git", "clone", "-q", str(origin), str(self.path)], check=True, env=self.env, capture_output=True
        )
        self.git("switch", "-q", "-c", "master")
        self.write("src/mod.py", MODULE)
        self.write("tests/test_mod.py", TESTS)
        self.write("pytest.ini", "[pytest]\npythonpath = src\naddopts = -p no:cacheprovider\n")
        self.write("scripts/agents/pytest-capped.sh", f'#!/usr/bin/env bash\nexec {sys.executable} -m pytest "$@"\n')
        (self.path / "scripts/agents/pytest-capped.sh").chmod(0o755)
        self.write(".gitignore", "__pycache__/\n")
        self.commit()
        self.git("push", "-q", "origin", "master")
        self.git("switch", "-q", "-c", "work")

    def git(self, *args: str) -> str:
        done = subprocess.run(["git", *args], cwd=self.path, env=self.env, check=True, capture_output=True, text=True)
        return done.stdout

    def write(self, name: str, text: str) -> None:
        (self.path / name).parent.mkdir(parents=True, exist_ok=True)
        (self.path / name).write_text(text)

    def edit(self, name: str, old: str, new: str) -> None:
        text = (self.path / name).read_text()
        assert text.count(old) == 1
        self.write(name, text.replace(old, new))

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "change")

    def on_master(self, change: Callable[[], None]) -> None:
        """Push a change to master from elsewhere: this clone's origin/master does not know it yet."""
        before = self.git("rev-parse", "origin/master").strip()
        self.git("switch", "-q", "master")
        change()
        self.commit()
        self.git("push", "-q", "origin", "master")
        self.git("update-ref", "refs/remotes/origin/master", before)
        self.git("switch", "-q", "work")

    def start(self, tool: str, *args: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, str(AGENTS / tool), *args],
            cwd=self.path,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def run(self, tool: str, *args: str) -> tuple[int, str]:
        """(exit code, stdout); the check must leave the branch, the files and the worktree list as they were."""
        state = self.state()
        process = self.start(tool, *args)
        out, err = process.communicate(timeout=100)
        assert self.state() == state, err
        assert self.leftovers() == []
        assert out, err
        assert "Exception ignored" not in err, err
        return process.returncode, out

    def state(self) -> tuple[str, ...]:
        return (
            self.git("rev-parse", "HEAD", "master"),
            self.git("status", "--porcelain", "-uall"),
            self.git("diff"),
            self.git("worktree", "list"),
        )

    def leftovers(self) -> list[Path]:
        return [path for path in self.throwaway.glob("*") if path.is_dir()]


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def wait_for(done: Callable[[], bool]) -> None:
    end = time.monotonic() + 30
    while not done():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


def first_text(path: Path) -> str:
    """The text of the file once it has some, from the one read that found it: `mutate.py` runs a test in two checkouts
    at once, and the second run empties the file before it writes its own text."""
    texts = [""]

    def has_text() -> bool:
        texts.append(path.read_text() if path.exists() else "")
        return texts[-1] != ""

    wait_for(has_text)
    return texts[-1]


def test_the_tests_run_on_the_merge_with_the_current_master(repo: Repo) -> None:
    repo.write("tests/test_new.py", "from mod import double\n\n\ndef test_new():\n    assert double(1) == 2\n")
    repo.commit()
    assert repo.run("changed-lines.py")[0] == 0
    repo.on_master(lambda: repo.edit("src/mod.py", "2 * x", "3 * x"))
    code, out = repo.run("changed-lines.py")
    assert code == 1
    assert "FAIL (exit 1), 1 failed in" in out


def test_uncommitted_and_untracked_files_count(repo: Repo) -> None:
    repo.edit("src/mod.py", "2 * x", "4 * x")
    repo.write("tests/test_new.py", "from mod import double\n\n\ndef test_new():\n    assert double(1) == 4\n")
    code, out = repo.run("changed-lines.py")
    assert code == 0
    assert "with uncommitted changes" in out
    assert "  tests/test_new.py\n" in out


@pytest.mark.parametrize("tool", ["changed-lines.py", "mutate.py"])
def test_a_merge_conflict_is_named_and_runs_no_test(repo: Repo, tool: str) -> None:
    repo.edit("src/mod.py", "2 * x", "x + x")
    repo.write(
        "mutations.toml", '[[mutation]]\nfile = "src/mod.py"\nold = "x + x"\nnew = "x"\ntest = "tests/test_mod.py"\n'
    )
    repo.commit()
    repo.on_master(lambda: repo.edit("src/mod.py", "2 * x", "x * 2"))
    code, out = repo.run(tool, "mutations.toml" if tool == "mutate.py" else "tests/test_mod.py")
    assert code == 2
    assert out.startswith("MERGE CONFLICT")
    assert "conflicts in src/mod.py." in out


def test_the_change_id_survives_a_rebase_and_not_an_edit(repo: Repo) -> None:
    def change_id() -> str:
        return repo.run("changed-lines.py", "tests/test_mod.py")[1].split("(change ")[1][:12]

    repo.edit("src/mod.py", "return -1", "return -2")
    repo.commit()
    first = change_id()
    repo.on_master(lambda: repo.write("other.txt", "text\n"))
    repo.git("fetch", "-q", "origin")
    repo.git("rebase", "-q", "origin/master")
    assert change_id() == first
    repo.edit("src/mod.py", "return -2", "return -3")
    assert change_id() != first


SLOW_TEST = """\
import os
import time
from pathlib import Path


def test_slow():
    Path(os.environ["PID_FILE"]).write_text(str(os.getpid()))
    time.sleep(100)
"""


def is_alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize("tool", ["changed-lines.py", "mutate.py"])
@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGKILL])
def test_a_killed_check_leaves_no_test_running_and_no_checkout(repo: Repo, tool: str, number: signal.Signals) -> None:
    pid_file = repo.path.parent / "pid"
    repo.env["PID_FILE"] = str(pid_file)
    repo.write("tests/test_slow.py", SLOW_TEST)
    repo.commit()
    repo.write(
        "../mutations.toml",
        '[[mutation]]\nfile = "src/mod.py"\nold = "2 * x"\nnew = "x"\ntest = "tests/test_slow.py"\n',
    )
    state = repo.state()
    process = repo.start(tool, "../mutations.toml" if tool == "mutate.py" else "tests/test_slow.py")
    pid = int(first_text(pid_file))
    process.send_signal(number)
    process.communicate(timeout=60)
    wait_for(lambda: not is_alive(pid))
    if number == signal.SIGKILL:
        # Nothing can clean up at that moment; the next check does.
        assert repo.leftovers()
        assert repo.git("status", "--porcelain") == state[1]
        assert repo.start("changed-lines.py", "tests/test_mod.py").wait(60) == 0
    assert repo.leftovers() == []
    assert repo.state() == state


def test_changed_lines_names_the_changed_lines_that_no_test_runs(repo: Repo) -> None:
    repo.edit("src/mod.py", "    if x < 0:\n        return -1\n", "    if x < 0:\n        x = -x\n        return -x\n")
    repo.edit("src/mod.py", "    return 1\n", "    return 3 - 2\n")
    repo.commit()
    # A line that only master changed is not the branch's.
    repo.on_master(lambda: repo.write("src/other.py", "def f():\n    return 1\n"))
    code, out = repo.run("changed-lines.py", "tests/test_mod.py")
    assert code == 1
    assert "PASS, 2 passed" in out
    assert "Changed lines that the tests run: 1 of 3. Not run:\n  src/mod.py:7-8: x = -x (and 1 more)\n" in out
    assert "other.py" not in out

    repo.edit("tests/test_mod.py", "assert sign(5) == 1", "assert (sign(5), sign(-5)) == (1, -5)")
    code, out = repo.run("changed-lines.py")
    assert code == 0
    assert out.endswith("Changed lines that the tests run: 3 of 3\n")


def test_changed_lines_ignores_the_diff_settings_of_the_user(repo: Repo) -> None:
    repo.git("config", "diff.noprefix", "true")
    repo.edit("src/mod.py", "        return -1\n", "        return -2\n")
    assert "0 of 1. Not run:\n  src/mod.py:7: return -2\n" in repo.run("changed-lines.py", "tests/test_mod.py")[1]


def test_changed_lines_collects_the_lines_of_xdist_workers(repo: Repo) -> None:
    repo.edit("src/mod.py", "    return 2 * x\n", "    y = 2 * x\n    return y\n")
    repo.edit("src/mod.py", "        return -1\n", "        return -2\n")
    code, out = repo.run("changed-lines.py", "tests/test_mod.py", "-n", "2")
    assert code == 1
    assert "2 of 3. Not run:\n  src/mod.py:8: return -2\n" in out


def test_changed_lines_fails_when_a_test_fails(repo: Repo) -> None:
    repo.edit("src/mod.py", "2 * x", "3 * x")
    code, out = repo.run("changed-lines.py", "tests/test_mod.py")
    assert code == 1
    assert "FAIL (exit 1), 1 failed, 1 passed" in out
    assert "run: 1 of 1\n" in out


JITTED = """\
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from collections.abc import Callable


@jax.jit
def used(x):
    def body(carry, _):
        carry = carry + 1
        return carry, None

    x, _ = jax.lax.scan(body, x, None, length=3)
    return jnp.where(
        x > 100,
        x - 100,
        x,
    )


@jax.jit
def unused(x):
    return x + 1
"""


def test_changed_lines_skips_module_constants_and_says_when_no_test_ran(repo: Repo) -> None:
    repo.write("src/versions.py", "VERSION: int = 3\nNAMES = [VERSION]\n")
    code, out = repo.run("changed-lines.py", "tests/test_mod.py", "-k", "nothing")
    assert code == 1
    assert "NO TEST RAN, 2 deselected in" in out
    assert "0 of 1. Not run:\n  src/versions.py:2: NAMES = [VERSION]\n" in out


def test_a_line_that_jax_traces_counts_as_run(repo: Repo) -> None:
    repo.write("src/jitted.py", JITTED)
    repo.write(
        "tests/test_jitted.py", "from jitted import used\n\n\ndef test_used():\n    assert used(1) == used(1) == 4\n"
    )
    repo.env["JAX_PLATFORMS"] = "cpu"
    code, out = repo.run("changed-lines.py")
    assert code == 1
    assert out.split("Not run:\n")[1] == "  src/jitted.py:26: return x + 1\n"


def mutation(old: str, new: str, test: str, file: str = "src/mod.py") -> str:
    return f"[[mutation]]\nfile = '{file}'\nold = '''{old}'''\nnew = '''{new}'''\ntest = '{test}'\n"


def test_mutate_names_the_failed_assertion_and_the_survivor(repo: Repo) -> None:
    repo.write(
        "../m.toml",
        mutation("    return 2 * x", "    return 3 * x", "tests/test_mod.py")
        + mutation("        return -1", "        return -7", "tests/test_mod.py::test_sign")
        + mutation("    return 1", "    return 1 / 0", "tests/test_mod.py -k sign"),
    )
    code, out = repo.run("mutate.py", "../m.toml")
    assert code == 1
    first, second, third = (out.split(f"\n{n}. ")[1].split(f"\n{n + 1}. ")[0] for n in (1, 2, 3))
    assert first.startswith("src/mod.py:2 `return 2 * x` -> `return 3 * x`\n")
    assert "caught: test_double\n     tests/test_mod.py:5: assert double(3) == 6\n     assert 9 == 6" in first
    assert "SURVIVED: 1 passed in" in second
    assert "caught by an exception, not by an assertion: test_sign\n" in third
    assert "ZeroDivisionError" in third
    assert out.endswith("\n2 of 3 caught\n")


def test_mutations_of_the_same_size_never_share_a_file_time(repo: Repo) -> None:
    """With the same size and second, Python would run the .pyc file of the mutation before."""
    times = repo.path.parent / "times"
    repo.env["TIMES"] = str(times)
    repo.write(
        "tests/test_time.py",
        "import os\n\nimport mod\n\n\ndef test_time():\n"
        '    with open(os.environ["TIMES"], "a") as times:\n'
        '        times.write(f"{mod.double(1)} {int(os.stat(mod.__file__).st_mtime)}\\n")\n',
    )
    repo.write("../m.toml", "".join(mutation("2 * x", f"{n} * x", "tests/test_time.py") for n in range(3, 7)))
    start = time.time()
    repo.run("mutate.py", "../m.toml", "--jobs", "1")
    seen = dict(line.split() for line in times.read_text().splitlines())
    assert sorted(seen) == ["2", "3", "4", "5", "6"]
    mutated = [int(seen[n]) for n in "3456"]
    assert len(set(mutated)) == 4
    assert max(mutated) < start - 3600


def test_mutate_reads_the_result_of_xdist_workers(repo: Repo) -> None:
    """The test runner runs whole files with workers, where `-x` changes the exit code."""
    repo.write(
        "../m.toml",
        mutation("2 * x", "3 * x", "tests/test_mod.py -n 2")
        + mutation("def double(x):", "def doubled(x):", "tests/test_mod.py -n 2"),
    )
    code, out = repo.run("mutate.py", "../m.toml")
    assert code == 1
    assert "caught: test_double\n     tests/test_mod.py:5: assert double(3) == 6\n" in out
    assert "NO VERDICT: the tests did not start or did not finish (exit " in out
    assert "1 of 2 caught" in out


def test_mutate_gives_no_verdict_when_the_tests_do_not_start(repo: Repo) -> None:
    repo.write(
        "../m.toml",
        mutation("def double(x):", "def doubled(x):", "tests/test_mod.py")
        + mutation("2 * x", "x", "tests/test_mod.py --deselect tests/test_mod.py::test_double -k sign"),
    )
    code, out = repo.run("mutate.py", "../m.toml")
    assert code == 1
    assert "NO VERDICT: the tests did not start or did not finish (exit " in out
    assert "SURVIVED" in out
    assert "0 of 2 caught" in out


def test_mutate_gives_no_verdict_when_the_run_was_killed_for_memory(repo: Repo) -> None:
    capped = repo.path / "scripts/agents/pytest-capped.sh"
    lines = capped.read_text().splitlines(keepends=True)
    killed = 'grep -q "2 \\* x" src/mod.py || { echo "pytest-capped: the run was killed for memory" >&2; exit 137; }\n'
    capped.write_text("".join([lines[0], killed, *lines[1:]]))
    repo.write("../m.toml", mutation("2 * x", "x", "tests/test_mod.py"))
    code, out = repo.run("mutate.py", "../m.toml")
    assert code == 1
    assert "NO VERDICT: the run was killed for memory" in out


def test_mutate_gives_no_verdict_when_the_tests_fail_without_a_mutation(repo: Repo) -> None:
    runs = repo.path.parent / "runs"
    repo.env["RUNS"] = str(runs)
    count = 'import os\n\nwith open(os.environ["RUNS"], "a") as runs:\n    runs.write("run\\n")\n'
    repo.write("tests/test_mod.py", count + TESTS.replace("== 6", "== 7"))
    repo.write("../m.toml", "".join(mutation("2 * x", f"{n} * x", "tests/test_mod.py") for n in (3, 4)))
    code, out = repo.run("mutate.py", "../m.toml", "--jobs", "1")
    assert code == 1
    assert runs.read_text() == "run\n"  # the runs on the mutations are not started
    assert out.startswith("NO VERDICT on any mutation: without one, `tests/test_mod.py` fails (exit 1)")


def test_mutate_stops_a_test_at_its_time_limit(repo: Repo) -> None:
    repo.write("../m.toml", mutation("    return 2 * x", "    while True: pass", "tests/test_mod.py"))
    code, out = repo.run("mutate.py", "../m.toml", "--timeout", "8")
    assert code == 1
    assert "NO VERDICT: the tests ran longer than 8 s" in out


@pytest.mark.parametrize("name", ["pytest-capped", "pytest-remote"])
def test_the_time_limit_leaves_out_the_wait_for_a_run_slot(repo: Repo, name: str) -> None:
    """The real queue script and the real start message, so a change of either shows here."""
    queue = repo.path.parent / "queue"
    queue.mkdir()
    enter = f"source {AGENTS / 'run-queue.sh'}\nrun_queue_enter {queue} 1 {name} test\n"
    if name == "pytest-remote":
        # The test runner's queue writes no file on this machine; only its messages arrive.
        inner = (AGENTS / "pytest-remote-inner.sh").read_text().splitlines()
        started = [line for line in inner if line.startswith('echo "pytest-remote: running')]
        assert len(started) == 1
        enter = f"unset RUN_QUEUE_WAITS\n{enter}{started[0]}\n"
    capped = repo.path / "scripts/agents/pytest-capped.sh"
    lines = capped.read_text().splitlines(keepends=True)
    capped.write_text("".join([lines[0], enter, *lines[1:]]))
    repo.write(
        "../m.toml",
        mutation("return 2 * x", "return x", "tests/test_mod.py")
        + mutation("return 2 * x", "while True: pass", "tests/test_mod.py"),
    )
    holder = subprocess.Popen(["bash", "-c", f"{enter}\nexec sleep 10"], stderr=subprocess.DEVNULL)
    try:
        wait_for(lambda: any(queue.glob("run-*")))
        code, out = repo.run("mutate.py", "../m.toml", "--timeout", "6")
    finally:
        holder.kill()
        holder.wait()
    assert code == 1
    assert "caught: test_double\n" in out
    # The limit still holds for a run that has its slot.
    assert "NO VERDICT: the tests ran longer than 6 s\n1 of 2 caught" in out


def test_mutate_runs_a_shell_test(repo: Repo) -> None:
    repo.write("scripts/x_test.sh", 'grep -q "2 \\* x" src/mod.py || { echo "FAIL: not doubled"; exit 1; }\n')
    repo.write("../m.toml", mutation("2 * x", "x", "scripts/x_test.sh"))
    code, out = repo.run("mutate.py", "../m.toml")
    assert code == 0
    assert "caught: exit 1, last line: FAIL: not doubled" in out


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            mutation("return", "x", "tests/test_mod.py"),
            "mutation 1: the old text occurs 3 times in src/mod.py, not once",
        ),
        (mutation("missing", "x", "tests/test_mod.py"), "mutation 1: the old text occurs 0 times in src/mod.py"),
        (mutation("2 * x", "2 *", "tests/test_mod.py"), "mutation 1 is not valid Python"),
        (mutation("2 * x", "2 * x", "tests/test_mod.py"), "the old and the new text are the same"),
        (mutation("2 * x", "x", " "), "mutation 1 names no test"),
        ("[[mutation]]\nfile = 'a'\n", "mutation 1 needs exactly these texts: file, new, old, test"),
        ("", "has no [[mutation]] table"),
        ("[[", "cannot read ../m.toml"),
    ],
)
def test_mutate_refuses_a_bad_list(repo: Repo, text: str, message: str) -> None:
    repo.write("../m.toml", text)
    code, out = repo.run("mutate.py", "../m.toml")
    assert code == 2
    assert message in out


COUNTING_TEST = """\
import os
import time
from pathlib import Path


def test_counts():
    here = Path(os.environ["COUNT_DIR"])
    mine = here / str(os.getpid())
    mine.touch()
    time.sleep(1)
    with (here / "seen").open("a") as seen:
        seen.write(f"{len(list(here.glob('[0-9]*')))}\\n")
    mine.unlink()
"""


@pytest.mark.parametrize(("slice_max", "jobs", "most"), [("8G", "9", 2), ("4G", "9", 1), ("8G", "1", 1)])
def test_mutate_runs_as_many_tests_at_once_as_the_shared_memory_holds(
    repo: Repo, slice_max: str, jobs: str, most: int
) -> None:
    counts = repo.path.parent / "counts"
    counts.mkdir()
    repo.env |= {"COUNT_DIR": str(counts), "RUN_CAPPED_SLICE_MAX": slice_max}
    repo.write("tests/test_counts.py", COUNTING_TEST)
    repo.write("../m.toml", "".join(mutation("2 * x", f"{n} * x", "tests/test_counts.py") for n in (3, 4, 5)))
    repo.run("mutate.py", "../m.toml", "--jobs", jobs)
    seen = [int(line) for line in (counts / "seen").read_text().split()]
    assert len(seen) == 4
    assert max(seen) == most
