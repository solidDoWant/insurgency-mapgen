"""The docs style report counts only what a change adds, and fails on new violations."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CLEAN = "The server starts. It reads the config file.\n"
BAD = "You should restart it. We can't wait.\n"


def run(cwd: Path, *cmd: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def commit(repo: Path, message: str) -> None:
    run(repo, "git", "add", "-A")
    done = run(repo, "git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message)
    assert done.returncode == 0, done.stderr


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    shutil.copytree(ROOT / "scripts" / "docs", tmp_path / "scripts" / "docs")
    (tmp_path / "docs" / "agents").mkdir(parents=True)
    (tmp_path / "docs" / "big.md").write_text(BAD * 20 + CLEAN)
    (tmp_path / "docs" / "agents" / "a.md").write_text(CLEAN)
    run(tmp_path, "git", "init", "-q", "-b", "master")
    commit(tmp_path, "base")
    run(tmp_path, "git", "update-ref", "refs/remotes/origin/master", "HEAD")
    run(tmp_path, "git", "checkout", "-q", "-b", "pr")
    return tmp_path


def report(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run(repo, "bash", "scripts/docs/style_report.sh", *args)


def test_untouched_violations_pass_and_totals_are_hidden(repo: Path) -> None:
    (repo / "docs" / "big.md").write_text(BAD * 20 + CLEAN + "One more clean line.\n")
    commit(repo, "edit")
    done = report(repo)
    assert done.returncode == 0, done.stdout
    assert "No new violations." in done.stdout
    assert "Whole page" not in done.stdout


def test_added_violation_fails(repo: Path) -> None:
    (repo / "docs" / "big.md").write_text(BAD * 21 + CLEAN)
    commit(repo, "edit")
    done = report(repo)
    assert done.returncode == 1
    assert "adds 2 violations" in done.stdout
    assert "contraction: +1" in done.stdout


def test_new_page_with_violations_fails(repo: Path) -> None:
    (repo / "docs" / "new.md").write_text(BAD)
    commit(repo, "add")
    assert report(repo).returncode == 1


def test_agent_pages_are_exempt(repo: Path) -> None:
    (repo / "docs" / "agents" / "a.md").write_text(BAD)
    commit(repo, "edit")
    done = report(repo)
    assert done.returncode == 0
    assert "No human-facing page changed." in done.stdout


def test_fixing_violations_passes(repo: Path) -> None:
    (repo / "docs" / "big.md").write_text(CLEAN)
    commit(repo, "edit")
    done = report(repo)
    assert done.returncode == 0
    assert "removes" in done.stdout


def test_renamed_page_is_compared_with_its_old_self(repo: Path) -> None:
    run(repo, "git", "mv", "docs/big.md", "docs/moved.md")
    commit(repo, "move")
    assert report(repo).returncode == 0


def test_full_flag_prints_whole_page_totals(repo: Path) -> None:
    (repo / "docs" / "big.md").write_text(BAD * 20 + CLEAN + "One more clean line.\n")
    commit(repo, "edit")
    done = report(repo, "--full")
    assert done.returncode == 0
    assert "Whole page:" in done.stdout


def test_splitting_page_without_new_violations_passes(repo: Path) -> None:
    (repo / "docs" / "big.md").write_text(BAD * 10 + CLEAN)
    (repo / "docs" / "part2.md").write_text(BAD * 10)
    commit(repo, "split")
    done = report(repo)
    assert done.returncode == 0, done.stdout


def test_splitting_page_that_adds_net_violations_fails(repo: Path) -> None:
    (repo / "docs" / "big.md").write_text(BAD * 10 + CLEAN)
    (repo / "docs" / "part2.md").write_text(BAD * 11)
    commit(repo, "split with extra violation")
    done = report(repo)
    assert done.returncode == 1, done.stdout
    assert "+2 violation(s)" in done.stdout
