"""A run on a device starts only when the checks passed on the code that it runs."""

import json
import subprocess
from pathlib import Path

import jax
import pytest

from mapgen.cli import USAGE_ERROR, main
from mapgen.sim import curriculum_run, ledger, preflight, sweep_driver, trainer

CHECK = "test_check.py"
GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"


def _git(root: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", *identity, *arguments], cwd=root, check=True, capture_output=True)


def _commit(root: Path, body: str) -> None:
    (root / CHECK).write_text(f"def test_rule() -> None:\n    {body}\n", encoding="utf-8")
    _git(root, "add", CHECK)
    _git(root, "commit", "-q", "-m", "a rule")


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "code"
    root.mkdir()
    _git(root, "init", "-q")
    _commit(root, "assert True")
    return root


def _refusal(checkout: Path, run: Path, backend: str = "gpu") -> str | None:
    return preflight.refusal(run, backend, checkout, (CHECK,))


def test_a_run_starts_after_a_pass_at_its_own_commit_and_not_before(checkout: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert "first" in (_refusal(checkout, run) or "")
    assert _refusal(checkout, run, "cpu") is None
    assert preflight.run(run, checkout, (CHECK,))
    assert _refusal(checkout, run) is None
    _commit(checkout, "assert 1")
    assert "ran on commit" in (_refusal(checkout, run) or "")


def test_a_failed_check_and_changed_code_stop_a_run(checkout: Path, tmp_path: Path) -> None:
    run = tmp_path / "run"
    assert preflight.run(run, checkout, (CHECK,))
    (checkout / CHECK).write_text("def test_rule() -> None:\n    assert 2\n", encoding="utf-8")
    assert "clean" in (_refusal(checkout, run) or "")
    assert not preflight.run(run, checkout, (CHECK,))
    _commit(checkout, "assert False")
    assert not preflight.run(run, checkout, (CHECK,))
    assert "did not pass" in (_refusal(checkout, run) or "")


def test_a_record_that_lacks_a_check_stops_a_run(checkout: Path, tmp_path: Path) -> None:
    assert preflight.run(tmp_path, checkout, (CHECK,))
    assert "test_new.py" in (preflight.refusal(tmp_path, "gpu", checkout, (CHECK, "test_new.py")) or "")


def test_the_train_command_refuses_and_names_the_guesses_when_it_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[Path] = []

    def train(run_dir: Path, config: Path) -> object:
        started.append(run_dir)
        raise trainer.TrainerError("started")

    monkeypatch.setattr(preflight, "code_state", lambda root=None: ("abc", True))
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(curriculum_run, "train_curriculum", train)
    command = ["sim", "train", "--sim-backend", "legacy", "--config", str(GATE_CONFIG), "--run-dir", str(tmp_path)]
    assert main(command) == USAGE_ERROR
    assert not started
    assert "preflight" in capsys.readouterr().err

    record = {"commit": "abc", "passed": True, "checks": list(preflight.CHECKS)}
    (tmp_path / preflight.RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    main(command)
    assert started == [tmp_path]
    guessed = [row["id"] for row in ledger.load() if row["source"] == "placeholder" and "level0" in row["used_by"]]
    assert guessed
    printed = capsys.readouterr().out
    assert [name for name in guessed if f"placeholder {name}: " not in printed] == []


def test_every_check_is_a_test_file_that_runs() -> None:
    paused = (preflight.ROOT / "tests" / "paused_model_tests.txt").read_text(encoding="utf-8")
    assert [c for c in preflight.CHECKS if not (preflight.ROOT / c).is_file() or c in paused] == []


@pytest.mark.parametrize("action", ["start", "resume"])
def test_a_sweep_refuses_as_the_train_command_does(
    action: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[Path] = []
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(sweep_driver.SweepDriver, "run", lambda self: started.append(self.directory) or [])
    new = ["--config", str(GATE_CONFIG), "--stage", "level0-2-aim"]
    main(["sim", "sweep", "start", str(tmp_path), *new])
    assert len(started) == 1

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(preflight, "code_state", lambda root=None: ("abc", True))
    assert main(["sim", "sweep", action, str(tmp_path), *(new if action == "start" else [])]) != 0
    assert len(started) == 1
    assert "preflight" in capsys.readouterr().err
