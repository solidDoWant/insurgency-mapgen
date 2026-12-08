"""The PPO step profile: one JSON line per batch size, with every part, the rates and nothing written."""

import json
from pathlib import Path

import pytest

from mapgen.cli import main

CONFIG = """seed: 3
hidden: 8
bc_steps: 2
bc_episodes: 4
bc_batch: 32
ppo_iterations: 2
rollout_episodes: 4
ppo_epochs: 2
episode_seconds: 1.0
exam_episodes: 4
"""


def test_the_profile_prints_each_part_and_rate_for_each_batch_size(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "2", "--rollout-episodes", "8", "4"]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["rollout_episodes"] for row in rows] == [4, 8]
    for row in rows:
        assert set(row["seconds_per_part"]) == {
            "reset",
            "rollout",
            "advantages_and_updates",
            "log_pull",
            "checkpoint_bytes",
        }
        assert row["steps_per_second"] > 0
        assert row["one_call_per_step_steps_per_second"] > 0
        assert row["samples_per_second"] == pytest.approx(
            row["steps_per_second"] * row["rollout_episodes"] * 10, rel=1e-2
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.yaml"]


def test_the_profile_refuses_zero_steps(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG, encoding="utf-8")
    assert main(["sim", "train-profile", "--config", str(config), "--steps", "0"]) == 2
