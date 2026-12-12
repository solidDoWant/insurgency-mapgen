"""The per-trial PPO statistics of a sweep, and the `min_log_std` sweep setting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mapgen.sim.sweep import load_space, settings_for, trial_declaration
from mapgen.sim.sweep_stats import trial_stats

STAGES = (
    "level0-1-movement",
    "level0-2-aim",
    "level0-3-move-and-shoot",
    "level0-4-positional-primitives",
    "level0-5-grenades",
)


def _write(folder: Path, rows: list[dict[str, Any]], tail: str = "") -> Path:
    folder.mkdir(parents=True)
    (folder / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + tail, encoding="utf-8")
    return folder


def _row(stage: str, entropy: float, kl: float, clip: float, grad: float) -> dict[str, Any]:
    return {"stage": stage, "entropy": entropy, "kl": kl, "clip_fraction": clip, "grad_norm": grad}


def test_a_series_becomes_its_last_value_and_its_worst_value(tmp_path: Path) -> None:
    rows = [
        _row("s", 1.5, 0.01, 0.1, 0.4),
        _row("s", 0.2, 0.09, 0.5, 2.0),
        _row("s", 0.8, 0.02, 0.2, 0.6),
        _row("other", -9.0, 9.0, 9.0, 9.0),
    ]
    stats = trial_stats([_write(tmp_path / "a", rows, tail='{"stage": "s", "entr')], "s")
    assert stats["entropy"] == {"last": 0.8, "worst": 0.2}
    assert stats["kl"] == {"last": 0.02, "worst": 0.09}
    assert stats["clip_fraction"] == {"last": 0.2, "worst": 0.5}
    assert stats["grad_norm"] == {"last": 0.6, "worst": 2.0}


def test_seeds_average_their_last_values_and_keep_the_worst_of_the_worst(tmp_path: Path) -> None:
    a = _write(tmp_path / "a", [_row("s", 1.0, 0.01, 0.1, 1.0), _row("s", 0.5, 0.02, 0.1, 1.0)])
    b = _write(tmp_path / "b", [_row("s", 0.1, 0.05, 0.3, 3.0), _row("s", 0.7, 0.01, 0.1, 1.0)])
    stats = trial_stats([a, b], "s")
    assert stats["entropy"] == {"last": 0.6, "worst": 0.1}
    assert stats["kl"]["worst"] == 0.05


def test_a_folder_without_metrics_gives_no_stats(tmp_path: Path) -> None:
    assert trial_stats([tmp_path / "missing"], "s") == {}


def test_every_continuous_action_stage_sweeps_min_log_std() -> None:
    space = load_space()
    for stage in STAGES:
        assert {"min_log_std", "min_log_std_aim"} & set(settings_for(space, stage))
    setting = space["min_log_std"]
    assert None in setting.values
    assert min(v for v in setting.values if v is not None) == -3.0
    assert max(v for v in setting.values if v is not None) == -2.0


def test_aim_never_sweeps_a_floor_of_minus_two_and_a_half_or_above() -> None:
    space = load_space()
    aim = settings_for(space, "level0-2-aim")
    assert "min_log_std" not in aim
    assert aim["min_log_std_aim"].key == "min_log_std"
    assert all(v is None or v < -2.5 for v in aim["min_log_std_aim"].values)


def test_a_min_log_std_in_a_trial_reaches_the_trainer_config() -> None:
    settings, config, _ = trial_declaration("level0-2-aim", {}, {"min_log_std_aim": -2.75}, 1)
    assert settings.min_log_std == -2.75
    assert config["min_log_std"] == -2.75
    off, _, _ = trial_declaration("level0-2-aim", {}, {"min_log_std_aim": None}, 1)
    assert off.min_log_std is None


def test_every_stage_sweeps_the_view_floor() -> None:
    space = load_space()
    for stage in STAGES:
        assert "min_log_std_view" in settings_for(space, stage)
    settings, config, _ = trial_declaration("level0-2-aim", {}, {"min_log_std_view": -3.0}, 1)
    assert settings.min_log_std_view == -3.0
    assert config["min_log_std_view"] == -3.0
