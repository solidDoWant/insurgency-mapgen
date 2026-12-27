"""A level-0 run on stock-map regions refuses an exam too small to judge every movement rule."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict, Unpack

import pytest

from mapgen.sim.curriculum_run import MIN_EXAM_EPISODES_ON_STOCK_MAPS, check_exam_episodes, train_curriculum
from mapgen.sim.trainer import TrainConfig, TrainerError, read_config

ROOT = Path(__file__).resolve().parents[2]
FLAT_SHARE = 0.07  # the smallest kind of the stock-map hold-out
MIN_RATE_EPISODES = 50  # the episodes a rate rule needs; written out so the test does not read the code's value


class _Update(TypedDict, total=False):
    region_files: str
    exam_episodes: int
    force_pass: bool


def _config(**update: Unpack[_Update]) -> TrainConfig:
    return TrainConfig(curriculum="level0", episode_loadout=True, weapon_draw=True, **update)


def test_the_shipped_run_config_gives_flat_enough_episodes() -> None:
    settings = read_config(ROOT / "trainer" / "config.yaml")
    assert settings.exam_episodes * FLAT_SHARE >= MIN_RATE_EPISODES
    assert settings.exam_episodes >= MIN_EXAM_EPISODES_ON_STOCK_MAPS


def test_the_floor_leaves_flat_at_the_rate_minimum() -> None:
    assert MIN_EXAM_EPISODES_ON_STOCK_MAPS * FLAT_SHARE >= MIN_RATE_EPISODES


def test_a_small_exam_on_stock_regions_is_refused() -> None:
    with pytest.raises(TrainerError, match="exam_episodes is 749"):
        check_exam_episodes(_config(region_files="/x", exam_episodes=MIN_EXAM_EPISODES_ON_STOCK_MAPS - 1))


def test_the_floor_itself_is_accepted() -> None:
    check_exam_episodes(_config(region_files="/x", exam_episodes=MIN_EXAM_EPISODES_ON_STOCK_MAPS))


def test_a_smoke_run_and_a_micro_map_run_keep_small_exams() -> None:
    check_exam_episodes(_config(region_files="/x", exam_episodes=4, force_pass=True))
    check_exam_episodes(_config(exam_episodes=4))


def test_starting_a_level0_run_on_stock_regions_with_a_small_exam_is_refused(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(
        "curriculum: level0\nfixed_weapon: true\nregion_files: /nowhere\nexam_episodes: 256\n", encoding="utf-8"
    )
    with pytest.raises(TrainerError, match="exam_episodes is 256"):
        train_curriculum(tmp_path / "run", config=config)
