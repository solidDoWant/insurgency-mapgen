"""A level-0 curriculum config trains its aim and shooting stages across weapons, or says it plays one on purpose."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from mapgen.sim.trainer import TrainConfig, read_config

SHIPPED = Path(__file__).resolve().parents[2] / "trainer"


def test_a_level0_config_with_the_weapon_draw_off_is_refused_and_names_the_switches() -> None:
    with pytest.raises(ValidationError, match=r"episode_loadout and weapon_draw"):
        TrainConfig(curriculum="level0")


def test_a_level0_config_with_only_the_loadout_on_is_refused_and_names_the_draw() -> None:
    with pytest.raises(ValidationError, match=r"turn on weapon_draw"):
        TrainConfig(curriculum="level0", episode_loadout=True)


def test_a_level0_config_with_the_weapon_draw_on_loads() -> None:
    assert TrainConfig(curriculum="level0", episode_loadout=True, weapon_draw=True).weapon_draw


def test_a_level0_config_may_play_one_fixed_weapon_on_purpose() -> None:
    assert TrainConfig(curriculum="level0", fixed_weapon=True).fixed_weapon


def test_a_config_without_the_level0_curriculum_needs_no_weapon_draw() -> None:
    assert not TrainConfig().weapon_draw


@pytest.mark.parametrize("name", ["config.yaml", "gpu-smoke.yaml"])
def test_the_shipped_level0_configs_load_with_the_weapon_draw_on(name: str) -> None:
    config = read_config(SHIPPED / name)
    assert config.curriculum == "level0"
    assert config.episode_loadout
    assert config.weapon_draw
