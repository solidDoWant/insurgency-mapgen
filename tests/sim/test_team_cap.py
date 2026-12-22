"""The level-2 team cap is 24 bots a side unless the config raises it, and never goes over 25."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mapgen.sim.trainer import TrainConfig


def test_a_team_of_twenty_four_is_accepted_and_twenty_five_is_not_by_default() -> None:
    assert TrainConfig(level2_attackers=24, level2_defenders=24).max_team_bots == 24
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_defenders=25)
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_defender_range=(5, 25))


def test_training_draws_5_to_24_defenders_and_the_exam_has_what_the_engine_sets_for_six() -> None:
    reads = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["static_reads"]
    engine = dict(next(r["expected"] for r in reads if r["name"] == "round.defender_count"))
    config = TrainConfig()
    assert config.level2_attackers == 6
    assert config.level2_defenders == engine[6]
    # From the engine's count for one player to the most that the owner's servers play.
    assert config.level2_defender_range == (engine[1], 24)
    with pytest.raises(ValidationError, match="level2_defender_range"):
        TrainConfig(level2_defender_range=(0, 24))


def test_raising_the_cap_allows_up_to_twenty_five() -> None:
    config = TrainConfig(level2_attackers=25, level2_defenders=25, max_team_bots=25)
    assert config.level2_attackers == 25
    with pytest.raises(ValidationError):
        TrainConfig(level2_attackers=26, level2_defenders=26, max_team_bots=26)
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_attackers=25, level2_defenders=25, max_team_bots=24)
