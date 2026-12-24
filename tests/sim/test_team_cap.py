"""A level-2 team has at most 25 bots a side, the count of the owner's server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from mapgen.sim.trainer import TrainConfig


def test_a_team_of_twenty_five_is_accepted_and_twenty_six_is_not() -> None:
    assert TrainConfig(level2_attackers=25, level2_exam_defenders=(25,)).max_team_bots == 25
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_exam_defenders=(15, 26))
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_defender_range=(5, 26))
    with pytest.raises(ValidationError):
        TrainConfig(max_team_bots=26)


def test_training_draws_5_to_25_defenders_and_the_exam_has_what_the_engine_sets_for_six() -> None:
    reads = json.loads((Path(__file__).parents[1] / "fixtures" / "engine_golden.json").read_text())["static_reads"]
    engine = dict(next(r["expected"] for r in reads if r["name"] == "round.defender_count"))
    config = TrainConfig()
    assert config.level2_attackers == 6
    # What the engine sets against six players, and what the owner's server runs.
    assert config.level2_exam_defenders == (engine[6], 25)
    with pytest.raises(ValidationError, match="level2_exam_defenders"):
        TrainConfig(level2_exam_defenders=(25, 25))
    # From the engine's count for one player to the count that the owner's server runs, in half of the rounds.
    assert config.level2_defender_range == (engine[1], 25)
    assert config.level2_most_defenders_share == 0.5
    with pytest.raises(ValidationError, match="level2_most_defenders_share"):
        TrainConfig(level2_most_defenders_share=1.5)
    with pytest.raises(ValidationError, match="level2_defender_range"):
        TrainConfig(level2_defender_range=(0, 24))


def test_a_lower_cap_refuses_a_larger_team() -> None:
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_attackers=25, level2_exam_defenders=(25,), max_team_bots=24)
