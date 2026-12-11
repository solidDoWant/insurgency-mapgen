"""The level-2 team cap is 16 bots a side unless the config raises it, and never goes over 25."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from mapgen.sim.trainer import TrainConfig


def test_a_team_of_sixteen_is_accepted_and_seventeen_is_not_by_default() -> None:
    assert TrainConfig(level2_attackers=16, level2_defenders=16).max_team_bots == 16
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_attackers=17, level2_defenders=17)


def test_raising_the_cap_allows_up_to_twenty_five() -> None:
    config = TrainConfig(level2_attackers=25, level2_defenders=25, max_team_bots=25)
    assert config.level2_attackers == 25
    with pytest.raises(ValidationError):
        TrainConfig(level2_attackers=26, level2_defenders=26, max_team_bots=26)
    with pytest.raises(ValidationError, match="max_team_bots"):
        TrainConfig(level2_attackers=25, level2_defenders=25, max_team_bots=24)
