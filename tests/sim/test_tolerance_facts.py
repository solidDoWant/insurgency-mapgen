"""The level-0 tolerances are the game facts they stand for, not hand-picked numbers."""

from __future__ import annotations

from mapgen.model.navgraph import JUMP_HEIGHT
from mapgen.sim import grenadeenv, level0env


def test_vertical_gap_is_the_highest_ledge_a_player_clears() -> None:
    # The engine clears ledges of 48 units and none of 52.
    assert level0env.VERTICAL_GAP == JUMP_HEIGHT == 48.0


def test_reach_radius_is_the_use_range_the_engine_measured() -> None:
    # A use press picked up an item at 64 units and missed at 96.
    assert 64.0 <= level0env.REACH_RADIUS < 96.0
    assert level0env.REACH_RADIUS == 64.0


def test_success_radius_is_where_a_frag_still_deals_full_health() -> None:
    # Theater frag: damage 160, radius 750; linear falloff; health 100.
    assert grenadeenv.SUCCESS_RADIUS == 750.0 * (1.0 - 100.0 / 160.0)
