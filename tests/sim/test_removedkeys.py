"""The shared check that refuses a removed configuration key."""

from __future__ import annotations

import pytest

from mapgen.sim.removedkeys import reject_removed_keys


class _Refused(Exception):
    pass


def test_a_removed_key_is_refused_and_named() -> None:
    with pytest.raises(_Refused, match=r"cfg: removed key warm_games: the warm start was removed"):
        reject_removed_keys(
            {"seed": 1, "warm_games": 3}, {"warm_games", "bc_groups"}, "the warm start was removed", _Refused, "cfg"
        )


def test_every_removed_key_is_named_in_sorted_order() -> None:
    with pytest.raises(_Refused, match=r"removed key bc_groups, warm_games:"):
        reject_removed_keys({"warm_games": 1, "bc_groups": 2}, {"warm_games", "bc_groups"}, "gone", _Refused)


def test_a_mapping_without_removed_keys_passes() -> None:
    reject_removed_keys({"seed": 1}, {"warm_games"}, "gone", _Refused)
