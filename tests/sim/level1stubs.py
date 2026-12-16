"""Stand-ins for the exam's game play in tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from mapgen.sim.level1exam import GameSpec


def per_game(stand_in: Callable[..., Any]) -> Callable[..., list[Any]]:
    """A replacement for `level1exam.play_groups` that plays each game with `stand_in`, which takes the arguments
    of `play_group`, and no simulation."""

    def play(games: Sequence[GameSpec], finished: Callable[[], None] | None = None) -> list[Any]:
        out = []
        for g in games:
            extra = {
                k: v for k, v in (("concentrated", g.concentrated), ("blasts", g.blasts), ("level0", g.level0)) if v
            }
            out.append(
                stand_in(
                    g.sim_map,
                    g.config,
                    g.learner,
                    g.other,
                    g.tasks,
                    g.episode,
                    g.seed,
                    g.tables,
                    g.observed,
                    g.swapped,
                    **extra,
                )
            )
            if finished is not None:
                finished()
        return out

    return play
