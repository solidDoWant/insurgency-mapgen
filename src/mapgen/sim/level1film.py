"""The log of a play that the exam of level 1 counts from: the play is one call on the device
(`mapgen.sim.level1loop`), and the host reads its log once, after it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import numpy as np

from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env, StepInfo
from mapgen.sim.level1loop import Keep, Played, play_whole


class Film(NamedTuple):
    """A play, read to the host. `frames` (T+1 x R x ...) are the entries before the first decision and after each of
    the T decisions, `ticks` (T+1) their ticks and `info` (T x R x ...) what each decision did to the reported team."""

    frames: dict[str, np.ndarray[Any, Any]]
    ticks: np.ndarray[Any, Any]
    info: StepInfo
    blasts: Any  # `level1blast.Did`, T x R, of a play that followed them


def film(
    env: Level1Env,
    policies: Sequence[Any],
    entries: Sequence[tuple[str | int, str]] = (),
    *,
    report: int = LEARNER_TEAM,
    sight: bool = False,
    blasts: int | None = None,
) -> Film:
    """Play `env` to its end, the learners' team by the first of `policies` and the other one by the second, and read
    the log. `blasts` is the team whose blasts are followed."""
    first = env.batch.tick
    keep = Keep(tuple(dict.fromkeys(entries)), sight, blasts)
    played = play_whole(env, dict(zip((LEARNER_TEAM, OPPONENT_TEAM), policies, strict=True)), report, keep=keep)
    return _once_per_play(played, first, env.ticks_per_step)


def _once_per_play(played: Played, first: int, step: int) -> Film:
    frames, start, info, ran, last, blasts = jax.device_get(
        (played.frames, played.start, played.info, played.played, played.tick, played.blasts)
    )
    count = int(ran.sum())
    return Film(
        {name: np.concatenate([start[name][None], x[:count]]) for name, x in frames.items()},
        np.minimum(first + step * np.arange(count + 1), int(last)),
        jax.tree.map(lambda x: x[:count], info),
        jax.tree.map(lambda x: x[:count], blasts),
    )


__all__ = ["Film", "film"]
