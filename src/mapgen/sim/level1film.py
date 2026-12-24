"""The log of a play that the exam of level 1 counts from: the play is one call on the device
(`mapgen.sim.level1loop`), and the host reads its log once, after it."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import jax
import numpy as np

from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Env
from mapgen.sim.level1loop import Keep, Played, play_whole


class Film(NamedTuple):
    """A play, read to the host. `frames` (T+1 x R x ...) are the entries before the first decision and after each of
    the T decisions, `ticks` (T+1) their ticks and `taken` (T x R x A) the health that each agent lost
    in each decision."""

    frames: dict[str, np.ndarray[Any, Any]]
    ticks: np.ndarray[Any, Any]
    taken: np.ndarray[Any, Any] | None
    blasts: Any  # `level1blast.Did`, T x R, of a play that followed them


def _common(env: Level1Env) -> list[tuple[str | int, str]]:
    """What every log holds, whoever reads it. What a log holds is part of the program, so plays that kept only what
    their reader needs would each compile a program of their own."""
    batch = env.batch
    entries: list[tuple[str | int, str]] = [
        ("core", n)
        for n in ("alive", "area_index", "round_over", "health", "respawns", "explosive_count")
        if n in batch.state
    ]
    if env.config.combat:
        entries += [(batch.hooks.index(env._engagement), n) for n in ("gun_shots", "gun_kind")]
    if env._cache_health is not None:
        entries.append((batch.hooks.index(env._cache_health), "left"))
    return entries


def film(
    env: Level1Env,
    policies: Sequence[Any],
    entries: Sequence[tuple[str | int, str]] = (),
    *,
    blasts: int = LEARNER_TEAM,
) -> Film:
    """Play `env` to its end, the learners' team by the first of `policies` and the other one by the second, and read
    the log. `entries` is what it has to hold beside the common ones and who sees whom. The blasts to and by the team
    `blasts` are followed when the environment records their damage."""
    first = env.batch.tick
    keep = Keep(tuple(dict.fromkeys((*_common(env), *entries))), True, env.records_blasts, taken=True)
    played = play_whole(env, dict(zip((LEARNER_TEAM, OPPONENT_TEAM), policies, strict=True)), keep=keep, blasts=blasts)
    return _once_per_play(played, first, env.ticks_per_step)


def _once_per_play(played: Played, first: int, step: int) -> Film:
    frames, start, taken, ran, last, blasts = jax.device_get(
        (played.frames, played.start, played.taken, played.played, played.tick, played.blasts)
    )
    count = int(ran.sum())
    return Film(
        {name: np.concatenate([start[name][None], x[:count]]) for name, x in frames.items()},
        np.minimum(first + step * np.arange(count + 1), int(last)),
        taken[:count],
        jax.tree.map(lambda x: x[:count], blasts),
    )


__all__ = ["Film", "film"]
