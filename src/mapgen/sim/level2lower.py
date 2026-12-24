"""The frozen lower levels under level 2: which ones a run names, and how its rounds play them.

`Level2Config.lower` names each lower level as `scripted` or as a checkpoint by path and sha256 (`LowerLevels`, checked
by `mapgen.sim.level2pin` before a run starts). `mapgen.sim.level2load` loads them, once per process, so a rollout
worker needs only the names. The rounds stay level 2's own: its bots, guns, rules, spawns and settings
(`level1env.OuterRounds`). Only who decides for a commanded bot changes:

- With a learned level 1, each decision step the network reads what its own environment lets a bot know
  (`Level1Env.observation`) and gives its goals and heads. Level 2's orders reach it by `mapgen.sim.level2held`.
- With a learned level 0, that network turns, moves and fires the bot (`Level0Hook`), under a learned or the scripted
  level 1.

Every commanded side plays the same lower levels, so two commanders differ only in what they order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Protocol

import numpy as np
from flax.errors import FlaxError

from mapgen.sim.explosives import ExplosiveTables, no_throws
from mapgen.sim.features import CurriculumStage
from mapgen.sim.hullfield import HullField
from mapgen.sim.level1env import Action, Level1Config, Level1Env, Level1Episode, Observation, OuterRounds
from mapgen.sim.settings import Level0Knobs


class LowerLevelError(ValueError):
    """A lower-level checkpoint that level 2 cannot play."""


MISFIT: Final = "the level-1 checkpoint does not fit what level 2 gives it to read: {}"


@dataclass(frozen=True)
class PlayedLower:
    """The loaded lower levels; None for a scripted one."""

    level1: Level1Config | None = None
    policy: Any = None  # `mapgen.sim.level1learned.LearnedLevel1Policy`
    level0: Any = None  # `mapgen.sim.level1exam.LiveLevel0`

    def act(self, obs: Observation) -> Action:
        """What the learned level 1 orders on `obs`."""
        assert self.policy is not None
        try:
            return self.policy(obs)
        except FlaxError as error:
            raise LowerLevelError(MISFIT.format(error)) from error


class Lower(Protocol):
    """The lower levels by name (`mapgen.sim.level2pin.LowerLevels`)."""

    def load(self) -> PlayedLower:
        """The levels, loaded from their files."""


def played(lower: Lower | None) -> PlayedLower:
    """The lower levels that `Level2Config.lower` names, loaded; the scripted ones for None."""
    return PlayedLower() if lower is None else lower.load()


def level1_env(
    lower: PlayedLower,
    outer: OuterRounds,
    *,
    stage: CurriculumStage,
    kit: Sequence[tuple[str, int]],
    rounds: int,
    seed: int,
    first_round: int,
    knobs: Sequence[Level0Knobs],
    explosive_tables: ExplosiveTables | None,
    hull_field: HullField | None,
) -> Level1Env:
    """Level 1's environment over the rounds `outer` of a level-2 `stage`. Each bot has the `knobs` of its
    level-2 skill, as under the scripted skills. When the stage has no explosives and the network
    reads grenades, it reads that there are none: nobody carries one."""
    assert lower.level1 is not None
    config, features = lower.level1, stage.features
    learned = config.stage.features
    if explosive_tables is None and any(replace(learned.explosives, flash=learned.flash).enabled()):
        features = replace(features, explosives=learned.explosives, flash=learned.flash)
        explosive_tables, kit = no_throws(outer.sim_map), ()
        if outer.kits is not None:
            outer = replace(outer, kits=replace(outer.kits, explosives=np.zeros_like(outer.kits.explosives)))
    config = replace(
        config,
        stage=replace(stage, features=features),
        rounds=rounds,
        opponents="goals",
        episode_seconds=outer.time_limit,
        kit=tuple(kit),
        scripted_fire=False,
        scripted_launcher=False,
        sights=outer.sights,
        jumping=outer.jumping,
        supply=False,
        low_light=outer.low_light,
    )
    level0 = lower.level0
    return Level1Env(
        outer.sim_map,
        config,
        seed,
        first_round=first_round,
        explosive_tables=explosive_tables,
        level0=None if level0 is None else level0.plug,
        rays=0 if level0 is None else level0.rays,
        episode=Level1Episode(
            tuple(knobs),
            outer.settings,
            low_light=outer.low_light_strength,
        ),
        hull_field=hull_field,
        outer=outer,
    )


__all__ = ["Lower", "LowerLevelError", "PlayedLower", "level1_env", "played"]
