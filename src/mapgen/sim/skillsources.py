"""Skill sources: the unit the level-0 trainer works with (`docs/design/level-0-curriculum.md`).

A skill source has an episode sampler, the outcome rewards its episodes pay, an exam and a scripted reference. Each
source gives one verdict. A **skill** is one thing level 0 does for an order; an **aggregate** mixes the sources of
its group and, after it trains, runs their exams again; a **single** stage is a group of one, so it is its own
aggregate.

`LEVEL0_SOURCES` declares the ten level-0 stages in the order they train. A source's sampler, exam and reference
are those of the curriculum stage named by `stage` (its environment draws the episodes, its declaration holds the
exam rules, and the exam compares with that stage's scripted benchmark). A source whose sampler is not built yet
has no stage and pays no terms: the trainer neither trains nor rehearses it until it has one.

While a stage trains, a share of each batch rehearses finished sources (`rehearsed_sources`): the aggregates and
single stages that finished, and the finished skills of the stage's own group. That keeps the rehearsal to a few
sources: one per finished group, plus the few skills of the group being trained.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from mapgen.sim.curriculum import (
    LEVEL0_AIM,
    LEVEL0_GRENADES,
    LEVEL0_LADDERS,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
    LEVEL0_STATIC_FIRE,
    LEVEL0_TRACK,
    LEVEL0_TURN,
    LEVEL0_WALK,
    OUTCOME_TERMS,
    STAGE_REWARD_TERMS,
)

SourceKind = Literal["skill", "aggregate", "single"]
# The most sources a stage rehearses: the finished groups' aggregates and the current group's finished skills.
MAX_REHEARSED: Final = 5


@dataclass(frozen=True)
class SkillSource:
    """One level-0 skill source or aggregate."""

    name: str
    kind: SourceKind
    # The group the source belongs to. An aggregate's group is the group it mixes; a single stage is its own group.
    group: str
    # The outcome terms its episodes pay (`curriculum.OUTCOME_TERMS`). Empty only while the sampler is not built.
    rewards: tuple[str, ...]
    # The curriculum stage whose environment, exam and reference serve the source today (None: not built yet).
    stage: str | None
    # An aggregate's sources: their exams run again on its best checkpoint (the retention check).
    members: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if unknown := sorted(set(self.rewards) - set(OUTCOME_TERMS)):
            raise ValueError(f"source {self.name!r}: {unknown} are not outcome terms")
        if self.stage is not None and not self.rewards:
            raise ValueError(f"source {self.name!r}: a source with a sampler pays at least one outcome term")
        if (self.kind == "aggregate") != bool(self.members):
            raise ValueError(f"source {self.name!r}: an aggregate, and only an aggregate, has members")


_MOVE: Final = ("goal", "time", "fall")
# The aim group's damage outcome: the health the bot's rounds removed from the target.
_DAMAGE: Final = ("hit",)

LEVEL0_SOURCES: Final[tuple[SkillSource, ...]] = (
    SkillSource("walk", "skill", "movement", _MOVE, LEVEL0_WALK.name),
    SkillSource("ladders", "skill", "movement", _MOVE, LEVEL0_LADDERS.name),
    SkillSource("movement", "aggregate", "movement", _MOVE, LEVEL0_MOVEMENT.name, ("walk", "ladders")),
    SkillSource("turn", "skill", "aim", ("on_point", "time"), LEVEL0_TURN.name),
    SkillSource("static-fire", "skill", "aim", (*_DAMAGE, "against_order"), LEVEL0_STATIC_FIRE.name),
    SkillSource("track", "skill", "aim", _DAMAGE, LEVEL0_TRACK.name),
    SkillSource("aim", "aggregate", "aim", _DAMAGE, LEVEL0_AIM.name, ("turn", "static-fire", "track")),
    SkillSource(
        "move-and-shoot",
        "aggregate",
        "move-and-shoot",
        ("hit", "goal", "time"),
        LEVEL0_MOVE_AND_SHOOT.name,
        ("movement", "aim"),
    ),
    SkillSource(
        "positional", "single", "positional", STAGE_REWARD_TERMS[LEVEL0_POSITIONAL.name], LEVEL0_POSITIONAL.name
    ),
    # The share of the blast's damage that reaches the target: the grenade stage's damage outcome.
    SkillSource("grenades", "single", "grenades", _DAMAGE, LEVEL0_GRENADES.name),
)


def source_named(name: str, sources: Sequence[SkillSource] = LEVEL0_SOURCES) -> SkillSource:
    """The source called `name`. Raises `KeyError` for an unknown name."""
    for source in sources:
        if source.name == name:
            return source
    raise KeyError(f"no skill source {name!r}")


def source_of_stage(stage: str, sources: Sequence[SkillSource] = LEVEL0_SOURCES) -> SkillSource | None:
    """The source a curriculum stage trains (None: the stage trains no declared source)."""
    return next((s for s in sources if s.stage == stage), None)


def rehearsed_sources(
    current: str, finished: Collection[str], sources: Sequence[SkillSource] = LEVEL0_SOURCES
) -> tuple[str, ...]:
    """The names of the sources the stage training `current` rehearses, in table order: every finished aggregate
    and single stage, and the finished skills of `current`'s group. `finished` names the sources that passed (or
    that the run advanced past)."""
    group = source_named(current, sources).group
    return tuple(
        s.name for s in sources if s.name != current and s.name in finished and (s.kind != "skill" or s.group == group)
    )


# The source each PPO stage of `trainer.stage_start` trains, by the stage's short name.
TRAINER_STAGE_SOURCES: Final = {
    "walk": "walk",
    "ladders": "ladders",
    "movement": "movement",
    "turn": "turn",
    "static-fire": "static-fire",
    "track": "track",
    "aim": "aim",
    "shoot": "move-and-shoot",
    "positional": "positional",
}


def starts_group(previous: str | None, stage: str, sources: Sequence[SkillSource] = LEVEL0_SOURCES) -> bool:
    """Whether the stage `stage` is the first of its group after the stage `previous` (both by the short names of
    `TRAINER_STAGE_SOURCES`; None: no earlier stage is known). The noise of the policy resets at such a stage and
    is carried inside a group."""
    if previous is None or previous not in TRAINER_STAGE_SOURCES:
        return True
    return (
        source_named(TRAINER_STAGE_SOURCES[previous], sources).group
        != source_named(TRAINER_STAGE_SOURCES[stage], sources).group
    )
