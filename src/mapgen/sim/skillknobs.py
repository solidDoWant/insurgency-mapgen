"""The skill knobs: every rule of the simulator that adds noise or models human behaviour has one name here.

A knob has one name, a default and the ledger row (`mapgen.sim.ledger`) that says where the default comes from. The
defaults read the constants the rules already use, so a run that sets no knob plays as before. Training always uses
the default of `damage.bot_scale`, 1: bots learn one damage model, so they play the same against bots and against
players. The server's own bot damage scale is never read into training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from mapgen.sim.level0loadout import MISREAD_CURVE
from mapgen.sim.settings import DEFAULT_AMMO_NOISE, DEFAULT_KNOBS, Concealment, SettingsError

DEFAULT_CONCEALMENT = Concealment()


@dataclass(frozen=True)
class SkillKnob:
    """One named knob: its default, its unit and the ledger row that sources the default."""

    name: str
    default: float
    unit: str
    ledger_id: str


SKILL_KNOBS: Final[tuple[SkillKnob, ...]] = (
    SkillKnob("aim.reaction_time", DEFAULT_KNOBS.reaction_time, "seconds", "aim.reaction_time"),
    SkillKnob("aim.tracking_lag", DEFAULT_KNOBS.tracking_lag, "seconds", "aim.tracking_lag"),
    SkillKnob("aim.spread", DEFAULT_KNOBS.aim_spread, "degrees", "aim.error.human"),
    SkillKnob("aim.turn_rate", DEFAULT_KNOBS.turn_rate, "degrees per second", "view.turn_rate.human"),
    SkillKnob("w12.ammo_count_noise.shot", DEFAULT_AMMO_NOISE.shot, "rounds", "w12.ammo_count_noise"),
    SkillKnob("w12.ammo_count_noise.under_fire", DEFAULT_AMMO_NOISE.under_fire, "rounds", "w12.ammo_count_noise"),
    SkillKnob(
        "w12.ammo_count_noise.per_burst_round", DEFAULT_AMMO_NOISE.per_burst_round, "rounds", "w12.ammo_count_noise"
    ),
    SkillKnob("w42.armour_misread", MISREAD_CURVE[2], "chance at the far range", "w42.armour_misread"),
    SkillKnob(
        "smoke.concealment",
        DEFAULT_CONCEALMENT.smoke_density,
        "density per unit of depth",
        "perception.smoke_concealment",
    ),
    SkillKnob("damage.bot_scale", 1.0, "factor", "damage.bot_scale"),
)
KNOB_BY_NAME: Final = {k.name: k for k in SKILL_KNOBS}


@dataclass(frozen=True)
class SkillOverrides:
    """The skill knobs of the level-0 episode that the aim knobs (`Level0Knobs`) do not carry."""

    armour_misread: float = MISREAD_CURVE[2]
    bot_scale: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.armour_misread) and 0.0 <= self.armour_misread <= 1.0):
            raise SettingsError(f"w42.armour_misread must be a chance from 0 to 1, not {self.armour_misread!r}")
        if not (math.isfinite(self.bot_scale) and self.bot_scale >= 0.0):
            raise SettingsError(f"damage.bot_scale must be a finite number of at least 0, not {self.bot_scale!r}")


DEFAULT_SKILLS: Final = SkillOverrides()
