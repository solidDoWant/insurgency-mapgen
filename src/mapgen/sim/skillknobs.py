"""The skill knobs: every rule of the simulator that adds noise or models human behaviour has one name here.

A knob has one name, a default and the ledger row (`mapgen.sim.ledger`) that says where the default comes from. The
defaults read the constants the rules use, except the callout habits, which are picked here. Training always uses
the default of `damage.bot_scale`, 1: bots learn one damage model, so they play the same against bots and against
players. The server's own bot damage scale is never read into training.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, Literal

from mapgen.sim.level0loadout import MISREAD_CURVE
from mapgen.sim.settings import DEFAULT_AMMO_NOISE, DEFAULT_KNOBS, Concealment, SettingsError
from mapgen.sim.teamchannels import CHANNELS

DEFAULT_CONCEALMENT = Concealment()

# Operator picks, not measurements (the ledger row `perception.callout_habits`): half of the callouts are never made,
# and one that is made takes from no time to 3 s.
CALLOUT_CHANCE: Final = 0.5
CALLOUT_DELAY: Final = 1.5
CALLOUT_JITTER: Final = 1.5
# The order menu's mark on an enemy (the ledger row `perception.radial_markers`). A choice, not a measurement: one
# sighting in four is marked.
MARK_CHANCE: Final = 0.25
# Static reads of the server library: who gets the mark (units from the marker), the seconds between two marks of one
# player and until the same enemy can be marked again.
MARK_RANGE: Final = 950.0
MARK_WAIT: Final = 1.6
MARK_AGAIN: Final = 8.0
# Placeholders, not measurements (the ledger row `perception.map_look`): how often a player looks at the tactical
# map, and how long a look takes.
MAP_PERIOD: Final = 10.0
MAP_LOOK: Final = 1.0
# The share of scripted bots that stay beside a charge they have just seen. Picked by the operator, not measured.
CHARGE_STAYS: Final = 0.3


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
    SkillKnob("w42.weapon_misread", MISREAD_CURVE[2], "chance at the far range", "w42.weapon_misread"),
    SkillKnob(
        "smoke.concealment",
        DEFAULT_CONCEALMENT.smoke_density,
        "density per unit of depth",
        "perception.smoke_concealment",
    ),
    SkillKnob("damage.bot_scale", 1.0, "factor", "damage.bot_scale"),
    SkillKnob("team.mark_noise", CHANNELS.position_sigma, "units", "perception.callout_habits"),
    SkillKnob("team.callout_chance", CALLOUT_CHANCE, "chance", "perception.callout_habits"),
    SkillKnob("team.callout_delay", CALLOUT_DELAY, "seconds", "perception.callout_habits"),
    SkillKnob("team.callout_jitter", CALLOUT_JITTER, "seconds", "perception.callout_habits"),
    SkillKnob("team.mark_chance", MARK_CHANCE, "chance", "perception.radial_markers"),
    SkillKnob("team.map_period", MAP_PERIOD, "seconds", "perception.map_look"),
    SkillKnob("team.map_look", MAP_LOOK, "seconds", "perception.map_look"),
    SkillKnob("team.charge_stays", CHARGE_STAYS, "chance", "c4.scripted_stays"),
    # The habits of each bot (`mapgen.sim.habits`).
    SkillKnob("habit.place_error", DEFAULT_KNOBS.place_error, "factor", "sight.position_noise"),
    SkillKnob("habit.poor_light", DEFAULT_KNOBS.poor_light, "factor", "sight.darkness"),
    SkillKnob("habit.misread", DEFAULT_KNOBS.misread, "factor", "w42.armour_misread"),
    SkillKnob("habit.fire_memory", DEFAULT_KNOBS.fire_memory, "factor", "perception.seen_impacts"),
    SkillKnob("habit.callouts", DEFAULT_KNOBS.callouts, "factor", "perception.callout_habits"),
    SkillKnob("habit.callout_delay", DEFAULT_KNOBS.callout_delay, "factor", "perception.callout_habits"),
    SkillKnob("habit.notice", DEFAULT_KNOBS.notice, "factor", "perception.team_channels"),
    SkillKnob("habit.map_period", DEFAULT_KNOBS.map_period, "factor", "perception.map_look"),
    SkillKnob("habit.map_look", DEFAULT_KNOBS.map_look, "factor", "perception.map_look"),
    SkillKnob("habit.ammo_error", DEFAULT_KNOBS.ammo_error, "factor", "w12.ammo_count_noise"),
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


@dataclass(frozen=True)
class TeamSkills:
    """The skill knobs of what teammates tell each other (level 1).

    `mark_noise` is the standard deviation, in units, of the error on a position a bot marks for a teammate.
    `callout_chance` is the chance that a sighting is called out at all. A called sighting reaches the others after
    `callout_delay` seconds, give or take up to `callout_jitter` (uniform). The defaults are picked, not measured. A
    chance of 1 with a jitter of 0 is the exact channel: every sighting arrives after exactly the delay.

    `mark_chance` is the chance that a player marks an enemy of a sighting with the order menu, after the time a callout
    takes. The mark tells the teammates within `MARK_RANGE` the exact place of that enemy at once. 0 plays no marks.

    A player looks at the tactical map every `map_period` seconds (0: never) while it sees no enemy, and a look takes
    `map_look` seconds. `map_shows` is who it shows: the living players of the whole `team`, as in the game, or of the
    `squad` only.

    A scripted bot that sees a charge of another player stays where it is with a chance of its own, drawn once per bot
    from 0 to twice `charge_stays`; a learned bot's way is its own.
    """

    mark_noise: float = CHANNELS.position_sigma
    callout_chance: float = CALLOUT_CHANCE
    callout_delay: float = CALLOUT_DELAY
    callout_jitter: float = CALLOUT_JITTER
    mark_chance: float = MARK_CHANCE
    map_period: float = MAP_PERIOD
    map_look: float = MAP_LOOK
    map_shows: Literal["squad", "team"] = "team"
    charge_stays: float = CHARGE_STAYS

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mark_noise) and self.mark_noise >= 0.0):
            raise SettingsError(f"team.mark_noise must be a finite number of at least 0, not {self.mark_noise!r}")
        if not (math.isfinite(self.callout_chance) and 0.0 <= self.callout_chance <= 1.0):
            raise SettingsError(f"team.callout_chance must be a chance from 0 to 1, not {self.callout_chance!r}")
        if not (math.isfinite(self.mark_chance) and 0.0 <= self.mark_chance <= 1.0):
            raise SettingsError(f"team.mark_chance must be a chance from 0 to 1, not {self.mark_chance!r}")
        if not (math.isfinite(self.callout_delay) and self.callout_delay >= 0.0):
            raise SettingsError(f"team.callout_delay must be a finite number of at least 0, not {self.callout_delay!r}")
        if not (math.isfinite(self.callout_jitter) and 0.0 <= self.callout_jitter <= self.callout_delay):
            raise SettingsError(
                f"team.callout_jitter must be from 0 to the delay {self.callout_delay!r}, not {self.callout_jitter!r}"
            )

        if not (math.isfinite(self.charge_stays) and 0.0 <= self.charge_stays <= 0.5):
            raise SettingsError(f"team.charge_stays must be a chance from 0 to 0.5, not {self.charge_stays!r}")
        for name in ("map_period", "map_look"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"team.{name} must be a finite number of at least 0, not {value!r}")
        if self.map_shows not in ("squad", "team"):
            raise SettingsError(f"team.map_shows must be 'squad' or 'team', not {self.map_shows!r}")


DEFAULT_TEAM_SKILLS: Final = TeamSkills()
