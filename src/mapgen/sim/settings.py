"""The game settings the simulated checkpoint rules read, and the engagement model's parameters.

Every game value is a console variable (cvar) of the Insurgency server, read from
a round server by the operator; the field comment names the cvar. Movement
speeds are not here: the game hard-codes them, and `mapgen.model.navgraph` keeps
the estimates. A *profile* is a named set of settings: `round-server` (the
default) matches our round servers, `owner-server` the owner's servers.

Two fields are not game values and have no source in the game files: the
cache's destroy time and the chance of a counterattack when `counterattack_always`
is off. They are model choices, kept here so calibration or the owner can change
them in one place.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, fields, replace
from typing import Final


class SettingsError(ValueError):
    """The profile name is not known, or a setting is out of range."""


@dataclass(frozen=True)
class GameSettings:
    # mp_cp_capture_time: seconds for one attacker to capture a zone.
    capture_time: float = 30.0
    # mp_cp_speedup_rate: capture speed-up for each attacker after the first.
    speedup_rate: float = 0.25
    # mp_cp_speedup_max: the number of attackers after which more add nothing.
    speedup_max: int = 5
    # mp_checkpoint_counterattack_capture_speedup: how much faster the defending bots capture in a counterattack.
    counterattack_capture_speedup: float = 2.0
    # mp_checkpoint_counterattack_disable (1 turns counterattacks off).
    counterattack_disable: bool = True
    # mp_checkpoint_counterattack_always.
    counterattack_always: bool = False
    # Model choice: chance of a counterattack after a capture when `counterattack_always` is off.
    counterattack_chance: float = 1.0
    # mp_checkpoint_counterattack_delay, _delay_finale: seconds from a capture to the counterattack.
    counterattack_delay: float = 12.0
    counterattack_delay_finale: float = 20.0
    # mp_checkpoint_counterattack_duration, _duration_finale: seconds a counterattack lasts.
    counterattack_duration: float = 65.0
    counterattack_duration_finale: float = 120.0
    # Model choice, not a cvar: seconds the counterattack's round clock runs past its delay and duration (the
    # game shows about mp_checkpoint_counterattack_duration plus 10 s), so a counterattack ends before its clock.
    counterattack_clock_extra: float = 10.0
    # mp_wave_count_attackers, mp_wave_count_defenders, mp_wave_count_defenders_per_obj: reinforcement waves.
    wave_count_attackers: int = 10
    wave_count_defenders: int = 20
    wave_count_defenders_per_obj: int = 5
    # mp_wave_dpr_attackers, mp_wave_dpr_defenders and their _finale values: the dead ratio that calls a wave.
    wave_dpr_attackers: float = 0.2
    wave_dpr_defenders: float = 0.2
    wave_dpr_attackers_finale: float = 0.1
    wave_dpr_defenders_finale: float = 0.1
    # mp_wave_capture_increment: waves the attackers get for each capture.
    wave_capture_increment: int = 0
    # mp_roundtime: seconds for each objective (the game resets the clock at each capture; the game default is
    # 210, our servers use 900).
    round_time: float = 900.0
    # mp_timer_preround: seconds of the freeze before a round starts (kept for the profiles; the simulated
    # round starts after it).
    preround_time: float = 15.0
    # Model choice: seconds an attacker must stay at a cache to destroy it.
    cache_destroy_time: float = 5.0
    # bm2_respawn placement of the defenders' waves (the owner's servers). Off: they appear in the stage's spawn zone.
    bm2_respawn: bool = False
    # sm_botspawn_objmax, sm_botspawn_next (kept for the plugin's retry step), sm_botspawn_capped.
    bm2_objmax: float = 400.0
    bm2_retry_step: float = 50.0
    bm2_retry_extra: float = 350.0
    bm2_capped: float = 500.0


ROUND_SERVER: Final = GameSettings()
OWNER_SERVER: Final = replace(GameSettings(), counterattack_disable=False, bm2_respawn=True, preround_time=7.0)
PROFILES: Final[dict[str, GameSettings]] = {"round-server": ROUND_SERVER, "owner-server": OWNER_SERVER}


def profile(name: str) -> GameSettings:
    try:
        return PROFILES[name]
    except KeyError:
        raise SettingsError(f"unknown settings profile {name!r}; known: {sorted(PROFILES)}") from None


@dataclass(frozen=True)
class EngagementParams:
    """Every parameter of the engagement model, in one place for calibration to fit.

    The chance that a shooter kills a target in a tick is `1 - exp(-rate * TICK)`
    with `rate = base_rate[weapon] * distance_factor * exposure * target stance
    factor * shooter stance factor`, and the shooter must have seen the target
    for `reaction_time` seconds first. `distance_factor` is
    `1 / (1 + (distance / half_distance[weapon]) ** 2)`.
    """

    # Kills per second at point-blank range with the whole target visible.
    base_rate: tuple[tuple[str, float], ...] = (("rifle", 0.9), ("smg", 0.8), ("shotgun", 1.2), ("sniper", 0.6))
    # Distance (units) at which the weapon is half as deadly.
    half_distance: tuple[tuple[str, float], ...] = (
        ("rifle", 1200.0),
        ("smg", 700.0),
        ("shotgun", 350.0),
        ("sniper", 3000.0),
    )
    # Seconds a target must have been in view before the shooter can hit it.
    reaction_time: float = 0.3
    # Multiplier on the chance to hit a target, and on the shooter's own rate, by stance.
    target_stance: tuple[tuple[str, float], ...] = (("stand", 1.0), ("crouch", 0.7))
    shooter_stance: tuple[tuple[str, float], ...] = (("stand", 1.0), ("crouch", 1.15))

    def lookup(self, table: str, key: str) -> float:
        value: float = dict(getattr(self, table))[key]
        return value


@dataclass(frozen=True)
class AmmoNoise:
    """How wrong a player's count of the rounds in its gun gets.

    Players see no exact count in the game; they count their shots. Each round fired moves the estimate
    by one round plus a random error with a standard deviation of `shot + under_fire * (shot at) +
    per_burst_round * (rounds already fired in this burst)`; the errors of the rounds of one tick add as
    independent errors. A reload gives the player the new count. The values are interim until calibration
    fits them.
    """

    # Standard deviation, in rounds, of the error of one round fired.
    shot: float = 0.1
    # Extra standard deviation of each round fired while an enemy shoots at the player.
    under_fire: float = 0.2
    # Extra standard deviation for each round already fired in the current burst.
    per_burst_round: float = 0.01

    def __post_init__(self) -> None:
        for name in ("shot", "under_fire", "per_burst_round"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")


DEFAULT_AMMO_NOISE: Final = AmmoNoise()


@dataclass(frozen=True)
class Level0Knobs:
    """One agent's level-0 skill knobs: the limits on how it reacts and aims, set at run time.

    The defaults are interim values until calibration fits them on the puppet baselines.
    """

    # Seconds from a new aim target to the first turn toward it.
    reaction_time: float = EngagementParams().reaction_time
    # Standard deviation, in degrees, of the error drawn for every new aim target.
    aim_spread: float = 1.5
    # Seconds: the agent aims at where the target was this long ago.
    tracking_lag: float = 0.1
    # Degrees per second the view turns at most.
    turn_rate: float = 360.0

    def __post_init__(self) -> None:
        for name in ("reaction_time", "aim_spread", "tracking_lag"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")
        if not (math.isfinite(self.turn_rate) and self.turn_rate > 0.0):
            raise SettingsError(f"turn_rate must be a finite number above 0, not {self.turn_rate!r}")

    def as_dict(self) -> dict[str, float]:
        """The knobs by name, for the JSON outputs."""
        return {
            "reaction_time": self.reaction_time,
            "aim_spread": self.aim_spread,
            "tracking_lag": self.tracking_lag,
            "turn_rate": self.turn_rate,
        }


DEFAULT_KNOBS: Final = Level0Knobs()


@dataclass(frozen=True)
class SettingRange:
    """The range of one numeric server setting: the lowest, the usual and the highest value a server runs.

    The centre is the value of the default profile. Integer settings take whole numbers.
    """

    low: float
    centre: float
    high: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low <= self.centre <= self.high):
            raise SettingsError(
                f"a range needs low <= centre <= high, not {self.low!r}, {self.centre!r}, {self.high!r}"
            )


# The numeric settings the simulator models as inputs, by `GameSettings` field. The ends are the values the
# game's cvars allow in practice and the values the owner's servers use.
SETTING_RANGES: Final[dict[str, SettingRange]] = {
    "capture_time": SettingRange(15.0, 30.0, 60.0),
    "speedup_rate": SettingRange(0.0, 0.25, 0.5),
    "speedup_max": SettingRange(3, 5, 8),
    "counterattack_capture_speedup": SettingRange(1.0, 2.0, 3.0),
    "counterattack_delay": SettingRange(6.0, 12.0, 24.0),
    "counterattack_delay_finale": SettingRange(10.0, 20.0, 40.0),
    "counterattack_duration": SettingRange(45.0, 65.0, 90.0),
    "counterattack_duration_finale": SettingRange(80.0, 120.0, 160.0),
    "wave_count_attackers": SettingRange(5, 10, 20),
    "wave_count_defenders": SettingRange(10, 20, 40),
    "wave_count_defenders_per_obj": SettingRange(2, 5, 10),
    "wave_dpr_attackers": SettingRange(0.1, 0.2, 0.4),
    "wave_dpr_defenders": SettingRange(0.1, 0.2, 0.4),
    "wave_dpr_attackers_finale": SettingRange(0.05, 0.1, 0.2),
    "wave_dpr_defenders_finale": SettingRange(0.05, 0.1, 0.2),
    "round_time": SettingRange(600.0, 900.0, 1200.0),
}

# The on/off settings: each takes both values.
SETTING_SWITCHES: Final[tuple[str, ...]] = ("counterattack_disable", "counterattack_always", "bm2_respawn")


def _field_types() -> dict[str, type]:
    return {f.name: type(getattr(ROUND_SERVER, f.name)) for f in fields(GameSettings)}


def setting_points(name: str) -> tuple[float, float, float]:
    """The sweep points of a numeric setting: its low end, its centre and its high end."""
    try:
        r = SETTING_RANGES[name]
    except KeyError:
        raise SettingsError(f"no range for setting {name!r}; known: {sorted(SETTING_RANGES)}") from None
    return (r.low, r.centre, r.high)


def sweep_settings(name: str, base: GameSettings = ROUND_SERVER) -> tuple[GameSettings, GameSettings, GameSettings]:
    """`base` with one numeric setting at its low end, its centre and its high end."""
    kind = _field_types()[name] if name in SETTING_RANGES else float
    return tuple(replace(base, **{name: kind(v)}) for v in setting_points(name))  # type: ignore[return-value]


def sample_settings(seed: int, base: GameSettings = ROUND_SERVER) -> GameSettings:
    """Draw the modelled settings for one episode: each numeric one uniform in its range, each switch a coin.

    The same seed gives the same draw. Settings not in the tables keep their value from `base`.
    """
    rng = random.Random(seed)
    kinds = _field_types()
    values: dict[str, object] = {}
    for name in sorted(SETTING_RANGES):
        r = SETTING_RANGES[name]
        values[name] = rng.randint(int(r.low), int(r.high)) if kinds[name] is int else rng.uniform(r.low, r.high)
    for name in SETTING_SWITCHES:
        values[name] = rng.random() < 0.5
    return replace(base, **values)  # type: ignore[arg-type]
