"""The game settings the simulated checkpoint rules read, and the engagement model's parameters.

Every game value is a console variable (cvar) of the Insurgency server, read from
a round server by the operator; the field comment names the cvar. Movement
speeds are not here: the game hard-codes them, and `mapgen.model.navgraph` keeps
the estimates. A *profile* is a named set of settings. `owner-server`, which training and exams play, is read from the
settings file of the owner's server (`mapgen.sim.server_settings`). It holds the game's own rules with that server's
values; what the server's plugins do is off. `round-server`, the class's defaults, matches the
round servers of engine checks and calibration, which run no plugin.

One field is not a game value and has no source in the game files: the cache's destroy
time. It is a model choice, kept here so calibration or the owner can change it.
"""

from __future__ import annotations

import math
import os
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any, Final, NamedTuple

from mapgen.sim import server_settings


class SettingsError(ValueError):
    """The profile name is not known, or a setting is out of range."""


@dataclass(frozen=True)
class GameSettings:
    # mp_cp_capture_time: seconds for one attacker to capture a zone.
    capture_time: float = 30.0
    # mp_cp_speedup_rate: capture speed-up for each player that the larger team in the zone is more than one ahead.
    speedup_rate: float = 0.25
    # mp_cp_speedup_max: the most such players that count (`mapgen.sim.checkpoint.capture_speed`).
    speedup_max: int = 5
    # mp_checkpoint_counterattack_capture_speedup: how much faster the defending bots move the progress with no
    # attacker in the zone.
    counterattack_capture_speedup: float = 2.0
    # mp_checkpoint_counterattack_disable (1 turns counterattacks off).
    counterattack_disable: bool = True
    # mp_checkpoint_counterattack_always.
    counterattack_always: bool = False
    # mp_coop_lobbysize: the game's own draw of a counterattack counts no more attackers in the team than this
    # (`mapgen.sim.checkpoint.counterattack_odds`).
    lobby_size: int = 6
    # The chance of a counterattack that a map sets for itself, used when `counterattack_always` is off. None: the
    # game's own chance, from the attackers alive (`mapgen.sim.checkpoint.counterattack_odds`).
    counterattack_chance: float | None = None
    # mp_checkpoint_counterattack_delay, _delay_finale: seconds from a capture to the first wave of defenders.
    counterattack_delay: float = 12.0
    counterattack_delay_finale: float = 20.0
    # mp_checkpoint_counterattack_wave_finale: seconds from the first to the second wave on the last stage.
    counterattack_wave_finale: float = 60.0
    # mp_checkpoint_counterattack_duration, _duration_finale: seconds a counterattack lasts, from the capture.
    counterattack_duration: float = 65.0
    counterattack_duration_finale: float = 120.0
    # Model choice, not a cvar: seconds the counterattack's round clock runs past its duration (the
    # game shows about mp_checkpoint_counterattack_duration plus 10 s), so a counterattack ends before its clock.
    counterattack_clock_extra: float = 10.0
    # The dead of both teams respawn when a stage is taken and the round goes on (the engine's rule; no cvar). Off
    # only for a curriculum stage that switches respawns off (`mapgen.sim.features`).
    capture_respawns: bool = True
    # mp_roundtime: seconds for each objective (the game resets the clock at each capture; the game default is
    # 210, our servers use 900).
    round_time: float = 900.0
    # mp_timer_preround: seconds of the freeze before a round starts (kept for the profiles; the simulated
    # round starts after it).
    preround_time: float = 15.0
    # mp_spawnprotectontime: seconds from its spawn that an attacker in its spawn zone cannot be hurt by other players
    # (`mapgen.sim.jaxprotection`); 0 for never.
    spawn_protect_time: float = 30.0
    # mp_restricted_area_wpn_time: seconds in the enemy's spawn area until the weapon goes down
    # (`mapgen.sim.jaxrestricted`).
    restricted_area_time: float = 3.0
    # What a player earns in play (`mapgen.sim.supply`). mp_supply_gain: whether anything is paid. mp_supply_token_max:
    # the most supply points a player ever gets, those of the start included. mp_supply_gain_kill_assist_threshold and
    # _amount: the points for each so many kills and assists. mp_supply_gain_obj_cap: the points for a capture.
    supply_gain: bool = True
    supply_token_max: int = 30
    supply_kill_threshold: int = 5
    supply_kill_amount: int = 1
    supply_capture_amount: int = 1
    # Model choice: seconds an attacker must stay at a cache to destroy it.
    cache_destroy_time: float = 5.0
    # bm2_respawn placement of the defenders that respawn (the owner's servers). Off: they appear in the stage's spawn
    # zone.
    bm2_respawn: bool = False
    # sm_botspawn_objmax, sm_botspawn_next (kept for the plugin's retry step), sm_botspawn_capped.
    bm2_objmax: float = 400.0
    bm2_retry_step: float = 50.0
    bm2_retry_extra: float = 350.0
    bm2_capped: float = 500.0
    # How the defenders respawn. "game": the game's rule, at a capture (`capture_respawns`). "lives": the bm2_respawn
    # plugin's shared pool of lives, one bot at a time (`mapgen.sim.checkpoint`); the attackers keep the game's rule.
    respawn_mode: str = "game"
    # sm_respawn_lives_team_ins_player_count_NN: lives in the defenders' pool for each attacker (our servers: 15).
    lives_per_player: int = 15
    # sm_respawn_delay_team_ins: seconds from a bot's death to its respawn.
    respawn_delay: float = 1.0
    # sm_respawn_reinforce_time, _subsequent: seconds of the first and of each later reinforcement countdown.
    reinforce_time: float = 360.0
    reinforce_time_subsequent: float = 300.0
    # sm_respawn_reinforce_multiplier, _multiplier_base: the pool is low (the countdown runs) at or below
    # pool size // multiplier + base lives.
    reinforce_multiplier: int = 3
    reinforce_multiplier_base: int = 18
    # sm_respawn_counterattack_type 2 (and the final counterattack's type): while the counterattack runs the
    # defenders' pool is unbounded. Only in lives mode.
    counterattack_infinite_pool: bool = False
    # mp_friendlyfire_damage: the factor on the damage a player does to another player of its team. The library
    # registers 0.25 and our server cfgs do not set it. Damage to an enemy or to oneself is not scaled.
    friendly_fire_damage: float = 0.25
    # mp_friendlyfire_damage_spawnarea: the factor used instead when either player is in a spawn zone of its team.
    friendly_fire_damage_spawn_area: float = 0.0
    # mp_friendlyfire_explosives: whether a player's blast also sets off the lying grenades of its team-mates.
    # The library registers 0, our server sets 1.
    friendly_fire_explosives: bool = False
    # mp_player_resupply_coop_delay_base, _max, _penalty: seconds from one resupply of a player to the next: the base
    # plus the penalty for each resupply it had in this life, at most the maximum (`mapgen.sim.jaxresupply`).
    resupply_delay: float = 15.0
    resupply_delay_max: float = 15.0
    resupply_penalty: float = 0.0
    # mp_player_resupply_coop_grace, _grace_initial: seconds from a spawn in which the first resupplies follow each
    # other quickly, and the same for a player that has not left the spawn zone. Our server cfgs set neither.
    resupply_grace: float = 15.0
    resupply_grace_initial: float = 30.0
    # What a play reads of the movement and damage rules (`PlayValues`, the same names).
    # sv_stopspeed_prone: friction takes at least this speed times the friction each second from a player who does not
    # stand. (`sv_stopspeed`, for one who stands, is set to 75 by the theater at each load, over the server's value.)
    stop_speed_low: float = 45.0
    # sv_crawl_grace_timer: a crawl longer than this lowers the weapon.
    crawl_grace: float = 0.25
    # player_slide_speedfrac_max: the top speed of a slide, over the slide speed of the kit's weight.
    slide_speedfrac_max: float = 1.5
    # player_slide_speedfrac_warmup: the fraction that a slide has come down to when it ends.
    slide_speedfrac_warmup: float = 1.0
    # player_slide_warmup_interval: the last part of a slide, as a share of its length, in which it comes down.
    slide_warmup_interval: float = 0.15
    # mp_fall_speed_safe, mp_fall_speed_fatal: the health lost on landing at speed v is 100 * (v - safe) /
    # (fatal - safe), none at or below the safe speed (`FallingDamageForSpeed`).
    fall_speed_safe: float = 560.0
    fall_speed_fatal: float = 720.0
    # mp_fall_damage_threshold: a fall that would cost less than this costs nothing.
    fall_damage_threshold: float = 0.0
    # ins_cache_health: the health of a new weapon cache.
    cache_health: float = 200.0
    # func_breakdmg_bullet, _club, _explosive: what a breakable loses for each point of damage.
    breakdmg_bullet: float = 0.5
    breakdmg_club: float = 1.5
    breakdmg_explosive: float = 1.25
    # sv_slowonhit: whether a hit slows the one it hits (0 is off).
    slow_on_hit: int = 1
    # player_slide_probe_dot: a slide that meets something ends when at least this share of its way leads into it (the
    # cosine of the angle to the normal of what it meets).
    slide_probe_dot: float = 0.1
    # player_slide_sample_period, player_slide_impact_epsilon: a slide ends that got less far than this in this time.
    slide_sample_period: float = 0.1
    slide_impact_epsilon: float = 8.0
    # What a stock bot sees and how it turns and calms down (`mapgen.sim.jaxstock.StockSettings`, the same names
    # without `stock_`). bot_silhouette_range_close, _light_threshold_low, _medium.
    stock_dark_near: float = 1200.0
    stock_light_low: float = 0.4
    stock_light_medium: float = 0.7
    # bot_aim_angularvelocity_base, _ooc: degrees a second in a fight, and else.
    stock_turn_fight: float = 920.0
    stock_turn_idle: float = 800.0
    # ins_bot_pathfollower_aimahead, bot_attack_aimtolerance_newthreat_time.
    stock_look_ahead: float = 240.0
    stock_newthreat: float = 0.8
    # ins_bot_arousal_suppression_falloff, _combat_, _default_: the game holds them as steps of one second, below 0
    # for the two that raise the arousal.
    stock_falloff_suppressed: float = -0.5
    stock_falloff_combat: float = -0.25
    stock_falloff_default: float = 0.25

    def __post_init__(self) -> None:
        if self.respawn_mode not in RESPAWN_MODES:
            raise SettingsError(f"respawn_mode must be one of {list(RESPAWN_MODES)}, not {self.respawn_mode!r}")
        if not self.spawn_protect_time >= 0.0:
            raise SettingsError(f"spawn_protect_time must be at least 0, not {self.spawn_protect_time!r}")
        if not self.restricted_area_time >= 0.0:
            raise SettingsError(f"restricted_area_time must be at least 0, not {self.restricted_area_time!r}")
        if self.supply_kill_threshold < 1:
            raise SettingsError(f"supply_kill_threshold must be at least 1, not {self.supply_kill_threshold!r}")
        for name in (
            "supply_token_max",
            "supply_kill_amount",
            "supply_capture_amount",
            "resupply_delay",
            "resupply_delay_max",
            "resupply_penalty",
            "resupply_grace",
            "resupply_grace_initial",
        ):
            if not getattr(self, name) >= 0.0:
                raise SettingsError(f"{name} must be at least 0, not {getattr(self, name)!r}")
        if self.lobby_size < 1:
            raise SettingsError(f"lobby_size must be at least 1, not {self.lobby_size!r}")
        if self.reinforce_multiplier < 1:
            raise SettingsError(f"reinforce_multiplier must be at least 1, not {self.reinforce_multiplier!r}")


RESPAWN_MODES: Final = ("game", "lives")


class PlayValues(NamedTuple):
    """The server's values of the movement and damage rules, as a play reads them: numbers, or in a compiled step
    the loop inputs that hold them, so that environments of other servers share one program. The defaults are the
    game's (`GameSettings`, which says what each one is)."""

    stop_speed_low: Any = GameSettings.stop_speed_low
    crawl_grace: Any = GameSettings.crawl_grace
    slide_speedfrac_max: Any = GameSettings.slide_speedfrac_max
    slide_speedfrac_warmup: Any = GameSettings.slide_speedfrac_warmup
    slide_warmup_interval: Any = GameSettings.slide_warmup_interval
    fall_speed_safe: Any = GameSettings.fall_speed_safe
    fall_speed_fatal: Any = GameSettings.fall_speed_fatal
    fall_damage_threshold: Any = GameSettings.fall_damage_threshold
    cache_health: Any = GameSettings.cache_health
    breakdmg_bullet: Any = GameSettings.breakdmg_bullet
    breakdmg_club: Any = GameSettings.breakdmg_club
    breakdmg_explosive: Any = GameSettings.breakdmg_explosive
    slow_on_hit: Any = GameSettings.slow_on_hit
    slide_probe_dot: Any = GameSettings.slide_probe_dot
    slide_sample_period: Any = GameSettings.slide_sample_period
    slide_impact_epsilon: Any = GameSettings.slide_impact_epsilon


GAME_VALUES: Final = PlayValues()


def play_values(settings: GameSettings) -> PlayValues:
    """What a play reads of `settings`."""
    return PlayValues(*(float(getattr(settings, name)) for name in PlayValues._fields))


@dataclass(frozen=True)
class TrainingWaves:
    """Reinforcement waves, a training aid that keeps a fight going on a region with nothing to capture.

    They are not a game setting: the checkpoint mode never calls a wave, whatever the server's `mp_wave_*` cvars
    say. The curriculum switch `mapgen.sim.features.Features.training_waves` turns them on for a stage. When the
    dead share of a team reaches its ratio and the team has waves left, every dead agent of the team respawns in
    the active stage's spawn zone.
    """

    # The waves of each team, and the most the defenders call in one stage.
    wave_count_attackers: int = 10
    wave_count_defenders: int = 20
    wave_count_defenders_per_obj: int = 5
    # The dead share of a team that calls a wave, and the share in the last stage.
    wave_dpr_attackers: float = 0.2
    wave_dpr_defenders: float = 0.2
    wave_dpr_attackers_finale: float = 0.1
    wave_dpr_defenders_finale: float = 0.1


DEFAULT_TRAINING_WAVES: Final = TrainingWaves()


ROUND_SERVER: Final = GameSettings()
OWNER_SERVER: Final = replace(GameSettings(), **server_settings.load().game_fields())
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
    independent errors; with `per_second` above 0 the error also grows with the time since the count was last
    known. A reload gives the player the new count. The values are interim until calibration
    fits them.
    """

    # Standard deviation, in rounds, of the error of one round fired.
    shot: float = 0.1
    # Extra standard deviation of each round fired while an enemy shoots at the player.
    under_fire: float = 0.2
    # Extra standard deviation for each round already fired in the current burst.
    per_burst_round: float = 0.01
    # Standard deviation, in rounds, that the error grows by over one second (the errors of the seconds
    # add as independent errors, so it grows with the square root of the time) since the last reload or
    # respawn gave the player the true count. 0 (the default) keeps the error a function of the shots only.
    per_second: float = 0.0

    def __post_init__(self) -> None:
        for name in ("shot", "under_fire", "per_burst_round", "per_second"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")


DEFAULT_AMMO_NOISE: Final = AmmoNoise()
# The count error level 0 plays: nobody shoots the learner there, so the under-fire term never applies.
LEVEL0_AMMO_NOISE: Final = replace(DEFAULT_AMMO_NOISE, under_fire=0.0)


@dataclass(frozen=True)
class Concealment:
    """Cover that hides a target from our bots without blocking sight for certain (`mapgen.sim.sight`).

    Smoke clouds and `foliage` volumes (x, y, z, radius, density) are balls. The depth of a line of sight is the
    length of it inside each ball times that ball's density, summed. A seen enemy's position gets an extra
    standard deviation of `per_depth * depth`, and the enemy is missed (not seen, remembered or shot at) with chance
    `1 - exp(-miss_per_depth * depth)`. A target that is holding still is hidden by the full depth; one that
    is moving by `moving_scale` of it. `per_depth` and `miss_per_depth` are measured from human traces through smoke
    (`tests/fixtures/human_limits.json`); the other two are not.
    """

    # Extra standard deviation, in units, of the position for each unit of depth: people miss by 0.05 to 0.1 units more
    # for each unit of smoke on the line, and 84% of those targets move (`moving_scale`).
    per_depth: float = 0.15
    # The rate, per unit of depth, at which a target is missed. It gives the share of looks in which people act on an
    # enemy behind up to 500 units of smoke; through more smoke people act more often than this.
    miss_per_depth: float = 0.003
    # The share of the depth that hides a moving target.
    moving_scale: float = 0.5
    # The density of a smoke cloud, as the depth sums it: how much of a line through the cloud hides a target
    # (the skill knob `smoke.concealment`). To a stock bot a cloud is a solid ball, whatever this value.
    smoke_density: float = 1.0
    # More foliage volumes: (x, y, z, radius, density). The plants of a map come from `mapgen.sim.foliage`.
    foliage: tuple[tuple[float, float, float, float, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("per_depth", "miss_per_depth", "moving_scale", "smoke_density"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")
        for volume in self.foliage:
            if len(volume) != 5 or not all(math.isfinite(v) for v in volume) or volume[3] <= 0 or volume[4] < 0:
                raise SettingsError(f"a foliage volume is (x, y, z, radius > 0, density >= 0), not {volume!r}")


@dataclass(frozen=True)
class Darkness:
    """Low light in the target's area hides the target from our bots (like `Concealment`).

    The share of missing light is `max(0, 1 - light / full_light)`, where `light` is the light level of the area
    the target stands in (`mapgen.sim.lighting`; a map fact, not a knob). At `full_light` or above the share is 0
    and nothing changes. A seen enemy's position gets an extra standard deviation of `per_dark * share`, and the
    enemy is missed with probability `miss_dark * share`. A miss holds for a time (`mapgen.sim.sight.LOOK_SECONDS`).
    Both are multiplied by the round's strength: training draws it from 0 to 1, so a bot learns to play with and
    without the effect, and an exam plays `EXAM_LOW_LIGHT`. On a map without light data nothing changes.
    Both sizes are placeholders: people in human
    traces show no effect of this light level, but it says little about how dark a place looks to them (they turn a
    flashlight on almost as often in full light). Stock bots show no effect of light.
    """

    # The light level at and above which there is no darkness effect.
    full_light: float = 300.0
    # Extra standard deviation, in units, of the position of a target in total darkness.
    per_dark: float = 20.0
    # The chance that a target in total darkness is missed (0 to 1).
    miss_dark: float = 0.5

    def __post_init__(self) -> None:
        for name in ("full_light", "per_dark", "miss_dark"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")
        if self.full_light <= 0.0 or self.miss_dark > 1.0:
            raise SettingsError("full_light must be above 0 and miss_dark at most 1")


# What low light hides by default.
LOW_LIGHT: Final = Darkness()
# The strength of low light in an exam, as a share of the sizes in `Darkness`.
EXAM_LOW_LIGHT: Final = 0.5
# The same as the range that an exam draws from.
EXAM_LIGHT: Final = (EXAM_LOW_LIGHT, EXAM_LOW_LIGHT)
# The range that training draws the strength from.
TRAINING_LOW_LIGHT: Final = (0.0, 1.0)


@dataclass(frozen=True)
class Glare:
    """Glare from a bright light that shines at a viewer and hides what is near it (`mapgen.sim.glare`).

    The values are interim: the theater has no blind or flash value for a flashlight, and no engine round has
    measured it. A person who stands in front of a lit flashlight at several ranges and angles and marks when a
    target next to it can be seen gives the fit.
    """

    # A multiplier of every light's strength; 0 switches glare off. At 1 a light at point-blank range, aimed
    # straight at a viewer who looks at it, hides a target next to it for certain.
    scale: float = 1.0
    # The distance, in units, at which the strength of a light is a half.
    range: float = 400.0
    # The beam's cosine to the viewer is raised to this power: a higher power is a narrower beam.
    beam_power: float = 4.0
    # The full width, in degrees, of the cone in front of the viewer inside which a light glares.
    view_cone: float = 90.0
    # A target this many degrees (or more) away from the light, in the viewer's view, is not hidden by it.
    hide_cone: float = 25.0
    # The share, 0..1, of the full-light level (`Darkness.full_light`) that a lit flashlight adds to its bearer's light.
    flashlight_light: float = 0.5
    # The agent numbers whose flashlight is lit, aimed along their view. A player turning it on or off would
    # become an order later; it is not one yet.
    lit: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in ("scale", "range", "beam_power", "view_cone", "hide_cone", "flashlight_light"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")
        for name in ("range", "hide_cone"):
            if getattr(self, name) <= 0.0:
                raise SettingsError(f"{name} must be above 0, not {getattr(self, name)!r}")
        if self.flashlight_light > 1.0:
            raise SettingsError(f"flashlight_light must be at most 1, not {self.flashlight_light!r}")


@dataclass(frozen=True)
class PositionNoise:
    """How wrong a player's idea of where a seen enemy or a seen shot is, when the observation is switched on.

    The error of a position is tight when close and grows with the range: its standard deviation, in
    units, is `near + per_range * distance`. A seen shot's time is also off by `fire_time` seconds. All values
    are interim until measured against the game.
    """

    # Standard deviation, in units, of a position at point-blank range.
    near: float = 4.0
    # Extra standard deviation, in units, for each unit of distance.
    per_range: float = 0.02
    # Standard deviation, in seconds, of the time at which a seen shot is believed to have happened.
    fire_time: float = 0.1
    # Extra standard deviation, in units, for each second since an enemy was last seen, on the position the
    # bot remembers of it (0 in sight).
    per_second_unseen: float = 20.0
    # Smoke and foliage that hide a target without blocking; None gives none.
    concealment: Concealment | None = None
    # Lights that shine at a viewer and hide what is near them; None gives none.
    glare: Glare | None = None

    def __post_init__(self) -> None:
        for name in ("near", "per_range", "fire_time", "per_second_unseen"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")


@dataclass(frozen=True)
class HealthNoise:
    """What a player knows of its own health when the observation is switched on.

    The client never shows health: no number, no bar, for the player or for others (measured in the live
    client). A player knows only that each life starts at full health. A hit gives it one event, a full-screen
    flash that is the same for every size of hit, so it carries no size. A hit that has a direction also gives
    the direction mark for `mark` seconds (`Observation.hit_direction`, `hit_ago`), whether the hit was
    gunfire or a blast. The reading is therefore one bit (`mapgen.sim.healthbit`: unhurt or hurt), plus the seconds
    since the last hit for as long as the flash lasts. A low-health cue is not modelled until one is measured.
    """

    # Seconds the hit flash lasts: it starts within one frame and fades in about this long.
    flash: float = 0.5
    # Seconds the direction mark lasts (`cl_hud_damageindicator_time`, the client default). Level 1 always reads it.
    mark: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mark) and self.mark > 0.0):
            raise SettingsError(f"mark must be a finite number above 0, not {self.mark!r}")
        if not (math.isfinite(self.flash) and self.flash > 0.0):
            raise SettingsError(f"flash must be a finite number above 0, not {self.flash!r}")


# The limits of people that human traces measured (`scripts/sim/measure-human-limits.py`, the totals are in
# `tests/fixtures/human_limits.json`). They are the defaults of `Level0Knobs`. `MAPGEN_HUMAN_LIMITS` can switch the
# turn rate and the aim off, which gives the values of before.
# `MEASURED_TURN_RATE` is the 99th percentile of the faster view axis of people (579 degrees per second), rounded:
# `turn_rate` is a cap, so it is compared with an upper percentile. `MEASURED_AIM_SPREAD` is the angle, in degrees, of
# the sideways aim error in the measured model (`mapgen.sim.limits.aim_spread_at`: an angle plus an offset in units).
MEASURED_TURN_RATE: Final = 580.0
MEASURED_AIM_SPREAD: Final = 1.42
# The `aim_spread` of 90% of the connections lies in this range (`tests/fixtures/human_aim_hold.json`). Training
# samples it.
MEASURED_AIM_RANGE: Final = (1.0, 2.0)
# How long ago the target was where people aim. The view is 0.20 to 0.24 s behind a target that crosses it. The server
# takes 0.18 to 0.19 s of that back when it checks a hit (the delay of the network and of the picture). The simulator
# checks a hit against the target's present place, so only the rest counts: 0.02 to 0.05 s, with a range up to 0.07.
MEASURED_TRACKING_LAG: Final = 0.05
# `MAPGEN_HUMAN_LIMITS` is `all` (the default: the measured turn rate and aim; `1` means the same), `turn`, `aim` or
# `off`. One source for both consumers: the simulator's limits (`mapgen.sim.limits`) and
# the puppets' `AimKnobs` read `Level0Knobs`, which reads these.
HUMAN_LIMITS_MODES: Final = ("off", "turn", "aim", "all")


def human_limits_mode(value: str | None) -> str:
    """The mode that a `MAPGEN_HUMAN_LIMITS` value names, `all` when it is not set.

    Raises `SettingsError` for any other value."""
    if value in ("0", "off"):
        return "off"
    if value in (None, "", "1"):
        return "all"
    if value in HUMAN_LIMITS_MODES:
        return value
    raise SettingsError(f"MAPGEN_HUMAN_LIMITS must be turn, aim, all or off, not {value!r}")


HUMAN_LIMITS_MODE: Final = human_limits_mode(os.environ.get("MAPGEN_HUMAN_LIMITS"))
HUMAN_TURN: Final = HUMAN_LIMITS_MODE in ("turn", "all")
HUMAN_AIM: Final = HUMAN_LIMITS_MODE in ("aim", "all")
# Added to the version of every exam document, so runs and exams made with measured limits never mix with the
# others, and each part has its own offset.
# The measured aim adds 2200: 2000 for its part, and 100 for each change of its model (an angle for each axis, then an
# angle plus an offset in units, then the same fitted to first rounds at enemies in sight).
HUMAN_LIMITS_VERSION_OFFSET: Final = 1000 * int(HUMAN_TURN) + 2200 * int(HUMAN_AIM)


# The range the turn rate is drawn from, degrees per second.
TURN_RATE_RANGE: Final = (180.0, 600.0 if HUMAN_TURN else 540.0)
# The fields of `Level0Knobs` that are habits, in the order of the batch state (`mapgen.sim.habits`).
HABITS: Final = (
    "place_error",
    "poor_light",
    "misread",
    "fire_memory",
    "callouts",
    "callout_delay",
    "notice",
    "map_period",
    "map_look",
    "ammo_error",
)


@dataclass(frozen=True)
class Level0Knobs:
    """One agent's level-0 skill knobs: the limits on how it reacts and aims, set at run time.

    The turn rate, the aim spread and the tracking lag are measured from human traces. The reaction time is not: the
    traces hold it to 0.2 to 0.6 s, no closer (`docs/dev/human-trace.md`).
    """

    # Seconds from a new aim target to the first turn toward it.
    reaction_time: float = EngagementParams().reaction_time
    # Standard deviation, in degrees, of the error drawn for every new aim target and again while it stays.
    aim_spread: float = MEASURED_AIM_SPREAD if HUMAN_AIM else 1.5
    # Seconds: the agent aims at where the target was this long ago.
    tracking_lag: float = MEASURED_TRACKING_LAG
    # Degrees per second the view turns at most.
    turn_rate: float = MEASURED_TURN_RATE if HUMAN_TURN else 360.0
    # The habits (`HABITS`): factors on the settings that hold for everybody. 1 plays the setting as it is.
    # The errors of the places a bot sees, remembers, hears and calls out, and of a seen shot's time.
    place_error: float = 1.0
    # What darkness and glare take from its sight.
    poor_light: float = 1.0
    # The chance to read an enemy's armour or weapon wrongly.
    misread: float = 1.0
    # The seconds it remembers a seen impact or a heard shot, and below 1 also how many of them.
    fire_memory: float = 1.0
    # The chance that it calls out or marks what it sees.
    callouts: float = 1.0
    # The seconds until its callouts reach the others.
    callout_delay: float = 1.0
    # The chance that it notices an enemy's hit, shot or reload.
    notice: float = 1.0
    # The seconds between two looks at the tactical map.
    map_period: float = 1.0
    # The seconds a look at the tactical map takes.
    map_look: float = 1.0
    # The error of its own count of the rounds in its gun.
    ammo_error: float = 1.0

    def __post_init__(self) -> None:
        for name in ("reaction_time", "aim_spread", "tracking_lag"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise SettingsError(f"{name} must be a finite number of at least 0, not {value!r}")
        for name in ("turn_rate", *HABITS):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise SettingsError(f"{name} must be a finite number above 0, not {value!r}")

    def as_dict(self) -> dict[str, float]:
        """The motor's knobs by name, for the JSON outputs. The habits are not in it."""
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

    The centre is the value of the owner's server, and the range holds it. Integer settings take whole numbers.
    `low_from` and `high_from` say where each end comes from; a source that starts with `estimate` is a guess that no
    file backs.
    """

    low: float
    centre: float
    high: float
    low_from: str
    high_from: str
    # The share of the drawn episodes that keep the centre; the others draw from low to high.
    usual: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.low) and math.isfinite(self.high) and self.low <= self.centre <= self.high):
            raise SettingsError(
                f"a range needs low <= centre <= high, not {self.low!r}, {self.centre!r}, {self.high!r}"
            )
        if not (self.low_from and self.high_from):
            raise SettingsError("a range needs a source for each end")


def _around_server(name: str, low: float, high: float, low_from: str, high_from: str) -> SettingRange:
    """The range of setting `name` around the owner server's value, stretched to it when the server is outside."""
    centre = getattr(OWNER_SERVER, name)
    return SettingRange(min(low, centre), centre, max(high, centre), low_from, high_from)


def _around_game(name: str) -> SettingRange:
    """The range of a setting that no server has changed: 0.5 to 1.5 times the game's value, half of the episodes at
    the game's value. A server's value outside it stretches the range."""
    game = getattr(ROUND_SERVER, name)
    low, high = sorted((0.5 * game, 1.5 * game))
    source = "estimate: half and one and a half times the game's value"
    return replace(_around_server(name, low, high, source, source), usual=0.5)


# The fields of the stock bots that `GameSettings` holds (`StockSettings` has them without this prefix).
STOCK_FIELDS: Final = tuple(f.name for f in fields(GameSettings) if f.name.startswith("stock_"))

_EST = "estimate: no file gives a value other than the centre"
_HALF = "a training choice: 0.5 to 1.5 times the game's value"
_WHOLE = "a training choice: the whole numbers next to the game's 1"
_NO_LIMIT = "estimate: the server binary registers no limit for the cvar"
_OWNER_CHECKPOINT = "owner cfg server_checkpoint.cfg"
_STOCK_COMP = "stock playlist comp.playlist"
_STOCK_PVP = "stock playlist pvp_sustained.playlist"
_OWNER_RESPAWN = "owner cfg sourcemod/plugin.respawn.cfg"
_BINARY = "server_srv.so cvar default"


# The range of each numeric setting that training draws, by `GameSettings` field. Each end is the lowest or
# highest value among the owner's server cfgs, the stock playlists and the cvar's registered default, as its
# source says. Where those files give only the centre, the end stays an estimate (marked as such): the server
# binary registers a minimum and maximum only for mp_roundtime (0 to 3600) and a minimum for mp_cp_capture_time
# (1), so no end was widened to a hard limit. Sources were read from the server library with sha256
# 5d7fa54153211d0e850092d2d430b94f24fad6a2df38d77d7d851fde1f67b483.
def _fall_threshold() -> SettingRange:
    """The range of `fall_damage_threshold`: the game's value is 0, which half and one and a half times leave at 0."""
    source = "estimate: up to a fifth of a full health; the game's value is 0"
    return replace(_around_server("fall_damage_threshold", 0.0, 20.0, source, source), usual=0.5)


# The fields of a play (`PlayValues`) that decide what is worth doing and are inputs of the models.
_SEEN_VALUES: Final = (
    "crawl_grace",
    "slide_speedfrac_max",
    "slide_speedfrac_warmup",
    "slide_warmup_interval",
    "fall_speed_safe",
    "fall_speed_fatal",
    "slow_on_hit",
)
# Those that training draws and no model reads here: a bot sees what they do, and level 2 reads the health of a cache.
_SLIDE_ENDS: Final = ("slide_probe_dot", "slide_sample_period", "slide_impact_epsilon")
UNSEEN_DRAWN: Final = (
    "stop_speed_low",
    "cache_health",
    "breakdmg_bullet",
    "breakdmg_club",
    "breakdmg_explosive",
    *_SLIDE_ENDS,
)
# A drawn server's fatal fall speed is at least this much above its safe one.
LEAST_FALL_SPAN: Final = 40.0

SETTING_RANGES: Final[dict[str, SettingRange]] = {
    "capture_time": _around_server(
        "capture_time", 15.0, 60.0, f"{_STOCK_PVP} mp_cp_capture_time", f"{_NO_LIMIT}; {_OWNER_CHECKPOINT} runs 30"
    ),
    "speedup_rate": _around_server(
        "speedup_rate", 0.0, 0.33, f"{_NO_LIMIT}; {_BINARY} 0.25", f"{_STOCK_COMP} mp_cp_speedup_rate"
    ),
    "speedup_max": _around_server("speedup_max", 3, 8, f"{_NO_LIMIT}; {_BINARY} 5", f"{_NO_LIMIT}; {_BINARY} 5"),
    "counterattack_capture_speedup": _around_server(
        "counterattack_capture_speedup", 1.0, 3.0, f"{_NO_LIMIT}; {_BINARY} 2.0", f"{_NO_LIMIT}; {_BINARY} 2.0"
    ),
    "counterattack_delay": _around_server(
        "counterattack_delay", 6.0, 24.0, f"{_EST} ({_BINARY} 12)", f"{_EST} ({_BINARY} 12)"
    ),
    "counterattack_delay_finale": _around_server(
        "counterattack_delay_finale", 10.0, 40.0, f"{_EST} ({_BINARY} 20)", f"{_EST} ({_BINARY} 20)"
    ),
    "counterattack_duration": _around_server(
        "counterattack_duration",
        40.0,
        150.0,
        f"{_OWNER_RESPAWN} sm_respawn_min_counter_dur_sec",
        f"{_OWNER_RESPAWN} sm_respawn_max_counter_dur_sec",
    ),
    "counterattack_duration_finale": _around_server(
        "counterattack_duration_finale",
        120.0,
        180.0,
        f"{_BINARY} 120",
        "owner plugin bm2_respawn.sp sm_respawn_final_counter_dur_sec default 180",
    ),
    "round_time": _around_server(
        "round_time",
        210.0,
        1200.0,
        f"{_BINARY} 210 (mp_roundtime registered 0 to 3600)",
        f"estimate: {_OWNER_CHECKPOINT} runs 900; the round clock resets at each capture",
    ),
    "counterattack_wave_finale": _around_server(
        "counterattack_wave_finale", 30.0, 90.0, f"{_EST} ({_BINARY} 60)", f"{_EST} ({_BINARY} 60)"
    ),
    "lobby_size": _around_server("lobby_size", 6, 32, f"{_BINARY} 6", "estimate: the most players a server holds"),
    "spawn_protect_time": _around_server("spawn_protect_time", 0.0, 60.0, _NO_LIMIT, _NO_LIMIT),
    "resupply_delay": _around_server("resupply_delay", 5.0, 60.0, _NO_LIMIT, _NO_LIMIT),
    "resupply_delay_max": _around_server("resupply_delay_max", 15.0, 120.0, _NO_LIMIT, _NO_LIMIT),
    "resupply_penalty": _around_server("resupply_penalty", 0.0, 15.0, _NO_LIMIT, _NO_LIMIT),
    "restricted_area_time": _around_server("restricted_area_time", 1.5, 4.5, _EST, _EST),
    "resupply_grace": _around_server("resupply_grace", 0.0, 30.0, _NO_LIMIT, _NO_LIMIT),
    "resupply_grace_initial": _around_server("resupply_grace_initial", 0.0, 60.0, _NO_LIMIT, _NO_LIMIT),
    "supply_token_max": _around_server("supply_token_max", 15, 45, _HALF, _HALF),
    "supply_kill_threshold": _around_server("supply_kill_threshold", 3, 7, _HALF, _HALF),
    "supply_kill_amount": _around_server("supply_kill_amount", 0, 2, _WHOLE, _WHOLE),
    "supply_capture_amount": _around_server("supply_capture_amount", 0, 2, _WHOLE, _WHOLE),
    "friendly_fire_damage": _around_server("friendly_fire_damage", 0.0, 1.0, _NO_LIMIT, _NO_LIMIT),
    "friendly_fire_damage_spawn_area": _around_server(
        "friendly_fire_damage_spawn_area", 0.0, 1.0, _NO_LIMIT, _NO_LIMIT
    ),
    **{name: _around_game(name) for name in STOCK_FIELDS},
    **{name: _around_game(name) for name in (*_SEEN_VALUES, *UNSEEN_DRAWN) if name != "slow_on_hit"},
    "fall_damage_threshold": _fall_threshold(),
    "slow_on_hit": SettingRange(0, 1, 1, "a switch", "a switch", usual=0.5),
}
# The chance that a map sets for itself; most maps set none.
MAP_CHANCE_RANGE: Final = SettingRange(0.0, 0.5, 1.0, "a chance", "a chance")


@dataclass(frozen=True)
class SettingRow:
    """One server setting as an input of the models of levels 1 and 2.

    A flag is read as 0 or 1, a number as its share of `scale`. The scale is a constant with room above every value a
    server would have, and never follows a server's value or the training range: a trained model must read a value as
    it did in training. `trained` is the range training draws a number from, or the share of the episodes with the
    flag on.
    """

    name: str
    kind: str  # "flag" or "number"
    scale: float
    trained: SettingRange | float
    # The share of the training episodes that keep the server's value of a number.
    kept: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("flag", "number") or isinstance(self.trained, SettingRange) != (self.kind == "number"):
            raise SettingsError(f"{self.name}: a number has a training range, a flag the share of episodes with it on")
        if isinstance(self.trained, SettingRange):
            self.share(self.trained.low)
            self.share(self.trained.high)

    def share(self, value: float) -> float:
        """The input for `value`: from 0 to 1. A value that the scale has no room for is an error."""
        # A scale below 0 is that of a setting whose values are 0 or less.
        if not 0.0 <= value / self.scale <= 1.0:
            raise SettingsError(f"{self.name} is {value!r}; the models can read 0 to {self.scale:g}")
        return abs(float(value) / self.scale)


def _number_row(name: str, scale: float, kept: float = 0.0) -> SettingRow:
    return SettingRow(name, "number", scale, SETTING_RANGES[name], kept)


# The settings that the models read, in the order of their input. A new setting is a new row at the end; a row more, or
# another scale, is another layout of the input (`mapgen.sim.fingerprint`), another value or range is not.
SETTING_TABLE: Final[tuple[SettingRow, ...]] = (
    SettingRow("counterattack_disable", "flag", 1.0, 0.25),
    SettingRow("counterattack_always", "flag", 1.0, 0.25),
    # Whether the map sets a chance (off: the game's own draw), and that chance, 0 without one.
    SettingRow("counterattack_map_chance", "flag", 1.0, 0.25),
    SettingRow("counterattack_chance", "number", 1.0, MAP_CHANCE_RANGE),
    _number_row("lobby_size", 64.0),
    _number_row("counterattack_delay", 120.0),
    _number_row("counterattack_delay_finale", 120.0),
    _number_row("counterattack_wave_finale", 300.0),
    _number_row("counterattack_duration", 600.0),
    _number_row("counterattack_duration_finale", 600.0),
    _number_row("counterattack_capture_speedup", 10.0),
    _number_row("capture_time", 120.0),
    _number_row("speedup_rate", 2.0),
    _number_row("speedup_max", 32.0),
    _number_row("round_time", 3600.0),
    _number_row("spawn_protect_time", 120.0),
    _number_row("resupply_delay", 300.0),
    _number_row("resupply_delay_max", 300.0),
    _number_row("resupply_penalty", 120.0),
    _number_row("resupply_grace", 120.0),
    _number_row("resupply_grace_initial", 120.0),
    _number_row("friendly_fire_damage", 2.0),
    _number_row("friendly_fire_damage_spawn_area", 2.0),
    _number_row("restricted_area_time", 30.0),
    _number_row("stock_dark_near", 4000.0),
    _number_row("stock_light_low", 2.0),
    _number_row("stock_light_medium", 2.0),
    _number_row("stock_turn_fight", 3000.0),
    _number_row("stock_turn_idle", 3000.0),
    _number_row("stock_look_ahead", 1000.0),
    _number_row("stock_newthreat", 5.0),
    _number_row("stock_falloff_suppressed", -2.0),
    _number_row("stock_falloff_combat", -2.0),
    _number_row("stock_falloff_default", 2.0),
    _number_row("crawl_grace", 1.0),
    _number_row("slide_speedfrac_max", 4.0),
    _number_row("slide_speedfrac_warmup", 4.0),
    _number_row("slide_warmup_interval", 1.0),
    _number_row("fall_speed_safe", 2000.0),
    _number_row("fall_speed_fatal", 2000.0),
    _number_row("fall_damage_threshold", 100.0),
    _number_row("slow_on_hit", 1.0),
    SettingRow("supply_gain", "flag", 1.0, 0.75),
    _number_row("supply_token_max", 256.0, 0.5),
    _number_row("supply_kill_threshold", 64.0, 0.5),
    _number_row("supply_kill_amount", 32.0, 0.5),
    _number_row("supply_capture_amount", 32.0, 0.5),
    SettingRow("friendly_fire_explosives", "flag", 1.0, 0.75),
)
SETTING_NAMES: Final = tuple(row.name for row in SETTING_TABLE)

_PLUGIN: Final = "a plugin's setting; the simulator matches the stock game first, and training never draws it"
_MODEL: Final = "a choice of the simulator, no setting of a server"
# The fields of `GameSettings` that the simulator plays and no model reads, each with the reason.
NOT_INPUTS: Final[dict[str, str]] = {
    "preround_time": "over before the first decision of a round",
    "counterattack_clock_extra": _MODEL,
    "cache_destroy_time": _MODEL,
    "capture_respawns": "a switch of the curriculum, no setting of a server",
    "bm2_respawn": _PLUGIN,
    "bm2_objmax": _PLUGIN,
    "bm2_retry_step": _PLUGIN,
    "bm2_retry_extra": _PLUGIN,
    "bm2_capped": _PLUGIN,
    "respawn_mode": _PLUGIN,
    "lives_per_player": _PLUGIN,
    "respawn_delay": _PLUGIN,
    "reinforce_time": _PLUGIN,
    "reinforce_time_subsequent": _PLUGIN,
    "reinforce_multiplier": _PLUGIN,
    "reinforce_multiplier_base": _PLUGIN,
    "counterattack_infinite_pool": _PLUGIN,
    "stop_speed_low": "the bot's own velocity shows the stop",
    "cache_health": "level 2 reads the health of the cache in play (its `cache_health` input)",
    **dict.fromkeys(("breakdmg_bullet", "breakdmg_club", "breakdmg_explosive"), "the bot sees what breaks"),
    **dict.fromkeys(_SLIDE_ENDS, "the bot's own velocity shows the end of its slide"),
}


def setting_values(settings: GameSettings) -> dict[str, float]:
    """What `settings` gives each row of `SETTING_TABLE`, by name and in the setting's own unit."""
    chance = settings.counterattack_chance
    own = {"counterattack_map_chance": chance is not None, "counterattack_chance": chance or 0.0}
    return {row.name: float(own[row.name] if row.name in own else getattr(settings, row.name)) for row in SETTING_TABLE}


def setting_inputs(values: Mapping[str, float]) -> tuple[float, ...]:
    """The input of the models for the settings `values`, by name: one share for each row, in the table's order."""
    if values.keys() != set(SETTING_NAMES):
        missing, unknown = sorted(set(SETTING_NAMES) - set(values)), sorted(set(values) - set(SETTING_NAMES))
        raise SettingsError(f"the settings of the models: missing {missing}, unknown {unknown}")
    return tuple(row.share(values[row.name]) for row in SETTING_TABLE)


def settings_layout() -> list[list[object]]:
    """What a checkpoint must agree on: the name, the kind and the scale of each row, no value and no range."""
    return [[row.name, row.kind, row.scale] for row in SETTING_TABLE]


_TRAINING: Final = "estimate: a training choice, not a game setting"

# The ranges the waves of a training stage are drawn from, by `TrainingWaves` field.
TRAINING_WAVE_RANGES: Final[dict[str, SettingRange]] = {
    "wave_count_attackers": SettingRange(5, 10, 20, _TRAINING, _TRAINING),
    "wave_count_defenders": SettingRange(10, 20, 40, _TRAINING, _TRAINING),
    "wave_count_defenders_per_obj": SettingRange(2, 5, 10, _TRAINING, _TRAINING),
    "wave_dpr_attackers": SettingRange(0.1, 0.2, 0.4, _TRAINING, _TRAINING),
    "wave_dpr_defenders": SettingRange(0.1, 0.2, 0.4, _TRAINING, _TRAINING),
    "wave_dpr_attackers_finale": SettingRange(0.05, 0.1, 0.2, _TRAINING, _TRAINING),
    "wave_dpr_defenders_finale": SettingRange(0.05, 0.1, 0.2, _TRAINING, _TRAINING),
}

# The on/off settings: each takes both values.
SETTING_SWITCHES: Final[tuple[str, ...]] = ("counterattack_disable", "counterattack_always")


def _field_types(of: GameSettings | TrainingWaves = ROUND_SERVER) -> dict[str, type]:
    return {f.name: type(getattr(of, f.name)) for f in fields(of)}


def _draw(rng: random.Random, ranges: dict[str, SettingRange], kinds: dict[str, type]) -> dict[str, object]:
    """One value of each range, uniform in it, whole for an integer field, drawn in the order of the names."""
    return {
        name: kinds[name](r.centre)
        if r.usual and rng.random() < r.usual
        else rng.randint(int(r.low), int(r.high))
        if kinds[name] is int
        else rng.uniform(r.low, r.high)
        for name, r in sorted(ranges.items())
    }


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
    return tuple(replace(base, **{name: kind(v)}) for v in setting_points(name))  # ty: ignore[invalid-explicit-return]


def sample_settings(seed: int, base: GameSettings = ROUND_SERVER) -> GameSettings:
    """Draw the settings of `SETTING_TABLE` for one episode: a number uniform in its range, a flag by its share.

    The same seed gives the same draw, and a new row leaves the draws of the others as they were. Settings not in the
    table keep their value from `base`.
    """
    kinds = _field_types()
    values: dict[str, Any] = {}
    for row in SETTING_TABLE:
        rng = random.Random(f"{seed}/{row.name}")
        if isinstance(row.trained, SettingRange):
            if row.kept and rng.random() < row.kept:
                values[row.name] = kinds[row.name](row.trained.centre)
                continue
            values |= _draw(rng, {row.name: row.trained}, {row.name: kinds[row.name]})
        else:
            values[row.name] = rng.random() < row.trained
    for name in UNSEEN_DRAWN:
        values |= _draw(random.Random(f"{seed}/{name}"), {name: SETTING_RANGES[name]}, {name: kinds[name]})
    values["fall_speed_fatal"] = max(values["fall_speed_fatal"], values["fall_speed_safe"] + LEAST_FALL_SPAN)
    if not values.pop("counterattack_map_chance"):
        values["counterattack_chance"] = None
    return replace(base, **values)


def sample_training_waves(seed: int) -> TrainingWaves:
    """Draw the training waves of one episode, each field uniform in its range. The same seed gives the same draw."""
    values = _draw(random.Random(seed), TRAINING_WAVE_RANGES, _field_types(DEFAULT_TRAINING_WAVES))
    return replace(DEFAULT_TRAINING_WAVES, **values)
