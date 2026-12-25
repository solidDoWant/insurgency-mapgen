"""Config, observation dataclasses, hooks, and helper types for the level-1 environment."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    bullet_damage,
    bullet_pierce,
    deafness,
    habits,
    level1draws,
    theater_values,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.armour import HIT_GROUPS, group_factor
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.explosive_use import (
    LAUNCHER_DEFINITION,
)
from mapgen.sim.features import CurriculumStage
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import (
    JaxBatch,
    JaxCheckpointRules,
    JaxPolicies,
    JaxTeam,
    peek,
)
from mapgen.sim.jaxguns import agent_tables, spare_loads
from mapgen.sim.jaxmotor import FIRE_WEAPON, PEEK_HOLD, IntentArrays, command, idle_intents, scripted_command
from mapgen.sim.jaxskills import (
    NO_GOAL,
    JaxSkillParams,
    SkillState,
    no_goals,
    skills,
)
from mapgen.sim.kit_draw import DrawnGun
from mapgen.sim.kit_table import KitTable
from mapgen.sim.kits import grips_of
from mapgen.sim.launcher_flight import row_of
from mapgen.sim.level0hook import (
    Level0,
    Level0Hook,
    Level0Switches,
    frozen_level0,
    latency_steps,
    level0_carry,
    scripted_level0,
    under_order_rules,
)
from mapgen.sim.level0loadout import ARMOUR_ITEMS, MISREAD_CURVE
from mapgen.sim.level0order import ORDER_LATENCY, sights_wanted
from mapgen.sim.level1items import FIELDS as ITEM_FIELDS
from mapgen.sim.level1order import FIELDS as ORDER_FIELDS
from mapgen.sim.level1own import LEVEL0_OWN_FIELDS
from mapgen.sim.loadout import engagement_class
from mapgen.sim.map import SimMap
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.policy import DECISION_STEP, ENGAGEMENT_CLASSES, TeamObservations, TeamOrders
from mapgen.sim.settings import (
    DEFAULT_TRAINING_WAVES,
    EXAM_LOW_LIGHT,
    HABITS,
    HUMAN_AIM,
    LOW_LIGHT,
    MEASURED_AIM_RANGE,
    OWNER_SERVER,
    SETTING_RANGES,
    TURN_RATE_RANGE,
    Darkness,
    GameSettings,
    HealthNoise,
    Level0Knobs,
    PositionNoise,
    TrainingWaves,
    sample_settings,
    sample_training_waves,
)
from mapgen.sim.sight import (
    LOOK_TICKS,
)
from mapgen.sim.skillknobs import DEFAULT_TEAM_SKILLS, TeamSkills
from mapgen.sim.teamchannels import CHANNELS

LEARNER_TEAM, OPPONENT_TEAM = 2, 3
# The most areas of a route or a room in one goal.
ROUTE_WIDTH: Final = 4
# The seconds into a round and the kind of each fire the scripted thrower of the fire stage throws.
SCRIPTED_FIRE: Final = ((4.0, "fire"), (12.0, "incendiary"))
# When a scripted opponent fires its launcher (`Level1Config.scripted_launcher`): between the two fires.
SCRIPTED_LAUNCH: Final = ((8.0, "launcher"),)
# The fires of each kind a learner keeps in its observation.
FIRE_SLOTS: Final = 2

DEFAULT_KIT: Final = (("frag", 1), ("smoke", 1))
# The share of the bots of a supply round that start with little ammunition. A model choice.
LOW_AMMO_SHARE: Final = 0.5
# What the attackers of a round with a weapon cache carry beside the kit of the config: the items that destroy one.
CACHE_KIT: Final = (("launcher", 1),)
# The level-0 knobs a bot may have, as (lowest, highest) by field of `Level0Knobs`: the reaction time of
# 150 to 600 ms is the owner's range; the others are interim until calibration fits them.
# With the human-limits switch on for a part, the aim spread has the range of people, and the upper bound of the turn
# rate rises to hold the measured one (`mapgen.sim.settings`).
KNOB_RANGES: Final[dict[str, tuple[float, float]]] = {
    "reaction_time": (0.15, 0.6),
    "aim_spread": MEASURED_AIM_RANGE if HUMAN_AIM else (0.5, 4.0),
    "tracking_lag": (0.0, 0.3),
    "turn_rate": TURN_RATE_RANGE,
    **habits.RANGES,
}
KNOB_NAMES: Final = tuple(KNOB_RANGES)
# The random stream of the habits, apart from that of the other draws of an episode.
_HABIT_STREAM: Final = 0x4AB17
SCRIPTED_URGENCY: Final = 0.5
MARK_SECONDS: Final = HealthNoise().mark  # how long the direction mark of a hit shows
# The damage factor of each armour class for each hit group (`mapgen.sim.armour.group_factor`), as level 0 reads it.
ARMOUR_FACTORS: Final = tuple(tuple(group_factor(item, g) for g in HIT_GROUPS) for item in ARMOUR_ITEMS)
Opponents = Literal["passive", "shooting", "goals"]


class Level0Plug(NamedTuple):
    """A level 0 for the learners (`mapgen.sim.level0hook.Level0`), its parameters, one bot's carry before its
    first step, and the switches of its own environment it was trained with (lean, crouch eye, weapon lowering)."""

    level0: Level0
    params: Any = None
    carry: Any = ()
    switches: Level0Switches = Level0Switches()


class Level1EnvError(ValueError):
    """A configuration the environment cannot run."""


def _class_index(weapon: str) -> int:
    """The index of a gun's engagement class, -1 for a gun with none."""
    name = engagement_class(weapon)
    return -1 if name is None else ENGAGEMENT_CLASSES.index(name)


def drawn_clocks(seed: int, first_round: int, rounds: int, shortest: float) -> np.ndarray[Any, Any]:
    """The clock of the stage at the start of each round (seconds): uniform from `shortest`, the length of a round, up
    to the longest `round_time` a server sets, so that a bot has seen every value that it meets at level 2. Each round
    draws from its own number, whatever batch it plays in."""
    longest = max(float(SETTING_RANGES["round_time"].high), shortest)
    return np.asarray(
        [
            np.random.default_rng(np.random.SeedSequence([seed, CLOCK_STREAM, first_round + r])).uniform(
                shortest, longest
            )
            for r in range(rounds)
        ],
        np.float32,
    )


@dataclass(frozen=True)
class Level1Config:
    """The configuration of a level-1 environment."""

    stage: CurriculumStage = LEVEL1_1V1.stage
    learners: int = 3
    opponents_count: int = 3
    rounds: int = 4
    episode_seconds: float = 30.0
    opponents: Opponents = "passive"
    kit: tuple[tuple[str, int], ...] = DEFAULT_KIT
    # With combat, every round a bot fires hits by hit group and takes health (`mapgen.sim.jaxbullets`), and a
    # learned agent aims at the hit group its level-0 output names (`mapgen.sim.jaxmotor.IntentArrays.aim_group`); a
    # scripted bot keeps the chest.
    combat: bool = True
    settings: GameSettings = OWNER_SERVER
    # The seconds since the last hit while its flash shows (`HealthNoise`), as every player sees it; None: no flash. The
    # health is one bit anyway.
    health_noise: HealthNoise | None = field(default_factory=HealthNoise)
    # The skill knobs of what teammates tell each other: the noise on a marked position, and whether and how late a
    # sighting is called out (`mapgen.sim.skillknobs.TeamSkills`). By default some sightings are never called out.
    team_skills: TeamSkills = DEFAULT_TEAM_SKILLS
    # When set, the enemy positions the bots observe carry an error (`mapgen.sim.settings.PositionNoise`) that
    # also grows with the seconds since the enemy was last seen; off, the last seen position is exact.
    position_noise: PositionNoise | None = None
    # The jump (`mapgen.sim.jumping`): every bot can jump, the scripted ones do where only a jump passes, and the routes
    # use those links. The loader of the map opens them (`mapgen.sim.jumplinks`). Off: the links are closed and nothing
    # changes.
    jumping: bool = False
    # Low light hides a target in a dark area (`mapgen.sim.settings.Darkness`); None gives none.
    low_light: Darkness | None = LOW_LIGHT
    # The rows of the area set in the observation (`Observation.area_features`); 0 gives none. The static columns
    # come from a cache built once per map, the dynamic ones are computed at each observation.
    area_rows: int = 0
    # The urgency switch: each `Action` carries an urgency for its order. It does not reach level 0, which grades
    # nothing on urgency. Off: `Action.urgency` is None and nothing changes.
    urgency: bool = False
    # The heads switch: each `Action` may carry `HeadOrders` (speed, stance, aim, fire, primitive, reload, throw,
    # weapon switch) that replace the scripted skills' intents for the learners, and a learner's gun reloads only when
    # asked.
    # Off: `Action.orders` is None and nothing changes.
    heads: bool = False
    # The level-0 state switch: the observation gets the learner's own level-0 state (`mapgen.sim.level1own`): its
    # speed, stance, weapon, reload, primitive and hold, throw and pickup, and the conflict flag and row of the last
    # order. Needs `heads`. Off: the fields are None and nothing changes.
    level0_state: bool = False
    # The team-count switch: the observation gets the alive count of each team (`Observation.own_alive_count`, read
    # off the scoreboard, and `enemy_alive_count`, read off the kill feed, so `CHANNELS.kill_feed_delay` late).
    # Off: both are None and nothing changes.
    team_counts: bool = False
    # The team-critic switch: the observation gets `Observation.team_truth`, the true state of both teams (alive,
    # health, position), for a training-time critic only. No policy input reads it. Off: it is None.
    team_critic: bool = False
    # The lives switch: the opponents respawn as the `bm2_respawn` plugin of our servers has them (a shared pool of
    # lives, one bot at a time; `GameSettings.respawn_mode` "lives"), not in the training waves, in a stage with
    # `respawns`. With `team_counts` also on, the enemy count is the plugin's 30 s hint (`mapgen.sim.level1hints`).
    # Off: the training waves of the stage, and the enemy count is the kill feed's.
    respawn_lives: bool = False
    # A stage without respawns plays no lives, and its hint inputs are those of a hint that never came.
    # Each side has a zone where its bots get their whole kit again, the spawn zones of the map's one stage, and some
    # bots start with little ammunition (`mapgen.sim.level1supply` sets it for a share of the training rounds).
    supply: bool = False
    # The live-grenade switch: the observation gets the grenades the learner sees, the landings it hears and the
    # teammates' "grenade!" callouts (`mapgen.sim.grenadeperception`). Needs a stage with explosives. Off: the
    # fields are None and nothing changes.
    live_grenades: bool = False
    # With charges on (`ExplosiveFeatures.c4`): a bot told to set its charge off waits while the blast would reach it.
    # Off, as in the game, where a player blows themselves up: what a bot does with its charge is learned, not forced.
    charge_hold: bool = False
    # The voice-lines switch: a player who reloads or throws a grenade shouts it, and the players inside its range
    # hear it as one more heard sound in the `grenade_heard_*` rows (`mapgen.sim.voiceperception`). Needs
    # `live_grenades`. Off: nothing changes.
    voice_lines: bool = False
    # The footsteps switch: the observation gets the steps the learner hears (`Observation.step_heard_*`,
    # `mapgen.sim.stepperception`). Off: they are None and nobody makes a sound with its steps.
    footsteps: bool = False
    # The fire-rows switch: the observation gets the fires the learner sees and the ones it hears
    # (`Observation.flame_seen_*`, `flame_heard_*`), all 0 in a stage without fire. Off: they are None.
    fire_rows: bool = False
    # How many teammates and how many enemies the network input has rows for, so that stages with teams of other sizes
    # read an input of one width (`level1learned.with_player_slots`): the nearest teammates and the enemies seen last
    # in a larger team, and rows of 0 in a smaller one. 0: as many rows as the stage has players.
    player_slots: int = 0
    # With fire on in the stage: the first opponent throws a molotov and later an incendiary at the nearest enemy,
    # so that a learner meets fire in every round, also before its own policy throws any. The kit gets both kinds. With
    # drawn kits nobody gets one: the first opponent whose own kit holds the kind throws it, and in a round where none
    # does there is no such fire.
    scripted_fire: bool = True
    # With launchers and fire on in the stage: in each round, the first opponent whose kit of its first life holds a
    # launcher fires it once, at the nearest enemy, with its own aim error. Where none holds one, nobody does.
    scripted_launcher: bool = True
    # The kit-stats switch (needs `combat`): the observation gets a row for each gun that the learner carries
    # (`Observation.gun_rows`) and the gun last seen in the hand of each enemy slot (`enemy_gun`), both as
    # `mapgen.sim.level1guns` lays them out: only the stats that the simulator plays under this config are filled, the
    # rest are 0. An enemy's gun is known only once the learner itself saw that enemy, and from far away it may be read
    # as another weapon (`weapon_misread`); a teammate's callout does not tell it. Off: both are None (with
    # `secondary_gun` on the rows are there anyway, because the switch head points at them) and nothing changes.
    kit_stats: bool = False
    # The armour switch (needs `combat`): each bot wears an armour class (none, light or heavy) drawn for each episode
    # from the seed. The class scales the damage the bot takes, the bot reads its own class as a one-hot
    # (`Observation.own_armour`), and reads the class of an enemy (`enemy_armour`) once it has seen that enemy itself,
    # as a player can tell the class from the model. A teammate's callout does not tell it. Off: both are None, the
    # kit reports say no armour and nothing changes.
    armour_classes: bool = False
    # The chances of reading the armour class and the weapon class of a seen enemy wrong at the far range
    # (`mapgen.sim.level1glances`, level 0's rule): the skill knobs `w42.armour_misread` and `w42.weapon_misread`.
    armour_misread: float = MISREAD_CURVE[2]
    weapon_misread: float = MISREAD_CURVE[2]
    # The second-gun switch (needs `combat`): each bot carries the secondary of its class kit
    # beside its primary, with its own magazines (`mapgen.sim.jaxbatch.JaxEngagement`), and a bot whose kit has one can
    # switch to it, which costs the holster and draw times. With `heads` on, a learner switches when its orders ask
    # (`HeadOrders.switch_to`, the switch head of `mapgen.sim.level1heads`). Off: one gun per bot and nothing
    # changes. A secondary whose weapon has no damage curve or no penetration power in the theater values is refused,
    # as a round of it could not hit by hit group.
    secondary_gun: bool = False
    # The bots raise their sights (`mapgen.sim.sights`): a learner whose `heads` play over a level 0 by its own choice
    # (with `contract`), every other bot when it fires or holds an angle (`mapgen.sim.level0order.sights_wanted`).
    # Off: they fire from the hip.
    sights: bool = False
    # The mean seconds an order of level 1 takes to reach level 0 (the measured live delay). Each bot waits whole
    # level-0 steps (`mapgen.sim.level0hook.waits_less`): none or one at the default.
    order_latency: float = ORDER_LATENCY
    # The contract switch: the observation holds the input columns that the level-2 order and the loadout inputs fill
    # later (`mapgen.sim.level1contract`: the ally rows, the resupply and kit inputs), at their final width and all 0.
    # Off: the fields are None and nothing changes. With it on, each bot also holds the order of level 2 or of the
    # task (`mapgen.sim.level1order`, given by `Level1Env.set_order`), and the observation gets its goal and utility
    # rows. The urgency is then the order's, an input of level 1 only, so the urgency switch must be off.
    contract: bool = True
    # With the contract on: the chance that a teammate's `kit` report is lost on the team channel
    # (`mapgen.sim.kitreport`). The draw is the one a level-2 environment of the same seed makes for the same side.
    report_drop: float = 0.0
    # On: every life of every bot plays a kit drawn from the live theater's classes (`mapgen.sim.kit_table.plan`), with
    # its guns, explosives and armour, in place of the fixed kit of its slot (`kit` and the drawn armour class). Both
    # teams draw from one pool with the same supply points. It needs combat.
    drawn_kits: bool = False
    # The supply points of both teams in every round, as an exam fixes them. None: each round draws its own.
    kit_budget: int | None = None
    # The fewest guns and kits of the kit tables (`kit_table.padded`), so that every seed can share the compiled play.
    # No bot plays a row that only fills a table.
    kit_rows: tuple[int, int] = (1, 1)
    # The team whose bots are the server's own: each has the measured kit of a stock class. None: no team.
    stock_team: int | None = None
    # The urgency of every task a stage of this config builds (`level1exam.group_inputs`), in [0, 1]. None: each
    # task's urgency is drawn from its own stream. Only the order reads it, so it changes nothing without the contract.
    task_urgency: float | None = None

    def __post_init__(self) -> None:
        if self.learners < 1 or self.opponents_count < 1 or self.rounds < 1:
            raise Level1EnvError("learners, opponents_count and rounds must each be at least 1")
        self._check_player_slots()
        self._check_second_gun()
        if not (0.0 <= self.armour_misread <= 1.0 and 0.0 <= self.weapon_misread <= 1.0):
            raise Level1EnvError("the misread chances must be from 0 to 1")
        if self.kit_stats and not self.combat:
            raise Level1EnvError("the gun rows need combat: without it no bot plays a gun")
        if self.armour_classes and not self.combat:
            raise Level1EnvError("the armour classes need combat: without it no bot takes damage")
        if self.level0_state and not self.heads:
            raise Level1EnvError("the level-0 state needs the heads switch")
        if self.area_rows < 0:
            raise Level1EnvError("area_rows must be at least 0")
        if not self.order_latency >= 0:
            raise Level1EnvError("order_latency must be at least 0 seconds")
        if not self.episode_seconds >= DECISION_STEP:
            raise Level1EnvError("episode_seconds must be at least one decision step")
        if self.task_urgency is not None and not 0.0 <= self.task_urgency <= 1.0:
            raise Level1EnvError(f"task_urgency {self.task_urgency} is outside [0, 1]")
        if self.contract and self.urgency:
            raise Level1EnvError("with the contract on, the order sets the urgency: level 1 has no urgency head")
        if not 0.0 <= self.report_drop <= 1.0:
            raise Level1EnvError(f"report_drop {self.report_drop} is outside [0, 1]")
        if self.opponents not in ("passive", "shooting", "goals"):
            raise Level1EnvError(f"opponents must be 'passive', 'shooting' or 'goals', not {self.opponents!r}")

    def _check_player_slots(self) -> None:
        if self.player_slots < 0:
            raise Level1EnvError(f"player_slots must be at least 0, not {self.player_slots}")

    def _check_second_gun(self) -> None:
        if self.secondary_gun and not self.combat:
            raise Level1EnvError("the second gun needs combat")
        if self.drawn_kits and not self.combat:
            raise Level1EnvError("the drawn kits need combat: without it no bot plays a gun")
        if not self.drawn_kits and (self.kit_budget is not None or self.stock_team is not None):
            raise Level1EnvError("a kit budget and a stock team need the drawn kits")
        if self.kit_budget is not None and self.kit_budget < 0:
            raise Level1EnvError("kit_budget must be at least 0")
        if self.stock_team not in (None, LEARNER_TEAM, OPPONENT_TEAM):
            raise Level1EnvError(f"stock_team must be {LEARNER_TEAM} or {OPPONENT_TEAM}, not {self.stock_team}")

    def team_sizes(self) -> tuple[int, int]:
        """Learners and opponents as the stage plays them: one each without teammates."""
        if self.stage.features.teammates:
            return self.learners, self.opponents_count
        return 1, 1

    @property
    def sees_guns(self) -> bool:
        """Whether the observation holds the rows of the carried guns: the network reads them, and the switch head
        points at them."""
        return self.kit_stats or self.switches_guns

    @property
    def switches_guns(self) -> bool:
        """Whether a bot can carry more than one gun."""
        return self.combat and (self.secondary_gun or self.drawn_kits)

    def critic_width(self) -> int:
        """The width of the critic's own input: the end of the round, after `TEAM_TRUTH_COLUMNS` per player of both
        teams with `team_critic`."""
        return CUT_COLUMNS + (TEAM_TRUTH_COLUMNS * sum(self.team_sizes()) if self.team_critic else 0)


@dataclass(frozen=True)
class Level1Episode:
    """What one reset sampled: the knobs of each bot (learners first, then opponents), the server settings and the
    training waves, which play only in a stage with the `training_waves` switch on."""

    knobs: tuple[Level0Knobs, ...]
    settings: GameSettings
    waves: TrainingWaves = DEFAULT_TRAINING_WAVES
    # The strength of low light in every round (`Darkness`). None, which training gives: each round draws its own.
    low_light: float | None = EXAM_LOW_LIGHT

    def knob_matrix(self, bots: int) -> np.ndarray[Any, Any]:
        """The first `bots` bots' knob values, one row each, in the order of `KNOB_NAMES`."""
        return np.array([[getattr(k, n) for n in KNOB_NAMES] for k in self.knobs[:bots]], np.float32)


# The streams of the draws that decide whether a bot sees a thing past smoke (`mapgen.sim.sight.held_draws`). Each kind
# of thing has its own, so a look at one tells nothing about the look at another. Players have `sight.LOOK_SEED`.
ITEM_LOOK_STREAM: Final = 0x10_0011
CLOCK_STREAM: Final = 0x10_0014
LOW_START_STREAM: Final = 13  # who starts a round low


def _slow_errors(seed: int, tick: int, team: int, shape: tuple[int, ...]) -> Any:
    """`level1draws.slow_errors` of `shape` (R x P x E x 3), one for each player and enemy."""
    keys = level1draws.round_keys(seed, shape[0])
    return level1draws.slow_errors(keys, tick, team=team, shape=shape[1:], look_ticks=LOOK_TICKS)


def _call_draws(seed: int, tick: int, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """6 x `shape` (rounds, agents): `level1draws.call_draws` with the draws first."""
    keys = level1draws.round_keys(seed, shape[0])
    drawn = np.asarray(level1draws.call_draws(keys, tick, agents=int(np.prod(shape[1:], dtype=int))))
    return np.moveaxis(drawn, 1, 0).reshape(6, *shape)


def knobs_at(skill: float) -> Level0Knobs:
    """The level-0 knobs of a bot of `skill`: every knob that far from its worst end (0) to its best end (1) of
    `KNOB_RANGES`. A habit goes from its worst end over 1 (at skill 0.5) to its best end; `map_period` stays 1.
    The exams of level 1 and every bot of level 2 have their skill from here."""
    return Level0Knobs(**{name: habits.at(name, skill, *KNOB_RANGES[name]) for name in KNOB_NAMES})


def draw_knobs(rng: np.random.Generator, seed: int, bots: int) -> tuple[Level0Knobs, ...]:
    """The knobs of `bots` bots, each uniform in its range. The habits have a stream of their own, from `seed`, so they
    leave the draws of `rng` as they were."""
    own = np.random.default_rng(np.random.SeedSequence([seed, _HABIT_STREAM]))
    return tuple(
        Level0Knobs(**{n: float((own if n in HABITS else rng).uniform(*KNOB_RANGES[n])) for n in KNOB_NAMES})
        for _ in range(bots)
    )


def sample_episode(config: Level1Config, seed: int, bots: int) -> Level1Episode:
    """The knobs of `bots` bots and the server settings of an episode: the same for the same seed."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    knobs = draw_knobs(rng, seed, bots)
    settings = sample_settings(int(rng.integers(2**31 - 1)), config.settings)
    return Level1Episode(knobs, settings, sample_training_waves(int(rng.integers(2**31 - 1))), low_light=None)


class Action(NamedTuple):
    """One goal per learner (L, or R x L in a batch): its `kind` (`mapgen.sim.jaxskills`: `NO_GOAL`, `MOVE_TO`,
    `FOLLOW_ROUTE`, `HOLD_ANGLE` or `CLEAR_ROOM`), `area` (a nav area id, -1 for none), `point` (what a hold
    watches, 3) and `waypoints` (the areas of a route or a room, `ROUTE_WIDTH` ids, -1 padded)."""

    kind: Any
    area: Any
    point: Any
    waypoints: Any
    # With `Level1Config.urgency` (else None): the urgency of the order, one of `URGENCIES`, sent to level 0.
    urgency: Any = None
    # With `Level1Config.heads` (else None): the other heads' choices as level-0 intents.
    orders: Any = None


# The asks of `HeadOrders` for a bot's charge.
_CHARGE_ASKS: Final = ("detonate", "plant", "take_back")


class HeadOrders(NamedTuple):
    """The intents of the level-1 heads other than the move (`mapgen.sim.level1heads`), one per learner (L, or
    R x L in a batch). They replace the intents of the scripted skills. `aim_slot` is the enemy slot aimed at (-1
    for none): the host turns it into `aim_agent` when the orders are set, so a slot that is empty or has no
    agent gives -1."""

    speed: Any  # units per second
    crouch: Any
    aim_slot: Any
    aim_agent: Any
    has_aim_point: Any
    aim_point: Any  # 3, a world point
    fire: Any
    primitive: Any  # `mapgen.sim.jaxmotor` NO_PRIMITIVE, PIE_CORNER or PEEK
    primitive_side: Any  # -1 left, 1 right
    primitive_hold: Any  # seconds the primitive holds its spot
    reload: Any
    throw_kind: Any  # an index into `mapgen.sim.explosive_use.KINDS` or -1
    throw_area: Any  # a nav area id or -1
    active: Any  # true: these orders replace the skills' intents; false: the skills' intents stay
    # true: only the throw and the trigger replace those of the skills (one-shot orders of the scripted stand-in)
    throw_only: Any
    # With the pickup head (`Level1Config.contract`, else None): the known-item slot named (-1 for none), whether
    # there is a pickup, and the world point where the bot last saw the item (3). The host keeps them: they never
    # enter the batch's state (`Level1Env.pickup_orders`).
    pickup_slot: Any = None
    has_pickup: Any = None
    pickup_point: Any = None
    # The place in the bot's gun list of the gun to take (`Level1Config.secondary_gun`), -1 to keep the gun in hand.
    switch_to: Any = None
    # true: deploy the bipod, and keep it down (`mapgen.sim.bipod`); false folds it. Only a bot with a bipod weapon
    # at a surface of the right height deploys.
    bipod: Any = None
    # true: set off the bot's own lying charge (`mapgen.sim.jaxexplosives`). While the blast would
    # reach the bot, `Level1Config.charge_hold` (off by default) would keep the trigger back.
    detonate: Any = None
    # true: plant the bot's charge on the surface it stands at; take its own lying charge back.
    plant: Any = None
    take_back: Any = None
    # The fire mode asked (`mapgen.sim.jaxmotor.FIRE_WEAPON`, `FIRE_SEMI` or `FIRE_BURST`).
    fire_mode: Any = None
    # true: the flashlight or laser of the gun is on; the night vision goggles are on. The host writes them into the
    # batch's `siderail_order` and `night_vision_order`: they never enter the skills' state.
    siderail: Any = None
    night_vision: Any = None
    # true: the bot kills itself (`mapgen.sim.suicide`): one press of the console command, which the host writes into
    # the batch's `suicide_order`.
    suicide: Any = None
    prone: Any = None  # true: lie down (it overrides `crouch`)
    # 1: raise the sights, and keep them up; 0: keep them down; `SIGHTS_BY_RULE`: as `level0order.sights_wanted` says.
    sights: Any = None


SIGHTS_BY_RULE = -1  # `HeadOrders.sights` of a bot that does not choose


def no_orders(players: int) -> HeadOrders:
    """Orders that are not active: the skills' intents stay. Their values are run, stand, aim nowhere, hold fire, no
    primitive, no reload, no throw and no weapon switch."""
    return HeadOrders(
        jnp.full(players, RUN_SPEED, jnp.float32),
        jnp.zeros(players, jnp.bool_),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.zeros(players, jnp.bool_),
        jnp.zeros((players, 3), jnp.float32),
        jnp.zeros(players, jnp.bool_),
        jnp.zeros(players, jnp.int32),
        jnp.ones(players, jnp.int32),
        jnp.zeros(players, jnp.float32),
        jnp.zeros(players, jnp.bool_),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.zeros(players, jnp.bool_),
        jnp.zeros(players, jnp.bool_),
        switch_to=jnp.full(players, -1, jnp.int32),
        bipod=jnp.zeros(players, jnp.bool_),
        detonate=jnp.zeros(players, jnp.bool_),
        plant=jnp.zeros(players, jnp.bool_),
        take_back=jnp.zeros(players, jnp.bool_),
        fire_mode=jnp.full(players, FIRE_WEAPON, jnp.int32),
        prone=jnp.zeros(players, jnp.bool_),
        sights=jnp.full(players, SIGHTS_BY_RULE, jnp.int32),
    )


def no_action(players: int, urgency: bool = False, heads: bool = False) -> Action:
    return Action(
        jnp.full(players, NO_GOAL, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.zeros((players, 3), jnp.float32),
        jnp.full((players, ROUTE_WIDTH), -1, jnp.int32),
        jnp.full(players, SCRIPTED_URGENCY, jnp.float32) if urgency else None,
        no_orders(players) if heads else None,
    )


# `Observation.hit_direction`: the mark shows the quarter of the view (front, left, right, behind) that a hit came from.
HIT_QUARTER = 45.0  # degrees: half the width of a quarter


# What `TeamTruth` holds for each player: alive, health and the three position coordinates.
TEAM_TRUTH_COLUMNS: Final = 5
# What the critic reads of the end of the training round (`level1learned.critic_input`).
CUT_COLUMNS: Final = 2


class TeamTruth(NamedTuple):
    """The true state of both teams, read from the world, for the training-time critic. Each is R x P (the players of
    the team, then of the other) with `position` R x P x 3."""

    alive: Any
    health: Any
    position: Any


class Observation(NamedTuple):
    """What the learner sees, with a leading axis of rounds (R) and L learners."""

    time: Any  # R: game seconds
    # R: the clock of the running stage that a player sees, in game seconds, never below 0. A round of training is a cut
    # out of a longer one: it draws its clock (`Level1Env.clock`), and no input says when the cut ends.
    time_left: Any
    # R: the objective of the stage. A level-1 goal is an area, so neither field is played: both stay
    # 0, so a checkpoint keeps its shape when the level-2 objectives fill them (0 is "no objective").
    objective_status: Any
    capture_progress: Any
    alive: Any  # R x L
    area: Any  # R x L: the nav area id of each learner
    position: Any  # R x L x 3
    sees_enemy: Any  # R x L: the learner sees an enemy now
    goal_kind: Any  # R x L: the standing goal's kind
    goal_area: Any  # R x L: the standing goal's area
    ammo: Any  # R x L: the rounds each learner believes are in its gun, a noisy estimate (0 without combat)
    magazines: Any  # R x L: the spares each learner carries, in full loads of its gun (`jaxguns.spare_loads`)
    knobs: Any  # L x len(KNOB_NAMES): each learner's level-0 knobs, sampled for the episode
    settings: Any  # len(SETTING_NAMES): the episode's server settings
    # R x L x L: what learner i knows of teammate j, as the HUD and callouts give it; row i = j is the learner
    # itself and is masked off. The position is relative to learner i, at the last place that i knows of
    # (`mapgen.sim.level1mates`): where it sees j now, where j called out, or where the tactical map showed j. It is 0
    # before the first. `ally_in_sight` says that i sees j now, `ally_place_known` that there is a place,
    # `ally_place_ago` how old it is in seconds and `ally_place_error` the standard deviation of its error in units.
    ally_position: Any  # x 3
    ally_in_sight: Any
    ally_place_known: Any
    ally_place_ago: Any
    ally_place_error: Any
    ally_alive: Any
    # A teammate's sighting that was called out, as late as the call (`TeamSkills`); false for a dead teammate.
    ally_sees_enemy: Any
    ally_mask: Any
    # R x L x E (E opponents): what learner i last saw of the enemies, newest sighting first. The position is
    # relative to learner i and zero in an empty slot; `enemy_seen_ago` is game seconds and 0 in an empty slot.
    enemy_position: Any  # x 3
    enemy_seen_ago: Any
    enemy_known: Any
    enemy_in_sight: Any  # the learner itself sees that enemy now
    # R x L: the learner's own health, one bit (`mapgen.sim.healthbit`): 100 unhurt, 50 hurt, 0 dead. Then the seconds
    # since the last hit while the hit flash lasts (else 0); with `Level1Config.health_noise` off the age is 0.
    health: Any
    health_age: Any
    # R x L x `Level1Config.area_rows` (x `areafeatures.FEATURES`): the areas each learner reads, nearest by path
    # length first, with the goal area always in. With `Level1Config.contract` and an order held, the goal is the
    # order's area X and the order's next waypoints join too (`level1areas.area_views`). `area_ids` turns a
    # row back into an area for the host and is -1 in an empty row; it is not a policy input.
    area_ids: Any
    area_features: Any
    area_mask: Any
    # R x L x `SLOTS`: the last gunshots the learner heard, newest first (`mapgen.sim.fireperception`): the seconds
    # since each, its noisy bearing in degrees (+x is 0, +y is 90, in the map frame) and its noisy distance.
    # A shot whose tracer the learner saw is among them, with less noise.
    # The shooter is never given. An empty slot holds 0 in all three and false in `heard_known`.
    heard_ago: Any
    heard_bearing: Any
    heard_distance: Any
    heard_known: Any
    # R x L x `SLOTS`: the last bullet impacts the learner saw, newest first (`mapgen.sim.fireperception`): the seconds
    # since each, its noisy place relative to the learner (x 3) and its kind as a one-hot (x `SEEN_KINDS`). An empty
    # slot holds 0 in all of them and false in `seen_fire_known`. The shooter is never given.
    seen_fire_ago: Any
    seen_fire_position: Any
    seen_fire_kind: Any
    seen_fire_known: Any
    # R x L x 2: where the last hit on the learner (gunfire, a blast or fire) came from, as a unit vector (x, y) in the
    # map frame, while the hit mark shows (`HealthNoise.mark` seconds, and never after a death); 0 without a mark. The
    # mark gives only a quarter of the view, fixed at the hit: the middle of that quarter, never the exact line or the
    # distance. Then the seconds since the hit (0 without a mark).
    hit_direction: Any
    hit_ago: Any
    # R x L x E: the standard deviation (units) of the error that `enemy_position` carries, 0 in an empty slot:
    # `near + per_range * range + per_second_unseen * seconds since seen`, plus the cover's share. None unless
    # `Level1Config.position_noise` is set, so the observation keeps its fields with the switch off.
    enemy_uncertainty: Any = None
    # R x L x E (x `enemyevents.KINDS`): what the learner noticed of each enemy slot, as events. `enemy_event_ago`
    # is the seconds since the learner's hit on that enemy, the enemy's shot it saw, a reload it saw start and a
    # death it saw (that order; 0 when `enemy_event_known` is false). `enemy_shot_count` is roughly how many rounds
    # the latest seen burst had. Each is noticed with a chance (`mapgen.sim.enemyevents`); there is no body part, and
    # no health or ammunition of the enemy, not even as an estimate.
    enemy_event_ago: Any = None
    enemy_event_known: Any = None
    enemy_shot_count: Any = None
    # With `Level1Config.heads` (else None): see `OwnState` (`explosives_held`, `magazine_capacity`, `area_offset`) and
    # `Knowledge` (`skill_intent`, `skill_aim_slot`, host only).
    explosives_held: Any = None
    # The weapon cache of the stage: its middle relative to the bot (R x L x 3), its nav area (R, -1 without a cache),
    # whether a throw from the bot's area reaches that area (R x L), and whether it stands (R). The HUD marks the
    # objective and shows when it is lost. It does not show the health, so that is not here.
    cache_position: Any = None
    cache_area: Any = None
    cache_reach: Any = None
    cache_stands: Any = None
    magazine_capacity: Any = None
    area_offset: Any = None
    # With `Level1Config.heads` and `contract` (else None): see `OwnState`.
    gun_modes: Any = None
    has_bipod: Any = None
    own_bipod_down: Any = None
    has_sights: Any = None
    own_sights: Any = None
    own_fire_mode: Any = None
    own_lights: Any = None
    own_charge: Any = None
    own_charge_position: Any = None
    own_plant: Any = None
    own_plant_position: Any = None
    charge_reach: Any = None
    # With `Level1Config.heads` and fire on (else None): `charge_reach` for a molotov and for an AN-M14, which fly at
    # their own speeds.
    molotov_reach: Any = None
    incendiary_reach: Any = None
    can_prone: Any = None
    # With `Level1Config.heads` and frags on (else None): `charge_reach` for a bundle (the Geballte Ladung), which flies
    # less far than the other grenades.
    bundle_reach: Any = None
    skill_intent: Any = None
    skill_aim_slot: Any = None
    # With `Level1Config.team_critic` (else None), for the host only: the true `TeamTruth` of the learners' team and
    # then the other. Only the critic's value head reads it.
    team_truth: Any = None
    # R, for the host only: the seconds until the training round is cut off. Only the critic's value head reads it: the
    # goal is paid at that moment, and no player knows when it comes.
    round_left: Any = None
    # With `Level1Config.level0_state` (else None), R x L, each from `mapgen.sim.level1own.OwnLevel0` and all the
    # bot's own: ground speed over `RUN_SPEED`; crouched, prone and whether the stance is changing; weapon lowered and
    # the seconds until it is raised; reloading and the seconds left; the primitive's kind, state (none, under way,
    # done) and the hold left; a throw under way; the pickup's status; the conflict flag (kept, changed, dropped) and
    # the `level0order.ROW_WIDTH` one-hot of the rows that applied (R x L x ROW_WIDTH); the round is in play; the bot
    # stands in a weapon-lower zone (never set: the simulator has none).
    own_speed: Any = None
    own_crouch: Any = None
    own_prone: Any = None
    stance_changing: Any = None
    weapon_lowered: Any = None
    raise_in: Any = None
    reloading: Any = None
    reload_left: Any = None
    primitive_kind: Any = None
    primitive_state: Any = None
    hold_left: Any = None
    throwing: Any = None
    pickup_status: Any = None
    conflict_flag: Any = None
    conflict_rows: Any = None
    round_in_play: Any = None
    in_weapon_lower_zone: Any = None
    # R x L: each learner's sprint stamina left (`mapgen.sim.stamina`); None with no stamina in play.
    stamina: Any = None
    # With `Level1Config.team_counts` (else None), R x L: how many players of the learner's team are alive now (the
    # scoreboard, itself included) and how many of the enemy team were alive `CHANNELS.kill_feed_delay` ago (the
    # kill feed: a kill shows late and nothing shows a live enemy count).
    own_alive_count: Any = None
    enemy_alive_count: Any = None
    # With `Level1Config.team_counts` and `respawn_lives` (else None), R x L, the hints of the server's respawn
    # plugin (`mapgen.sim.level1hints`). Then `enemy_alive_count` is the last "Total enemies alive" hint (alive plus
    # the pool of lives), held between hints. `enemy_hint_age`: seconds since that hint. `enemy_deaths_since_hint`:
    # enemy deaths the kill feed showed since the hint. `reinforce_hint`: the last "enemies reinforce in N" N, with
    # `reinforce_hint_age` (seconds since, `NEVER_AGO` before the first) and `reinforce_arrived_ago` (seconds since
    # "enemy reinforcements arrived", `NEVER_AGO` before the first).
    enemy_hint_age: Any = None
    enemy_deaths_since_hint: Any = None
    reinforce_hint: Any = None
    reinforce_hint_age: Any = None
    reinforce_arrived_ago: Any = None
    # With `Level1Config.live_grenades` (else None), R x L x `level1known.ROWS`: the explosives that lie somewhere
    # that the learner remembers (`mapgen.sim.level1known`: thrown grenades, duds, charges and dropped grenades, all
    # alike), and a launcher round in sight, nearest first (`grenade_known` marks a used row): the last seen position
    # relative to the learner, the seconds since it first and last saw it, whether it sees it now and its kind (an
    # `explosive_use.ALL_KINDS` index, -1 in an empty row). Nothing says whether it is live. And, R x L x
    # `grenadeperception.SLOTS`, the landings it heard in the last `fireperception.RECENT_SECONDS`, newest first:
    # seconds since, a noisy bearing
    # (degrees, +x is 0, +y is 90) and a noisy distance, never the kind or the thrower. The bearing and the distance
    # are from where the learner stood when the grenade landed. Empty rows hold 0.
    grenade_known: Any = None
    grenade_position: Any = None
    grenade_first_ago: Any = None
    grenade_seen_ago: Any = None
    grenade_in_view: Any = None
    grenade_kind: Any = None
    # R x L x `level1known.ROWS` x `level1known.VALUES`: what a player knows of that kind; the network reads these.
    grenade_values: Any = None
    grenade_heard_ago: Any = None
    grenade_heard_bearing: Any = None
    grenade_heard_distance: Any = None
    grenade_heard_known: Any = None
    # With `Level1Config.live_grenades` (else None), R x L x L: teammate j shouted "grenade!" after seeing one,
    # `CHANNELS.sighting_delay` ago. It says nothing of where, what kind or when it goes off.
    ally_saw_grenade: Any = None
    # With `Level1Config.live_grenades` (else None), R x L: how deaf a blast or a flash has left the learner now, from 0
    # (it hears as always) to 1 (it hears nothing). Its ears ring, so it knows (`mapgen.sim.deafness`).
    own_deaf: Any = None
    # With `Level1Config.footsteps` (else None), R x L x `SLOTS`: the last step the learner heard of each of up to
    # `SLOTS` other players in the last `fireperception.RECENT_SECONDS` times its habit `fire_memory`, newest first:
    # seconds since, a noisy bearing (degrees, +x is 0, +y is 90) and a noisy distance, from where the learner stood
    # then. A row never says whose step it is, a teammate's or an enemy's. Empty rows hold 0. The other sounds of a
    # player (`mapgen.sim.soundevents`) come the same way, and `step_heard_sound` (x `stepperception.SOUND_CLASSES`)
    # tells which.
    step_heard_known: Any = None
    step_heard_ago: Any = None
    step_heard_bearing: Any = None
    step_heard_distance: Any = None
    step_heard_sound: Any = None
    # With `Level1Config.fire_rows` (else None), R x L x `FIRE_SLOTS`, nearest fire first, an empty slot all 0 and
    # false. The fires the learner sees (its area sees the fire's area, no smoke cloud is on the line from its eye
    # and no flash blinds it) or a teammate told it of: where each burns relative to the learner (x 3) and the
    # seconds since this learner first saw or was told of it; and the ones it hears within the hearing range of the
    # burning (`FireValues.sound_db`): a noisy bearing in degrees (map frame) and a noisy distance. Never the time the
    # fire has left, which a player cannot see, and never who threw it. `own_flames` (R x L) is how many flames burn
    # on the learner itself, which it feels (the burn of `mapgen.sim.fire`).
    flame_seen_position: Any = None
    flame_seen_ago: Any = None
    flame_seen_known: Any = None
    flame_heard_bearing: Any = None
    flame_heard_distance: Any = None
    flame_heard_known: Any = None
    own_flames: Any = None
    # With `Level1Config.fire_rows` (else None): R x L, how much of its air the learner has used with its eyes under
    # water, 0 (out of it) to 1 (it drowns: `mapgen.sim.drowning`). It sees that it is under water and for how long.
    own_air_used: Any = None
    # With `Level1Config.fire_rows` (else None): R x L, how long the learner has been in the enemy's spawn area,
    # as a share of the time until its weapon goes down, 0 (outside) to 1 (`mapgen.sim.jaxrestricted`). The game tells
    # it.
    own_restricted: Any = None
    # R x L: no other player can hurt the learner now (`mapgen.sim.jaxprotection`). The screen does not show it, but a
    # player knows the rule. Never true on a region: it has no real spawn zone.
    own_protected: Any = None
    # R x L, 0 to 100: how suppressed the learner is, which blurs its view; None when no hook plays suppression.
    own_suppression: Any = None
    # With `Level1Config.sees_guns` (else None): `gun_rows` is R x L x `level1guns.ROWS` x `level1guns.FIELDS`, one row
    # for each gun that the learner carries, `gun_mask` is R x L x rows (true for a real row) and `gun_place` the place
    # in the bot's gun list that each row shows, for the host (`mapgen.sim.level1heads.orders_from_choices`). The rows
    # have no order that means anything. With `Level1Config.kit_stats` (else None): `enemy_gun` is R x L x E x
    # `level1guns.ENEMY_FIELDS`, the gun last seen in the hand of each enemy slot (the order of `enemy_position`), all 0
    # until the learner itself has seen that enemy.
    gun_rows: Any = None
    gun_mask: Any = None
    gun_place: Any = None
    enemy_gun: Any = None
    # With `Level1Config.armour_classes` (else None): R x L x `ARMOUR_CLASSES`, each learner's own armour class as a
    # one-hot, and R x L x E x `ARMOUR_CLASSES`, the class of each enemy slot once the learner itself has seen that
    # enemy (all 0 for an enemy not seen: no class is known).
    own_armour: Any = None
    enemy_armour: Any = None
    # With `Level1Config.contract` (else None), reserved at their final width (`mapgen.sim.level1contract`) and 0
    # until the parts that fill them exist. R x L x L (x 3, x width): each teammate's velocity and next waypoint,
    # seen or told after the share delay, with a known flag (0: no report yet) and the report's
    # age in seconds. The resupply-zone and ally-goal flags are the last columns of `area_features`
    # (`level1contract.AREA_COLUMNS`). R x L: seconds until the resupply is ready, the supply budget left and
    # the kit-change-pending flag. R x L x width: the summary of the items the class allows.
    ally_velocity: Any = None
    ally_known: Any = None
    ally_report_age: Any = None
    ally_next_waypoint: Any = None
    resupply_in: Any = None
    supply_budget: Any = None
    kit_change_pending: Any = None
    allowed_items: Any = None
    # With `Level1Config.contract` (else None), the bot's own order (`mapgen.sim.level1order`), positions relative to
    # the bot in units. The goal row, R x L: the kind (x 4, one-hot over `level1order.GOALS`, all 0 with no goal), the
    # centre of X (x 3), the urgency, the next 3 waypoints (x 3 x 3), the watch point (x 3, 0 with no watch), its
    # flag and the seconds since the order arrived. The utility row: the kind (one-hot over
    # `level1order.UTILITY_KINDS`), the centre of Y (x 3) and the order's age; all 0 with no utility order.
    order_kind: Any = None
    order_center: Any = None
    order_urgency: Any = None
    order_waypoints: Any = None
    watch_point: Any = None
    has_watch: Any = None
    order_age: Any = None
    utility_kind: Any = None
    utility_center: Any = None
    utility_age: Any = None
    # With `Level1Config.contract` (else None), R x L x `level1items.SLOTS`, newest sighting first, then nearest: the
    # dropped items the bot itself saw (`mapgen.sim.level1items`). A used-slot flag; where it last saw the item
    # relative to the bot over `level1items.POSITION_SCALE` (x 3; for an item it saw fall, where the owner fell); the
    # seconds since; whether it sees the item now; the kind (x 2: firearm, grenade); a firearm's class row
    # (x `level1items.CLASS_WIDTH`) and believed fill; a grenade's kind (one-hot over `level1items.GRENADE_KINDS`) and
    # count; and the `not found` mark of level 0's pickup. Empty slots are all 0. With `Features.drops` off, no drop is
    # played, so every slot stays empty.
    item_known: Any = None
    item_position: Any = None
    item_seen_ago: Any = None
    item_in_sight: Any = None
    item_kind: Any = None
    item_class: Any = None
    item_fill: Any = None
    item_grenade_kind: Any = None
    item_count: Any = None
    item_not_found: Any = None
    # With `Level1Config.player_slots` (else None): R x L x that many zeros. Only its width is read: how many rows of
    # teammates and of enemies the network input has.
    player_slots: Any = None


# How long the kill feed is behind, in ticks.
FEED_TICKS: Final = round(CHANNELS.kill_feed_delay / TICK)
# The fields of the observation that `level1recall.recall` gives as they are.
EVENT_FIELDS: Final = ("enemy_event_ago", "enemy_event_known", "enemy_shot_count")
TEAMMATE_FIELDS: Final = (
    *("ally_position", "ally_place_known", "ally_place_ago", "ally_place_error", "ally_sees_enemy"),
)


class OwnState(NamedTuple):
    """The learners' own state (R x L, `knobs` L x len(KNOB_NAMES)); the fields mean what `Observation`'s do."""

    alive: Any
    area: Any
    position: Any
    goal_kind: Any
    goal_area: Any
    ammo: Any
    magazines: Any
    knobs: Any
    health: Any
    health_age: Any
    # With `Level1Config.heads` (else None): what the masks of the heads need. `explosives_held` is R x L x
    # len(`explosive_use.KINDS`), `magazine_capacity` R x L (the rounds a full gun holds), `area_offset` R x L x 3
    # (the bot's position minus the centre of its own area, the origin of the `rel_*` area columns).
    explosives_held: Any = None
    magazine_capacity: Any = None
    area_offset: Any = None
    # With `Level1Config.heads` and `contract` (else None), of the gun in hand: `gun_modes` R x L x
    # len(`level1heads.ORDERED_FIRE_MODES`), whether an order can ask for that fire mode, `has_bipod` R x L, whether it
    # has a bipod that an order can put down, and `own_bipod_down` R x L, whether the bipod is down;
    # and `can_prone` R x L, whether an order to lie down is carried out.
    # `has_sights` R x L, whether it has sights that an order can raise (none without `Level1Config.sights`), and
    # `own_sights` R x L, how far they are up (0 to 1).
    # `own_fire_mode` is `mapgen.sim.jaxguns.mode_seen` of the gun, what level 0 reads too.
    gun_modes: Any = None
    has_bipod: Any = None
    own_bipod_down: Any = None
    has_sights: Any = None
    own_sights: Any = None
    own_fire_mode: Any = None
    own_lights: Any = None  # R x L x `weaponlights.OWN_FIELDS`: the bot's light, laser and goggles, and the light here
    gun_rows: Any = None  # with `Level1Config.sees_guns`, else None
    gun_mask: Any = None
    gun_place: Any = None
    # With `Level1Config.heads` and charges on (`ExplosiveFeatures.c4`, else None): `own_charge` R x L, the bot has a
    # charge lying that it can still set off; `own_charge_position` R x L x 3, where it lies relative to the bot (0
    # without one); `charge_reach` R x L x (rows + 1), whether a charge thrown from here reaches the area of
    # each row and, last, the weapon cache of the stage.
    own_charge: Any = None
    own_charge_position: Any = None
    # `own_plant` R x L: the bot can plant a charge where it stands; `own_plant_position` R x L x 3: on which surface,
    # relative to the bot (0 without one).
    own_plant: Any = None
    own_plant_position: Any = None
    charge_reach: Any = None
    # With `Level1Config.heads` and fire on (else None): `charge_reach` for a molotov and for an AN-M14, which fly at
    # their own speeds.
    molotov_reach: Any = None
    incendiary_reach: Any = None
    can_prone: Any = None
    # With `Level1Config.heads` and frags on (else None): `charge_reach` for a bundle (the Geballte Ladung), which flies
    # less far than the other grenades.
    bundle_reach: Any = None
    own_armour: Any = None  # with `Level1Config.armour_classes`, else None
    own_protected: Any = None
    own_suppression: Any = None
    # With `Level1Config.level0_state` (else None): the learners' own level-0 state, the fields of the same names in
    # `Observation` (`mapgen.sim.level1own.OwnLevel0`).
    own_speed: Any = None
    own_crouch: Any = None
    own_prone: Any = None
    stance_changing: Any = None
    weapon_lowered: Any = None
    raise_in: Any = None
    reloading: Any = None
    reload_left: Any = None
    primitive_kind: Any = None
    primitive_state: Any = None
    hold_left: Any = None
    throwing: Any = None
    pickup_status: Any = None
    conflict_flag: Any = None
    conflict_rows: Any = None
    # With `Level1Config.fire_rows` (else None): R x L, how many flames burn on the learner itself, which it feels.
    own_flames: Any = None
    # With `Level1Config.fire_rows` (else None): R x L, how much of its air the learner has used with its eyes under
    # water, 0 (out of it) to 1 (it drowns). It sees that it is under water and for how long.
    own_air_used: Any = None
    # With `Level1Config.fire_rows` (else None): R x L, how long the learner has been in the enemy's spawn area,
    # as a share of the time until its weapon goes down, 0 (outside) to 1 (`mapgen.sim.jaxrestricted`). The game tells
    # it.
    own_restricted: Any = None
    # With `Level1Config.live_grenades` (else None): R x L, how deaf the learner is now, which it notices.
    own_deaf: Any = None
    # With `Level1Config.contract` (else None): the reserved resupply and kit columns of `Observation`.
    resupply_in: Any = None
    supply_budget: Any = None
    kit_change_pending: Any = None
    allowed_items: Any = None
    # With `Level1Config.contract` (else None): the goal and utility rows of `Observation`.
    order_kind: Any = None
    order_center: Any = None
    order_urgency: Any = None
    order_waypoints: Any = None
    watch_point: Any = None
    has_watch: Any = None
    order_age: Any = None
    utility_kind: Any = None
    utility_center: Any = None
    utility_age: Any = None


class Perception(NamedTuple):
    """What each learner senses now, through the sight, hearing and blast models."""

    enemy_in_sight: Any
    ally_in_sight: Any
    heard_ago: Any
    heard_bearing: Any
    heard_distance: Any
    heard_known: Any
    seen_fire_ago: Any
    seen_fire_position: Any
    seen_fire_kind: Any
    seen_fire_known: Any
    hit_direction: Any
    hit_ago: Any
    # With `Level1Config.live_grenades` (else None): the `Observation.grenade_*` fields of the same names.
    grenade_known: Any = None
    grenade_position: Any = None
    grenade_first_ago: Any = None
    grenade_seen_ago: Any = None
    grenade_in_view: Any = None
    grenade_kind: Any = None
    grenade_values: Any = None
    grenade_heard_ago: Any = None
    grenade_heard_bearing: Any = None
    grenade_heard_distance: Any = None
    grenade_heard_known: Any = None
    # With `Level1Config.footsteps` (else None): the `Observation.step_heard_*` fields.
    step_heard_known: Any = None
    step_heard_ago: Any = None
    step_heard_bearing: Any = None
    step_heard_distance: Any = None
    step_heard_sound: Any = None
    flame_seen_position: Any = None
    flame_seen_ago: Any = None
    flame_seen_known: Any = None
    flame_heard_bearing: Any = None
    flame_heard_distance: Any = None
    flame_heard_known: Any = None
    item_in_sight: Any = None  # with `Level1Config.contract`, else None: `Observation.item_in_sight`


class Memory(NamedTuple):
    """What each learner remembers of earlier sightings: its own and those its teammates passed on."""

    enemy_position: Any
    enemy_seen_ago: Any
    enemy_known: Any
    enemy_uncertainty: Any
    area_features: Any
    enemy_event_ago: Any
    enemy_event_known: Any
    enemy_shot_count: Any
    enemy_gun: Any = None  # with `Level1Config.kit_stats`, else None: the guns of the enemies it saw itself
    enemy_armour: Any = None  # with `Level1Config.armour_classes`, else None: the classes of the enemies it saw
    # With `Level1Config.contract` (else None): the item slots of `Observation` (all but `item_in_sight`).
    item_known: Any = None
    item_position: Any = None
    item_seen_ago: Any = None
    item_kind: Any = None
    item_class: Any = None
    item_fill: Any = None
    item_grenade_kind: Any = None
    item_count: Any = None
    item_not_found: Any = None


class CacheHealth:
    """The hook that keeps the health of the first stage's weapon cache (R) in a stage without the checkpoint rules."""

    def trace_key(self) -> tuple[()]:
        # The tick reads its state and nothing else, so all rounds with a cache share the compiled play.
        return ()

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        return {"left": np.full(batch.alive.shape[0], float(batch.play_values.cache_health), np.float32)}

    def tick(
        self, batch: JaxBatch, core: dict[str, Any], own: dict[str, Any], *, sight: Any, key: Any, tick: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        left = jnp.maximum(own["left"] - core["cache_lost"][0], 0.0)
        core = {**core, "cache_blast": jnp.where((own["left"] > 0.0) & (left <= 0.0), 0, -1).astype(jnp.int32)}
        health = jnp.where(left > 0.0, left, jnp.inf).astype(jnp.float32)
        core["cache_left"] = jnp.full(core["cache_lost"].shape, jnp.inf, jnp.float32).at[0].set(health)
        return core, {"left": left}


class TeamChannels(NamedTuple):
    """What each learner hears from its team and reads from the HUD."""

    objective_status: Any
    capture_progress: Any
    ally_position: Any
    ally_place_known: Any
    ally_place_ago: Any
    ally_place_error: Any
    ally_alive: Any
    ally_sees_enemy: Any
    own_alive_count: Any = None
    enemy_alive_count: Any = None
    enemy_hint_age: Any = None
    enemy_deaths_since_hint: Any = None
    reinforce_hint: Any = None
    reinforce_hint_age: Any = None
    reinforce_arrived_ago: Any = None
    ally_saw_grenade: Any = None
    # With `Level1Config.contract` (else None): the reserved ally columns of `Observation`.
    ally_velocity: Any = None
    ally_known: Any = None
    ally_report_age: Any = None
    ally_next_waypoint: Any = None
    cache_stands: Any = None  # with `Level1Config.heads` (else None): see `Observation`


class MapKnowledge(NamedTuple):
    """What a player knows before the round, and the clock."""

    time: Any
    time_left: Any
    settings: Any
    ally_mask: Any
    area_mask: Any
    # With `Level1Config.level0_state` (else None): the round is in play, and the bot stands in a weapon-lower zone.
    round_in_play: Any = None
    in_weapon_lower_zone: Any = None
    # With `Level1Config.heads` (else None): the weapon cache, see `Observation`.
    cache_position: Any = None
    cache_area: Any = None
    cache_reach: Any = None


class Knowledge(NamedTuple):
    """Everything a team's learners know or remember. `observe` builds the observation from this alone, so no
    world field reaches a policy without passing through one of these parts. `area_ids` is for the host only."""

    own: OwnState
    perception: Perception
    memory: Memory
    team: TeamChannels
    map: MapKnowledge
    area_ids: Any
    # With `Level1Config.heads` (else None), for the host only: what the scripted skills last asked of each learner
    # (`jaxmotor.IntentArrays`, R x L) and the enemy slot of its aim target (R x L, -1 for none). They are the
    # target of behaviour cloning, never an input of a policy.
    skill_intent: Any = None
    skill_aim_slot: Any = None
    team_truth: Any = None
    round_left: Any = None


def observe(knowledge: Knowledge) -> Observation:
    """The observation of `knowledge`. It reads nothing else: the world never reaches it."""
    own, seen, memory, team, known = (
        knowledge.own,
        knowledge.perception,
        knowledge.memory,
        knowledge.team,
        knowledge.map,
    )
    return Observation(
        time=known.time,
        time_left=known.time_left,
        objective_status=team.objective_status,
        capture_progress=team.capture_progress,
        alive=own.alive,
        area=own.area,
        position=own.position,
        sees_enemy=jnp.asarray(seen.enemy_in_sight).any(axis=-1) & jnp.asarray(own.alive),
        goal_kind=own.goal_kind,
        goal_area=own.goal_area,
        ammo=own.ammo,
        magazines=own.magazines,
        knobs=own.knobs,
        settings=known.settings,
        ally_position=team.ally_position,
        ally_in_sight=seen.ally_in_sight,
        ally_place_known=team.ally_place_known,
        ally_place_ago=team.ally_place_ago,
        ally_place_error=team.ally_place_error,
        ally_alive=team.ally_alive,
        ally_sees_enemy=team.ally_sees_enemy,
        own_alive_count=team.own_alive_count,
        enemy_alive_count=team.enemy_alive_count,
        enemy_hint_age=team.enemy_hint_age,
        enemy_deaths_since_hint=team.enemy_deaths_since_hint,
        reinforce_hint=team.reinforce_hint,
        reinforce_hint_age=team.reinforce_hint_age,
        reinforce_arrived_ago=team.reinforce_arrived_ago,
        flame_seen_position=seen.flame_seen_position,
        flame_seen_ago=seen.flame_seen_ago,
        flame_seen_known=seen.flame_seen_known,
        flame_heard_bearing=seen.flame_heard_bearing,
        flame_heard_distance=seen.flame_heard_distance,
        flame_heard_known=seen.flame_heard_known,
        own_flames=own.own_flames,
        own_air_used=own.own_air_used,
        own_restricted=own.own_restricted,
        own_deaf=own.own_deaf,
        ally_mask=known.ally_mask,
        enemy_position=memory.enemy_position,
        enemy_seen_ago=memory.enemy_seen_ago,
        enemy_known=memory.enemy_known,
        enemy_in_sight=seen.enemy_in_sight,
        health=own.health,
        health_age=own.health_age,
        area_ids=knowledge.area_ids,
        explosives_held=own.explosives_held,
        magazine_capacity=own.magazine_capacity,
        area_offset=own.area_offset,
        gun_modes=own.gun_modes,
        has_bipod=own.has_bipod,
        own_bipod_down=own.own_bipod_down,
        has_sights=own.has_sights,
        own_sights=own.own_sights,
        own_fire_mode=own.own_fire_mode,
        own_lights=own.own_lights,
        own_charge=own.own_charge,
        own_charge_position=own.own_charge_position,
        molotov_reach=own.molotov_reach,
        incendiary_reach=own.incendiary_reach,
        own_plant=own.own_plant,
        own_plant_position=own.own_plant_position,
        charge_reach=own.charge_reach,
        can_prone=own.can_prone,
        bundle_reach=own.bundle_reach,
        skill_intent=knowledge.skill_intent,
        skill_aim_slot=knowledge.skill_aim_slot,
        team_truth=knowledge.team_truth,
        round_left=knowledge.round_left,
        **{n: getattr(own, n) for n in LEVEL0_OWN_FIELDS},
        cache_position=known.cache_position,
        cache_area=known.cache_area,
        cache_reach=known.cache_reach,
        cache_stands=team.cache_stands,
        round_in_play=known.round_in_play,
        in_weapon_lower_zone=known.in_weapon_lower_zone,
        area_features=memory.area_features,
        area_mask=known.area_mask,
        heard_ago=seen.heard_ago,
        heard_bearing=seen.heard_bearing,
        heard_distance=seen.heard_distance,
        heard_known=seen.heard_known,
        seen_fire_ago=seen.seen_fire_ago,
        seen_fire_position=seen.seen_fire_position,
        seen_fire_kind=seen.seen_fire_kind,
        seen_fire_known=seen.seen_fire_known,
        hit_direction=seen.hit_direction,
        hit_ago=seen.hit_ago,
        enemy_uncertainty=memory.enemy_uncertainty,
        enemy_event_ago=memory.enemy_event_ago,
        enemy_event_known=memory.enemy_event_known,
        enemy_shot_count=memory.enemy_shot_count,
        ally_saw_grenade=team.ally_saw_grenade,
        grenade_known=seen.grenade_known,
        grenade_position=seen.grenade_position,
        grenade_first_ago=seen.grenade_first_ago,
        grenade_seen_ago=seen.grenade_seen_ago,
        grenade_in_view=seen.grenade_in_view,
        grenade_kind=seen.grenade_kind,
        grenade_values=seen.grenade_values,
        grenade_heard_ago=seen.grenade_heard_ago,
        grenade_heard_bearing=seen.grenade_heard_bearing,
        grenade_heard_distance=seen.grenade_heard_distance,
        grenade_heard_known=seen.grenade_heard_known,
        gun_rows=own.gun_rows,
        gun_mask=own.gun_mask,
        gun_place=own.gun_place,
        enemy_gun=memory.enemy_gun,
        step_heard_known=seen.step_heard_known,
        step_heard_ago=seen.step_heard_ago,
        step_heard_bearing=seen.step_heard_bearing,
        step_heard_distance=seen.step_heard_distance,
        step_heard_sound=seen.step_heard_sound,
        own_armour=own.own_armour,
        own_protected=own.own_protected,
        own_suppression=own.own_suppression,
        enemy_armour=memory.enemy_armour,
        ally_velocity=team.ally_velocity,
        ally_known=team.ally_known,
        ally_report_age=team.ally_report_age,
        ally_next_waypoint=team.ally_next_waypoint,
        resupply_in=own.resupply_in,
        supply_budget=own.supply_budget,
        kit_change_pending=own.kit_change_pending,
        allowed_items=own.allowed_items,
        **{n: getattr(own, n) for n in ORDER_FIELDS},
        item_in_sight=seen.item_in_sight,
        **{n: getattr(memory, n) for n in ITEM_FIELDS if n != "item_in_sight"},
    )


class StepInfo(NamedTuple):
    """What happened in one step. Per round (R): enemy lives taken, own lives lost and whether the round is over.
    Per learner (R x L): the health it took from enemies, the health it lost, the health of teammates it took, and
    whether it died. A kill counts a full health (`FULL_HEALTH`) while the cores have no health below it; a death
    takes the health the bot had left (a bot hit for 60 and then killed has lost 100 in all)."""

    kills: Any
    deaths: Any
    done: Any
    dealt: Any = None
    taken: Any = None
    to_teammates: Any = None
    died: Any = None
    alive: Any = None  # R x L: whether each learner was alive when the step began
    # What the reward side reads to tell which teammates fight together, all at the step's end:
    positions: Any = None  # R x L x 3: where each learner is
    sees_mate: Any = None  # R x L x L: learner i sees teammate j now
    sees_enemy: Any = None  # R x L x E: learner i sees enemy e now


class StepStart(NamedTuple):
    """What one decision step of a `Level1Env` reads before its ticks and adds up over them (`Level1Env.start_step`):
    who lived and their health (R x A), who died (R x A) and the start positions (R x A x 3, on the device)."""

    alive: np.ndarray[Any, Any]
    health: np.ndarray[Any, Any]
    died: np.ndarray[Any, Any]
    start: Any


class TickStart(NamedTuple):
    """What one tick's events are read against (`Level1Env.tick_start`): the state before it, the kill counts so
    far (enemies, teammates) and the world's items (None when the env does not feed them)."""

    before: tuple[Any, Any, Any, Any]
    kills: Any
    mates: Any
    items: dict[str, Any] | None


def scripted_commands(intents: IntentArrays) -> TeamOrders:
    """The batch's command for the learners' intents when no level 0 plays them through the motor: the move, stance,
    aim, fire, reload, throw and weapon-switch intents pass through."""
    return command(intents, requests=True)


class GoalState(NamedTuple):
    """The goals the learner's bots stand on: the action, set by the host between decisions."""

    kind: Any
    area: Any
    point: Any
    waypoints: Any
    urgency: Any = None
    orders: Any = None


class LearnerState(NamedTuple):
    goals: GoalState
    skills: SkillState
    # The intents of the last decision, which `Level0Hook` reads as the order; None on the batch's own walk.
    order: Any = None


def _area_center(ids: Any, centers: Any, area: Any) -> Any:
    i = jnp.clip(jnp.searchsorted(ids, area), 0, ids.shape[0] - 1)
    return jnp.where((ids[i] == area)[..., None], centers[i], 0.0)


def _with_orders(intents: IntentArrays, o: HeadOrders) -> IntentArrays:
    """`intents` with the aim, stance, speed, fire, primitive, reload, throw and weapon switch of the active heads in
    place of the skills' (the skills never switch weapons)."""

    def pick(order: Any, own: Any) -> Any:
        use = o.active.reshape(o.active.shape + (1,) * (jnp.ndim(order) - o.active.ndim))
        return jnp.where(use, order, own)

    def pick_throw(order: Any, own: Any) -> Any:
        return jnp.where(o.active | o.throw_only, order, own)

    ordered = intents._replace(
        crouch=pick(o.crouch, intents.crouch),
        prone=intents.prone if o.prone is None else o.active & o.prone,
        aim_at=pick(o.aim_agent, intents.aim_at),
        fire=pick(o.fire, intents.fire),
        has_aim_point=pick(o.has_aim_point, intents.has_aim_point),
        aim_point=pick(o.aim_point, intents.aim_point),
        speed=pick(o.speed, intents.speed),
        primitive=pick(o.primitive, intents.primitive),
        primitive_point=pick(o.aim_point, intents.primitive_point),
        primitive_side=pick(o.primitive_side, intents.primitive_side),
        primitive_hold=intents.primitive_hold
        if o.primitive_hold is None
        else pick(o.primitive_hold, PEEK_HOLD if intents.primitive_hold is None else intents.primitive_hold),
        reload=pick(o.reload, intents.reload),
        throw_kind=pick_throw(o.throw_kind, intents.throw_kind),
        throw_area=pick_throw(o.throw_area, intents.throw_area),
        switch_to=None if o.switch_to is None else jnp.where(o.active, o.switch_to, -1),
        bipod=intents.bipod if o.bipod is None else o.active & o.bipod,
        detonate=intents.detonate if o.detonate is None else (o.active | o.throw_only) & o.detonate,
        plant=intents.plant if o.plant is None else (o.active | o.throw_only) & o.plant,
        take_back=intents.take_back if o.take_back is None else o.active & o.take_back,
        fire_mode=intents.fire_mode
        if o.fire_mode is None
        else pick(o.fire_mode, FIRE_WEAPON if intents.fire_mode is None else intents.fire_mode),
    )
    if o.sights is None:
        return ordered
    chosen = o.active & (o.sights != SIGHTS_BY_RULE)
    return ordered._replace(sights=jnp.where(chosen, o.sights == 1, sights_wanted(ordered)))


def carry_out_throw(intents: IntentArrays, kind: Any, area: Any, asked: Any) -> IntentArrays:
    """`intents` with a one-shot utility throw of level 1: each bot where `asked` throws an item of `kind` (an index
    into `mapgen.sim.explosive_use.ALL_KINDS`) at nav area `area`, and every other bot keeps the throw intent of its
    skills. The throw is level 1's, so level 2's utility orders reach level 0 through here."""
    held = no_orders(asked.shape[0])._replace(
        throw_kind=kind.astype(jnp.int32),
        throw_area=area.astype(jnp.int32),
        throw_only=asked,
        bipod=None,
        detonate=None,
        plant=None,
        take_back=None,
        fire_mode=None,
        primitive_hold=None,
        sights=None,
    )
    return _with_orders(intents, held)


def left_to_level0(intents: IntentArrays) -> TeamOrders:
    """The batch's command for bots whose `intents` a learned level 0 carries out (`Level0Hook`): the order waits in the
    policy's state (its field `order`), and the hook makes the moves, stance, fire and requests from level 0's output,
    so none of them come from here."""
    held = intents._replace(
        move_to=jnp.full_like(intents.move_to, -1),
        reload=jnp.zeros_like(intents.reload),
        switch_to=None if intents.switch_to is None else jnp.full_like(intents.switch_to, -1),
        detonate=None if intents.detonate is None else jnp.zeros_like(intents.detonate),
        plant=None if intents.plant is None else jnp.zeros_like(intents.plant),
        take_back=None if intents.take_back is None else jnp.zeros_like(intents.take_back),
        throw_kind=jnp.full_like(intents.throw_kind, -1),
        throw_area=jnp.full_like(intents.throw_area, -1),
    )
    return command(held, requests=True)


def gun_names(
    weapons: Sequence[str], kits: KitTable | None, secondaries: Sequence[str | None] = ()
) -> Sequence[str | DrawnGun]:
    """The guns of the engagement's catalogue (`JaxEngagement`), as `Level0Hook` names them: those of the drawn `kits`,
    or each agent's own of `weapons` with the grips of its class kit, and then the pistols behind them."""
    if kits is not None:
        return kits.names
    grips = [DrawnGun(w, grips_of(w)) if grips_of(w) else w for w in weapons]
    return [*grips, *(w for w in secondaries if w is not None)]


def learned_hook(
    plug: Level0Plug,
    policies: JaxPolicies,
    commanded: Sequence[int],
    *,
    gun_catalogue: Sequence[str | DrawnGun],
    latency: float,
    knobs: Sequence[Level0Knobs] = (),
    rays: int = 0,
    field: HullField | None = None,
    slides: bool = False,
    pickups: bool = False,
    sights: bool = False,
    jumps: bool = False,
    launcher: bool = False,
) -> Level0Hook:
    """The hook that plays the bots of the `commanded` teams by the frozen level 0 of `plug` and every other bot by the
    scripted one. `gun_catalogue` holds the guns of the engagement's catalogue (`gun_names`)."""
    return Level0Hook(
        policies,
        tuple(commanded),
        frozen_level0(under_order_rules(plug.level0), plug.params),
        level0_carry(plug.carry, pickups=pickups, sights=sights),
        scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM),
        latency=latency_steps(latency, TICK),
        knobs=knobs,
        rays=rays,
        field=field,
        switches=plug.switches,
        slides=slides,
        pickups=pickups,
        sights=sights,
        jumps=jumps,
        jump_orders=plug.level0 is scripted_level0,
        # Level 0 plays the launcher itself (`mapgen.sim.level0launcher`): the one round of the explosives.
        launcher=row_of(LAUNCHER_DEFINITION) if launcher else None,
        gun_catalogue=gun_catalogue,
    )


def _learners(
    bound: tuple[Any, Any, Callable[[IntentArrays], TeamOrders] | None],
    obs: TeamObservations,
    state: LearnerState,
    params: JaxSkillParams,
    key: jax.Array,
) -> tuple[TeamOrders, LearnerState]:
    ids, centers, level0 = bound
    g = state.goals
    live = obs.alive & obs.active
    count = (g.waypoints >= 0).sum(axis=1).astype(jnp.int32)
    goals = no_goals(g.kind.shape[0], ROUTE_WIDTH)._replace(
        kind=jnp.where(live, g.kind, NO_GOAL).astype(jnp.int32),
        area=g.area,
        point=g.point,
        waypoints=g.waypoints,
        count=count,
        centers=_area_center(ids, centers, g.waypoints),
    )
    intents, skill = skills(obs, goals, state.skills, params, key)
    if g.orders is not None:
        intents = _with_orders(intents, g.orders)
    if level0 is None:
        return left_to_level0(intents), LearnerState(g, skill, intents)
    return level0(intents), LearnerState(g, skill)


def _opponents(
    shoot: bool, obs: TeamObservations, state: SkillState, params: JaxSkillParams, key: jax.Array
) -> tuple[TeamOrders, SkillState]:
    players = obs.alive.shape[0]
    if not shoot:
        return command(idle_intents(players)), state
    intents, state = skills(obs, no_goals(players, 1), state, params, key)
    return scripted_command(intents, obs), state


# The policy functions are shared objects, one for each kind, so envs on other regions name the same trace and can
# be stepped together (`mapgen.sim.level1games`); each env's area tables are bound to them as loop inputs.
_OPPONENT_POLICIES: Final = {shoot: functools.partial(_opponents, shoot) for shoot in (False, True)}


@functools.cache
def _learner_policy(
    level0: Callable[[IntentArrays], TeamOrders] | None,
) -> Callable[[tuple[Any, Any], TeamObservations, LearnerState, JaxSkillParams, jax.Array], tuple[TeamOrders, Any]]:
    """`_learners` with `level0` fixed, taking the area ids and centers as its bound tables."""

    def policy(
        bound: tuple[Any, Any], obs: TeamObservations, state: LearnerState, params: JaxSkillParams, key: jax.Array
    ) -> tuple[TeamOrders, LearnerState]:
        ids, centers = bound
        return _learners((ids, centers, level0), obs, state, params, key)

    return policy


def _check_secondary_damage(seconds: Sequence[str | None] | None) -> None:
    """Refuse a second gun whose weapon has no damage curve or no penetration power in the theater values: with
    combat, every round hits by hit group and goes through bodies, so a gun without both rows cannot fire."""
    values = theater_values.load()
    missing = sorted(
        {
            w
            for w in seconds or ()
            if w is not None and not (bullet_damage.ammo_curve(values, w, "tug") and bullet_pierce.has_power(values, w))
        }
    )
    if missing:
        raise Level1EnvError(
            f"the second gun needs the theater damage and penetration rows of {', '.join(missing)},"
            " and the theater values lack them"
        )


def _check_plugged_level0(config: Level1Config, hull_field: HullField | None) -> None:
    """Refuse a configuration a plugged level 0 cannot run with."""
    if not config.combat:
        # A level 0's rounds leave along the motor's view, which only the bullet hook reads.
        raise Level1EnvError("a level 0 needs combat on")
    if hull_field is None:
        # The motor moves the learners against the region's collision mesh.
        raise Level1EnvError("a level 0 needs the region's hull_field")


@jax.jit
def _round_spares(guns: Any, held: dict[str, Any]) -> Any:
    """R x A: `spare_loads` of the gun each agent of each round holds (`held`: its row of `guns` and its magazines)."""
    return jax.vmap(lambda g: spare_loads(agent_tables(guns, g["kit"]), g))(held)


@dataclass(frozen=True)
class OuterRounds:
    """The rounds of a level above (`mapgen.sim.level2env`) that a `Level1Env` plays in place of its own region
    rounds: who plays, with what, by which rules. The bots of the `commanded` teams take level-1 goals, and every other
    team plays its policy of `others` under the scripted level 0. Level 1 keeps its own reading of the world and its
    own orders, so a bot reads and does under a level above what it learned to."""

    sim_map: SimMap
    agents: tuple[AgentSpec, ...]
    commanded: tuple[int, ...]
    others: Mapping[int, JaxTeam]
    weapons: tuple[str, ...]
    vests: tuple[str, ...]
    settings: GameSettings
    rules: JaxCheckpointRules
    # The hooks that come after the rules.
    hooks: tuple[Any, ...]
    time_limit: float
    # R x A: the armour class each agent wears; None for no armour.
    armour_class: np.ndarray[Any, Any] | None = None
    # The drawn kits of every life, in place of `weapons`, `vests` and `armour_class`; None for the fixed guns.
    kits: KitTable | None = None
    recent_fire: bool = False
    resupplied: tuple[bool, ...] | None = None  # which agents get a new kit in their spawn zone; None: all
    sights: bool = False
    jumping: bool = False  # `Level1Config.jumping`; the links of `sim_map` are open or closed already
    # How the first bots aim and turn; every other bot has the default. None: as the episode says.
    motor_knobs: tuple[Level0Knobs, ...] | None = None
    # Which agents are the server's own bots; None: nobody. Their rounds follow the punch of the last ones, they hold no
    # pulled grenade back, and they run from one.
    server_bots: tuple[bool, ...] | None = None
    low_light: Darkness | None = None
    low_light_strength: float | None = None  # None: each round draws its own (`Level1Episode.low_light`)


# What level 1 reads of the batch after each tick, by the state that holds it (`Level1Env.tick_reads`). A name that is
# missing here costs a transfer of its own each tick, nothing else.
CORE_READS: Final = (
    *("alive", "area_index", "beam_light", "blast_from", "blast_hit_tick", "breaking_taken", "can_plant", "crouched"),
    *("dust", "explosive_count", "flame_until", "health", "kit_row", "light_shows", "lives", "low_light_strength"),
    *("mode_seen", "night_vision_gear", "night_vision_order", "pair_sight", "plant_point", "positions", "prone"),
    *("protected", "reached", "reloading", "respawns", "resupplied", "round_over", "siderail_kind", "siderail_on"),
    "restricted",
    *("sight_key", "sights", "smoke_center", "smoke_until", "stage", "suppression", "under_water", "view"),
    *("fire_area", "fire_center", "fire_kind", "fire_row", "fire_start", "blind_peak", "blind_from", "blind_ticks"),
    *("eye_offset", "eye_z", *deafness.KEYS),
)
GUN_READS: Final = (
    *("gun_estimate", "gun_hand", "gun_kind", "gun_kit", "gun_list_estimate", "gun_list_kit", "gun_mags"),
    *("gun_reload", "gun_shots", "health_age"),
)
GRENADE_READS: Final = (
    *("blast_tick", "charge_area", "charge_at", "charge_item", "charge_state", "command_agent", "command_kind"),
    "command_state",
    *("command_target", "command_tick", "drop_area", "drop_at", "drop_tick", "land_air", "land_late"),
    *("land_point", "land_release", "launch_armed", "launch_origin", "launch_point", "local"),
)
TEAM_READS: Final = (
    *("heard_distance", "heard_time", "heard_yaw"),
    *("seen_fire_kind", "seen_fire_position", "seen_fire_time"),
)


def _peek_or(state: Mapping[str, Any], name: str, default: Any = None) -> Any:
    """Entry `name` of `state` for reading only; `default` when it has none."""
    return peek(state, name) if name in state else default


class _BoundJit:
    """Binds a static prefix to a module-level `jax.jit` function while forwarding `lower` and `trace`."""

    __slots__ = ("_fn", "_prefix")

    def __init__(self, fn: Any, *prefix: Any) -> None:
        self._fn = fn
        self._prefix = prefix

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*self._prefix, *args, **kwargs)

    def lower(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.lower(*self._prefix, *args, **kwargs)

    def trace(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn.trace(*self._prefix, *args, **kwargs)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_mate_sight(batch: JaxBatch, state: Any, tick: Any) -> Any:
    return jax.vmap(batch.teammate_sight, in_axes=(0, None))(state, tick)
