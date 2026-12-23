"""The level-1 training environment: bots play goals on a region of a stock map, level 0 plays the motion.

`Level1Env` is a batch of rounds of one region of a stock map (`mapgen.sim.regionmap.region_sim_map`) on the JAX
core (`mapgen.sim.jaxbatch.JaxBatch`). The learner is team 2: `Level1Config.learners` bots, each given one
goal per decision. A goal is a `mapgen.sim.jaxskills.Goals` row in its small form (`Action`): a kind (move to an
area, hold an angle, clear a room, follow a route; `NO_GOAL` keeps the bot standing), an area, the point a hold
watches and up to `ROUTE_WIDTH` areas. The goals and the spawns are nav areas of the region. One decision runs
the level-1 skills (`mapgen.sim.jaxskills`) and level 0 (`mapgen.sim.jaxmotor`) for the ticks of one decision
step (`mapgen.sim.policy.DECISION_STEP`, 10 Hz). Opponents (team 3) are passive: they stand still, and with
`Level1Config.opponents == "shooting"` they shoot what they see.

Level 0 is frozen. By default the learners' intents pass to the batch as they are (the scripted level 0 on the
batch's own walk). A `Level0Plug` (a level 0 of `mapgen.sim.level0hook`: `scripted_level0`, or `learned_level0`
with its parameters) plays the learners, and opponents that take goals, through the motor instead
(`mapgen.sim.level0hook.Level0Hook`): level 0 gets each learner's order `Level1Config.order_latency` late, resolved by
the conflict rules (`mapgen.sim.level0hook.under_order_rules`), and moves, turns and fires the bot. Its parameters are
held fixed (`frozen_level0`), so no gradient reaches them.

The observation and the action are the two small named tuples `Observation` and `Action`; nothing else of the
environment depends on their layout. The environment gives no reward: it gives what happened in a step
(`StepInfo`) for a reward to be made from.

What a stage switches on (`Level1Config.stage`): `teammates` off keeps one bot in each team; the doors, climbs,
explosives and flash switches are those of `mapgen.sim.features`. `level1_envs` plays the regions of the sampler,
never a held-out map unless asked.

Combat (`Level1Config.combat`) gives every bot the gun of its class kit (`mapgen.sim.kits`): fire cycles,
magazines and reloads come from `mapgen.sim.jaxguns` through the engagement hook, with no combat rules of this
module's own. Each episode samples, from the seed, the level-0 skill knobs of every bot
(`mapgen.sim.settings.Level0Knobs`, inside `KNOB_RANGES`) and the server settings (`sample_settings`). Both are in
the observation (`Observation.knobs`, `Observation.settings`), so a policy can adapt to them. The reaction time
changes the engagement; the other knobs are inputs for the learned level 0. With the stage's `respawns` switch on,
the region gets one synthetic stage whose spawn zones are the nav areas the bots spawn in. Nothing is captured there,
so the game's rules bring nobody back; the stage's `training_waves` switch adds reinforcement waves
(`mapgen.sim.settings.TrainingWaves`, with sampled counts and ratios) that do. With `respawns` off nobody respawns.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import (
    bullet_damage,
    bullet_pierce,
    deafness,
    drowning,
    firesight,
    habits,
    kit_table,
    level1guns,
    stepperception,
    theater_values,
    weaponlights,
)
from mapgen.sim import glare as glare_module
from mapgen.sim import grenadeperception as grenades
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.areafeatures import FEATURES, Situation, area_features
from mapgen.sim.armour import HIT_GROUPS, group_factor
from mapgen.sim.breakage import BREAK_DB, Breakables, break_range
from mapgen.sim.bullet_damage import FULL_HEALTH
from mapgen.sim.cacheattack import cache_needs
from mapgen.sim.concealment import cover_volumes, depth_through
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1_1V1
from mapgen.sim.enemyevents import EnemyEvents
from mapgen.sim.explosive_use import (
    ALL_KINDS,
    BUNDLE,
    C4,
    DEFAULT_DEFINITIONS,
    EYE_HEIGHT,
    FIRE,
    FIRE_KINDS,
    GONE_OFF,
    INCENDIARY,
    NEAREST_ENEMY,
    PENDING,
    ExplosiveCommand,
    smoke_radii,
    ticks,
)
from mapgen.sim.explosive_use import KINDS as EXPLOSIVE_KINDS
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.features import CurriculumStage
from mapgen.sim.fireperception import BEARING_NOISE, DISTANCE_NOISE, SEEN_KINDS, hearing_range
from mapgen.sim.guns import BURST, SEMI
from mapgen.sim.healthbit import health_bit
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import (
    CACHE_HEALTH,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    JaxPolicies,
    JaxTeam,
    next_power_of_two,
    peek,
    round_keys,
)
from mapgen.sim.jaxdrops import FREE, ITEM, ItemTables, items_in_sight
from mapgen.sim.jaxexplosives import CACHE_MIDDLE, LYING, NO_CHARGE, JaxExplosives
from mapgen.sim.jaxguns import MODE_FEATURES, agent_tables, capacity, spare_loads
from mapgen.sim.jaxkits import JaxKits
from mapgen.sim.jaxmotor import FIRE_WEAPON, PEEK_HOLD, IntentArrays, command, idle_intents, scripted_command
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.jaxsightmemory import NEVER, JaxSightMemory
from mapgen.sim.jaxskills import (
    NO_GOAL,
    JaxSkillParams,
    SkillState,
    idle_skill_intents,
    jax_skill_params,
    no_goals,
    skill_state,
    skills,
)
from mapgen.sim.jumplinks import without_jumps
from mapgen.sim.kit_draw import DrawnGun, Pool
from mapgen.sim.kit_table import KitTable
from mapgen.sim.kitreport import ALLIES, KitReports, kit_stats
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, grips_of, kit_guns, secondary_guns, secondary_of
from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD, area_grid, area_under, row_of
from mapgen.sim.level0env import MIN_START_SEPARATION
from mapgen.sim.level0hook import (
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_POINT,
    Level0,
    Level0Hook,
    Level0Switches,
    frozen_level0,
    latency_steps,
    learned_level0,
    level0_carry,
    scripted_level0,
    under_order_rules,
)
from mapgen.sim.level0loadout import ARMOUR_CLASSES, ARMOUR_ITEMS, MISREAD_CURVE
from mapgen.sim.level0order import ORDER_LATENCY, PICKUP_DONE, PICKUP_NOT_FOUND, sights_wanted
from mapgen.sim.level0tables import region_world
from mapgen.sim.level1contract import AREA_COLUMNS, OWN_RESERVED, TEAM_RESERVED, reserved_columns
from mapgen.sim.level1glances import EnemyGlances
from mapgen.sim.level1hints import EnemyHints
from mapgen.sim.level1items import CLASS_WIDTH, FILL_PRIOR, GRENADE_KINDS, KnownItems, RepeatedPickups
from mapgen.sim.level1items import FIELDS as ITEM_FIELDS
from mapgen.sim.level1mates import Callout, MatePlaces
from mapgen.sim.level1order import FIELDS as ORDER_FIELDS
from mapgen.sim.level1order import (
    GoalOrder,
    HeldOrder,
    OrderError,
    hold_order,
    next_waypoints,
    order_rows,
    shortest_path,
)
from mapgen.sim.level1own import LEVEL0_OWN_FIELDS, OwnLevel0, OwnTrack, read_level0
from mapgen.sim.limits import AIM_ERROR_DEG, SHARE_DELAY
from mapgen.sim.loadout import engagement_class
from mapgen.sim.map import SimMap, SimStage, SimZone
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.ordercontract import URGENCIES, UTILITY_DEADLINE
from mapgen.sim.policy import DECISION_STEP, ENGAGEMENT_CLASSES, TeamObservations, TeamOrders
from mapgen.sim.regions import Region, RegionSource, sample_regions
from mapgen.sim.settings import (
    DEFAULT_TRAINING_WAVES,
    EXAM_LOW_LIGHT,
    HABITS,
    HUMAN_AIM,
    HUMAN_TURN,
    LOW_LIGHT,
    MEASURED_AIM_RANGE,
    ROUND_SERVER,
    SETTING_RANGES,
    Concealment,
    Darkness,
    GameSettings,
    Glare,
    HealthNoise,
    Level0Knobs,
    PositionNoise,
    TrainingWaves,
    sample_settings,
    sample_training_waves,
)
from mapgen.sim.sight import (
    DEFAULT_COVER,
    LOOK_TICKS,
    Flash,
    Smoke,
    cover_chance,
    flash_passes,
    held_draws,
    region_table,
)
from mapgen.sim.simdevice import on_sim_device, to_device
from mapgen.sim.skill_params import SkillParams
from mapgen.sim.skillknobs import DEFAULT_TEAM_SKILLS, MARK_AGAIN, MARK_RANGE, MARK_WAIT, TeamSkills
from mapgen.sim.stepperception import StepBuffers
from mapgen.sim.teamchannels import CHANNELS
from mapgen.sim.utilityorder import ordered_item_went_off
from mapgen.sim.voiceperception import GRENADE, VoiceLog, death_sounds

LEARNER_TEAM, OPPONENT_TEAM = 2, 3
# Why a bot's utility order failed (`Level1Env.utility_failed`): not failed; at arrival the bot carried no item of the
# ordered kind or the stage has that kind off; `UTILITY_DEADLINE` passed before its item went off in Y.
UTILITY_NOT_FAILED, UTILITY_NO_KIT, UTILITY_LATE = 0, 1, 2
# The most areas of a route or a room in one goal.
ROUTE_WIDTH: Final = 4
# The seconds into a round and the kind of each fire the scripted thrower of the fire stage throws.
SCRIPTED_FIRE: Final = ((4.0, "fire"), (12.0, "incendiary"))
# When a scripted opponent fires its launcher (`Level1Config.scripted_launcher`): between the two fires.
SCRIPTED_LAUNCH: Final = ((8.0, "launcher"),)
# The fires of each kind a learner keeps in its observation.
FIRE_SLOTS: Final = 2

# The chance a fire is seen through a smoke cloud on the sight line: 0.9 at `SMOKED_FIRE_NEAR` units or less, 0.5 at
# `SMOKED_FIRE_FAR` or more, a straight line between. From one capture at 720p (night map): the fire was mostly
# visible through a cloud at 400 units and a faint glow showed in about half the frames at 1,000. Refine them if a
# later capture disagrees. The fire landed about 8 s after the smoke and burned 15 s, inside the 25 s of the cloud.
# A cloud that lands on the fire never hides it, and a fire without smoke has no range fade.
SMOKED_FIRE_NEAR: Final = 400.0
SMOKED_FIRE_FAR: Final = 1000.0
SMOKED_FIRE_SEEN: Final = (0.9, 0.5)


def smoked_fire_seen_chance(distance: Any) -> Any:
    """The chance a fire `distance` units from the eye is seen through a cloud (`SMOKED_FIRE_SEEN`)."""
    return np.interp(distance, (SMOKED_FIRE_NEAR, SMOKED_FIRE_FAR), SMOKED_FIRE_SEEN)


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
    "turn_rate": (180.0, 600.0 if HUMAN_TURN else 540.0),
    # The habits: factors on today's settings. Nobody has measured these ranges.
    "place_error": (0.5, 2.0),
    "poor_light": (0.4, 1.6),
    "misread": (0.4, 1.6),
    "fire_memory": (0.4, 1.6),
    "callouts": (0.4, 1.6),
    "callout_delay": (0.4, 1.6),
    "notice": (0.4, 1.6),
    "map_period": (0.4, 3.0),
    "map_look": (0.5, 2.0),
    "ammo_error": (0.3, 3.0),
}
KNOB_NAMES: Final = tuple(KNOB_RANGES)
# The knobs of which the lowest value is the best.
_LOWER_IS_BETTER: Final = frozenset(
    {"reaction_time", "aim_spread", "tracking_lag", "place_error", "poor_light", "misread"}
    | {"callout_delay", "map_look", "ammo_error"}
)
# How often to look at the map is a trade-off, because each look costs time: it does not follow the skill.
_NOT_SKILL: Final = frozenset({"map_period"})
# The random stream of the habits, apart from that of the other draws of an episode.
_HABIT_STREAM: Final = 0x4AB17
# The settings the policies see, by `TrainingWaves` field: the respawn waves of the region.
SETTING_NAMES: Final = (
    "wave_count_attackers",
    "wave_count_defenders",
    "wave_count_defenders_per_obj",
    "wave_dpr_attackers",
    "wave_dpr_defenders",
)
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
    settings: GameSettings = ROUND_SERVER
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
    # With charges on (`ExplosiveFeatures.c4`): a bot told to set its charge off waits while the blast would reach it. A
    # rule of this training, not of the game, where a player can blow themselves up.
    charge_hold: bool = True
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

    def settings_vector(self) -> np.ndarray[Any, Any]:
        return np.array([float(getattr(self.waves, n)) for n in SETTING_NAMES], np.float32)


def _draws(*parts: int) -> np.random.Generator:
    """The random stream of `parts` (the seed, the purpose, the tick and what else tells the draws apart). Take one
    array with the rounds first from each stream: round r then has the same draws in a batch of any size."""
    return np.random.default_rng(np.random.SeedSequence(parts))


# A bot is at most this far from what it dropped in the same tick, in units.
DROP_REACH: Final = 64.0
# The streams of the draws that decide whether a bot sees a thing past smoke (`mapgen.sim.sight.held_draws`). Each kind
# of thing has its own, so a look at one tells nothing about the look at another. Players have `sight.LOOK_SEED`.
FIRE_LOOK_STREAM: Final = 0x10_000D
GRENADE_LOOK_STREAM: Final = 0x10_000F
LAUNCHER_LOOK_STREAM: Final = 0x10_0010
ITEM_LOOK_STREAM: Final = 0x10_0011
CHARGE_LOOK_STREAM: Final = 0x10_0013
CLOCK_STREAM: Final = 0x10_0014


def _slow_errors(seed: int, tick: int, team: int, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """Standard normals of `shape` (R x P x E x 3, one for each player and enemy) that turn from one draw into the
    next over `LOOK_TICKS`, with the same spread at every tick."""
    look, into = divmod(tick, LOOK_TICKS)
    angle = 0.5 * np.pi * into / LOOK_TICKS
    before, after = (_draws(seed, 2, look + k, team).standard_normal(shape) for k in range(2))
    return np.asarray(np.cos(angle) * before + np.sin(angle) * after)


def _call_draws(seed: int, tick: int, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    """6 x `shape` (rounds first): the draws of the callouts of the sightings that begin at `tick`: two uniform ones,
    for the chance and the delay, three normal ones, for the error of the called places on each axis, and a uniform one
    for the chance of a mark."""
    chances = [_draws(seed, 5, tick, part).random(shape) for part in range(2)]
    errors = [_draws(seed, 5, tick, part).standard_normal(shape) for part in range(2, 5)]
    return np.stack([*chances, *errors, _draws(seed, 5, tick, 5).random(shape)])


def knobs_at(skill: float) -> Level0Knobs:
    """The level-0 knobs of a bot of `skill`: every knob that far from its worst end (0) to its best end (1) of
    `KNOB_RANGES`. A habit goes from its worst end over 1 (at skill 0.5) to its best end; `map_period` stays 1.
    The exams of level 1 and every bot of level 2 have their skill from here."""
    values = {}
    for name, (low, high) in KNOB_RANGES.items():
        worst, best = (high, low) if name in _LOWER_IS_BETTER else (low, high)
        if name in _NOT_SKILL:
            values[name] = 1.0
        elif name in HABITS:
            values[name] = 1.0 + (
                (worst - 1.0) * (1.0 - 2.0 * skill) if skill < 0.5 else (best - 1.0) * (2.0 * skill - 1.0)
            )
        else:
            values[name] = worst * (1.0 - skill) + best * skill
    return Level0Knobs(**values)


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
    # reach the bot, `Level1Config.charge_hold` keeps the trigger back.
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
    # order's area X and the order's next waypoints join too (`areafeatures.AreaFeatures.view`). `area_ids` turns a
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
    # With `Level1Config.live_grenades` (else None), R x L x `grenadeperception.SLOTS`: the grenades the learner sees
    # now, nearest first (`grenade_known` marks a used row): the position relative to the learner, the seconds since
    # it landed and its kind (an `explosive_use.KINDS` index, -1 in an empty row). Never the fuse time left. And the
    # landings it heard in the last `fireperception.RECENT_SECONDS`, newest first: seconds since, a noisy bearing
    # (degrees, +x is 0, +y is 90) and a noisy distance, never the kind or the thrower. The bearing and the distance
    # are from where the learner stood when the grenade landed. Empty rows hold 0.
    grenade_known: Any = None
    grenade_position: Any = None
    grenade_landed_ago: Any = None
    grenade_kind: Any = None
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
    # `SLOTS` other players in the last `fireperception.RECENT_SECONDS`, newest first: seconds since, a noisy bearing
    # (degrees, +x is 0, +y is 90) and a noisy distance, from where the learner stood then. A row never says whose
    # step it is, a teammate's or an enemy's. Empty rows hold 0.
    step_heard_known: Any = None
    step_heard_ago: Any = None
    step_heard_bearing: Any = None
    step_heard_distance: Any = None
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


class _Snapshot(NamedTuple):
    """The world at one tick, kept for the team channels: who is alive, where, and who sees an enemy."""

    tick: int
    alive: Any
    positions: Any
    sees: Any
    sees_grenade: Any = None  # R x P: the agent sees a live grenade
    deaths: Any = None  # R x P: how often each player has died by this tick
    respawns: Any = None  # R x P: how often each player has come back to life by this tick
    # 2 x R x P: the draws of the sighting under way, for whether it is called out and how late.
    call: Any = None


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
    grenade_landed_ago: Any = None
    grenade_kind: Any = None
    grenade_heard_ago: Any = None
    grenade_heard_bearing: Any = None
    grenade_heard_distance: Any = None
    grenade_heard_known: Any = None
    # With `Level1Config.footsteps` (else None): the `Observation.step_heard_*` fields.
    step_heard_known: Any = None
    step_heard_ago: Any = None
    step_heard_bearing: Any = None
    step_heard_distance: Any = None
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

    def setup(self, batch: JaxBatch) -> dict[str, Any]:
        return {"left": np.full(batch.alive.shape[0], CACHE_HEALTH, np.float32)}

    def tick(
        self, batch: JaxBatch, core: dict[str, Any], own: dict[str, Any], *, sight: Any, key: Any, tick: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        left = jnp.maximum(own["left"] - core["cache_lost"][0], 0.0)
        core = {**core, "cache_blast": jnp.where((own["left"] > 0.0) & (left <= 0.0), 0, -1).astype(jnp.int32)}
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
        sees_enemy=jnp.asarray(np.asarray(seen.enemy_in_sight).any(axis=-1) & np.asarray(own.alive)),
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
        grenade_landed_ago=seen.grenade_landed_ago,
        grenade_kind=seen.grenade_kind,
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
    who lived and their health (R x A), the kills credited to each player (enemies, teammates; 2 x R x A), who died
    (R x A) and the start positions (R x A x 2)."""

    alive: np.ndarray[Any, Any]
    health: np.ndarray[Any, Any]
    credit: np.ndarray[Any, Any]
    died: np.ndarray[Any, Any]
    start: np.ndarray[Any, Any]


class TickStart(NamedTuple):
    """What one tick's events are read against (`Level1Env.tick_start`): the state before it, the kill counts so
    far (enemies, teammates) and the world's items (None when the env does not feed them)."""

    before: tuple[Any, Any, Any, Any]
    kills: Any
    mates: Any
    items: dict[str, np.ndarray[Any, Any]] | None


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
        launcher=row_of(DEFAULT_DEFINITIONS["launcher"]) if launcher else None,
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


@on_sim_device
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
    *("sight_key", "sights", "smoke_center", "smoke_until", "stage", "suppression", "under_water", "view"),
    *("fire_area", "fire_center", "fire_kind", "fire_start", "blind_peak", "blind_from", "blind_ticks"),
    *("eye_offset", "eye_z", *deafness.KEYS),
)
GUN_READS: Final = (
    *("gun_estimate", "gun_hand", "gun_kind", "gun_kit", "gun_list_estimate", "gun_list_kit", "gun_mags"),
    *("gun_reload", "gun_shots", "health_age", "killer", "kills", "team_kills"),
)
GRENADE_READS: Final = (
    *("blast_tick", "charge_area", "charge_at", "charge_state", "command_agent", "command_kind", "command_state"),
    *("command_target", "command_tick", "command_victims", "drop_area", "drop_at", "drop_tick", "land_air"),
    *("land_point", "land_release", "launch_armed", "launch_origin", "launch_point", "local"),
)
TEAM_READS: Final = (
    *("heard_distance", "heard_time", "heard_yaw"),
    *("seen_fire_kind", "seen_fire_position", "seen_fire_time"),
)


def _peek_or(state: Mapping[str, Any], name: str, default: Any = None) -> Any:
    """Entry `name` of `state` for reading only; `default` when it has none."""
    return peek(state, name) if name in state else default


class Level1Env:
    """A batch of level-1 rounds on one region: build one, then `step` it with goals."""

    def __init__(  # noqa: PLR0912, PLR0915
        self,
        sim_map: SimMap,
        config: Level1Config,
        seed: int,
        *,
        first_round: int = 0,
        explosive_tables: ExplosiveTables | None = None,
        level0: Level0Plug | None = None,
        commands: Callable[[IntentArrays], TeamOrders] | None = None,
        episode: Level1Episode | None = None,
        play_seed: int | None = None,
        record_blast_damage: bool = False,
        hull_field: HullField | None = None,
        rays: int = 0,
        region: Region | None = None,
        outer: OuterRounds | None = None,
    ) -> None:
        """`level0` plays the learners, and opponents that take goals, through the motor (see the module); without it
        `commands` (by default `scripted_commands`) turns their intents into the batch's orders. `play_seed` replaces
        the seed of what happens during the rounds (the round keys of the level-1 and level-0 skills, the enemy-event
        draws), while `seed` still decides the starts. Two envs with the same `seed` and `episode` and different
        `play_seed` begin from the same starts. `record_blast_damage` makes the explosives hook keep the damage of
        each blast, for the exam's blast tally (`mapgen.sim.level1blast`). `rays` is the size of the ray ring a level
        0 reads, cast on `hull_field` (without one the ring reads open space). Sight is level 0's
        (`mapgen.sim.sight`): the coarse table of `region`, and the eye line in `hull_field`. Both default to those
        `sim_map` carries."""
        features = config.stage.features
        if not sim_map.areas:
            raise Level1EnvError(f"map {sim_map.map_name!r} has no areas")
        hull_field = sim_map.hull_field if hull_field is None else hull_field
        region = sim_map.region if region is None else region
        if level0 is not None:
            _check_plugged_level0(config, hull_field)
        self.config, self.seed = config, seed
        self._outer = outer
        self.sim_map = (
            features.play_map(sim_map if config.jumping else without_jumps(sim_map)) if outer is None else outer.sim_map
        )
        self.learners, opponents = config.team_sizes()
        ids = [a.id for a in self.sim_map.areas]
        # A round of level 1's own about a cache.
        cache_round = features.objectives == "cache" and outer is None
        # Whether the map's stages hold real spawn zones. Else a stage with respawns makes every area one.
        zones_kept = cache_round or config.supply or outer is not None
        starts = {LEARNER_TEAM: ids, OPPONENT_TEAM: ids}
        if cache_round:
            # Each side starts in its spawn zone, where it also gets its new kits.
            zones = (self.sim_map.stages[0].attacker_spawn, self.sim_map.stages[0].defender_spawn)
            starts |= {zone.team: list(zone.nav_areas) for zone in zones if zone is not None}
        agents = [AgentSpec(LEARNER_TEAM, tuple((i,) for i in starts[LEARNER_TEAM])) for _ in range(self.learners)] + [
            AgentSpec(OPPONENT_TEAM, tuple((i,) for i in starts[OPPONENT_TEAM])) for _ in range(opponents)
        ]
        # The teams a level-1 policy commands.
        commanded = (LEARNER_TEAM, OPPONENT_TEAM) if config.opponents == "goals" else (LEARNER_TEAM,)
        weapons = attacker_weapons(len(agents))
        # Both sides carry the security kits' guns, so they wear the security vest. A drawn kit has the vest it bought.
        vests = [SECURITY_VEST] * len(weapons)
        if outer is not None:
            agents, commanded = list(outer.agents), outer.commanded
            weapons, vests = list(outer.weapons), list(outer.vests)
            self.learners = sum(a.team == LEARNER_TEAM for a in agents)
        self.explosives = replace(features.explosives, flash=features.flash)
        throws = any(self.explosives.enabled())
        if throws and explosive_tables is None:
            raise Level1EnvError("a stage with explosives on needs the explosive tables of the map")
        if config.live_grenades and not (throws and explosive_tables is not None):
            raise Level1EnvError("live grenades need a stage with explosives on")
        if config.voice_lines and not config.live_grenades:
            raise Level1EnvError("voice lines need live grenades, whose heard rows carry them")
        self._grenade_static: dict[str, Any] | None = None
        self._voice: VoiceLog | None = None
        self._area_tables: tuple[Any, Any, Any] | None = None
        self._policy_hook = self._policies(len(agents), None if level0 is not None else commands or scripted_commands)
        # An exam passes the episode it wants; training lets the seed draw one.
        self.episode = episode or sample_episode(config, seed, len(agents))
        # Every bot moves through the motor: a commanded team under the level 0 when one is plugged in, every other
        # bot under the scripted level 0 along the walk its policy chose.
        self._weapons = weapons
        # The kits of every life, dealt by the seed alone, so two exams of one seed play the same ones. A level above
        # deals its own.
        self.kits: KitTable | None = None if outer is None else outer.kits
        if config.drawn_kits and outer is None:
            # The server's bots keep their kits, also when they attack a cache.
            attackers = self.sim_map.attacking_team
            needs = cache_needs(self.sim_map, features.explosives.enabled()) if attackers != config.stock_team else ()
            self.kits = kit_table.plan(
                Pool.live(),
                seed,
                config.rounds,
                [int(a.team == OPPONENT_TEAM) for a in agents],
                budget=config.kit_budget,
                stock_sides=[i for i, team in enumerate((LEARNER_TEAM, OPPONENT_TEAM)) if team == config.stock_team],
                needs={int(attackers == OPPONENT_TEAM): needs} if needs else {},
            )
        if self.kits is not None:
            self._kit_armour = kit_table.armour_classes(self.kits)
        seconds = [secondary_of(w) for w in weapons] if config.secondary_gun and self.kits is None else None
        _check_secondary_damage(seconds)
        # Opponents that take goals are a level-1 policy too, so they play over the same level 0.
        self._level0_hook: Level0Hook | None = None
        motor_knobs = self.episode.knobs[: len(agents)]
        if outer is not None and outer.motor_knobs is not None:
            motor_knobs = outer.motor_knobs
        if level0 is not None:
            self._level0_hook = learned_hook(
                level0,
                self._policy_hook,
                commanded,
                gun_catalogue=gun_names(weapons, self.kits, seconds or ()),
                latency=config.order_latency,
                knobs=motor_knobs,
                rays=rays,
                field=hull_field,
                slides=features.slide,
                jumps=config.jumping,
                pickups=config.contract,
                launcher=features.explosives.launcher,
                sights=config.sights,
            )
            self._motor_hook = self._level0_hook
        else:
            self._motor_hook = Level0Hook(
                self._policy_hook,
                LEARNER_TEAM,
                None,
                (),
                scripted_teams=(LEARNER_TEAM, OPPONENT_TEAM),
                # Under a level above, the bots' intents reach their motor as late as in its scripted rounds, and so do
                # the pickup orders.
                latency=0 if outer is None else latency_steps(config.order_latency, TICK),
                knobs=motor_knobs,
                field=hull_field,
                pickups=outer is not None and features.drops,
                sights=config.sights,
                jumps=config.jumping,
            )
        hooks: list[Any] = [self._motor_hook]
        if self.kits is not None:
            # The explosives and the engagement read the kit of the life that begins in this tick, so it comes before
            # them. Level 0's hook stays the first one.
            hooks.append(JaxKits(self.kits))
        self._explosives: JaxExplosives | None = None
        # Only a round with a weapon cache or with a supply place has it.
        self._resupply: JaxResupply | None = None
        self._flame_memory: dict[int, tuple[Any, Any]] = {}
        if throws and explosive_tables is not None:
            kit = dict(config.kit)
            fire_commands: list[ExplosiveCommand] = []
            scripted = SCRIPTED_FIRE if config.scripted_fire else ()
            # A fixed kit holds a launcher only when the config gives it one.
            if self.explosives.launcher and config.scripted_launcher and (self.kits is not None or "launcher" in kit):
                scripted = (*scripted, *SCRIPTED_LAUNCH)
            if self.explosives.fire:
                for _, name in scripted:
                    kit.setdefault(name, 1)
                opponents = range(self.learners, len(agents))
                fire_commands = [
                    ExplosiveCommand(r, ticks(seconds), thrower, name, NEAREST_ENEMY)
                    for seconds, name in scripted
                    for r, thrower in enumerate(
                        [self.learners] * config.rounds
                        if self.kits is None
                        else kit_table.holders(self.kits, name, opponents)
                    )
                ]
            self._explosives = JaxExplosives(
                explosive_tables,
                [
                    dict(CACHE_KIT) | kit if cache_round and a.team == self.sim_map.attacking_team else kit
                    for a in agents
                ],
                fire_commands,
                features=self.explosives,
                policy_throws=True,
                charge_hold=config.charge_hold,
                record_victims=True,
                record_damage=record_blast_damage,
                view_turns=config.position_noise is not None,
                launcher_spread=INTERIM_LAUNCHER_SPREAD if self.explosives.launcher else None,
                # A level above gives every launcher the default aim error, as over its scripted levels.
                aim_spread=[k.aim_spread for k in self.episode.knobs[: len(agents)]]
                if outer is None
                else AIM_ERROR_DEG,
                game_settings=self.episode.settings,
                # The respawn stage makes every area a spawn zone, only to say where the bots may appear.
                spawn_areas=zones_kept or not features.respawns,
                uncooked=None if outer is None else outer.server_bots,
                bots_flee=outer is not None and any(outer.server_bots or ()),
            )
            hooks.append(self._explosives)
        if zones_kept:
            self._resupply = JaxResupply(self.episode.settings, who=None if outer is None else outer.resupplied)
            hooks.append(self._resupply)
        plays_guns, drawn = config.combat, self.kits is not None
        guns = kit_guns(weapons, vests=vests) if plays_guns and not drawn else None
        # The stage tables turn drops on for the respawn stage; only the contract plays them.
        drops = features.drops and config.contract
        if drops and not plays_guns:
            raise Level1EnvError("a stage with drops on needs combat: a dropped item is a gun of the catalogue")
        # The weapon and the played stats of each row of the gun catalogue.
        self._gun_weapons = [*weapons, *(w for w in seconds or () if w is not None)]
        self._gun_stats: np.ndarray[Any, Any] | None = None
        if self.kits is not None:
            self._gun_weapons = [gun.weapon for gun in self.kits.names]
            self._gun_stats = kit_table.gun_stats(self.kits)
        elif config.sees_guns:
            assert guns is not None
            others = [g for g in secondary_guns(weapons) if g is not None] if config.secondary_gun else []
            self._gun_stats = level1guns.vectors(self._gun_weapons, [*guns, *others])
        self._gun_order = level1guns.row_order(seed, config.rounds, len(agents))
        # A x `habits.HABITS`: how each agent perceives, remembers and tells. The server's own bots play with 1.
        stock = [a.team == config.stock_team for a in agents]
        if outer is not None and outer.server_bots is not None:
            stock = [s or b for s, b in zip(stock, outer.server_bots, strict=True)]
        self._habits = habits.matrix(self.episode.knobs, len(agents), stock)
        self._glances = EnemyGlances(
            config.rounds,
            len(agents),
            self._gun_weapons,
            seed,
            armour=np.minimum(config.armour_misread * self._habit("misread"), 1.0)[None, :, None],
            weapon=np.minimum(config.weapon_misread * self._habit("misread"), 1.0)[None, :, None],
        )
        # R x A: the armour class (an index into `ARMOUR_CLASSES`) each agent wears in each episode.
        self.armour_class: np.ndarray[Any, Any] | None = (
            np.random.default_rng(np.random.SeedSequence([seed, 6])).integers(
                0, len(ARMOUR_CLASSES), (config.rounds, len(agents))
            )
            if config.armour_classes
            else None
        )
        self._gun_classes = np.asarray([_class_index(w) for w in self._gun_weapons], np.int64)
        if outer is not None:
            bare = np.full((config.rounds, len(agents)), ARMOUR_CLASSES.index("none"))
            self.armour_class = (
                outer.armour_class if outer.armour_class is not None or not config.armour_classes else bare
            )
        reactions = [k.reaction_time for k in self.episode.knobs[: self.learners]]
        reactions += [k.reaction_time for k in self.episode.knobs[self.learners : len(agents)]]
        self._engagement = JaxEngagement(
            ["rifle"] * len(agents),
            reactions=reactions,
            guns=guns,
            held_weapons=weapons,
            secondaries=secondary_guns(weapons, vests) if seconds is not None else None,
            health_noise=config.health_noise,
            bullet_weapons=weapons if guns is not None else None,
            secondary_weapons=seconds,
            team_kill_credit=config.combat,
            aim_punch=None if outer is None else outer.server_bots,
            count_rounds=level0 is not None,
            drops=drops,
            # The respawn stage makes every area a spawn zone, only to say where the bots may appear.
            spawn_drops=features.respawns and not zones_kept,
            armour_rounds=None if self.armour_class is None or drawn else np.asarray(ARMOUR_FACTORS)[self.armour_class],
            kit_table=self.kits,
            game_settings=self.episode.settings,
            # The respawn stage makes every area a spawn zone, only to say where the bots may appear.
            spawn_areas=zones_kept or not features.respawns,
            suppression=config.combat,
            # These rounds start at a spawn, which the game's freeze follows; the others start in the middle of a life.
            waited=self.episode.settings.preround_time if outer is not None or cache_round else 0.0,
        )
        hooks.append(self._engagement)
        self._areas = area_features(self.sim_map) if config.area_rows > 0 else None
        self.explosive_tables = explosive_tables
        self._throw_tables = explosive_tables if throws and config.heads else None
        self._area_order = [int(a.id) for a in self.sim_map.areas]
        self._area_row = {a: k for k, a in enumerate(self._area_order)}
        # With the contract on: each team's held orders, R x L (None: no order yet).
        self._held: dict[int, list[list[HeldOrder | None]]] = {}
        # With the contract on: each team's utility orders (none: no entry), R x L each: kinds (an `explosive_use.KINDS`
        # index, -1 for no order), areas Y, the ticks they arrived, the ticks the bots' items went off in Y in time (-1:
        # not yet) and why they failed (`UTILITY_NOT_FAILED`, `UTILITY_NO_KIT`, `UTILITY_LATE`).
        self._utility: dict[int, tuple[np.ndarray[Any, Any], ...]] = {}
        # Each team's orders as they were given: (game second, held orders), oldest first. A teammate's plan shows
        # in the ally rows `SHARE_DELAY` after the order was given.
        self._order_log: dict[int, list[tuple[float, list[list[HeldOrder | None]]]]] = {}
        # With the contract on: each team's memory of the dropped items its bots saw, fed each tick when the drops
        # switch plays drops (`_feed_items`).
        self._known_items: dict[int, KnownItems] = {}
        # With the contract on: each team's pickup orders, as the item handles (R x L lists, None for none), whether
        # each bot holds one (R x L) and the point level 0 goes to (R x L x 3).
        self._pickups: dict[int, tuple[list[list[tuple[int, int] | None]], Any, Any]] = {}
        self._pickup_kinds: dict[int, Any] = {}
        self._feeds_items = drops
        # The pickup orders given at a spot where the bot's pickup just ended `not found` (information for the exam).
        self.repeated_pickups = RepeatedPickups()
        # With it, each team's R x L x A count of the rounds each bot saw each agent fire since it saw it reload.
        self._seen_fired: dict[int, np.ndarray[Any, Any]] = {}
        self._memory = JaxSightMemory(publish_view=config.position_noise is not None)
        hooks.append(self._memory)
        plays_lives = config.respawn_lives and features.respawns
        if outer is not None:
            self.rules: JaxCheckpointRules | None = outer.rules
            hooks += [outer.rules, *outer.hooks]
        elif features.respawns or cache_round:
            if not zones_kept:
                self.sim_map = self._with_spawn_zones(self.sim_map)
            rule_settings = features.game_settings(self.episode.settings)
            if plays_lives:
                rule_settings = replace(rule_settings, respawn_mode="lives")
            waves = self.episode.waves if features.training_waves else None
            self.rules = JaxCheckpointRules(self.sim_map, rule_settings, waves=waves)
            hooks.append(self.rules)
        else:
            self.rules = None
        self._shows_hints = config.respawn_lives and config.team_counts
        self._hints = EnemyHints(config.rounds, self.learners) if self._shows_hints and plays_lives else None
        objective = self.sim_map.stages[0].objective if self.sim_map.stages else None
        self._cache = objective if objective is not None and objective.kind == "cache" else None
        # Only explosives damage it. The hook reads the loss of the tick, so it comes after the explosives. The rules of
        # a level above keep the health themselves and go on to the next stage when a cache is destroyed.
        self._cache_health = CacheHealth() if self._cache is not None and throws and outer is None else None
        if self._cache_health is not None:
            hooks.append(self._cache_health)
        if cache_round:
            # The attackers start in a real spawn zone, where nobody can hurt them at first, as at level 2.
            hooks.append(JaxSpawnProtection(self.episode.settings))
        self.batch = JaxBatch(
            self.sim_map,
            agents,
            seed=seed,
            rounds=config.rounds,
            first_round=first_round,
            time_limit=config.episode_seconds if outer is None else outer.time_limit,
            hooks=tuple(hooks),
            ends_on_arrival=False,
            start_separation=MIN_START_SEPARATION if outer is None else 0.0,
            pair_sight=outer is not None,
            # Maps of other sizes in the same buckets share the compiled ticks and can be stepped together.
            bucket=next_power_of_two,
            sight_table=None if region is None else region_table(region, [a.id for a in self.sim_map.areas]),
            hull_field=hull_field,
            # With a hull field the eye line decides alone, never a table.
            coarse_sight=hull_field is None,
            low_light=config.low_light,
            low_light_strength=self.episode.low_light,
        )
        self.batch.state[habits.STATE] = np.broadcast_to(self._habits, (config.rounds, *self._habits.shape)).copy()
        if "blast_hit_tick" not in self.batch.state:
            # A stage without explosives has the hit marks of gunfire all the same.
            shape = peek(self.batch.state, "alive").shape
            self.batch.state["blast_from"] = np.full((*shape, 3), np.nan, np.float32)
            self.batch.state["blast_hit_tick"] = np.full(shape, -1, np.int32)
        if config.supply:
            self._start_low(np.random.default_rng(np.random.SeedSequence([seed, 11])))
        if play_seed is not None:
            self.batch.rekey(round_keys(play_seed, first_round, config.rounds))
            self.seed = play_seed
        if self._feeds_items:
            # Who sees whom, teammates too, for the shots each bot saw (`_feed_items`).
            self.batch.state["pair_sight"] = np.zeros((*peek(self.batch.state, "alive").shape, len(agents)), bool)
        self.clock = drawn_clocks(self.seed, first_round, config.rounds, config.episode_seconds)
        self._ticks = max(1, round(DECISION_STEP / TICK))
        # Teammate sight per round, compiled once: built fresh each step it costs about as much as the step itself.
        self.mate_sight = jax.jit(jax.vmap(self.batch.teammate_sight, in_axes=(0, None)))
        # A watcher that follows the grenades tick by tick (`mapgen.sim.level1blast`); None leaves the steps alone.
        self.blast_watch: Any = None
        self._players = np.flatnonzero(self.batch.team == LEARNER_TEAM)
        # Each team that a level-1 policy commands: its own level-0 state, and the orders it plays (the last the host
        # set, none before the first).
        teams = (LEARNER_TEAM, OPPONENT_TEAM) if config.opponents == "goals" else (LEARNER_TEAM,)
        sizes = {team: len(self._team_players(team)) for team in teams}
        self._tracks = {team: OwnTrack(config.rounds, size) for team, size in sizes.items()}
        self._orders = {
            team: HeadOrders(
                *(np.broadcast_to(np.asarray(x)[None], (config.rounds, *np.shape(x))) for x in no_orders(size))
            )
            for team, size in sizes.items()
        }
        # With live grenades: the sounds every agent heard, and which agent heard the landing of each grenade command
        # (R x A x C; a command's next landing replaces its entry).
        self._sounds: grenades.SoundLog | None = None
        self._landing_heard: np.ndarray[Any, Any] | None = None
        # R x D: what was broken when the sounds were last read (`_breaking_sounds`).
        self._broken: np.ndarray[Any, Any] | None = None
        if config.live_grenades:
            count, agents = peek(self.batch.state, "alive").shape
            self._sounds = grenades.SoundLog(
                count,
                agents,
                jax.random.fold_in(jax.random.PRNGKey(self.seed), 5),
                place_error=self._habit("place_error"),
                memory=self._habit("fire_memory"),
            )
            commands = self._grenade_hook()[1]["command_kind"].shape[1]
            self._landing_heard = np.zeros((count, agents, commands), bool)
        if config.voice_lines:
            self._voice = VoiceLog(*peek(self.batch.state, "alive").shape)
        self._history: list[_Snapshot] = []
        # D x R x P, a ring over the ticks a callout can still take: slot `t % D` holds `t` for a player whose sighting
        # reaches its team at tick `t`. Any other value in a slot is an old one.
        skills = config.team_skills
        slowest = float(np.max(self._habit("callout_delay")))
        longest = round(slowest * (skills.callout_delay + skills.callout_jitter) / TICK)
        shape = peek(self.batch.state, "alive").shape
        self._callouts = np.full((longest + 1, *shape), -1, np.int64)
        # The same ring, for what a callout tells: the tick of the look it tells of (D x R x P). For each of the last D
        # ticks, it also holds which agents each agent saw (D x R x P x P) and where all agents stood.
        self._called_look = np.full_like(self._callouts, NEVER)
        self._looks = np.zeros((*self._callouts.shape, shape[1]), np.bool_)
        self._places = np.zeros((*self._callouts.shape, 3), np.float32)
        # D x R x P x 3: how far the places of each callout are off.
        self._called_error = np.zeros((*self._callouts.shape, 3), np.float32)
        # R x P x P and R x P x P x 3: the newest look at each agent that each agent's callouts have told its team.
        self._told_tick = np.full((*shape, shape[1]), NEVER, np.int32)
        self._told_position = np.zeros((*shape, shape[1], 3), np.float32)
        # The marks of the order menu, the same for each player that got one of each agent. When each player marks an
        # enemy of its sighting (-1: not), and when each player last marked and each enemy last was marked (R x P).
        self._marked_tick = np.full((*shape, shape[1]), NEVER, np.int32)
        self._marked_position = np.zeros((*shape, shape[1], 3), np.float32)
        self._mark_due = np.full(shape, -1, np.int64)
        self._last_mark = np.full(shape, -(10**6), np.int64)
        self._last_marked = np.full(shape, -(10**6), np.int64)
        # R x P: how often each player has died since the env began, also when a respawn followed.
        self.death_counts = np.zeros(peek(self.batch.state, "alive").shape, np.int32)
        # R x P: who killed each player that died in the last step, -1 for none (set by `step`).
        self.killers = np.full(self.death_counts.shape, -1, np.int32)
        # With the contract on: each team's `kit` report events and the respawns they were last sent against.
        self._kit_reports: dict[int, KitReports] = {}
        self._kit_respawns = peek(self.batch.state, "respawns").copy()
        if config.contract:
            for side, team in enumerate((LEARNER_TEAM, OPPONENT_TEAM)):
                size = len(self._team_players(team))
                self._kit_reports[team] = KitReports(seed, side, config.rounds, size, readers=(ALLIES,))
        # The hit each player's mark is of (its tick, -1 for none) and the mark's direction in the map frame.
        self._mark_tick = np.full(self.death_counts.shape, -1, np.int32)
        self._mark_direction = np.zeros((*self.death_counts.shape, 2), np.float32)
        # Where each player believes its teammates are, and the last round of callouts that arrived.
        self._mates = MatePlaces(
            config.rounds,
            self.batch.team,
            self.seed,
            skills,
            config.position_noise,
            place_error=self._habit("place_error"),
            map_period=self._habit("map_period"),
            map_look=self._habit("map_look"),
        )
        self._last_call = -1
        self._record()
        # The events each team's players notice of the other team's.
        self._events = {
            team: EnemyEvents(
                config.rounds,
                np.flatnonzero(self.batch.team == team),
                np.flatnonzero(self.batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)),
                self.seed,
                stream=team,
                notice=self._habit("notice")[self.batch.team == team],
            )
            for team in (LEARNER_TEAM, OPPONENT_TEAM)
        }
        # A tick is one program and one transfer: it plays every hook and gives all that the host reads after it.
        self.batch.one_program = True
        self.batch.read_each_tick(*self.tick_reads(), mates=True, most=1)

    def _start_low(self, rng: np.random.Generator) -> None:
        """Some bots of a supply round start with the rounds in their guns only: no spare magazine and no explosive."""
        low = rng.random(peek(self.batch.state, "alive").shape) < LOW_AMMO_SHARE
        guns = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        for name in ("gun_mags", "gun_list_mags"):
            if name in guns:
                held = np.array(guns[name])
                held[low] = 0
                guns[name] = held
        if self._explosives is not None:
            own = self.batch.hook_state[self.batch.hooks.index(self._explosives)]
            for state, name in ((own, "count"), (self.batch.state, "explosive_count")):
                held = np.array(state[name])
                held[low] = 0
                state[name] = held

    @staticmethod
    def _with_spawn_zones(sim: SimMap) -> SimMap:
        """The map with one stage, no objective, whose spawn zones are every area the bots may spawn in."""
        areas = tuple(sorted(a.id for a in sim.areas))
        stage = SimStage(
            0,
            None,
            SimZone("spawn", LEARNER_TEAM, (), areas),
            SimZone("spawn", OPPONENT_TEAM, (), areas),
        )
        return replace(sim, attacking_team=LEARNER_TEAM, stages=(stage,))

    def _policies(self, agents: int, level0: Callable[[IntentArrays], TeamOrders] | None) -> JaxPolicies:
        sim = self.sim_map
        ordered = sorted(sim.areas, key=lambda a: a.id)
        # Padded to the batch's area bucket with ids past every real one (the sorted lookup never lands on them), so
        # envs on regions of other sizes in the same bucket bind tables of one shape.
        size = next_power_of_two(len(ordered))
        lookup = np.full(size, np.iinfo(np.int32).max, np.int32)
        lookup[: len(ordered)] = [a.id for a in ordered]
        where = np.zeros((size, 3), np.float32)
        where[: len(ordered)] = [a.center for a in ordered]
        ids, centers = jnp.asarray(lookup), jnp.asarray(where)
        shoot = self.config.opponents == "shooting"

        def learner_init(players: int) -> LearnerState:
            action = no_action(players, self.config.urgency, self.config.heads)
            order = idle_skill_intents(players) if level0 is None else None
            if order is not None and self.config.heads:
                # The heads' orders carry a weapon switch, a bipod order, a prone order, the asks for a charge, a fire
                # mode, a hold and a sights order (`_with_orders`): the held intents do from the start.
                off = jnp.zeros(players, jnp.bool_)
                hold = jnp.full(players, PEEK_HOLD, jnp.float32)
                mode = jnp.full(players, FIRE_WEAPON, jnp.int32)
                flags = dict.fromkeys(("bipod", "prone", "sights", *_CHARGE_ASKS), off)
                keep = jnp.full(players, -1, jnp.int32)
                order = order._replace(switch_to=keep, primitive_hold=hold, fire_mode=mode, **flags)
            return LearnerState(GoalState(*action), skill_state(players, agents, ROUTE_WIDTH), order)

        def opponent_init(players: int) -> SkillState:
            return skill_state(players, agents, 1)

        params = jax_skill_params(SkillParams())
        teams = {
            LEARNER_TEAM: JaxTeam(functools.partial(_learner_policy(level0), (ids, centers)), learner_init, params),
            OPPONENT_TEAM: JaxTeam(_OPPONENT_POLICIES[shoot], opponent_init, params),
        }
        if self.config.opponents == "goals":
            # The opponents are given goals like the learners, by `set_opponent_action`.
            teams[OPPONENT_TEAM] = JaxTeam(
                functools.partial(_learner_policy(level0), (ids, centers)),
                learner_init,
                params,
            )
        outer = self._outer
        if outer is not None:
            policy = functools.partial(_learner_policy(level0), (ids, centers))
            teams = {t: JaxTeam(policy, learner_init, params) for t in outer.commanded} | dict(outer.others)
        return JaxPolicies(
            sim,
            teams,
            [int(a.id) for a in ordered],
            fire_perception=True,
            recent_fire=outer is not None and outer.recent_fire,
            position_noise=self.config.position_noise,
            footsteps=self.config.footsteps or (outer is not None and outer.recent_fire),
        )

    @property
    def policies(self) -> JaxPolicies:
        """The policies of both teams, whose goals `set_action` gives."""
        return self._policy_hook

    @property
    def time(self) -> float:
        return float(self.batch.time)

    @property
    def done(self) -> bool:
        return bool(self.batch.finished)

    def observation(self, team: int = LEARNER_TEAM) -> Observation:
        """What the learner sees now (with `team` the opponents' team, what the opponents see)."""
        seen = observe(self.knowledge(team))
        slots = self.config.player_slots
        if not slots:
            return seen
        return seen._replace(player_slots=jnp.zeros((*seen.alive.shape, slots), jnp.bool_))

    def _area_offset(self, rows: dict[str, Any], position: np.ndarray[Any, Any]) -> Any:
        """R x L x 3: the bot's position minus the centre of its own area, 0 where it has none."""
        offset = np.zeros(position.shape, np.float32)
        cache = self._areas
        if cache is not None and rows["area_ids"].shape[-1] > 0:
            where = {int(a): k for k, a in enumerate(cache.ids)}
            own = np.asarray(rows["area_ids"])[..., 0]
            real = np.asarray(rows["area_mask"])[..., 0]
            for r, i in zip(*np.nonzero(real & np.isin(own, list(where))), strict=True):
                offset[r, i] = position[r, i] - cache.centers[where[int(own[r, i])]]
        return to_device(offset)

    def _skill_reading(self, team: int, order: Any) -> dict[str, Any]:
        """The skills' last intent of each player of `team` and the enemy slot it aims at."""
        own = self.batch.hook_state[0]
        tree = self._policy_hook._tree[team]
        state = jax.tree_util.tree_unflatten(tree, [peek(own, f"state.{team}.{k}") for k in range(tree.num_leaves)])
        # The next area is level 0's lookahead, not a choice of level 1's heads: the label leaves it out.
        last = jax.tree_util.tree_map(jnp.asarray, state.skills.last._replace(move_next=None))
        opponents = self.batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
        agents = np.flatnonzero(opponents)[np.asarray(order)]  # R x L x E
        aim = np.asarray(last.aim_at)
        hit = agents == aim[..., None]
        slot = np.where(hit.any(axis=-1) & (aim >= 0), hit.argmax(axis=-1), -1).astype(np.int32)
        return {"skill_intent": last, "skill_aim_slot": to_device(slot)}

    def _own_level0(self, team: int, players: np.ndarray[Any, Any], position: np.ndarray[Any, Any]) -> OwnLevel0:
        """The own level-0 state of `team`'s bots now: from the plugged level 0 and its motor, else the timers of
        `OwnTrack`; and the reload under way."""
        left = np.zeros(position.shape[:2], np.float32)
        by_round = np.zeros(position.shape[:2], bool)
        if self.config.combat:
            gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            busy = peek(gun, "gun_kind")[:, players] != 0
            left = np.where(busy, np.maximum(peek(gun, "gun_reload")[:, players], 0.0), 0.0).astype(np.float32)
            tables = self._engagement._guns
            assert tables is not None
            by_round = np.asarray(tables.by_round)[peek(gun, "gun_kit")[:, players]]
        in_play = ~peek(self.batch.state, "round_over")[:, None] & np.ones(position.shape[:2], bool)
        if self._level0_hook is not None:
            return read_level0(
                self._level0_hook.learners_now(self.batch.hook_state[0], team),
                crouched=peek(self.batch.state, "crouched")[:, players],
                prone=peek(self.batch.state, "prone")[:, players],
                # The next tick marks these lives as new (`JaxBatch._mark_new_lives`).
                fresh=(peek(self.batch.state, "respawns") != peek(self.batch.state, "lives"))[:, players],
                now=self.time,
                reload_left=left,
                in_play=in_play,
            )
        return self._tracks[team].read(self.time, position, left, in_play, by_round)

    def knowledge(self, team: int = LEARNER_TEAM) -> Knowledge:
        """What the players of `team` know now: the one place that reads the world for their observation."""
        batch, state = self.batch, self.batch.state
        players = self._players if team == LEARNER_TEAM else np.flatnonzero(batch.team == OPPONENT_TEAM)
        own = batch.hook_state[0]
        rounds = self.config.rounds
        opponents = batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
        ammo = np.zeros((rounds, len(players)), np.float32)
        magazines = np.zeros((rounds, len(players)), np.float32)
        if self.config.combat:
            gun = batch.hook_state[batch.hooks.index(self._engagement)]
            ammo = peek(gun, "gun_estimate")[:, players].astype(np.float32)
            magazines = self.spare_loads(team)
        alive = peek(state, "alive")[:, players]
        position = peek(state, "positions")[:, players]
        count = len(players)
        ally = np.broadcast_to(~np.eye(count, dtype=bool), (rounds, count, count))
        remembered = self._remembered(players, opponents)
        rows = self._area_rows(players, alive, remembered)
        heads = {}
        if self.config.heads:
            heads = {
                "explosives_held": to_device(self._held_input(team)),
                "magazine_capacity": to_device(self.magazine_capacity(team)),
                "area_offset": self._area_offset(rows, position),
            }
            if self.config.contract:
                heads.update(self.gun_choices(team))
            if self.explosives.c4:
                heads.update(self.charge_choices(team, np.asarray(rows["area_ids"])))
            if self.explosives.fire:
                heads["molotov_reach"] = self._reaches(team, np.asarray(rows["area_ids"]), FIRE)
                heads["incendiary_reach"] = self._reaches(team, np.asarray(rows["area_ids"]), INCENDIARY)
            if self.explosives.frag:
                heads["bundle_reach"] = self._reaches(team, np.asarray(rows["area_ids"]), BUNDLE)
        mapped: dict[str, Any] = {}
        if self.config.heads:
            # The fire mask reads the round in play, so it is there with the heads on.
            in_play = ~peek(batch.state, "round_over")[:, None] & np.ones(position.shape[:2], bool)
            mapped = {"round_in_play": to_device(in_play)}
        if self.config.level0_state and team in self._tracks:
            level0 = self._own_level0(team, players, position)
            heads.update({n: getattr(level0, n) for n in LEVEL0_OWN_FIELDS})
            mapped = {"round_in_play": level0.round_in_play, "in_weapon_lower_zone": level0.in_weapon_lower_zone}
        reserved = {n: to_device(v) for n, v in reserved_columns(rounds, count).items()} if self.config.contract else {}
        if self.config.contract:
            reserved.update(self._ally_report_reading(team, alive))
            reserved.update(self._ally_plan_reading(team, players, position, alive))
        fire = self._fire_reading(team, players, alive, position) if self.config.fire_rows else {}
        items = self._item_reading(team, position) if self.config.contract else {}
        item_sight = {"item_in_sight": items.pop("item_in_sight")} if items else {}
        own_flames = {"own_flames": fire.pop("own_flames")} if fire else {}
        if own_flames:
            under = peek(self.batch.state, "under_water")[:, players]
            own_flames["own_air_used"] = to_device(drowning.air_used(np, under).astype(np.float32))
        return Knowledge(
            own=OwnState(
                alive=to_device(alive),
                area=to_device(batch.area_ids[:, players].astype(np.int32)),
                position=to_device(position),
                goal_kind=to_device(peek(own, f"state.{team}.0")),
                goal_area=to_device(peek(own, f"state.{team}.1")),
                ammo=to_device(ammo),
                magazines=to_device(magazines),
                knobs=to_device(self.episode.knob_matrix(len(self.batch.team))[players]),
                **self._health_reading(players, alive),
                **heads,
                **self._own_guns(players),
                **self._own_armour(players),
                own_protected=jnp.asarray(
                    _peek_or(batch.state, "protected", np.zeros_like(peek(batch.state, "alive")))[:, players]
                ),
                own_suppression=(
                    jnp.asarray(peek(batch.state, "suppression")[:, players]) if "suppression" in batch.state else None
                ),
                **own_flames,
                **(self._own_deaf(players) if self.config.live_grenades else {}),
                **{n: reserved[n] for n in OWN_RESERVED if n in reserved} | self._resupply_reading(players),
                **(self._order_reading(team, players, position) if self.config.contract else {}),
            ),
            perception=Perception(
                enemy_in_sight=remembered["enemy_in_sight"],
                ally_in_sight=to_device(self._mates.in_sight[np.ix_(np.arange(rounds), players, players)]),
                **self._heard_fire(team),
                **self._seen_fire(team, position),
                **self._hit_reading(players, alive),
                **(self._grenade_reading(players) if self.config.live_grenades else {}),
                **(self._heard_steps(team, players) if self.config.footsteps else {}),
                **fire,
                **item_sight,
            ),
            memory=Memory(
                enemy_position=remembered["enemy_position"],
                enemy_seen_ago=remembered["enemy_seen_ago"],
                enemy_known=remembered["enemy_known"],
                enemy_uncertainty=remembered.get("enemy_uncertainty"),
                area_features=rows["area_features"],
                **self._event_reading(team, remembered["order"]),
                **self._enemy_gun(remembered),
                **self._enemy_armour(remembered),
                **items,
            ),
            team=TeamChannels(
                objective_status=jnp.zeros(rounds, jnp.int32),
                capture_progress=jnp.zeros(rounds, jnp.float32),
                ally_alive=to_device(np.broadcast_to(alive[:, None, :], ally.shape) & ally),
                **self._team_reading(team, players, alive, position, ally),
                **(self._count_reading(team, alive, opponents) if self.config.team_counts else {}),
                **(self._grenade_callouts(players, ally) if self.config.live_grenades else {}),
                **{n: reserved[n] for n in TEAM_RESERVED if n in reserved},
                **({"cache_stands": jnp.asarray(self.cache_stands())} if self.config.heads else {}),
            ),
            map=MapKnowledge(
                time=jnp.full(rounds, self.time, jnp.float32),
                time_left=jnp.asarray(np.maximum(self.clock - self.time, 0.0), jnp.float32),
                settings=to_device(self.episode.settings_vector()),
                ally_mask=to_device(ally),
                area_mask=rows["area_mask"],
                **mapped,
                **(self._cache_reading(players, position) if self.config.heads else {}),
            ),
            area_ids=rows["area_ids"],
            team_truth=self._team_truth(players, opponents) if self.config.team_critic else None,
            round_left=jnp.full(rounds, max(self.config.episode_seconds - self.time, 0.0), jnp.float32),
            **(self._skill_reading(team, remembered["order"]) if self.config.heads else {}),
        )

    def _stage_cache(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The weapon cache of the stage each round plays: its middle (R x 3) and its nav area (R, -1 without a
        cache)."""
        rounds = self.config.rounds
        if self._outer is None:
            found, stage = [self._cache], np.zeros(rounds, np.int64)
        else:
            objectives = [stage.objective for stage in self.sim_map.stages]
            # After the last stage there is none.
            found = [o if o is not None and o.kind == "cache" else None for o in objectives] + [None]
            stage = np.clip(peek(self.batch.state, "stage"), 0, len(objectives))
        middles = np.asarray([(0.0, 0.0, 0.0) if c is None else c.position for c in found], np.float32)
        middles[:, 2] += CACHE_MIDDLE
        areas = np.asarray([-1 if c is None else c.nav_areas[0] for c in found], np.int32)
        return middles[stage], areas[stage]

    def cache_stands(self) -> np.ndarray[Any, Any]:
        """R: the stage has a weapon cache and it is not destroyed."""
        stands = self._stage_cache()[1] >= 0
        if self._cache_health is None:
            return stands
        left = np.asarray(self.batch.hook_state[self.batch.hooks.index(self._cache_health)]["left"])
        return stands & (left > 0.0)

    def _cache_reading(self, players: np.ndarray[Any, Any], position: np.ndarray[Any, Any]) -> dict[str, Any]:
        """Where the cache is for each of `players`, and whether a throw from its area reaches it. The HUD marks the
        objective for every player from the start of the stage."""
        middle, area = self._stage_cache()
        has = area[:, None] >= 0
        bot_areas = self.batch.area_ids[:, players]
        # What a throw reaches depends on the round too: a window may be gone (`_throw_reach`).
        rounds = np.arange(len(area))[:, None]
        asked = np.stack(np.broadcast_arrays(rounds, bot_areas, area[:, None]), axis=-1)
        reaches = np.zeros(bot_areas.shape, bool)
        if has.any():
            each, which = np.unique(asked.reshape(-1, 3), axis=0, return_inverse=True)
            found = [target >= 0 and int(target) in self._throw_reach(int(at), int(r)) for r, at, target in each]
            reaches = np.asarray(found)[which].reshape(bot_areas.shape)
        return {
            "cache_position": to_device(np.where(has[..., None], middle[:, None] - position, 0.0).astype(np.float32)),
            "cache_area": jnp.asarray(area, jnp.int32),
            "cache_reach": to_device(reaches),
        }

    def _team_truth(self, players: np.ndarray[Any, Any], opponents: np.ndarray[Any, Any]) -> TeamTruth:
        """The true alive, health and position of `players` followed by the `opponents`."""
        state = self.batch.state
        order = np.concatenate([players, np.flatnonzero(opponents)])
        alive = peek(state, "alive")[:, order]
        health = np.where(alive, np.clip(peek(state, "health")[:, order], 0.0, 100.0), 0.0)
        return TeamTruth(
            to_device(alive),
            to_device(health.astype(np.float32)),
            to_device(peek(state, "positions")[:, order].astype(np.float32)),
        )

    def _send_kit_reports(self) -> None:
        """Queue the `kit` report events of this tick: each spawn, each resupply and each pickup that changed a kit.
        Only a round with a weapon cache has a resupply; elsewhere a kit changes by a spawn or a throw."""
        state = self.batch.state
        respawns = peek(state, "respawns")
        spawned = respawns > self._kit_respawns
        self._kit_respawns = respawns.copy()
        resupplied = np.asarray(_peek_or(state, "resupplied", np.zeros_like(spawned)), bool)
        counts = np.zeros((self.config.rounds, len(self._weapons), len(EXPLOSIVE_KINDS)), np.int32)
        if "explosive_count" in state:
            counts = peek(state, "explosive_count").astype(np.int32)
        worn = self.worn_armour()
        armour = np.full(len(self._weapons), ARMOUR_CLASSES.index("none")) if worn is None else worn
        guns = np.asarray([_class_index(w) for w in self._weapons], np.int64)
        if self.kits is not None:
            # The first gun of the list: a switch of guns changes no kit.
            first = level1guns.first_gun(self._gun_state())
            guns = np.where(first < 0, -1, self._gun_classes[np.maximum(first, 0)])
        for team, reports in self._kit_reports.items():
            p = self._team_players(team)
            goggles = peek(state, "night_vision_gear")[:, p]
            stats = kit_stats(counts[:, p], guns[..., p], armour[..., p], goggles)
            reports.send(self.time, stats, spawned[:, p], resupplied[:, p], self.config.report_drop)

    def _told_orders(self, team: int) -> list[list[HeldOrder | None]] | None:
        """The orders `team`'s bots hold as their teammates know them: the newest order given at least `SHARE_DELAY`
        ago; None before the first such order."""
        told = [held for given, held in self._order_log.get(team, ()) if given + SHARE_DELAY <= self.time + 1e-6]
        return told[-1] if told else None

    def _ally_goals(self, team: int, players: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """R x L: the goal area of each bot's order as its teammates know it, -1 for none."""
        goals = np.full((self.config.rounds, len(players)), -1, np.int64)
        told = self._told_orders(team)
        if told is not None:
            for r, row in enumerate(told):
                for i, held in enumerate(row):
                    if held is not None and held.order.kind is not None:
                        goals[r, i] = held.order.area
        return goals

    def _ally_plan_reading(
        self, team: int, players: np.ndarray[Any, Any], position: np.ndarray[Any, Any], alive: np.ndarray[Any, Any]
    ) -> dict[str, Any]:
        """The ally velocity and next waypoint columns of `team`'s players (R x L x L rows). The velocity comes with
        the teammate's last known place (`mapgen.sim.level1mates`): 0 before the first, and off the tactical map, which
        shows no motion. The waypoint is the next area centre of the teammate's route ahead of its last called-out
        place, relative to the reading bot, once the order has reached the team; the goal area when the route has run
        out."""
        rounds, count = alive.shape
        velocity = self._mates.velocity[np.ix_(np.arange(rounds), players, players)]
        waypoint = np.zeros((rounds, count, count, 3), np.float32)
        now = int(self.batch.tick)
        call = int(np.floor((now * TICK - CHANNELS.position_delay) / CHANNELS.position_period + 1e-9))
        sample = self._snapshot_at(round(call * CHANNELS.position_period / TICK)) if call >= 0 else None
        if sample is None:
            return {"ally_velocity": to_device(velocity), "ally_next_waypoint": to_device(waypoint)}
        told = self._told_orders(team)
        if told is not None:
            graph, centers = self._nav_graph, self._area_centers
            ids = list(centers)
            grid = np.asarray([centers[a] for a in ids])
            for r in range(rounds):
                for j in range(count):
                    held = told[r][j]
                    if held is None or held.order.kind is None:
                        continue
                    where = np.asarray(sample.positions[r, players[j]], np.float64)
                    nearest = ids[int(np.argmin(((grid - where) ** 2).sum(axis=1)))]
                    ahead = next_waypoints(held, where, nearest, centers, lambda a, b: shortest_path(graph, a, b))
                    point = centers[ahead[0]]
                    for i in range(count):
                        if i != j:
                            waypoint[r, i, j] = point - position[r, i]
        return {"ally_velocity": to_device(velocity), "ally_next_waypoint": to_device(waypoint)}

    def _ally_report_reading(self, team: int, alive: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The ally known flag and report age of `team`'s players (R x L x L rows): whether a teammate's `kit`
        report reached the team `SHARE_DELAY` after it was sent, and its age. The kit itself is not an input of
        level 1. A bot's own row stays unknown."""
        reports = self._kit_reports[team]
        rounds, count = alive.shape
        reports.deliver(ALLIES, self.time, SHARE_DELAY)
        mates = np.broadcast_to(~np.eye(count, dtype=bool), (rounds, count, count))
        known = np.broadcast_to(reports.known(ALLIES)[:, None, :], mates.shape) & mates
        age = np.broadcast_to(reports.report_age(ALLIES, self.time)[:, None, :], mates.shape)
        return {
            "ally_known": to_device(known.astype(np.float32)),
            "ally_report_age": to_device((age * known).astype(np.float32)),
        }

    def _record(self, sees_mate: np.ndarray[Any, Any] | None = None) -> None:
        """Keep what the world looked like now, so a team channel can report it later. Old snapshots are dropped
        once no channel can ask for them. `sees_mate` (R x P x P) is the teammate sight of this tick; None (before the
        first step) sees nobody."""
        state, tick = self.batch.state, int(self.batch.tick)
        self._note_marks()
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        team = np.asarray(self.batch.team)
        sees = self._sighted(peek(memory, "last_tick"), team, tick)
        enemy_now = (peek(memory, "last_tick") == tick) & (team[:, None] != team[None, :])[None]
        self._glances.watch(tick, enemy_now, peek(state, "positions"), self._guns_in_hand())
        # A sighting keeps the draws of the tick it began on for as long as it lasts.
        call = _call_draws(self.seed, tick, sees.shape)
        goes_on = np.zeros(sees.shape, bool)
        if self._history:
            last = self._history[-1]
            goes_on = last.sees & last.alive
            call = np.where(goes_on, last.call, call)
        slot = tick % len(self._callouts)
        self._looks[slot] = peek(memory, "last_tick") == tick
        self._places[slot] = peek(state, "positions")
        self._call_out(tick, sees & peek(state, "alive"), call)
        if self.config.team_skills.mark_chance > 0.0:
            self._mark_enemies(tick, enemy_now, call, goes_on)
        self._watch_mates(tick, sees, sees_mate)
        self._hear_callouts(tick)
        grenade = None
        if self.config.live_grenades:
            world, in_sight = self._grenade_sight()
            grenade = in_sight.any(axis=-1)
            charges = self.charges_seen()
            if charges is not None:
                grenade = grenade | charges.any(axis=-1)
            if self._voice is not None:
                self._speak(tick, world)
            self._hear(tick, world)
        if self._kit_reports:
            self._send_kit_reports()
        self._history.append(
            _Snapshot(
                tick,
                peek(state, "alive").copy(),
                peek(state, "positions").copy(),
                sees,
                grenade,
                self.death_counts.copy(),
                peek(state, "respawns").copy(),
                call,
            )
        )
        if self._hints is not None:
            self._take_hints(tick)
        reach = max(
            CHANNELS.position_period + CHANNELS.position_delay,
            CHANNELS.sighting_delay * float(np.max(self._habit("callout_delay"))),
            CHANNELS.kill_feed_delay,
        )
        keep = tick - round((reach + 1.0) / TICK)
        self._history = [h for h in self._history if h.tick >= keep or h is self._history[-1]]

    def _sighted(self, last_seen: np.ndarray[Any, Any], team: np.ndarray[Any, Any], tick: int) -> np.ndarray[Any, Any]:
        """R x P: whether each player sees an enemy now, from the tick each player last saw each other player."""
        seen = last_seen == tick  # R x P x P: player i sees player j now
        return np.asarray((seen & (team[:, None] != team[None, :])[None]).any(axis=-1))

    def _feed_deaths(self, tick: int) -> np.ndarray[Any, Any]:
        """R: the enemy deaths the kill feed shows at `tick`: those up to `kill_feed_delay` before."""
        told = self._snapshot_at(tick - round(CHANNELS.kill_feed_delay / TICK)) or self._history[0]
        opponents = np.flatnonzero(np.asarray(self.batch.team) != LEARNER_TEAM)
        return np.asarray(told.deaths[:, opponents].sum(axis=-1))

    def _take_hints(self, tick: int) -> None:
        """Give the hint holder the live values the plugin reads at this tick."""
        assert self._hints is not None
        assert self.rules is not None
        live = self.rules.respawn_state(self.batch)
        self._hints.update(
            tick,
            receives=peek(self.batch.state, "alive")[:, self._players],
            alive=live["defenders_alive"],
            pool=live["defenders_pool"],
            countdown=live["defenders_countdown"] * 1.0,
            running=live["defenders_countdown_running"],
            feed_deaths=self._feed_deaths(tick),
        )

    def _snapshot_at(self, tick: int) -> _Snapshot | None:
        """The newest snapshot taken at or before `tick`; None before the first."""
        older = [h for h in self._history if h.tick <= tick]
        return older[-1] if older else None

    def _team_reading(
        self,
        team: int,
        players: np.ndarray[Any, Any],
        alive: np.ndarray[Any, Any],
        position: np.ndarray[Any, Any],
        ally: np.ndarray[Any, Any],
    ) -> dict[str, Any]:
        """The teammate channels of `team`'s players: the places each one knows (`mapgen.sim.level1mates`) and the
        sightings called out, never the live state."""
        now = int(self.batch.tick)
        sees_enemy = np.broadcast_to(self._called_sightings(players, now)[:, None, :], ally.shape) & ally
        rows = np.ix_(np.arange(alive.shape[0]), players, players)
        mates = self._mates
        known = mates.tick[rows] >= 0
        relative = np.where(known[..., None], mates.place[rows] - position[:, :, None, :], 0.0)
        return {
            "ally_position": to_device(relative.astype(np.float32)),
            "ally_place_known": to_device(known),
            "ally_place_ago": to_device(np.where(known, (now - mates.tick[rows]) * TICK, 0.0).astype(np.float32)),
            "ally_place_error": to_device(mates.error[rows]),
            "ally_sees_enemy": to_device(sees_enemy),
        }

    def _watch_mates(self, tick: int, sees_enemy: np.ndarray[Any, Any], sees_mate: np.ndarray[Any, Any] | None) -> None:
        """Take what this tick shows and tells each player of its teammates' places."""
        state = self.batch.state
        positions, alive = peek(state, "positions"), peek(state, "alive")
        now = _Snapshot(tick, alive, positions, sees_enemy, respawns=peek(state, "respawns"))
        self._mates.update(
            tick,
            alive=alive,
            positions=positions,
            velocity=self._velocity(now),
            sees_mate=sees_mate,
            sees_enemy=sees_enemy,
            callout=self._arriving_callout(tick),
        )

    def _velocity(self, now: _Snapshot) -> np.ndarray[Any, Any]:
        """R x P x 3: each player's motion from the snapshot before `now` to `now`, units per second; 0 with none
        before, and for a player that died or came back between the two: it did not run that distance."""
        before = next((h for h in reversed(self._history) if h.tick < now.tick), None)
        if before is None:
            return np.zeros(now.positions.shape, np.float32)
        same_life = now.alive & before.alive & (now.respawns == before.respawns)
        moved = (now.positions - before.positions) / ((now.tick - before.tick) * TICK)
        return np.asarray(moved * same_life[..., None], np.float32)

    def _arriving_callout(self, tick: int) -> Callout | None:
        """The places the players called out `CHANNELS.position_delay` ago, once, when they reach the team."""
        call = int(np.floor((tick * TICK - CHANNELS.position_delay) / CHANNELS.position_period + 1e-9))
        sample = self._snapshot_at(round(call * CHANNELS.position_period / TICK)) if call > self._last_call else None
        if sample is None:
            return None
        self._last_call = call
        count = sample.alive.shape[1]
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 3, call]))
        noise = self.config.team_skills.mark_noise * rng.standard_normal((sample.alive.shape[0], count, count, 3))
        noise = noise * self._habit("place_error")[:, None]
        return Callout(sample.tick, sample.alive, sample.positions[:, None, :, :] + noise, self._velocity(sample))

    def _call_out(self, tick: int, sees: np.ndarray[Any, Any], call: np.ndarray[Any, Any]) -> None:
        """Note when each sighting of this tick (R x P) reaches the team. A sighting, from when an enemy comes into
        sight until none is in sight, is told with the chance `callout_chance`, and each of its moments arrives
        `callout_delay` plus or minus `callout_jitter` later. `call` (6 x R x P) holds the sighting's
        draws (`_call_draws`). All places that one sighting tells are off by the same error."""
        skills = self.config.team_skills
        rounds, players = np.nonzero(
            sees & (call[0] < np.minimum(skills.callout_chance * self._habit("callouts"), 1.0))
        )
        delays = skills.callout_delay + skills.callout_jitter * (2.0 * call[1, rounds, players] - 1.0)
        delays = delays * self._habit("callout_delay")[players]
        due = tick + np.rint(delays / TICK).astype(np.int64)
        self._callouts[due % len(self._callouts), rounds, players] = due
        self._called_look[due % len(self._callouts), rounds, players] = tick
        self._called_error[due % len(self._callouts), rounds, players] = (
            skills.mark_noise * self._habit("place_error")[players]
        )[:, None] * call[2:5, rounds, players].T

    def _mark_enemies(self, tick: int, sees: np.ndarray[Any, Any], call: Any, goes_on: np.ndarray[Any, Any]) -> None:
        """The marks of the order menu at this tick. Once in a sighting, with the chance `mark_chance`, a player marks
        the nearest enemy it sees (`sees`, R x P x P), as long after the sighting began as a callout takes. The living
        teammates within `MARK_RANGE` get the exact place at once. A sighting that ended before gives no mark."""
        skills, state = self.config.team_skills, self.batch.state
        alive, places = peek(state, "alive"), peek(state, "positions")
        looks = sees.any(axis=-1) & alive
        delay = (skills.callout_delay + skills.callout_jitter * (2.0 * call[1] - 1.0)) * self._habit("callout_delay")
        delay = np.rint(delay / TICK)
        begins = looks & ~goes_on & (call[5] < np.minimum(skills.mark_chance * self._habit("callouts"), 1.0))
        self._mark_due = np.where(begins, tick + delay.astype(np.int64), np.where(looks, self._mark_due, -1))
        rounds, players = np.nonzero(self._mark_due == tick)
        self._mark_due[rounds, players] = -1
        team = np.asarray(self.batch.team)
        for r, p in zip(rounds, players, strict=True):
            away = np.linalg.norm(places[r] - places[r, p], axis=-1)
            enemy = int(np.argmin(np.where(sees[r, p], away, np.inf)))
            waits = tick - self._last_mark[r, p] < round(MARK_WAIT / TICK)
            if waits or tick - self._last_marked[r, enemy] < round(MARK_AGAIN / TICK):
                continue
            self._last_mark[r, p] = self._last_marked[r, enemy] = tick
            told = alive[r] & (team == team[p]) & (away <= MARK_RANGE)
            told[p] = False
            self._marked_tick[r, told, enemy] = tick
            self._marked_position[r, told, enemy] = places[r, enemy]

    def _hear_callouts(self, tick: int) -> None:
        """Give each team what the callouts that arrive at `tick` tell: who the caller saw at its look, and about
        where."""
        rounds, players = np.nonzero(self._callouts[tick % len(self._callouts)] == tick)
        look = self._called_look[tick % len(self._callouts), rounds, players]
        slot = look % len(self._callouts)
        newer = self._looks[slot, rounds, players] & (look[:, None] > self._told_tick[rounds, players])
        self._told_tick[rounds, players] = np.where(newer, look[:, None], self._told_tick[rounds, players])
        places = self._places[slot, rounds] + self._called_error[tick % len(self._callouts), rounds, players][:, None]
        self._told_position[rounds, players] = np.where(newer[..., None], places, self._told_position[rounds, players])

    def _called_sightings(self, players: np.ndarray[Any, Any], now: int) -> np.ndarray[Any, Any]:
        """R x L: whether a sighting that each teammate called out reaches the others now."""
        return np.asarray(self._callouts[now % len(self._callouts)][:, players] == now)

    def _throws_hook(self) -> bool:
        """Whether the stage has the explosives hook, whose sight table, smoke and flash the item sight test uses."""
        return any(isinstance(hook, JaxExplosives) for hook in self.batch.hooks)

    def _grenade_hook(self) -> tuple[JaxExplosives, Any]:
        for hook, own in zip(self.batch.hooks, self.batch.hook_state, strict=True):
            if isinstance(hook, JaxExplosives):
                return hook, own
        raise Level1EnvError("live grenades need a stage with explosives on")

    def _grenade_world(self) -> dict[str, Any]:
        """The thrown grenades of every round (C commands), as numpy arrays: where each lies, whether it is live
        (landed, not yet gone off), whether it has landed at all, when, whether it leaves the hand in this tick, its
        kind and its thrower. A grenade in the hand (a cooked one) is neither: nobody sees or hears it."""
        _, own = self._grenade_hook()
        tick = int(self.batch.tick)
        kind, state = peek(own, "command_kind"), peek(own, "command_state")
        agent = peek(own, "command_agent")
        # A grenade lands where and when its flight ends (the landing table).
        landed_tick = peek(own, "land_release") + np.round(peek(own, "land_air") / TICK).astype(np.int64)
        local = peek(own, "local") if "local" in own else np.zeros(kind.shape, bool)
        # A grenade armed in a live hand is in the hand. One whose holder died while it was armed lies where the
        # holder fell, from the tick the hook dropped it; a holder killed by the blast itself never dropped it.
        drop_tick = peek(own, "drop_tick") if "drop_tick" in own else np.full(kind.shape, -1)
        dropped = local & (drop_tick >= 0)
        landed_tick = np.where(dropped, drop_tick, landed_tick)
        thrown = (kind != EXPLOSIVE_KINDS.index("launcher")) & (~local | dropped)
        landed = thrown & ((state == PENDING) | (state == GONE_OFF)) & (landed_tick <= tick)
        target, where = peek(own, "command_target"), peek(own, "land_point")
        if "drop_at" in own:
            target = np.where(dropped, peek(own, "drop_area"), target)
            where = np.where(dropped[..., None], peek(own, "drop_at"), where)
        return {
            "where": where,
            "target": target,
            "landed": landed,
            "live": landed & (state == PENDING),
            "landed_tick": landed_tick,
            "released": thrown
            & ~local
            & ((state == PENDING) | (state == GONE_OFF))
            & (peek(own, "land_release") == tick),
            "kind": kind,
            "thrower": agent,
        }

    def _grenade_tables(self, hook: JaxExplosives) -> dict[str, Any]:
        """The fixed tables of the explosives hook, copied from the device once."""
        if self._grenade_static is None:
            self._grenade_static = {
                "sight": np.asarray(hook._sight),
                "fuse": np.asarray(hook._fuse),
            }
        return self._grenade_static

    def _round_events(self) -> grenades.RoundEvents | None:
        """The launcher round of every command: in flight, fired and stopped (None when launchers are off)."""
        hook, own = self._grenade_hook()
        if not hook.features.launcher:
            return None
        assert hook.round is not None
        return grenades.round_events(
            is_round=peek(own, "command_kind") == EXPLOSIVE_KINDS.index("launcher"),
            state=peek(own, "command_state"),
            fired_tick=peek(own, "command_tick"),
            impact_tick=peek(own, "blast_tick"),
            origin=np.asarray(peek(own, "launch_origin"), np.float64),
            stop=np.asarray(peek(own, "launch_point"), np.float64),
            armed=peek(own, "launch_armed"),
            tick=int(self.batch.tick),
            pending=PENDING,
            gone_off=GONE_OFF,
            impact_seen_seconds=hook.round.impact_seen_seconds,
            dud_seen_seconds=hook.round.dud_seen_seconds,
        )

    def _round_world(self) -> dict[str, Any] | None:
        """What can be seen of the launcher rounds of every round, in the keys `_grenade_reading` takes from
        `_grenade_world` (None when launchers are off): two blocks of C columns, the round in flight and its impact
        (`grenadeperception.round_events`)."""
        ev = self._round_events()
        if ev is None:
            return None
        hook, own = self._grenade_hook()
        kind = peek(own, "command_kind")
        stop_area = peek(own, "command_target")
        # A round in flight is in the area under its place now; past the nav mesh (or at a wall) it is in its stop area.
        flight = hook._flight
        rects, heights = np.asarray(flight[0]), np.asarray(flight[1])
        grid = (np.asarray(flight[4][0]), np.asarray(flight[4][1]), np.asarray(flight[4][2]))
        flight_area = np.empty(kind.shape, stop_area.dtype)
        for r in range(kind.shape[0]):
            under, covered, _ = area_under(np, ev.flight_where[r], rects, heights, grid)
            flight_area[r] = np.where(covered, under, stop_area[r])
        return {
            "where": np.concatenate([ev.flight_where, ev.impact_where], axis=1),
            "target": np.concatenate([flight_area, stop_area], axis=1),
            "live": np.concatenate([ev.flight_live, ev.impact_live], axis=1),
            "landed_tick": np.concatenate([ev.fired_tick, ev.impact_tick], axis=1),
            "kind": np.concatenate([kind, kind], axis=1),
        }

    def _charge_world(self) -> dict[str, Any] | None:
        """The lying charges (C4, IED) of every round, one column per player, in the keys `_grenade_reading` takes
        from `_grenade_world` (None when they are off). A player who sees one cannot tell since when it lies, so its
        landing tick is always now."""
        hook, own = self._grenade_hook()
        if not hook.features.c4:
            return None
        lies = peek(own, "charge_state") != NO_CHARGE
        return {
            "where": peek(own, "charge_at"),
            "target": peek(own, "charge_area"),
            "live": lies,
            "landed_tick": np.full(lies.shape, int(self.batch.tick)),
            "kind": np.full(lies.shape, C4, np.int32),
        }

    def charges_seen(self) -> np.ndarray[Any, Any] | None:
        """R x A x A: which agent sees the charge of which player now (None when charges are off)."""
        world = self._charge_world()
        return None if world is None else np.asarray(self._seen_in(world, CHARGE_LOOK_STREAM))

    def _grenade_sight(self) -> tuple[Any, Any]:
        """The world of `_grenade_world` and R x A x C: which agent sees which live grenade now."""
        world = self._grenade_world()
        return world, self._seen_in(world, GRENADE_LOOK_STREAM)

    def _seen_in(self, world: dict[str, Any], stream: int) -> Any:
        """R x A x C: which agent sees which live object of `world` now: by the exact line from its eye when the batch
        has the sight grid, else by the areas. `stream` gives its look draws."""
        hook, _ = self._grenade_hook()
        state = self.batch.state
        area = peek(state, "area_index")
        sight = self._grenade_tables(hook)["sight"]
        area_sees = sight[area[:, :, None], world["target"][:, None, :]] | (
            area[:, :, None] == world["target"][:, None, :]
        )
        live = np.asarray(world["live"])[:, None, :] & peek(state, "alive")[:, :, None]
        clear = self.batch.eyes_to_floor(world["where"], live)
        area_sees = area_sees if clear is None else clear
        yaw = np.degrees(np.asarray(peek(self.batch.hook_state[0], "perceived.view_yaw"), np.float64))
        seen = grenades.visible(
            world["where"],
            world["live"],
            peek(state, "positions"),
            peek(state, "alive"),
            yaw=yaw,
            area_sees=area_sees,
        )
        # A round in flight and its impact make their own light.
        area = None if stream == LAUNCHER_LOOK_STREAM else world["target"]
        return seen & self._clear_of_smoke_and_flash(world["where"], stream, area)

    def _clear_of_smoke_and_flash(self, where: Any, stream: int, area: Any = None) -> Any:
        """R x A x C: the observer's eye can see the grenade through the smoke clouds up and its flash blindness, by
        the rules our bots see each other by (`mapgen.sim.sight`): a chance that falls with the depth of the line in a
        cloud, against a draw of `stream` that holds for a time. In the dark the chance is lower, as it is for a player
        in `area` (R x C, `Darkness`); None for what makes its own light.
        For a fire or a dropped item (by its `stream`), a cloud that holds the point itself (its centre is within the
        smoke radius of the point) does not hide it: a fire is seen under the cloud that lands on it, because the
        visible smoke rises off the ground. A cloud between the eye and the fire hides it with the chance
        `1 - smoked_fire_seen_chance(range)`."""
        state, tick = self.batch.state, int(self.batch.tick)
        clear = np.ones((*peek(state, "alive").shape, where.shape[1]), bool)
        radius, keys = self.batch.smoke_radius, jnp.asarray(peek(state, "sight_key"))
        chance: Any = None if area is None else self._chance_in_the_dark(where, area)
        if radius is not None and "smoke_center" in state:
            in_dark = 1.0 if chance is None else chance
            eyes, life = self.batch.eyes(), self.batch.smoke_life_ticks
            centers, until = peek(state, "smoke_center"), peek(state, "smoke_until")
            dust = _peek_or(state, "dust", np.zeros(until.shape, np.int32))
            if stream in {FIRE_LOOK_STREAM, ITEM_LOOK_STREAM}:
                radii = smoke_radii(np, until, peak=radius, tick=tick, life=life, dust=dust)
                chance = self._fire_chance_past_smoke(eyes, where, centers, np.where(until > tick, radii, -1.0))
            else:
                noise = self.config.position_noise
                cover = (noise.concealment if noise is not None else None) or DEFAULT_COVER
                chance = jax.vmap(
                    lambda e, w, c, u, d: cover_chance(e, w, tick, Smoke(c, u, radius, life, d), cover=cover)
                )(*(jnp.asarray(x, jnp.float32) for x in (eyes, where, centers)), jnp.asarray(until), jnp.asarray(dust))
            chance = in_dark * chance
        if chance is not None:
            shape = clear.shape[1:]
            draws = jax.vmap(lambda key: held_draws(key, stream, shape, tick))(keys)
            clear &= np.asarray(draws < chance)
        if "blind_peak" in state:
            flash = Flash(*(jnp.asarray(peek(state, k)) for k in ("blind_peak", "blind_from", "blind_ticks")))
            clear &= np.asarray(jax.vmap(lambda f, key: flash_passes(f, tick, key))(flash, keys))[..., None]
        return clear

    def _chance_in_the_dark(self, where: Any, area: Any) -> np.ndarray[Any, Any] | None:
        """R x A x C: the chance that each agent makes out a thing that lies at `where` (R x C x 3) in `area` (R x C),
        as for a player who stands there (`Darkness`): the agent's own flashlight and night vision help. None where
        darkness is not played."""
        dark, state = self.batch.low_light, self.batch.state
        if dark is None:
            return None
        light = np.array([a.light for a in self.batch.sim_map.areas], np.float32)
        level = light[np.asarray(area)][:, None, :]
        lit = peek(state, "siderail_on") & (peek(state, "siderail_kind") == weaponlights.FLASHLIGHT)
        if lit.any():
            yaw = np.degrees(peek(self.batch.hook_state[0], "perceived.view_yaw"))
            pitch = np.zeros_like(yaw)
            if "view" in state:
                view = peek(state, "view")
                looks = np.isfinite(view).all(axis=-1)
                yaw, pitch = np.where(looks, view[..., 0], yaw), np.where(looks, view[..., 1], pitch)
            beam = weaponlights.own_beam_light(self.batch.eyes(), yaw, pitch, lit=lit, points=jnp.asarray(where))
            level = level + dark.full_light * np.asarray(beam)
        goggles = peek(state, "night_vision_order") & peek(state, "night_vision_gear")
        share = weaponlights.dark_share(level, dark.full_light, False, goggles, np)
        strength = peek(state, "low_light_strength")[:, None, None]
        chance = np.minimum(dark.miss_dark * self._habit("poor_light"), 1.0)[None, :, None]
        return np.asarray(1.0 - strength * chance * share)

    def _fire_chance_past_smoke(self, eyes: Any, where: Any, centers: Any, radii: Any) -> np.ndarray[Any, Any]:
        """R x A x C: the chance that each eye sees each fire (`where`, R x C x 3) past the clouds (`centers`
        R x K x 3, `radii` R x K, below 0 for one that is not up). A cloud holding a fire does not count for it; any
        other cloud on the sight line leaves the chance `smoked_fire_seen_chance(range)`."""
        up = (radii >= 0.0)[:, None, :] & ~(
            ((centers[:, None] - where[:, :, None]) ** 2).sum(-1) <= radii[:, None, :] ** 2
        )
        start = eyes[:, :, None, None, :]  # R x A x 1 x 1 x 3
        line = where[:, None, :, None, :] - start  # R x A x C x 1 x 3
        length = np.maximum((line**2).sum(-1), 1e-6)
        along = np.clip(((centers[:, None, None] - start) * line).sum(-1) / length, 0.0, 1.0)  # R x A x C x K
        nearest = start + along[..., None] * line
        near = ((nearest - centers[:, None, None]) ** 2).sum(-1) <= radii[:, None, None, :] ** 2
        through = (near & up[:, None]).any(-1)  # R x A x C
        return np.asarray(np.where(through, smoked_fire_seen_chance(np.sqrt(length[..., 0])), 1.0))

    def _grenade_reading(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The `Observation.grenade_*` fields of `players`: grenades in sight now, and the sounds the log has."""
        assert self._sounds is not None
        world, seen = self._grenade_sight()
        # A launcher round adds its columns, in flight and where it stopped, and so does a lying charge.
        for more, stream in ((self._round_world(), LAUNCHER_LOOK_STREAM), (self._charge_world(), CHARGE_LOOK_STREAM)):
            if more is not None:
                world = {k: np.concatenate([world[k], more[k]], axis=1) for k in more}
                seen = np.concatenate([seen, self._seen_in(more, stream)], axis=-1)
        tick = int(self.batch.tick)
        state = self.batch.state
        positions = peek(state, "positions")[:, players]
        ago = np.maximum(tick - world["landed_tick"], 0) * TICK
        rows = grenades.seen_rows(seen[:, players], world["where"], positions, ago, world["kind"])
        heard = self._sounds.rows(players, tick=tick, alive=peek(state, "alive"))
        return {
            "grenade_known": to_device(rows.known),
            "grenade_position": to_device(rows.position),
            "grenade_landed_ago": to_device(rows.landed_ago),
            "grenade_kind": to_device(rows.kind),
            "grenade_heard_ago": to_device(heard.ago),
            "grenade_heard_bearing": to_device(heard.bearing),
            "grenade_heard_distance": to_device(heard.distance),
            "grenade_heard_known": to_device(heard.known),
        }

    def _own_deaf(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """R x L: how deaf each of `players` is now, 0 to 1."""
        hears = deafness.hearing(np, self.batch.state, int(self.batch.tick))
        return {"own_deaf": jnp.asarray(1.0 - hears[:, players])}

    def _grenades_called(self) -> np.ndarray[Any, Any]:
        """R x A: the "grenade!" of each agent that reaches its team now, each as late as its caller is."""
        called = np.zeros(np.asarray(self.batch.state["alive"]).shape, bool)
        delays = np.rint(CHANNELS.sighting_delay * self._habit("callout_delay") / TICK).astype(np.int64)
        for delay in np.unique(delays):
            told = self._snapshot_at(int(self.batch.tick) - int(delay)) or self._history[0]
            assert told.sees_grenade is not None
            called |= told.sees_grenade & told.alive & (delays == delay)
        return called

    def grenade_callout_heard(self) -> np.ndarray[Any, Any]:
        """R x A: a living teammate called "grenade!" as the snapshot `CHANNELS.sighting_delay` ago shows it, and the
        agent is alive. The call says nothing of which grenade."""
        called = self._grenades_called()
        team = np.asarray(self.batch.team)
        mates = (team[:, None] == team[None, :]) & ~np.eye(team.size, dtype=bool)
        heard = (called[:, None, :] & mates[None]).any(axis=-1)
        return np.asarray(heard & peek(self.batch.state, "alive"))

    def _grenade_callouts(self, players: np.ndarray[Any, Any], ally: np.ndarray[Any, Any]) -> dict[str, Any]:
        """R x L x L: which teammates called "grenade!", as the snapshot `CHANNELS.sighting_delay` ago shows it."""
        called = self._grenades_called()[:, players]
        return {"ally_saw_grenade": to_device(np.broadcast_to(called[:, None, :], ally.shape) & ally)}

    def _count_reading(self, team: int, alive: np.ndarray[Any, Any], opponents: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The alive counts of the two teams: the own team live (the scoreboard), the enemy team as the kill feed
        showed it `kill_feed_delay` ago. With the lives switch the learners' enemy reading is the plugin's hint
        instead. The plugin shows its hints only to the Security humans, so the other seat keeps the kill-feed count
        and gets the hint fields of a hint that never came (`NEVER_AGO`, 0, 0)."""
        told = self._snapshot_at(int(self.batch.tick) - round(CHANNELS.kill_feed_delay / TICK)) or self._history[0]
        shape = alive.shape
        own = np.broadcast_to(alive.sum(axis=-1, keepdims=True), shape)
        enemy = np.broadcast_to(told.alive[:, opponents].sum(axis=-1, keepdims=True), shape)
        reading = {"own_alive_count": own, "enemy_alive_count": enemy}
        if self._shows_hints:
            tick = int(self.batch.tick)
            if team == LEARNER_TEAM and self._hints is not None:
                reading = {"own_alive_count": own, **self._hints.reading(tick, self._feed_deaths(tick))}
            else:
                reading.update(EnemyHints.silent(shape))
        return {k: to_device(np.asarray(v).astype(np.float32)) for k, v in reading.items()}

    def _event_reading(self, team: int, order: Any) -> dict[str, Any]:
        """The events `team`'s players noticed of each enemy slot, in the slot order of the sightings."""
        ago, known, count = self._events[team].reading(int(self.batch.tick))
        slots = order[..., None]
        return {
            "enemy_event_ago": to_device(np.take_along_axis(ago, slots, axis=2)),
            "enemy_event_known": to_device(np.take_along_axis(known, slots, axis=2)),
            "enemy_shot_count": to_device(np.take_along_axis(count, order, axis=2).astype(np.float32)),
        }

    def _fire_reading(
        self, team: int, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any], position: np.ndarray[Any, Any]
    ) -> dict[str, Any]:
        """The burning fires `players` see (`_sees_points`) or are told of by a teammate who
        has seen them for `SHARE_DELAY`, and the fires they hear (within the hearing range of the burning), the
        `FIRE_SLOTS` nearest of each. The age is the time since this player first saw or was told of the fire:
        never the time since it started, which would give the time it has left. What is heard gets a bearing and
        distance error that grows toward the edge of the hearing range, drawn once for each fire and listener."""
        hook, state = self._explosives, self.batch.state
        rounds, count = alive.shape
        if hook is None or not hook.fire_values:
            none = jnp.zeros((rounds, count, FIRE_SLOTS), jnp.float32)
            return {
                "flame_seen_position": jnp.zeros((rounds, count, FIRE_SLOTS, 3), jnp.float32),
                "flame_seen_ago": none,
                "flame_seen_known": none.astype(jnp.bool_),
                "flame_heard_bearing": none,
                "flame_heard_distance": none,
                "flame_heard_known": none.astype(jnp.bool_),
                "own_flames": jnp.zeros((rounds, count), jnp.float32),
            }
        values, tick = hook.fire_values, int(self.batch.tick)
        start, fire_area = (peek(state, k).reshape(rounds, -1) for k in ("fire_start", "fire_area"))
        centre = peek(state, "fire_center").reshape(rounds, -1, 3)
        # The fire kinds (`FIRE_KINDS`) have their own lifetime and sound level: pick each fire's by its kind.
        kind = peek(state, "fire_kind").reshape(rounds, -1)
        lifetime = np.asarray([ticks(values[k].lifetime) for k in FIRE_KINDS])[kind - FIRE]
        burning = (start >= 0) & (tick - start < lifetime)  # R x F
        looking = alive[:, :, None] & burning[:, None, :] & self._sees_fires(players, centre, fire_area, start, kind)
        first, told = self._fire_memory(team, looking, start, burning, tick)
        gap = (centre[:, None, :, :] - position[:, :, None, :]).astype(np.float32)  # R x L x F x 3
        distance = np.linalg.norm(gap, axis=-1)
        reaches = np.asarray([float(hearing_range(values[k].sound_db)) for k in FIRE_KINDS])
        reach_each = reaches[kind - FIRE]  # R x F
        hearing = deafness.hearing(np, state, tick)
        reach = reach_each[:, None, :] * hearing[:, players, None]
        live = burning[:, None, :] & alive[:, :, None]
        seen, heard = live & told, live & (distance <= reach) & (reach > 0.0)
        order_seen = np.argsort(np.where(seen, distance, np.inf), axis=-1, kind="stable")[..., :FIRE_SLOTS]
        order_heard = np.argsort(np.where(heard, distance, np.inf), axis=-1, kind="stable")[..., :FIRE_SLOTS]

        def pick(values_: np.ndarray[Any, Any], order: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
            index = order if values_.ndim == 3 else order[..., None]
            return np.take_along_axis(values_, np.broadcast_to(index, (*order.shape, *values_.shape[3:])), axis=2)

        seen_known, heard_known = pick(seen, order_seen), pick(heard, order_heard)
        age = np.maximum(tick - first, 0) * TICK * np.ones_like(distance)
        share = np.minimum(distance / np.maximum(reach, 1.0), 1.0)
        bearing_sigma = BEARING_NOISE[0] + (BEARING_NOISE[1] - BEARING_NOISE[0]) * share
        distance_sigma = DISTANCE_NOISE[0] + (DISTANCE_NOISE[1] - DISTANCE_NOISE[0]) * share
        off = self._habit("place_error")[players][None, :, None]
        bearing_sigma, distance_sigma = bearing_sigma * off, distance_sigma * off
        draws = self._fire_noise(team, start, (rounds, count, start.shape[1]))
        bearing = np.degrees(np.arctan2(gap[..., 1], gap[..., 0])) + bearing_sigma * draws[..., 0]
        heard_distance = np.maximum(distance * (1.0 + distance_sigma * draws[..., 1]), 0.0)

        def zero(values_: np.ndarray[Any, Any], known: np.ndarray[Any, Any]) -> Any:
            shape = known.shape + (1,) * (values_.ndim - known.ndim)
            return to_device(np.where(known.reshape(shape), values_, 0.0).astype(np.float32))

        return {
            "flame_seen_position": zero(pick(gap, order_seen), seen_known),
            "flame_seen_ago": zero(pick(age, order_seen), seen_known),
            "flame_seen_known": to_device(seen_known),
            "flame_heard_bearing": zero((pick(bearing, order_heard) + 180.0) % 360.0 - 180.0, heard_known),
            "flame_heard_distance": zero(pick(heard_distance, order_heard), heard_known),
            "flame_heard_known": to_device(heard_known),
            # The learner feels the flames on itself: how many burn now (`mapgen.sim.fire`).
            "own_flames": to_device((peek(state, "flame_until")[:, players] > tick).sum(axis=-1).astype(np.float32)),
        }

    def _sees_fires(self, players: np.ndarray[Any, Any], centre: Any, fire_area: Any, start: Any, kind: Any) -> Any:
        """R x P x F: which of `players` see each fire: the exact line from the eye to any of its flame points
        (`firesight.FLAME_POINTS`, spread over the radius it has now, at the heights `FLAME_ENDS`) is clear, and that
        point is in the view. Without the sight grid the areas decide: a point is judged by the area under it, or by
        the fire's own where there is none."""
        hook, _ = self._grenade_hook()
        tick = int(self.batch.tick)
        table = [
            np.asarray(getattr(hook, name))
            for name in ("_fire_ticks", "_fire_spread", "_fire_start_radius", "_fire_radius")
        ]
        burning, radius = firesight.fire_extent(np, tick, start, kind, *table)  # R x F
        rounds, fires = start.shape
        offsets = firesight.flame_offsets()
        points = np.broadcast_to(centre[:, :, None, :], (rounds, fires, len(offsets), 3)).copy()
        points[..., :2] += radius[:, :, None, None] * offsets[None, None]
        # Smoke and flash judge the fire as a whole, by its centre.
        passes = self._clear_of_smoke_and_flash(np.asarray(centre), FIRE_LOOK_STREAM)[:, players]
        rises = np.asarray(firesight.FLAME_ENDS)
        ends = np.repeat(points[:, :, :, None, :], len(rises), axis=3)
        ends[..., 2] += rises
        ends = ends.reshape(rounds, -1, 3)  # R x F * E x 3, E ends to a fire
        inside = self._in_view(ends)[:, players].reshape(rounds, len(players), fires, -1)
        passes = passes[..., None] & inside
        wanted = np.zeros((rounds, len(self.batch.team), ends.shape[1]), bool)
        wanted[:, players] = (passes & burning[:, None, :, None]).reshape(rounds, len(players), -1)
        wanted &= peek(self.batch.state, "alive")[:, :, None]
        clear = self.batch.eyes_to_floor(ends, wanted, above=0.0)
        if clear is not None:
            return clear[:, players].reshape(inside.shape).any(-1)
        rects, heights, grid = self._area_lookup()
        under, covered, _ = area_under(np, points.reshape(-1, 3).astype(np.float64), rects, heights, grid)
        areas = np.where(
            covered.reshape(points.shape[:3]), under.reshape(points.shape[:3]), np.asarray(fire_area)[:, :, None]
        )
        areas[:, :, 0] = fire_area  # the centre is always judged by the fire's own area
        sight = self._grenade_tables(hook)["sight"]
        mine = peek(self.batch.state, "area_index")[:, players]  # R x P
        theirs = areas.reshape(rounds, 1, fires, len(offsets))
        in_sight = sight[mine[:, :, None, None], theirs] | (mine[:, :, None, None] == theirs)
        return (in_sight & passes[..., :: len(rises)]).any(-1)

    def _area_lookup(self) -> tuple[Any, Any, Any]:
        """The area rectangles, floor heights and cell grid that find the nav area under a point (`area_under`)."""
        if self._area_tables is None:
            g = self.batch.geometry
            self._area_tables = (
                np.asarray(g.rects, np.float64),
                np.asarray(g.heights, np.float64),
                area_grid(g.rects),
            )
        return self._area_tables

    def _in_view(self, where: Any) -> np.ndarray[Any, Any]:
        """R x A x C: which agent has each of the points `where` (R x C x 3) in its field of view, as grenades are seen
        (`grenadeperception.in_view`). All of them without the fight, which keeps the views."""
        own, positions = self.batch.hook_state[0], peek(self.batch.state, "positions")
        if "perceived.view_yaw" not in own:
            return np.ones((*positions.shape[:2], where.shape[1]), bool)
        return grenades.in_view(where, positions, np.degrees(np.asarray(peek(own, "perceived.view_yaw"), np.float64)))

    def _sees_points(self, players: np.ndarray[Any, Any], points: Any, point_area: Any, lies: Any) -> Any:
        """R x P x K: which of `players` see each of `points` (in the areas `point_area`) where a thing `lies` (R x K)
        now: inside its view and by the exact line from the eye when the batch has the sight grid, else by the areas,
        and past the dark, the smoke up and the flash blindness (`_clear_of_smoke_and_flash`), as grenades are
        seen."""
        throws = self._throws_hook()
        wanted = np.zeros((*peek(self.batch.state, "alive").shape, np.shape(points)[1]), bool)
        area, alive = peek(self.batch.state, "area_index"), peek(self.batch.state, "alive")
        inside = self._in_view(np.asarray(points))
        wanted[:, players] = (alive[:, :, None] & lies[:, None, :] & inside)[:, players]
        clear = self.batch.eyes_to_floor(points, wanted)
        if clear is None:
            table = self._grenade_tables(self._grenade_hook()[0])["sight"] if throws else np.asarray(self.batch._vis)
            clear = np.asarray(items_in_sight(table, area, np.asarray(point_area))) & inside
        if throws or self.batch.low_light is not None:
            clear = clear & self._clear_of_smoke_and_flash(np.asarray(points), ITEM_LOOK_STREAM, np.asarray(point_area))
        return clear[:, players]

    def _fire_memory(self, team: int, looking: Any, start: Any, burning: Any, tick: int) -> tuple[Any, Any]:
        """R x P x F ticks and bools: when each player first saw or was told of each fire, and whether it knows it
        now. A fire in the same place of a ring after an older one is a new fire (its start tick differs), so the
        memory of the old one is dropped. A teammate who has seen a fire for `SHARE_DELAY` tells the others."""
        memory = self._flame_memory.get(team)
        if memory is None or memory[1].shape != looking.shape:
            memory = (np.zeros(looking.shape, np.int64), np.full(looking.shape, -1, np.int64))
        first, tag = memory
        mine = start[:, None, :]
        valid = (tag == mine) & (mine >= 0)
        first = np.where(looking & ~valid, tick, first)
        tag = np.where(valid | looking, mine, -1)
        self._flame_memory[team] = (first, tag)
        own = tag == start[:, None, :]
        callers = np.flatnonzero(np.asarray(self.batch.team) == team)
        delay = np.rint(SHARE_DELAY * self._habit("callout_delay")[callers] / TICK).astype(np.int64)[
            None, None, :, None
        ]
        count = own.shape[1]
        others = ~np.eye(count, dtype=bool)[None, :, :, None]
        told_at = np.where(others & own[:, None, :, :], first[:, None, :, :] + delay, np.iinfo(np.int64).max)
        told_first = told_at.min(axis=2)  # R x P x F: the earliest a teammate passes it on
        told = (told_first <= tick) & burning[:, None, :]
        known_first = np.where(own, np.minimum(first, told_first), told_first)
        return known_first, (own | told) & burning[:, None, :]

    def _fire_noise(self, team: int, start: Any, shape: tuple[int, int, int]) -> np.ndarray[Any, Any]:
        """R x P x F x 2 standard normal draws for the noise of a heard fire: one stream for each fire start tick,
        so the draws of a fire and a listener never change while it burns."""
        draws = np.zeros((*shape, 2))
        for value in np.unique(start[start >= 0]):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, 4, team, int(value)]))
            draws = np.where((start == value)[:, None, :, None], rng.standard_normal((*shape, 2)), draws)
        return draws

    def _note_marks(self) -> None:
        """Fix the direction of each new hit mark: the quarter of the view it came from, as the player saw it at the
        hit, turned into the map frame. A mark does not follow the player's later turns and steps."""
        state = self.batch.state
        hit_tick = peek(state, "blast_hit_tick")
        new = (hit_tick >= 0) & (hit_tick != self._mark_tick)
        if new.any():
            gap = np.where(new[..., None], peek(state, "blast_from") - peek(state, "positions"), 0.0)
            view = np.degrees(np.asarray(peek(self.batch.hook_state[0], "perceived.view_yaw"), np.float64))
            off = (np.degrees(np.arctan2(gap[..., 1], gap[..., 0])) - view + 180.0) % 360.0 - 180.0
            side = np.where(np.abs(off) <= HIT_QUARTER, 0.0, np.copysign(90.0, off))
            side = np.where(np.abs(off) >= 180.0 - HIT_QUARTER, 180.0, side)
            bearing = np.radians(view + side)
            self._mark_direction = np.where(
                new[..., None], np.stack([np.cos(bearing), np.sin(bearing)], axis=-1), self._mark_direction
            )
        self._mark_tick = hit_tick.copy()

    def _hit_reading(self, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The direction the last hit on each of `players` came from, and how long ago, while its mark is on the
        screen."""
        self._note_marks()
        hit_tick = self._mark_tick[:, players]
        ago = (int(self.batch.tick) - hit_tick) * TICK
        shown = alive & (hit_tick >= 0) & (ago <= MARK_SECONDS + 1e-6)
        direction = np.where(shown[..., None], self._mark_direction[:, players], 0.0).astype(np.float32)
        return {
            "hit_direction": to_device(direction),
            "hit_ago": to_device(np.where(shown, ago, 0.0).astype(np.float32)),
        }

    def _heard_fire(self, team: int) -> dict[str, Any]:
        """The heard-fire slots of `team`'s players, from the buffers of the fire perception hook."""
        own = self.batch.hook_state[0]
        time = np.asarray(peek(own, f"perceived.heard_time.{team}"), np.float32)
        known = ~np.isnan(time)

        def zero(values: Any) -> Any:
            return to_device(np.where(known, values, 0.0).astype(np.float32))

        return {
            "heard_ago": zero(float(self.batch.time) - time),
            "heard_bearing": zero(peek(own, f"perceived.heard_yaw.{team}")),
            "heard_distance": zero(peek(own, f"perceived.heard_distance.{team}")),
            "heard_known": to_device(known),
        }

    def _heard_steps(self, team: int, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The heard-step rows of `team`'s players, from the buffers of the fire perception hook."""
        own = self.batch.hook_state[0]
        buffers = StepBuffers(*(peek(own, f"steps.{name}.{team}") for name in StepBuffers._fields))
        side = np.asarray(self.batch.team)
        rows = stepperception.rows(buffers, now=float(self.batch.time), mates=side[players][:, None] == side[None, :])
        return {f"step_heard_{name}": to_device(value) for name, value in rows._asdict().items()}

    def _seen_fire(self, team: int, position: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The seen-impact slots of `team`'s players, from the buffers of the fire perception hook."""
        own = self.batch.hook_state[0]
        time = np.asarray(peek(own, f"perceived.seen_fire_time.{team}"), np.float32)
        kind = peek(own, f"perceived.seen_fire_kind.{team}")
        known = ~np.isnan(time)
        place = np.asarray(peek(own, f"perceived.seen_fire_position.{team}"), np.float32) - position[:, :, None, :]
        return {
            "seen_fire_ago": to_device(np.where(known, float(self.batch.time) - time, 0.0).astype(np.float32)),
            "seen_fire_position": to_device(np.where(known[..., None], place, 0.0).astype(np.float32)),
            "seen_fire_kind": to_device(kind[..., None] == np.arange(len(SEEN_KINDS))),
            "seen_fire_known": to_device(known),
        }

    def _area_rows(
        self, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any], remembered: dict[str, Any]
    ) -> dict[str, Any]:
        """The area set of each of `players` (`areafeatures`). Enemies count where each learner last saw them, teammates
        where it last knew them to be, its own area included;
        the throw and under-fire columns stay empty until their inputs exist."""
        rows, rounds = self.config.area_rows, self.config.rounds
        count = len(players)
        ids = np.full((rounds, count, rows), -1, np.int32)
        width = len(FEATURES) + (len(AREA_COLUMNS) if self.config.contract else 0)
        features = np.zeros((rounds, count, rows, width), np.float32)
        mask = np.zeros((rounds, count, rows), np.bool_)
        if self._areas is not None and rows > 0:
            cache = self._areas
            standing = peek(self.batch.state, "positions")[:, players]
            where = standing[:, :, None, :] + np.asarray(remembered["enemy_position"])
            known = np.asarray(remembered["enemy_known"])
            area = self.batch.area_ids[:, players]
            team = self._team_of(players)
            goal = peek(self.batch.hook_state[0], f"state.{team}.1")
            known_ids = set(cache.ids)
            held = self._held.get(team) if self.config.contract else None
            plans = self._ally_goals(team, players) if self.config.contract else None
            resupply = self._resupply_zones(team)
            rows_of = np.ix_(np.arange(rounds), players, players)
            # The areas of the places each bot knows of its living teammates (the scoreboard shows who lives).
            mate_known = (self._mates.tick[rows_of] >= 0) & alive[:, None, :]
            mate_area = np.asarray(self.batch.geometry.ids)[
                np.asarray(self.batch.areas_under(jnp.asarray(self._mates.place[rows_of])))
            ]
            for r in range(rounds):
                for i in range(count):
                    if not alive[r, i] or int(area[r, i]) not in known_ids:
                        continue
                    seen = {
                        int(cache.ids[int(np.argmin(((cache.centers - where[r, i, e]) ** 2).sum(axis=1)))])
                        for e in np.flatnonzero(known[r, i])
                    }
                    target = int(goal[r, i]) if int(goal[r, i]) in known_ids else int(area[r, i])
                    ordered = self._order_waypoints(held[r][i] if held else None, standing[r, i], int(area[r, i]))
                    situation = Situation(
                        enemy_last_seen=frozenset(seen),
                        mates=frozenset(int(a) for a in mate_area[r, i][mate_known[r, i]]),
                        throw_reach=self._throw_reach(int(area[r, i]), r),
                    )
                    if ordered:
                        # With an order, its goal area X and its next waypoints join the nearest areas.
                        view = cache.view(int(area[r, i]), ordered[0], rows, situation, waypoints=ordered[1:])
                    else:
                        view = cache.view(int(area[r, i]), target, rows, situation)
                    ids[r, i], features[r, i, :, : len(FEATURES)], mask[r, i] = view.ids, view.features, view.mask
                    if plans is not None:
                        mates_goal = {int(g) for j, g in enumerate(plans[r]) if j != i and g >= 0}
                        features[r, i, :, len(FEATURES) + AREA_COLUMNS.index("ally_goal_here")] = np.isin(
                            view.ids, list(mates_goal)
                        )
                        features[r, i, :, len(FEATURES) + AREA_COLUMNS.index("resupply_zone")] = np.isin(
                            view.ids, list(resupply[r])
                        )
        return {"area_ids": to_device(ids), "area_features": to_device(features), "area_mask": to_device(mask)}

    def _resupply_zones(self, team: int) -> list[tuple[int, ...]]:
        """The areas where a bot of `team` gets a new kit in each round; none in a round without a resupply."""
        rounds = self.config.rounds
        if self._resupply is None:
            return [()] * rounds
        zones = [
            next((z.nav_areas for z in (s.attacker_spawn, s.defender_spawn) if z and z.team == team), ())
            for s in self.sim_map.stages
        ]
        if self._outer is None:
            return [zones[0]] * rounds
        # Each stage of a level above has spawn zones of its own.
        return [zones[min(int(stage), len(zones) - 1)] for stage in peek(self.batch.state, "stage")]

    def _resupply_reading(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The seconds until each of `players` can get a new kit again; nothing in a round without a resupply."""
        if self._resupply is None or not self.config.contract:
            return {}
        due = np.asarray(self.batch.hook_state[self.batch.hooks.index(self._resupply)]["next_tick"])[:, players]
        return {"resupply_in": to_device((np.maximum(due - self.batch.tick, 0) * TICK).astype(np.float32))}

    def _order_waypoints(self, held: HeldOrder | None, position: Any, bot_area: int) -> tuple[int, ...]:
        """The goal area X followed by the next waypoints of a held order with a goal; empty with none."""
        if held is None or held.order.kind is None:
            return ()
        graph = self._nav_graph

        def path(source: int, target: int) -> tuple[int, ...]:
            return shortest_path(graph, source, target)

        ahead = next_waypoints(held, np.asarray(position, np.float64), bot_area, self._area_centers, path)
        return (held.order.area, *ahead)

    def _throw_reach(self, area: int, r: int = 0) -> frozenset[int]:
        """The ids of the areas a throw from `area` reaches in round `r`, by the throw table of the map (none without
        one). A throw through a window that is far from its target counts once the window is gone."""
        tables = self._throw_tables
        if tables is None:
            return frozenset()
        order = self._area_order
        if area not in self._area_row:
            return frozenset()
        bits = np.unpackbits(np.asarray(tables.throw[self._area_row[area]]), bitorder="big")[: len(order)]
        reached = np.flatnonzero(bits)
        windows = self._grenade_hook()[0].window_throws
        table = self.batch._breaking
        if windows is not None and table is not None:
            here, there, panes = windows
            rows = np.flatnonzero(here == self._area_row[area])
            if len(rows):
                gone = peek(self.batch.state, "breaking_taken")[r] >= np.asarray(table.health[0])
                rows = rows[(gone[: panes.shape[1]] | ~panes[rows]).all(axis=1)]
                reached = np.concatenate([reached, there[rows]])
        return frozenset(order[j] for j in reached)

    def _team_of(self, players: np.ndarray[Any, Any]) -> int:
        return int(self.batch.team[players[0]])

    def _health_reading(self, players: np.ndarray[Any, Any], alive: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The health bit of `players` (`mapgen.sim.healthbit`), and the seconds since the last hit while its flash
        lasts (else 0)."""
        state = self.batch.state
        belief = health_bit(np, peek(state, "health"))
        if self.config.health_noise is None:
            age = np.zeros(belief[:, players].shape, np.float32)
        else:
            own = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            since = peek(own, "health_age")[:, players].astype(np.float32)
            # The flash is the only sign of a hit: once it fades the reading is 0.
            age = np.where(since <= self.config.health_noise.flash + 1e-6, since, 0.0).astype(np.float32)
        health = np.where(alive, np.clip(belief[:, players], 0.0, 100.0), 0.0).astype(np.float32)
        return {"health": to_device(health), "health_age": to_device(age)}

    def _remembered(self, players: np.ndarray[Any, Any], opponents: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The enemy slots of each of `players`, newest sighting first (ties by agent number).

        A sighting is the player's own, or the newest one that a teammate's callout told (`_hear_callouts`) or marked
        (`_mark_enemies`).
        `enemy_in_sight` is true for an enemy the player itself sees now."""
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        enemies = np.flatnonzero(opponents)
        tick = peek(memory, "last_tick")[:, players][:, :, enemies]  # R x P x E: the mates' own sightings
        where = peek(memory, "last_position")[:, players][:, :, enemies]
        now = int(self.batch.tick)
        count = len(players)
        told = self._told_tick[:, players][:, :, enemies]
        told_where = self._told_position[:, players][:, :, enemies]
        own = np.eye(count, dtype=bool)[None, :, :, None]
        # R x P (hearer) x P (teller) x E: the hearer's own sighting, or one that a teammate called out.
        heard = np.where(own, tick[:, None, :, :], told[:, None, :, :])
        teller = np.argmax(heard, axis=2)  # the first teller on a tie
        last = np.take_along_axis(heard, teller[:, :, None, :], axis=2)[:, :, 0]
        heard_where = np.where(own[..., None], where[:, None], told_where[:, None])
        where = np.take_along_axis(heard_where, teller[:, :, None, :, None], axis=2)[:, :, 0]
        in_sight = (tick == now) & (last == tick)
        by_callout = teller != np.arange(count)[None, :, None]
        marked = self._marked_tick[:, players][:, :, enemies]
        by_mark = marked > last
        last = np.where(by_mark, marked, last)
        where = np.where(by_mark[..., None], self._marked_position[:, players][:, :, enemies], where)
        by_callout &= ~by_mark
        order = np.argsort(-last, axis=-1, kind="stable")
        told_error = np.take_along_axis(self._habit("place_error")[np.asarray(players)][teller], order, axis=-1)
        where = np.take_along_axis(where, order[..., None], axis=2)
        last, in_sight, by_callout = (np.take_along_axis(x, order, axis=-1) for x in (last, in_sight, by_callout))
        known = last != NEVER
        position = peek(self.batch.state, "positions")[:, players]
        relative = np.where(known[..., None], where - position[:, :, None, :], 0.0)
        ago = np.where(known, (now - last) * TICK, 0.0)
        noise = self.config.position_noise
        if noise is not None:
            # The error is tight in sight and grows with the range and with the seconds since the sighting. It changes
            # slowly, so more looks do not average it away.
            team = int(np.asarray(self.batch.team)[players[0]])
            sd = noise.near + noise.per_range * np.linalg.norm(relative, axis=-1) + noise.per_second_unseen * ago
            sd = sd * self._habit("place_error")[players][None, :, None]
            cover = noise.concealment
            if cover is not None:
                # Cover between the eye and the remembered place adds error. What it hides altogether is not in the
                # memory: the batch's sight decides that (`mapgen.sim.sight`), as it does for darkness and glare.
                sd = sd + cover.per_depth * self._remembered_cover(players, where, cover, now)
            dark = self.batch.low_light
            if dark is not None:
                # A remembered place in a dark area is as hard to place as a seen one.
                share = self._dark_share(
                    players, where, np.asarray(enemies)[order], in_sight, glare=noise.glare, dark=dark
                )
                strength = peek(self.batch.state, "low_light_strength")[:, None, None]
                sd = sd + strength * dark.per_dark * share * self._habit("poor_light")[players][None, :, None]
            error = sd[..., None] * np.take_along_axis(
                _slow_errors(self.seed, now, team, relative.shape), order[..., None], axis=2
            )
            relative = np.where(known[..., None], relative + error, 0.0)
        uncertainty = {}
        if noise is not None:
            # The error of a called place is already in it (`_hear_callouts`); the bot knows how large it can be.
            size = np.hypot(sd, np.where(by_callout, self.config.team_skills.mark_noise * told_error, 0.0))
            uncertainty = {"enemy_uncertainty": to_device(np.where(known, size, 0.0).astype(np.float32))}
        return {
            **uncertainty,
            "order": order,
            "enemies": enemies,
            "players": players,
            "own_seen": np.take_along_axis(tick != NEVER, order, axis=-1),
            "enemy_position": to_device(relative.astype(np.float32)),
            "enemy_seen_ago": to_device(ago.astype(np.float32)),
            "enemy_known": to_device(known),
            "enemy_in_sight": to_device(in_sight & known),
        }

    def _dark_share(
        self, players: Any, where: Any, agent: Any, in_sight: Any, *, glare: Glare | None, dark: Darkness
    ) -> Any:
        """R x P x E: the share (0..1) of missing light at each enemy slot's place, whose agent is `agent`; a lit
        flashlight on that agent adds its light. For an agent in sight, the beams that fall on it add theirs, and none
        is missing when its lamp faces the player (`mapgen.sim.weaponlights`). Night vision takes it all away."""
        light = np.array([a.light for a in self.batch.sim_map.areas], np.float32)
        level = light[np.asarray(self.batch.areas_under(jnp.asarray(where, jnp.float32)))]
        if glare is not None and glare.lit:
            bearer = np.isin(agent, glare.lit)
            level = glare_module.lit_light(glare, level, bearer, dark.full_light)
        state = self.batch.state
        shows = np.zeros(agent.shape, bool)
        if "beam_light" in state:
            rounds = np.arange(agent.shape[0])[:, None, None]
            viewers = np.asarray(players)[None, :, None]
            beams = peek(state, "beam_light")[rounds, viewers, agent]
            level = level + np.where(in_sight, dark.full_light * beams, 0.0)
            shows = in_sight & peek(state, "light_shows")[rounds, viewers, agent]
        goggles = peek(state, "night_vision_order") & peek(state, "night_vision_gear")
        return weaponlights.dark_share(level, dark.full_light, shows, goggles[:, players], np)

    def _habit(self, name: str) -> np.ndarray[Any, Any]:
        """A: the habit `name` (`mapgen.sim.habits`) of each agent, the same in every round."""
        return np.asarray(self._habits[:, habits.HABITS.index(name)])

    def _gun_state(self) -> Mapping[str, Any]:
        """The guns of every agent in the engagement's state."""
        state: Mapping[str, Any] = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        return state

    def _guns_in_hand(self) -> np.ndarray[Any, Any]:
        """R x A: the row of the gun catalogue that each agent holds, from its kit, a switch or a pickup."""
        if self.config.combat:
            return peek(self._gun_state(), "gun_kit")
        shape = peek(self.batch.state, "alive").shape
        return np.broadcast_to(np.arange(shape[1]), shape)

    def worn_armour(self) -> np.ndarray[Any, Any] | None:
        """R x A: the armour class each agent wears in its life now; None when no armour is played."""
        if self.kits is None:
            return self.armour_class
        return np.asarray(self._kit_armour[peek(self.batch.state, "kit_row")])

    def _own_guns(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The gun rows of each of `players` (`mapgen.sim.level1guns`); nothing without `Level1Config.sees_guns`."""
        if self._gun_stats is None:
            return {}
        place = level1guns.places(self._gun_order, peek(self.batch.state, "respawns"))
        rows, mask = level1guns.gun_rows(self._gun_state(), self._engagement._guns, self._gun_stats, place)
        return {
            "gun_rows": to_device(rows[:, players]),
            "gun_mask": to_device(mask[:, players]),
            "gun_place": to_device(place[:, players]),
        }

    def _enemy_gun(self, remembered: Mapping[str, Any]) -> dict[str, Any]:
        """R x L x E x `level1guns.ENEMY_FIELDS`: the gun read off each enemy slot when the player last saw it,
        known only for an enemy the player itself saw (a teammate's callout gives a place, not a gun); nothing
        without `kit_stats`."""
        if self._gun_stats is None or not self.config.kit_stats:
            return {}
        order, seen = np.asarray(remembered["order"]), np.asarray(remembered["own_seen"])
        enemies = np.asarray(remembered["enemies"])[order]
        stats = self._glances.guns(self._gun_stats, remembered["players"], enemies)
        known = np.concatenate([stats, np.ones((*seen.shape, 1))], axis=-1)
        return {"enemy_gun": to_device(np.where(seen[..., None], known, 0.0).astype(np.float32))}

    def _own_armour(self, players: np.ndarray[Any, Any]) -> dict[str, Any]:
        """R x L x `ARMOUR_CLASSES`: the one-hot class each of `players` wears; nothing without `armour_classes`."""
        worn = self.worn_armour()
        if worn is None or not self.config.armour_classes:
            return {}
        return {"own_armour": to_device(np.eye(len(ARMOUR_CLASSES), dtype=np.float32)[worn[:, players]])}

    def _enemy_armour(self, remembered: Mapping[str, Any]) -> dict[str, Any]:
        """R x L x E x `ARMOUR_CLASSES`: the one-hot class read off each enemy slot, set only for an enemy the player
        itself saw; nothing without `armour_classes`."""
        worn = self.worn_armour()
        if worn is None or not self.config.armour_classes:
            return {}
        order, seen = np.asarray(remembered["order"]), np.asarray(remembered["own_seen"])
        enemies = np.asarray(remembered["enemies"])[order]
        classes = self._glances.armour(worn, remembered["players"], enemies)
        hot = np.eye(len(ARMOUR_CLASSES), dtype=np.float32)[classes] * seen[..., None]
        return {"enemy_armour": to_device(hot)}

    def _remembered_cover(self, players: Any, where: Any, cover: Concealment, now: int) -> Any:
        """R x P x E: the depth of cover from each player's eye to the place of each of its enemy slots."""
        state = self.batch.state
        eye = np.array([0.0, 0.0, EYE_HEIGHT])
        positions = peek(state, "positions")[:, players] + eye
        smoke, until = _peek_or(state, "smoke_center"), _peek_or(state, "smoke_until")
        depth = np.zeros(where.shape[:3])
        for r in range(where.shape[0]):
            volumes = cover_volumes(
                np,
                cover.foliage,
                smoke_center=None if smoke is None else np.asarray(smoke)[r],
                smoke_until=None if until is None else np.asarray(until)[r],
                smoke_radius=self.batch.smoke_radius,
                smoke_life=self.batch.smoke_life_ticks,
                smoke_density=cover.smoke_density,
                dust=None if "dust" not in state else peek(state, "dust")[r],
                tick=now,
            )
            count, slots = where.shape[1:3]
            grid = depth_through(np, positions[r], (where[r] + eye).reshape(-1, 3), **volumes)
            owner = np.arange(count)
            depth[r] = grid.reshape(count, count, slots)[owner, owner]
        return depth

    def _sight(self, team: int) -> Any:
        """R x P x E: which of `team`'s players sees which enemy at the batch's tick."""
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        events = self._events[team]
        seen = peek(memory, "last_tick")[:, events.observers][:, :, events.targets]
        return seen == int(self.batch.tick)

    def _before_tick(self) -> tuple[Any, Any, Any, Any]:
        """The state a tick's events are read against: who lived, their health, who saw whom and the respawns."""
        state = self.batch.state
        sight = {team: self._sight(team) for team in self._events}
        return (
            peek(state, "alive").copy(),
            peek(state, "health").copy(),
            sight,
            peek(state, "respawns").copy(),
        )

    def _notice(self, before: tuple[Any, Any, Any, Any]) -> Any:
        """Feed one tick's shots, reloads, hits and deaths to the event trackers (`mapgen.sim.enemyevents`).

        Returns R x P: who died in the tick, also when a respawn in the same tick put them back on their feet."""
        alive_before, health_before, sight_before, respawns_before = before
        state = self.batch.state
        alive, health = peek(state, "alive"), peek(state, "health")
        shots = np.zeros(alive.shape, np.int32)
        reached = None
        reloading = np.zeros(alive.shape, bool)
        if self.config.combat:
            gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            shots, reloading = peek(gun, "gun_shots"), peek(gun, "gun_kind") != 0
            reached = peek(state, "reached")
        hurt = alive_before & (health < health_before)
        died = alive_before & (~alive | (peek(state, "respawns") > respawns_before))
        positions = peek(state, "positions")
        tick = int(self.batch.tick)
        cover = self.config.position_noise.concealment if self.config.position_noise else None
        for team, events in self._events.items():
            sight = sight_before[team] | self._sight(team)
            # Cover decides only the chance of noticing a hit, a reload or a shot, so it is measured only when one
            # may happen.
            chance_needed = bool((hurt | died | reloading | (shots > 0)).any() and sight.any())
            covered = self._covered(events, cover, tick) > 0.0 if cover is not None and chance_needed else None
            events.update(
                tick,
                shots=shots,
                reloading=reloading,
                hurt=hurt | died,
                died=died,
                sight=sight,
                positions=positions,
                covered=covered,
                reached=reached,
            )
        return died

    def _covered(self, events: EnemyEvents, cover: Concealment, tick: int) -> Any:
        """R x P x E: the depth of cover between each observer's eye and each of its enemies."""
        state = self.batch.state
        eye = np.array([0.0, 0.0, EYE_HEIGHT])
        positions = peek(state, "positions")
        smoke, until = _peek_or(state, "smoke_center"), _peek_or(state, "smoke_until")
        depth = np.zeros((positions.shape[0], len(events.observers), len(events.targets)))
        for r in range(positions.shape[0]):
            volumes = cover_volumes(
                np,
                cover.foliage,
                smoke_center=None if smoke is None else np.asarray(smoke)[r],
                smoke_until=None if until is None else np.asarray(until)[r],
                smoke_radius=self.batch.smoke_radius,
                smoke_life=self.batch.smoke_life_ticks,
                smoke_density=cover.smoke_density,
                dust=None if "dust" not in state else peek(state, "dust")[r],
                tick=tick,
            )
            depth[r] = depth_through(
                np, positions[r][events.observers] + eye, positions[r][events.targets] + eye, **volumes
            )
        return depth

    def set_action(self, action: Action, team: int = LEARNER_TEAM) -> None:
        """Give the learners these goals (R x L arrays) from the next tick (`team` the opponents' team: theirs)."""
        if team != LEARNER_TEAM and self.config.opponents != "goals":
            raise Level1EnvError("only opponents of the 'goals' kind take goals")
        own = self.batch.hook_state[0]
        if (action.urgency is not None) != self.config.urgency:
            raise Level1EnvError("action.urgency is set exactly when Level1Config.urgency is on")
        if (action.orders is not None) != self.config.heads:
            raise Level1EnvError("action.orders is set exactly when Level1Config.heads is on")
        pickup = None
        if action.orders is not None:
            pickup = action.orders.pickup_slot, action.orders.has_pickup, action.orders.pickup_point
            if pickup[0] is not None and not self.config.contract:
                raise Level1EnvError("a pickup order needs the contract switch")
            self._switch_lights(action.orders, team)
            orders = action.orders._replace(
                pickup_slot=None, has_pickup=None, pickup_point=None, siderail=None, night_vision=None
            )
            action = action._replace(orders=self._resolve_slots(orders, team))
            self._orders[team] = action.orders
        leaves = jax.tree_util.tree_flatten_with_path(action)[0]
        for k, (path, value) in enumerate(leaves):
            name = ".".join(str(getattr(part, "name", part)) for part in path)
            leaf = own[f"state.{team}.{k}"]
            new = np.asarray(value)
            if new.shape != leaf.shape:
                raise Level1EnvError(f"action.{name} must have shape {leaf.shape}, not {new.shape}")
            if name == "urgency":
                if np.isnan(new).any():
                    raise Level1EnvError("action.urgency must not hold NaN")
                new = np.clip(new, 0.0, 1.0)
            own[f"state.{team}.{k}"] = new.astype(leaf.dtype)
        if team in self._known_items:
            self._known_items[team].decide()
        if pickup is not None and pickup[0] is not None:
            self._hold_pickups(team, *pickup)

    def _switch_lights(self, orders: HeadOrders, team: int) -> None:
        """Switch each bot's flashlight or laser and its night vision as ordered, from the next tick: the game switches
        them in the tick of the key press (static read of `CINSWeapon::ToggleSiderailAccessory` and
        `CINSGearNVG::OnBeginUse`). A bot whose orders are not active has them off."""
        players = self._team_players(team)
        for name, asked in (("siderail_order", orders.siderail), ("night_vision_order", orders.night_vision)):
            if asked is not None:
                held = np.array(self.batch.state[name])
                held[:, players] = np.asarray(orders.active) & np.asarray(asked)
                self.batch.state[name] = held

    def _hold_pickups(self, team: int, slot: Any, has_pickup: Any, point: Any) -> None:
        """Keep each bot's pickup order: the handle of the item in the slot it named, as the decision saw the slots
        (`KnownItems.ordered_item`), and the point level 0 goes to. A bot with no pickup holds none."""
        items = self.known_items(team)
        slot, has_pickup = np.asarray(slot), np.asarray(has_pickup, bool)
        handles = [
            [items.ordered_item(r, i, int(slot[r, i])) if has_pickup[r, i] else None for i in range(slot.shape[1])]
            for r in range(slot.shape[0])
        ]
        held = np.asarray([[h is not None for h in row] for row in handles], bool).reshape(slot.shape)
        point = np.asarray(point, np.float32)
        for r, i in np.argwhere(held).tolist():
            handle = handles[r][i]
            if handle is not None:
                self.repeated_pickups.order((team, r, i), handle, point[r, i], self.time)
        self._pickups[team] = (handles, held, np.where(held[..., None], np.asarray(point, np.float32), 0.0))
        kinds = np.asarray(
            [
                [-1 if h is None else items.ordered_kind(r, i, int(slot[r, i])) for i, h in enumerate(row)]
                for r, row in enumerate(handles)
            ],
            np.int32,
        ).reshape(slot.shape)
        self._pickup_kinds[team] = kinds
        self._write_pickups(team)

    def _pickup_rows(self) -> dict[int, Any]:
        """For each team whose level 0 takes pickup orders, the places of its bots in the hook's pickup leaves. The
        scripted level 0 takes them only under a level above, and holds every bot of the round."""
        if self._level0_hook is not None:
            return dict(self._level0_hook.team_rows)
        teams = (LEARNER_TEAM, OPPONENT_TEAM)
        return {team: self._team_players(team) for team in teams} if self._motor_hook.pickups else {}

    def _write_pickups(self, team: int) -> None:
        """Put the held pickup orders of `team` into the hook's state, where level 0's order reads them."""
        own = self.batch.hook_state[0]
        rows = self._pickup_rows()
        if team not in rows or PICKUP_HAS not in own:
            return
        _, held, point = self._pickups[team]
        kind = np.where(held, self._pickup_kinds[team], -1).astype(np.int32)
        for name, value in ((PICKUP_HAS, held), (PICKUP_POINT, point), (PICKUP_KIND, kind)):
            whole = np.array(own[name])
            whole[:, rows[team]] = value
            own[name] = whole

    def pickup_orders(self, team: int = LEARNER_TEAM) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """R x L `has_pickup` and R x L x 3 `pickup_point` of each bot of `team`: the pickup order its pickup head
        gave level 0 (`mapgen.sim.level0order.Order`), none before the first or after `not found`."""
        shape = (self.config.rounds, len(self._team_players(team)))
        if team not in self._pickups:
            return np.zeros(shape, bool), np.zeros((*shape, 3), np.float32)
        _, held, point = self._pickups[team]
        return held.copy(), point.copy()

    def report_pickup_status(self, status: Any, team: int = LEARNER_TEAM) -> None:
        """Level 0's `pickup_status` (R x L, `mapgen.sim.level0order` PICKUP_*) for `team`'s bots: a `not found`
        marks the ordered item in the bot's memory (`KnownItems.mark_not_found`), so the next decision removes its
        slot unless the bot sees the item again first; a `not found` or a `done` ends the bot's pickup order. The
        bots' own level-0 rows (`level1own.OwnTrack`) show the status reported last."""
        if team in self._tracks:
            self._tracks[team].report_pickup(status)
        if team not in self._pickups:
            return
        handles, held, point = self._pickups[team]
        status = np.asarray(status)
        items = self.known_items(team)
        for r, i in zip(*np.nonzero(held & np.isin(status, (PICKUP_NOT_FOUND, PICKUP_DONE))), strict=True):
            if status[r, i] == PICKUP_NOT_FOUND:
                items.mark_not_found(int(r), int(i), handles[r][i])
                self.repeated_pickups.not_found((team, int(r), int(i)), point[r, i], self.time)
            else:
                self.repeated_pickups.done((team, int(r), int(i)))
            handles[r][i] = None
            held[r, i] = False
            point[r, i] = 0.0
        self._write_pickups(team)

    def _resolve_slots(self, orders: HeadOrders, team: int) -> HeadOrders:
        """`orders` with `aim_agent` the agent in each `aim_slot`, as the enemy slots of the learners stand now, and
        a bipod order, a prone order and the asks for a charge (no bot's where it gives none), a fire mode (the
        weapon's own) and a sights order (the rule's), which the batch's state always holds."""
        if orders.bipod is None:
            orders = orders._replace(bipod=np.zeros(np.shape(orders.fire), bool))
        asks = {n: np.zeros(np.shape(orders.fire), bool) for n in _CHARGE_ASKS if getattr(orders, n) is None}
        orders = orders._replace(**asks)
        if orders.prone is None:
            orders = orders._replace(prone=np.zeros(np.shape(orders.fire), bool))
        if orders.fire_mode is None:
            orders = orders._replace(fire_mode=np.full(np.shape(orders.fire), FIRE_WEAPON, np.int32))
        if orders.sights is None:
            orders = orders._replace(sights=np.full(np.shape(orders.fire), SIGHTS_BY_RULE, np.int32))
        players = self._team_players(team)
        opponents = self.batch.team == (OPPONENT_TEAM if team == LEARNER_TEAM else LEARNER_TEAM)
        remembered = self._remembered(players, opponents)
        agents = np.flatnonzero(opponents)[np.asarray(remembered["order"])]  # R x L x E
        slot = np.asarray(orders.aim_slot)
        picked = np.take_along_axis(agents, np.clip(slot, 0, agents.shape[-1] - 1)[..., None], axis=-1)[..., 0]
        known = np.take_along_axis(
            np.asarray(remembered["enemy_known"]), np.clip(slot, 0, agents.shape[-1] - 1)[..., None], axis=-1
        )[..., 0]
        return orders._replace(aim_agent=np.where((slot >= 0) & known, picked, -1).astype(np.int32))

    def set_order(
        self,
        order: GoalOrder | Sequence[GoalOrder] | Sequence[Sequence[GoalOrder | None]],
        team: int = LEARNER_TEAM,
    ) -> None:
        """Give `team` its orders from now (`mapgen.sim.level1order`), per bot. `order` is one `GoalOrder` for every bot
        in every round, or L orders (bot k of every round gets the k-th), or R rows of L orders, where None leaves a bot
        with the order it has. With no route in an order, that bot's route is the shortest nav path from its area now to
        X. Needs the contract switch."""
        if not self.config.contract:
            raise Level1EnvError("orders from above need the contract switch")
        rounds, count = self.config.rounds, len(self._team_players(team))
        grid = self._order_grid(order, rounds, count)
        known = self._area_row
        for row in grid:
            for one in row:
                if one is None:
                    continue
                if one.kind is not None and one.area not in known:
                    raise OrderError(f"goal area {one.area} is not an area of the map")
                if one.utility_kind is not None and one.utility_area not in known:
                    raise OrderError(f"utility area {one.utility_area} is not an area of the map")
                if any(a not in known for a in one.route):
                    raise OrderError("the route names an area that is not on the map")
        graph = self._nav_graph
        area = self.batch.area_ids[:, self._team_players(team)]
        before = self._held.get(team) or [[None] * count for _ in range(rounds)]
        self._held[team] = [
            [
                before[r][i] if one is None else hold_order(one, int(area[r, i]), self.time, graph)
                for i, one in enumerate(row)
            ]
            for r, row in enumerate(grid)
        ]
        self._hold_utility(grid, team, area.shape)
        self._order_log.setdefault(team, []).append((self.time, self._held[team]))

    def _hold_utility(self, grid: list[list[GoalOrder | None]], team: int, shape: tuple[int, ...]) -> None:
        """Hold the utility orders of `grid` from this tick; a bot with no new order (None) keeps the one it has."""
        kept = np.asarray([[one is None for one in row] for row in grid], bool).reshape(shape)
        kind, target = np.full(shape, -1, np.int64), np.full(shape, -1, np.int64)
        for r, row in enumerate(grid):
            for i, one in enumerate(row):
                if one is not None and one.utility_kind is not None:
                    kind[r, i], target[r, i] = ALL_KINDS.index(one.utility_kind), one.utility_area
        # A stage without fire holds no counts of the fire kinds: such an order fails like one for any kind that is off.
        held = self.held_explosives(team)
        off = len(ALL_KINDS) - held.shape[-1]
        held = np.pad(held, [(0, 0), (0, 0), (0, off)])
        carried = np.take_along_axis(held, np.maximum(kind, 0)[..., None], axis=2)[..., 0] > 0
        on = np.pad(np.asarray(self.explosives.enabled()), (0, off))[np.maximum(kind, 0)]
        failed = np.where((kind < 0) | (on & carried), UTILITY_NOT_FAILED, UTILITY_NO_KIT).astype(np.int8)
        new = (kind, target, np.full(shape, int(self.batch.tick), np.int64), np.full(shape, -1, np.int64), failed)
        old = self._utility.pop(team, None)
        if old is not None:
            new = tuple(np.where(kept, a, b).astype(b.dtype) for a, b in zip(old, new, strict=True))
        if (new[0] >= 0).any():
            self._utility[team] = new

    @staticmethod
    def _order_grid(order: Any, rounds: int, count: int) -> list[list[GoalOrder | None]]:
        """`order` as R x L orders; a shape that fits neither a single order, L orders nor R rows of L is an error."""
        if isinstance(order, GoalOrder):
            return [[order] * count for _ in range(rounds)]
        items = list(order)
        if len(items) == count and all(isinstance(o, GoalOrder) for o in items):
            return [list(items) for _ in range(rounds)]
        if any(isinstance(o, GoalOrder) for o in items):
            raise OrderError(f"orders must be one order, {count} orders or {rounds} rows of {count} orders")
        rows = [list(row) for row in items]
        if len(rows) != rounds or any(len(row) != count for row in rows):
            raise OrderError(f"orders must be one order, {count} orders or {rounds} rows of {count} orders")
        return rows

    def utility_done_seconds(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L: for each bot of `team`, the seconds from its utility order's arrival to the tick an item of the
        ordered kind that it threw went off in nav area Y, when that came within `UTILITY_DEADLINE`; NaN where the
        bot holds no utility order or the order is not done (`mapgen.sim.utilityorder`)."""
        rounds, count = self.config.rounds, len(self._team_players(team))
        if team not in self._utility:
            return np.full((rounds, count), np.nan)
        _, _, since, done, _ = self._utility[team]
        return np.where(done >= 0, (done - since) * TICK, np.nan)

    def utility_failed(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L: why each bot of `team` failed its utility order: `UTILITY_NO_KIT` when, at the order's arrival, it
        carried no item of the ordered kind or the stage has that kind off; `UTILITY_LATE` once `UTILITY_DEADLINE`
        passed without the order done; `UTILITY_NOT_FAILED` otherwise (done, still pending, or no utility order)."""
        if team not in self._utility:
            return np.full((self.config.rounds, len(self._team_players(team))), UTILITY_NOT_FAILED, np.int8)
        return self._utility[team][4].copy()

    def has_utility_order(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L: whether each bot of `team` holds a utility order."""
        if team not in self._utility:
            return np.zeros((self.config.rounds, len(self._team_players(team))), bool)
        return self._utility[team][0] >= 0

    def _watch_utility(self) -> None:
        """Mark each utility order whose item went off in Y within `UTILITY_DEADLINE` of its arrival, and each one
        still pending once that deadline has passed as late."""
        self._watch_utility_blasts()
        for kind, _, since, done, failed in self._utility.values():
            late = (done < 0) & (failed == UTILITY_NOT_FAILED) & (kind >= 0)
            failed[late & ((int(self.batch.tick) - since) * TICK > UTILITY_DEADLINE + 1e-6)] = UTILITY_LATE

    def _watch_utility_blasts(self) -> None:
        hook = next(
            (
                own
                for h, own in zip(self.batch.hooks, self.batch.hook_state, strict=True)
                if isinstance(h, JaxExplosives)
            ),
            None,
        )
        if hook is None:
            return
        for team, (kind, area, since, done, failed) in self._utility.items():
            players = self._team_players(team)
            went, tick = ordered_item_went_off(
                hook,
                np.asarray(self.batch.geometry.ids),
                len(self.batch.team),
                players,
                self.batch.area_ids[:, players],
                since,
                kind,
                area,
            )
            new = (
                went
                & (kind >= 0)
                & (done < 0)
                & (failed == UTILITY_NOT_FAILED)
                & ((tick - since) * TICK <= UTILITY_DEADLINE + 1e-6)
            )
            done[new] = tick[new]

    def order_urgency(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L: the urgency of the order each bot of `team` holds now, 0 where it holds no goal."""
        players = self._team_players(team)
        held = self._held.get(team) or [[None] * len(players) for _ in range(self.config.rounds)]
        return np.asarray(
            [[0.0 if h is None or h.order.kind is None else h.order.urgency for h in row] for row in held],
            np.float64,
        ).reshape(self.config.rounds, len(players))

    @functools.cached_property
    def _area_centers(self) -> dict[int, np.ndarray[Any, Any]]:
        return {int(a.id): np.asarray(a.center, np.float64) for a in self.sim_map.areas}

    @functools.cached_property
    def _nav_graph(self) -> Any:
        return self.sim_map.graph()

    def _order_reading(self, team: int, players: np.ndarray[Any, Any], position: Any) -> dict[str, Any]:
        rounds = self.config.rounds
        held = self._held.get(team) or [[None] * len(players) for _ in range(rounds)]
        rows = order_rows(
            held,
            np.asarray(position),
            self.batch.area_ids[:, players],
            self.time,
            centers=self._area_centers,
            graph=self._nav_graph,
        )
        return {n: to_device(v) for n, v in rows.items()}

    def known_items(self, team: int = LEARNER_TEAM) -> KnownItems:
        """The memory of the dropped items that `team`'s bots saw (`mapgen.sim.level1items`). Needs the contract
        switch. A decision (`set_action`) removes the slots still marked `not found`."""
        if not self.config.contract:
            raise Level1EnvError("the known items need the contract switch")
        if team not in self._known_items:
            class_rows, magazines = self._item_catalogue()
            self._known_items[team] = KnownItems(
                self.config.rounds,
                len(self._team_players(team)),
                class_rows,
                magazines,
                tuple(k if k in GRENADE_KINDS else None for k in self.explosives.kinds()),
                FILL_PRIOR,
            )
        return self._known_items[team]

    def _item_catalogue(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The class row (engagement class, then the played stats or zeros without them) and the magazine of each gun of
        the engagement's catalogue; empty without guns."""
        tables = self._engagement._guns
        if tables is None:
            return np.zeros((0, CLASS_WIDTH), np.float32), np.zeros(0, np.int32)
        rows = np.zeros((len(self._gun_weapons), CLASS_WIDTH), np.float32)
        rows[:, : len(ENGAGEMENT_CLASSES)] = self._gun_classes[:, None] == np.arange(len(ENGAGEMENT_CLASSES))
        if self._gun_stats is not None:
            rows[:, len(ENGAGEMENT_CLASSES) :] = self._gun_stats
        return rows, np.asarray(tables.magazine, np.int32)[: len(rows)]

    def _world_items(self) -> dict[str, np.ndarray[Any, Any]]:
        """The engagement's item state (`mapgen.sim.jaxdrops.initial_items`), R rows, on the host."""
        own = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        return {k: peek(own, k).copy() for k in own if k.startswith(ITEM)}

    def _feed_items(self, before: dict[str, np.ndarray[Any, Any]]) -> None:
        """Each team's item memory after one tick of drops: a bot that sees where an agent dropped items this tick
        (a death or a swap) gets them as a drop it saw (its own when it swapped), then every living bot sees the
        items in sight of its eye (`_sees_points`). Each bot counts the rounds it saw each agent fire since it last saw
        that agent reload, by the sight between players, for the fill of a gun it saw dropped."""
        after = self._world_items()
        items = ItemTables(*(after[ITEM + name] for name in ItemTables._fields))
        state = self.batch.state
        area, alive = peek(state, "area_index"), np.asarray(peek(state, "alive"), bool)
        positions = np.asarray(peek(state, "positions"), np.float64)
        lies = after[ITEM + "kind"] != FREE
        sees = self._sees_points(np.arange(area.shape[1]), after[ITEM + "pos"], after[ITEM + "area"], lies)
        # A bot sees the shots of the players it sees, and its own.
        watches = peek(state, "pair_sight") | np.eye(area.shape[1], dtype=bool)
        own = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        shots = np.asarray(peek(own, "gun_shots"), np.int64) if "gun_shots" in own else np.zeros(area.shape, np.int64)
        reloading = np.asarray(peek(state, "reloading"), bool) if "reloading" in state else np.zeros(area.shape, bool)
        fresh = (after[ITEM + "kind"] != FREE) & (
            (before[ITEM + "kind"] == FREE) | (after[ITEM + "pos"] != before[ITEM + "pos"]).any(axis=-1)
        )
        # The agent that dropped each new item stood at its position. One that came back to life elsewhere in this tick
        # is no longer near, and then no other one is taken for its owner.
        drops: dict[tuple[int, int], list[int]] = {}
        near: set[tuple[int, int]] = set()
        for r, n in np.argwhere(fresh).tolist():
            gap = ((positions[r] - after[ITEM + "pos"][r, n]) ** 2).sum(axis=-1)
            drops.setdefault((r, int(np.argmin(gap))), []).append(n)
            if gap.min() <= DROP_REACH**2:
                near.add((r, int(np.argmin(gap))))
        for team in (LEARNER_TEAM, OPPONENT_TEAM):
            players = self._team_players(team)
            if players.size == 0:
                continue
            memory = self.known_items(team)
            visible = sees[:, players] & alive[:, players, None]
            watch = watches[:, players] & alive[:, players, None]
            fired = self._seen_fired.setdefault(team, np.zeros(watch.shape, np.int64))
            fired += np.where(watch, shots[:, None, :], 0)
            fired[watch & reloading[:, None, :]] = 0
            for (r, dropper), dropped in sorted(drops.items()):
                for i, p in enumerate(players.tolist()):
                    # A bot knows what it dropped itself, wherever it looks.
                    own_drop = p == dropper and (r, dropper) in near
                    if visible[r, i, dropped[0]] or (own_drop and alive[r, p]):
                        where = after[ITEM + "pos"][r, dropped[0]]
                        memory.see_drop(
                            r,
                            i,
                            dropped,
                            items=items,
                            where=where,
                            now=self.time,
                            here=positions[r, p],
                            own=own_drop,
                            rounds_seen_fired=int(fired[r, i, dropper]),
                        )
            memory.see_items(items, visible, positions[:, players], self.time)
            self.repeated_pickups.saw_items(
                team, visible & (after[ITEM + "kind"] != FREE)[:, None, :], after[ITEM + "pos"]
            )

    def _item_reading(self, team: int, position: Any) -> dict[str, Any]:
        """The item slots of `team`'s bots. An item is in sight when the sight test of this tick (`_feed_items`, the
        only writer of a sighting's time) saw it."""
        memory = self.known_items(team)
        rows = memory.rows(np.asarray(position), self.time, memory.seen_since(self.time - TICK / 2))
        return {n: to_device(v) for n, v in rows.items()}

    def _team_players(self, team: int) -> np.ndarray[Any, Any]:
        return self._players if team == LEARNER_TEAM else np.flatnonzero(self.batch.team == OPPONENT_TEAM)

    def held_explosives(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L x the kinds of the stage's explosives (`ExplosiveFeatures.kinds`): the explosives each player of
        `team` carries, 0 where the stage has none."""
        state, players = self.batch.state, self._team_players(team)
        if "explosive_count" not in state:
            return np.zeros((self.config.rounds, len(players), len(self.explosives.kinds())), np.int32)
        return peek(state, "explosive_count")[:, players].astype(np.int32)

    def _held_input(self, team: int) -> np.ndarray[Any, Any]:
        """`held_explosives` as the network reads it: with the fire rows on, also a stage without fire has the columns
        of the fire kinds, all 0."""
        held = self.held_explosives(team)
        missing = len(EXPLOSIVE_KINDS) + len(FIRE_KINDS) - held.shape[-1]
        if not self.config.fire_rows or missing <= 0:
            return held
        return np.pad(held, [(0, 0), (0, 0), (0, missing)])

    def spare_loads(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L: the spares of the gun each player of `team` holds, in full loads (`jaxguns.spare_loads`)."""
        hook = self._engagement
        gun = self.batch.hook_state[self.batch.hooks.index(hook)]
        held = {n: jnp.asarray(peek(gun, "gun_" + n)) for n in ("kit", "mags")}
        return np.asarray(_round_spares(hook._guns, held))[:, self._team_players(team)]

    def magazine_capacity(self, team: int = LEARNER_TEAM) -> np.ndarray[Any, Any]:
        """R x L: the rounds a full gun holds for each player of `team` (0 without combat)."""
        players = self._team_players(team)
        if not self.config.combat:
            return np.zeros((self.config.rounds, len(players)), np.float32)
        hook = self._engagement
        gun = self.batch.hook_state[self.batch.hooks.index(hook)]
        tables = hook._guns
        assert tables is not None
        size = np.asarray(capacity(tables))
        return np.asarray(size[peek(gun, "gun_kit")[:, players]], np.float32)

    def _hear(self, tick: int, world: dict[str, Any]) -> None:
        """Log who hears the sounds made in this tick: the landings of `world` (`_grenade_world`), the firings and
        impacts of launcher rounds, the shouts, the deaths and the windows that broke."""
        assert self._sounds is not None
        assert self._landing_heard is not None
        landing = world["landed"] & (world["landed_tick"] == tick)
        level = np.full(landing.shape, grenades.LANDING_DB, np.float32)
        blocks = [grenades.Sounds(landing, world["where"], world["thrower"], level)]
        rounds = self._round_events()
        if rounds is not None:
            launcher = grenades.LAUNCHER_DB[self._grenade_hook()[0].launcher_entity]
            fired = rounds.fired & (rounds.fired_tick == tick)
            impact = rounds.impact & (rounds.impact_tick == tick)
            nobody = np.full(landing.shape, -1)
            blocks += [
                grenades.Sounds(fired, rounds.fired_where, world["thrower"], np.full_like(level, launcher)),
                grenades.Sounds(impact, rounds.impact_where, nobody, rounds.impact_db),
            ]
        if self._voice is not None:
            blocks.append(self._voice.sounds(tick))
            if self._history:
                last = self._history[-1]
                # A bot that is already back at its spawn died where it was before.
                back = peek(self.batch.state, "alive")[..., None]
                fell = np.where(back, last.positions, peek(self.batch.state, "positions"))
                blocks.append(death_sounds(self.death_counts > last.deaths, fell))
        if self.batch.breaking is not None:
            blocks.append(self._breaking_sounds(self.batch.breaking))
        state = self.batch.state
        heard = self._sounds.hear(
            grenades.joined(blocks),
            tick=tick,
            positions=peek(state, "positions"),
            alive=peek(state, "alive"),
            hearing=deafness.hearing(np, {k: peek(state, k) for k in deafness.KEYS if k in state}, tick),
        )
        self._landing_heard = np.where(landing[:, None, :], heard[..., : landing.shape[1]], self._landing_heard)

    def _breaking_sounds(self, table: Breakables) -> grenades.Sounds:
        """The windows that broke since the last call (`breakage.BREAK_DB`). Nobody is their maker: who breaks one hears
        it too. They are heard as far as footsteps are (`breakage.break_range`)."""
        now = peek(self.batch.state, "breaking_taken") >= np.asarray(table.health[0])
        before = self._broken if self._broken is not None else np.zeros_like(now)
        self._broken = now
        shape = now.shape
        return grenades.Sounds(
            made=now & ~before & np.asarray(table.window[0] & table.glass[0]),
            where=np.broadcast_to(np.asarray(table.centre[0]), (*shape, 3)),
            maker=np.full(shape, -1),
            level_db=np.full(shape, BREAK_DB, np.float32),
            reach=np.full(shape, break_range()),
        )

    def landings_heard(self, world: dict[str, Any]) -> np.ndarray[Any, Any]:
        """R x A x C: which living agent has a heard row of the landing of each grenade of `world`
        (`_grenade_world`), also when newer sounds took its slot in the observation."""
        assert self._landing_heard is not None
        now = world["landed"] & grenades.recent(world["landed_tick"], int(self.batch.tick))
        return np.asarray(self._landing_heard & now[:, None, :] & peek(self.batch.state, "alive")[:, :, None])

    def _speak(self, tick: int, world: dict[str, Any]) -> None:
        """Let the agents whose reload began, or whose grenade left the hand (`world` is `_grenade_world`), in this
        tick shout it."""
        assert self._voice is not None
        state = self.batch.state
        positions, alive = peek(state, "positions"), peek(state, "alive")
        self._voice.reload_state(peek(state, "reloading"), tick=tick, positions=positions, alive=alive)
        thrown = np.zeros(alive.shape, bool)
        rows, columns = np.nonzero(world["released"])
        thrown[rows, world["thrower"][rows, columns]] = True
        self._voice.speak(GRENADE, thrown, tick=tick, positions=positions, alive=alive)

    def gun_choices(self, team: int = LEARNER_TEAM) -> dict[str, Any]:
        """The `gun_modes`, `has_bipod`, `own_bipod_down`, `has_sights`, `own_sights`, `own_fire_mode`, `own_lights` and
        `can_prone` of `OwnState` for the players of `team`. Only a level 0 carries out a fire mode, a bipod, a prone or
        a sights order, so without one plugged in only the weapon's own mode is open, and the bot stays on its feet."""
        players = self._team_players(team)
        shape = (self.config.rounds, len(players))
        modes = np.zeros((*shape, 3), bool)
        modes[..., 0] = True
        held = down = aims = np.zeros(shape, bool)
        up = np.zeros(shape, np.float32)
        seen = np.zeros((*shape, MODE_FEATURES), np.float32)
        hook = self._level0_hook
        if hook is not None and team in hook.team_rows and self.config.combat:
            tables = self._engagement._guns
            assert tables is not None
            gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
            kit = peek(gun, "gun_kit")[:, players]
            start = np.asarray(tables.start_mode)
            modes[..., 1] = (np.asarray(tables.has_semi) & (start != SEMI))[kit]
            modes[..., 2] = ((np.asarray(tables.burst_rounds) > 0) & (start != BURST))[kit]
            seen = peek(self.batch.state, "mode_seen")[:, players]
            stance = hook.learners_now(self.batch.hook_state[0], team)["motor"].bipod_stance
            if stance is not None and hook.recoil_tables is not None:
                held = np.asarray(hook.recoil_tables.has_bipod)[kit]
                down = np.asarray(stance) >= 0
            if hook.sights:
                aims = np.asarray(self._engagement._sights_seconds)[kit, 0] > 0.0
                up = peek(self.batch.state, "sights")[:, players]
        return {
            "gun_modes": to_device(modes),
            "has_bipod": to_device(held),
            "own_bipod_down": to_device(down),
            "has_sights": to_device(aims),
            "own_sights": to_device(up),
            "own_fire_mode": to_device(seen),
            "own_lights": to_device(self._own_lights()[:, players]),
            "can_prone": to_device(np.full(shape, hook is not None)),
        }

    def _own_lights(self) -> np.ndarray[Any, Any]:
        """R x A x `weaponlights.OWN_FIELDS`."""
        light = np.array([a.light for a in self.batch.sim_map.areas], np.float32)
        dark = self.config.low_light or Darkness()
        return weaponlights.own_fields(self.batch.state, light, dark.full_light)

    def charge_choices(self, team: int, area_ids: np.ndarray[Any, Any]) -> dict[str, Any]:
        """The `own_charge`, `own_plant`, their positions and the `charge_reach` of `OwnState` for the players of
        `team`, whose area rows are `area_ids` (R x L x rows, -1 for none)."""
        players = self._team_players(team)
        own = self._grenade_hook()[1]
        lies = peek(own, "charge_state")[:, players] == LYING
        at = peek(self.batch.state, "positions")[:, players]
        gap = peek(own, "charge_at")[:, players] - at
        plants = peek(self.batch.state, "can_plant")[:, players]
        surface = peek(self.batch.state, "plant_point")[:, players] - at
        return {
            "own_charge": to_device(lies),
            "own_charge_position": to_device(np.where(lies[..., None], gap, 0.0).astype(np.float32)),
            "own_plant": to_device(plants),
            "own_plant_position": to_device(np.where(plants[..., None], surface, 0.0).astype(np.float32)),
            "charge_reach": self._reaches(team, area_ids, C4),
        }

    def _reaches(self, team: int, area_ids: np.ndarray[Any, Any], kind: int) -> Any:
        """R x L x (rows + 1): whether a throw of `kind` by each player of `team` reaches the area of each of its rows
        and, last, the weapon cache of the stage."""
        players = self._team_players(team)
        hook, state = self._grenade_hook()[0], self.batch.state
        prone = peek(state, "prone").astype(np.int64) if "prone" in state else 0 * peek(state, "area_index")
        lookup = np.asarray(hook.area_index)
        # Behind the area rows: the weapon cache of the stage.
        cache = np.broadcast_to(self._stage_cache()[1][:, None, None], (*area_ids.shape[:2], 1))
        area_ids = np.concatenate([area_ids, cache.astype(area_ids.dtype)], axis=-1)
        targets = lookup[np.clip(area_ids, 0, lookup.shape[0] - 1)]
        known = (area_ids >= 0) & (area_ids < lookup.shape[0]) & (targets >= 0)
        here = peek(state, "area_index")[:, players]
        return to_device(hook.reaches(kind, prone[:, players][..., None], here[..., None], targets) & known)

    def step(
        self, action: Action | None = None, opponent_action: Action | None = None, report: int = LEARNER_TEAM
    ) -> StepInfo:
        """Set the goals (when given) and play one decision step (10 Hz) of level 1 and level 0. The returned
        `StepInfo` is from the view of the team `report` (a seat-swapped learner reports for the opponents' team).
        `mapgen.sim.level1games.step_games` plays the same parts for many envs, with the device tick shared."""
        start = self.start_step(action, opponent_action)
        self.batch.mates_seen = None
        for _ in range(self.ticks_per_step):
            if self.done:
                break
            tick = self.tick_start()
            self.batch.step()
            self.tick_end(start, tick)
        return self.end_step(start, report, self._teammates_seen())

    def _teammates_seen(self) -> np.ndarray[Any, Any]:
        """R x A x A: who sees which teammate after this step's ticks, as they gave it, or from the state."""
        if self.batch.mates_seen is not None:
            return self.batch.mates_seen
        return np.asarray(self.mate_sight(self.batch.state, self.batch.tick))

    @property
    def ticks_per_step(self) -> int:
        """The batch ticks of one decision step."""
        return self._ticks

    def tick_reads(self) -> tuple[tuple[str, ...], dict[int, tuple[str, ...]]]:
        """The entries of the core state and, by index, of the hooks' states that the host reads after each tick
        (`JaxBatch.read_each_tick`)."""
        hooks, bots = self.batch.hooks, self.batch.hook_state[0]
        teams = [f".{team}" for team in self._tracks]
        mine = [f"perceived.{name}{team}" for name in TEAM_READS for team in teams]
        mine += [name for name in bots if name.startswith("steps.") and name.endswith(tuple(teams))]
        mine += [name for name in bots if name.startswith(tuple(f"state{team}." for team in teams))]
        if self._level0_hook is not None:
            mine += [name for team in self._tracks for name in self._level0_hook.learner_names(team)]
        reads = {
            0: ("perceived.view_yaw", *dict.fromkeys(mine)),
            hooks.index(self._memory): ("last_tick", "last_position"),
        }
        if self.config.combat:
            at = hooks.index(self._engagement)
            reads[at] = (*GUN_READS, *(name for name in self.batch.hook_state[at] if name.startswith(ITEM)))
        for hook, names in (
            (self._explosives, GRENADE_READS),
            (self._resupply, ("next_tick",)),
            (self._cache_health, ("left",)),
        ):
            if hook is not None and hook in hooks:
                reads[hooks.index(hook)] = names
        return CORE_READS, reads

    def start_step(self, action: Action | None, opponent_action: Action | None) -> StepStart:
        """The host part of `step` before its ticks: set the orders and read what the step's info compares with."""
        if action is not None:
            self.set_action(action)
        if opponent_action is not None:
            self.set_action(opponent_action, OPPONENT_TEAM)
        state = self.batch.state
        alive = peek(state, "alive").copy()
        health = peek(state, "health").copy()
        self.killers = np.full(alive.shape, -1, np.int32)
        if self.blast_watch is not None:
            self.blast_watch.decide()
        return StepStart(
            alive=alive,
            health=health,
            credit=np.zeros((2, *alive.shape), np.int64),
            died=np.zeros(alive.shape, bool),
            start=peek(state, "positions")[:, :, :2].copy(),
        )

    def tick_start(self) -> TickStart:
        """The host part of one tick before the device tick (`JaxBatch.step`); only while the env is not done."""
        kills, mates = self._credit_counts()
        return TickStart(self._before_tick(), kills, mates, self._world_items() if self._feeds_items else None)

    def tick_end(self, start: StepStart, tick: TickStart) -> None:
        """The host part of one tick after the device tick: feed its events, credit and kills to the step."""
        if self.blast_watch is not None:
            self.blast_watch.after_tick()
        tick_died = self._notice(tick.before)
        start.died[...] |= tick_died
        self._credit_tick(start.credit, tick.kills, tick.mates)
        self._log_killers(tick_died)
        if tick.items is not None:
            self._feed_items(tick.items)

    def end_step(self, start: StepStart, report: int, mate_sight: np.ndarray[Any, Any]) -> StepInfo:
        """The host part of `step` after its ticks: the `StepInfo` for the team `report`. `mate_sight` (R x A x A)
        is the batch's teammate sight at its tick (`JaxBatch.teammate_sight` for every round)."""
        alive, health, credit, died = start.alive, start.health, start.credit, start.died
        state = self.batch.state
        if self._utility:
            self._watch_utility()
        pickups = self._pickup_rows() if self.config.contract else {}
        if pickups:
            status = self._motor_hook.pickup_status(self.batch.hook_state[0])
            for team, rows in pickups.items():
                self.report_pickup_status(status[:, rows], team)
        if self.config.level0_state:
            moved = np.linalg.norm(peek(state, "positions")[:, :, :2] - start.start, axis=-1)
            # A bot that came back to life in this step did not run from where it died to its spawn.
            back = peek(state, "respawns") != self._history[-1].respawns
            moved = np.where(back, 0.0, moved)
            for team, track in self._tracks.items():
                mates = self._team_players(team)
                track.advance(self._orders[team], moved[:, mates], self.time, self._ticks * TICK, died[:, mates])
        self.death_counts += died
        self._record(mate_sight)
        mine = self.batch.team == report
        players = self._players if report == LEARNER_TEAM else np.flatnonzero(mine)
        learner_died = died[:, players]
        # A death takes the health the bot had left, so a bot hit for 60 and then killed loses 100 in all.
        drop = np.maximum(health - peek(self.batch.state, "health"), 0.0)[:, players]
        memory = self.batch.hook_state[self.batch.hooks.index(self._memory)]
        seen = peek(memory, "last_tick") == int(self.batch.tick)  # R x P x P: player i sees an enemy j now
        # The sight memory tracks enemies only, so teammate sight comes from the batch's own test.
        living = peek(self.batch.state, "alive")
        mate_sight = mate_sight & living[:, :, None] & living[:, None, :]
        foes = np.flatnonzero(~mine)
        return StepInfo(
            positions=peek(self.batch.state, "positions")[:, players].astype(np.float32),
            sees_mate=mate_sight[:, players][:, :, players],
            sees_enemy=seen[:, players][:, :, foes],
            dealt=(credit[0][:, players] * FULL_HEALTH).astype(np.float32),
            taken=np.where(learner_died, health[:, players], drop).astype(np.float32),
            to_teammates=(credit[1][:, players] * FULL_HEALTH).astype(np.float32),
            died=learner_died,
            alive=alive[:, players],
            kills=died[:, ~mine].sum(axis=1).astype(np.int32),
            deaths=died[:, mine].sum(axis=1).astype(np.int32),
            done=peek(self.batch.state, "round_over").copy(),
        )

    def _credit_counts(self) -> tuple[Any, Any]:
        """R x P: the enemies and the teammates each player's gunfire has killed so far (zeros without combat)."""
        zeros = np.zeros(peek(self.batch.state, "alive").shape, np.int64)
        if not self.config.combat:
            return zeros, zeros
        gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        return np.asarray(peek(gun, "kills"), np.int64), np.asarray(peek(gun, "team_kills"), np.int64)

    def _log_killers(self, died: Any) -> None:
        """Set `killers` (R x P) for the players that died in this tick (`died`, which counts a death that a respawn
        in the same tick followed): the enemy whose gunfire killed them, or the
        thrower of the command whose blast killed them; -1 for any other death."""
        if not self.config.combat:
            return
        new = np.asarray(died)
        gun = self.batch.hook_state[self.batch.hooks.index(self._engagement)]
        self.killers = np.where(new, peek(gun, "killer"), self.killers)
        blasts = self._command_state()
        if blasts is None:
            return
        victims, thrower = blasts
        team = np.asarray(self.batch.team)
        for r, c, p in zip(*np.nonzero(victims), strict=True):
            if new[r, p] and team[p] != team[thrower[r, c]]:
                self.killers[r, p] = thrower[r, c]

    def _command_state(self) -> tuple[Any, Any] | None:
        """R x C x P and R x C: who each explosive command's blast killed in the last tick, and its thrower (None
        without throws)."""
        for hook, own in zip(self.batch.hooks, self.batch.hook_state, strict=True):
            if isinstance(hook, JaxExplosives):
                return peek(own, "command_victims").copy(), peek(own, "command_agent")
        return None

    def _credit_tick(self, credit: Any, kills: Any, mates: Any) -> None:
        """Add this tick's kills to `credit` (enemy kills, teammate kills; each R x P) by the player that made them:
        the shooter for gunfire, and for a blast the thrower of the command whose blast killed (the explosives
        hook records the victims of each command). Killing oneself is no teammate kill."""
        now_kills, now_mates = self._credit_counts()
        credit[0] += now_kills - kills
        credit[1] += now_mates - mates
        blasts = self._command_state()
        if blasts is None:
            return
        victims, thrower = blasts
        team = self.batch.team
        same = team[None, None, :] == team[thrower][:, :, None]
        not_self = np.arange(team.size)[None, None, :] != thrower[:, :, None]
        rows = np.broadcast_to(np.arange(thrower.shape[0])[:, None], thrower.shape)
        np.add.at(credit[0], (rows, thrower), (victims & ~same).sum(axis=2))
        np.add.at(credit[1], (rows, thrower), (victims & same & not_self).sum(axis=2))

    def play(self, policy: Callable[[Observation], Action] | None, seconds: float | None = None) -> None:
        """Step until the rounds end or `seconds` of game time have passed."""
        limit = np.inf if seconds is None else self.time + seconds
        while not self.done and self.time < limit - 1e-6:
            self.step(None if policy is None else policy(self.observation()))


def level1_envs(
    sources: Mapping[str, RegionSource],
    config: Level1Config,
    seed: int,
    *,
    count: int,
    holdout: bool = False,
    held_out: tuple[str, ...] | None = None,
    min_height_span: float = 0.0,
    level0: Level0Plug | None = None,
    rays: int = 0,
) -> list[Level1Env]:
    """One environment for each of `count` sampled regions. Regions of the held-out maps are played only when
    `holdout` is set, and then only those. A `level0` plays the commanded teams through the motor, with a ray ring of
    `rays` cast on the region's hull field (`mapgen.sim.level0tables.region_world`)."""
    regions: tuple[Region, ...] = sample_regions(
        sources, count, seed, holdout=holdout, held_out=held_out, min_height_span=min_height_span
    )
    features = config.stage.features
    throws = any(replace(features.explosives, flash=features.flash).enabled())
    envs = []
    for i, r in enumerate(regions):
        source = sources[r.map_name]
        sim = region_world(r, source)
        mesh = source.mesh or CollisionMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        envs.append(
            Level1Env(
                sim,
                config,
                seed + i,
                explosive_tables=build_tables(sim, mesh) if throws else None,
                level0=level0,
                rays=rays,
            )
        )
    return envs


__all__ = [
    "KNOB_NAMES",
    "KNOB_RANGES",
    "LEARNER_TEAM",
    "OPPONENT_TEAM",
    "ROUTE_WIDTH",
    "SCRIPTED_URGENCY",
    "SETTING_NAMES",
    "URGENCIES",
    "UTILITY_LATE",
    "UTILITY_NOT_FAILED",
    "UTILITY_NO_KIT",
    "Action",
    "HeadOrders",
    "Knowledge",
    "Level0",
    "Level0Plug",
    "Level1Config",
    "Level1Env",
    "Level1EnvError",
    "Level1Episode",
    "MapKnowledge",
    "Memory",
    "Observation",
    "OwnState",
    "Perception",
    "StepInfo",
    "StepStart",
    "TeamChannels",
    "TickStart",
    "carry_out_throw",
    "draw_knobs",
    "frozen_level0",
    "knobs_at",
    "learned_level0",
    "level1_envs",
    "no_action",
    "no_orders",
    "observe",
    "sample_episode",
    "scripted_commands",
    "scripted_level0",
]
