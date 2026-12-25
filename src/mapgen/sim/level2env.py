"""The level-2 training environment: a team commander gives orders about once a game second, and the
level-1 skills and level 0 play them in between.

`Level2Env` is a batch of rounds (episodes) of one stock simulator map on the JAX core. The learner is the
attackers' commander. Each re-plan it sees the team (`CommanderObs`: time, stage, who is alive and where, who
sees an enemy, the objective, and the episode's inputs) and gives one `Orders` row per attacker. Between
re-plans the level-1 skills (`mapgen.sim.jaxskills`, the scripted ones now, a frozen checkpoint later) turn
each bot's goal into level-1 intents at every decision step, and level 0 (`mapgen.sim.jaxmotor`) plays them.
The defenders are the scripted layered policy: the fixed benchmark the commander plays against.

The order encoding is the level contract (`docs/design/level-contract.md`), played by `contract_goals_of`. An order
is one row per bot: a group, a goal area *X*, a route (or none: the shortest walk), a goal kind, an urgency, an
optional watch, a start delay and an optional group to synchronise with, and a utility (smoke or an explosive,
thrown at a utility area; masked off unless the stage's explosives switch for that kind is on and the bot carries
one). `mapgen.sim.level2orders` turns delays and syncs into start times when orders change; a synced bot
arrives with the group it names by the walk table's travel times, give or take the `sync_jitter` knob.
Nothing named a tactic exists: flanks and splits are what a policy makes of the orders of several bots.

The reward (`step`) is outcomes only and zero-sum: objectives taken, objectives kept through their counterattack,
the round won, enemy lives taken and own lives lost. No term names an order, a route or a place.

What an episode samples (`sample_episode`, from the seed, one draw for the rounds of one environment):
each agent's skill (its reaction time, aim error, tracking lag and turn speed, `mapgen.sim.level1env.knobs_at`), the
team skill composition, the server settings (`mapgen.sim.settings.sample_settings`) and the commander knobs
(`CommanderKnobs`). All of them are in `CommanderObs`, so a policy can adapt to them. The re-plan interval, the
group limit and the number of routes considered change what happens; the other commander knobs are inputs
only until a commander that uses them exists.

`scripted_commander` is the scripted attackers' commander (`mapgen.sim.routes.ScriptedParams`) as a
`CommanderPolicy`, as the benchmark. It is a function of the observation alone.

Training is not here; the exam is `mapgen.sim.level2exam`.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import (
    breakage,
    habits,
    kit_device,
    kit_draw,
    kit_sampler,
    kit_table,
    kit_values,
    level2held,
    level2lower,
    live_classes,
    supply,
    weapon_stats,
)
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.cacheattack import (
    THROWN_KINDS,
    cache_aim,
    cache_plan,
    cache_reach,
    goes_on,
    resupply_areas,
    shelter_areas,
    stands_near,
)
from mapgen.sim.chargeuse import ChargeTables, charge_tables, leave_and_trigger
from mapgen.sim.climbs import ClimbFeatures
from mapgen.sim.constants import TICK
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.explosive_use import ALL_KINDS, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables, explosive_facts
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.guns import Gun
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import (
    IGNORED_GOALS,
    DeviceState,
    JaxBatch,
    JaxCheckpointRules,
    JaxEngagement,
    JaxPolicies,
    JaxTeam,
    device_tree,
    peek,
)
from mapgen.sim.jaxbullets import once, share
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxkits import JaxKitChange, JaxKits
from mapgen.sim.jaxlayered import (
    LayeredParams,
    LayeredState,
    layered_defenders,
    layered_params,
)
from mapgen.sim.jaxmotor import SLACK, IntentArrays, scripted_command
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxrestricted import JaxRestrictedArea
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.jaxscripted import (
    AttackTables,
    attack_tables,
    choice_tables,
    defend_state,
    defend_tables,
    pick_weighted,
)
from mapgen.sim.jaxskills import (
    FALL_BACK,
    FOLLOW_ROUTE,
    HOLD_ANGLE,
    MOVE_TO,
    NO_GOAL,
    Goals,
    SkillState,
    no_goals,
    skill_state,
    skills,
)
from mapgen.sim.jaxstock import (
    SettingsChoice,
    named_areas,
    stock_defenders,
    stock_params,
    stock_state,
    stock_tables,
)
from mapgen.sim.joined import rows_of, whole
from mapgen.sim.jumplinks import without_jumps
from mapgen.sim.kit_draw import Pool
from mapgen.sim.kit_items import Shop, live
from mapgen.sim.kit_table import KitTable
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, defender_weapons, insurgent_vest, kit_guns
from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD
from mapgen.sim.level0hook import (
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_POINT,
    Level0Hook,
    latency_steps,
    rooms_of,
)
from mapgen.sim.level0loadout import ARMOUR_CLASSES, ARMOUR_ITEMS
from mapgen.sim.level0order import ORDER_LATENCY
from mapgen.sim.level1env import (
    ARMOUR_FACTORS,
    LEARNER_TEAM,
    OPPONENT_TEAM,
    Level1Env,
    OuterRounds,
    carry_out_throw,
    gun_names,
    idle_skill_intents,
    knobs_at,
    learned_hook,
    left_to_level0,
)
from mapgen.sim.level2memory import MEMBER_SCORES, SCORE_READ, Commanded, Level2Memory, score_reward
from mapgen.sim.level2orders import CONTRACT_FIELDS, Orders, OrderTables, no_orders, order_fields, ordered_of
from mapgen.sim.level2reports import CHARGE_LIES, KitClasses, ticks_back
from mapgen.sim.loadout import engagement_class
from mapgen.sim.map import SimMap, sim_cache_dir
from mapgen.sim.mapshare import MapGroup, by_map, filled_up, join_maps, room
from mapgen.sim.ordercontract import (
    CHARGE_DEADLINE,
    GOAL_HOLD,
    GOAL_KINDS,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NONE,
    GOAL_TAKE,
    URGENCIES,
    UTILITY_C4,
    UTILITY_DEADLINE,
    UTILITY_NONE,
    UTILITY_STATUS_PENDING,
)
from mapgen.sim.policy import DECISION_STEP, ENGAGEMENT_CLASSES, TeamObservations
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import (
    EXAM_LOW_LIGHT,
    LOW_LIGHT,
    OWNER_SERVER,
    SETTING_NAMES,
    STOCK_FIELDS,
    Darkness,
    GameSettings,
    Level0Knobs,
    sample_settings,
    setting_inputs,
    setting_values,
)
from mapgen.sim.sidebyside import Playing, play_alone
from mapgen.sim.simdevice import on_sim_device
from mapgen.sim.skill_params import SkillParams
from mapgen.sim.spawnplaces import spawning
from mapgen.sim.throwcache import saved_tables
from mapgen.sim.thrown import default_definitions
from mapgen.sim.walks import WalkGraph, seconds_to, walk_graph
from mapgen.sim.weapon_stats import KIT_WIDTH

if TYPE_CHECKING:
    from mapgen.sim.level2commanders import KitSide

# What each agent carries in a stage with explosives: the one fixed kit.
# A kind that the stage has off is left out.
DEFAULT_KIT: Final = (("frag", 1), ("smoke", 1), ("launcher", 1), ("fire", 1), ("flash", 1), ("c4", 1))

# The level-2 stages of the curriculum. Each turns on only what it teaches.
# Doors and glass as level 1 has them: no route goes through a pane or a door that no player opens, and a door that a
# player opens costs its measured time.
_DOORS: Final = DoorFeatures(doors=True, glass_blocks=True)
# The ladders and the low surfaces that the nav mesh leaves out, as level 1 has them.
_CLIMBS: Final = ClimbFeatures(ladders=True, surfaces=True)
# Only the attackers' explosives and fires destroy a cache, so every stage with one plays them.
_EXPLOSIVES: Final = ExplosiveFeatures(frag=True, smoke=True, launcher=True, fire=True, fuse_timing=True, c4=True)
_TAUGHT: Final = (
    CurriculumStage(
        "level2-many-v-many-respawns",
        Features(respawns=True, counterattacks=False, objectives="none", drops=True, doors=_DOORS, climbs=_CLIMBS),
    ),
    CurriculumStage(
        "level2-one-checkpoint",
        Features(
            respawns=True,
            counterattacks=False,
            objectives="capture",
            stages=1,
            drops=True,
            doors=_DOORS,
            climbs=_CLIMBS,
        ),
    ),
    CurriculumStage(
        "level2-several-checkpoints",
        Features(respawns=True, counterattacks=False, objectives="capture", drops=True, doors=_DOORS, climbs=_CLIMBS),
    ),
    CurriculumStage(
        "level2-caches",
        Features(
            respawns=True,
            counterattacks=False,
            objectives="cache",
            drops=True,
            doors=_DOORS,
            climbs=_CLIMBS,
            explosives=_EXPLOSIVES,
            flash=True,
        ),
    ),
    CurriculumStage(
        "level2-counterattacks",
        Features(
            respawns=True,
            counterattacks=True,
            objectives="all",
            drops=True,
            doors=_DOORS,
            climbs=_CLIMBS,
            explosives=_EXPLOSIVES,
            flash=True,
        ),
    ),
)
# The last stage: the commander also picks the class and the kit of each of its bots (`Level2Config.choose_kits`).
# Before it, every kit is drawn.
KIT_STAGE: Final = "level2-kits"
LEVEL2_STAGES: Final = (*_TAUGHT, replace(_TAUGHT[-1], name=KIT_STAGE))

COMPOSITIONS: Final = ("all_low", "all_high", "mixed", "strong_attackers", "strong_defenders")
# Seconds of play between two commander calls at the shortest re-plan interval.
COMMANDER_STEP: Final = 1.0
# What a commander's decision reads of the core state.
CORE_READ: Final = (
    "area_index",
    "counterattack",
    "kit_row",
    "objective_progress",
    "round_over",
    "stage",
)
Side = Literal["attack", "defend"]
SIDES: Final[tuple[Side, ...]] = ("attack", "defend")
# The most groups a commander forms; the per-group credit has this many columns.
MAX_GROUPS: Final = 8


def _vests(weapons: Sequence[str], attackers: int) -> list[str]:
    """The vest each bot wears: the first `attackers` play security, the others are insurgents."""
    return [SECURITY_VEST if k < attackers else insurgent_vest(w) for k, w in enumerate(weapons)]


class Level2EnvError(ValueError):
    """A configuration the environment cannot run."""


@dataclass(frozen=True)
class CommanderKnobs:
    """The commander's difficulty settings, sampled per episode and given to the policy as inputs."""

    replan_interval: float = 1.0  # seconds between decisions
    latency: float = 0.0  # seconds an order arrives late
    report_delay: float = 0.0  # age of the picture, seconds
    report_drop: float = 0.0  # chance a report is lost
    history: float = 30.0  # seconds after which it forgets where an enemy was seen
    adapts: float = 0.0  # 1 when it adapts to the opponent's patterns within a round
    temperature: float = 0.0  # decision noise
    sync_jitter: float = 0.0  # timing jitter on coordinated orders, seconds
    max_groups: float = 4.0  # 1 means everyone together
    sync: float = 1.0  # 1 when synchronised orders are available
    routes_considered: float = 4.0

    def vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in KNOB_NAMES]


KNOB_NAMES: Final = tuple(f for f in CommanderKnobs.__dataclass_fields__)
# name -> (lowest, highest) sampled uniformly per episode; a name that is 0 or 1 in the range is a switch.
KNOB_RANGES: Final[dict[str, tuple[float, float]]] = {
    "replan_interval": (1.0, 10.0),
    "latency": (0.0, 3.0),
    "report_delay": (0.0, 5.0),
    "report_drop": (0.0, 0.3),
    "history": (5.0, 60.0),
    "adapts": (0.0, 1.0),
    "temperature": (0.0, 1.0),
    "sync_jitter": (0.0, 2.0),
    "max_groups": (1.0, 4.0),
    "sync": (0.0, 1.0),
    "routes_considered": (1.0, 4.0),
}
_WHOLE_KNOBS: Final = ("max_groups", "routes_considered", "adapts", "sync")


@dataclass(frozen=True)
class RewardWeights:
    """Outcome rewards of the attackers (the defenders get the opposite): an objective taken, the round won,
    an enemy life taken or an own life lost (from any cause, friendly fire included)."""

    objective: float = 1.0
    win: float = 3.0
    life: float = 0.05
    kept: float = 1.0  # an objective held through its counterattack


class StepReward(NamedTuple):
    """The reward of one commander step, per round (R). The sides are zero-sum: `defend` is `-attack`."""

    attack: Any
    defend: Any

    def of(self, side: Side) -> Any:
        """The reward of the commander of `side`."""
        return self.attack if side == "attack" else self.defend


class MemberCredit(NamedTuple):
    """What each agent's own actions did in the last step (R x A, every agent, attackers first): enemy lives
    its gunfire took, its own lives lost (0 or 1, from any cause) and the objectives it took (it stood in the
    objective's zone when the objective fell)."""

    kills: Any
    lost: Any
    objectives: Any


def weapon_armour_classes(weapon: str, doc: Mapping[str, object] | None = None) -> list[int]:
    """The armour class (an index into `ARMOUR_CLASSES`) of each stock class, by template name, whose primary is
    `weapon`. A weapon that no class has as its primary has no armour: ``[none]``."""
    doc = kit_values.load() if doc is None else doc
    classes = doc["classes"]
    assert isinstance(classes, Mapping)
    found: list[int] = []
    for name in sorted(classes):
        if classes[name]["primary"] != weapon:
            continue
        # The theater names the gear per team (`sec_light_armor`, `ins_heavy_armor`); the class is the suffix.
        gear = {str(e["name"]).split("_", 1)[-1] for e in classes[name]["buy_order"] if e["kind"] == "gear"}
        worn = [i for i, item in enumerate(ARMOUR_ITEMS) if item.split("_", 1)[-1] in gear and item != "none"]
        found.append(worn[0] if worn else ARMOUR_CLASSES.index("none"))
    return found or [ARMOUR_CLASSES.index("none")]


def draw_armour_classes(weapons: Sequence[str], seed: int, rounds: int) -> np.ndarray[Any, Any]:
    """R x A: for each episode, each bot's armour class, drawn from the seed among the classes of its weapon."""
    doc = kit_values.load()
    options = [weapon_armour_classes(w, doc) for w in weapons]
    rng = np.random.default_rng(np.random.SeedSequence([seed, 6]))
    pick = rng.integers(0, np.iinfo(np.int32).max, (rounds, len(weapons)))
    return np.asarray([[options[a][pick[r, a] % len(options[a])] for a in range(len(weapons))] for r in range(rounds)])


@dataclass(frozen=True)
class Level2Config:
    """The configuration of a level-2 environment."""

    stage: CurriculumStage = LEVEL2_STAGES[2]
    attackers: int = 6
    defenders: int = 6
    # The fewest and the most defenders of a round, each round drawing its own count; `defenders` is then how many
    # the arrays hold and is at least the most. A defender that a round plays without counts as dead for the whole
    # round. None plays all of `defenders`.
    defender_range: tuple[int, int] | None = None
    # The share of the rounds that draw the most of `defender_range`; the others draw evenly from the counts under it.
    most_defenders_share: float = 0.5
    rounds: int = 4
    time_limit: float | None = None
    # The settings the stages' switches start from: the owner server's.
    settings: GameSettings = OWNER_SERVER
    knob_ranges: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(KNOB_RANGES))
    scripted: ScriptedParams = DEFAULT_PARAMS
    kit: tuple[tuple[str, int], ...] = DEFAULT_KIT
    reward: RewardWeights = field(default_factory=RewardWeights)
    # The side the learner commands. The other side's commander is given to `step` by the caller; with none
    # (and `opponent_commanded` off) the defenders are the scripted layered policy.
    learner: Side = "attack"
    opponent_commanded: bool = False
    # The uncommanded defenders are the stock-defender policy, not the layered scripted defenders.
    # Only for an attack learner against defenders no commander leads.
    stock_defenders: bool = False
    # The bots of both teams raise their sights (`Level1Config.sights`). Off: only the kick of the stock bots is the one
    # with their sights up.
    sights: bool = False
    # Which settings those stock bots have: our servers' (exams), the game's, our servers' with the bot settings of
    # their respawn plugin (`plugin`), a draw between the game's and the plugin's (`drawn`, training), or a recorded
    # server's (`mapgen.sim.recorded`).
    stock_settings: SettingsChoice | tuple[tuple[str, float], ...] = "server"
    # The commander also hears of the recent fire its bots perceived (`CommanderObs.sound_place`). Off leaves these
    # inputs of the network at 0.
    recent_fire: bool = True
    # The jump (`mapgen.sim.jumping`): every bot can jump, the scripted ones do where only a jump passes, and the routes
    # use those links. The loader of the map opens them (`mapgen.sim.jumplinks`). Off: the links are closed and nothing
    # changes.
    jumping: bool = False
    # Low light hides a target in a dark area (`mapgen.sim.settings.Darkness`); None gives none.
    low_light: Darkness | None = LOW_LIGHT
    # The commander also reads the kit block of each of its bots (`CommanderObs.kit`, `mapgen.sim.weapon_stats`),
    # with only the columns the simulator plays filled.
    kit_stats: bool = False
    # The armour switch: each bot wears an armour class drawn for each episode from the seed, among the
    # stock classes whose primary is the bot's weapon (`weapon_armour_classes`). The class scales the damage the bot
    # takes and fills the armour of its `kit` report. Off, no bot wears armour.
    armour_classes: bool = False
    # On: every life of every bot plays a kit drawn from the live theater's classes (`mapgen.sim.kit_table.plan`), with
    # its guns, explosives and armour, in place of the fixed guns, `kit` and `armour_classes`. Both teams draw from one
    # pool with the same supply points. Stock defenders have the measured kits of the server's own bots.
    drawn_kits: bool = False
    # The supply points of both teams in every round, as an exam fixes them. None: each round draws its own.
    kit_budget: int | None = None
    # A commander that has a policy for kits (`mapgen.sim.level2kits.KitCommander`) picks the class and the kit of each
    # bot of its side, within the supply points of the round. Every other side keeps the drawn kits.
    choose_kits: bool = False
    # The frozen lower levels the commanded bots play: each scripted, or a checkpoint by path and sha256. None: the
    # scripted skills over the scripted level 0. Both commanded sides play the same ones. A side no
    # commander leads, the stock bots included, keeps its own policy over the scripted level 0.
    lower: level2lower.Lower | None = None
    # The fewest guns and kits of the kit tables (`kit_table.padded`). A compiled step belongs to the shapes of its
    # inputs, so tables of one size for every seed let all environments of a kind share their steps. No bot plays a
    # row that only fills a table.
    kit_rows: tuple[int, int] = (1, 1)
    # How many sets of drawn kits the environments of a process share: the kits, budgets and classes of a round
    # come from the seed modulo this, all else from the seed. 0: every seed draws its own. The host draws a set once.
    kit_sets: int = 0
    # On: the kits are drawn on the device (`mapgen.sim.kit_sampler.plan`), one for every life, over the gun catalogue
    # of the theater. Off: the host draws them (`kit_table.plan`). The shares are the same, the draws are not. Not over
    # learned lower levels: a learned level 0 feels a foregrip, and guns that differ only in it share a catalogue row.
    device_kits: bool = False

    @property
    def learned_below(self) -> bool:
        """Whether the commanded bots play a learned lower level."""
        return self.lower is not None

    def __post_init__(self) -> None:
        if self.learner not in SIDES:
            raise Level2EnvError(f"learner must be one of {list(SIDES)}")
        if self.stock_defenders and (self.learner != "attack" or self.opponent_commanded):
            raise Level2EnvError("stock defenders are an uncommanded opponent of the attack learner")
        if self.attackers < 1 or self.defenders < 1 or self.rounds < 1:
            raise Level2EnvError("attackers, defenders and rounds must each be at least 1")
        if self.drawn_kits and self.armour_classes:
            raise Level2EnvError("a drawn kit has its own armour: turn armour_classes off")
        if self.device_kits and self.learned_below:
            raise Level2EnvError("the kits of learned lower levels are drawn on the host (device_kits)")
        if self.kit_budget is not None and (not self.drawn_kits or self.kit_budget < 0):
            raise Level2EnvError("kit_budget needs the drawn kits and must be at least 0")
        if (
            self.defender_range is not None
            and not 1 <= self.defender_range[0] <= self.defender_range[1] <= self.defenders
        ):
            raise Level2EnvError("defender_range must be (fewest, most), from 1 up to `defenders`")
        if not 0.0 <= self.most_defenders_share <= 1.0:
            raise Level2EnvError("most_defenders_share is a share, from 0 to 1")
        if self.choose_kits and not (self.drawn_kits and any(self.stage.features.explosives.enabled())):
            raise Level2EnvError("choose_kits needs the drawn kits and a stage with explosives")
        if self.choose_kits and self.learned_below:
            # A catalogue row stands for every set that plays the same gun: its names have no optics
            # (`kit_catalogue.ROW_SLOTS`), and their recoil upgrades are those of one such set. A learned level reads
            # its recoil and gun inputs off the row, so it would read those of another gun.
            raise Level2EnvError(
                "choose_kits does not play over learned lower levels yet: turn it off. Before this check goes, every "
                "reader of a gun must take the underbarrel and the optics from the bot's own codes, also of a gun "
                "picked up"
            )
        if sorted(self.knob_ranges) != sorted(KNOB_NAMES):
            raise Level2EnvError(f"knob_ranges must name exactly {list(KNOB_NAMES)}")


@dataclass(frozen=True)
class Episode:
    """What one reset sampled: the inputs of the policies."""

    composition: str
    skill: tuple[float, ...]  # per agent, attackers first
    settings: GameSettings
    knobs: CommanderKnobs
    # The strength of low light in every round (`Darkness`). None, which training gives: each round draws its own.
    low_light: float | None = EXAM_LOW_LIGHT
    # The knobs of each agent, in the order of `skill`, set by hand. None: those of its `skill` (`knobs_at`). The
    # commander sees `skill` in both cases.
    bot_knobs: tuple[Level0Knobs, ...] | None = None

    def __post_init__(self) -> None:
        if self.bot_knobs is not None and len(self.bot_knobs) != len(self.skill):
            raise Level2EnvError(f"bot_knobs needs {len(self.skill)} bots, not {len(self.bot_knobs)}")

    def knobs_of_bots(self) -> tuple[Level0Knobs, ...]:
        """The skill knobs that each agent plays with."""
        return tuple(knobs_at(s) for s in self.skill) if self.bot_knobs is None else self.bot_knobs


def sample_episode(config: Level2Config, seed: int) -> Episode:
    """The skills, composition, server settings and commander knobs of an episode: the same for the same seed."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    composition = str(rng.choice(COMPOSITIONS))
    count = config.attackers + config.defenders
    levels = rng.choice([0.0, 0.5, 1.0], size=count)
    low, high = 0.0, 1.0
    skill = {
        "all_low": np.full(count, low),
        "all_high": np.full(count, high),
        "mixed": levels,
        "strong_attackers": np.r_[np.full(config.attackers, high), np.full(config.defenders, low)],
        "strong_defenders": np.r_[np.full(config.attackers, low), np.full(config.defenders, high)],
    }[composition]
    # A configuration without counterattacks has none in any episode, whatever the draw.
    settings = sample_settings(int(rng.integers(2**31 - 1)), config.settings)
    if config.settings.counterattack_disable:
        settings = replace(settings, counterattack_disable=True)
    drawn: dict[str, float] = {}
    for name in KNOB_NAMES:
        lowest, highest = config.knob_ranges[name]
        value = float(rng.uniform(lowest, highest))
        drawn[name] = float(round(value)) if name in _WHOLE_KNOBS else value
    return Episode(composition, tuple(float(s) for s in skill), settings, CommanderKnobs(**drawn), low_light=None)


def played_stock_params(choice: SettingsChoice | tuple[tuple[str, float], ...], played: GameSettings) -> Any:
    """The `StockParams` of an episode: what the server's settings `played` hold of them, which the models read,
    stands for every round. A recording's own values (a tuple) stay as they are."""
    if not isinstance(choice, str):
        return stock_params(choice)
    return stock_params(choice, **{n.removeprefix("stock_"): getattr(played, n) for n in STOCK_FIELDS})


def draw_defenders(config: Level2Config, seed: int) -> tuple[int, ...] | None:
    """How many defenders each round plays with, or None to play them all: the most of `defender_range` in
    `most_defenders_share` of the rounds, else evenly one of the counts under it."""
    if config.defender_range is None:
        return None
    low, high = config.defender_range
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    # Two draws for each round in turn, so that a round's count does not depend on how many rounds follow it.
    share, under = rng.random((config.rounds, 2)).T
    counts = np.where(share < config.most_defenders_share, high, low + (under * (high - low)).astype(int))
    return tuple(int(n) for n in counts)


def reaction_of(skill: float) -> float:
    """The reaction time of a bot of that skill (0, the worst, to 1, the best), seconds."""
    return knobs_at(skill).reaction_time


class AreaCenters(NamedTuple):
    """The map's nav area ids (ascending) and the centre of each."""

    ids: Any
    centers: Any


def area_centers(sim_map: SimMap) -> AreaCenters:
    areas = sorted(sim_map.areas, key=lambda a: a.id)
    return AreaCenters(
        jnp.asarray([a.id for a in areas], jnp.int32), jnp.asarray([a.center for a in areas], jnp.float32)
    )


def _center(where: AreaCenters, area: Any) -> Any:
    ids = whole(where.ids, np.iinfo(np.int32).max)
    # A search in a loop costs the GPU several starts of a program for each of its 12 turns, in every tick.
    i = jnp.clip(jnp.searchsorted(ids, area, method="scan_unrolled"), 0, ids.shape[0] - 1)
    return jnp.where((ids[i] == area)[..., None], where.centers[i], jnp.nan)


def _outside(where: AreaCenters, area: Any) -> Any:
    """The area a leave of each `area` (P ids) goes to: the nearest other area of the map, by centre; -1 for none."""
    ids = whole(where.ids, np.iinfo(np.int32).max)
    gap = jnp.linalg.norm(whole(where.centers, jnp.nan)[None, :, :] - _center(where, area)[:, None, :], axis=-1)
    gap = jnp.where(jnp.isnan(gap) | (ids[None, :] == area[:, None]), jnp.inf, gap)
    return jnp.where(jnp.isfinite(gap).any(axis=1), ids[jnp.argmin(gap, axis=1)], -1)


def watch_points(orders: Orders, where: AreaCenters, team: Orders | None = None) -> tuple[Any, Any]:
    """What each bot of one round's contract orders watches (P x 3) and whether it watches anything (P). `team` are
    the orders a watched group is read from (default: `orders`).

    A watch names a group (the centre of the goal area of that group's first ordered bot) or else an area (its
    centre). There is no default: a bot whose watch names nothing, a group with no ordered bot that has a goal
    area, or an area the map lacks, watches nothing and its point is zeros."""
    team = orders if team is None else team
    goal_at = _center(where, team.area)
    has_goal = ordered_of(team) & (team.area >= 0) & ~jnp.isnan(goal_at).any(axis=-1)
    named = (
        has_goal[None, :] & (team.group[None, :] == orders.watch_group[:, None]) & (orders.watch_group >= 0)[:, None]
    )
    by_group = goal_at[jnp.argmax(named, axis=1)]
    by_area = _center(where, orders.watch_area)
    area_known = (orders.watch_area >= 0) & ~jnp.isnan(by_area).any(axis=-1)
    use_group = orders.watch_group >= 0
    has_watch = jnp.where(use_group, named.any(axis=1), area_known)
    point = jnp.where(use_group[:, None], by_group, by_area)
    return jnp.where(has_watch[:, None], point, 0.0).astype(jnp.float32), has_watch


def contract_goals_of(  # noqa: PLR0917
    orders: Orders,
    tables: AttackTables,
    looks: Any,
    where: AreaCenters,
    stage: Any,
    width: int,
    team: Orders | None = None,
) -> Goals:
    """The level-1 goals of one round's contract orders, played by the scripted level-1 stand-in. `stage` is the stage
    the orders are of: one index, or one for each bot. `team` are the orders a watched group is read from.

    Move is `MOVE_TO` X. Take is `FOLLOW_ROUTE` on the order's route, or with no route on X alone (the shortest
    path), so a bot that takes X fights on its way either way. Hold is `HOLD_ANGLE` at X itself, looking at the watch
    point when the order has one, else at the stage's default look. Leave is `FALL_BACK` to the area nearest X that is
    not X. No goal clears a room, no hold spreads over nearby areas, and no watch is filled in when the order names
    none. The urgency is not read: the stand-in ignores it."""
    players = orders.goal_kind.shape[0]
    routes = tables.waypoints.shape[1]
    route = jnp.clip(orders.route, 0, routes - 1)
    count = jnp.where((orders.route >= 0) & (orders.route < routes), tables.lengths[stage, route], 0)
    has_route = count > 0
    goal_at = _center(where, orders.area)
    has_area = (orders.area >= 0) & ~jnp.isnan(goal_at).any(axis=-1)
    straight = jnp.full((players, width), -1, jnp.int32).at[:, 0].set(orders.area.astype(jnp.int32))
    row = jnp.where(has_route[:, None], tables.waypoints[stage, route], straight)
    count = jnp.where(has_route, count, 1)
    goal = orders.goal_kind
    kind = jnp.select(
        [
            (goal == GOAL_TAKE) & (has_route | has_area),
            (goal == GOAL_MOVE) & has_area,
            (goal == GOAL_HOLD) & has_area,
            (goal == GOAL_LEAVE) & has_area,
        ],
        [FOLLOW_ROUTE, MOVE_TO, HOLD_ANGLE, FALL_BACK],
        NO_GOAL,
    ).astype(jnp.int32)
    watched, has_watch = watch_points(orders, where, team)
    default = jnp.broadcast_to(looks[stage], (players, 3))
    default = jnp.where(jnp.isnan(default), 0.0, default)
    point = jnp.where(has_watch[:, None], watched, default)
    outside = _outside(where, orders.area)
    kind = jnp.where((kind == FALL_BACK) & (outside < 0), NO_GOAL, kind).astype(jnp.int32)
    area = jnp.select(
        [(kind == MOVE_TO) | (kind == HOLD_ANGLE), kind == FALL_BACK],
        [orders.area, outside],
        -1,
    )
    return no_goals(players, width)._replace(
        kind=kind,
        area=area.astype(jnp.int32),
        point=point.astype(jnp.float32),
        waypoints=jnp.where((kind == FOLLOW_ROUTE)[:, None], row, -1).astype(jnp.int32),
        count=jnp.where(kind == FOLLOW_ROUTE, count, 0).astype(jnp.int32),
    )


class CommandedState(NamedTuple):
    """The commanded bots' state: the standing orders, the game second each of them starts and the stage it was given
    in (first, so the environment can set them), then the orders the bots play now with their stage, and the skills'.

    A standing order waits until its start time. Until then the bot goes on with the order it had before, on that
    order's stage, or stays when it had none."""

    orders: Orders
    depart_at: Any
    stage: Any
    playing: Orders
    playing_stage: Any
    skills: SkillState
    # The bots' intents, where a learned level 0 reads its orders; None under the scripted one.
    order: Any = None
    # P: since when each bot has pressed the trigger of its charge that still lies (`chargeuse`); None without throws.
    charge_asked: Any = None


def _first_order(players: int, throws: bool) -> IntentArrays:
    """What a learned level 0 has to carry out before the first decision: nothing. It has every leaf that the orders of
    `_commanded_attack` have, because a state keeps its leaves."""
    order = idle_skill_intents(players)
    if not throws:
        return order
    none, off = jnp.full(players, -1, jnp.int32), jnp.zeros(players, jnp.bool_)
    order = carry_out_throw(order, none, none, off)
    return order._replace(detonate=off, plant=off, take_back=off)


def _commanded_attack(
    bound: tuple[AttackTables, Any, AreaCenters, ChargeTables | None, bool],
    obs: TeamObservations,
    state: CommandedState,
    params: LayeredParams,
    key: jax.Array,
) -> tuple[Any, CommandedState]:
    tables, looks, where, charges, throws = bound
    width = tables.waypoints.shape[2]
    due = obs.time >= state.depart_at - SLACK
    playing = jax.tree.map(lambda new, old: jnp.where(due, new, old), state.orders, state.playing)
    stage = jnp.where(due, state.stage, state.playing_stage)
    goals = contract_goals_of(playing, tables, looks, where, stage, width, team=state.orders)
    live = obs.alive & obs.active
    goals = goals._replace(kind=jnp.where(live, goals.kind, NO_GOAL).astype(jnp.int32))
    detonate, asked_since = live, state.charge_asked
    if charges is not None and obs.own_charge is not None:
        # A bot whose charge lies gets out of its blast and sets it off, whatever its order says.
        leaving = leave_and_trigger(
            charges,
            obs.own_charge & live,
            obs.alive,
            obs.positions[obs.players],
            obs.own_charge_at,
            obs.time,
            state.charge_asked,
        )
        goes = leaving.flee >= 0
        goals = goals._replace(
            kind=jnp.where(goes, MOVE_TO, goals.kind).astype(jnp.int32),
            area=jnp.where(goes, leaving.flee, goals.area).astype(jnp.int32),
        )
        detonate, asked_since = leaving.detonate & live, leaving.asked
    intents, skill = skills(obs, goals, state.skills, params.skills, key)
    if not throws:
        state = state._replace(playing=playing, playing_stage=stage, skills=skill)
        if state.order is not None:
            return left_to_level0(intents), state._replace(order=intents)
        return scripted_command(intents, obs), state
    # A utility order is carried out once: level 1 makes the throw at the first decision from its start time on, and
    # the order is spent.
    asked = live & due & (state.orders.utility > UTILITY_NONE) & (state.orders.utility_area >= 0)
    intents = carry_out_throw(intents, state.orders.utility - 1, state.orders.utility_area, asked)
    orders = scripted_command(intents, obs)._replace(throw_kind=intents.throw_kind, throw_area=intents.throw_area)
    # An order for a charge is an order to use it: the bot lays it, gets out of its blast and sets it off
    # (`chargeuse.leave_and_trigger`). With no charge lying the ask does nothing.
    # In the area of the order the bot plants it instead, where a surface is near (`level0order.with_charge`). That
    # takes a few decisions, so this order stands; the bot has one charge.
    here = asked & (state.orders.utility == UTILITY_C4) & (state.orders.utility_area == obs.nav_area)
    orders = orders._replace(detonate=detonate, plant=here)
    if state.order is not None:
        # The learned level 0 reads them in its order.
        intents = intents._replace(detonate=detonate, plant=here, take_back=jnp.zeros_like(here))
    asked = asked & ~here
    spent = state.orders._replace(
        utility=jnp.where(asked, UTILITY_NONE, state.orders.utility).astype(jnp.int32),
        utility_area=jnp.where(asked, -1, state.orders.utility_area).astype(jnp.int32),
    )
    if state.order is not None:
        orders = left_to_level0(intents)
    order = None if state.order is None else intents
    return orders, CommandedState(spent, state.depart_at, state.stage, playing, stage, skill, order, asked_since)


def _commanded_attack_throwing(
    bound: tuple[AttackTables, Any, AreaCenters, ChargeTables | None],
    obs: TeamObservations,
    state: CommandedState,
    params: Any,
    key: Any,
) -> tuple[Any, CommandedState]:
    """`_commanded_attack` with throws. Whether the bots throw is the function, not a bound value, so the policy
    hook can pass every bound value as a device input and batches on any map share the compiled steps."""
    return _commanded_attack((*bound, True), obs, state, params, key)


def _commanded_attack_plain(
    bound: tuple[AttackTables, Any, AreaCenters, ChargeTables | None],
    obs: TeamObservations,
    state: CommandedState,
    params: Any,
    key: Any,
) -> tuple[Any, CommandedState]:
    """`_commanded_attack` without throws."""
    return _commanded_attack((*bound, False), obs, state, params, key)


class CommanderObs(NamedTuple):
    """What the commander sees, with a leading axis of rounds (R) and P attackers."""

    time: Any  # R: game seconds
    stage: Any  # R: the objective's index
    stage_time: Any  # R: seconds since the stage began
    alive: Any  # R x P
    area: Any  # R x P: the nav area id each bot last reported (-1: none yet)
    position: Any  # R x P x 3: the position each bot last reported (zeros: none yet)
    sees_enemy: Any  # R x P
    objective_progress: Any  # R
    counterattack: Any  # R
    skill: Any  # R x P: each attacker's skill, 0 to 1
    side: Any  # R: 0 when the commander leads the attackers, 1 the defenders
    knobs: Any  # R x len(KNOB_NAMES)
    settings: Any  # R x len(SETTING_NAMES)
    key: Any  # R: one random key per round and decision
    # The loudest areas (`mapgen.sim.soundreport`), R x `SOUND_SLOTS` x 3 and x `SOUND_KINDS`: where the bots of the
    # commander perceived fire (heard, seen, or taken by a teammate in sight) `report_delay` seconds ago and how much
    # of it, less the lost reports. It fades over `fireperception.RECENT_SECONDS`. None when the config's `recent_fire`
    # is off. Fire that none of the bots perceived is not in it.
    sound_place: Any = None
    sound_amount: Any = None
    # R x P x `weapon_stats.KIT_WIDTH`: the kit block of each of the commander's bots, the played columns only;
    # None when the config's `kit_stats` is off.
    kit: Any = None
    # R x P: what each bot last reported of its goal (`GOAL_STATUS_*`) and of its utility order
    # (`UTILITY_STATUS_*`), after `report_delay` and `report_drop` like `alive`; None without the level contract.
    goal_status: Any = None
    utility_status: Any = None
    # R x P x `kitreport.KIT_REPORT_WIDTH`: each bot's last delivered `kit` report (`mapgen.sim.kitreport`), zeros
    # before the first; None without the level contract.
    kit_report: Any = None
    # R x P: the kinds (bit k: `kitreport.REPORTED_KINDS` k) each bot called out as thrown for an order since it last
    # had its full kit, delayed and lost like `alive`. The `kit` report does not tell a spent item. The bit after the
    # kinds (`CHARGE_LIES`): a charge of the bot lies in the world and has not gone off yet.
    thrown: Any = None
    # R: whether the objective is a cache; the commander knows the map.
    takes_cache: Any = None
    # The cache of the objective (zeros without one): R x 3 its place, which the commander's map shows, and R the
    # health that the server's setting gives a new one. R: the health that the damage the team saw or did takes, since
    # the objective's cache is new. A hit that no living member saw or did is not in it: the true health never is.
    cache_place: Any = None
    cache_health: Any = None
    cache_seen: Any = None
    # The known-enemy tokens of the level contract (`mapgen.sim.level2reports`), R x `KNOWN_ENEMY_SLOTS` (position
    # R x slots x 3), newest delivered sighting first: whether the slot holds one, the index of the reporting bot,
    # where it saw the enemy and the seconds since. None when the config's `contract` is off.
    known_enemy: Any = None
    known_enemy_reporter: Any = None
    known_enemy_position: Any = None
    known_enemy_age: Any = None
    # R: one random key per round, the same in all its decisions: for a choice that lasts longer than one of them.
    round_key: Any = None


class CommanderOwn(NamedTuple):
    """The commander's own side: its bots' skill (R x P), its knobs and, with `kit_stats`, its bots' kit blocks
    (R x P x `weapon_stats.KIT_WIDTH`); the fields mean what `CommanderObs`'s do."""

    skill: Any
    knobs: Any
    kit: Any = None


class CommanderChannels(NamedTuple):
    """What the commander hears from its bots and reads from the HUD."""

    stage: Any
    stage_time: Any
    alive: Any
    sees_enemy: Any
    objective_progress: Any
    counterattack: Any
    area: Any
    position: Any
    goal_status: Any = None
    utility_status: Any = None
    kit_report: Any = None
    thrown: Any = None
    # The fire that the bots called out (`CommanderObs`); None with `recent_fire` off.
    sound_place: Any = None
    sound_amount: Any = None
    cache_seen: Any = None
    # The delivered sighting events as tokens (the `CommanderObs` fields of the same names); None without the level
    # contract.
    known_enemy: Any = None
    known_enemy_reporter: Any = None
    known_enemy_position: Any = None
    known_enemy_age: Any = None


class CommanderMap(NamedTuple):
    """What a commander knows before the round, and the clock."""

    time: Any
    side: Any
    settings: Any
    takes_cache: Any
    cache_place: Any = None
    cache_health: Any = None


class CommanderKnowledge(NamedTuple):
    """Everything a commander knows. `observe` builds the observation from this alone, so no world field reaches
    a commander policy without passing through one of these parts. `key` is the decision's random key."""

    own: CommanderOwn
    team: CommanderChannels
    map: CommanderMap
    key: Any
    round_key: Any


def observe(knowledge: CommanderKnowledge) -> CommanderObs:
    """The observation of `knowledge`. It reads nothing else: the world never reaches it."""
    own, team, known = knowledge.own, knowledge.team, knowledge.map
    return CommanderObs(
        time=known.time,
        stage=team.stage,
        stage_time=team.stage_time,
        alive=team.alive,
        area=team.area,
        position=team.position,
        sees_enemy=team.sees_enemy,
        objective_progress=team.objective_progress,
        counterattack=team.counterattack,
        skill=own.skill,
        side=known.side,
        knobs=own.knobs,
        settings=known.settings,
        key=knowledge.key,
        round_key=knowledge.round_key,
        sound_place=team.sound_place,
        sound_amount=team.sound_amount,
        kit=own.kit,
        goal_status=team.goal_status,
        utility_status=team.utility_status,
        kit_report=team.kit_report,
        thrown=team.thrown,
        takes_cache=known.takes_cache,
        cache_place=known.cache_place,
        cache_health=known.cache_health,
        cache_seen=team.cache_seen,
        known_enemy=team.known_enemy,
        known_enemy_reporter=team.known_enemy_reporter,
        known_enemy_position=team.known_enemy_position,
        known_enemy_age=team.known_enemy_age,
    )


CommanderPolicy = Callable[[CommanderObs], Orders]


@functools.partial(jax.jit, static_argnames=("params",))
def _scripted_orders(tables: AttackTables, obs: CommanderObs, params: ScriptedParams) -> Orders:
    """The orders of `scripted_commander`: one compiled program for every map, as the tables are an argument. A group
    keeps the route it draws for the whole stage: a new route is a new order, and its bots walk to the start of it."""
    group_size = max(params.group_size, 1)
    names = {name: i for i, name in enumerate(KNOB_NAMES)}

    def one(key: jax.Array, stage: jax.Array, knobs: jax.Array, players: int) -> Orders:
        lengths = rows_of(tables.lengths, stage, 0)
        routes_total = (lengths > 0).sum()
        routes = jnp.minimum(routes_total, knobs[names["routes_considered"]].astype(jnp.int32))
        k = jnp.arange(lengths.shape[0])
        weights = jnp.where(k < routes, params.spread / jnp.maximum(routes, 1), 0.0) + jnp.where(
            k == 0, 1.0 - params.spread, 0.0
        )
        rank = jnp.arange(players)
        max_groups = jnp.maximum(knobs[names["max_groups"]].astype(jnp.int32), 1)
        group = jnp.minimum(rank // group_size, max_groups - 1)
        keys = jax.vmap(lambda g: jax.random.fold_in(jax.random.fold_in(key, stage), g))(jnp.arange(players))
        picks = jax.vmap(lambda kk: pick_weighted(kk, weights, 1)[0])(keys)
        objective = jnp.where(tables.zone_counts[stage] > 0, tables.zone[stage, 0], -1)
        has = (routes > 0) | (objective >= 0)
        # The scripted attack: take X with urgency 1 on the `spread` route, and no watch.
        return Orders(
            group.astype(jnp.int32),
            jnp.full(players, objective, jnp.int32),
            jnp.where(routes > 0, picks[group], -1).astype(jnp.int32),
            ((rank % group_size) * params.spacing_seconds).astype(jnp.float32),
            jnp.full(players, -1, jnp.int32),
            jnp.full(players, UTILITY_NONE, jnp.int32),
            jnp.full(players, -1, jnp.int32),
            jnp.full(players, jnp.where(has, GOAL_TAKE, GOAL_NONE), jnp.int32),
            jnp.ones(players, jnp.float32),
            jnp.full(players, -1, jnp.int32),
            jnp.full(players, -1, jnp.int32),
        )

    players = obs.alive.shape[1]
    orders = jax.vmap(lambda k, s, kn: one(k, s, kn, players))(obs.round_key, obs.stage, obs.knobs)
    return orders if tables.cache_reach is None else _with_cache_throws(tables, obs, orders)


def _with_cache_throws(tables: AttackTables, obs: CommanderObs, orders: Orders) -> Orders:
    """`orders` with the scripted way to destroy a cache (`cacheattack.cache_plan`), from what the bots reported."""
    held = obs.kit_report[..., : len(REPORTED_KINDS)] > 0
    held = held & ~((obs.thrown[..., None] >> jnp.arange(len(REPORTED_KINDS))) & 1).astype(bool)
    ids = whole(tables.area_ids, np.iinfo(np.int32).max)
    row = jnp.clip(jnp.searchsorted(ids, obs.area), 0, ids.shape[0] - 1)
    reach = tables.cache_reach[obs.stage[:, None], row] & (tables.area_ids[row] == obs.area)[..., None]
    # Before the first report no bot is known to hold nothing.
    told = (obs.kit_report != 0).any(axis=-1).any(axis=-1, keepdims=True)
    laid = ((obs.thrown >> CHARGE_LIES) & 1).astype(bool)
    near = stands_near(obs.position, obs.cache_place[:, None])
    pending = obs.utility_status == UTILITY_STATUS_PENDING
    plan = cache_plan(held, reach, obs.alive, pending, told, laid=laid, near=near)
    cache = obs.takes_cache[:, None]
    target = tables.zone[obs.stage, 0][:, None]
    throws, stops = cache & plan.throws, cache & plan.stops & ~goes_on(held, obs.area, target)
    back = tables.resupply[obs.stage, 0][:, None]
    away = tables.shelter[obs.stage][:, None]
    back = jnp.where(plan.leaves, away, back)
    empty = cache & (plan.goes_back | plan.leaves) & (back >= 0)
    off = cache & plan.backs_off & ~stops & ~empty
    by_hand = jnp.isin(plan.kind, jnp.asarray(THROWN_KINDS))
    aim = jnp.where(by_hand, tables.cache_aim[obs.stage][:, None], target)
    area = jnp.where(stops | off, obs.area, jnp.where(empty, back, orders.area))
    goal = jnp.where(stops, GOAL_HOLD, jnp.where(empty | off, GOAL_MOVE, orders.goal_kind))
    return orders._replace(
        area=area.astype(jnp.int32),
        goal_kind=goal.astype(jnp.int32),
        route=jnp.where(stops | empty | off, -1, orders.route).astype(jnp.int32),
        start_delay=jnp.where(stops, 0.0, orders.start_delay),
        utility=jnp.where(throws, plan.kind + 1, orders.utility).astype(jnp.int32),
        utility_area=jnp.where(throws, aim, orders.utility_area).astype(jnp.int32),
    )


def scripted_commander(
    sim_map: SimMap,
    params: ScriptedParams = DEFAULT_PARAMS,
    tables: AttackTables | None = None,
) -> CommanderPolicy:
    """The scripted attackers' commander as a policy.

    Bots go in groups of `params.group_size` by player index (at most `max_groups` groups, from the knobs),
    each group on one route picked by the `spread` rule among the first `routes_considered`, leaving
    `spacing_seconds` apart. Each order is "take X" with urgency 1 and no watch. A cache it destroys with explosives
    (`_with_cache_throws`) when `tables` are those of an environment that plays them."""
    tables = tables or attack_tables(sim_map, RouteBook(params))
    return ScriptedAttack(tables, params)


@dataclass(frozen=True)
class _DecideAttack:
    """`_scripted_orders` as the part of a program (`mapgen.sim.level2commanders`)."""

    params: ScriptedParams

    def __call__(
        self, tables: AttackTables, obs: CommanderObs, rounds: Any, call: Any
    ) -> tuple[Orders, dict[str, Any]]:
        return _scripted_orders(tables, obs, self.params), {}


@dataclass(frozen=True, eq=False)
class ScriptedAttack:
    """`scripted_commander`'s policy: a compiled commander."""

    tables: AttackTables
    params: ScriptedParams

    def __call__(self, obs: CommanderObs) -> Orders:
        orders: Orders = _scripted_orders(self.tables, obs, self.params)
        return orders

    def compiled(self) -> tuple[_DecideAttack, AttackTables]:
        return _DecideAttack(self.params), self.tables


@dataclass(frozen=True)
class RoundState:
    """A saved round state: everything the environment needs to go on from a step boundary, as arrays and a few
    numbers. `to_bytes` is the same bytes for the same state, and `from_bytes` reads them back."""

    meta: dict[str, Any]
    arrays: dict[str, np.ndarray[Any, Any]]

    def to_bytes(self) -> bytes:
        names = sorted(self.arrays)
        index = [[name, str(self.arrays[name].dtype), list(self.arrays[name].shape)] for name in names]
        head = json.dumps({"meta": self.meta, "arrays": index}, sort_keys=True, separators=(",", ":")).encode()
        body = b"".join(np.ascontiguousarray(self.arrays[name]).tobytes() for name in names)
        return STATE_MAGIC + len(head).to_bytes(8, "little") + head + body

    @staticmethod
    def from_bytes(data: bytes) -> RoundState:
        if not data.startswith(STATE_MAGIC) or len(data) < len(STATE_MAGIC) + 8:
            raise Level2EnvError("not a saved round state")
        at = len(STATE_MAGIC) + 8
        size = int.from_bytes(data[at - 8 : at], "little")
        if size > len(data) - at:
            raise Level2EnvError("a saved round state is cut short")
        head = json.loads(data[at : at + size])
        at += size
        arrays: dict[str, np.ndarray[Any, Any]] = {}
        for name, dtype, shape in head["arrays"]:
            kind = np.dtype(dtype)
            if kind.hasobject or any(not isinstance(n, int) or n < 0 for n in shape):
                raise Level2EnvError("a saved round state names a type or shape it cannot hold")
            count = int(np.prod(shape, dtype=np.int64)) * kind.itemsize
            if count > len(data) - at:
                raise Level2EnvError("a saved round state is cut short")
            arrays[name] = np.frombuffer(data, kind, count // max(kind.itemsize, 1), at).reshape(shape).copy()
            at += count
        if at != len(data):
            raise Level2EnvError("a saved round state has bytes left over")
        return RoundState(head["meta"], arrays)


STATE_MAGIC: Final = b"L2RS2\n"


@dataclass(frozen=True)
class KitRequest:
    """What the environment asks a policy for kits: R rounds, P bots, C classes of the shop."""

    inputs: CommanderObs
    budget: np.ndarray[Any, Any]  # R x P supply points
    ask: np.ndarray[Any, Any]  # R x P: who gets a new kit
    free: np.ndarray[Any, Any]  # R x C: the squad slots that the bots not asked leave free


@dataclass
class _SideState:
    """What the environment keeps for one side's commander."""

    team: int
    players: np.ndarray[Any, Any]
    commanded: bool
    next_replan: float = 0.0


@dataclass
class _MapTables:
    """What a map gives every episode on it, whatever the seed: built once per process."""

    source: SimMap  # kept so the cache key (its id) stays valid
    played: SimMap
    tables: AttackTables
    walk: WalkGraph
    walk_seconds: dict[int, np.ndarray[Any, Any]]
    # What the environments' orders read of the map, by the areas that a walk goes to and those a grenade can go to.
    orders: dict[Any, OrderTables] = field(default_factory=dict)
    # What a learned level 1 reads of the routes to the areas that an order can name.
    routes: dict[Any, level2held.RouteTables] = field(default_factory=dict)
    # The throw and blast tables, built when a stage with explosives first asks for them.
    explosives: ExplosiveTables | None = None
    # `tables` of a stage with explosives, by the kinds that are on, with the explosive tables they were built from.
    thrown: dict[tuple[bool, ...], tuple[ExplosiveTables, AttackTables]] = field(default_factory=dict)

    def with_explosives(self, explosives: ExplosiveTables, on: Sequence[bool], params: ScriptedParams) -> AttackTables:
        """The tables with what a stage with explosives adds to them."""
        kinds = tuple(on)
        found = self.thrown.get(kinds)
        if found is None or found[0] is not explosives:
            sim = self.played
            tables = self.tables._replace(
                resupply=jnp.asarray(resupply_areas(sim)),
                shelter=jnp.asarray(shelter_areas(sim)),
                cache_reach=jnp.asarray(cache_reach(sim, explosives, kinds)),
                cache_aim=jnp.asarray(cache_aim(sim, explosives)),
                area_ids=jnp.asarray(sorted(a.id for a in sim.areas), jnp.int32),
            )
            # The choices of a learned commander name the places for a new kit and from a charge.
            found = explosives, tables._replace(choices=choice_tables(sim, params, tables))
            self.thrown[kinds] = found
        return found[1]


MAP_CACHE_SIZE = 32
_MAP_TABLES: dict[tuple[int, Any, Any], _MapTables] = {}


def _commander_tables(sim_map: SimMap, params: ScriptedParams) -> AttackTables:
    """The attack tables with what a learned commander can name."""
    tables = attack_tables(sim_map, RouteBook(params))
    return tables._replace(choices=choice_tables(sim_map, params, tables))


def _map_tables(sim_map: SimMap, config: Level2Config) -> _MapTables:
    """The per-map tables of `sim_map` under the config's features and scripted parameters, shared across
    every `Level2Env` of the process (they are never written to, except the walk cache, which only fills)."""
    key = (id(sim_map), repr(config.stage.features), repr(config.scripted))
    found = _MAP_TABLES.get(key)
    if found is None or found.source is not sim_map:
        played = config.stage.features.play_map(sim_map)
        found = _MapTables(
            sim_map,
            played,
            _commander_tables(played, config.scripted),
            walk_graph(played, "human"),
            {},
        )
        if len(_MAP_TABLES) >= MAP_CACHE_SIZE:
            _MAP_TABLES.clear()
        _MAP_TABLES[key] = found
    return found


@functools.lru_cache(maxsize=64)
def _kit_set(  # noqa: PLR0917
    seed: int,
    rounds: int,
    sides: tuple[int, ...],
    budget: int | None,
    stock_sides: tuple[int, ...],
    least: tuple[int, int],
    supply_most: int,
) -> KitTable:
    """`kit_table.plan`, kept with what is worked out from its rows, for `Level2Config.kit_sets`."""
    kits = kit_table.plan(
        Pool.live(),
        seed,
        rounds,
        sides,
        budget=budget,
        stock_sides=stock_sides,
        least=least,
        supply_most=supply_most,
    )
    for rows in (kits.names, kits.guns, kits.bullets):
        share(rows)
    return kits


def _map_explosives(shared: _MapTables) -> ExplosiveTables:
    """The explosive tables of a whole map. Bots throw at the areas a utility order can name (`AttackTables.zone`):
    a table of every pair of areas would take gigabytes."""
    if shared.explosives is None:
        sim = shared.played
        index = {a.id: i for i, a in enumerate(sim.areas)}
        zones = np.unique(np.asarray(shared.tables.zone))
        targets = np.asarray([index[int(a)] for a in zones if a >= 0], np.int64)
        mesh = breakage.breaking_panes(sim.collision_mesh(), breakage.breakables_in(sim.hull_field))
        shared.explosives = saved_tables(sim, mesh, targets, sim_cache_dir())
    return shared.explosives


def level2_rooms(sims: Sequence[SimMap], tables: Sequence[AttackTables], params: ScriptedParams) -> dict[str, int]:
    """`rooms_of` with the longest axis of the scripted policies' tables of `sims`, but for the stages (`policy`),
    and the longest list of places of the stock bots (`places`)."""
    attack = [n for t in tables for n in (*t.waypoints.shape[1:], t.zone.shape[1])]
    return {
        **rooms_of(sims),
        "ids": max(max(area.id for area in sim.areas) for sim in sims) + 1,
        "policy": max(*attack, *(defend_tables(sim, params).holds.shape[1] for sim in sims)),
        "places": max(stock_tables(sim).places() for sim in sims),
    }


def join_level2_maps(sims: Sequence[SimMap], config: Level2Config) -> MapGroup | None:
    """Join the grids and the throw tables of `sims` (`mapgen.sim.mapshare.join_maps`), so that environments of `config`
    on different ones of them can play in one loop, for as long as the result is held. None when there is nothing to
    join: a single map, or one without a hull field."""
    fields = [sim.hull_field for sim in sims]
    held = [f for f in fields if f is not None]
    if len(sims) < 2 or len(held) < len(fields):
        return None
    shared = [_map_tables(sim if config.jumping else without_jumps(sim), config) for sim in sims]
    rooms = level2_rooms([s.played for s in shared], [s.tables for s in shared], config.scripted)
    if not any(replace(config.stage.features.explosives, flash=config.stage.features.flash).enabled()):
        return join_maps(held, rooms=rooms)
    return join_maps(held, [_map_explosives(s) for s in shared], rooms)


@on_sim_device
class Level2Env:
    """A batch of level-2 episodes: build one to reset, then `step` it with a commander policy.

    Every bot of both teams moves through the motor (`Level0Hook` with the scripted level 0) along the walk its
    policy chose, its intents reaching the motor `ORDER_LATENCY` late, and enemies block each other as level 0's do.
    `hull_field` (by default the one `sim_map` carries) is the map's hull field: the motor moves against it, and the
    eye line in it decides who sees whom. Without one a bot moves inside the box of its own area and the next one
    on its walk, and sight is the map's area matrix."""

    def __init__(
        self,
        sim_map: SimMap,
        config: Level2Config,
        seed: int,
        *,
        first_round: int = 0,
        explosive_tables: ExplosiveTables | None = None,
        episode: Episode | None = None,
        hull_field: HullField | None = None,
    ) -> None:
        hull_field = sim_map.hull_field if hull_field is None else hull_field
        features = config.stage.features
        if sim_map.attacking_team is None:
            raise Level2EnvError(f"map {sim_map.map_name!r} has no attacking team")
        self.config = config
        self.seed = seed
        shared = _map_tables(sim_map if config.jumping else without_jumps(sim_map), config)
        self.sim_map = shared.played
        # An exam passes the episode it wants; training lets the seed draw one.
        self.episode = episode or sample_episode(config, seed)
        self.settings = features.game_settings(self.episode.settings)
        stage0 = self.sim_map.stages[0]
        if stage0.attacker_spawn is None or stage0.defender_spawn is None:
            raise Level2EnvError("the first stage has no spawn zones")
        self.attack_team = sim_map.attacking_team
        self.defend_team = next(t for t in (2, 3) if t != self.attack_team)
        self._defenders_commanded = config.learner == "defend" or config.opponent_commanded
        agents = spawning(self.sim_map, stage0.attacker_spawn, self.attack_team, config.attackers)
        agents += spawning(self.sim_map, stage0.defender_spawn, self.defend_team, config.defenders)
        self.rules = JaxCheckpointRules(self.sim_map, self.settings, defender_counts=draw_defenders(config, seed))
        self.explosives = replace(features.explosives, flash=features.flash)
        self._throws = any(self.explosives.enabled())
        explosive_tables = self._with_explosives(shared, explosive_tables)
        self.lower = level2lower.played(config.lower)
        self._shared = shared
        self._walk_graph, self._walk_seconds = shared.walk, shared.walk_seconds
        self._area_index = {a.id: i for i, a in enumerate(self.sim_map.areas)}
        self._centers = by_map(self.sim_map, "area centers", lambda: area_centers(self.sim_map))
        # Each bot plays a gun of its own (the attackers' slot weapons, the defenders' by their share of kills) with
        # that gun's cycle, magazine and reloads; a shot can hit a teammate.
        self.weapons = [*attacker_weapons(config.attackers), *defender_weapons(config.defenders)]
        guns = self._arm(agents)
        # R x A: the armour class (an index into `ARMOUR_CLASSES`) each bot wears in each episode.
        self.armour_class: np.ndarray[Any, Any] | None = (
            draw_armour_classes(self.weapons, seed, config.rounds) if config.armour_classes else None
        )
        self._read_kits()
        self._build_batch(agents, first_round, explosive_tables, hull_field, guns)
        self._keys = jax.random.split(jax.random.key(seed), config.rounds)
        self._decisions = 0
        self._next_replan = 0.0
        self._sides: dict[Side, _SideState] = {}
        self._objectives = sum(st.objective is not None for st in self.sim_map.stages)
        self._reward = np.zeros((2, config.rounds), np.float64)
        self._start_sides(len(agents))
        # What each agent's own actions did, over the last step (`MEMBER_SCORES`).
        self._credit = np.zeros((3, config.rounds, len(agents)), np.float64)
        self._engage = self.batch.hooks.index(next(h for h in self.batch.hooks if isinstance(h, JaxEngagement)))
        self._memory = self.batch.hooks.index(self.memory)
        self._read_each_tick()
        self._snapshot()

    def _start_sides(self, agents: int) -> None:
        """What each side's commander knows and has ordered at the start: nothing."""
        sides: tuple[tuple[Side, int, bool], ...] = (
            ("attack", self.attack_team, True),
            ("defend", self.defend_team, self._defenders_commanded),
        )
        for side, team, commanded in sides:
            players = np.flatnonzero(self.batch.team == team)
            self._sides[side] = _SideState(team, players, commanded)

    def _build_batch(
        self,
        agents: list[AgentSpec],
        first_round: int,
        explosive_tables: ExplosiveTables | None,
        hull_field: HullField | None,
        guns: Any,
    ) -> None:
        """The rounds, and the policies of both teams in them."""
        config = self.config
        # A learned level 1 reads and commands the batch through its own environment (`mapgen.sim.level2lower`); None
        # with the scripted skills.
        self.level1: Level1Env | None = None
        self._hull_field = hull_field
        teams, targets, stock_targets = self._policies(len(agents), hull_field)
        self.memory = Level2Memory(self._commanded(teams, len(agents)))
        if self.lower.level1 is None:
            self.policies = JaxPolicies(
                self.sim_map,
                teams,
                targets,
                stock_targets=stock_targets,
                fire_perception=True,
                recent_fire=config.recent_fire,
                footsteps=config.recent_fire,
            )
            self.batch = self._scripted_batch(agents, first_round, explosive_tables, hull_field, guns)
            own = habits.matrix(self.episode.knobs_of_bots(), len(agents), self._server_bots())
            self.batch.state[habits.STATE] = np.broadcast_to(own, (config.rounds, *own.shape)).copy()
        else:
            self.level1 = self._level1(agents, teams, first_round, explosive_tables, hull_field)
            self.policies, self.batch = self.level1.policies, self.level1.batch
            if not self.level1.config.contract:
                raise Level2EnvError("the learned level 1 takes no orders from above: it lacks the contract switch")
            for team in self._commanded_teams():
                count = int((self.batch.team == team).sum())
                self.level1.remembers |= level2held.no_holding(team, config.rounds, count, self.route_tables())

    def _scripted_batch(
        self,
        agents: list[AgentSpec],
        first_round: int,
        explosive_tables: ExplosiveTables | None,
        hull_field: HullField | None,
        guns: Any,
    ) -> JaxBatch:
        """The rounds under the scripted level-1 skills."""
        config, features = self.config, self.config.stage.features
        engage = JaxEngagement(
            ["rifle"] * len(agents),
            reactions=[reaction_of(s) for s in self.episode.skill],
            guns=guns,
            # Every round is a bullet: it hits by hit group and takes health as level 0's do (`mapgen.sim.jaxbullets`).
            bullet_weapons=self.weapons if self.kits is None else None,
            kit_table=self.kits,
            team_kill_credit=True,
            drops=features.drops,
            aim_punch=self._server_bots(),
            armour_rounds=None if self.armour_class is None else np.asarray(ARMOUR_FACTORS)[self.armour_class],
            game_settings=self.settings,
            suppression=True,
            waited=self.settings.preround_time,
        )
        return JaxBatch(
            self.sim_map,
            agents,
            seed=self.seed,
            rounds=config.rounds,
            first_round=first_round,
            time_limit=self.rules.time_limit if config.time_limit is None else config.time_limit,
            hooks=(
                self._motor(hull_field),
                # The explosives and the engagement read the kit of the life that begins in this tick.
                *(() if self._kit_hook is None else (self._kit_hook,)),
                *(() if self._kit_hook is None or not config.choose_kits else (supply.JaxSupply(),)),
                *self._explosive_hooks(explosive_tables, [a.team for a in agents]),
                JaxResupply(self.settings, who=self._resupplied([a.team for a in agents])),
                *(() if self._kit_hook is None or not config.choose_kits else (JaxKitChange(self._kit_hook),)),
                engage,
                self.rules,
                JaxSpawnProtection(self.settings),
                JaxRestrictedArea(self.settings),
                self.memory,
            ),
            ends_on_arrival=False,
            pair_sight=True,
            # Level 2 plays whole maps, which carry no cast grid: with a hull field the eye line in it is the wall
            # test, and without one the map's ray matrix is.
            hull_field=hull_field,
            coarse_sight=hull_field is None,
            low_light=config.low_light,
            low_light_strength=self.episode.low_light,
        )

    def _level1(
        self,
        agents: list[AgentSpec],
        teams: Mapping[int, JaxTeam],
        first_round: int,
        explosive_tables: ExplosiveTables | None,
        hull_field: HullField | None,
    ) -> Level1Env:
        """The same rounds under the learned level 1: its own environment plays them with this one's bots, guns, rules
        and settings."""
        config = self.config
        commanded = self._commanded_teams()
        outer = OuterRounds(
            sim_map=self.sim_map,
            agents=tuple(agents),
            commanded=commanded,
            others={t: spec for t, spec in teams.items() if t not in commanded},
            weapons=tuple(self.weapons),
            vests=tuple(_vests(self.weapons, config.attackers)),
            settings=self.settings,
            rules=self.rules,
            hooks=(JaxSpawnProtection(self.settings), self.memory),
            time_limit=self.rules.time_limit if config.time_limit is None else config.time_limit,
            armour_class=self.armour_class,
            kits=self.kits,
            recent_fire=config.recent_fire,
            resupplied=self._resupplied([a.team for a in agents]),
            server_bots=self._server_bots(),
            sights=config.sights,
            jumping=config.jumping,
            motor_knobs=self._motor_knobs(),
            low_light=config.low_light,
            low_light_strength=self.episode.low_light,
        )
        return level2lower.level1_env(
            self.lower,
            outer,
            stage=config.stage,
            kit=config.kit if self._throws else (),
            rounds=config.rounds,
            seed=self.seed,
            first_round=first_round,
            knobs=self.episode.knobs_of_bots(),
            explosive_tables=explosive_tables,
            hull_field=hull_field,
        )

    def _order_state(self) -> dict[str, Any]:
        """Where the commanded bots' orders are kept: the policies' state, or with a learned level 1 the memory's."""
        return self.batch.hook_state[0 if self.level1 is None else self._memory]

    def _read_each_tick(self) -> None:
        """Name what `tick` reads of the batch, so that it comes to the host in one transfer."""
        hooks: dict[int, tuple[str, ...]] = {self._memory: SCORE_READ}
        if self.level1 is None:
            self.batch.read_each_tick(CORE_READ, hooks)
            return
        # The learned level 1 reads its own part of the same ticks.
        core, own = self.level1.tick_reads()
        joined = {i: tuple(dict.fromkeys((*hooks.get(i, ()), *own.get(i, ())))) for i in sorted({*hooks, *own})}
        self.batch.read_each_tick(tuple(dict.fromkeys((*CORE_READ, *core))), joined, mates=True, most=1)

    def _snapshot(self) -> None:
        """Take the reports of the commanded sides at the tick of the rounds now (`Level2Memory.record_now`). Every tick
        does it by itself; the start has none."""
        self.memory.record_now(self.batch)

    def side_state(self, side: Side, name: str) -> Any:
        """Entry `name` of what level 2 keeps of `side` on the device (``side.TEAM.*``, `mapgen.sim.level2reports`),
        for reading only."""
        return peek(self.batch.hook_state[self._memory], f"side.{self._sides[side].team}.{name}")

    def _set_side_state(self, side: Side, name: str, value: Any) -> None:
        entry, own = f"side.{self._sides[side].team}.{name}", self.batch.hook_state[self._memory]
        held = own.raw(entry) if isinstance(own, DeviceState) else own[entry]
        own[entry] = np.array(value, held.dtype)

    def _with_explosives(self, shared: _MapTables, explosive_tables: ExplosiveTables | None) -> ExplosiveTables | None:
        """Set the map's tables, with what a stage with explosives adds to them; returns its explosive tables."""
        self._is_cache = np.asarray(
            [st.objective is not None and st.objective.kind == "cache" for st in self.sim_map.stages]
        )
        self._cache_place = np.asarray(
            [
                st.objective.position if st.objective is not None and cache else (0.0, 0.0, 0.0)
                for st, cache in zip(self.sim_map.stages, self._is_cache, strict=True)
            ],
            np.float32,
        )
        self.tables = shared.tables
        # The areas a grenade can be thrown at; None: every area.
        self._throw_areas: np.ndarray[Any, Any] | None = None
        if self._throws:
            explosive_tables = _map_explosives(shared) if explosive_tables is None else explosive_tables
            if explosive_tables.targets is not None:
                self._throw_areas = np.asarray([self.sim_map.areas[int(i)].id for i in explosive_tables.targets])
            self.tables = shared.with_explosives(explosive_tables, self.explosives.enabled(), self.config.scripted)
        # From which area a throw lands in which other one; None: without explosives.
        self._throw_matrix = None if explosive_tables is None else explosive_tables.throw
        self._blast_tables = explosive_tables
        return explosive_tables

    def _commanded(self, teams: Mapping[int, JaxTeam], agents: int) -> Commanded:
        """What the hook of level 2 has to know of this environment, which plays `teams`."""
        config, knobs = self.config, self.episode.knobs
        held: dict[str, np.ndarray[Any, Any]] | None = None
        if self.lower.level1 is not None:
            # The orders of the commanded sides, by the names of the scripted skills' state.
            held = {}
            for team in self._commanded_teams():
                state = teams[team].init(config.attackers if team == self.attack_team else agents - config.attackers)
                for k, leaf in enumerate(jax.tree.leaves(state._replace(skills=None))):
                    held[f"state.{team}.{k}"] = np.array(np.broadcast_to(leaf, (config.rounds, *np.shape(leaf))))
        bare = np.full((config.rounds, len(self.weapons)), ARMOUR_CLASSES.index("none"))
        return Commanded(
            teams=self._commanded_teams(),
            seed=self.seed,
            report_delay=knobs.report_delay,
            longest_delay=KNOB_RANGES["report_delay"][1],
            report_drop=knobs.report_drop,
            history=knobs.history,
            utility_deadline=UTILITY_DEADLINE,
            charge_deadline=CHARGE_DEADLINE,
            throws=self._throws,
            sounds=config.recent_fire,
            kits=self._kit_classes(),
            armour=bare if self.armour_class is None else self.armour_class,
            latency=knobs.latency,
            longest_latency=KNOB_RANGES["latency"][1],
            sync_jitter=knobs.sync_jitter,
            kinds=tuple(bool(on) for on in self.explosives.enabled()) if self._throws else (),
            tables=self._order_tables(),
            held=held,
        )

    def _order_tables(self) -> OrderTables:
        """What the map tells of the areas, with the walks to the goals that an order has named or can name."""
        throwable = None if self._throw_areas is None else tuple(self._throw_areas.tolist())
        # A map that was first played alone is played beside others with larger tables.
        rooms = tuple(room(self._hull_field, name, 0) for name in ("areas", "ids"))
        key = tuple(sorted(self._goals)), self._walkable, throwable, rooms
        found = self._shared.orders.get(key)
        if found is None:
            ids = np.asarray([area.id for area in self.sim_map.areas], np.int64)
            row_of = np.full(int(ids.max(initial=0)) + 1, -1, np.int32)
            row_of[ids] = np.arange(len(ids))
            goals = np.asarray(key[0], np.int64)
            goal_of = np.full(len(ids), -1, np.int32)
            goal_of[row_of[goals]] = np.arange(len(goals))
            outside = np.asarray(_outside(self._centers, jnp.asarray(goals, jnp.int32)))
            # One row that no area points to while no order has a goal: the device cannot index an empty table.
            walks = [self._walk_to(int(goal)) for goal in goals] or [np.full(len(ids), np.inf)]
            # Beside other maps these tables have one size, with room for every area as a goal.
            field = self._hull_field
            areas, size = room(field, "areas", len(ids)), room(field, "ids", len(row_of))
            rows = room(field, "areas", len(walks))
            found = OrderTables(
                row_of=jnp.asarray(filled_up(size, row_of, -1, (0,))),
                goal_of=jnp.asarray(filled_up(areas, goal_of, -1, (0,))),
                walks=jnp.asarray(
                    filled_up(areas, filled_up(rows, np.stack(walks), np.inf, (0,)), np.inf, (1,)), jnp.float32
                ),
                walkable=jnp.asarray(
                    filled_up(rows, [int(goal) in self._walkable for goal in goals] or [False], False, (0,))
                ),
                leaves=jnp.asarray(
                    filled_up(rows, [int(area) in self._walkable for area in outside] or [False], False, (0,))
                ),
                throwable=jnp.asarray(
                    filled_up(
                        areas, np.ones(len(ids), bool) if throwable is None else np.isin(ids, throwable), False, (0,)
                    )
                ),
            )
            self._shared.orders[key] = found
        return found

    def _name_goals(self, orders: Orders) -> None:
        """Take the areas that `orders` of the caller name into the tables; the commanders of `mapgen.sim` name only
        those that are there from the start."""
        new = {int(area) for area in np.unique(np.asarray(orders.area))} & self._area_index.keys()
        if not new <= self._goals:
            self._goals |= new
            self.memory.put_tables(self._order_tables())

    def _read_kits(self) -> None:
        """What the kit reports tell of each gun and each kit."""
        kits = self.kits

        def classes() -> Any:
            names = self.weapons if kits is None else [gun.weapon for gun in kits.names]
            found = [ENGAGEMENT_CLASSES.index(c) if (c := engagement_class(w)) else -1 for w in names]
            return jnp.asarray(np.asarray(found), jnp.int32)

        # The class of each bot's gun, or of each row of the drawn guns; -1 for a gun with none.
        self._engagement = classes() if kits is None else once(kits.names, "engagement classes", classes)
        self._kit_armour = None if self.kits is None else kit_table.armour_classes(self.kits)

    def _kit_classes(self) -> KitClasses:
        """What the kit reports tell of each gun and each kit."""
        armour = None if self._kit_armour is None else np.asarray(self._kit_armour, np.int32)
        return KitClasses(self._engagement, armour)

    def _arm(self, agents: Sequence[AgentSpec]) -> Sequence[Gun] | None:
        """Deal the drawn kits, and build the kit blocks that the commander reads. Returns the fixed gun of each bot, or
        None with drawn kits."""
        config, seed = self.config, self.seed
        # The kits of every life, dealt by the seed alone, so two exams of one seed play the same ones.
        self.kits: KitTable | None = None
        if config.drawn_kits:
            sides = tuple(int(a.team == self.defend_team) for a in agents)
            stock = (1,) if config.stock_defenders else ()
            self.kits = (
                kit_sampler.plan(
                    seed,
                    config.rounds,
                    sides,
                    budget=config.kit_budget,
                    stock_sides=stock,
                    supply_most=self.settings.supply_token_max,
                )
                if config.device_kits
                # The kept sets are shared by rounds of every drawn maximum, so they are split at the game's own.
                else _kit_set(
                    seed % config.kit_sets,
                    config.rounds,
                    sides,
                    config.kit_budget,
                    stock,
                    config.kit_rows,
                    config.settings.supply_token_max,
                )
                if config.kit_sets
                else kit_table.plan(
                    Pool.live(),
                    seed,
                    config.rounds,
                    sides,
                    budget=config.kit_budget,
                    stock_sides=stock,
                    least=config.kit_rows,
                    supply_most=self.settings.supply_token_max,
                )
            )
        # What the commander chooses kits from; None in a stage where all kits are drawn.
        self.shop: Shop | None = None
        self._kit_tables: kit_device.KitTables | None = None
        drawn = self.kits
        if drawn is not None and config.choose_kits:
            self.shop = live(self.explosives.kinds())
            # Every gun that a chosen kit can hold has a row from the start.
            catalogue = kit_device.build(self.shop, drawn)
            self.kits, self._kit_tables = catalogue.table, catalogue.tables
        vests = _vests(self.weapons, config.attackers)
        guns = kit_guns(self.weapons, vests=vests) if self.kits is None else None
        # The kit block of each bot, or of each drawn kit.
        self._kits = (
            kit_table.kit_blocks(drawn)
            if drawn is not None and config.kit_stats
            else weapon_stats.played_kit_vectors(weapon_stats.load(), self.weapons, guns, bullet_damage=True)
            if guns is not None and config.kit_stats
            else None
        )
        self._kit_hook = (
            None
            if self.kits is None
            else JaxKits(self.kits, changes=True, blocks=self._kits, armour_classes=kit_table.armour_classes(self.kits))
            if config.choose_kits
            else JaxKits(self.kits)
        )
        return guns

    def kit_side(self, side: Side) -> KitSide:
        """The bots of `side` and the classes that they may take, for a choice of kits."""
        from mapgen.sim.level2commanders import KitSide  # noqa: PLC0415 - that module imports this one

        assert self.shop is not None
        mine = self._sides[side]
        team = kit_draw.TEAMS[int(side == "defend")]
        classes = tuple(t == team for t, _ in self.shop.classes)
        return KitSide(mine.team, tuple(int(p) for p in mine.players), side == "defend", classes)

    def kit_inputs(self) -> dict[str, Any]:
        """What a choice of kits reads that no round changes (`mapgen.sim.level2commanders.kit_asks`)."""
        assert self.shop is not None
        assert self.kits is not None
        return {
            "resupply": jnp.asarray(self.tables.resupply),
            "budgets": jnp.asarray(self.kits.budgets, jnp.int32),
            "supply": supply.rules(self.settings),
            "items": jax.tree.map(jnp.asarray, self.shop.items),
            "tables": self._kit_tables,
        }

    def _choose_kits(self, side: Side, commander: CommanderPolicy | None) -> None:
        """Ask the commander of `side` for the kits of the bots that need one (`mapgen.sim.level2commanders.kit_asks`).
        A commander with no policy for kits is not asked. A play in one call does the same inside its loop."""
        from mapgen.sim.level2commanders import kit_apply, kit_asks  # noqa: PLC0415 - that module imports this one

        policy = getattr(commander, "kits", None)
        if self.shop is None or policy is None or not self._sides[side].commanded:
            return
        batch = self.batch
        hooks, mine, inputs = self.memory.kit_hooks(batch), self.kit_side(side), self.kit_inputs()

        def states() -> tuple[Any, list[Any]]:
            return device_tree(batch.state), [device_tree(own) for own in batch.hook_state]

        asks, looked = kit_asks(mine, hooks, inputs, *states(), np.ones(self.config.rounds, bool))
        batch.hook_state[hooks.kits].update({name: np.array(value) for name, value in looked.items()})
        ask = np.array(asks.ask)
        if not ask.any():
            return
        assert self.kits is not None
        budget = np.asarray(supply.budgets(inputs, batch.state), np.int32)[:, mine.players]
        chosen = policy(KitRequest(inputs=self.observation(side), budget=budget, ask=ask, free=np.array(asks.free)))
        klass, choices = np.asarray(chosen.klass, np.int32), np.asarray(chosen.choices, np.int32)
        for k, row, points in zip(klass[ask], choices[ask], budget[ask], strict=True):
            kit = self.shop.kit(int(k), row.tolist())
            if wrong := kit_draw.problems(Pool.live(), kit, int(points)):
                raise Level2EnvError(f"the commander chose a kit that breaks a rule: {wrong[0]}")
        new, changes = kit_apply(mine, hooks, inputs, *states(), ask, klass, choices, batch.tick == 0)
        batch.state.update({name: np.array(value) for name, value in new.items()})
        for i, found in changes.items():
            batch.hook_state[i].update({name: np.array(value) for name, value in found.items()})

    def _kit_view(self, side: Side) -> Any:
        """R x P: the commander's view of its bots' kits, from the `kit` reports delivered by now."""
        own, team = self.batch.hook_state[self._memory], self._sides[side].team
        told = peek(own, f"report.{team}.kit_told")
        at = self.batch.tick - ticks_back(self.episode.knobs.report_delay)
        return told[:, at % told.shape[1]] if at >= 0 else np.zeros_like(told[:, 0])

    def _explosive_hooks(self, tables: ExplosiveTables | None, teams: Sequence[int]) -> tuple[Any, ...]:
        """The explosives hook, with the fixed kit for every agent; none when no kind is on."""
        if not self._throws or tables is None:
            return ()
        kit = {kind: count for kind, count in self.config.kit if kind in self.explosives.kinds()}
        return (
            JaxExplosives(
                tables,
                [kit] * len(teams),
                features=self.explosives,
                policy_throws=True,
                charge_hold=True,
                uncooked=self._server_bots(),
                bots_flee=self.config.stock_defenders,
                launcher_spread=INTERIM_LAUNCHER_SPREAD if self.explosives.launcher else None,
                game_settings=self.settings,
            ),
        )

    def _server_bots(self) -> tuple[bool, ...]:
        """Which agents are the server's own bots."""
        config = self.config
        return (False,) * config.attackers + (config.stock_defenders,) * config.defenders

    def _resupplied(self, teams: Sequence[int]) -> tuple[bool, ...]:
        """Which agents get a whole new kit in their spawn zone. The game's bots never ask for a resupply: only the bots
        of a commander, who stand for players, do."""
        return tuple(t == self.attack_team or self._defenders_commanded for t in teams)

    def _motor_knobs(self) -> tuple[Level0Knobs, ...]:
        """How each bot aims and turns, by its skill. The game's own bots, which come last, have settings of their own
        (`mapgen.sim.jaxstock`)."""
        stock = self.config.defenders if self.config.stock_defenders else 0
        return self.episode.knobs_of_bots()[: len(self.episode.skill) - stock]

    def _motor(self, hull_field: HullField | None) -> Level0Hook:
        """The policies of both teams, with every bot moved by the motor: the commanded bots under the learned level 0
        when there is one, every other bot under the scripted one."""
        knobs = self._motor_knobs()
        level0 = self.lower.level0
        if level0 is not None:
            if hull_field is None:
                raise Level2EnvError("a learned level 0 needs the map's hull field")
            return learned_hook(
                level0.plug,
                self.policies,
                self._commanded_teams(),
                gun_catalogue=gun_names(self.weapons, self.kits),
                latency=ORDER_LATENCY,
                knobs=knobs,
                rays=level0.rays,
                field=hull_field,
                slides=self.config.stage.features.slide,
                pickups=self.config.stage.features.drops,
                sights=self.config.sights,
                jumps=self.config.jumping,
                launcher=self._throws and self.explosives.launcher,
            )
        return Level0Hook(
            self.policies,
            self.attack_team,
            None,
            (),
            scripted_teams=(self.attack_team, self.defend_team),
            # The bots' intents reach their motor as late as level 1's orders reach level 0.
            latency=latency_steps(ORDER_LATENCY, TICK),
            knobs=knobs,
            field=hull_field,
            jumps=self.config.jumping,
            pickups=self.config.stage.features.drops,
            sights=self.config.sights,
        )

    def order_pickups(self, has: Any, point: Any, kind: Any, side: Side = "attack") -> None:
        """Hand pickup orders to the bots of `side`, as level 1 gives them: whether each bot has one (R x P),
        where the item lies (R x P x 3) and its kind (R x P, `jaxdrops.FIREARM` or `GRENADE`). An order stands until the
        next call. The commander orders no pickup, and the scripted skills give none, so only a caller that plays a
        level 1 under this environment has any."""
        own = self.batch.hook_state[0]
        if PICKUP_HAS not in own:
            raise Level2EnvError("this stage has no items to pick up")
        for name, value in ((PICKUP_HAS, has), (PICKUP_POINT, point), (PICKUP_KIND, kind)):
            # The hook plays every bot of the round, in the order of the batch.
            leaf = np.array(own[name])
            leaf[:, self._sides[side].players] = value
            own[name] = leaf

    def _commanded_teams(self) -> tuple[int, ...]:
        return (self.attack_team, *((self.defend_team,) if self._defenders_commanded else ()))

    def _policies(self, agents: int, hull_field: HullField | None) -> tuple[dict[int, JaxTeam], list[int], list[int]]:
        """The scripted policy of each team, the areas their walks go to, and those that only stock bots go to."""
        sim, config = self.sim_map, self.config
        # The scripted bots read no `choices`.
        attack = self.tables._replace(choices=None)
        defend = by_map(sim, ("defend tables", repr(config.scripted)), lambda: defend_tables(sim, config.scripted))
        # A bot walks only to an area that is named here: every area an order can name, and where a leave of it goes.
        places = [np.asarray(t).ravel() for t in (attack.zone, attack.resupply, attack.shelter) if t is not None]
        zones: np.ndarray[Any, Any] = np.unique(np.concatenate(places))
        orderable = by_map(sim, "area centers", lambda: area_centers(sim))
        outside = np.asarray(_outside(orderable, jnp.asarray(zones[zones >= 0], jnp.int32)))
        named = np.concatenate(
            [np.asarray(t).ravel() for t in (attack.waypoints, defend.holds, defend.objective, zones, outside)]
        )
        looks = jnp.asarray(
            [st.objective.position if st.objective is not None else (np.nan, np.nan, np.nan) for st in sim.stages]
            or [(np.nan, np.nan, np.nan)],
            jnp.float32,
        )
        self._walkable = frozenset(np.unique(named[named >= 0]).tolist())
        self._goals = self._walkable & self._area_index.keys()
        if size := room(hull_field, "policy", 0):
            # The state has the waypoints of a bot's route, so beside other maps the tables have one size.
            attack = attack.padded(functools.partial(filled_up, size))
            defend = defend.padded(functools.partial(filled_up, size))
        width = attack.waypoints.shape[2]

        charges = None
        if self._throws and self.explosives.c4 and self._blast_tables is not None:
            radius = explosive_facts()[default_definitions()["c4"]]["radius"].value
            charges = charge_tables(sim, self._blast_tables, radius, self._walkable)

        def attack_init(players: int) -> CommandedState:
            return CommandedState(
                no_orders(players),
                jnp.zeros(players, jnp.float32),
                jnp.zeros(players, jnp.int32),
                no_orders(players),
                jnp.zeros(players, jnp.int32),
                skill_state(players, agents, width),
                # A learned level 1 has a state of its own.
                None
                if self.lower.level0 is None or self.lower.level1 is not None
                else _first_order(players, self._throws),
                None if charges is None else jnp.full(players, jnp.nan, jnp.float32),
            )

        def defend_init(players: int) -> LayeredState:
            return LayeredState(defend_state(players), skill_state(players, agents, 1))

        commanded = JaxTeam(
            functools.partial(
                _commanded_attack_throwing if self._throws else _commanded_attack_plain,
                jax.tree_util.tree_map(jnp.asarray, (attack, looks, orderable, charges)),
            ),
            attack_init,
            layered_params(config.scripted, SkillParams()),
        )
        scripted = JaxTeam(
            layered_defenders(defend, looks), defend_init, layered_params(config.scripted, SkillParams())
        )
        stock_targets: list[int] = []
        if self.config.stock_defenders:
            stock = stock_tables(sim, self._throw_matrix)
            # Without a walk to it a bot stands where it is and keeps the goal it cannot reach.
            stock_targets = named_areas(stock)
            if places := room(hull_field, "places", 0):
                stock = stock.filled_up(places, room(hull_field, "areas", len(sim.areas)))
            scripted = JaxTeam(
                stock_defenders(stock), stock_state, played_stock_params(self.config.stock_settings, self.settings)
            )
        teams = {self.attack_team: commanded, self.defend_team: commanded if self._defenders_commanded else scripted}
        if self.lower.level1 is not None:
            # The learned level 1 walks to every area.
            self._walkable = frozenset(self._area_index)
        return teams, sorted({int(a) for a in named if a >= 0}), stock_targets

    # -- the commander's side

    @property
    def time(self) -> float:
        return float(self.batch.time)

    @property
    def done(self) -> bool:
        return bool(self.batch.finished)

    @property
    def ignored_goals(self) -> dict[Side, int]:
        """How often a bot of each side was sent to an area that the walk table does not hold, over all rounds: it
        stays where it is. Expected 0, but for a learned commander, whose orders can name any area."""
        own = next(o for o in self.batch.hook_state if f"{IGNORED_GOALS}.{self.attack_team}" in o)
        teams: dict[Side, int] = {"attack": self.attack_team, "defend": self.defend_team}
        return {side: int(np.asarray(own[f"{IGNORED_GOALS}.{team}"]).sum()) for side, team in teams.items()}

    def _players(self, side: Side = "attack") -> np.ndarray[Any, Any]:
        return self._sides[side].players

    def _check_commanded(self, side: Side) -> None:
        if not self._sides[side].commanded:
            raise Level2EnvError(f"the {side} side is scripted in this environment")

    def settings_vector(self) -> np.ndarray[Any, Any]:
        """The played server settings as the commander reads them (`mapgen.sim.settings.SETTING_TABLE`)."""
        return np.array(setting_inputs(setting_values(self.settings)), np.float32)

    def observation(self, side: Side = "attack") -> CommanderObs:
        """What the commander of `side` sees now. The key changes with each decision."""
        self._check_commanded(side)
        batch, rounds = self.batch, self.config.rounds
        state = batch.state
        players = self._players(side)
        stage = np.asarray(peek(state, "stage"), np.int32)
        skill = np.asarray(self.episode.skill, np.float32)
        told = self.memory.delivered(batch, self._sides[side].team, self._decisions)
        keys = jax.vmap(lambda k: jax.random.fold_in(k, self._decisions))(self._keys)
        if side == "defend":
            keys = jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys)
        return observe(
            CommanderKnowledge(
                own=CommanderOwn(
                    skill=jnp.broadcast_to(skill[players], (rounds, len(players))),
                    knobs=jnp.broadcast_to(
                        jnp.asarray(self.episode.knobs.vector(), jnp.float32), (rounds, len(KNOB_NAMES))
                    ),
                    kit=None
                    if self._kits is None
                    else jnp.asarray(peek(state, "kit_block")[:, players])
                    if self.shop is not None
                    else jnp.asarray(self._kits[peek(state, "kit_row")[:, players]])
                    if self.kits is not None
                    else jnp.broadcast_to(jnp.asarray(self._kits[players]), (rounds, len(players), KIT_WIDTH)),
                ),
                team=CommanderChannels(
                    stage=jnp.asarray(stage),
                    stage_time=jnp.asarray(np.float32(self.time) - self._stage_began()),
                    objective_progress=jnp.asarray(np.asarray(peek(state, "objective_progress"), np.float32)),
                    counterattack=jnp.asarray(peek(state, "counterattack")),
                    **told._asdict(),
                ),
                map=CommanderMap(
                    time=jnp.full(rounds, self.time, jnp.float32),
                    side=jnp.full(rounds, float(side == "defend"), jnp.float32),
                    settings=jnp.broadcast_to(
                        jnp.asarray(self.settings_vector(), jnp.float32), (rounds, len(SETTING_NAMES))
                    ),
                    takes_cache=jnp.asarray(self._is_cache[stage]),
                    cache_place=jnp.asarray(self._cache_place[stage]),
                    cache_health=jnp.where(jnp.asarray(self._is_cache[stage]), self.settings.cache_health, 0.0).astype(
                        jnp.float32
                    ),
                ),
                key=keys,
                round_key=self._keys,
            )
        )

    def set_orders(self, orders: Orders, *, decision: int | None = None, side: Side = "attack") -> None:
        """Give the bots of `side` (the attackers by default) these orders (R x P arrays). The level-1 skills
        play them from the next tick.
        `decision` is the index of the decision that made them (the current one by default); it seeds the jitter.

        Each order, its utility included, waits until its start time; until then the bot goes on with the order it had
        (`CommandedState`). A bot whose order is the same as its standing one keeps its start time, unless the stage
        changed. Any other order starts at the `departures` of the new orders. A throw that still waits stays ordered
        when the same order comes again without a utility."""
        self._check_commanded(side)
        orders = self._checked(orders, side)
        at = self._commanded_teams().index(self._sides[side].team)
        self.memory.give(self.batch, at, orders, self._decisions if decision is None else decision)

    def _checked(self, orders: Orders, side: Side) -> Orders:
        """The orders as the bots of `side` hold them."""
        names = order_fields(no_orders(1))
        if order_fields(orders) != names:
            raise Level2EnvError(f"orders must hold exactly the fields {list(names)}")
        shape = (self.config.rounds, len(self._sides[side].players))
        for name in names:
            if np.shape(getattr(orders, name)) != shape:
                found = np.shape(getattr(orders, name))
                raise Level2EnvError(f"orders.{name} must have shape {shape}, not {found}")
        self._name_goals(orders)
        types = no_orders(1)
        return Orders(**{name: jnp.asarray(getattr(orders, name), getattr(types, name).dtype) for name in names})

    def _walk_to(self, goal: int) -> np.ndarray[Any, Any]:
        """The seconds of the walk from each area (by index) to the goal area `goal` (an id); inf with none."""
        if goal not in self._walk_seconds:
            known = goal in self._area_index
            self._walk_seconds[goal] = (
                seconds_to(self._walk_graph, self._area_index[goal])
                if known
                else np.full(len(self.sim_map.areas), np.inf)
            )
        return self._walk_seconds[goal]

    def standing_orders(self, side: Side = "attack") -> Orders:
        """The orders the bots of `side` hold now, R x P."""
        self._check_commanded(side)
        team = self._sides[side].team
        own = self._order_state()
        return Orders(*(own[f"state.{team}.{k}"] for k in range(len(self._order_names))))

    def move_areas(self, side: Side = "attack") -> np.ndarray[Any, Any]:
        """The area each bot's level-1 skill last sent it to (-1 for none), R x P."""
        return np.asarray(self.batch.hook_state[0][f"move_area.{self._sides[side].team}"])

    def tick(self) -> None:
        """One level-1 step (a decision step of the policies). Its outcomes go to the step's reward."""
        self._ticks(self.batch.frames(1) if self.level1 is None else self._level1_step(self.level1))

    def _ticks(self, frames: Iterator[int]) -> int:
        """Go through ticks that were played with no order given in between, and work out what the commanders and the
        reward need of each; how many there were."""
        played, before = 0, self._score()
        for _ in frames:
            played += 1
        if played:
            now = self._score()
            brought = {name: now[name] - before[name] for name in now}
            attack = score_reward(brought, self.config.reward)
            self._reward += np.stack([attack, -attack])
            self._credit += np.stack([brought[f"score.{name}"] for name in MEMBER_SCORES])
        return played

    def _score(self) -> dict[str, np.ndarray[Any, Any]]:
        """What the rounds have brought since their start (`mapgen.sim.level2memory`)."""
        own = self.batch.hook_state[self._memory]
        return {name: peek(own, name).astype(np.int64) for name in SCORE_READ}

    def _level1_step(self, level1: Level1Env) -> Iterator[int]:
        """One decision step of the learned level 1: the orders that start now reach it, it decides for each commanded
        side from its own reading, and level 0 plays the tick."""
        actions = {}
        # Level 1 reads the orders ahead of the tick that would put them in force.
        for at in range(len(self._commanded_teams())):
            self.memory.give(self.batch, at)
        for side in self._sides.values():
            if side.commanded:
                self._start_due_orders(level1, side)
                actions[side.team] = self.lower.act(level1.observation(side.team))
        level1.step(actions.get(LEARNER_TEAM), actions.get(OPPONENT_TEAM), report=self.attack_team)
        yield self.batch.tick

    def _start_due_orders(self, level1: Level1Env, side: _SideState) -> None:
        """Hand level 1 the orders of `side` whose start time has come (`mapgen.sim.level2held.start_due`)."""
        level1._utility_given = True  # so it follows the throws that these orders ask for
        batch, own = self.batch, self._order_state()
        state = {name: v for name, v in device_tree(own).items() if name.startswith(f"state.{side.team}.")}
        core = {name: v for name, v in device_tree(batch.state).items() if name in level2held.CORE_KEYS}
        at = self.charge_hook
        charge = None if at is None else device_tree(batch.hook_state[at])["charge_order"]
        changes, level1.remembers, charge = level2held.start_due_now(
            level2held.Starts(side.team, tuple(int(p) for p in side.players)),
            self.route_tables(),
            self._centers,
            state,
            level1.remembers,
            core,
            charge,
            batch.tick,
        )
        own.update(changes)
        if at is not None:
            batch.hook_state[at]["charge_order"] = charge

    @functools.cached_property
    def charge_hook(self) -> int | None:
        """Which hook takes the area of each bot's charge order (``charge_order``); None without charges."""
        if not self.explosives.c4:
            return None
        found = (i for i, own in enumerate(self.batch.hook_state) if "charge_order" in own)
        return next(found, None)

    def route_tables(self) -> level2held.RouteTables:
        """What a learned level 1 reads of the routes to the areas that an order can name."""
        level1 = self.level1
        assert level1 is not None
        on = tuple(bool(k) for k in level1.explosives.enabled())
        key = tuple(sorted(self._goals)), on
        found = self._shared.routes.get(key)
        if found is None:
            assert level1._areas is not None
            found = level2held.route_tables(
                level1._nav_graph,
                level1._areas.ids,
                self.batch.geometry.ids,
                key[0],
                self.tables.waypoints,
                self.tables.lengths,
                np.pad(on, (0, len(ALL_KINDS) - len(on))),
            )
            self._shared.routes[key] = found
        return found

    def _stage_began(self) -> np.ndarray[Any, Any]:
        """The game second at which each round's stage began."""
        return (self._score()["score.stage_tick"] * TICK).astype(np.float32)

    def group_credit(self, side: Side | None = None) -> np.ndarray[Any, Any]:
        """The reward of each group of `side` (the learner's by default) in the last step, R x `MAX_GROUPS`.

        A group is credited with the outcomes of its own members only: the enemy lives they took and the own
        lives they lost, at the reward weights' life term, and each objective that one of them took (the
        objective term once, however many members stood in its zone). A bot with no order is in group 0."""
        side = side or self.config.learner
        w, mine = self.config.reward, self._sides[side]
        kills, lost, took = (c[:, mine.players] for c in self._credit)
        group = np.clip(np.asarray(self.standing_orders(side).group), 0, MAX_GROUPS - 1)
        out = np.zeros((self.config.rounds, MAX_GROUPS))
        for g in range(MAX_GROUPS):
            member = group == g
            out[:, g] = w.life * ((kills - lost) * member).sum(axis=1) + w.objective * np.where(member, took, 0.0).max(
                axis=1
            )
        return out

    def spirit_credit(self, team_spirit: float, side: Side | None = None) -> np.ndarray[Any, Any]:
        """The credit each bot's group learns from in the last step (R x P): `team_spirit` (tau) times the team's
        reward plus (1 - tau) times the group's own credit."""
        side = side or self.config.learner
        team = self._reward[0] if side == "attack" else self._reward[1]
        group = np.clip(np.asarray(self.standing_orders(side).group), 0, MAX_GROUPS - 1)
        own = np.take_along_axis(self.group_credit(side), group, axis=1)
        return np.asarray(team_spirit * team[:, None] + (1.0 - team_spirit) * own)

    def member_credit(self) -> MemberCredit:
        """What each agent's own actions did in the last step."""
        return MemberCredit(self._credit[0].copy(), self._credit[1].copy(), self._credit[2].copy())

    def _ask(self, side: Side, commander: CommanderPolicy | None) -> bool:
        """Ask the commander of `side` when its re-plan is due (its `replan_interval` knob); whether it was asked."""
        mine = self._sides[side]
        if commander is None or not mine.commanded or self.time + 1e-6 < mine.next_replan:
            return False
        orders = self._checked(commander(self.observation(side)), side)
        self.memory.send(self.batch, mine.team, orders, self._decisions)
        mine.next_replan = self.time + max(self.episode.knobs.replan_interval, COMMANDER_STEP)
        return True

    def step(self, commander: CommanderPolicy | None = None, opponent: CommanderPolicy | None = None) -> StepReward:
        """Ask the commanders when their re-plans are due, then play one second.

        `commander` leads the learner's side (`Level2Config.learner`) and `opponent` the other side, when it is
        commanded; a commanded side with no policy keeps its standing orders. The reward is the outcomes of that
        second, the attackers' and the defenders' (the opposite): `StepReward.of(side)` is a side's own."""
        return play_alone(self.playing(commander, opponent))

    def playing(
        self, commander: CommanderPolicy | None = None, opponent: CommanderPolicy | None = None
    ) -> Playing[StepReward]:
        """`step` as a play that can go side by side with those of other environments. The scripted skills play the
        second in one call to the device: an order that waits out its latency comes into force inside it. A learned
        level 1 decides in every tick, so there each is played by itself, outside the calls that environments share."""
        other: Side = "defend" if self.config.learner == "attack" else "attack"
        # The orders are for bots that have their kits.
        self._choose_kits(self.config.learner, commander)
        self._choose_kits(other, opponent)
        asked_learner = self._ask(self.config.learner, commander)
        if self._ask(other, opponent) or asked_learner:
            self._decisions += 1
        self._reward[:] = 0.0
        self._credit[:] = 0.0
        left = max(1, round(COMMANDER_STEP / max(TICK, DECISION_STEP)))
        while left > 0 and not self.done:
            if self.level1 is None:
                left -= self._ticks((yield self.batch, left))
            else:
                left -= self._ticks(self._level1_step(self.level1))
        return StepReward(self._reward[0].copy(), self._reward[1].copy())

    def play(self, commander: CommanderPolicy | None, seconds: float | None = None) -> None:
        """Step until the rounds end or `seconds` of game time have passed."""
        limit = math.inf if seconds is None else self.time + seconds
        while not self.done and self.time < limit - 1e-6:
            self.step(commander)

    # -- saved round states

    def _refuse_saving(self) -> None:
        if self.level1 is not None:
            raise Level2EnvError("a round over a learned level 1 has no saved state: level 1 keeps memories of its own")

    def save(self) -> RoundState:
        """The state of every round now, to start another environment from (`load`). Save between steps."""
        self._refuse_saving()
        batch = self.batch
        arrays: dict[str, np.ndarray[Any, Any]] = {f"core.{k}": np.array(v) for k, v in batch.state.items()}
        for i, hook in enumerate(batch.hook_state):
            arrays.update({f"hook.{i}.{k}": np.array(v) for k, v in hook.items()})
        sides: dict[str, Any] = {}
        for name, side in self._sides.items():
            sides[name] = {"next_replan": side.next_replan}
        meta = {
            "map": self.sim_map.map_name,
            "stage": self.config.stage.name,
            "seed": self.seed,
            "rounds": self.config.rounds,
            "tick": batch.tick,
            "decisions": self._decisions,
            "episode": repr(self.episode),
            "learner": self.config.learner,
            "sides": sides,
        }
        return RoundState(meta, arrays)

    def load(self, saved: RoundState) -> None:
        """Go on from a saved state. This environment must be built as the saved one was: the same map, stage,
        seed, rounds and episode."""
        batch, meta = self.batch, saved.meta
        wanted = {
            "map": self.sim_map.map_name,
            "stage": self.config.stage.name,
            "seed": self.seed,
            "rounds": self.config.rounds,
            "episode": repr(self.episode),
            "learner": self.config.learner,
        }
        for key, value in wanted.items():
            if meta.get(key) != value:
                raise Level2EnvError(f"the saved state is of another {key}: {meta.get(key)!r}, not {value!r}")
        arrays = saved.arrays
        state = {k[5:]: v for k, v in arrays.items() if k.startswith("core.")}
        if sorted(state) != sorted(batch.state) or any(state[k].shape != batch.state[k].shape for k in state):
            raise Level2EnvError("the saved state does not fit this environment")
        batch.state = {k: state[k].astype(batch.state[k].dtype).copy() for k in batch.state}
        for i, hook in enumerate(batch.hook_state):
            saved_hook = {k[len(f"hook.{i}.") :]: v for k, v in arrays.items() if k.startswith(f"hook.{i}.")}
            if sorted(saved_hook) != sorted(hook) or any(saved_hook[k].shape != np.shape(hook[k]) for k in hook):
                raise Level2EnvError("the saved state does not fit this environment")
            batch.hook_state[i] = {k: saved_hook[k].astype(np.asarray(hook[k]).dtype).copy() for k in hook}
        batch.tick = int(meta["tick"])
        self._decisions = int(meta["decisions"])
        for name, side in self._sides.items():
            info = meta["sides"][name]
            side.next_replan = float(info["next_replan"])
        self._name_drawn_kits()
        self._reward[:] = 0.0
        self._credit[:] = 0.0

    def _name_drawn_kits(self) -> None:
        """In a round that began with drawn kits a bot has the class of its drawn kit, so its commander is first asked
        at its next death or resupply. Asked at once, the choice would wait and be judged by a life with another kit."""
        if self.shop is None or self.batch.tick == 0:
            return
        assert self.kits is not None
        state = self.batch.state
        rules = self.batch.hook_state[self.batch.hooks.index(self.rules)]
        plays = np.asarray(rules["present"]) if "present" in rules else np.ones(np.shape(state["alive"]), bool)
        rows = np.asarray(state["kit_row"])
        own = self.batch.hook_state[self.memory.kit_hooks(self.batch).kits]
        chosen = np.array(own["choice_class"])
        templates = [template for _, template in self.shop.classes]
        if len({*templates}) < len(templates):
            raise Level2EnvError("a class is on both teams' lists: its kits do not tell the team")
        names = live_classes.names(self.shop.pool.classes)
        # The shop class of each class; -1 for one that no player can take.
        classes = np.asarray([templates.index(name) if name in templates else -1 for name in names], np.int32)
        for side in self._sides.values():
            p = side.players
            drawn = classes[self.kits.kit_class[rows[:, p]]]
            chosen[:, p] = np.where((chosen[:, p] < 0) & plays[:, p], drawn, chosen[:, p])
        own["choice_class"] = chosen

    @functools.cached_property
    def _order_names(self) -> tuple[str, ...]:
        """The names of the order fields of this environment, in the order of the level-1 hook's state."""
        return tuple(order_fields(no_orders(1)))

    @classmethod
    def from_state(
        cls,
        sim_map: SimMap,
        config: Level2Config,
        saved: RoundState,
        *,
        explosive_tables: ExplosiveTables | None = None,
        episode: Episode | None = None,
    ) -> Level2Env:
        """An environment that starts from `saved`: the seed is the saved one, and the episode is the one it
        samples unless the caller gives that episode."""
        env = cls(sim_map, config, int(saved.meta["seed"]), explosive_tables=explosive_tables, episode=episode)
        env.load(saved)
        return env

    def outcomes(self) -> list[dict[str, Any]]:
        """The checkpoint rules' result of each round."""
        out = self.rules.document(self.batch)["rounds"]
        assert isinstance(out, list)
        return out


def start_time(seed: int, limit: float) -> float:
    """The game second a mid-round start is saved at: a whole second from the seed, from the first commander step
    up to `limit` (exclusive)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
    return float(rng.integers(max(1, math.ceil(COMMANDER_STEP)), max(2, math.ceil(limit))))


def saved_scripted_round(
    sim_map: SimMap,
    config: Level2Config,
    seed: int,
    at: float,
    training_maps: Sequence[str],
    *,
    explosive_tables: ExplosiveTables | None = None,
) -> RoundState:
    """The state of the scripted rounds (the scripted attack commander against the scripted defenders) on
    `sim_map` after `at` game seconds. The map must be one of `training_maps`: held-out maps never give a start."""
    if sim_map.map_name not in training_maps:
        raise Level2EnvError(f"map {sim_map.map_name!r} is not a training map, so no round state is saved from it")
    scripted = replace(config, learner="attack", opponent_commanded=False)
    env = Level2Env(sim_map, scripted, seed, explosive_tables=explosive_tables)
    env.play(scripted_commander(env.sim_map, scripted.scripted, env.tables), seconds=at)
    return env.save()


__all__ = [
    "COMPOSITIONS",
    "CONTRACT_FIELDS",
    "GOAL_HOLD",
    "GOAL_KINDS",
    "GOAL_LEAVE",
    "GOAL_MOVE",
    "GOAL_NONE",
    "GOAL_TAKE",
    "KIT_STAGE",
    "KNOB_NAMES",
    "LEVEL2_STAGES",
    "MAX_GROUPS",
    "SETTING_NAMES",
    "SIDES",
    "URGENCIES",
    "UTILITY_NONE",
    "CommanderChannels",
    "CommanderKnobs",
    "CommanderKnowledge",
    "CommanderMap",
    "CommanderObs",
    "CommanderOwn",
    "CommanderPolicy",
    "Episode",
    "KitRequest",
    "Level2Config",
    "Level2Env",
    "Level2EnvError",
    "MemberCredit",
    "Orders",
    "RewardWeights",
    "RoundState",
    "Side",
    "StepReward",
    "area_centers",
    "contract_goals_of",
    "join_level2_maps",
    "no_orders",
    "observe",
    "order_fields",
    "ordered_of",
    "reaction_of",
    "sample_episode",
    "saved_scripted_round",
    "scripted_commander",
    "start_time",
    "watch_points",
]
