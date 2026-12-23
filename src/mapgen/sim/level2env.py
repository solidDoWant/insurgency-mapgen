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
one). `depart_times` turns delays and syncs into start times when orders change; a synced bot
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
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from mapgen.sim import breakage, habits, kit_draw, kit_table, kit_values, level1guns, level2lower, weapon_stats
from mapgen.sim.agentspec import AgentSpec
from mapgen.sim.cacheattack import cache_needs, cache_plan, cache_reach, goes_on, resupply_areas, shelter_areas
from mapgen.sim.climbs import ClimbFeatures
from mapgen.sim.constants import TICK
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.explosive_use import GONE_OFF, KINDS, LAUNCHER, PENDING, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.guns import Gun
from mapgen.sim.hullfield import HullField
from mapgen.sim.jaxbatch import IGNORED_GOALS, JaxBatch, JaxCheckpointRules, JaxEngagement, JaxPolicies, JaxTeam, peek
from mapgen.sim.jaxexplosives import NO_CHARGE, JaxExplosives
from mapgen.sim.jaxkits import JaxKitChange, JaxKits
from mapgen.sim.jaxlayered import (
    LayeredParams,
    LayeredState,
    layered_defenders,
    layered_params,
)
from mapgen.sim.jaxmotor import SLACK, IntentArrays, scripted_command
from mapgen.sim.jaxprotection import JaxSpawnProtection
from mapgen.sim.jaxresupply import JaxResupply
from mapgen.sim.jaxscripted import (
    AttackTables,
    attack_tables,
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
from mapgen.sim.jumplinks import without_jumps
from mapgen.sim.kit_draw import Pool
from mapgen.sim.kit_items import MAX_CHOICES, Shop, live
from mapgen.sim.kit_table import LIVES, KitTable, Wardrobe
from mapgen.sim.kitreport import COMMANDER, REPORTED_KINDS, KitReports, kit_stats, reported_counts
from mapgen.sim.kits import SECURITY_VEST, attacker_weapons, defender_weapons, insurgent_vest, kit_guns
from mapgen.sim.launcher_flight import INTERIM_LAUNCHER_SPREAD
from mapgen.sim.level0hook import (
    PICKUP_HAS,
    PICKUP_KIND,
    PICKUP_POINT,
    Level0Hook,
    latency_steps,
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
from mapgen.sim.level1order import NO_ORDER, GoalOrder
from mapgen.sim.loadout import engagement_class
from mapgen.sim.map import SimMap, sim_cache_dir
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
    GOAL_KINDS,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NONE,
    GOAL_STATUS_BLOCKED,
    GOAL_STATUS_DONE,
    GOAL_STATUS_IN_PROGRESS,
    GOAL_STATUS_NONE,
    GOAL_TAKE,
    URGENCIES,
    UTILITY_C4,
    UTILITY_DEADLINE,
    UTILITY_NONE,
    UTILITY_STATUS_DONE,
    UTILITY_STATUS_FAILED,
    UTILITY_STATUS_NONE,
    UTILITY_STATUS_PENDING,
)
from mapgen.sim.policy import DECISION_STEP, ENGAGEMENT_CLASSES, TeamObservations
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import (
    EXAM_LOW_LIGHT,
    LOW_LIGHT,
    ROUND_SERVER,
    Darkness,
    GameSettings,
    Level0Knobs,
    sample_settings,
)
from mapgen.sim.sidebyside import Playing, play_alone
from mapgen.sim.sightings import KnownEnemies, SightingQueue
from mapgen.sim.simdevice import on_sim_device
from mapgen.sim.skill_params import SkillParams
from mapgen.sim.soundreport import SOUND_KINDS, SoundReports, Sounds, team_sounds
from mapgen.sim.spawnplaces import spawning
from mapgen.sim.throwcache import saved_tables
from mapgen.sim.utilityorder import ordered_item_went_off
from mapgen.sim.walks import WalkGraph, walk_graph
from mapgen.sim.weapon_stats import KIT_WIDTH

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
SETTING_NAMES: Final = (
    "capture_time",
    "cache_destroy_time",
    "counterattack_delay",
    "counterattack_duration",
    "bm2_respawn",
)
# Seconds of play between two commander calls at the shortest re-plan interval.
COMMANDER_STEP: Final = 1.0
# The checkpoint rules' round outcome when the defenders retake the objective.
_RETAKEN: Final = 2
# What `Level2Env.tick` reads of the core state and of the explosives' state after every step.
CORE_READ: Final = (
    "alive",
    "area_index",
    "counterattack",
    "kit_row",
    "night_vision_gear",
    "objective_progress",
    "positions",
    "respawns",
    "resupplied",
    "round_over",
    "seen_enemy",
    "sight",
    "stage",
    "stages_done",
)
EXPLOSIVES_READ: Final = (
    "blast_tick",
    "command_kind",
    "command_state",
    "command_target",
    "command_tick",
    "count",
    "drop_area",
    "drop_tick",
    "local",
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
    rounds: int = 4
    time_limit: float | None = None
    # The settings the stages' switches start from: the round server's, with counterattacks allowed.
    settings: GameSettings = field(default_factory=lambda: replace(ROUND_SERVER, counterattack_disable=False))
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
    # Which settings those stock bots have: our servers' (exams), the game's, or a draw between the two (training).
    stock_settings: SettingsChoice = "server"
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
        if self.kit_budget is not None and (not self.drawn_kits or self.kit_budget < 0):
            raise Level2EnvError("kit_budget needs the drawn kits and must be at least 0")
        if (
            self.defender_range is not None
            and not 1 <= self.defender_range[0] <= self.defender_range[1] <= self.defenders
        ):
            raise Level2EnvError("defender_range must be (fewest, most), from 1 up to `defenders`")
        if self.choose_kits and not (self.drawn_kits and any(self.stage.features.explosives.enabled())):
            raise Level2EnvError("choose_kits needs the drawn kits and a stage with explosives")
        if self.choose_kits and self.learned_below:
            # The gun tables of a learned level do not take a new kit while the round runs.
            raise Level2EnvError("choose_kits does not play over learned lower levels yet: turn it off")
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

    def settings_vector(self) -> list[float]:
        return [float(getattr(self.settings, name)) for name in SETTING_NAMES]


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
    # The stage's switches decide whether counterattacks happen; the draw covers the rest.
    settings = replace(
        sample_settings(int(rng.integers(2**31 - 1)), config.settings),
        counterattack_disable=config.settings.counterattack_disable,
    )
    drawn: dict[str, float] = {}
    for name in KNOB_NAMES:
        lowest, highest = config.knob_ranges[name]
        value = float(rng.uniform(lowest, highest))
        drawn[name] = float(round(value)) if name in _WHOLE_KNOBS else value
    return Episode(composition, tuple(float(s) for s in skill), settings, CommanderKnobs(**drawn), low_light=None)


def draw_defenders(config: Level2Config, seed: int) -> tuple[int, ...] | None:
    """How many defenders each round plays with: drawn from `defender_range`, or None to play them all."""
    if config.defender_range is None:
        return None
    low, high = config.defender_range
    rng = np.random.default_rng(np.random.SeedSequence([seed, 7]))
    return tuple(int(n) for n in rng.integers(low, high + 1, config.rounds))


def reaction_of(skill: float) -> float:
    """The reaction time of a bot of that skill (0, the worst, to 1, the best), seconds."""
    return knobs_at(skill).reaction_time


class Orders(NamedTuple):
    """One order per attacker (P, or R x P in a batch): its `group`, goal `area` (a nav area id, -1 for
    none), `route` (an index in the stage's routes, -1 for the shortest walk), `start_delay` (game seconds after
    the decision) and `sync_with` (a group the bot arrives with, -1 for none), `utility` (`UTILITY_NONE`, or 1 + an
    explosive kind: the bot throws one at `utility_area`, a nav area id) and `utility_area` (-1 for none). A
    utility order the stage or the bot's kit does not allow is masked off when the orders are set.

    The level contract's fields: `goal_kind` (`GOAL_*`; none is no order), `urgency` (one of `URGENCIES`), and
    the watch, `watch_group` (a group whose goal area the bot watches, -1 for none) or else `watch_area` (a nav
    area id, -1 for none)."""

    group: Any
    area: Any
    route: Any
    start_delay: Any
    sync_with: Any
    utility: Any
    utility_area: Any
    goal_kind: Any
    urgency: Any
    watch_group: Any
    watch_area: Any


CONTRACT_FIELDS: Final = ("goal_kind", "urgency", "watch_group", "watch_area")


def order_fields(orders: Orders) -> tuple[str, ...]:
    """The names of the fields `orders` holds."""
    return tuple(name for name in Orders._fields if getattr(orders, name) is not None)


def ordered_of(orders: Orders) -> Any:
    """Whether each bot has an order: it has a goal kind."""
    return orders.goal_kind != GOAL_NONE


def no_orders(players: int) -> Orders:
    return Orders(
        jnp.zeros(players, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.zeros(players, jnp.float32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, UTILITY_NONE, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, GOAL_NONE, jnp.int32),
        jnp.zeros(players, jnp.float32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
    )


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
    i = jnp.clip(jnp.searchsorted(where.ids, area), 0, where.ids.shape[0] - 1)
    return jnp.where((where.ids[i] == area)[..., None], where.centers[i], jnp.nan)


def _outside(where: AreaCenters, area: Any) -> Any:
    """The area a leave of each `area` (P ids) goes to: the nearest other area of the map, by centre; -1 for none."""
    gap = jnp.linalg.norm(where.centers[None, :, :] - _center(where, area)[:, None, :], axis=-1)
    gap = jnp.where(jnp.isnan(gap) | (where.ids[None, :] == area[:, None]), jnp.inf, gap)
    return jnp.where(jnp.isfinite(gap).any(axis=1), where.ids[jnp.argmin(gap, axis=1)], -1)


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


_watched = jax.jit(jax.vmap(watch_points, in_axes=(0, None, 0)))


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


def depart_times(
    orders: Orders,
    travel: np.ndarray[Any, Any],
    now: float,
    jitter: np.ndarray[Any, Any] | None = None,
) -> np.ndarray[Any, Any]:
    """When each bot of one round leaves (game seconds, P): `now` plus its start delay, and for a bot that
    syncs with a group, late enough that it arrives with the last bot of that group, give or take its `jitter`
    (P, seconds; never before `now`).

    `travel` (P) is how many seconds each bot walks to its goal area."""
    delay = np.asarray(orders.start_delay, np.float64)
    group, sync = np.asarray(orders.group), np.asarray(orders.sync_with)
    ordered = np.asarray(ordered_of(orders))
    walk = np.asarray(travel, np.float64)
    leave = now + delay
    arrive = leave + walk
    out = leave.copy()
    shake = np.zeros(len(leave)) if jitter is None else np.asarray(jitter, np.float64)
    for b in range(len(leave)):
        members = ordered & (group == sync[b])
        if ordered[b] and sync[b] >= 0 and members.any():
            out[b] = max(leave[b], arrive[members].max() - walk[b] + shake[b], now)
    return out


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
    bound: tuple[AttackTables, Any, AreaCenters, bool],
    obs: TeamObservations,
    state: CommandedState,
    params: LayeredParams,
    key: jax.Array,
) -> tuple[Any, CommandedState]:
    tables, looks, where, throws = bound
    width = tables.waypoints.shape[2]
    due = obs.time >= state.depart_at - SLACK
    playing = jax.tree.map(lambda new, old: jnp.where(due, new, old), state.orders, state.playing)
    stage = jnp.where(due, state.stage, state.playing_stage)
    goals = contract_goals_of(playing, tables, looks, where, stage, width, team=state.orders)
    live = obs.alive & obs.active
    goals = goals._replace(kind=jnp.where(live, goals.kind, NO_GOAL).astype(jnp.int32))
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
    # An order for a charge is an order to use it: the bot lays it, and sets it off at the first decision at which the
    # blast does not reach the bot itself (`charge_hold` of the explosives). With no charge lying the ask does nothing.
    # In the area of the order the bot plants it instead, where a surface is near (`level0order.with_charge`). That
    # takes a few decisions, so this order stands; the bot has one charge.
    here = asked & (state.orders.utility == UTILITY_C4) & (state.orders.utility_area == obs.nav_area)
    orders = orders._replace(detonate=live, plant=here)
    if state.order is not None:
        # The learned level 0 reads them in its order.
        intents = intents._replace(detonate=live, plant=here, take_back=jnp.zeros_like(here))
    asked = asked & ~here
    spent = state.orders._replace(
        utility=jnp.where(asked, UTILITY_NONE, state.orders.utility).astype(jnp.int32),
        utility_area=jnp.where(asked, -1, state.orders.utility_area).astype(jnp.int32),
    )
    if state.order is not None:
        orders = left_to_level0(intents)
    order = None if state.order is None else intents
    return orders, CommandedState(spent, state.depart_at, state.stage, playing, stage, skill, order)


def _commanded_attack_throwing(
    bound: tuple[AttackTables, Any, AreaCenters], obs: TeamObservations, state: CommandedState, params: Any, key: Any
) -> tuple[Any, CommandedState]:
    """`_commanded_attack` with throws. Whether the bots throw is the function, not a bound value, so the policy
    hook can pass every bound value as a device input and batches on any map share the compiled steps."""
    return _commanded_attack((*bound, True), obs, state, params, key)


def _commanded_attack_plain(
    bound: tuple[AttackTables, Any, AreaCenters], obs: TeamObservations, state: CommandedState, params: Any, key: Any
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
    # The known-enemy tokens of the level contract (`sightings.known_enemies`), R x `KNOWN_ENEMY_SLOTS` (position
    # R x slots x 3), newest delivered sighting first: whether the slot holds one, the index of the reporting bot,
    # where it saw the enemy and the seconds since. None when the config's `contract` is off.
    known_enemy: Any = None
    known_enemy_reporter: Any = None
    known_enemy_position: Any = None
    known_enemy_age: Any = None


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


class CommanderKnowledge(NamedTuple):
    """Everything a commander knows. `observe` builds the observation from this alone, so no world field reaches
    a commander policy without passing through one of these parts. `key` is the decision's random key."""

    own: CommanderOwn
    team: CommanderChannels
    map: CommanderMap
    key: Any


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
        sound_place=team.sound_place,
        sound_amount=team.sound_amount,
        kit=own.kit,
        goal_status=team.goal_status,
        utility_status=team.utility_status,
        kit_report=team.kit_report,
        thrown=team.thrown,
        takes_cache=known.takes_cache,
        known_enemy=team.known_enemy,
        known_enemy_reporter=team.known_enemy_reporter,
        known_enemy_position=team.known_enemy_position,
        known_enemy_age=team.known_enemy_age,
    )


def _token_fields(tokens: KnownEnemies | None) -> dict[str, Any]:
    """The known-enemy fields of `CommanderChannels`; none set without tokens."""
    if tokens is None:
        return {}
    return {
        "known_enemy": jnp.asarray(tokens.known),
        "known_enemy_reporter": jnp.asarray(tokens.reporter),
        "known_enemy_position": jnp.asarray(tokens.position),
        "known_enemy_age": jnp.asarray(tokens.age),
    }


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


CommanderPolicy = Callable[[CommanderObs], Orders]


@functools.partial(jax.jit, static_argnames=("params",))
def _scripted_orders(tables: AttackTables, obs: CommanderObs, params: ScriptedParams) -> Orders:
    """The orders of `scripted_commander`: one compiled program for every map, as the tables are an argument."""
    group_size = max(params.group_size, 1)
    names = {name: i for i, name in enumerate(KNOB_NAMES)}

    def one(key: jax.Array, stage: jax.Array, knobs: jax.Array, players: int) -> Orders:
        routes_total = (tables.lengths[stage] > 0).sum()
        routes = jnp.minimum(routes_total, knobs[names["routes_considered"]].astype(jnp.int32))
        k = jnp.arange(tables.lengths.shape[1])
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
    orders = jax.vmap(lambda k, s, kn: one(k, s, kn, players))(obs.key, obs.stage, obs.knobs)
    return orders if tables.cache_reach is None else _with_cache_throws(tables, obs, orders)


def _with_cache_throws(tables: AttackTables, obs: CommanderObs, orders: Orders) -> Orders:
    """`orders` with the scripted way to destroy a cache (`cacheattack.cache_plan`), from what the bots reported."""
    held = obs.kit_report[..., : len(REPORTED_KINDS)] > 0
    held = held & ~((obs.thrown[..., None] >> jnp.arange(len(REPORTED_KINDS))) & 1).astype(bool)
    row = jnp.clip(jnp.searchsorted(tables.area_ids, obs.area), 0, tables.area_ids.shape[0] - 1)
    reach = tables.cache_reach[obs.stage[:, None], row] & (tables.area_ids[row] == obs.area)[..., None]
    # Before the first report no bot is known to hold nothing.
    told = (obs.kit_report != 0).any(axis=-1).any(axis=-1, keepdims=True)
    laid = ((obs.thrown >> CHARGE_LIES) & 1).astype(bool)
    plan = cache_plan(held, reach, obs.alive, obs.utility_status == UTILITY_STATUS_PENDING, told, laid=laid)
    cache = obs.takes_cache[:, None]
    target = tables.zone[obs.stage, 0][:, None]
    throws, stops = cache & plan.throws, cache & plan.stops & ~goes_on(held, obs.area, target)
    back = tables.resupply[obs.stage, 0][:, None]
    away = tables.shelter[obs.stage][:, None]
    back = jnp.where(plan.leaves, away, back)
    empty = cache & (plan.goes_back | plan.leaves) & (back >= 0)
    area = jnp.where(stops, obs.area, jnp.where(empty, back, orders.area))
    goal = jnp.where(stops, GOAL_HOLD, jnp.where(empty, GOAL_MOVE, orders.goal_kind))
    return orders._replace(
        area=area.astype(jnp.int32),
        goal_kind=goal.astype(jnp.int32),
        route=jnp.where(stops | empty, -1, orders.route).astype(jnp.int32),
        start_delay=jnp.where(stops, 0.0, orders.start_delay),
        utility=jnp.where(throws, plan.kind + 1, orders.utility).astype(jnp.int32),
        utility_area=jnp.where(throws, target, orders.utility_area).astype(jnp.int32),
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
    return lambda obs: _scripted_orders(tables, obs, params)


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

# What a commander's bots report (each R x P, position R x P x 3): alive, sees an enemy, nav area, position, and the
# goal status and the utility status of the level contract, and the kinds it threw for an order (`CommanderObs.thrown`).
# The bit of `CommanderObs.thrown` that says that a charge of the bot lies in the world, after those of the kinds.
CHARGE_LIES: Final = len(REPORTED_KINDS)
REPORT_FIELDS: Final = ("alive", "sees", "area", "position", "goal_status", "utility_status", "thrown")
# The arrays of `REPORT_FIELDS`.
Report = tuple[np.ndarray[Any, Any], ...]
# What a side keeps under the level contract to work out its bots' statuses (each R x P): whether the goal has no
# nav path, the utility order's status, kind, area and the tick it arrived, and (R x P x A) the area where each bot
# last saw each agent alive, -1 for one it never saw or saw die; and the kinds each bot threw for an order since the
# tick it last had its full kit, and that tick.
STATUS_FIELDS: Final = (
    "blocked",
    "utility_status",
    "utility_kind",
    "utility_area",
    "utility_since",
    "known_area",
    "thrown",
    "full_since",
)


def _no_status(shape: tuple[int, int], agents: int) -> dict[str, np.ndarray[Any, Any]]:
    """The `STATUS_FIELDS` of a side before any order: not blocked, no utility order and no enemy seen."""
    return {
        "known_area": np.full((*shape, agents), -1, np.int32),
        "blocked": np.zeros(shape, bool),
        "utility_status": np.full(shape, UTILITY_STATUS_NONE, np.int32),
        "utility_kind": np.full(shape, UTILITY_NONE, np.int32),
        "utility_area": np.full(shape, -1, np.int32),
        "utility_since": np.zeros(shape, np.int64),
        "thrown": np.zeros(shape, np.int32),
        "full_since": np.zeros(shape, np.int64),
    }


# What a side keeps of its chosen kits, in the order of a saved state.
_KIT_FIELDS: Final = ("kit_class", "kit_dead", "kit_sent")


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
    ordered_stage: np.ndarray[Any, Any]
    next_replan: float = 0.0
    # Orders waiting out the latency: (due time, orders, decision index), oldest first.
    pending: list[tuple[float, Orders, int]] = field(default_factory=list)
    # What the bots' reports said at each tick, and what the commander last got.
    snapshots: list[tuple[float, Report]] = field(default_factory=list)
    reported: Report | None = None
    # Under the level contract: the arrays of `STATUS_FIELDS`.
    status: dict[str, np.ndarray[Any, Any]] = field(default_factory=dict)
    # The bots' `kit` report events and what the commander got of them; None without the level contract.
    kit_reports: KitReports | None = None
    # With the level contract: the bots' sighting events, and the time of the side's last decision.
    sightings: SightingQueue | None = None
    # What the bots heard at each tick; None with `recent_fire` off.
    sounds: SoundReports | None = None
    decided_at: float = -math.inf
    # Of the kits that the commander chose, R x P: the class (a row of the shop, -1 before the first choice), whether
    # the dead bot has its next kit, and whether the bot is on its way to a resupply that it has a kit for.
    kit_class: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros((0, 0), np.int32))
    kit_dead: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros((0, 0), bool))
    kit_sent: np.ndarray[Any, Any] = field(default_factory=lambda: np.zeros((0, 0), bool))
    # The order each bot holds at a learned level 1, without its throw; None before the first, and with scripted skills.
    level1_orders: list[list[GoalOrder]] | None = None


@dataclass
class _MapTables:
    """What a map gives every episode on it, whatever the seed: built once per process."""

    source: SimMap  # kept so the cache key (its id) stays valid
    played: SimMap
    tables: AttackTables
    walk: WalkGraph
    walk_seconds: dict[int, np.ndarray[Any, Any]]
    # The throw and blast tables, built when a stage with explosives first asks for them.
    explosives: ExplosiveTables | None = None


MAP_CACHE_SIZE = 32
_MAP_TABLES: dict[tuple[int, Any, Any], _MapTables] = {}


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
            attack_tables(played, RouteBook(config.scripted)),
            walk_graph(played, "human"),
            {},
        )
        if len(_MAP_TABLES) >= MAP_CACHE_SIZE:
            _MAP_TABLES.clear()
        _MAP_TABLES[key] = found
    return found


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
        self._area_index = {a.id: i for i, a in enumerate(self.sim_map.areas)}
        self._centers = area_centers(self.sim_map)
        # Each bot plays a gun of its own (the attackers' slot weapons, the defenders' by their share of kills) with
        # that gun's cycle, magazine and reloads; a shot can hit a teammate.
        self.weapons = [*attacker_weapons(config.attackers), *defender_weapons(config.defenders)]
        guns = self._arm(agents)
        # R x A: the armour class (an index into `ARMOUR_CLASSES`) each bot wears in each episode.
        self.armour_class: np.ndarray[Any, Any] | None = (
            draw_armour_classes(self.weapons, seed, config.rounds) if config.armour_classes else None
        )
        self._build_batch(agents, first_round, explosive_tables, hull_field, guns)
        self._keys = jax.random.split(jax.random.key(seed), config.rounds)
        self._decisions = 0
        self._next_replan = 0.0
        self._sides: dict[Side, _SideState] = {}
        self._walk_graph, self._walk_seconds = shared.walk, shared.walk_seconds
        self._objectives = sum(st.objective is not None for st in self.sim_map.stages)
        self._reward = np.zeros((2, config.rounds), np.float64)
        self._last_stage = np.full(config.rounds, -1, np.int32)
        self._stage_began = np.zeros(config.rounds, np.float32)
        self._start_sides(len(agents))
        self._start_kit_reports()
        # What each agent's own actions did, over the last step; the kill counts the engagement hook has seen.
        self._credit = np.zeros((3, config.rounds, len(agents)), np.float64)
        self._engage = self.batch.hooks.index(next(h for h in self.batch.hooks if isinstance(h, JaxEngagement)))
        self._kills_seen = np.zeros((config.rounds, len(agents)), np.int64)
        self._zones = self.rules.zones()
        self._read_each_tick()
        self._before = self._where_now()
        self._note_stage()
        self._snapshot()

    def _start_sides(self, agents: int) -> None:
        """What each side's commander knows and has ordered at the start: nothing."""
        config = self.config
        sides: tuple[tuple[Side, int, bool], ...] = (
            ("attack", self.attack_team, True),
            ("defend", self.defend_team, self._defenders_commanded),
        )
        for side, team, commanded in sides:
            players = np.flatnonzero(self.batch.team == team)
            self._sides[side] = _SideState(
                team,
                players,
                commanded,
                np.full(config.rounds, -1, np.int32),
                status=_no_status((config.rounds, int(np.sum(self.batch.team == team))), agents),
                sightings=SightingQueue(config.rounds, len(players), self.seed, int(side == "defend"))
                if commanded
                else None,
                kit_class=np.full((config.rounds, len(players)), -1, np.int32),
                kit_dead=np.zeros((config.rounds, len(players)), bool),
                kit_sent=np.zeros((config.rounds, len(players)), bool),
            )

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
        # The orders of the commanded sides under a learned level 1, by the names of the scripted skills' state.
        self._held: dict[str, np.ndarray[Any, Any]] = {}
        teams, targets, stock_targets = self._policies(len(agents))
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
                *self._explosive_hooks(explosive_tables, [a.team for a in agents]),
                JaxResupply(self.settings, who=self._resupplied([a.team for a in agents])),
                *(() if self._kit_hook is None or not config.choose_kits else (JaxKitChange(self._kit_hook),)),
                engage,
                self.rules,
                JaxSpawnProtection(self.settings),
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
        for team in commanded:
            state = teams[team].init(int(sum(a.team == team for a in agents)))
            for k, leaf in enumerate(jax.tree.leaves(state._replace(skills=None))):
                self._held[f"state.{team}.{k}"] = np.array(np.broadcast_to(leaf, (config.rounds, *np.shape(leaf))))
        outer = OuterRounds(
            sim_map=self.sim_map,
            agents=tuple(agents),
            commanded=commanded,
            others={t: spec for t, spec in teams.items() if t not in commanded},
            weapons=tuple(self.weapons),
            vests=tuple(_vests(self.weapons, config.attackers)),
            settings=self.settings,
            rules=self.rules,
            hooks=(JaxSpawnProtection(self.settings),),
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
        """Where the commanded bots' orders are kept: the policies' state, or with a learned level 1 `_held`."""
        return self.batch.hook_state[0] if self.level1 is None else self._held

    def _read_each_tick(self) -> None:
        """Name what `tick` reads of the batch, so that it comes to the host in one transfer."""
        goals = [self._order_names.index(name) for name in ("goal_kind", "area")]
        hooks: dict[int, tuple[str, ...]] = {
            0: tuple(f"state.{side.team}.{k}" for side in self._sides.values() if side.commanded for k in goals),
            self._engage: ("kills", *(("gun_list_kit",) if self.kits is not None else ())),
            self.batch.hooks.index(self.rules): ("outcome",),
        }
        if self.config.recent_fire:
            heard = [side.team for side in self._sides.values() if side.commanded]
            hooks[0] += tuple(f"area_{kind}.{team}" for team in heard for kind in SOUND_KINDS)
        hooks |= {i: EXPLOSIVES_READ for i, h in enumerate(self.batch.hooks) if isinstance(h, JaxExplosives)}
        if self.level1 is None:
            self.batch.read_each_tick(CORE_READ, hooks)
            return
        # The learned level 1 reads its own part of the same ticks.
        core, own = self.level1.tick_reads()
        joined = {i: tuple(dict.fromkeys((*hooks.get(i, ()), *own.get(i, ())))) for i in sorted({*hooks, *own})}
        self.batch.read_each_tick(tuple(dict.fromkeys((*CORE_READ, *core))), joined, mates=True, most=1)

    def _where_now(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The area index of every agent and the active stage, per round."""
        state = self.batch.state
        return peek(state, "area_index").copy(), peek(state, "stage").copy()

    def _snapshot(self) -> None:
        """Remember what the commanded sides' reports say now, for `report_delay`."""
        state = self.batch.state
        batch_area = self.batch.area_ids
        for side in self._sides.values():
            if not side.commanded:
                continue
            alive = peek(state, "alive")[:, side.players]
            sees = peek(state, "seen_enemy")[:, side.players] >= 0
            area = batch_area[:, side.players].astype(np.int32)
            position = peek(state, "positions")[:, side.players]
            self._update_known(side)
            status = (self._goal_status(side), self._utility_status(side), self._thrown(side))
            report: Report = (alive.copy(), sees.copy(), area.copy(), position.copy(), *status)
            side.snapshots.append((self.time, report))
            if side.sightings is not None:
                foes = np.flatnonzero(self.batch.team != side.team)
                sight = peek(state, "sight")[:, side.players][:, :, foes]
                where = peek(state, "positions")[:, foes]
                side.sightings.record(self.time, sight, where, self.episode.knobs.report_drop)
                side.sightings.prune(
                    self.time, self.episode.knobs.report_delay, side.decided_at, self.episode.knobs.history
                )
            # Nothing older than the longest delay a report can have is read again.
            horizon = self.time - max(KNOB_RANGES["report_delay"][1], self.episode.knobs.report_delay) - 1.0
            while len(side.snapshots) > 2 and side.snapshots[1][0] <= horizon:
                side.snapshots.pop(0)
            if self.config.recent_fire:
                side.sounds = side.sounds or SoundReports()
                heard = team_sounds(self._sound_state(side.team), side.team, self.batch.geometry.centers)
                side.sounds.record(self.time, heard, horizon)
        self._send_kit_reports()

    def _with_explosives(self, shared: _MapTables, explosive_tables: ExplosiveTables | None) -> ExplosiveTables | None:
        """Set the map's tables, with what a stage with explosives adds to them; returns its explosive tables."""
        self._is_cache = np.asarray(
            [st.objective is not None and st.objective.kind == "cache" for st in self.sim_map.stages]
        )
        self.tables = shared.tables
        # The areas a grenade can be thrown at; None: every area.
        self._throw_areas: np.ndarray[Any, Any] | None = None
        if self._throws:
            explosive_tables = _map_explosives(shared) if explosive_tables is None else explosive_tables
            if explosive_tables.targets is not None:
                self._throw_areas = np.asarray([self.sim_map.areas[int(i)].id for i in explosive_tables.targets])
            self.tables = shared.tables._replace(
                resupply=jnp.asarray(resupply_areas(self.sim_map)),
                shelter=jnp.asarray(shelter_areas(self.sim_map)),
                cache_reach=jnp.asarray(cache_reach(self.sim_map, explosive_tables, self.explosives.enabled())),
                area_ids=jnp.asarray(sorted(a.id for a in self.sim_map.areas), jnp.int32),
            )
        # From which area a throw lands in which other one; None: without explosives.
        self._throw_matrix = None if explosive_tables is None else explosive_tables.throw
        return explosive_tables

    def _start_kit_reports(self) -> None:
        """Each commanded side's `kit` reports, and each bot's engagement and armour class
        for them."""
        config = self.config
        for name, side in self._sides.items():
            if side.commanded:
                side.kit_reports = KitReports(self.seed, int(name == "defend"), config.rounds, len(side.players))
        self._read_kits()
        self._kit_respawns = peek(self.batch.state, "respawns").copy()

    def _read_kits(self) -> None:
        """What the kit reports tell of each gun and each kit."""
        names = self.weapons if self.kits is None else [gun.weapon for gun in self.kits.names]
        # The class of each bot's gun, or of each row of the drawn guns; -1 for a gun with none.
        self._engagement = np.asarray(
            [ENGAGEMENT_CLASSES.index(c) if (c := engagement_class(w)) else -1 for w in names]
        )
        self._kit_armour = None if self.kits is None else kit_table.armour_classes(self.kits)

    def _send_kit_reports(self) -> None:
        """Queue the `kit` report events of this tick: each spawn, each resupply and each pickup that changed a kit."""
        state = self.batch.state
        respawns = peek(state, "respawns")
        spawned = respawns > self._kit_respawns
        self._kit_respawns = respawns.copy()
        resupplied = peek(state, "resupplied") if "resupplied" in state else np.zeros_like(spawned)
        rounds = self.config.rounds
        if self._throws:
            counts = peek(self._explosive_state(), "count")
        else:
            counts = np.zeros((rounds, len(self.weapons), len(KINDS)), np.int32)
        guns, armour = self._kit_classes()
        for side in self._sides.values():
            full = (spawned | resupplied)[:, side.players]
            st = side.status
            st["thrown"] = np.where(full, 0, st["thrown"]).astype(np.int32)
            st["full_since"] = np.where(full, self.batch.tick, st["full_since"]).astype(np.int64)
            if side.kit_reports is None:
                continue
            p = side.players
            goggles = peek(state, "night_vision_gear")[:, p]
            stats = kit_stats(counts[:, p], guns[..., p], armour[..., p], goggles)
            side.kit_reports.send(self.time, stats, spawned[:, p], resupplied[:, p], self.episode.knobs.report_drop)

    def _arm(self, agents: Sequence[AgentSpec]) -> Sequence[Gun] | None:
        """Deal the drawn kits, and build the kit blocks that the commander reads. Returns the fixed gun of each bot, or
        None with drawn kits."""
        config, seed = self.config, self.seed
        # The kits of every life, dealt by the seed alone, so two exams of one seed play the same ones.
        self.kits: KitTable | None = None
        if config.drawn_kits:
            needs = cache_needs(self.sim_map, self.explosives.enabled())
            self.kits = kit_table.plan(
                Pool.live(),
                seed,
                config.rounds,
                [int(a.team == self.defend_team) for a in agents],
                budget=config.kit_budget,
                stock_sides=(1,) if config.stock_defenders else (),
                needs={0: needs} if needs else {},
                least=config.kit_rows,
            )
        # What the commander chooses kits from; None in a stage where all kits are drawn.
        self.shop: Shop | None = None
        self._wardrobe: Wardrobe | None = None
        # The classes and choices of the chosen kits, in the order they came, to build the table again (`load`).
        self._chosen: list[tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = []
        self._drawn = self.kits
        if self.kits is not None and config.choose_kits:
            self.shop = live(self.explosives.kinds())
            self._wardrobe = Wardrobe(Pool.live(), self.kits, room=self._kit_room(len(agents)))
            self.kits = self._wardrobe.table
        self._kit_hook = None if self.kits is None else JaxKits(self.kits, changes=config.choose_kits)
        vests = _vests(self.weapons, config.attackers)
        guns = kit_guns(self.weapons, vests=vests) if self.kits is None else None
        # The kit block of each bot, or of each row of the kit table.
        self._kits = (
            kit_table.kit_blocks(self.kits)
            if self.kits is not None and config.kit_stats
            else weapon_stats.played_kit_vectors(weapon_stats.load(), self.weapons, guns, bullet_damage=True)
            if guns is not None and config.kit_stats
            else None
        )
        return guns

    def _kit_room(self, agents: int) -> int:
        """How many chosen kits the first table has room for."""
        return self.config.rounds * agents * LIVES // 2

    def _choose_kits(self, side: Side, commander: CommanderPolicy | None) -> None:
        """Ask the commander of `side` for the kits of the bots that need one: before the first spawn, after each death,
        and when a bot is sent to the place where its side resupplies. A commander with no policy for kits is not
        asked."""
        policy = getattr(commander, "kits", None)
        mine = self._sides[side]
        if self.shop is None or policy is None or not mine.commanded:
            return
        state, p = self.batch.state, mine.players
        dead = ~np.asarray(state["alive"])[:, p]
        stage = np.clip(np.asarray(state["stage"]), 0, len(self.sim_map.stages) - 1)
        target = np.asarray(self.tables.resupply)[stage, int(side == "defend")][:, None]
        orders = self.standing_orders(side)
        goes = (np.asarray(orders.area) == target) & (np.asarray(orders.goal_kind) != GOAL_LEAVE) & (target >= 0)
        sent = goes & ~dead
        ask = (mine.kit_class < 0) | (dead & ~mine.kit_dead) | (sent & ~mine.kit_sent)
        ask &= ~np.asarray(state["round_over"])[:, None]
        # A bot that the round plays without never spawns, so it takes no squad slot.
        rules = self.batch.hook_state[self.batch.hooks.index(self.rules)]
        if "present" in rules:
            ask &= np.asarray(rules["present"])[:, p]
        mine.kit_dead, mine.kit_sent = dead & (mine.kit_dead | ask), sent
        if not ask.any():
            return
        assert self.kits is not None
        shop = self.shop
        own = np.asarray([team == kit_draw.TEAMS[int(side == "defend")] for team, _ in shop.classes])
        kept = np.where(ask, -1, mine.kit_class)
        taken = (kept[..., None] == np.arange(len(own))).sum(1)
        chosen = policy(
            KitRequest(
                inputs=self.observation(side),
                budget=np.asarray(self.kits.budgets[:, p], np.int32),
                ask=ask,
                free=np.maximum(np.where(own, np.asarray(shop.items.seats), 0) - taken, 0).astype(np.int32),
            )
        )
        klass, choices = np.asarray(chosen.klass)[ask], np.asarray(chosen.choices)[ask]
        rows = np.asarray(self._add_kits(klass, choices), np.int32)
        for k, points in zip(rows, self.kits.budgets[:, p][ask], strict=True):
            kit = self.kits.kits[int(k)]
            if wrong := kit_draw.problems(Pool.live(), kit, int(points)):
                raise Level2EnvError(f"the commander chose a kit that breaks a rule: {wrong[0]}")
        mine.kit_class = np.where(ask, np.asarray(chosen.klass), mine.kit_class).astype(np.int32)
        r, a = np.nonzero(ask)
        assert self._kit_hook is not None
        waits, own_state = np.array(state["kit_next"]), self.batch.hook_state[self.batch.hooks.index(self._kit_hook)]
        lives = np.array(own_state["rows"])
        waits[r, p[a]], lives[r, p[a]] = rows, rows[:, None]
        state["kit_next"], own_state["rows"] = waits, lives
        if self.batch.tick == 0:
            self._wear_first_kits(ask, p, rows)

    def _wear_first_kits(self, ask: np.ndarray[Any, Any], players: np.ndarray[Any, Any], rows: Any) -> None:
        """Before the first tick the bots wear their first kit at once, so that nobody throws an item of the drawn one.
        The guns come with the resupply of the first tick."""
        assert self._kit_hook is not None
        state, (r, a) = self.batch.state, np.nonzero(ask)
        row = np.array(state["kit_row"])
        row[r, players[a]] = rows
        worn = self._kit_hook.worn({}, jnp.asarray(row))
        state.update({name: np.array(value, np.asarray(state[name]).dtype) for name, value in worn.items()})
        own = self.batch.hook_state[next(i for i, h in enumerate(self.batch.hooks) if isinstance(h, JaxExplosives))]
        for held, name in ((own, "count"), (state, "explosive_count")):
            count = np.array(held[name])
            count[r, players[a]] = np.asarray(state["kit_explosives"])[r, players[a], : count.shape[-1]]
            held[name] = count

    def _add_kits(self, klass: np.ndarray[Any, Any], choices: np.ndarray[Any, Any]) -> list[int]:
        """The rows of the kits of these choices. New ones go into the tables of the running batch."""
        assert self.shop is not None
        assert self._wardrobe is not None
        assert self._kit_hook is not None
        kits = [self.shop.kit(int(c), row.tolist()) for c, row in zip(klass, choices, strict=True)]
        rows, new, guns = self._wardrobe.add(kits)
        self._chosen.append((np.asarray(klass, np.int32), np.asarray(choices, np.int32)))
        if new:
            self.kits = self._wardrobe.table
            engage = self.batch.hooks[self._engage]
            assert isinstance(engage, JaxEngagement)
            self._kit_hook.refill(self.kits)
            engage.refill(self.kits, guns)
            self.policies.refill(engage.gun_names)
            self._read_kits()
            if self._kits is not None:
                blocks = kit_table.kit_blocks(kit_table.of_kits(self.kits, new))
                more = len(self.kits.kit_guns) - len(self._kits)
                self._kits = np.concatenate([self._kits, np.zeros((more, *self._kits.shape[1:]), self._kits.dtype)])
                self._kits[new] = blocks
        return rows

    def _kit_classes(self) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The engagement class and the armour class of each bot (A, or R x A), as its kit report tells them. The gun is
        the first one of its list, so a switch of guns changes no kit."""
        if self.kits is None:
            bare = np.full(len(self.weapons), ARMOUR_CLASSES.index("none"))
            return self._engagement, bare if self.armour_class is None else self.armour_class
        assert self._kit_armour is not None
        first = level1guns.first_gun(self.batch.hook_state[self._engage])
        guns = np.where(first < 0, -1, self._engagement[np.maximum(first, 0)])
        return guns, self._kit_armour[peek(self.batch.state, "kit_row")]

    def _explosive_state(self) -> Mapping[str, Any]:
        """The state of the explosives hook."""
        return self.batch.hook_state[next(i for i, h in enumerate(self.batch.hooks) if isinstance(h, JaxExplosives))]

    def _kit_view(self, side: Side) -> Any:
        """R x P: the commander's view of its bots' kits, from the `kit` reports delivered by now."""
        reports = self._sides[side].kit_reports
        assert reports is not None
        return reports.deliver(COMMANDER, self.time, self.episode.knobs.report_delay)

    def _update_known(self, side: _SideState) -> None:
        """Update where each bot of the side knows enemies to be, from the sight of the tick just played: a bot
        knows of an enemy in the area where it last saw it alive, and forgets it once it sees it die (seen this
        tick and dead after it)."""
        if self.batch.sight is None:
            return
        seen = np.asarray(self.batch.sight)[:, side.players] & (self.batch.team != side.team)[None, None, :]
        alive = peek(self.batch.state, "alive")[:, None, :]
        areas = np.broadcast_to(self.batch.area_ids[:, None, :], seen.shape).astype(np.int32)
        known = np.where(seen, areas, side.status["known_area"])
        side.status["known_area"] = np.where(seen & ~alive, -1, known).astype(np.int32)

    def _goal_status(self, side: _SideState) -> np.ndarray[Any, Any]:
        """R x P: each bot's goal status now (`level-contract.md`, status up). It is the bot's callout: move is
        done in X, take in X when the bot knows of no living enemy in X (`_update_known`), leave out of X; hold is
        never done; blocked (no nav path to X when the order came) stays until another order."""
        own = self._order_state()
        kind = peek(own, f"state.{side.team}.{self._order_names.index('goal_kind')}")
        goal = peek(own, f"state.{side.team}.{self._order_names.index('area')}")
        here = self.batch.area_ids[:, side.players]
        in_x = here == goal
        known = side.status["known_area"]
        enemy_in_x = ((known == goal[:, :, None]) & (known >= 0)).any(axis=2)
        done = (
            ((kind == GOAL_MOVE) & in_x) | ((kind == GOAL_TAKE) & in_x & ~enemy_in_x) | ((kind == GOAL_LEAVE) & ~in_x)
        )
        status = np.where(kind == GOAL_NONE, GOAL_STATUS_NONE, GOAL_STATUS_IN_PROGRESS)
        status = np.where(done & (kind != GOAL_NONE), GOAL_STATUS_DONE, status)
        status = np.where(side.status["blocked"] & (kind != GOAL_NONE), GOAL_STATUS_BLOCKED, status)
        return status.astype(np.int32)

    def _utility_status(self, side: _SideState) -> np.ndarray[Any, Any]:
        """R x P: each bot's utility status now. A pending order is done when an item of the ordered kind that the
        bot threw after the order went off in nav area Y, and failed once `UTILITY_DEADLINE` passes without it."""
        st = side.status
        pending = st["utility_status"] == UTILITY_STATUS_PENDING
        if self._throws and pending.any():
            went_off, blast = ordered_item_went_off(
                self._explosive_state(),
                np.asarray(self.batch.geometry.ids),
                len(self.batch.team),
                side.players,
                self.batch.area_ids[:, side.players],
                st["utility_since"],
                st["utility_kind"] - 1,
                st["utility_area"],
            )
            # The status is read at snapshots, so the item may have gone off before the deadline passed or after:
            # its own blast tick decides, as in level 1.
            in_time = (blast - st["utility_since"]) * TICK <= UTILITY_DEADLINE + 1e-6
            done = pending & went_off & in_time
            st["utility_status"] = np.where(done, UTILITY_STATUS_DONE, st["utility_status"]).astype(np.int32)
        pending = st["utility_status"] == UTILITY_STATUS_PENDING
        late = (self.batch.tick - st["utility_since"]) * TICK >= UTILITY_DEADLINE - 1e-6
        st["utility_status"] = np.where(pending & late, UTILITY_STATUS_FAILED, st["utility_status"]).astype(np.int32)
        return st["utility_status"].copy()

    def _thrown(self, side: _SideState) -> np.ndarray[Any, Any]:
        """R x P: `CommanderObs.thrown` now. A bot calls out the item of its last utility order when it throws it, and
        it knows whether its own charge still lies."""
        st = side.status
        if self._throws:
            own = self._explosive_state()
            slots = peek(own, "command_state").shape[1] - len(self.batch.team) + side.players
            state = peek(own, "command_state")[:, slots]
            kind = peek(own, "command_kind")[:, slots]
            left = (state == PENDING) | (state == GONE_OFF)
            since = np.maximum(st["utility_since"], st["full_since"])
            now = left & (peek(own, "command_tick")[:, slots] >= since) & (kind == st["utility_kind"] - 1)
            st["thrown"] = np.where(now, st["thrown"] | (1 << np.maximum(kind, 0)), st["thrown"]).astype(np.int32)
        thrown = st["thrown"].copy()
        if self._throws and "charge_state" in self._explosive_state():
            lies = peek(self._explosive_state(), "charge_state")[:, side.players] != NO_CHARGE
            thrown |= lies.astype(np.int32) << CHARGE_LIES
        return thrown

    def _reports(self, side: Side = "attack") -> Report:
        """The commander's picture of its bots (R x P each): losses, sightings, nav area and position, as they were
        `report_delay` seconds ago, where each report is lost with the chance `report_drop` (the commander
        then keeps the last one it got)."""
        knobs, mine = self.episode.knobs, self._sides[side]
        if knobs.report_delay <= 0.0 and knobs.report_drop <= 0.0:
            return mine.snapshots[-1][1]
        wanted = self.time - knobs.report_delay
        old = next((snap for snap in reversed(mine.snapshots) if snap[0] <= wanted + 1e-6), mine.snapshots[0])
        alive, sees, area, position, *statuses = old[1]
        if mine.reported is None:
            # Before any report: the bots the round began with, no sighting, no place, and no goal or utility status.
            first = (mine.snapshots[0][1][0], np.zeros_like(sees), np.full_like(area, -1), np.zeros_like(position))
            mine.reported = (*first, *(np.zeros_like(s) for s in statuses))
        entropy = [self.seed, 4, self._decisions] + ([1] if side == "defend" else [])
        rng = np.random.default_rng(np.random.SeedSequence(entropy))
        lost = rng.random(alive.shape) < knobs.report_drop
        last = mine.reported
        mine.reported = (
            np.where(lost, last[0], alive),
            np.where(lost, last[1], sees),
            np.where(lost, last[2], area),
            np.where(np.expand_dims(lost, -1), last[3], position),
            *(np.where(lost, before, now) for before, now in zip(last[4:], statuses, strict=True)),
        )
        return mine.reported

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

    def _policies(self, agents: int) -> tuple[dict[int, JaxTeam], list[int], list[int]]:
        """The scripted policy of each team, the areas their walks go to, and those that only stock bots go to."""
        sim, config = self.sim_map, self.config
        attack = self.tables
        defend = defend_tables(sim, config.scripted)
        # A bot walks only to an area that is named here: every area an order can name, and where a leave of it goes.
        places = [np.asarray(t).ravel() for t in (attack.zone, attack.resupply, attack.shelter) if t is not None]
        zones: np.ndarray[Any, Any] = np.unique(np.concatenate(places))
        orderable = area_centers(sim)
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
        self._leaves: dict[int, bool] = {}  # whether a leave of an area goes to a walkable one, for the areas asked
        width = attack.waypoints.shape[2]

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
            )

        def defend_init(players: int) -> LayeredState:
            return LayeredState(defend_state(players), skill_state(players, agents, 1))

        commanded = JaxTeam(
            functools.partial(
                _commanded_attack_throwing if self._throws else _commanded_attack_plain,
                jax.tree_util.tree_map(jnp.asarray, (attack, looks, orderable)),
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
            scripted = JaxTeam(stock_defenders(stock), stock_state, stock_params(self.config.stock_settings))
            # Without a walk to it a bot stands where it is and keeps the goal it cannot reach.
            stock_targets = named_areas(stock)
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

    def observation(self, side: Side = "attack") -> CommanderObs:
        """What the commander of `side` sees now. The key changes with each decision."""
        self._check_commanded(side)
        batch, rounds = self.batch, self.config.rounds
        state = batch.state
        players = self._players(side)
        stage = np.asarray(peek(state, "stage"), np.int32)
        skill = np.asarray(self.episode.skill, np.float32)
        alive, sees, area, position, *statuses = self._reports(side)
        goal_status, utility_status, thrown = (jnp.asarray(s) for s in statuses)
        queue, tokens = self._sides[side].sightings, None
        if queue is not None:
            # Under the level contract the sighting events replace the latch: a bot sees an enemy when one of its
            # events was delivered since the side's last decision.
            delay = self.episode.knobs.report_delay
            sees = queue.sees_enemy(self._sides[side].decided_at, self.time, delay)
            tokens = queue.known_enemies(self.time, delay, self.episode.knobs.history)
        heard = self._heard(side)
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
                    else jnp.asarray(self._kits[peek(state, "kit_row")[:, players]])
                    if self.kits is not None
                    else jnp.broadcast_to(jnp.asarray(self._kits[players]), (rounds, len(players), KIT_WIDTH)),
                ),
                team=CommanderChannels(
                    stage=jnp.asarray(stage),
                    stage_time=jnp.asarray(np.float32(self.time) - self._stage_began),
                    alive=jnp.asarray(alive),
                    sees_enemy=jnp.asarray(sees),
                    objective_progress=jnp.asarray(np.asarray(peek(state, "objective_progress"), np.float32)),
                    counterattack=jnp.asarray(peek(state, "counterattack")),
                    # The bots' places as their last reports gave them (`_reports`).
                    area=jnp.asarray(area),
                    position=jnp.asarray(position),
                    goal_status=goal_status,
                    utility_status=utility_status,
                    kit_report=jnp.asarray(self._kit_view(side)),
                    thrown=thrown,
                    sound_place=None if heard is None else heard.place,
                    sound_amount=None if heard is None else heard.amount,
                    **_token_fields(tokens),
                ),
                map=CommanderMap(
                    time=jnp.full(rounds, self.time, jnp.float32),
                    side=jnp.full(rounds, float(side == "defend"), jnp.float32),
                    settings=jnp.broadcast_to(
                        jnp.asarray(self.episode.settings_vector(), jnp.float32), (rounds, len(SETTING_NAMES))
                    ),
                    takes_cache=jnp.asarray(self._is_cache[stage]),
                ),
                key=keys,
            )
        )

    def _sound_state(self, team: int) -> Mapping[str, Any]:
        """The hook state that keeps what the bots of `team` hear."""
        return next(h for h in self.batch.hook_state if f"area_fire.{team}" in h)

    def _heard(self, side: Side) -> Sounds | None:
        """What the bots of `side` called out of the fire they heard; None with `recent_fire` off."""
        reports, knobs = self._sides[side].sounds, self.episode.knobs
        if reports is None:
            return None
        entropy = [self.seed, self._decisions, SIDES.index(side)]
        return reports.delivered(self.time, knobs.report_delay, knobs.report_drop, entropy)

    def set_orders(self, orders: Orders, *, decision: int | None = None, side: Side = "attack") -> None:
        """Give the bots of `side` (the attackers by default) these orders (R x P arrays). The level-1 skills
        play them from the next tick.
        `decision` is the index of the decision that made them (the current one by default); it seeds the jitter.

        Each order, its utility included, waits until its start time; until then the bot goes on with the order it had
        (`CommandedState`). A bot whose order is the same as its standing one keeps its start time, unless the stage
        changed. Any other order starts at `depart_times` of the new orders. A throw that still waits stays ordered
        when the same order comes again without a utility."""
        self._check_commanded(side)
        own = self._order_state()
        mine = self._sides[side]
        team, rounds, players = mine.team, self.config.rounds, mine.players
        names = order_fields(no_orders(1))
        if order_fields(orders) != names:
            raise Level2EnvError(f"orders must hold exactly the fields {list(names)}")
        old = [own[f"state.{team}.{k}"] for k in range(len(names))]
        new = [np.asarray(getattr(orders, name)) for name in names]
        for name, leaf, value in zip(names, old, new, strict=True):
            if value.shape != leaf.shape:
                raise Level2EnvError(f"orders.{name} must have shape {leaf.shape}, not {value.shape}")
        stage = np.asarray(peek(self.batch.state, "stage"), np.int32)
        fresh = stage != mine.ordered_stage
        mine.ordered_stage = stage
        # A spent or new utility order is no change of the walk.
        walk = [k for k, name in enumerate(names) if name not in ("utility", "utility_area")]
        changed = fresh[:, None] | np.any([new[k] != old[k] for k in walk], axis=0)
        depart = own[f"state.{team}.{len(names)}"].copy()
        areas = self.batch.area_ids[:, players]
        spread = self.episode.knobs.sync_jitter
        for r in range(rounds):
            if not changed[r].any():
                continue
            entropy = [self.seed, 3, (self._decisions if decision is None else decision), r]
            rng = np.random.default_rng(np.random.SeedSequence(entropy + ([1] if side == "defend" else [])))
            jitter = rng.uniform(-spread, spread, len(players))
            travel = self._travel(new[names.index("area")][r], areas[r])
            row = Orders(**{name: value[r] for name, value in zip(names, new, strict=True)})
            leave = depart_times(row, travel, self.time, jitter)
            depart[r] = np.where(changed[r], leave, depart[r])
        self._keep_waiting_throws(mine, old, new, changed, depart)
        allowed = self._allowed_utility(new[names.index("utility")], new[names.index("utility_area")], players, side)
        self._start_statuses(mine, new[names.index("goal_kind")], new[names.index("area")], changed, areas)
        starts = np.maximum(np.round(depart / TICK).astype(np.int64), self.batch.tick)
        self._start_utility(mine, new[names.index("utility")], new[names.index("utility_area")], allowed, starts)
        new[names.index("utility")] = np.where(allowed, new[names.index("utility")], UTILITY_NONE)
        new[names.index("utility_area")] = np.where(allowed, new[names.index("utility_area")], -1)
        for k, value in enumerate(new):
            own[f"state.{team}.{k}"] = value.astype(old[k].dtype)
        own[f"state.{team}.{len(names)}"] = depart.astype(np.float32)
        given = own[f"state.{team}.{len(names) + 1}"]
        own[f"state.{team}.{len(names) + 1}"] = np.where(changed, np.maximum(stage, 0)[:, None], given).astype(np.int32)

    def _walks_there(self, kind: int, area: int) -> bool:
        """Whether a goal of `kind` at `area` sends a bot to an area that a walk of the environment goes to."""
        if kind == GOAL_LEAVE:
            if area not in self._leaves:
                to = np.asarray(_outside(area_centers(self.sim_map), jnp.asarray([area], jnp.int32)))
                self._leaves[area] = int(to[0]) in self._walkable
            return self._leaves[area]
        return area in self._walkable

    def _keep_waiting_throws(
        self,
        side: _SideState,
        old: Sequence[np.ndarray[Any, Any]],
        new: list[np.ndarray[Any, Any]],
        changed: np.ndarray[Any, Any],
        depart: np.ndarray[Any, Any],
    ) -> None:
        """Put each standing throw that still waits for its start back into the `new` orders that repeat the bot's
        order without a throw. A changed order without a throw drops it, and its status with it."""
        k, where = self._order_names.index("utility"), self._order_names.index("utility_area")
        waits = (np.asarray(old[k]) > UTILITY_NONE) & (new[k] == UTILITY_NONE)
        keep = waits & ~changed & (depart > self.time + 1e-6)
        new[k], new[where] = np.where(keep, old[k], new[k]), np.where(keep, old[where], new[where])
        status = side.status["utility_status"]
        side.status["utility_status"] = np.where(waits & ~keep, UTILITY_STATUS_NONE, status).astype(np.int32)

    def _start_statuses(
        self,
        side: _SideState,
        kind: np.ndarray[Any, Any],
        goal: np.ndarray[Any, Any],
        changed: np.ndarray[Any, Any],
        areas: np.ndarray[Any, Any],
    ) -> None:
        """Mark each bot whose order changed as blocked when its goal has no nav path from its area on the
        pre-round map, which every bot knows in full, or lies in an area that no walk of the environment goes to
        (`_policies`); the mark stays until another order."""
        blocked = side.status["blocked"]
        for r, b in zip(*np.nonzero(changed), strict=True):
            at = self._area_index.get(int(areas[r, b]))
            what, to = int(kind[r, b]), int(goal[r, b])
            no_path = at is not None and not np.isfinite(self._walk_to(to)[at])
            stays = what != GOAL_LEAVE and to == int(areas[r, b])
            blocked[r, b] = what != GOAL_NONE and (no_path or not (stays or self._walks_there(what, to)))

    def _start_utility(
        self,
        side: _SideState,
        utility: np.ndarray[Any, Any],
        area: np.ndarray[Any, Any],
        allowed: np.ndarray[Any, Any],
        starts: np.ndarray[Any, Any],
    ) -> None:
        """Start the utility status of each bot given a utility order that starts at tick `starts`: pending when the
        order stands, failed when the bot holds no such item (or the stage has no such kind, or Y is no area of the
        map)."""
        st = side.status
        ordered = utility > UTILITY_NONE
        start = np.where(allowed, UTILITY_STATUS_PENDING, UTILITY_STATUS_FAILED)
        st["utility_status"] = np.where(ordered, start, st["utility_status"]).astype(np.int32)
        st["utility_kind"] = np.where(ordered, utility, st["utility_kind"]).astype(np.int32)
        st["utility_area"] = np.where(ordered, area, st["utility_area"]).astype(np.int32)
        st["utility_since"] = np.where(ordered, starts, st["utility_since"]).astype(np.int64)

    def _allowed_utility(
        self,
        utility: np.ndarray[Any, Any],
        area: np.ndarray[Any, Any],
        players: np.ndarray[Any, Any],
        side: Side = "attack",
    ) -> np.ndarray[Any, Any]:
        """R x P: whether each bot's utility order stands. It stands when the stage has that kind of
        explosive on, the bot still carries one and the order names an area of the map (for a grenade, one that the
        throw tables have a column for). With the level contract,
        "carries one" is what the bot's last delivered `kit` report says, never its true count."""
        allowed = np.zeros(np.shape(utility), dtype=bool)
        if not self._throws:
            return allowed
        on = np.asarray(self.explosives.enabled())
        kind = np.clip(utility.astype(np.int64) - 1, 0, len(on) - 1)
        carried = reported_counts(self._kit_view(side))
        held = np.take_along_axis(carried, kind[..., None], axis=2)[..., 0] > 0
        known = np.isin(area, np.asarray(sorted(self._area_index)))
        if self._throw_areas is not None:
            known = known & ((kind == LAUNCHER) | np.isin(area, self._throw_areas))
        stands: np.ndarray[Any, Any] = (utility > UTILITY_NONE) & (utility <= len(on)) & on[kind] & held & known
        return stands

    def _walk_to(self, goal: int) -> np.ndarray[Any, Any]:
        """The seconds of the walk from each area (by index) to the goal area `goal` (an id); inf with none."""
        if goal not in self._walk_seconds:
            graph, count = self._walk_graph, len(self.sim_map.areas)
            if goal in self._area_index and count:
                back = csr_matrix((graph.seconds, (graph.target, graph.source)), shape=(count, count))
                self._walk_seconds[goal] = dijkstra(back, directed=True, indices=self._area_index[goal])
            else:
                self._walk_seconds[goal] = np.full(count, np.inf)
        return self._walk_seconds[goal]

    def _travel(self, goals: np.ndarray[Any, Any], areas: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """The seconds each bot (at `areas`, nav ids) walks to its goal area; 0 for a bot with none or no walk."""
        out = np.zeros(len(goals))
        for b, (goal, here) in enumerate(zip(goals, areas, strict=True)):
            seconds = self._walk_to(int(goal))
            at = self._area_index.get(int(here))
            if at is not None and np.isfinite(seconds[at]):
                out[b] = seconds[at]
        return out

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
        played, before = 0, self._scored()
        for _ in frames:
            self._note_stage()
            self._snapshot()
            self.score_outcomes(*before)
            before = self._scored()
            played += 1
        return played

    def _scored(self) -> tuple[np.ndarray[Any, Any], ...]:
        """What `score_outcomes` compares the next tick with."""
        return tuple(
            peek(self.batch.state, name).copy() for name in ("alive", "stages_done", "counterattack", "respawns")
        )

    def _level1_step(self, level1: Level1Env) -> Iterator[int]:
        """One decision step of the learned level 1: the orders that start now reach it, it decides for each commanded
        side from its own reading, and level 0 plays the tick."""
        actions = {}
        for side in self._sides.values():
            if side.commanded:
                self._start_due_orders(level1, side)
                actions[side.team] = self.lower.act(level1.observation(side.team))
        level1.step(actions.get(LEARNER_TEAM), actions.get(OPPONENT_TEAM), report=self.attack_team)
        yield self.batch.tick

    def _start_due_orders(self, level1: Level1Env, side: _SideState) -> None:
        """Hand level 1 the orders of `side` whose start time has come, by the rule of the scripted skills
        (`_commanded_attack`): until then a bot goes on with the order it had, and a throw is ordered once."""
        count = len(self._order_names)
        keys = [f"state.{side.team}.{k}" for k in range(2 * count + 3)]
        held = [self._held[key] for key in keys]
        orders, playing = Orders(*held[:count]), Orders(*held[count + 2 : -1])
        depart, given_stage, playing_stage = held[count], held[count + 1], held[-1]
        due = self.time >= depart - SLACK
        playing = Orders(*(np.where(due, new, old) for new, old in zip(orders, playing, strict=True)))
        stage = np.where(due, given_stage, playing_stage)
        self._held.update(zip(keys[count + 2 :], (*playing, stage), strict=True))
        alive = np.asarray(self.batch.state["alive"])[:, side.players] & ~np.asarray(self.batch.round_over)[:, None]
        thrown = due & alive & (orders.utility > UTILITY_NONE) & (orders.utility_area >= 0)
        watch, has_watch = _watched(playing, self._centers, orders)
        # The waypoints of each bot's route; none for the shortest path.
        waypoints, lengths = np.asarray(self.tables.waypoints), np.asarray(self.tables.lengths)
        picked = np.clip(playing.route, 0, waypoints.shape[1] - 1)
        routed = (playing.route >= 0) & (playing.route < waypoints.shape[1]) & (lengths[stage, picked] > 0)
        rows = level2lower.goal_orders(
            kind=playing.goal_kind,
            area=playing.area,
            urgency=playing.urgency,
            routes=np.where(routed[..., None], waypoints[stage, picked], -1),
            watch=np.asarray(watch),
            has_watch=np.asarray(has_watch),
            throw=np.where(thrown, orders.utility, UTILITY_NONE),
            throw_area=orders.utility_area,
            known=self._walkable,
        )
        # Only what is new goes down, so a bot keeps the route and the clock of an order it already has.
        before = side.level1_orders or [[NO_ORDER] * len(side.players) for _ in rows]
        fresh = [[a if a != b else None for a, b in zip(*pair, strict=True)] for pair in zip(rows, before, strict=True)]
        if any(one is not None for row in fresh for one in row):
            level1.set_order(fresh, side.team)
        side.level1_orders = [[replace(o, utility_kind=None, utility_area=-1) for o in row] for row in rows]
        k, where = self._order_names.index("utility"), self._order_names.index("utility_area")
        self._held[keys[k]] = np.where(thrown, UTILITY_NONE, orders.utility).astype(np.int32)
        self._held[keys[where]] = np.where(thrown, -1, orders.utility_area).astype(np.int32)

    def _note_stage(self) -> None:
        """Keep the game second at which each round's stage began."""
        stage = np.asarray(peek(self.batch.state, "stage"), np.int32)
        self._stage_began = np.where(stage != self._last_stage, np.float32(self.time), self._stage_began)
        self._last_stage = stage.copy()

    def _give_due_orders(self) -> None:
        """Give the orders whose latency has passed."""
        for name, side in self._sides.items():
            while side.pending and side.pending[0][0] <= self.time + 1e-6:
                _, orders, decision = side.pending.pop(0)
                self.set_orders(orders, decision=decision, side=name)

    def _ticks_to_orders(self, most: int) -> int:
        """How many of the next `most` ticks are played before an order that waits out its latency is due."""
        due = min((side.pending[0][0] for side in self._sides.values() if side.pending), default=math.inf)
        return next((n for n in range(1, most) if due <= (self.batch.tick + n) * TICK + 1e-6), most)

    def score_outcomes(
        self,
        alive: np.ndarray[Any, Any],
        done: np.ndarray[Any, Any],
        counter: np.ndarray[Any, Any] | None = None,
        respawns: np.ndarray[Any, Any] | None = None,
    ) -> None:
        """Add the reward of what changed since `alive` (R x A), `done` (stages taken, R), `counter` (a
        counterattack was on, R) and `respawns` (each agent's respawn count, R x A) were read. With `respawns`, an
        agent a respawn put back on its feet in the same tick still counts as dead."""
        state = self.batch.state
        died = alive & ~peek(state, "alive")
        if respawns is not None:
            died = alive & (~peek(state, "alive") | (peek(state, "respawns") > respawns))
        attackers = self.batch.team == self.attack_team
        taken = died[:, ~attackers].sum(axis=1)
        lost = died[:, attackers].sum(axis=1)
        now = peek(state, "stages_done")
        objectives = np.maximum(now - done, 0)
        self._score_members(alive, died, objectives, attackers)
        won = (now >= self._objectives) & (done < self._objectives) & (self._objectives > 0)
        w = self.config.reward
        kept = np.zeros(len(done), bool)
        if counter is not None:
            # A counterattack that ended without the defenders retaking the objective.
            retaken = peek(self.batch.hook_state[self.batch.hooks.index(self.rules)], "outcome") == _RETAKEN
            kept = counter & ~peek(state, "counterattack") & ~retaken
        attack = w.objective * objectives + w.kept * kept + w.win * won + w.life * (taken - lost)
        self._reward += np.stack([attack, -attack])

    def _score_members(
        self, alive: np.ndarray[Any, Any], died: np.ndarray[Any, Any], objectives: np.ndarray[Any, Any], attackers: Any
    ) -> None:
        """Add what each agent's own actions did since `alive` was read to the member credit."""
        kills = np.asarray(peek(self.batch.hook_state[self._engage], "kills"), np.int64)
        area, stage = self._before
        # The agents of the zone that fell: those that were alive in it when the stage was still the active one.
        in_zone = self._zones[stage[:, None], area] & alive & attackers[None, :]
        self._credit[0] += kills - self._kills_seen
        self._credit[1] += died
        self._credit[2] += np.where((objectives > 0)[:, None], in_zone, False) * objectives[:, None]
        self._kills_seen = kills
        self._before = self._where_now()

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
        orders = commander(self.observation(side))
        mine.decided_at = self.time
        if self.episode.knobs.latency <= 0.0:
            self.set_orders(orders, side=side)
        else:
            mine.pending.append((self.time + self.episode.knobs.latency, orders, self._decisions))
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
        ticks between two orders in one call to the device. A learned level 1 decides in every tick, so there each is
        played by itself, outside the calls that environments share."""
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
            self._give_due_orders()
            if self.level1 is None:
                left -= self._ticks((yield self.batch, self._ticks_to_orders(left)))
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

    def _orders_arrays(self, prefix: str, orders: Orders) -> dict[str, np.ndarray[Any, Any]]:
        return {f"{prefix}.{name}": np.asarray(getattr(orders, name)) for name in order_fields(orders)}

    def save(self) -> RoundState:
        """The state of every round now, to start another environment from (`load`). Save between steps."""
        self._refuse_saving()
        batch = self.batch
        arrays: dict[str, np.ndarray[Any, Any]] = {f"core.{k}": np.array(v) for k, v in batch.state.items()}
        for i, hook in enumerate(batch.hook_state):
            arrays.update({f"hook.{i}.{k}": np.array(v) for k, v in hook.items()})
        arrays["env.kills_seen"] = self._kills_seen.copy()
        arrays["env.before_area"], arrays["env.before_stage"] = (a.copy() for a in self._before)
        arrays["env.last_stage"], arrays["env.stage_began"] = self._last_stage.copy(), self._stage_began.copy()
        arrays["env.kit_respawns"] = self._kit_respawns.copy()
        arrays |= self._saved_kits()
        sides: dict[str, Any] = {}
        for name, side in self._sides.items():
            arrays[f"side.{name}.ordered_stage"] = side.ordered_stage.copy()
            for field_name in _KIT_FIELDS:
                arrays[f"side.{name}.{field_name}"] = getattr(side, field_name).copy()
            for i, (_, report) in enumerate(side.snapshots):
                for field_name, value in zip(REPORT_FIELDS, report, strict=True):
                    arrays[f"side.{name}.snapshot.{i}.{field_name}"] = value
            if side.reported is not None:
                for field_name, value in zip(REPORT_FIELDS, side.reported, strict=True):
                    arrays[f"side.{name}.reported.{field_name}"] = value
            for field_name, value in side.status.items():
                arrays[f"side.{name}.status.{field_name}"] = value.copy()
            for i, (_, orders, _decision) in enumerate(side.pending):
                arrays.update(self._orders_arrays(f"side.{name}.pending.{i}", orders))
            if side.sightings is not None:
                arrays.update(side.sightings.to_arrays(f"side.{name}.sightings"))
            sides[name] = {
                "next_replan": side.next_replan,
                "snapshot_times": [t for t, _ in side.snapshots],
                "pending": [[due, decision] for due, _, decision in side.pending],
                "reported": side.reported is not None,
                # A side that never decided has no time to save: JSON holds no infinity.
                **({} if side.sightings is None else {"decided_at": _finite_or_none(side.decided_at)}),
            }
            if side.sounds is not None:
                sides[name]["sound_times"] = side.sounds.save(arrays, f"side.{name}.sounds")
            if side.kit_reports is not None:
                sides[name]["kit_reports"] = side.kit_reports.save(arrays, f"side.{name}.kit")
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

    def _saved_kits(self) -> dict[str, np.ndarray[Any, Any]]:
        """The chosen kits of a saved round, one batch of choices after the other: the rows of the tables depend on the
        order. Nothing without a choice of kits."""
        if self.shop is None:
            return {}
        classes, choices = [c for c, _ in self._chosen], [c for _, c in self._chosen]
        return {
            "env.chosen.sizes": np.asarray([len(c) for c in classes], np.int32),
            "env.chosen.classes": np.concatenate([np.zeros(0, np.int32), *classes]),
            "env.chosen.choices": np.concatenate([np.zeros((0, MAX_CHOICES), np.int32), *choices]),
        }

    def _load_kits(self, arrays: Mapping[str, np.ndarray[Any, Any]]) -> None:
        """Put the chosen kits of a saved round into the tables, in the order in which they came."""
        if self.shop is None:
            return
        assert self._drawn is not None
        self._wardrobe = Wardrobe(Pool.live(), self._drawn, room=self._kit_room(len(self.weapons)))
        self._chosen = []
        if self._kits is not None:
            self._kits = self._kits[: len(self._wardrobe.table.kit_guns)]
        ends = np.cumsum(arrays["env.chosen.sizes"])[:-1]
        for klass, choices in zip(
            np.split(arrays["env.chosen.classes"], ends), np.split(arrays["env.chosen.choices"], ends), strict=True
        ):
            if len(klass):
                self._add_kits(klass, choices)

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
        self._kills_seen = arrays["env.kills_seen"].copy()
        self._before = (arrays["env.before_area"].copy(), arrays["env.before_stage"].copy())
        self._last_stage, self._stage_began = arrays["env.last_stage"].copy(), arrays["env.stage_began"].copy()
        self._kit_respawns = arrays["env.kit_respawns"].copy()
        self._load_kits(arrays)
        for name, side in self._sides.items():
            info = meta["sides"][name]
            side.ordered_stage = arrays[f"side.{name}.ordered_stage"].copy()
            for field_name in _KIT_FIELDS:
                setattr(side, field_name, arrays[f"side.{name}.{field_name}"].copy())
            side.next_replan = float(info["next_replan"])
            side.snapshots = [
                (float(t), self._load_report(arrays, f"side.{name}.snapshot.{i}"))
                for i, t in enumerate(info["snapshot_times"])
            ]
            side.reported = self._load_report(arrays, f"side.{name}.reported") if info["reported"] else None
            side.status = {f: arrays[f"side.{name}.status.{f}"].copy() for f in side.status}
            if side.kit_reports is not None:
                side.kit_reports.load(arrays, f"side.{name}.kit", info["kit_reports"])
            if side.sounds is not None:
                side.sounds.load(arrays, f"side.{name}.sounds", info["sound_times"])
            if side.sightings is not None:
                side.sightings.load_arrays(arrays, f"side.{name}.sightings")
                side.decided_at = -math.inf if info["decided_at"] is None else float(info["decided_at"])
            side.pending = [
                (
                    float(due),
                    Orders(
                        **{
                            f: jnp.asarray(arrays[f"side.{name}.pending.{i}.{f}"])
                            for f in Orders._fields
                            if f"side.{name}.pending.{i}.{f}" in arrays
                        }
                    ),
                    int(decision),
                )
                for i, (due, decision) in enumerate(info["pending"])
            ]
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
        for side in self._sides.values():
            p = side.players
            if side.kit_class.shape != rows[:, p].shape:
                continue
            drawn = [[self.shop.class_of(self.kits.kits[int(k)]) for k in row] for row in rows[:, p]]
            side.kit_class = np.where((side.kit_class < 0) & plays[:, p], drawn, side.kit_class).astype(np.int32)

    @functools.cached_property
    def _order_names(self) -> tuple[str, ...]:
        """The names of the order fields of this environment, in the order of the level-1 hook's state."""
        return tuple(order_fields(no_orders(1)))

    def _load_report(self, arrays: dict[str, np.ndarray[Any, Any]], prefix: str) -> Report:
        return tuple(arrays[f"{prefix}.{f}"].copy() for f in REPORT_FIELDS)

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
    "depart_times",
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
