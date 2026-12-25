"""Config, data types, observation, and scripted-commander helpers for `mapgen.sim.level2env`."""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import breakage, kit_table, kit_values, level2held, level2lower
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
from mapgen.sim.chargeuse import ChargeTables, leave_and_trigger
from mapgen.sim.climbs import ClimbFeatures
from mapgen.sim.doors import DoorFeatures
from mapgen.sim.explosive_use import ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.features import CurriculumStage, Features
from mapgen.sim.jaxbullets import share
from mapgen.sim.jaxlayered import LayeredParams
from mapgen.sim.jaxmotor import SLACK, IntentArrays, scripted_command
from mapgen.sim.jaxscripted import AttackTables, attack_tables, choice_tables, pick_weighted
from mapgen.sim.jaxskills import (
    FALL_BACK,
    FOLLOW_ROUTE,
    HOLD_ANGLE,
    MOVE_TO,
    NO_GOAL,
    Goals,
    SkillState,
    no_goals,
    skills,
)
from mapgen.sim.jaxstock import SettingsChoice, stock_params
from mapgen.sim.joined import rows_of, whole
from mapgen.sim.kit_draw import Pool
from mapgen.sim.kit_table import KitTable
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.kits import SECURITY_VEST, insurgent_vest
from mapgen.sim.level0loadout import ARMOUR_CLASSES, ARMOUR_ITEMS
from mapgen.sim.level1env import (
    carry_out_throw,
    idle_skill_intents,
    knobs_at,
    left_to_level0,
)
from mapgen.sim.level2orders import Orders, OrderTables, ordered_of
from mapgen.sim.level2reports import CHARGE_LIES
from mapgen.sim.map import SimMap, sim_cache_dir
from mapgen.sim.ordercontract import (
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_NONE,
    GOAL_TAKE,
    UTILITY_C4,
    UTILITY_NONE,
    UTILITY_STATUS_PENDING,
)
from mapgen.sim.policy import TeamObservations
from mapgen.sim.routes import DEFAULT_PARAMS, RouteBook, ScriptedParams
from mapgen.sim.settings import (
    EXAM_LOW_LIGHT,
    LOW_LIGHT,
    OWNER_SERVER,
    STOCK_FIELDS,
    Darkness,
    GameSettings,
    Level0Knobs,
)
from mapgen.sim.throwcache import saved_tables
from mapgen.sim.walks import WalkGraph

if TYPE_CHECKING:
    pass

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


def _commander_tables(sim_map: SimMap, params: ScriptedParams) -> AttackTables:
    """The attack tables with what a learned commander can name."""
    tables = attack_tables(sim_map, RouteBook(params))
    return tables._replace(choices=choice_tables(sim_map, params, tables))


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


def start_time(seed: int, limit: float) -> float:
    """The game second a mid-round start is saved at: a whole second from the seed, from the first commander step
    up to `limit` (exclusive)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
    return float(rng.integers(max(1, math.ceil(COMMANDER_STEP)), max(2, math.ceil(limit))))
