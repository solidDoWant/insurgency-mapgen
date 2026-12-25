"""Core constants, configuration, state schemas and shared-table helpers for `mapgen.sim.level0env`."""

from __future__ import annotations

import logging
import math
import sys
from collections.abc import (
    Callable,
    Mapping,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import Path
from typing import (
    Any,
    Final,
    NamedTuple,
)

import jax
import jax.numpy as jnp

from mapgen.model.navgraph import JUMP_HEIGHT
from mapgen.sim import (
    bullet_damage,
    habits,
    hullfield,
    jaxcache,
    level0draw,
    level0guns,
    level0io,
    level0loadout,
    level0order,
    level0weapons,
    rays,
)
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import (
    LEVEL0_LADDERS,
    LEVEL0_MOVEMENT,
    LEVEL0_STAGE,
    TACTIC_TERMS,
    TERRAIN_KINDS,
)
from mapgen.sim.features import CurriculumStage
from mapgen.sim.guns import Gun
from mapgen.sim.jaxmotor import (
    IntentArrays,
    MotorState,
)
from mapgen.sim.micromaps import (
    LADDER_SIZES,
    MicroMap,
    micro_maps,
    split,
)
from mapgen.sim.ranges import RANGE_NAMES
from mapgen.sim.regions import (
    MAX_AREAS,
    RADIUS,
    Region,
    RegionSource,
    sample_regions,
)
from mapgen.sim.settings import (
    DEFAULT_KNOBS,
    EXAM_LIGHT,
    HUMAN_AIM,
    LOW_LIGHT,
    MEASURED_AIM_RANGE,
    TURN_RATE_RANGE,
    Darkness,
)
from mapgen.sim.skillknobs import (
    DEFAULT_SKILLS,
    SkillOverrides,
)

logger = logging.getLogger(__name__)


def _l0_attr(name: str, default: Any) -> Any:
    """Look up `name` on `mapgen.sim.level0env` when loaded, so monkeypatches on the facade take effect."""
    mod = sys.modules.get("mapgen.sim.level0env")
    return default if mod is None else getattr(mod, name, default)


# Folded into a reset key to draw the target's movement styles without moving any other draw.
STYLE_STREAM = 0x57


# Folded into a reset key to draw each episode's range bucket, once for all the redraws of its setup.
RANGE_STREAM = 0x58


# Folded into a reset key to draw each episode's urgency without moving any other draw.
URGENCY_STREAM = 0x59


# Folded into a reset key to draw each episode's order.
ORDER_STREAM = 0x5A


# Folded into a reset key to draw each episode's learner and target weapons and their factors.
WEAPON_STREAM = 0x5B


SERVER_STREAM = 0x6A


# Folded into a reset key to draw each episode's follow-up order (`Level0Config.follow_up_share`).
FOLLOW_STREAM = 0x5C


# Folded into a reset key to draw which episodes' orders ask for tactical reloads (`TACTICAL_RELOAD_SHARE`).
RELOAD_STREAM = 0x5D


# The stream of an episode's key that draws whether it starts easy (`Level0Config.easy_share`).
EASY_STREAM = 0x5E


# Folded into a reset key to draw which episodes play a changed order one step late (`Level0Config.order_latency`).
LATENCY_STREAM = 0x5F


# Folded into a reset key to draw which episodes' orders want the bipod down (`BIPOD_SHARE`).
BIPOD_STREAM = 0x60


# The share of the episodes of a stage that fires, with a bipod weapon in hand, whose order wants the bipod down.
BIPOD_SHARE: Final = 0.25


# The same for the sights, for every weapon that has any.
SIGHTS_STREAM = 0x62


SIGHTS_SHARE: Final = 0.5


# Folded into a reset key to draw each episode's second gun and the times of its switch orders.
SWITCH_STREAM = 0x61


# Folded into a reset key to draw which guns start in another fire mode than the order's.
MODE_STREAM = 0x63


# Folded into a reset key to draw the learner's skill knobs of `SKILL_RANGES`.
SKILL_STREAM = 0x64


# The share of the episodes whose gun starts in the mode a player finds it in, whatever the order asks for: the bot then
# begins with the change. The other guns are in the ordered mode already, as after an order that has stood for a while.
MODE_CHANGE_SHARE: Final = 0.5


jaxcache.configure()


LEARNER, TARGET = 0, 1


# The knobs the stage samples, in the order of `Observation.knobs`.
KNOBS: Final = ("reaction_time", "aim_spread", "tracking_lag", "decision_noise")


# The knob ranges of the training configuration: name -> (lowest, highest), sampled uniformly per agent and episode.
# The other skill knobs of the learner that a run may draw (`Level0Config.skill_ranges`), and the range of each: the
# turn rate (degrees per second) and the habits that act at level 0 (`mapgen.sim.habits`), which level 1 draws too.
SKILL_RANGES: Final[Mapping[str, tuple[float, float]]] = {
    "turn_rate": TURN_RATE_RANGE,
    **{name: habits.RANGES[name] for name in level0io.SKILLS if name in habits.RANGES},
}


DEFAULT_KNOB_RANGES: Final[Mapping[str, tuple[float, float]]] = {
    "reaction_time": (0.15, 0.6),
    "aim_spread": MEASURED_AIM_RANGE if HUMAN_AIM else (0.5, 4.0),
    "tracking_lag": (0.05, 0.3),
    "decision_noise": (0.0, 0.2),
}


# A bot this close to a waypoint, measured along the ground, has reached it: the ground sets the bot's height,
# which need not equal the height of the area centre the waypoint is at.
REACHED: Final = 1.0


# The same for a bot that walks by its weight (`Level0Config.weight_motion`): the distance at which the driving plugin
# lets go of the keys (`ARRIVE_DISTANCE`). A bot with momentum passes a corner some units off and would circle a
# smaller radius.
REACHED_WALKING: Final = 16.0


# A bot whose hull the mesh stopped this step has reached a waypoint this close: the nav mesh puts some
# waypoints nearer a wall corner than the hull's half width, so the hull can never come within `REACHED`.
BLOCKED_REACH: Final = hullfield.CELL


# The mesh stopped a hull when it ends a step this far (units, along the ground) from where the motor moved it.
BLOCKED_SLACK: Final = 0.5


# Route points are counted for areas no closer than this, so a region of small nav areas still has enough.
MIN_ROUTE_SPACING: Final = 32.0


# A target on another floor is at least this many units above or below the bot: the highest ledge a player clears
# (`navgraph.JUMP_HEIGHT`, 48, measured in the engine: standing, double and crouch jumps clear 48 and none clears 52;
# `docs/design/game-mechanics.md`, row "Ladders, jump height, mantling"). A rise of 48 or less is the same floor to
# a bot, and a bigger rise is a floor it cannot climb to.
VERTICAL_GAP: Final = JUMP_HEIGHT


# The target starts at least this far (units, centre to centre) from the bot's start: three hull widths (a hull is
# 34 wide), about the closest two players stand when neither is pushing the other, and clear of an overlap.
MIN_START_SEPARATION: Final = 100.0


# The goal of an episode is the route's point that the scripted mover reaches after this share of the episode.
GOAL_FRACTION: Final = 0.8


# The goal of an easy episode (`Level0Config.easy_share`) lies at this share of the usual distance.
EASY_GOAL: Final = 0.5


# The follow-up order an episode still has to come (`Level0Config.follow_up_share`).
FOLLOW_NONE: Final = 0


FOLLOW_ON_ARRIVAL: Final = 1


FOLLOW_MID_ROUTE: Final = 2


# Where an episode with a follow-up places its first goal: a uniform share of the usual goal distance in this range.
FIRST_GOAL_SHARES: Final = (0.3, 0.7)


# With goals drawn by range, an episode lasts its route to the goal at full speed over this share (the
# inverse of the slack): the same share as the fixed-length goal.
GOAL_ROUTE_SHARE: Final = GOAL_FRACTION


# Candidate routes tried for each episode's drawn goal range before it falls back to the fixed-length goal.
GOAL_CANDIDATES: Final = 8


# The bot has reached the goal within this distance of it: the range of the use key. A press of use picked up an
# item at 64 units and missed at 96 (engine pickup measurement, `docs/design/game-mechanics.md`, "Pickup with use").
# A player this near a point can act on it, which is what arriving at an objective or a post means.
REACH_RADIUS: Final = 64.0


def within_reach(position: Any, goal: Any) -> Any:
    """Whether `position` (last axis x, y, z) is within `REACH_RADIUS` of `goal` along the ground and less than
    `VERTICAL_GAP` from it in height: the ground sets a bot's height, which differs from the height of the area
    centre the goal is at."""
    offset = jnp.asarray(position) - jnp.asarray(goal)
    return (jnp.linalg.norm(offset[..., :2], axis=-1) <= REACH_RADIUS) & (jnp.abs(offset[..., 2]) < VERTICAL_GAP)


# A tactical reload begun with more than this share of the magazine in the clip is needless: each second of it in
# sight is a bad gun second, and the reward charges it `NEEDLESS_RELOAD_WEIGHT` times over (the exam metric counts
# it once). At the M4A1's numbers a bot that holds reload fires one or two rounds and reloads with about 28 left, and
# a weight of 4 makes that cost about -0.95 per second, against about -0.51 for firing at random with a 1% hit share.
NEEDLESS_RELOAD_SHARE: Final = 0.25


NEEDLESS_RELOAD_WEIGHT: Final = 4.0


# Level 0 never decides to reload: with `orders` and the full gun its practice orders ask for a reload
# (`practice_reload`), as level 1 does. Every episode's order asks for one while the gun is dry and a spare can load
# it. A `TACTICAL_RELOAD_SHARE` of the episodes also ask for a tactical reload while the target is out of sight and
# the clip holds fewer than `TACTICAL_RELOAD_BELOW` of the magazine: occasional, so most episodes practise firing a
# clip down, and below `NEEDLESS_RELOAD_SHARE`, so an ordered tactical reload is never a needless one.
TACTICAL_RELOAD_SHARE: Final = 0.25


TACTICAL_RELOAD_BELOW: Final = NEEDLESS_RELOAD_SHARE


# The share of the episodes with a switch order (`Level0Config.switch_share`) that order the first gun again later.
SWITCH_BACK_SHARE: Final = 0.5


# Reward terms in the order of `Level0State.weights`. A term that lasts (path_error, time, fall, exposed, bad_reload)
# is a weight per second, scaled by the step length once where the reward is summed (with `orders` `time` is instead
# the step's share of `ideal_seconds`); goal, hit and shot pay events.
# Only the first two are required; the rest default to 0.
REWARD_TERMS: Final = (
    "path_error",
    "hit",
    "goal",
    "time",
    "fall",
    "exposed",
    "shot",
    "bad_reload",
    "miss_extra",
    "pickup_done",
    "taken",
    "on_point",
    "against_order",
    "carried_out",
)


# An episode is playable when the target is in sight from the scripted route for at least this share of the steps.
MIN_SIGHT_SHARE: Final = 0.3


# A setup that fails its validity rule is drawn again this many times at most, then the last draw is kept.
SETUP_ATTEMPTS: Final = 8


class Level0EnvError(ValueError):
    """A configuration the environment cannot run."""


RAY_STEP: Final = rays.STEP


DEFAULT_RAY_STEP: Final = 32.0


DEFAULT_RAY_REFRESH: Final = rays.REFRESH


# The default terrain shares, and those a ladder-training run draws: it also starts episodes on the ground at the
# area of a ladder link.
DEFAULT_TERRAIN_SHARES: Final = {"slope": 0.15, "stairs": 0.15, "drop": 0.15}


LADDER_TRAINING_SHARES: Final = {**DEFAULT_TERRAIN_SHARES, "ladder": 0.15}


@dataclass(frozen=True)
class Level0Config:
    """The configuration of the level-0 stage: maps, episode length, knob ranges and reward weights."""

    stage: CurriculumStage = LEVEL0_STAGE
    batch: int = 64
    # Play the hold-out maps (exams) instead of the training maps.
    holdout: bool = False
    # Each episode draws the server's movement and damage values (`_episode_values`): training turns it on.
    draw_server_values: bool = False
    episode_seconds: float = 5.0
    dt: float = 0.1
    map_sizes: Mapping[str, tuple[int, ...]] = field(
        default_factory=lambda: {"corridor": (4, 8, 16), "corner": (4, 8, 16), "rooms": (2, 3)}
    )
    map_seeds: int = 4
    # Train on ladders. On: the micro-maps with a ladder (`mapgen.sim.micromaps.LADDER_SIZES`) join the maps played
    # (unless `map_sizes` names that shape itself), a route may take a ladder link, a bot that reaches a ladder's foot
    # heading for the area at its other end climbs it (`climb_ladders`), and the movement stage judges its ladder
    # rules like the other terrain kinds (`curriculum.movement_stage`). Off: the maps are exactly as `map_sizes` and
    # `map_seeds` give them, a route never takes a ladder link on a map with a hull field, and on the nav ground a
    # ladder link is a strip like any other.
    ladder_training: bool = False
    # Maps of `region_sources` split between training and the exam by ladder (`regions.split_anchors`)
    # instead of by map name, so real-map ladders are examined too. Empty: the split is by map name alone.
    split_region_maps: tuple[str, ...] = ()
    # With `ladder_training`, the training regions hold every ladder of the training side: a ladder that the drawn
    # regions miss gets one more region (`regions.sample_regions`). Hold-out regions are not changed.
    cover_ladders: bool = False
    # name -> (lowest, highest), sampled uniformly per agent and episode; lower is better for each.
    knob_ranges: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_KNOB_RANGES))
    turn_rate: float = DEFAULT_KNOBS.turn_rate
    # The same for the knobs of `SKILL_RANGES`. One that is not named stays fixed: the turn rate at `turn_rate`, a
    # habit at 1. Level 0 trains with all of them drawn (`mapgen.sim.trainer`), because its bots under level 1 have
    # them drawn.
    skill_ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    # Reward per step: -path_error x (units from the route's point) + hit x (1 on a hit).
    # Optional terms (0 when absent): + goal x (1 on the step the bot first reaches the goal), - time x
    # (seconds until it has; with `orders` the share of `ideal_seconds` taken), - fall x (the
    # health its falls cost, as a share of a full health).
    # `exposed`: - exposed x (seconds the target's eye has a clear line to the agent's eye). `shot`: - shot x
    # (each round fired that does not hit, whether the target is out of sight or in sight and missed; without a gun,
    # each step the bot holds the trigger without a hit; a round that hits costs nothing; with `orders` only while
    # the order says fire = no). `bad_reload`:
    # - bad_reload x (the seconds of avoidable bad gun timing in sight, `StepInfo.bad_reload`; 0 without the full gun).
    # `miss_extra`: - miss_extra x (each round fired that does not hit, on top of `shot`).
    # The training stages weight only the outcome terms (`curriculum.OUTCOME_TERMS`); the others stay here so the
    # environment can still measure them.
    # With `orders` `exposed`, `bad_reload` and `miss_extra` (`curriculum.TACTIC_TERMS`) are refused, and each
    # remaining term grades one part of the order: `path_error`, `goal` and `fall` the move point, `time` the move
    # point with the ordered stance and gait (a share of `ideal_seconds`), `hit` the aim point and fire, `shot` fire
    # = no only (a round that does not hit is charged only when the order says not to fire).
    reward_weights: Mapping[str, float] = field(default_factory=lambda: {"path_error": 0.1, "hit": 1.0})
    # Let the intents carry a primitive (pie corner or peek); the stages before the positional one take them out.
    primitives: bool = False
    # Play regions of the stock maps (`mapgen.sim.regions`) instead of micro-maps: the sources, how many
    # regions to sample, their seed, and the least height a region must span.
    region_sources: Mapping[str, RegionSource] | None = field(default=None, compare=False, repr=False)
    region_count: int = 32
    # The maps held out of training; the calibration's held-out maps when None.
    held_out: tuple[str, ...] | None = None
    region_seed: int = 1
    # How far a sampled region reaches (walking units from its anchor) and its area cap. The default set is too
    # small to hold a target more than 1,000 units from the bot, so a run that trains long range uses the wide set.
    region_radius: float = RADIUS
    region_max_areas: int = MAX_AREAS
    min_height_span: float = 0.0
    # The share of episodes whose route starts with an edge of each terrain kind (`mapgen.sim.terrain`), drawn
    # among the edges of that kind in the maps; a kind the maps lack leaves the episode as drawn without it.
    # Kinds not named have no share. Flat is the route as drawn (the walk), so its share is the remainder.
    terrain_shares: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_TERRAIN_SHARES))
    # The share of episodes whose target starts in each range bucket (`mapgen.sim.ranges`), measured from the bot's
    # start; the remainder is drawn without a range rule. A bucket no setup of the drawn map holds falls back to
    # any area (counted in `Setups.range_fallbacks`).
    range_shares: Mapping[str, float] = field(
        default_factory=lambda: {name: 1 / len(RANGE_NAMES) for name in RANGE_NAMES}
    )
    # Draw each episode's goal by range (`range_shares`, measured as the straight distance from the bot's start to
    # the goal) and give the episode the time its route to that goal needs, instead of a goal a fixed time along
    # the route. A bucket no candidate route reaches falls back to the fixed-length goal (counted as a fallback).
    goal_ranges: bool = False
    # The ring of local perception rays (`mapgen.sim.rays`): how many (0 gives the policy none) and how many decisions
    # a full sweep of the ring takes (each decision refreshes 1/`ray_refresh` of it; the rest keep their values).
    # The defaults (with rays on) are the in-game setting: 2,560 traces a second for 32 rays.
    rays: int = 0
    ray_refresh: int = DEFAULT_RAY_REFRESH
    # Cheaper rays, which change what the policy sees (the defaults are the full ring): the distance between the
    # samples along a ray (`RANGE` must be a multiple of it), and whether the crouched hull is walked too (off: the
    # `low` run reads 0).
    ray_step: float = DEFAULT_RAY_STEP
    ray_crouch: bool = False
    # Place the target at least `VERTICAL_GAP` above or below the bot when the region has such an area.
    vertical_targets: bool = False
    # Refuse the aim exam when a range bucket with a share has no setup on the maps (see `unmet_range_shares`).
    require_ranges: bool = False
    # Play exactly these maps instead of the configured ones (an exam on given regions).
    fixed_maps: tuple[MicroMap | Region, ...] | None = field(default=None, compare=False, repr=False)
    # The least share of an episode's steps the target must be in sight from the scripted route (0 turns the rule
    # off). A setup below it is drawn again.
    min_sight_share: float = 0.0
    # Leave the target out: it stands parked at the bot's start, never moves, is never in sight and is never hit,
    # so the agent's target inputs read "never seen" as they do before the target first appears.
    with_target: bool = True
    # End an episode with a goal reward on the step the bot first reaches the goal (see `_step_one`). Off: the
    # episode plays on after the goal, so a bot with a target to shoot is not paid for staying short of the goal.
    end_at_goal: bool = True
    # Draw routes with at least this many points (None: as many as the episode length needs). A batch that mixes
    # episodes of different lengths gives every part the longest one's route length, so the parts stack.
    min_route_points: int | None = None
    # Pad the per-map tables to at least this many areas and this many neighbour slots (None: the maps' own most).
    # A batch that mixes stages gives every part the largest sizes, so the parts stack and share their tables.
    min_areas: int | None = None
    min_degree: int | None = None
    # Pad the hull field tables to at least this many cells along x and y (None: the maps' own most), so a batch that
    # mixes stages, whose regions share a name but not their areas, stacks.
    min_hull_cells: tuple[int, int] | None = None
    # The learner's gun (`mapgen.sim.level0guns`): `off` (firing is free), `aim` (the weapon's fire cycle, unlimited
    # rounds) or `full` (magazines, reloads asked for by the bot, its own round estimate in the observation).
    # `weapon` names the row of `mapgen.sim.guns.GUNS`; `gun` replaces that row.
    guns: str = "off"
    weapon: str = level0guns.DEFAULT_WEAPON
    gun: Gun | None = field(default=None, compare=False, repr=False)
    # With `guns` aim or full: play the launcher of this row of the launcher table (`mapgen.sim.launchers`, for
    # example ``weapon_rpg7`` or ``weapon_m203_he+underbarrel_m203_he``) in place of `weapon`'s gun: one round in
    # the gun, the launcher's reload and spread, and a draw at the start that costs its switch time. `IntentArrays
    # .switch` puts it away or takes it out again, each time costing the switch time; nothing fires while it is
    # away. None: no launcher.
    launcher: str | None = None
    # A mix of rifle and launcher episodes (`level0guns.mixed`): with `guns` aim or full, a `launcher_share` of the
    # episodes play a launcher drawn evenly from these rows of the launcher table and the rest play `weapon`'s gun.
    # The bot always reads the launcher inputs and makes the switch choice when `launcher_mix` has rows, with zeros
    # for the inputs on a rifle episode and on a stage with no gun (a share of 0 there). Exclusive with `launcher`.
    launcher_mix: tuple[str, ...] = ()
    launcher_share: float = 0.0
    # With `guns` full: the share of episodes (0 to 1) whose gun starts with a clip drawn uniformly from 1 to the
    # magazine size (the bot's estimate starts right), so a bot meets an empty gun early in an episode.
    start_rounds: float = 0.0
    # Let the learner lean (the Q and E keys, `IntentArrays.lean`). Off: no bot has a lean state and a lean intent
    # changes nothing. On: the target's view of the learner and the learner's shots and sight start from the leaned
    # head and shot start (`mapgen.sim.jaxmotor.lean_shot_offset`).
    lean: bool = False
    # Model the game's forced weapon lowering for the learner: a sprint, a slide or a wall near the eye lowers
    # the weapon and it fires again `jaxmotor.RAISE_SECONDS` after the cause ends. Off: the motor, its outputs and its
    # compiled programs are as they were without the model.
    weapon_lowering: bool = False
    # With `weapon_lowering`: the length of the sweep from the eye along the view, `barrel_length` (0 for stock guns).
    # The lengths of the held gun's upgrades (`Gun.length`: a silencer adds 8 or 12) and the box half width
    # (`WEAPON_HALF_WIDTH`) come on top of it.
    weapon_reach: float = 0.0
    # The learner raises its sights when its order says so (`mapgen.sim.sights`): `SIGHTS_SHARE` of the episodes of a
    # stage that fires, with `orders` and a gun. Off: nobody has sights.
    sights: bool = False
    # The learner's gun points beside its view (`mapgen.sim.gunaim`): free aim from the hip and sway, as for a person.
    # Only with `orders` and a gun. Off: its rounds leave along its view.
    gun_aim: bool = False
    # The learner has an eye height that follows its stance, which its sight, its exposure and the target's sight of its
    # head use (a crouch the order or a scripted intent asks for). On whenever `orders` is. Off: its eye is always the
    # standing one.
    crouch: bool = False
    # Put a low wall (`mapgen.sim.lowcover`) in a corner of every area of the stock-map regions, in the hull
    # field the moves, routes and sight lines read. Off: the maps are as they are. Micro-maps have no field.
    low_cover: bool = False
    # Low light hides a target in a dark area of a stock map (`mapgen.sim.settings.Darkness`); None gives none. Each
    # episode draws its strength from `low_light_strength`: an exam's value, unless the run's trainer sets the range.
    low_light: Darkness | None = LOW_LIGHT
    low_light_strength: tuple[float, float] = EXAM_LIGHT
    # Give the target health and let it die. Off: the target is never hurt and every state, step and output is as
    # before. On: the learner's rounds that hit the target take the motor's damage (`mapgen.sim.jaxmotor.hit_model`
    # of `weapon` against the target wearing `target_armour`) from the health a player starts with; at 0 or less
    # the target is dead, and from then on it is not in sight, not shot at and not counted. The health stays out of
    # the observation.
    target_health: bool = False
    target_armour: str = "none"
    # Draw the shooter's ammo and the target's armour class for each episode from the episode's key
    # (`mapgen.sim.level0loadout`), in place of the fixed `weapon` ammo and `target_armour`. Needs `target_health`.
    # Off: no episode has a loadout and the state, the steps and the observation are as before. On: the
    # observation also holds the stat vector of the learner's own weapon (`own_weapon`: the played `weapon`, with the
    # damage columns of the drawn ammo).
    episode_loadout: bool = False
    # With `episode_loadout`: the observation also holds the armour vector of the learner's glance at the target's
    # armour class (`armour_seen`), which misreads more often with range. Off: no glance is drawn and the
    # observation holds no armour.
    armour_seen: bool = False
    # The skill knobs of the episode that the aim knobs do not carry (`mapgen.sim.skillknobs`).
    skills: SkillOverrides = DEFAULT_SKILLS
    # Each episode's learner wears an armour class (none, light or heavy: `level0loadout.draw` from the episode's
    # key). The observation holds the class as a one-hot (`own_armour`), and with `target_fires` the class scales the
    # damage of every round the target lands on the learner by the theater's hit-group factor. Off: the learner
    # wears none, takes the unscaled damage and the observation holds no armour of its own.
    own_armour: bool = False
    # The learner's carried weight (the kit weight of `weapon`) sets how it speeds up, slows down and stops, as in
    # the game (`mapgen.sim.weightmotion`: the theater's acceleration and friction curves of the weight). Off: the
    # learner moves at the speed it orders at once and stops at once.
    weight_motion: bool = True
    # The observation also holds the carried weight (`own_weight`, the weight over the theater's maximum).
    own_weight: bool = False
    # With `episode_loadout`, on a stage with a gun (`guns` aim or full) and no launcher (`draws_weapon`): each
    # episode plays a weapon drawn from the pool of `mapgen.sim.level0draw` (its shares; its held-out set is never
    # drawn) in place of `weapon`, with each continuous stat scaled by the episode's factor
    # (`mapgen.sim.level0weapons`). The gun, the recoil, the spread and the damage are the drawn, perturbed weapon's,
    # and `own_weapon` is its stat vector from the same numbers. The gun starts unracked and fires no sooner than its
    # drawn, perturbed rack time, so the episode is longer by the draw's mean rack time (`played_seconds`). The
    # target's weapon is drawn on its own key stream and kept in the state; the target plays it only with
    # `target_fires` (else it is passive and the weapon plays where opponents shoot, in level 1). Off: every
    # episode plays `weapon`, racked, for `episode_seconds`.
    weapon_draw: bool = False
    # With `draws_weapon`: the held-out weapon (`level0draw.DrawConfig.held_out`) every episode's learner plays, in
    # place of its draw. The factors, the target's draw and every other key stay as the draw makes them, so the exam
    # of a held-out weapon differs from the training draw's in the weapon alone. None: the drawn weapon.
    exam_weapon: str | None = None
    # With `draws_weapon`: the share group (`level0draw.GROUPS`) every episode's learner draws its weapon from, in
    # place of the whole pool. The exam of a drawn class differs from the training draw's in that restriction alone.
    # Not with `exam_weapon`. None: the whole pool.
    exam_class: str | None = None
    # The hit group the learner's view line is taken to aim at (a scripted bot aims at the chest centre).
    aim_group: str = "chest"
    # Give each episode an urgency, the level-0 command's weight of time against risk: a number in [0, 1] (0: take
    # no risk, 1: time matters most) drawn uniformly from the episode's key. The observation holds it (`urgency`)
    # and, without `orders`, the `time` reward term is multiplied by it, so the choice between moving fast and
    # pieing is learned, not set by a rule. Off: no episode has an urgency and the state, the steps and the
    # observation are as before.
    urgency: bool = False
    # With `urgency` on: give every episode this urgency instead of a drawn one (the exams judge a policy at fixed
    # urgencies). None draws it.
    urgency_value: float | None = None
    # Give each episode an order (`mapgen.sim.level0orderinput`) that the observation holds (`order`), drawn by the
    # sampler of `order_stage`. Off: no episode has an order and the state, the steps and the observation are as before.
    orders: bool = False
    order_stage: str = "aim"
    # With a skill's order stage (`mapgen.sim.level0skills`): the share of episodes that start easy (near the view, a
    # near goal), so a new network meets its reward. An exam plays none.
    easy_share: float = 0.0
    # With `orders`: the seconds from the start of an episode within which picking up the ordered item is paid by the
    # `pickup_done` term; a pickup after them pays nothing.
    pickup_search: float = 10.0
    # The theater's `allow_reload_sprint` for the conflict rows: True is TUG's (a reload runs in a sprint, slower as in
    # any reload), False is the stock engine default (a reload pressed in a sprint is dropped).
    allow_reload_sprint: bool = level0order.RELOAD_IN_SPRINT
    # With `orders`: the mean seconds a changed order takes to reach the bot, as under level 1
    # (`mapgen.sim.level0order.ORDER_LATENCY`). Each episode waits no step or one, so at most one step of `dt`.
    order_latency: float = level0order.ORDER_LATENCY
    # With `orders` and the movement order stage: the share of episodes that get a follow-up order on the same route
    # (half on arrival at a nearer first goal, half at a drawn time before it). Each leg's `time` term is graded
    # against its own `ideal_seconds`, and only the last goal ends the episode. 0: every episode has one order.
    follow_up_share: float = 0.0
    # The share of the episodes whose learner carries a second gun, a pistol drawn evenly (`level0weapons.second_guns`;
    # never a bot with a launcher), and whose order asks to switch to it once in the first half of the episode; in half
    # of them the order asks for the first gun again later. Level 1 decides on a switch: level 0 takes the order as it
    # takes a reload, and learns what a switch does to its gun. Needs `weapon_draw`, `orders` and the full gun.
    switch_share: float = 0.0
    # Let the learner and the target block each other as enemy players do (`hullfield.players_move`): neither ends a
    # step inside the other's hull. Off: they move as before, through each other, and the step is the same program.
    bot_collision: bool = False
    # Let a bot that walks off a ledge fall over time (`hullfield.fall_step`): it drops at gravity's pace and lands
    # some ticks later, and the health the landing costs (the engine's rule, `jumping.fall_damage`) adds to
    # `fall_lost`. Off: it lands in the tick it leaves the ledge, and the state, the steps and the output are as before.
    falling: bool = False
    # Let the learner jump (`mapgen.sim.jumping`; needs `falling`): its intent asks for it, the game's rules decide, and
    # the hull flies until it lands. An episode without a hull field has no height to jump over, so no bot jumps there.
    # Off: the state, the steps and the output are as before.
    jumping: bool = False
    # Let the target fire back at the learner (needs `falling`, whose health pool the damage comes off, and a gun).
    # The target aims through the same motor as the learner, with the episode's `reaction_time` and `aim_spread`:
    # each time the learner comes into its clear line of sight is a new aim target, so its aim holds still for the
    # reaction time and carries one aim error. It holds the trigger while it has that line, as the scripted
    # shooter does, and its gun (the drawn target weapon with `weapon_draw`, else `weapon`) has its own cycle time and
    # never runs dry. The damage of each round that lands (one bullet a round) comes off the learner's health, and
    # the `taken` term charges it as a share of a full health. Off: the target never fires and the state, steps and
    # output are as before.
    target_fires: bool = False
    # A folder that keeps the sampled regions between runs (see `sample_regions`).
    region_cache: Path | None = field(default=None, compare=False, repr=False)
    _regions: dict[bool, tuple[Region, ...]] = field(default_factory=dict, init=False, compare=False, repr=False)

    @property
    def plays_bursts(self) -> bool:
        """The episode's weapon can fire bursts: a drawn weapon (the pool holds a burst-only one)."""
        return level0loadout.plays_bursts(self.guns, weapon_draw=self.weapon_draw, launcher=self.launcher is not None)

    @property
    def has_launcher_inputs(self) -> bool:
        """The bot reads the launcher inputs and makes the switch choice: a launcher run, or a mix."""
        return self.launcher is not None or bool(self.launcher_mix)

    @property
    def mixes_launcher(self) -> bool:
        """The stage has a gun and a launcher mix: a `launcher_share` of its episodes (maybe none) play a launcher."""
        return bool(self.launcher_mix) and self.guns != "off"

    def _check_switch_share(self) -> None:
        if not 0.0 <= self.switch_share <= 1.0:
            raise Level0EnvError(f"switch_share must be in [0, 1], not {self.switch_share}")
        if self.switch_share and not (self.draws_weapon and self.orders and self.guns == "full"):
            raise Level0EnvError("switch_share needs weapon_draw, orders and the full gun")

    @property
    def draws_weapon(self) -> bool:
        """Each episode plays a drawn weapon: `weapon_draw` on a stage with a gun and no launcher."""
        return self.weapon_draw and self.guns != "off" and self.launcher is None

    def _check_reward_weights(self) -> None:
        names = set(self.reward_weights)
        if not {"hit", "path_error"} <= names or not names <= set(REWARD_TERMS):
            raise Level0EnvError(f"reward_weights must name hit and path_error, and may name {list(REWARD_TERMS[2:])}")
        if self.orders and (named := sorted(names & set(TACTIC_TERMS))):
            raise Level0EnvError(
                f"a run with orders has no tactic terms in its reward; remove {named} from reward_weights"
            )

    def _check_exam_weapon(self) -> None:
        if self.exam_weapon is not None and self.exam_weapon not in level0weapons.held_out():
            held = list(level0weapons.held_out())
            raise Level0EnvError(f"exam_weapon must be one of {held}, not {self.exam_weapon!r}")

    def _check_exam_class(self) -> None:
        if self.exam_class is None:
            return
        if self.exam_class not in level0draw.GROUPS:
            raise Level0EnvError(f"exam_class must be one of {list(level0draw.GROUPS)}, not {self.exam_class!r}")
        if self.exam_weapon is not None:
            raise Level0EnvError("exam_class and exam_weapon cannot both be set")

    def _check_loadout(self) -> None:
        if self.episode_loadout and not self.target_health:
            raise Level0EnvError("episode_loadout needs target_health")
        if self.weapon_draw and not self.episode_loadout:
            raise Level0EnvError("weapon_draw needs episode_loadout")
        if self.armour_seen and not self.episode_loadout:
            raise Level0EnvError("armour_seen needs episode_loadout")

    def _check_skill_ranges(self) -> None:
        if not set(self.skill_ranges) <= set(SKILL_RANGES):
            raise Level0EnvError(f"skill_ranges must name knobs of {list(SKILL_RANGES)}")
        for name, (low, high) in self.skill_ranges.items():
            if not (math.isfinite(high) and 0.0 < low <= high):
                raise Level0EnvError(f"skill range {name} must be finite with 0 < low <= high, not {(low, high)}")

    def skill_range(self, name: str) -> tuple[float, float]:
        """The range of the knob `name` of `SKILL_RANGES`: one value when the configuration leaves it fixed."""
        fixed = self.turn_rate if name == "turn_rate" else 1.0
        return self.skill_ranges.get(name, (fixed, fixed))

    def __post_init__(self) -> None:
        self._check_loadout()
        self._check_exam_weapon()
        self._check_exam_class()
        if sorted(self.knob_ranges) != sorted(KNOBS):
            raise Level0EnvError(f"knob_ranges must name exactly {list(KNOBS)}")
        for name, (low, high) in self.knob_ranges.items():
            if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low <= high):
                raise Level0EnvError(f"knob range {name} must be finite with 0 <= low <= high, not {(low, high)}")
        self._check_skill_ranges()
        self._check_reward_weights()
        self._check_switch_share()
        if not 0.0 <= self.follow_up_share <= 1.0:
            raise Level0EnvError(f"follow_up_share must be in [0, 1], not {self.follow_up_share}")
        shares = self.terrain_shares
        if not set(shares) <= set(TERRAIN_KINDS) or not all(v >= 0.0 for v in shares.values()):
            raise Level0EnvError("terrain_shares must name terrain kinds with shares of 0 or more")
        if sum(shares.values()) > 1.0 + 1e-9:
            raise Level0EnvError("terrain_shares must add up to at most 1")
        ranged = self.range_shares
        if not set(ranged) <= set(RANGE_NAMES) or not all(v >= 0.0 for v in ranged.values()):
            raise Level0EnvError(f"range_shares must name range buckets {list(RANGE_NAMES)} with shares of 0 or more")
        if sum(ranged.values()) > 1.0 + 1e-9:
            raise Level0EnvError("range_shares must add up to at most 1")
        if self.rays < 0 or self.ray_refresh < 1 or (self.rays and self.rays % self.ray_refresh):
            raise Level0EnvError("rays must be 0 or more, and ray_refresh at least 1 and a divisor of rays")
        if not (self.ray_step > 0.0) or round(rays.RANGE / self.ray_step) * self.ray_step != rays.RANGE:
            raise Level0EnvError("ray_step must be above 0 and divide the ray range")
        self._check_gun()
        self._check_jump()
        if self.batch < 1 or not (self.dt > 0.0) or not (self.episode_seconds >= self.dt):
            raise Level0EnvError("batch must be at least 1 and episode_seconds at least one step of dt > 0")

    def _check_jump(self) -> None:
        if self.jumping and not self.falling:
            raise Level0EnvError("a jump needs falling: a bot that jumps comes down over time")

    def _ladder_maps(self) -> tuple[MicroMap, ...]:
        """With `ladder_training`, the `ladder` micro-maps that join the regions, since the stock maps have no ladder:
        those of its side of the split in the ladder stage, and the held-out ones in the movement stage's exam, which
        otherwise trains only on regions (and the ladders those hold). Other stages' exams need long-range and peek
        setups a 2-area micro-map cannot hold."""
        joins = self.stage.name == LEVEL0_LADDERS.name or (self.holdout and self.stage.name == LEVEL0_MOVEMENT.name)
        if not (self.ladder_training and joins):
            return ()
        training, held = split(micro_maps({"ladder": LADDER_SIZES}, self.map_seeds))
        return tuple(held if self.holdout else training)

    def _check_launcher_mix(self) -> None:
        if not 0.0 <= self.launcher_share <= 1.0:
            raise Level0EnvError(f"launcher_share must be a share from 0 to 1, not {self.launcher_share}")
        if self.launcher_mix and self.launcher is not None:
            raise Level0EnvError("launcher_mix and launcher are exclusive: a mix draws its launcher per episode")
        if self.launcher_share > 0.0 and not self.launcher_mix:
            raise Level0EnvError("a launcher_share needs launcher_mix rows to draw from")
        if self.mixes_launcher and self.launcher_share > 0.0 and self.target_fires:
            # With a share of 0 every episode plays a gun, as in the stages that leave launchers out.
            raise Level0EnvError("a launcher mix does not play with target_fires yet")
        if self.mixes_launcher and self.target_health and not self.weapon_draw:
            # Only the drawn weapons' hit model has rows to hold the launchers' rounds beside the guns'.
            raise Level0EnvError("a launcher mix plays with target_health only with weapon_draw")

    def _check_melee(self) -> None:
        if not self.plays_melee:
            return
        if self.guns == "off":
            # Without a gun table the motor has no swing to read and would fire a bullet.
            raise Level0EnvError("a melee weapon needs guns aim or full")
        # A weapon draw needs `episode_loadout`, so refusing that refuses the draw.
        if self.episode_loadout or self.launcher_mix or self.target_fires:
            raise Level0EnvError(
                "a melee weapon plays without episode_loadout, a weapon draw, launchers or target_fires"
            )

    def _check_gun(self) -> None:
        if self.aim_group not in bullet_damage.HIT_GROUPS:
            raise Level0EnvError(f"aim_group must be one of {list(bullet_damage.HIT_GROUPS)}, not {self.aim_group!r}")
        if self.guns not in level0guns.GUN_MODES:
            raise Level0EnvError(f"guns must be one of {list(level0guns.GUN_MODES)}, not {self.guns!r}")
        if not 0.0 <= self.start_rounds <= 1.0:
            raise Level0EnvError(f"start_rounds must be a share from 0 to 1, not {self.start_rounds}")
        if self.target_fires and (not self.falling or self.guns == "off" or self.launcher is not None):
            raise Level0EnvError("target_fires needs falling (the health it takes) and a gun (guns aim or full)")
        if self.launcher is not None and self.guns == "off":
            raise Level0EnvError("a launcher needs a gun: set guns to aim or full")
        self._check_launcher_mix()
        self._check_melee()
        if self.launcher is not None and self.target_health:
            # The damage and the weapon columns of the hit model are the weapon's, not the launcher's. A launcher mix
            # with `weapon_draw` has its own rows for them (`launcher_hit_rows`); a single launcher has not.
            raise Level0EnvError("a launcher does not play with target_health or episode_loadout yet")
        if self.guns != "off":
            if abs(self.dt - TICK) > 1e-9:
                raise Level0EnvError(f"a gun plays in steps of {TICK} s, not dt {self.dt}")
            try:
                for row in self.launcher_mix:
                    level0guns.launcher_values(row)
                    if self.target_health:
                        level0guns.blast_damage(row)
                level0guns.learner_gun(self.weapon, self.gun, self.launcher)
                if self.launcher is not None:
                    level0guns.learner_gun(self.weapon, self.gun)
            except ValueError as error:
                raise Level0EnvError(str(error)) from error

    @property
    def plays_melee(self) -> bool:
        """The learner holds a melee weapon (`weapon` names one and no gun or launcher overrides it)."""
        return self.gun is None and self.launcher is None and level0guns.melee_gun(self.weapon) is not None

    @property
    def played_seconds(self) -> float:
        """The episode's length in seconds: `episode_seconds`, plus the mean rack time of the drawn weapons when the
        episode plays a drawn gun (`draws_weapon`), which starts unracked and cannot fire before its rack time."""
        if not self.draws_weapon:
            return self.episode_seconds
        if self.exam_weapon is not None:
            return self.episode_seconds + level0weapons.rack_seconds(self.exam_weapon)
        if self.exam_class is not None:
            return self.episode_seconds + level0weapons.class_rack_seconds(self.exam_class)
        return self.episode_seconds + level0weapons.mean_rack_seconds()

    @property
    def steps(self) -> int:
        return round(self.played_seconds / self.dt)

    @property
    def bound_seconds(self) -> float:
        """The longest episode this configuration's compiled programs are sized for. An exam on a held-out weapon
        or on a weapon class sizes them for the slowest rack of all of them, so that every held-out weapon and
        every class shares one program: the weapon or class and its episode length are arguments
        (`knob_range_array`), not part of the program."""
        if (self.exam_weapon is None and self.exam_class is None) or not self.draws_weapon:
            return self.played_seconds
        racks = [level0weapons.rack_seconds(w) for w in level0weapons.held_out()]
        racks += [level0weapons.class_rack_seconds(g) for g in level0draw.GROUPS]
        return self.episode_seconds + max(racks)

    @property
    def step_bound(self) -> int:
        """`bound_seconds` in steps."""
        return round(self.bound_seconds / self.dt)

    def maps(self) -> tuple[MicroMap | Region, ...]:
        """The maps this configuration plays: the training maps, or the hold-out maps for an exam. Regions of
        the stock maps when `region_sources` is set (sampled once for a configuration). `fixed_maps` wins."""
        if self.fixed_maps is not None:
            return self.fixed_maps
        if self.region_sources is not None:
            if self.holdout not in self._regions:
                self._regions[self.holdout] = sample_regions(
                    self.region_sources,
                    self.region_count,
                    self.region_seed,
                    holdout=self.holdout,
                    held_out=self.held_out,
                    radius=self.region_radius,
                    max_areas=self.region_max_areas,
                    min_height_span=self.min_height_span,
                    cache=self.region_cache,
                    split_maps=self.split_region_maps,
                    cover_ladders=self.cover_ladders and self.ladder_training,
                )
            return self._regions[self.holdout] + self._ladder_maps()
        sizes = dict(self.map_sizes)
        if self.ladder_training:
            sizes.setdefault("ladder", LADDER_SIZES)
        training, holdout = split(micro_maps(sizes, self.map_seeds))
        chosen = holdout if self.holdout else training
        if not chosen:
            raise Level0EnvError("the configuration has no map on the chosen side of the split")
        return chosen


class Observation(NamedTuple):
    """What the learning agent sees, with a leading batch axis."""

    time: Any  # game seconds since the episode began
    position: Any  # 3
    yaw: Any
    pitch: Any
    knobs: Any  # len(KNOBS), in that order
    skill: Any  # len(level0io.SKILLS), in that order: the learner's skill knobs, the motor's and its habits
    waypoint: Any  # 3: the next point of the route
    route_point: Any  # 3: where the route says the agent should be now
    target_position: Any  # 3: where the target is now (the replays and scores read it; the policy does not)
    target_visible: Any
    target_seen: Any  # 3: where the target was `tracking_lag` seconds ago in sight (own position if never seen)
    target_velocity: Any  # 3: the target's sighted velocity `tracking_lag` seconds ago minus the agent's, units/s
    target_age: Any  # seconds since the target was last in sight (0 before it was ever seen)
    target_never_seen: Any  # the target has not been in sight yet this episode
    view_rate: Any  # 2: the agent's yaw and pitch change over the last step, degrees per second
    speed: Any  # the agent's ground speed over the last step, units/s
    on_ground: Any  # the agent did not fall over the last step
    exposure: Any  # the share of the target's hit box in the agent's sight now (0 with no target)
    last_choices: Any  # 4: the last step's fire, peek, pie corner and right-side bits
    # The ring of rays (`mapgen.sim.rays`), each N long (0 columns when the ring is off)
    ray_dist: Any
    ray_floor: Any
    ray_low: Any
    # With a gun (`Level0Config.guns` is not `off`; else None, so the observation is as without a gun):
    ammo_estimate: Any = None  # the bot's own count of the rounds in its gun, never the true one
    reloading: Any = None  # a reload is under way
    shot_wait: Any = None  # seconds until the gun can fire its next round (0: ready)
    # The aim punch has settled to at most the weapon's base spread: the bot feels its own kick and knows its gun. The
    # punch does not turn the learner's bullets, so no scripted shooter waits for it.
    recoil_settled: Any = None
    # With a bipod in play (else None): the learner's bipod is down.
    bipod_down: Any = None
    # With the sights in play (else None): how far the learner's are up, from 0 to 1.
    sights: Any = None
    # With the gun aim in play (else None): how far the learner's gun points beside its view, yaw and pitch in degrees.
    gun_off: Any = None
    # 3: the seconds it has held its breath, the seconds of cooldown left and whether the key was down
    # (`gunaim.breath_seen`)
    breath: Any = None
    fire_mode: Any = None  # `mapgen.sim.jaxguns.mode_seen` of its gun
    magazines: Any = None  # the carried magazines that hold rounds (the loose rounds of a round-by-round weapon)
    # With `Level0Config.weapon_lowering` (else None): seconds until the weapon can fire again, 0 when it is ready. A
    # positive value is a lowered weapon: the bot sees its own view model down, as a player does.
    weapon_wait: Any = None
    # With `episode_loadout` (else None):
    # The stat vector of the learner's own weapon (`weapon_stats.LAYOUT`; `level0loadout.weapon_vectors`): the played
    # gun, with the damage of the drawn ammo; the columns `guns` does not play read 0. Never a weapon name or index.
    own_weapon: Any = None
    # With `Level0Config.armour_seen` (else None): the armour vector (`weapon_stats.ARMOUR_LAYOUT`) of the class the
    # learner reads off the target now, all 0 when the target is not in sight. A wrong reading becomes likelier with
    # range; the target's ammo is never given.
    armour_seen: Any = None
    # With `Level0Config.own_armour` (else None): the one-hot of the learner's own armour class
    # (`level0loadout.ARMOUR_CLASSES`), constant over the episode.
    own_armour: Any = None
    # With `Level0Config.own_weight` (else None): the learner's carried weight over the maximum, constant over
    # the episode.
    own_weight: Any = None
    # With `Level0Config.urgency` (else None): the episode's urgency in [0, 1], the weight of time against risk.
    urgency: Any = None
    # With `Level0Config.orders` (else None): the episode's order, a `mapgen.sim.level0order.Order`.
    order: Any = None
    # With `Level0Config.ladder_training` (else None): 4 numbers about the link the route takes next: 1 when it is a
    # ladder (else 0), then its horizontal direction (a unit vector) and +1 for a climb up or -1 down (0 off a ladder).
    # With `orders` it is instead the 7 numbers of `level0io.next_link_input`.
    next_link: Any = None
    # With `Level0Config.orders` (else None): the route point after the order's move point, the numbers of
    # `level0io.lookahead_input` (`route_lookahead`).
    lookahead: Any = None
    # With `Level0Config.orders` (else None): the flag (`level0order.KEPT`, `CHANGED` or `DROPPED`) and the
    # `level0order.ROW_WIDTH` one-hot of the conflict rows that changed `order` this step.
    conflict_flag: Any = None
    conflict_rows: Any = None
    # With `Level0Config.launcher` (else None): the launcher is out, and a switch to or from it is still under way.
    # The bot knows both from its own hands, as it knows its ammunition.
    launcher_out: Any = None
    launcher_switching: Any = None
    # With `Level0Config.orders` (else None), the rest of what level 0 reads of itself under level 1
    # (`mapgen.sim.level0io.Level0Input`): its velocity over the last step (3, units/s), whether its stance is low and
    # whether it lies down.
    velocity: Any = None
    crouched: Any = None
    prone: Any = None
    # With `Level0Config.falling` (else None): the learner's own health as a share of a full health, in [0, 1].
    health: Any = None
    server: Any = None  # len(level0io.SERVER_VALUES), in that order: the server's movement and fall values


def level0_input(obs: Observation) -> level0io.Level0Input:
    """The `level0io.Level0Input` of each observation in a batch of a run with `orders`: the bot's own state as the
    level-1 hook fills it. A stage with no gun reads no rounds and no reload; without the weapon-lowering switch the
    weapon is always ready."""
    batch = obs.time.shape
    none = jnp.zeros(batch, jnp.float32)
    rays = jnp.stack([obs.ray_dist, obs.ray_floor, obs.ray_low], axis=-1)
    return level0io.Level0Input(
        position=obs.position,
        view=jnp.stack([obs.yaw, obs.pitch], axis=-1),
        velocity=obs.velocity,
        crouched=obs.crouched,
        ammo_estimate=none if obs.ammo_estimate is None else obs.ammo_estimate,
        reloading=jnp.zeros(batch, jnp.bool_) if obs.reloading is None else obs.reloading,
        weapon_ready=jnp.ones(batch, jnp.bool_) if obs.weapon_wait is None else obs.weapon_wait <= 0.0,
        rays=rays,
        now=obs.time,
        # In sight now: the last sighting is this step's.
        target_in_sight=~obs.target_never_seen & (obs.target_age <= 0.0),
        target_seen=obs.target_seen,
        sprint_time=none,
        round_by_round=jnp.zeros(batch, jnp.bool_),
        throw_point=obs.position,
        launcher_out=obs.launcher_out,
        launcher_switching=obs.launcher_switching,
        own_weapon=obs.own_weapon,
        armour_seen=obs.armour_seen,
        own_armour=obs.own_armour,
        own_weight=obs.own_weight,
        next_link=obs.next_link,
        lookahead=obs.lookahead,
        prone=obs.prone,
        bipod_down=obs.bipod_down,
        sights=obs.sights,
        gun_off=obs.gun_off,
        breath=obs.breath,
        fire_mode=obs.fire_mode,
        skill=obs.skill,
        server=obs.server,
    )


class Level0State(NamedTuple):
    """A batch of episodes (leading axis) in play."""

    key: Any
    step: Any
    time: Any
    steps: Any
    dt: Any
    weights: Any  # len(REWARD_TERMS)
    goal: Any  # 3: the point the bot is to reach
    reached: Any  # the bot has been within REACH_RADIUS of the goal
    ends_at_goal: Any  # the episode ends on the step the bot first reaches the goal
    primitives: Any  # the intents may carry a primitive
    slides: Any  # the intents may carry a slide (the stage's `slide` switch)
    map_id: Any  # index into `Level0Config.maps()`
    motors: MotorState  # batch x 2 (learner, target)
    route: Any  # R x 3
    route_arc: Any  # R: route length up to each point
    progress: Any  # the learner's next waypoint
    target_route: Any  # R x 3
    target_next: Any
    decision_noise: Any
    habits: Any  # the learner's habits: a factor for each of `SKILL_RANGES` but the turn rate, by name
    history: IntentArrays  # H: the policy's last intents, newest first
    lag: Any  # how many steps back the applied intent is
    centers: Any  # M x A x 3: the area centres of each map (shared)
    area_count: Any
    visible: Any  # M x A x A: which areas of each map see each other (shared by the batch, see EPISODE_AXES)
    bounds: Any  # M x A x 4 (shared): each area's rectangle (min x, min y, max x, max y)
    floors: Any  # M x A x G x G (shared): the floor height under each grid point of each area
    links: Any  # M x A x D (shared): the areas next to each area, -1 where none
    # M x A x D x LINK_SAMPLES (shared): the floor height at evenly spaced points along each link
    link_floors: Any
    half_width: Any  # the ground's half width along a link and around a centre, units
    # M x A x A x G x G: whether the eye in area i of each map sees an eye at each grid point of area j (shared)
    sight: Any
    seen_times: Any  # S: the times of the target's last positions in sight, newest first, NaN where empty
    seen_points: Any  # S x 3
    velocity: Any  # 3: the agent's velocity over the last step
    view_rate: Any  # 2: the agent's yaw and pitch change over the last step, degrees per second
    target_styles: Any  # SEGMENTS: the target's movement style (index of `target_styles.STYLES`) in each segment
    style_timing: Any  # SEGMENTS: the number in [0, 1) that sets the timing of the style of each segment
    # M x X x Y x L x 2: the hull field of each map (`mapgen.sim.hullfield`), packed (shared): the floor and roof
    # codes of each layer side by side (`hullfield.pack_fields`)
    hull_heights: Any
    # The fields that a round meets and their material codes (`MapTables.round_heights`), None when no map has a field.
    round_heights: Any
    round_origin: Any
    round_materials: Any
    round_clear: Any  # whether the episode's map has glass that no round breaks
    hull_origin: Any  # 2 or 3: the corner of the episode's map's field, and the base height of a packed one
    # M x X x Y x W: what stops a view on each map (`mapgen.sim.sightfield`), 32 boxes of a column per word (shared)
    sight_solid: Any
    sight_origin: Any  # 4: the corner, the bottom and the cell size of the episode's map's sight field
    has_hull: Any  # the episode's map has a field: the hull moves against the mesh, else on the nav ground
    has_target: Any  # the episode has a target (else it is parked, unseen and unhittable)
    # N: the ring's last values, by world direction (`mapgen.sim.rays`), N = 0 without a ring
    ray_dist: Any
    ray_floor: Any  # N
    ray_low: Any  # N
    ray_refresh: Any  # the decisions a full sweep of the ring takes
    # The learner's gun (None with `guns` off): its state as `mapgen.sim.jaxguns` keeps it with one agent, the gun
    # catalogue of one row (shared), and whether the rounds are unlimited (the `aim` mode).
    gun: Any = None
    gun_table: Any = None
    gun_unlimited: Any = None
    # With `orders`: the theater's `allow_reload_sprint` (`Level0Config.allow_reload_sprint`), one per episode.
    allow_reload_sprint: Any = None
    # With `orders`: whether the order's move point is the route's next waypoint, issued again each step as the
    # bot moves on (the movement stage's orders, the nearby points level 1 gives), one per episode.
    route_order: Any = None
    # The learner's recoil (`mapgen.sim.level0recoil`) and the weapon's recoil table (shared); None with `guns` off.
    recoil: Any = None
    recoil_table: Any = None
    # The offsets of the slots one decision's share of the ring covers (`rays.stride`; shared, so the share's size
    # is a shape): a decision casts only those rays.
    ray_stride: Any = None
    # The distances a cast samples and the hull heights it walks (`rays.reach_samples`, `rays.stance_heights`;
    # shared, so their counts are shapes).
    ray_reach: Any = None
    ray_heights: Any = None
    # With `target_health` (else None): the hit model of the learner's rounds (shared) and the target's health.
    hit_model: Any = None
    target_health: Any = None
    # With `episode_loadout` (else None): each episode's ammo (an index into `level0loadout.ammo_types()`) and its
    # target's armour class (an index into `level0loadout.ARMOUR_CLASSES`).
    loadout_ammo: Any = None
    loadout_armour: Any = None
    # With `own_armour` (else None): the armour class the learner wears (an index into `ARMOUR_CLASSES`).
    own_armour_class: Any = None
    # With `weight_motion` (else None): the learner's motion curves (`weightmotion.curves_at`) at its kit weight, and
    # the weight over the heaviest kit.
    weight_motion: Any = None
    weight_input: Any = None
    # With `weight_motion` (else None): the learner's velocity and run limit at the end of the last step
    # (`weightmotion.Walk`).
    walk: Any = None
    # With `episode_loadout`: the stat vector the learner reads of its own weapon (`level0loadout.weapon_vectors`).
    loadout_weapon: Any = None
    # With `weapon_draw` (else None): the learner's drawn gun table and recoil table of one row each (per episode, not
    # shared; the step reads them in place of `gun_table` and `recoil_table`), its factors (`level0draw.FACTOR_NAMES`)
    # and the target's drawn weapon (an index into `level0weapons.pool().weapons`) and factors. `loadout_ammo` is
    # then the learner's drawn weapon.
    drawn_gun_table: Any = None
    drawn_recoil_table: Any = None
    # With a launcher mix (else None): the episode's weapon (0: the rifle, k: row k - 1 of `Level0Config.launcher_mix`)
    # and each weapon's arming distance (units). On a stage with no gun and a mix: zeros the observation shows as
    # the launcher inputs.
    launcher_kind: Any = None
    launcher_arming: Any = None
    launcher_zero: Any = None
    weapon_factors: Any = None
    target_weapon: Any = None
    target_factors: Any = None
    # With `armour_seen`: the armour class the learner reads off the target now (-1: not in sight), kept over one
    # sighting.
    armour_read: Any = None
    # With the weapon-lowering switch (else None): how far from the eye a wall lowers the learner's weapon, units.
    wall_reach: Any = None
    # The foot and far end of each ladder link of each map (M x A x D x 2 x 3, NaN off ladders; shared; a one-value
    # placeholder without `ladder_training`). With `ladder_training` (None without): for each bot (learner, target)
    # the flat index (area x D + slot) of the ladder link it is on (-1: none) and the whole steps it has been on it.
    ladder_ends: Any = None
    climb_link: Any = None
    climb_time: Any = None
    # With `ladder_training` or `orders` (else None): the index of the learner's route (`route_index`) in the area it
    # stands in. The ladder mount, the next-link input, the movement order's move point and the fall rule's waypoint
    # read the route from there: the learner's waypoint (`progress`) moves on only when it walks near the centre of
    # an area (`waypoint_reached`), which its move points do not aim at.
    route_at: Any = None
    # With `urgency` (else None): each episode's urgency in [0, 1], which weights its `time` reward term (not with
    # `orders`, which refuses it).
    urgency: Any = None
    # With `orders` (else None): each episode's order (a `mapgen.sim.level0order.Order`), fixed for the episode.
    order: Any = None
    # With `orders` (else None): the order of the step before, and whether the bot still plays it when the order
    # changes (`order_in_force`). Drawn once for each episode.
    order_before: Any = None
    order_late: Any = None
    # With `orders` (else None): the pie corner (True) or peek an exam placed each episode as, and the side (+1 or -1)
    # it placed it on. A scenario setup that draws them (`positionalexam.with_kinds`) overwrites the defaults.
    placed_corner: Any = None
    placed_side: Any = None
    # With `bot_collision` (else None): for each episode, whether its learner and target block each other.
    bot_collision: Any = None
    # With `falling` (else None): the downward speed of each bot (learner, target) in the air, units a second, and
    # the health its falls have cost it so far.
    fall_speed: Any = None
    # The way through the doors that a player opens (`level0tables.Passage`, shared) and D: the time from which each
    # door of the episode's map stands open; None when no map has such a door.
    passage: Any = None
    # With low light on the maps (`MapTables.dark`, shared; else None): the chance that the learner misses a target in
    # total darkness this episode, and the key of its looks (`mapgen.sim.sight.held_draws`).
    dark: Any = None
    miss_dark: Any = None
    look_key: Any = None
    doors_open: Any = None
    # What breaks on each map (`breakage.Breakables`, shared) and D: the damage that each breakable of the episode's
    # map has taken; None when nothing on the maps breaks.
    breaking: Any = None
    breaking_taken: Any = None
    fall_lost: Any = None
    # The server's movement and damage values of each episode (`settings.PlayValues`, one array of episodes each).
    play_values: Any = None
    # With a hit model for the learner's or the target's rounds (else None): the factor a bullet hit leaves on the top
    # speed of each bot (learner, target), 1 for none (`mapgen.sim.speedfactors`).
    slowed: Any = None
    # The skill knobs `w42.armour_misread` (with `armour_seen`) and `damage.bot_scale` (with `falling`), one per
    # episode (`mapgen.sim.skillknobs`).
    misread_most: Any = None
    bot_scale: Any = None
    # With `falling` (else None): the learner's view punch (`mapgen.sim.viewpunch`; yaw and pitch), which its
    # observation adds to the view of its motor.
    view_punch: Any = None
    # With `orders` (else None): whether the bot has picked up the ordered item, and the seconds from the start of
    # the episode within which a pickup is paid (`Level0Config.pickup_search`), one per episode.
    picked: Any = None
    pickup_search: Any = None
    # What the path term has charged the episode so far (a positive sum). An episode that ends at its goal is paid
    # it back on the goal step, so reaching the goal never costs path error: a bot that reaches it always ends
    # above one that does not.
    path_paid: Any = None
    # With `target_fires` (else None): the target's gun state, its gun and recoil tables (one row per episode), the
    # hit model of its rounds against the learner (shared; with a drawn weapon each episode's row is `target_weapon`),
    # and whether it had a clear line to the learner at the end of the last step.
    target_gun: Any = None
    target_gun_table: Any = None
    target_recoil_table: Any = None
    target_hit_model: Any = None
    target_sees: Any = None
    # With `orders` (else None): the follow-up still to come in each episode (`FOLLOW_NONE`, `FOLLOW_ON_ARRIVAL` or
    # `FOLLOW_MID_ROUTE`; it turns to `FOLLOW_NONE` once given), the goal it sets, and the time a mid-route one is
    # given. The current order's leg: the time it was given and the route length it covers (NaN: the whole route
    # to the goal, `goal_distance`).
    follow_up: Any = None
    follow_goal: Any = None
    follow_time: Any = None
    leg_start: Any = None
    leg_distance: Any = None
    # With `orders` (else None): the share of the magazine below which the episode's order asks for a tactical reload
    # out of the target's sight (`practice_reload`); 0 for an episode that asks for none.
    tactical_reload_below: Any = None
    # With `switch_share` (else None): the times (2) at which the order asks for the other gun, infinite for none, and
    # the hit model row and the stat vector of each gun the learner carries (2, 2 x L). `loadout_ammo` and
    # `loadout_weapon` are those of the gun in its hand.
    switch_times: Any = None
    guns_ammo: Any = None
    guns_vectors: Any = None
    # With `orders` (else None): whether the episode's order is a turn onto its aim point (`with_turn`), which counts
    # as reached when the view comes within the hit box of the point, not when the bot comes within reach of a goal;
    # and whether the bot has fired a round against its order (while it said not to fire).
    easy: Any = None
    turns: Any = None
    disobeyed: Any = None
    # With `orders` (else None): the seconds the watch point of a peek or a pie corner has been in sight without a break
    # (`_carries_out`), and whether the bot has carried the order out.
    watched: Any = None
    carried_out: Any = None
    # With `falling` (else None): the seconds since the eyes of each bot (learner, target) went under water, 0 out of it
    # (`mapgen.sim.drowning`).
    under_water: Any = None
    # The water boxes of each map (`mapgen.sim.water.boxes`; shared).
    water: Any = None
    # The triggers that hurt of each map (`mapgen.sim.hurt.stacked`; shared) and the state of `hurt.step`. Both None
    # without `falling` and when no map of the sources has one.
    hurts: Any = None
    hurting: Any = None


# The fields of `Level0State` that hold one table per map, shared by every episode of the batch: an episode reads
# its own map's rows through `map_id`. They have no batch axis, so copying them into each episode (and into each
# redraw of a setup) does not scale the cost of a reset with the batch.
SHARED_FIELDS: Final = (
    "visible",
    "sight",
    "centers",
    "bounds",
    "floors",
    "links",
    "link_floors",
    "hull_heights",
    "sight_solid",
    "round_heights",
    "round_materials",
    "gun_table",
    "target_hit_model",
    "recoil_table",
    "ray_stride",
    "ray_reach",
    "ray_heights",
    "hit_model",
    "ladder_ends",
    "launcher_arming",
    "passage",
    "breaking",
    "water",
    "hurts",
    "dark",
)


# The `in_axes` / `out_axes` of a `jax.vmap` over the episodes of a `Level0State`.
EPISODE_AXES: Final[Any] = Level0State._make(None if name in SHARED_FIELDS else 0 for name in Level0State._fields)


def map_episodes(fn: Callable[[Level0State], Any], state: Level0State) -> Any:
    """`fn(episode)` for each episode of the batch `state`, stacked: the leaves of `fn`'s result with a leading
    batch axis. The shared tables reach `fn` whole."""
    return jax.vmap(fn, in_axes=(EPISODE_AXES,))(state)


def episode_leaves(fn: Callable[..., Any], *states: Level0State) -> Level0State:
    """`fn` applied to each per-episode leaf of `states` (as `jax.tree.map`); the shared tables are taken from the
    first state unchanged."""
    shared = {name: getattr(states[0], name) for name in SHARED_FIELDS}
    stripped = [s._replace(**dict.fromkeys(SHARED_FIELDS)) for s in states]  # ty: ignore[invalid-argument-type]
    result: Level0State = jax.tree.map(fn, *stripped)._replace(**shared)
    return result


class StepInfo(NamedTuple):
    """The terms behind a step's reward."""

    path_error: Any
    hit: Any
    # The step began after the reaction time: it counts for the hit rate.
    counted: Any
    reached: Any  # the bot has reached the goal by the end of the step
    fell: Any  # a fall that ended this step cost the bot health
    exposed: Any  # the target's eye sees the agent's eye
    map_id: Any  # index into `Level0Config.maps()` of the map the episode is played on
    style: Any  # the target's movement style this step (index of `target_styles.STYLES`)
    in_sight: Any  # the agent's eye sees the target at the end of the step (what its hit needs)
    goal_done: Any = False  # the episode has ended on its goal reward: the bots are frozen from the next step on
    # With a gun (else None): the rounds the gun fired this step, and the seconds of avoidable bad gun timing with
    # the enemy in sight: the firing time of the rounds a reload begun with rounds in the clip threw away, or the
    # step when it began empty and no reload was begun.
    shots: Any = None
    bad_reload: Any = None
    # With `target_health` (else None): the health the learner's rounds removed this step (at most what the target
    # had left), the target is dead at the end of the step, and the rounds the learner fired this step.
    damage: Any = None
    killed: Any = None
    rounds: Any = None
    # What the shot cost reads (for tests and checks): the rounds fired this step (the applied trigger without a gun,
    # 0 once the episode is over) and whether the target is in sight by the hit rule (the area table only).
    fired: Any = None
    hit_sight: Any = None
    # With a gun (else None): a reload is under way at the end of the step with the target in sight.
    reloading: Any = None
    # With `orders` (else None): the order's fire after the conflict rows, whether the weapon was
    # lowered this step (it fired no round whatever the trigger), and the learner's ground speed over the step.
    order_fire: Any = None
    lowered: Any = None
    speed: Any = None
    # With a gun and an order (else None): the order, after the conflict rows, asks for a reload at the start of the
    # step; and with a gun (else None): a reload is under way at the end of the step, in sight or not.
    reload_asked: Any = None
    reload_running: Any = None
    # With `target_fires` (else None): the health the target's rounds took from the learner this step (at most what
    # it had left; 0 once the episode is over).
    taken: Any = None
    # With `orders` (else None): the bot has carried out its peek or pie corner by the end of the step (`_carries_out`).
    carried_out: Any = None
    # With a launcher mix (else None): the episode's weapon (0: the rifle, k: row k - 1 of the mix) and the distance
    # from the learner's shot start to the target now, which the launcher exam diagnostics bucket by range.
    launcher_kind: Any = None
    launcher_range: Any = None
    # The health the bot lost to a fall that ended this step (0 once the episode is over).
    fall_health: Any = 0.0
    # The episode was still running when the step began: a dead bot, or one at its goal, plays no more steps, and a
    # mean over an episode is over these steps only (None: every step counts).
    running: Any = None
    # With the jump on (None without it): the learner took off in this step, and it is in the air at its end.
    jumped: Any = None
    airborne: Any = None
    # With `switch_share` (else None): the gun in hand at the end of the step (0: the first gun, 1: the second).
    hand: Any = None


# What a step of an ended episode records as nothing: the frozen bot does not see, shoot, hit or fall.
_NOTHING_WHEN_OVER: Final = (
    "hit",
    "counted",
    "fell",
    "fall_health",
    "exposed",
    "in_sight",
    "shots",
    "bad_reload",
    "damage",
    "rounds",
    "fired",
    "hit_sight",
    "reloading",
    "reload_asked",
    "reload_running",
    "taken",
)


class StepResult(NamedTuple):
    state: Level0State
    observation: Observation
    reward: Any
    done: Any
    info: StepInfo
