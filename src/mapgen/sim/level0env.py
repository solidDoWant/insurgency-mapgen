"""The level-0 training environment: short micro-scenarios on micro-maps, with skill knobs sampled per episode.

Each episode puts one learning agent (id 0) and one passive target (id 1) on a micro-map of
`mapgen.sim.micromaps`, or on a region of a stock map (`mapgen.sim.regions`) when the configuration
has `region_sources`: the areas have their own heights, so routes climb stairs and ladders. The agent
has a route, a seeded walk over the map's areas, and is scored on how close it stays to where the route
says it should be at each moment (the route walked at `RUN_SPEED`). The target walks its own seeded
walk with no reversals at `RUN_SPEED` and never shoots. The agent is also scored on hits: a step where
it fires and its view is on the target while the target is in sight. On a micro-map the target is
always in sight; on a region the sight matrix of the region decides. Both bots move and aim through
`mapgen.sim.jaxmotor.motor_step`, so the speed limits and the
aim rules are those of the played rounds.

The level-0 knobs are sampled per episode from the ranges of the stage configuration, and are inputs to
the policy (`Observation.knobs`). They are limits on top of the policy's decisions: reaction time, aim
spread and the turn rate work inside the motor, tracking lag delays what the policy sees of the target
(`Observation.target_seen` and `target_velocity` are the target's position and velocity `tracking_lag`
seconds ago), and decision-timing noise holds the policy's intent back by 0 to `decision_noise` seconds,
drawn at every step (never going back to an older intent). An intent with no view change is held back too:
the motor aims at the target as it was at the decision the noise picked.

An intent may carry a `view_change` (the learned aim: the motor turns the view by it within its limits) or
none (the motor's own aim at the target, as the scripted controller plays). `teacher_view` gives the scripted
aim of an intent as a view change.

The stage teaches movement and aim only. Everything else is absent: the stage's feature switches turn
off respawns, counterattacks, objectives and teammates; the level-0 primitives (pie corner, peek, strafe
and shoot) are taken out of every intent unless the configuration sets `primitives` (the positional stage
 sets it; `mapgen.sim.positionalexam`), and the target never fires unless `Level0Config.target_fires` is set.

`reset(key, config)` and `step(state, action)` work on a batch of episodes; `scripted_policy` is the
scripted level-0 controller with the signature of a policy, `policy(obs, key) -> action`.
"""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

from mapgen.model.navgraph import JUMP_HEIGHT, LADDER_SPEED
from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim import (
    bipod,
    breakage,
    bullet_damage,
    bullet_pierce,
    drowning,
    gunaim,
    habits,
    hullfield,
    hurt,
    jaxcache,
    jaxdrops,
    jaxguns,
    jumping,
    kit_values,
    ladders,
    leaning,
    level0draw,
    level0guns,
    level0io,
    level0loadout,
    level0order,
    level0orderinput,
    level0recoil,
    level0weapons,
    rays,
    roundfield,
    settings,
    sightfield,
    speedfactors,
    target_styles,
    viewpunch,
    wallslide,
    water,
    weapon_stats,
    weightmotion,
)
from mapgen.sim import sight as sightrule
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL0_LADDERS, LEVEL0_MOVEMENT, LEVEL0_STAGE, TACTIC_TERMS, TERRAIN_KINDS
from mapgen.sim.doors import walk_through
from mapgen.sim.features import CurriculumStage
from mapgen.sim.guns import Gun, tick_count
from mapgen.sim.healthbit import UNHURT, health_bit
from mapgen.sim.jaxmotor import (
    NEVER,
    NO_PRIMITIVE,
    PEEK,
    PIE_CORNER,
    SLACK,
    STANCES,
    STAND_EYE_HEIGHT,
    IntentArrays,
    MotorState,
    body_stance,
    body_yaw,
    clamp_view,
    hit_box_offset,
    hit_model,
    idle_intents,
    is_behind,
    lagged_point,
    land_rounds,
    limit_speed,
    look_at,
    low_stance,
    motor_state,
    motor_step,
    slide_met,
    stamina_spent,
    standing_on_ladder,
    still_slides,
    teacher_view_change,
    to_world,
    view_owned,
    with_jump,
    with_stamina,
)
from mapgen.sim.level0tables import (
    MapTables,
    map_tables,
)
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.map import LADDER_REACH
from mapgen.sim.micromaps import JITTER, LADDER_SIZES, SPACING, MicroMap, micro_maps, split
from mapgen.sim.motorconstants import PEEK_OFFSET
from mapgen.sim.movement import WALK_SPEED
from mapgen.sim.ranges import RANGE_BUCKETS, RANGE_NAMES, fire_asked
from mapgen.sim.regions import MAX_AREAS, RADIUS, SIGHT_GRID, Region, RegionSource, sample_regions
from mapgen.sim.round_order import rounds_that_count
from mapgen.sim.settings import (
    DEFAULT_KNOBS,
    EXAM_LIGHT,
    HUMAN_AIM,
    LOW_LIGHT,
    MEASURED_AIM_RANGE,
    TURN_RATE_RANGE,
    Darkness,
)
from mapgen.sim.skillknobs import DEFAULT_SKILLS, SkillOverrides
from mapgen.sim.somerows import for_some

logger = logging.getLogger(__name__)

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


def _route_points(config: Level0Config) -> int:
    """Route points enough for an episode at `RUN_SPEED` on the shortest possible area spacing."""
    spacing = SPACING - 2 * JITTER if config.region_sources is None and config.fixed_maps is None else MIN_ROUTE_SPACING
    return max(math.ceil(RUN_SPEED * config.bound_seconds / spacing) + 2, config.min_route_points or 0)


def route_points(config: Level0Config) -> int:
    """How many points each route of the configuration has."""
    return _route_points(config)


def _goal_distance(config: Level0Config) -> float:
    return RUN_SPEED * config.played_seconds * GOAL_FRACTION


def _buffer_high(config: Level0Config, name: str) -> float:
    """The highest value of knob `name` the state's buffers are sized for: the configured one, and at least the
    default's. Every range inside the default range (an exam's skill settings) then gives the same shapes, so they
    share compiled programs; a longer buffer never changes what is read from it."""
    return max(config.knob_ranges[name][1], DEFAULT_KNOB_RANGES[name][1])


def _history_length(config: Level0Config) -> int:
    return math.floor(_buffer_high(config, "decision_noise") / config.dt + 1e-6) + 1


def _seen_length(config: Level0Config) -> int:
    """Target positions enough to look back the longest tracking lag and one step before it."""
    return math.ceil(_buffer_high(config, "tracking_lag") / config.dt - 1e-6) + 3


def knob_range_array(config: Level0Config) -> jax.Array:
    """`config.knob_ranges` as a `len(KNOBS)` x 2 array (lowest, highest), the order of `KNOBS`, and one more row
    that holds the config's fixed urgency (`urgency_value`, else 0) in its first column: the value is an argument of
    the compiled reset, so the urgencies an exam runs at share one program."""
    # The next two rows hold the held-out weapon's catalogue row (-1 for none) with the episode's steps, and its
    # goal distance: arguments of the compiled reset, so the weapons of an exam share one program.
    weapon = -1 if config.exam_weapon is None else level0weapons.catalogue_index(config.exam_weapon)
    # The goal row's second column holds the weapon class's index in `level0draw.GROUPS` (-1 for none): the class
    # an exam draws from is an argument too.
    group = -1 if config.exam_class is None else level0draw.GROUPS.index(config.exam_class)
    rows = [config.knob_ranges[name] for name in KNOBS] + [
        (config.urgency_value or 0.0, 0.0),
        (float(weapon), float(config.steps)),
        (_goal_distance(config), float(group)),
        # The range of the strength of low light: training and its exams share a program.
        config.low_light_strength,
        # The ranges of the other skill knobs, in the order of `SKILL_RANGES`.
        *(config.skill_range(name) for name in SKILL_RANGES),
    ]
    return jnp.asarray(rows, jnp.float32)


def program_key(config: Level0Config) -> str:
    """The text that names the compiled reset of `config` when its knob ranges are passed as an argument
    (`knob_ranges` of `reset_counted`): the configuration with only the buffer sizes left of its ranges."""
    sizes = {name: (0.0, _buffer_high(config, name)) for name in KNOBS}
    # The fixed urgency is an argument (`knob_range_array`): only whether there is one changes the program.
    fixed = None if config.urgency_value is None else 0.0
    # The exam weapon is an argument too (`knob_range_array`): only whether there is one changes the program.
    held = None if config.exam_weapon is None else level0weapons.held_out()[0]
    # So is the exam class.
    named = replace(
        config,
        knob_ranges=sizes,
        skill_ranges={},
        urgency_value=fixed,
        exam_weapon=held,
        exam_class=None if config.exam_class is None else level0draw.GROUPS[0],
        low_light_strength=(0.0, 0.0),
    )
    # `gun` is left out of the config's repr and comparison, so name it here: two configs that differ only in
    # the gun override must not share a compiled program.
    return repr(named) + f"|gun={config.gun!r}"


def draw_program_key(config: Level0Config) -> str:
    """`program_key` for the compiled episode draws: the same program serves the training and the hold-out split
    when both hold as many maps. The split only picks which maps' tables are passed in (`map_tables`); the program
    itself reads the number of maps, so that count stands in for the flag."""
    return program_key(replace(config, holdout=False)) + f"|maps={len(config.maps())}"


def _wrap(degrees: Any) -> Any:
    return (degrees + 180.0) % 360.0 - 180.0


def grounded(state: Level0State, start: jax.Array, end: jax.Array, crouched: jax.Array) -> jax.Array:
    """Where a bot standing at `start` that the motor moved to `end` ends the step. On a map with a hull field,
    its hull (crouched or standing) moves against the collision mesh (`wallslide.move`): it cannot
    end inside solid space, climbs at most a stair step and falls down a drop. Without a field it is put on the
    nav ground (`on_ground`)."""
    height = jnp.where(crouched, hullfield.STANCE_HEIGHTS[1], hullfield.STANCE_HEIGHTS[0])
    hull = wallslide.move((state.hull_heights, None, state.hull_origin, state.map_id), start, end, height)
    result: jax.Array = jnp.where(state.has_hull, hull, on_ground(state, end))
    return result


# Units of ground distance one unit of height difference is worth when two strips are equally near.
HEIGHT_TIE: Final = 1e-3


def on_ground(state: Level0State, point: jax.Array) -> jax.Array:
    """`point` moved to the nearest place of the walkable ground (the strips along the links and the discs at
    the area centres); a point on the ground stays where it is in x and y. Its height is the ground's height
    under it: over an area, its floor grid; on a strip, the floor read along the link (`link_floor_at`), so a
    bot never hangs in the air over a drop or sinks into a stair. Where strips overlap (a stair over a landing)
    the one nearest the bot's own height is used."""
    count = state.area_count
    centers, links = episode_centers(state), state.links[state.map_id]
    here = jnp.arange(centers.shape[0]) < count
    start = centers[:, None, :2]
    end = jnp.where(links[..., None] >= 0, centers[jnp.maximum(links, 0)][..., :2], start)
    along = end - start
    length = jnp.maximum((along**2).sum(-1), 1e-6)
    t = jnp.clip(((point[:2] - start) * along).sum(-1) / length, 0.0, 1.0)
    ladder = None
    if state.climb_link is not None:
        # A ladder is climbed (`climb_ladders`), not walked: its strip ends halfway, where a map without area
        # rectangles has the ladder's foot (`level0tables.ladder_ends`), on the floor of the area it starts from.
        ladder = ~jnp.isnan(state.ladder_ends[state.map_id][..., 0, 0])
        t = jnp.where(ladder, jnp.minimum(t, 0.5), t)
    nearest = start + along * t[..., None]
    offset = point[:2] - nearest
    distance = jnp.linalg.norm(offset, axis=-1)
    pulled = nearest + offset * (jnp.minimum(state.half_width, distance) / jnp.maximum(distance, 1e-6))[..., None]
    floor = jnp.where(links >= 0, link_floor_at(state.link_floors[state.map_id], t), centers[:, None, 2])
    if ladder is not None:
        floor = jnp.where(ladder, state.link_floors[state.map_id][..., 0], floor)
    cost = jnp.where(here[:, None], jnp.maximum(distance - state.half_width, 0.0), jnp.inf)
    if ladder is not None:
        # The ground of the two areas of a ladder meets at the ladder, each at its own floor. On the ground of an
        # area at a ladder, and on the strips into one, only ground within a stair step of the bot's height is
        # ground to it, so walking past the ladder never puts it on the far end's floor: it gets there by
        # climbing. A strip with a ledge on it (a drop) keeps the floor it reads where the bot stands
        # (`link_floor_at`), as everywhere.
        samples = state.link_floors[state.map_id]
        ledge = jnp.any(jnp.abs(jnp.diff(samples, axis=-1)) > STEP_HEIGHT, axis=-1) & (links >= 0) & ~ladder
        ladder_area = jnp.any(ladder, axis=1)
        into_ladder_area = (links >= 0) & ladder_area[jnp.maximum(links, 0)]
        at_ladder = (ladder_area[:, None] | into_ladder_area) & ~ledge
        cost = jnp.where(at_ladder & (jnp.abs(floor - point[2]) > STEP_HEIGHT), jnp.inf, cost)
    best = jnp.argmin(cost + HEIGHT_TIE * jnp.abs(floor - point[2]))
    chosen = pulled.reshape(-1, 2)[best]
    moved = point.at[:2].set(jnp.where(cost.reshape(-1)[best] > 0.0, chosen, point[:2]))
    inside, grid_z = _area_floor(state, moved)
    return moved.at[2].set(jnp.where(inside, grid_z, floor.reshape(-1)[best]))


# A rise between two floor samples of a link up to this many units is a slope or a stair, and the floor is blended
# between them; a bigger one is a ledge, and a point between them stands on the nearer sample's floor.
STEP_HEIGHT: Final = 18.0


def link_floor_at(samples: Any, t: Any) -> Any:
    """The floor height at fraction `t` (0 at the area, 1 at its neighbour) of each link, from its samples
    (`... x LINK_SAMPLES`, evenly spaced, ends included)."""
    last = samples.shape[-1] - 1
    u = t * last
    k = jnp.minimum(jnp.floor(u).astype(jnp.int32), last - 1)
    f = u - k
    z0 = jnp.take_along_axis(samples, k[..., None], axis=-1)[..., 0]
    z1 = jnp.take_along_axis(samples, k[..., None] + 1, axis=-1)[..., 0]
    blended = z0 + (z1 - z0) * f
    return jnp.where(jnp.abs(z1 - z0) <= STEP_HEIGHT, blended, jnp.where(f < 0.5, z0, z1))


def _area_floor(state: Level0State, point: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Whether `point` is over the rectangle of an area, and the floor height there from the area's grid (blended
    between the four nearest grid points). Of several areas over the point, the one whose floor is nearest its
    height."""
    bounds = state.bounds[state.map_id]
    x0, y0, x1, y1 = bounds[:, 0], bounds[:, 1], bounds[:, 2], bounds[:, 3]
    gap = jnp.hypot(
        jnp.maximum(jnp.maximum(x0 - point[0], point[0] - x1), 0.0),
        jnp.maximum(jnp.maximum(y0 - point[1], point[1] - y1), 0.0),
    )
    has_rect = (jnp.arange(bounds.shape[0]) < state.area_count) & (x1 > x0) & (y1 > y0)
    last = SIGHT_GRID - 1
    u = jnp.clip((point[0] - x0) / jnp.maximum(x1 - x0, 1e-3), 0.0, 1.0) * last
    v = jnp.clip((point[1] - y0) / jnp.maximum(y1 - y0, 1e-3), 0.0, 1.0) * last
    i0 = jnp.minimum(jnp.floor(u).astype(jnp.int32), last - 1)
    j0 = jnp.minimum(jnp.floor(v).astype(jnp.int32), last - 1)
    fu, fv = u - i0, v - j0
    g = state.floors[state.map_id]
    rows = jnp.arange(g.shape[0])
    z = (
        g[rows, i0, j0] * (1 - fu) * (1 - fv)
        + g[rows, i0 + 1, j0] * fu * (1 - fv)
        + g[rows, i0, j0 + 1] * (1 - fu) * fv
        + g[rows, i0 + 1, j0 + 1] * fu * fv
    )
    area = jnp.argmin(jnp.where(has_rect, gap + HEIGHT_TIE * jnp.abs(z - point[2]), jnp.inf))
    return has_rect[area] & (gap[area] <= 0.0), z[area]


def seen_from(state: Level0State, target_area: jax.Array, point: jax.Array) -> jax.Array:
    """Whether the eye of a player in area `target_area` sees the eye of a player standing at `point`.

    The point picks the grid point of its nearest area that is nearest to it, so a player behind cover in a
    large area is not seen as the whole area is."""
    area = area_of(state, point)
    return sightrule.grid_seen(state.sight, state.bounds, target_area, area, point, map_id=state.map_id)


def area_of(state: Level0State, point: jax.Array) -> jax.Array:
    """The index of the area of `state`'s map nearest `point`."""
    return _area_of(episode_centers(state), state.area_count, point)


def episode_centers(state: Level0State) -> jax.Array:
    """A x 3: the area centres of the episode's map (`state` is one episode, inside `map_episodes`)."""
    return jnp.asarray(state.centers[state.map_id])


def _area_of(centers: jax.Array, count: jax.Array, point: jax.Array, height_weight: float = 1.0) -> jax.Array:
    """The index of the area whose centre is nearest `point` in 3D, among the first `count` areas. A
    `height_weight` under 1 scales the height difference down, so the area is found mostly by x and y."""
    distance = jnp.linalg.norm((centers - point) * jnp.asarray([1.0, 1.0, height_weight]), axis=-1)
    return jnp.argmin(jnp.where(jnp.arange(centers.shape[0]) < count, distance, jnp.inf))


# How many route points from the bot's last route index `route_index` and `route_ahead` look at. Route points are
# at least `MIN_ROUTE_SPACING` apart and a step moves a bot less than that (or one ladder), so a bot that stays on
# its route is within the first few of them; finding the area of every route point on every step cost about 20
# times as much as the rest of the route read on a CPU batch of 1,024 episodes on a map of 512 areas.
ROUTE_WINDOW: Final = 8


def _route_window(centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array) -> tuple[Any, Any, Any]:
    """`ROUTE_WINDOW` points of `route` from `index` on (from the window's own start when `index` is too near the
    end): their indices into `route`, the points and their areas."""
    size = min(ROUTE_WINDOW, route.shape[0])
    first = jnp.minimum(index, route.shape[0] - size)
    points = jax.lax.dynamic_slice_in_dim(route, first, size)
    areas = jax.vmap(lambda point: _area_of(centers, count, point))(points)
    return first + jnp.arange(size), points, areas


def _reachable(order: jax.Array, areas: jax.Array, index: jax.Array) -> Any:
    """Which points of a route window a bot at route place `index` can have reached: those from `index` on up to the
    end of the route's next area after the area of `index`. A later point in an area the route visits again after
    a loop is not one of them: stepping into that area gives the bot's place there only once it has walked the
    loop, so the place never runs past route points the bot has not passed."""
    start = jnp.argmax(order >= index)
    changed = jnp.concatenate([jnp.zeros(1, jnp.int32), (areas[1:] != areas[:-1]).astype(jnp.int32)])
    runs = jnp.cumsum(jnp.where(jnp.arange(areas.shape[0]) > start, changed, 0))
    return (order >= index) & (runs <= 1)


def route_index(centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, position: jax.Array) -> Any:
    """The index of the first point of `route` (the area centres a bot walks, one episode), from `index` on, in the
    area of the bot at `position`; `index` when none of the next `ROUTE_WINDOW` points is. Kept from step to step it
    says where on the route the bot is, also for a bot that does not walk through the area centres (the learner,
    whose move points never land on them): it passes a waypoint only near it (`waypoint_reached`). Searched from the
    last index and only up to the end of the route's next area (`_reachable`), a route that turns back through an area
    it crossed before gives the later visit, and one that loops away and comes back is not skipped."""
    here = _area_of(centers, count, position)
    order, _, areas = _route_window(centers, count, route, index)
    inside = _reachable(order, areas, index) & (areas == here)
    return jnp.where(jnp.any(inside), order[jnp.argmax(inside)], index).astype(jnp.int32)


def route_ahead(centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, position: jax.Array) -> Any:
    """The point of `route` (one episode) in the next area after the one the bot at `position` is in: the first
    point after the bot's own area, searched from `index` on (`route_index`), whose area is another; the last point
    of the window (`ROUTE_WINDOW`) when the window ends in the bot's area. A bot in none of the reachable areas
    (`_reachable`) gets the first point after the area of `index`."""
    return _route_ahead_at(centers, count, route, index, position)[1]


def _route_ahead_at(
    centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, position: jax.Array
) -> tuple[Any, Any]:
    """`route_ahead` with the point's index into `route`."""
    here = _area_of(centers, count, position)
    order, points, areas = _route_window(centers, count, route, index)
    inside = _reachable(order, areas, index) & (areas == here)
    # A bot in none of the reachable areas (it cut through a later area of the route, or stands off it) is led to the
    # next area after the area of `index`, as one in that area is: pulled back to the point `index` it would turn
    # round at the border of the two areas and never leave.
    start = jnp.argmax(order >= index)
    anchor = jnp.where(jnp.any(inside), jnp.argmax(inside), start)
    onward = (order > order[anchor]) & (areas != areas[anchor])
    at = jnp.where(jnp.any(onward), jnp.argmax(onward), order.shape[0] - 1)
    return order[at], points[at]


def _walk(
    key: jax.Array, start: jax.Array, neighbors: jax.Array, length: int, previous: jax.Array | int = -1
) -> jax.Array:
    """A seeded walk of `length` areas from `start` that turns back only at a dead end (`previous` is the area
    it came from, -1 for none), and stays where no link leads out."""

    # A GPU gets the walk unrolled: each pass of a device loop is a launch of its own there, and a reset walks three
    # routes for each of its setup draws. A CPU gets a loop: XLA repeats the steps so far in the code of every later
    # one, so an unrolled walk of a hundred steps takes a minute to compile. The draws of `jax.random.categorical`
    # (Gumbel noise and an argmax) are made before the walk, so an unrolled step holds no random generator.
    noise = jax.vmap(lambda k: jax.random.gumbel(k, neighbors.shape[-1:]))(jax.random.split(key, length - 1))

    def one(carry: tuple[jax.Array, jax.Array, jax.Array], g: jax.Array) -> tuple[Any, jax.Array]:
        here, previous, _ = carry
        near = neighbors[here]
        valid = near >= 0
        onward = valid & (near != previous)
        allowed = jnp.where(jnp.any(onward), onward, valid)
        choice = jnp.argmax(g + jnp.where(allowed, 0.0, -jnp.inf))
        # An area with no link out (every one removed for the hull) holds the walk: the route is not whole.
        nxt = jnp.where(jnp.any(valid), near[choice], here)
        return (nxt, here, nxt), nxt

    unrolled = jax.default_backend() != "cpu"
    _, rest = jax.lax.scan(one, (start, jnp.int32(previous), start), noise, unroll=unrolled)
    return jnp.concatenate([start[None], rest])


def _arc(points: jax.Array) -> jax.Array:
    lengths = jnp.linalg.norm(points[1:] - points[:-1], axis=-1)
    return jnp.concatenate([jnp.zeros(1, points.dtype), jnp.cumsum(lengths)])


def _timed_arc(points: jax.Array, centers: jax.Array, links: jax.Array, ends: jax.Array, dt: float) -> jax.Array:
    """`_arc` of the route `points` (the centres of areas of one map) where a ladder link counts the distance
    the bot walks at full speed in the time the climb takes: the ground it walks to and from the ladder, plus the
    time on the ladder at `RUN_SPEED`. That time is the mount, climb and dismount seconds `T` rounded up to whole
    steps, `dt * ceil(T / dt)`: `climb_ladders` starts its clock on the mount step and puts the bot at the far end
    on the step the clock reaches `T`, so the bot spends `ceil(T / dt)` steps on the ladder and walks on the step
    after. Without it a route over a ladder is too short for the episode that is meant to cover it.
    `links` is the map's A x D neighbour table, `ends` its A x D x 2 x 3 ladder ends (NaN off ladders) and
    `dt` the step in seconds."""
    area = jnp.argmin(jnp.linalg.norm(centers[None] - points[:, None], axis=-1), axis=-1)
    here, there = area[:-1], area[1:]
    slots = (links[here] == there[:, None]) & ~jnp.isnan(ends[here, :, 0, 0])
    slot = jnp.argmax(slots, axis=-1)
    bottom, top = ends[here, slot, 0], ends[here, slot, 1]
    on_ladder = dt * ladder_steps(bottom, top, dt)
    ground = jnp.linalg.norm(points[1:, :2] - points[:-1, :2], axis=-1)
    walked = jnp.linalg.norm(points[1:] - points[:-1], axis=-1)
    lengths = jnp.where(jnp.any(slots, axis=-1), ground + RUN_SPEED * on_ladder, walked)
    return jnp.concatenate([jnp.zeros(1, points.dtype), jnp.cumsum(lengths)])


def _route_point(route: jax.Array, arc: jax.Array, distance: jax.Array) -> jax.Array:
    """The point `distance` along the route, or its end."""
    d = jnp.clip(distance, 0.0, arc[-1])
    # Compared with every arc point at once: the default search is a loop on the device, and on a GPU each
    # pass of a loop sends its condition to the host, several times in every step.
    i = jnp.clip(jnp.searchsorted(arc, d, side="right", method="compare_all") - 1, 0, route.shape[0] - 2)
    span = arc[i + 1] - arc[i]
    w = jnp.where(span > 0.0, (d - arc[i]) / jnp.where(span > 0.0, span, 1.0), 0.0)
    result: jax.Array = route[i] + (route[i + 1] - route[i]) * w
    return result


def _reset_one(  # noqa: PLR0917
    key: jax.Array,
    centers: jax.Array,
    neighbors: jax.Array,
    counts: jax.Array,
    ranges: jax.Array,
    turn_rate: jax.Array,
    route_points: int,
    history: int,
    vertical: jax.Array,
    terrain: jax.Array,
    shares: jax.Array,
    edge_table: jax.Array,
    edge_count: jax.Array,
    bucket: jax.Array,
    edges: jax.Array,
    goal_step: jax.Array,
    max_steps: jax.Array,
    candidates: int,
    ends: jax.Array,
    ladder_dt: float,
    kind_draw: jax.Array,
) -> tuple[Any, ...]:
    k_map, k_start, k_route, k_tstart, k_troute, k_knobs, k_yaw, k_next = jax.random.split(key, 8)
    map_id = jax.random.randint(k_map, (), 0, centers.shape[0])
    start = jax.random.randint(k_start, (), 0, counts[map_id])
    # Stratify by terrain: a share of the episodes starts on an edge of a drawn kind, picked among all such edges
    # of all maps. The kind flat (or one no map has) leaves the map and start as drawn above.
    # `kind_draw` is the episode's own uniform draw (`_kind_draws`), so the kind survives a redraw of the setup.
    _, k_edge = jax.random.split(jax.random.fold_in(key, 1))
    kind = kind_draw < jnp.cumsum(shares)
    wanted = jnp.argmax(kind)
    available = edge_count[wanted]
    forced = jnp.any(kind) & (available > 0)
    pick = jax.random.randint(k_edge, (), 0, jnp.maximum(available, 1))
    flat_edge = edge_table[wanted, pick]
    f_map, f_start, f_slot = jnp.unravel_index(flat_edge, terrain.shape)
    map_id = jnp.where(forced, f_map, map_id)
    start = jnp.where(forced, f_start, start).astype(jnp.int32)
    count = counts[map_id]
    on_map = jnp.arange(centers.shape[1]) < count
    gap = jnp.abs(centers[map_id][:, 2] - centers[map_id][start, 2])
    # The bucket was drawn first (-1: none). A map with no area in it keeps every area.
    away = jnp.linalg.norm(centers[map_id] - centers[map_id][start], axis=-1)
    low, high = edges[jnp.maximum(bucket, 0), 0], edges[jnp.maximum(bucket, 0), 1]
    # Areas too near the bot's start never hold the target, in any branch. When none is far enough, the
    # setup keeps the near areas and is drawn again (`reset_counted` judges the separation).
    apart = away >= MIN_START_SEPARATION
    spread = jnp.where(jnp.any(on_map & apart), on_map & apart, on_map)
    in_range = spread & (away >= low) & (away < high)
    held = (bucket >= 0) & jnp.any(in_range)
    fallback = (bucket >= 0) & ~held
    pool = jnp.where(held, in_range, spread)
    gap_ok = pool & (gap >= VERTICAL_GAP)
    allowed = jnp.where(vertical & jnp.any(gap_ok), gap_ok, pool)
    k_distance = jax.random.fold_in(k_tstart, 1)
    target_start = jax.random.categorical(k_tstart, jnp.where(allowed, 0.0, -jnp.inf))
    plain = _walk(k_route, start, neighbors[map_id], route_points)
    first = neighbors[map_id][start, f_slot]
    onward = _walk(k_route, first, neighbors[map_id], route_points - 1, start)

    def route_of(k: jax.Array) -> jax.Array:
        walk = _walk(k, start, neighbors[map_id], route_points)
        onward_walk = _walk(k, first, neighbors[map_id], route_points - 1, start)
        return centers[map_id][jnp.where(forced, jnp.concatenate([start[None], onward_walk]), walk)]

    route = centers[map_id][jnp.where(forced, jnp.concatenate([start[None], onward]), plain)]
    steps = max_steps

    def arc_of(points: jax.Array) -> jax.Array:
        if ladder_dt > 0.0:
            return _timed_arc(points, centers[map_id], neighbors[map_id], ends[map_id], ladder_dt)
        return _arc(points)

    goal_fell = jnp.bool_(False)
    if candidates > 1:
        route, steps, goal_fell = _goal_by_range(
            route, route_of, k_route, k_distance, bucket, edges, goal_step, max_steps, candidates, arc_of
        )
        fallback = goal_fell
    target_route = centers[map_id][_walk(k_troute, target_start, neighbors[map_id], route_points)]
    knobs = ranges[:, 0] + jax.random.uniform(k_knobs, (len(KNOBS),)) * (ranges[:, 1] - ranges[:, 0])
    learner = motor_state(route[0], jax.random.uniform(k_yaw, (), minval=-180.0, maxval=180.0))
    learner = learner._replace(
        reaction_time=knobs[0], aim_spread=knobs[1], tracking_lag=knobs[2], turn_rate=turn_rate.astype(jnp.float32)
    )
    target = motor_state(target_route[0])
    motors = jax.tree.map(lambda a, b: jnp.stack([a, b]), learner, target)
    # The history always holds a view change, so intents with one and intents without one step alike.
    idle = jax.tree.map(lambda a: a[0], idle_intents(1)._replace(view_change=jnp.zeros((1, 2), jnp.float32)))
    past = jax.tree.map(lambda a: jnp.stack([a] * history), idle)
    return (
        k_next,
        map_id,
        motors,
        route,
        arc_of(route),
        target_route,
        knobs[3],
        past,
        centers[map_id],
        count,
        fallback,
        steps,
    )


def _goal_by_range(  # noqa: PLR0917
    first_route: jax.Array,
    route_of: Callable[[jax.Array], jax.Array],
    k_route: jax.Array,
    k_distance: jax.Array,
    bucket: jax.Array,
    edges: jax.Array,
    goal_step: jax.Array,
    max_steps: jax.Array,
    candidates: int,
    arc_of: Callable[[jax.Array], jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The route, the episode's step count and whether the bucket was missed, for an episode whose goal is drawn
    by range. A straight distance is drawn inside the bucket; the first candidate route that reaches it within
    the episode's longest goal is used, and the episode lasts `GOAL_ROUTE_SHARE` of the time its route to that
    point takes at full speed. No candidate: the first route and the longest episode."""
    low, high = edges[jnp.maximum(bucket, 0), 0], edges[jnp.maximum(bucket, 0), 1]
    longest = goal_step * max_steps
    low = jnp.maximum(low, 2.0 * REACH_RADIUS)
    wanted = low + jax.random.uniform(k_distance, ()) * jnp.maximum(jnp.minimum(high, longest) - low, 0.0)
    keys = jnp.concatenate([k_route[None], jax.random.split(k_route, candidates)[1:]])
    routes = jnp.concatenate([first_route[None], jax.vmap(route_of)(keys[1:])])

    def reach(route: jax.Array) -> tuple[jax.Array, jax.Array]:
        arc = arc_of(route)
        straight = jnp.linalg.norm(route - route[0], axis=-1)
        index = jnp.argmax(straight >= wanted)
        return arc[index], (straight[index] >= wanted) & (arc[index] <= longest)

    lengths, found = jax.vmap(reach)(routes)
    pick = jnp.argmax(found)
    hit = jnp.any(found) & (bucket >= 0) & (wanted < longest)
    chosen = jnp.where(hit, pick, 0)
    steps = jnp.where(hit, jnp.ceil(lengths[chosen] / goal_step), max_steps)
    steps = jnp.clip(steps, 1, max_steps).astype(jnp.int32)
    return routes[chosen], steps, (bucket >= 0) & ~hit


def placed(state: Level0State) -> Level0State:
    """`state` with the bots' positions set anew (a scenario's start): the agent's memory of the target starts
    again, and holds the target only if it is in sight at its new place."""
    target = state.motors.position[:, TARGET]
    empty = state._replace(
        seen_times=jnp.full_like(state.seen_times, jnp.nan),
        seen_points=jnp.repeat(target[:, None], state.seen_points.shape[1], axis=1),
    )
    result: Level0State = jax.vmap(_remember, in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(empty)
    return result


def is_crouched(motor: MotorState) -> jax.Array:
    """Whether a bot's stance is low: its eye is below halfway between the standing and the crouched eye (so a
    crouch takes its time and a slide counts), and never without an eye state (the crouch switch off)."""
    if motor.eye is None:
        return jnp.bool_(False)
    return low_stance(motor)


def is_prone(motor: MotorState) -> jax.Array:
    """Whether the stance a bot last asked for is prone; never for a motor without prone."""
    if motor.stance is None:
        return jnp.bool_(False)
    prone: jax.Array = motor.stance == STANCES.index("prone")
    return prone


def eye_height(motor: MotorState) -> jax.Array:
    """The height of a bot's eye above its origin: its stance's, or the standing one without an eye state."""
    return jnp.float32(EYE_HEIGHT) if motor.eye is None else motor.eye


def sight_clear(grid: tuple[Any, ...], from_eye: jax.Array, to_eye: jax.Array) -> jax.Array:
    """Whether the line between two eyes stays in open space of the sight field `grid`: a bot that crouches
    behind low cover is hidden from an eye that sees over it standing."""
    return sightrule.eye_line_clear(grid, from_eye, to_eye)


# The peek's line is snapped to this many directions in half a turn. A primitive restarts when its point changes,
# so the point may not move with the bot or when the target is first seen.
LINE_DIRECTIONS: Final = 8
# How far past the opening the point that gives a peek its direction is, units.
LINE_RANGE: Final = 400.0


def peek_line_point(obs: Observation) -> jax.Array:
    """The point that gives a peek its direction, for a batch of observations: on the line from the opening (the
    waypoint) to where the target was last in sight, snapped to `LINE_DIRECTIONS` directions. Before the target
    has been seen, the line across the way to the opening (the cover lies to one side of it), which moves a peek
    toward the opening."""
    to_open = (obs.waypoint - obs.position)[:, :2]
    seen_line = (obs.target_seen - obs.waypoint)[:, :2]
    across = jnp.stack([-to_open[:, 1], to_open[:, 0]], axis=-1)
    line = jnp.where(obs.target_never_seen[:, None], across, seen_line)
    step = jnp.pi / LINE_DIRECTIONS
    index = jnp.round(jnp.arctan2(line[:, 1], line[:, 0]) / step).astype(jnp.int32) % LINE_DIRECTIONS
    angle = index * step
    direction = jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)
    point: jax.Array = obs.waypoint.at[:, :2].add(LINE_RANGE * direction)
    return point


def _past_boards(state: Level0State, start: Any, end: Any, needed: Any = True) -> jax.Array:
    """Whether a line is open because a board on it broke (`breakage.past_boards`)."""
    field = (state.sight_solid, state.sight_origin)
    past: jax.Array = breakage.past_boards(
        state.breaking, state.map_id, state.breaking_taken, start, end, field, needed
    )
    return past


def _in_sight(state: Level0State, obscurants: sightrule.Obscurants | None = None, tick: Any = 0) -> jax.Array:
    """Whether the learner's eye sees the target now. A leaning learner looks from where its shots start, and a
    crouched one from its lower eye. Level 0's world has no smoke, fires, fog or flash, so it passes no
    `obscurants`; given some, they filter the pair at `tick` as they do in the match simulator. Darkness hides the
    target by the light of its area, with a look that holds, as there."""
    mine = jax.tree.map(lambda a: a[LEARNER], state.motors)
    learner, _ = leaned_points(mine)
    target = state.motors.position[TARGET]
    by_area = seen_from(state, area_of(state, learner), target)
    if state.dark is not None:
        # The chance of the lit strength (`miss_dark`) is not above 1 for any habit (`_low_light_fields`).
        miss = state.miss_dark * state.dark[state.map_id][area_of(state, target)]
        viewers = sightrule.Viewers(key=state.look_key, miss=jnp.broadcast_to(miss, (2, 2)))
        obscurants, tick = (obscurants or sightrule.Obscurants())._replace(viewers=viewers), state.step
    up = jnp.array([0.0, 0.0, 1.0])
    eyes = learner + up * eye_height(mine), target + up * EYE_HEIGHT
    seen = sightrule.sees(
        by_area,
        (state.sight_solid, state.sight_origin, state.map_id),
        *eyes,
        state.has_hull,
        obscurants,
        feet=jnp.stack([mine.position, target]),
        tick=tick,
        opened=_past_boards(state, *eyes),
    )
    result: jax.Array = state.has_target & seen
    return result


def _remember(state: Level0State, seen: jax.Array | None = None, ring: bool | None = False) -> Level0State:
    """`state` with the target's position added to the agent's memory when it is in sight (`seen`, else
    `_in_sight`), and unchanged when it is not: the agent knows only what it sees. `ring`: False casts this
    decision's share of the ring, True the whole ring (a reset), None none (the caller casts it later)."""
    if seen is None:
        seen = _in_sight(state)
    times, points = level0io.see(state.seen_times, state.seen_points, seen, state.time, state.motors.position[TARGET])
    state = state._replace(seen_times=times, seen_points=points)
    if state.armour_read is not None:
        state = state._replace(armour_read=_armour_read(state, seen))
    return state if ring is None else _sweep(state, ring)


def _armour_read(state: Level0State, seen: jax.Array) -> jax.Array:
    """The armour class the learner reads off the target after this step. The glance is drawn once, when the target
    comes into sight after being out of it, at that range; it is kept while the target stays in sight, and the
    learner reads nothing (`level0loadout.NOT_SEEN`) while it is out of sight."""
    distance = jnp.linalg.norm(state.motors.position[TARGET] - state.motors.position[LEARNER])
    key = jax.random.fold_in(jax.random.fold_in(state.key, 11), state.step)
    most = jnp.minimum(state.misread_most * state.habits["misread"], 1.0)
    fresh = level0loadout.glance(key, state.loadout_armour, distance, seen, most)
    kept = jnp.where(state.armour_read != level0loadout.NOT_SEEN, state.armour_read, fresh)
    return jnp.where(seen, kept, level0loadout.NOT_SEEN).astype(jnp.int32)


def _sweep(state: Level0State, whole_ring: bool = False) -> Level0State:
    """`state` with this decision's share of the ring's rays cast anew from the bot's place (all of them with
    `whole_ring`, as at a reset); the other rays keep their values."""
    count = state.ray_dist.shape[-1]
    if count == 0:
        return state
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    slots = jnp.arange(count) if whole_ring else rays.due(state.ray_stride, state.ray_refresh, state.step)
    dist, floor, low = rays.recast(
        (state.ray_dist, state.ray_floor, state.ray_low),
        grid,
        learner.position,
        slots,
        reach=state.ray_reach,
        heights=state.ray_heights,
    )
    # A map with no hull field reads open space.
    return state._replace(
        ray_dist=jnp.where(state.has_hull, dist, 1.0),
        ray_floor=jnp.where(state.has_hull, floor, 0.0),
        ray_low=jnp.where(state.has_hull, low, 0.0),
    )


def _known_agents(state: Level0State) -> tuple[jax.Array, jax.Array]:
    """The positions the learner's own aim may use, and which agents it knows of: the target is where it was
    last in sight, and unknown until it has been."""
    never = ~jnp.isfinite(state.seen_times[0])
    agents = state.motors.position.at[TARGET].set(state.seen_points[0])
    present = jnp.ones(2, jnp.bool_).at[TARGET].set(~never)
    return agents, present


# Heights, as shares of the standing hull, of the points of the target's body that the exposure reads.
EXPOSURE_HEIGHTS: Final = (0.1, 0.3, 0.5, 0.7, 0.9)


def _exposure(state: Level0State) -> jax.Array:
    """The share of the target's body points the learner's eye sees now: those whose line stays in open space of the
    map's sight field. On a map without one the area table decides, so the share is 0 or 1. A leaning learner looks
    from where its shots start."""
    mine = jax.tree.map(lambda a: a[LEARNER], state.motors)
    learner, _ = leaned_points(mine)
    target = state.motors.position[TARGET]
    by_area = seen_from(state, area_of(state, learner), target)
    eye = jnp.array([0.0, 0.0, 1.0]) * eye_height(mine)
    heights = jnp.asarray(EXPOSURE_HEIGHTS, jnp.float32) * hullfield.STANCE_HEIGHTS[0]
    grid = (state.sight_solid, state.sight_origin, state.map_id)
    # The body points stand on one vertical, so their lines cross the same cells: one read serves them all.
    points = target + jnp.array([0.0, 0.0, 1.0]) * heights[:, None]
    clear = sightfield.lines_clear(grid, learner + eye, points)
    clear = clear | jax.vmap(lambda point: _past_boards(state, learner + eye, point))(points)
    share = jnp.where(state.has_hull, clear.mean(), by_area)
    result: jax.Array = jnp.where(state.has_target, share, 0.0).astype(jnp.float32)
    return result


class OwnState(NamedTuple):
    """The learner's own state; the fields mean what `Observation`'s do. `velocity` is its velocity over the last
    step, `tracking_lag` its own lag, and `gun` its gun's fields (empty with no gun)."""

    position: Any
    yaw: Any
    pitch: Any
    knobs: Any
    skill: Any
    view_rate: Any
    velocity: Any
    tracking_lag: Any
    last_choices: Any
    gun: dict[str, Any]
    weapon_wait: Any = None
    weapon: Any = None  # the stat vector of its own weapon (None without `episode_loadout`)
    crouched: Any = None  # its stance is low (None without `orders`)
    prone: Any = None  # it lies down (None without `orders`)
    armour_class: Any = None  # its own armour class (an index; None without `own_armour`)
    weight: Any = None  # its carried weight over the maximum (None without `Level0Config.own_weight`)
    server: Any = None  # the server's values it plays under (`level0io.server_input`)


class Perception(NamedTuple):
    """What the learner senses now: the ring of rays and the share of the target in sight (`exposure`)."""

    ray_dist: Any
    ray_floor: Any
    ray_low: Any
    exposure: Any
    armour: Any = None  # the armour vector of the class read off the target now (None without `episode_loadout`)


class Memory(NamedTuple):
    """The target's places in sight, newest first (`Level0State.seen_times`, `seen_points`)."""

    seen_times: Any
    seen_points: Any


class MapKnowledge(NamedTuple):
    """What the learner knows before the episode, and the clock: its route and whether there is a target."""

    time: Any
    dt: Any
    waypoint: Any
    route_point: Any
    has_target: Any
    urgency: Any = None  # the command's weight of time against risk (None without `Level0Config.urgency`)
    order: Any = None  # the episode's order (None without `Level0Config.orders`)
    conflict_flag: Any = None  # the flag of the rows applied to `order` (None without `orders`)
    conflict_rows: Any = None  # the row one-hot of the rows applied to `order` (None without `orders`)
    next_link: Any = None  # 4: the route's next link is a ladder, its horizontal direction and up (+1) or down (-1)
    lookahead: Any = None  # the route point after the order's move point (None without `orders`)


class Knowledge(NamedTuple):
    """Everything the learner knows or remembers. `observe` builds the policy's fields from this alone."""

    own: OwnState
    perception: Perception
    memory: Memory
    map: MapKnowledge


class HostView(NamedTuple):
    """The observation fields only the host reads (replays, scores); no policy input comes from them."""

    target_position: Any
    target_visible: Any


def with_order(state: Level0State, order: level0order.Order) -> Level0State:
    """`state` with `order` in force in every episode from the next step on, as if it had always been given."""
    return state._replace(order=order, order_before=None if state.order_late is None else order)


def order_in_force(state: Level0State) -> Any:
    """The order that has reached one episode's bot: `state.order`, or the one before it while the new one is on its
    way (`order_late`). The rewards grade `state.order`, the order as given."""
    if state.order_late is None:
        return state.order
    return jax.tree.map(lambda old, new: jnp.where(state.order_late, old, new), state.order_before, state.order)


def resolved_order(state: Level0State) -> tuple[Any, Any, Any]:
    """One episode's order after the conflict rows (`level0order.resolve`), its flag and its row one-hot: what the
    net is shown and the motor plays. `state.order` stays the order as drawn. The bot's gun and motor give the state
    the rows read; no throw is under way, as the environment has no throws. The sampler already resolved the order
    once for a bot with nothing under way, so the rows that fire at the start of an episode show `KEPT` here: the
    flag and rows report what the state of this step changes. The order's reload is the drawn one or the practice
    reload of this step (`practice_reload`), which holds the fire."""
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    if state.gun is None:
        reloading = by_round = jnp.bool_(False)
    else:
        # The episode's own table: with `weapon_draw` the shared one holds the first pool weapon's rows.
        reloading = level0guns.observe(_gun_table(state), state.gun)[1]
        by_round = _gun_table(state).by_round[state.gun["kit"][0]]
    ready = jnp.bool_(True) if learner.weapon_ready_at is None else learner.weapon_ready_at <= state.time
    context = level0order.order_context(
        now=jnp.asarray(state.time, jnp.float32),
        position=learner.position,
        round_by_round=by_round,
        weapon_ready=ready,
        sprint_time=learner.sprint_time,
        reloading=reloading,
        throw_point=learner.position,
        draw_ready_at=jnp.float32(-1.0),
        throwing=jnp.bool_(False),
        throw_kind=jnp.int32(-1),
        throw_area=jnp.int32(-1),
        carried_throw_point=learner.position,
        allow_reload_sprint=level0order.RELOAD_IN_SPRINT
        if state.allow_reload_sprint is None
        else state.allow_reload_sprint,
        sprint_released=False,  # it only refuses throws
        ladder_ahead=None if state.climb_link is None else _next_link(state)[0] > 0,
    )
    # A practice reload comes without fire, as level 1 orders it: fire would interrupt a round-by-round reload.
    practice = practice_reload(state)
    order = order_in_force(state)
    order = order._replace(reload=order.reload | practice, fire=order.fire & ~practice)
    if state.guns_ammo is not None and order.bipod is not None:
        # Level 1 asks for no bipod with a gun in hand that has none (`level1heads.head_masks`).
        order = order._replace(bipod=order.bipod & _recoil_table_of(state).has_bipod.astype(jnp.bool_))
    if state.picked is not None:
        # What level 0 reports of the pickup, as the hook under level 1 keeps it (`level0hook.pickup_progress`).
        over = jnp.where(
            state.time > state.pickup_search + SLACK, level0order.PICKUP_NOT_FOUND, level0order.PICKUP_UNDER_WAY
        )
        status = jnp.where(state.picked, level0order.PICKUP_DONE, over)
        status = jnp.where(order.has_pickup, status, level0order.PICKUP_NONE).astype(jnp.int32)
        # A pickup that is over asks for nothing more, as in the fight (`level0hook.under_order_rules`).
        asks = status == level0order.PICKUP_UNDER_WAY
        order = order._replace(pickup_status=status, has_pickup=order.has_pickup & asks)
    return level0order.resolve(order, context)


def practice_reload(state: Level0State) -> Any:
    """Whether one episode's order asks for a reload now: the gun is not unlimited, a spare can load it, and it is
    dry, or the episode asks for tactical reloads (`tactical_reload_below`), the target is out of sight and the clip
    holds fewer than that share of the magazine. Level 1 decides when to reload; level 0's practice orders stand in for
    it, so level 0 learns to carry a reload order out (`TACTICAL_RELOAD_SHARE`). Always False without `orders` or a
    gun."""
    if state.gun is None or state.tactical_reload_below is None:
        return jnp.bool_(False)
    gun, table = state.gun, _gun_table(state)
    clip = gun["clip"][0]
    spare = level0guns.observe(table, gun)[2] > 0
    if "out" in gun:
        # A launcher put away reloads nothing: the gun's step drops the reload (`level0guns.tick`).
        spare = spare & gun["out"][0]
    learner, target = state.motors.position[LEARNER], state.motors.position[TARGET]
    sees = state.has_target & state.visible[state.map_id, area_of(state, learner), area_of(state, target)]
    low = clip.astype(jnp.float32) < state.tactical_reload_below * table.magazine[gun["kit"][0]]
    return ~state.gun_unlimited & spare & ((clip == 0) | (low & ~sees))


def knowledge(state: Level0State, exposed: bool = True) -> Knowledge:
    """What the learner of `state` knows now: the one place that reads the world for its observation. With
    `exposed` false the exposure is left 0, for a caller that fills it in for the whole batch at once."""
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    order, flag, rows = (None, None, None) if state.order is None else resolved_order(state)
    # A hit, a landing and the aim punch of its own rounds throw the view the bot sees off, not the line of its bullets.
    yaw, pitch = learner.yaw, learner.pitch
    if state.view_punch is not None or state.recoil is not None:
        punch = jnp.zeros(2, jnp.float32) if state.view_punch is None else state.view_punch
        lift = 0.0 if state.recoil is None else level0recoil.screen_punch(state.recoil)
        yaw, pitch = clamp_view(yaw + punch[0], pitch + punch[1] + lift)
    return Knowledge(
        own=OwnState(
            position=learner.position,
            yaw=yaw,
            pitch=pitch,
            knobs=jnp.stack([learner.reaction_time, learner.aim_spread, learner.tracking_lag, state.decision_noise]),
            skill=level0io.skill_input(learner, state.habits),
            server=level0io.server_input(settings.GAME_VALUES if state.play_values is None else state.play_values, ()),
            view_rate=state.view_rate,
            velocity=state.velocity,
            tracking_lag=learner.tracking_lag,
            last_choices=jnp.stack(
                [
                    state.history.fire[0],
                    state.history.primitive[0] == PEEK,
                    state.history.primitive[0] == PIE_CORNER,
                    state.history.primitive_side[0] > 0,
                ]
            ).astype(jnp.float32),
            gun=_gun_observation(state),
            weapon_wait=None
            if learner.weapon_ready_at is None
            else jnp.maximum(learner.weapon_ready_at - state.time, 0.0).astype(jnp.float32),
            weapon=state.loadout_weapon,
            crouched=None if state.order is None else is_crouched(learner),
            prone=None if state.order is None else is_prone(learner),
            armour_class=None
            if state.own_armour_class is None
            else jax.nn.one_hot(state.own_armour_class, len(level0loadout.ARMOUR_CLASSES), dtype=jnp.float32),
            weight=state.weight_input,
        ),
        perception=Perception(
            ray_dist=rays.turned(state.ray_dist, learner.yaw),
            ray_floor=rays.turned(state.ray_floor, learner.yaw),
            ray_low=rays.turned(state.ray_low, learner.yaw),
            exposure=_exposure(state) if exposed else jnp.zeros((), jnp.float32),
            armour=None if state.armour_read is None else level0loadout.armour_seen(state.armour_read),
        ),
        memory=Memory(seen_times=state.seen_times, seen_points=state.seen_points),
        map=MapKnowledge(
            time=state.time,
            dt=state.dt,
            waypoint=state.route[state.progress],
            route_point=_route_point(state.route, state.route_arc, ordered_pace(state) * state.time),
            has_target=state.has_target,
            urgency=state.urgency,
            order=order,
            conflict_flag=flag,
            conflict_rows=rows,
            next_link=None if state.climb_link is None else _next_link(state),
            lookahead=None if state.order is None else _lookahead(state),
        ),
    )


def route_lookahead(
    centers: jax.Array, count: jax.Array, route: jax.Array, index: jax.Array, move_point: jax.Array
) -> tuple[Any, Any]:
    """The route point after a move point on `route` (one episode), and whether there is one: the point in the next
    area after the move point's own (`route_ahead` from the move point, searched from the route place `index`). There
    is none when the route has no area after the move point's."""
    point = route_ahead(centers, count, route, index, move_point)
    return point, _area_of(centers, count, point) != _area_of(centers, count, move_point)


def _lookahead(state: Level0State) -> jax.Array:
    """The `Observation.lookahead` of the learner: the route point after its order's move point when the episode
    issues its order along the route (`route_order`, `route_lookahead`), else none."""
    position = state.motors.position[LEARNER]
    if state.route_order is None or state.route_at is None:
        return level0io.lookahead_input(position, position, jnp.bool_(False))
    centers, count, move_point = episode_centers(state), state.area_count, order_in_force(state).move_point
    at, point = _route_ahead_at(centers, count, state.route, state.route_at, move_point)
    has_next = _area_of(centers, count, point) != _area_of(centers, count, move_point)
    # The order ends at the end of the goal's route segment (`_short_of_goal`), or at the goal itself in the goal's
    # area (`_route_ordered`): no point lies past either.
    point, last = _short_of_goal(state, at, point)
    ended = jnp.all(move_point == state.route[_goal_end(state)]) | jnp.all(move_point == state.goal)
    has_next = (has_next | last) & ~ended
    return level0io.lookahead_input(position, point, has_next & state.route_order)


def _next_link(state: Level0State) -> jax.Array:
    """The `Observation.next_link` of the learner: whether the route's next link, from the bot's area to the area of
    the next waypoint, is a ladder, and the way it runs. With `orders` it is level 0's own next-link input
    (`level0io.next_link_input`), the one the level-1 hook builds from the order's route."""
    centers, count = episode_centers(state), state.area_count
    here = _area_of(centers, count, state.motors.position[LEARNER])
    there = _area_of(
        centers, count, route_ahead(centers, count, state.route, state.route_at, state.motors.position[LEARNER])
    )
    ends = state.ladder_ends[state.map_id][here]
    slots = (state.links[state.map_id][here] == there) & ~jnp.isnan(ends[:, 0, 0])
    ladder = jnp.any(slots) & (here != there)
    if state.order is not None:
        link_ends = jnp.where(ladder, ends[jnp.argmax(slots)], jnp.nan)
        return level0io.next_link_input(
            state.motors.position[LEARNER], centers[here], centers[there], link_ends, here != there
        )
    run = (centers[there] - centers[here])[:2]
    unit = run / jnp.maximum(jnp.linalg.norm(run), 1e-6)
    up = jnp.sign(centers[there][2] - centers[here][2])
    return jnp.where(ladder, jnp.concatenate([jnp.ones(1), unit, up[None]]), jnp.zeros(4)).astype(jnp.float32)


def host_view(state: Level0State) -> HostView:
    """The host-only fields of `state`'s observation."""
    learner_area = area_of(state, state.motors.position[LEARNER])
    target = state.motors.position[TARGET]
    target_area = area_of(state, target)
    return HostView(
        target_position=target,
        target_visible=state.has_target & state.visible[state.map_id, learner_area, target_area],
    )


def observe(known: Knowledge, host: HostView) -> Observation:
    """The observation of `known`, with the host's fields from `host`. The policy's fields read only `known`."""
    own, memory, seen, ground = known.own, known.memory, known.perception, known.map
    when = ground.time - own.tracking_lag
    never = ~jnp.isfinite(memory.seen_times[0])
    target_seen = jnp.where(never, own.position, lagged_point(memory.seen_times, memory.seen_points, when))
    before = jnp.where(never, own.position, lagged_point(memory.seen_times, memory.seen_points, when - ground.dt))
    return Observation(
        time=ground.time,
        position=own.position,
        yaw=own.yaw,
        pitch=own.pitch,
        knobs=own.knobs,
        skill=own.skill,
        server=own.server,
        waypoint=ground.waypoint,
        route_point=ground.route_point,
        target_position=host.target_position,
        target_visible=host.target_visible,
        target_seen=target_seen,
        target_velocity=jnp.where(ground.has_target, (target_seen - before) / ground.dt - own.velocity, 0.0),
        target_age=jnp.where(never, 0.0, ground.time - memory.seen_times[0]).astype(jnp.float32),
        target_never_seen=never,
        view_rate=own.view_rate,
        speed=jnp.linalg.norm(own.velocity[:2]),
        # A fall of more than a stair step in one step is the air: a descent of stairs stays within it.
        on_ground=own.velocity[2] * ground.dt > -hullfield.STEP_HEIGHT,
        exposure=seen.exposure,
        last_choices=own.last_choices,
        ray_dist=seen.ray_dist,
        ray_floor=seen.ray_floor,
        ray_low=seen.ray_low,
        own_weapon=own.weapon,
        armour_seen=seen.armour,
        own_armour=own.armour_class,
        own_weight=None if own.weight is None else jnp.asarray(own.weight, jnp.float32)[None],
        **own.gun,
        weapon_wait=own.weapon_wait,
        urgency=ground.urgency,
        order=ground.order,
        conflict_flag=ground.conflict_flag,
        conflict_rows=ground.conflict_rows,
        next_link=ground.next_link,
        lookahead=ground.lookahead,
        velocity=None if ground.order is None else own.velocity,
        crouched=own.crouched,
        prone=own.prone,
    )


def _observe(state: Level0State, exposed: bool = True) -> Observation:
    """What the agent sees: its knowledge, and the host's fields (`host_view`)."""
    seen = observe(knowledge(state, exposed), host_view(state))
    if state.fall_lost is None:
        return seen
    # The reset's observation holds the health too, so the first action reads the same inputs as every other.
    return seen._replace(health=_health(state.fall_lost))


def _gun_observation(state: Level0State) -> dict[str, Any]:
    if state.gun is None:
        if state.launcher_zero is None:
            return {}
        return {"launcher_out": state.launcher_zero, "launcher_switching": state.launcher_zero}
    estimate, reloading, magazines = level0guns.observe(_gun_table(state), state.gun)
    launcher = {}
    if "out" in state.gun:
        out, switching = level0guns.observe_launcher(state.gun)
        launcher = {"launcher_out": out, "launcher_switching": switching}
    return {
        **launcher,
        "ammo_estimate": estimate,
        "reloading": reloading,
        "magazines": magazines,
        "shot_wait": level0guns.shot_wait(state.gun),
        "fire_mode": level0guns.observe_mode(state.gun),
        "recoil_settled": level0recoil.settled(_recoil_table_of(state), state.recoil),
        "bipod_down": None if state.motors.bipod_stance is None else state.motors.bipod_stance[LEARNER] >= 0,
        "sights": None if state.motors.sights is None else state.motors.sights[LEARNER],
        "gun_off": None if state.motors.gun is None else state.motors.gun.off[LEARNER],
        "breath": None
        if state.motors.gun is None
        else gunaim.breath_seen(jax.tree.map(lambda a: a[LEARNER], state.motors.gun)),
    }


def _gun_table(state: Level0State) -> Any:
    """The gun table one episode plays: its drawn table with `weapon_draw`, else the shared one."""
    return state.gun_table if state.drawn_gun_table is None else state.drawn_gun_table


def _with_swing(state: Level0State, applied: IntentArrays) -> IntentArrays:
    """The intent that the motor plays: a swing under way meets its target, also when the bot let go of the trigger."""
    if state.gun is None or _melee_of(state) is None:
        return applied
    return applied._replace(fire=applied.fire | jaxguns.swing_lands(state.gun)[0])


def _melee_of(state: Level0State) -> Any:
    """The reach and damage of the learner's melee weapon (2); None when its gun table holds only firearms. A swing
    from behind the target has the bonus of the weapon in its damage."""
    if state.gun is None or _gun_table(state).melee is None:
        return None
    reach, damage, bonus = _gun_table(state).melee[state.gun["kit"][0]]
    at, yaw = state.motors.position, state.motors.yaw
    behind = is_behind(at[LEARNER], yaw[LEARNER], at[TARGET], yaw[TARGET])
    return jnp.stack([reach, damage + jnp.where(behind, bonus, 0.0)])


def _recoil_table_of(state: Level0State) -> Any:
    """The recoil table one episode plays: its drawn table with `weapon_draw`, else the shared one."""
    if state.drawn_recoil_table is None:
        return state.recoil_table
    if state.guns_ammo is None:
        return state.drawn_recoil_table
    # One row for each gun the bot carries.
    return jax.tree.map(lambda rows: rows[state.gun["kit"][0]], state.drawn_recoil_table)


def ordered_switch(state: Level0State) -> Any:
    """Whether one episode's order asks for the other gun in this step (`Level0Config.switch_share`); None for a batch
    in which no bot carries a second gun."""
    if state.switch_times is None:
        return None
    return jnp.any(jnp.abs(state.switch_times - state.time) < state.dt / 2)


def _weapon_draws(
    config: Level0Config,
    key: jax.Array,
    exam_row: jax.Array | None = None,
    draw_shares: jax.Array | None = None,
    exam_group: jax.Array | None = None,
) -> tuple[tuple[Any, Any], tuple[Any, Any]] | None:
    """Each episode's learner and target (weapon index, factors) with `weapon_draw`, else None. `draw_shares`
    (`level0draw.GROUPS` order) replaces the pool's group shares for the learner's draw."""
    if not config.draws_weapon:
        return None
    stream = jax.random.fold_in(key, WEAPON_STREAM)
    if config.exam_class is not None:
        # The class is an argument of the compiled reset: its group takes the whole share, so the draw is the
        # pool's draw with every other weapon at zero chance.
        group = level0draw.GROUPS.index(config.exam_class) if exam_group is None else exam_group.astype(jnp.int32)
        draw_shares = jax.nn.one_hot(group, len(level0draw.GROUPS), dtype=jnp.float32)
    own, target = level0weapons.draws(stream, config.batch, draw_shares)
    if config.exam_weapon is not None:
        # The compiled reset passes the weapon as an argument; a direct call names it in the config.
        row = level0weapons.catalogue_index(config.exam_weapon) if exam_row is None else exam_row[0].astype(jnp.int32)
        index = jnp.full_like(own[0], row)
        own = (index, own[1])
    return own, target


def weapon_tables(config: Level0Config) -> dict[str, Any]:
    """What a reset reads of the one weapon all its episodes play: its gun table, a fresh gun, its recoil table and
    its hit model. Empty where the episodes draw their weapons. A compiled reset takes them as an argument, not as
    constants, so the resets of two weapons with tables of the same sizes are the same program text, and the disk cache
    compiles it once."""
    held: dict[str, Any] = {}
    if config.guns != "off" and not config.draws_weapon and not config.mixes_launcher:
        played = level0guns.learner_gun(config.weapon, config.gun, config.launcher)
        tables, gun = level0guns.initial(played, config.batch)
        if config.launcher is not None:
            gun = level0guns.with_launcher(gun, config.launcher, level0guns.learner_gun(config.weapon, config.gun))
        held.update(gun=gun, gun_table=tables, recoil_table=_recoil_table(config, played))
    if config.target_health and not (config.draws_weapon or config.plays_melee or config.episode_loadout):
        model = hit_model(config.weapon, aim_group=config.aim_group, armour=config.target_armour)
        held["hit_model"] = _with_pellets(model, [config.weapon])._replace(pierce=_pierce_rows([config.weapon]))
    return held


def _gun_fields(
    config: Level0Config,
    key: jax.Array,
    drawn: Any = None,
    *,
    weapon: dict[str, Any] | None = None,
    second: tuple[Any, Any] | None = None,
    launcher_key: jax.Array | None = None,
) -> dict[str, Any]:
    """The gun's fields of a new batch: none with `guns` off. With `drawn` (the learner's and the target's
    weapon draws), each episode gets its own drawn, perturbed gun and recoil tables, with a row for
    the `second` gun of `_second_draw` too. `weapon` and `launcher_key` as in `_draw`."""
    if config.guns == "off":
        # A bot with the launcher inputs reads zeros where the stage has no gun.
        return {"launcher_zero": jnp.zeros(config.batch, jnp.bool_)} if config.launcher_mix else {}
    if drawn is not None and config.mixes_launcher:
        return _drawn_mixed_gun_fields(config, key, drawn, second, launcher_key)
    if drawn is not None:
        return _drawn_gun_fields(config, key, drawn, second)
    if config.mixes_launcher:
        return _mixed_gun_fields(config, key, launcher_key)
    held = weapon_tables(config) if weapon is None else weapon
    tables, gun = held["gun_table"], held["gun"]
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, key)
    return {
        "gun": gun,
        "gun_table": tables,
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": held["recoil_table"],
    }


def _mixed_gun_fields(config: Level0Config, key: jax.Array, launcher_key: jax.Array | None = None) -> dict[str, Any]:
    """The gun fields of a batch with a launcher mix: each episode's own gun and recoil tables (the rifle's, or one
    of the launcher rows'), its gun state and its weapon index, with the shared fields holding the rifle's.
    `launcher_key` as in `_draw`."""
    rifle = level0guns.learner_gun(config.weapon, config.gun)
    k_pick, k_start = jax.random.split(key)
    k_pick = k_pick if launcher_key is None else launcher_key
    tables, gun, pick, arming = level0guns.mixed(
        rifle, config.launcher_mix, config.launcher_share, k_pick, config.batch
    )
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, k_start, full=tables.magazine)
    base = _recoil_table(config, rifle)
    rows = [base, *(level0guns.launcher_recoil(base, row) for row in config.launcher_mix)]
    stacked = jax.tree.map(lambda *leaves: jnp.stack([jnp.asarray(x, jnp.float32) for x in leaves]), *rows)
    recoil = jax.tree.map(lambda a: a[pick], stacked)
    first = jax.tree.map(lambda a: a[0], stacked)
    return {
        "gun": gun,
        "gun_table": jax.tree.map(lambda a: a[0], tables),
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": first,
        "drawn_gun_table": tables,
        "drawn_recoil_table": recoil,
        "launcher_kind": pick,
        "launcher_arming": arming,
    }


def _second_draw(config: Level0Config, key: jax.Array) -> tuple[Any, Any] | None:
    """Which episodes carry a second gun, and its catalogue row; None without `switch_share`."""
    if not config.switch_share:
        return None
    return level0weapons.draw_second(jax.random.fold_in(key, SWITCH_STREAM), config.batch, config.switch_share)


def _drawn_gun_fields(config: Level0Config, key: jax.Array, drawn: Any, second: Any = None) -> dict[str, Any]:
    (index, factors), _ = drawn
    tables = jax.vmap(level0weapons.episode_guns)(index, factors)
    gun = jax.vmap(level0weapons.gun_start)(tables)
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, key, full=tables.magazine)
    # The shared fields keep the first pool weapon's rows so the batch has the shapes of a gun stage; every reader
    # takes the drawn tables.
    first = jax.tree.map(lambda a: a[0], tables)
    recoil_of = jax.vmap(functools.partial(level0weapons.episode_recoil, gun_aim=_gun_aim_in_play(config)))
    recoil = recoil_of(index, factors)
    first_recoil = jax.tree.map(lambda a: a[0], recoil)
    if second is not None:
        # The second gun takes the factors of the episode too.
        carried, row = second
        spare = jax.vmap(level0weapons.episode_guns)(row, factors)
        tables, gun = jax.vmap(level0weapons.with_second)(tables, spare, gun, carried)
        other = recoil_of(row, factors)
        recoil = jax.tree.map(lambda a, b: jnp.stack([a, b], axis=1), recoil, other)
    return {
        "gun": gun,
        "gun_table": first,
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": first_recoil,
        "drawn_gun_table": tables,
        "drawn_recoil_table": recoil,
        "weapon_factors": factors,
    }


def _pad_slots(table: Any, slots: int) -> Any:
    """`table` (a `GunTables`) with `start_mags` padded with empty magazine slots up to `slots`."""
    mags = table.start_mags
    return table._replace(start_mags=jnp.pad(mags, [(0, 0)] * (mags.ndim - 1) + [(0, slots - mags.shape[-1])]))


def _per_episode(mask: Any, launcher: Any, rifle: Any) -> Any:
    """`launcher` where an episode plays a launcher (`mask`, one per episode), else `rifle`, leaf by leaf."""

    def pick(a: Any, b: Any) -> Any:
        a = jnp.asarray(a)
        return jnp.where(mask.reshape((-1,) + (1,) * (a.ndim - 1)), a, jnp.asarray(b, a.dtype))

    return jax.tree.map(pick, launcher, rifle)


def _drawn_mixed_gun_fields(
    config: Level0Config, key: jax.Array, drawn: Any, second: Any = None, launcher_key: jax.Array | None = None
) -> dict[str, Any]:
    """The gun fields of a batch with a launcher mix and a weapon draw: an episode that plays a launcher has the
    launcher's tables and gun state (`_mixed_gun_fields`), and every other episode its drawn weapon's
    (`_drawn_gun_fields`). A bot with a launcher carries no `second` gun."""
    launchers = _mixed_gun_fields(config, key, launcher_key)
    mask = launchers["launcher_kind"] > 0
    rifle = _drawn_gun_fields(config, key, drawn, None if second is None else (second[0] & ~mask, second[1]))
    if second is not None:
        # The place of the second gun stays empty; its rows only give the tables their shape.
        none = jnp.zeros(config.batch, jnp.bool_)
        own, kicks = launchers["drawn_gun_table"], launchers["drawn_recoil_table"]
        both, held = jax.vmap(level0weapons.with_second)(own, own, launchers["gun"], none)
        launchers = {
            **launchers,
            "gun": held,
            "drawn_gun_table": both,
            "drawn_recoil_table": jax.tree.map(lambda a: jnp.stack([a, a], axis=1), kicks),
        }
    slots = max(rifle["drawn_gun_table"].start_mags.shape[-1], launchers["drawn_gun_table"].start_mags.shape[-1])
    tables = _per_episode(
        mask, _pad_slots(launchers["drawn_gun_table"], slots), _pad_slots(rifle["drawn_gun_table"], slots)
    )
    drawn_gun = {
        k: v.astype(launchers["gun"][k].dtype) if k in launchers["gun"] else v for k, v in rifle["gun"].items()
    }
    padded = dict(launchers["gun"])
    for guns in (drawn_gun, padded):
        for name in ("mags", "list_mags"):
            if name in guns:
                room = slots - guns[name].shape[-1]
                guns[name] = jnp.pad(guns[name], [(0, 0)] * (guns[name].ndim - 1) + [(0, room)])
    gun = {k: _per_episode(mask, padded[k], drawn_gun[k]) if k in drawn_gun else padded[k] for k in padded}
    recoil = _per_episode(mask, launchers["drawn_recoil_table"], rifle["drawn_recoil_table"])
    return {
        **rifle,
        "gun": gun,
        # One row, with a second gun too: a stage with switch orders shares a batch with stages without them.
        "gun_table": jax.tree.map(lambda a: a[0, :1], tables),
        "recoil_table": jax.tree.map(lambda a: a[0] if second is None else a[0, 0], recoil),
        "drawn_gun_table": tables,
        "drawn_recoil_table": recoil,
        # A launcher's round has no weapon perturbation: its damage factor is 1.
        "weapon_factors": jnp.where(mask[:, None], 1.0, rifle["weapon_factors"]),
        "launcher_kind": launchers["launcher_kind"],
        "launcher_arming": launchers["launcher_arming"],
    }


def _carried_weights(config: Level0Config, batch: int, drawn: Any = None) -> tuple[Sequence[float], Any]:
    """The weights that learners can carry, and which of them each episode's learner has: that of its weapon in `drawn`
    (`_draws`), else of the configured one."""
    if drawn is not None:
        return level0weapons.catalogue_weights(), drawn[0][0]
    # A knife is carried besides the kit: its bot weighs what the default primary's class carries.
    carried = level0guns.DEFAULT_WEAPON if config.plays_melee else config.weapon
    return [kit_values.weapon_kit_weight(kit_values.load(), carried)], jnp.zeros(batch, jnp.int32)


def _weight_fields(config: Level0Config, batch: int, drawn: Any = None) -> dict[str, Any]:
    """The learner's motion curves (`Level0Config.weight_motion`) and weight input (`own_weight`) at its kit's
    weight (`_carried_weights`)."""
    if not (config.weight_motion or config.own_weight):
        return {}
    weights, row = _carried_weights(config, batch, drawn)
    fields: dict[str, Any] = {}
    if config.weight_motion:
        fields["weight_motion"] = jnp.asarray([weightmotion.curves_at(w) for w in weights], jnp.float32)[row]
        fields["walk"] = weightmotion.at_rest(RUN_SPEED, batch)
    if config.own_weight:
        fields["weight_input"] = jnp.asarray([w / weightmotion.MAX_WEIGHT for w in weights], jnp.float32)[row]
    return fields


def _recoil_table(config: Level0Config, played: Gun) -> level0recoil.RecoilTable:
    if played.melee_range is not None:
        # A swing has no kick, punch or spread cone.
        base = level0recoil.table_of(level0guns.DEFAULT_WEAPON)
        zero = jnp.zeros_like(base.vertical)
        return base._replace(
            vertical=zero,
            lateral=jnp.zeros_like(base.lateral),
            aim_punch=jnp.zeros_like(base.aim_punch),
            spread=jnp.float32(0.0),
            aim=gunaim.table_of(config.weapon) if _gun_aim_in_play(config) else None,
        )
    table = level0recoil.table_of(config.weapon, cycle=played.cycle, gun_aim=_gun_aim_in_play(config))
    return table if config.launcher is None else level0guns.launcher_recoil(table, config.launcher)


def _health_fields(
    config: Level0Config,
    key: jax.Array,
    drawn: Any = None,
    launcher_kind: Any = None,
    *,
    weapon: dict[str, Any] | None = None,
    second: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """The target's health fields of a new batch: none with `target_health` off. With `episode_loadout` the model
    holds every ammo and armour an episode may draw, and each episode gets its draw from `key`. With `drawn` (the
    learner's and the target's weapon draws), the model holds every pool weapon and the episode fires its drawn one."""
    if not config.target_health:
        return {}
    fields: dict[str, Any] = {"target_health": jnp.full(config.batch, bullet_damage.FULL_HEALTH, jnp.float32)}
    if drawn is not None:
        return {**fields, **_drawn_health_fields(config, key, drawn, launcher_kind, second)}
    if config.plays_melee:
        # The motor takes a swing's damage from the gun table, not from a bullet hit model.
        return fields
    if not config.episode_loadout:
        return {"hit_model": (weapon_tables(config) if weapon is None else weapon)["hit_model"], **fields}
    ammo, armour = level0loadout.draw(key, config.batch, len(level0loadout.ammo_types()))
    model = hit_model(
        config.weapon,
        aim_group=config.aim_group,
        weapons=level0loadout.ammo_types(),
        armours=level0loadout.ARMOUR_ITEMS,
    )
    model = _with_pellets(model, level0loadout.ammo_types())._replace(pierce=_pierce_rows(level0loadout.ammo_types()))
    return {
        **fields,
        "hit_model": model,
        "loadout_ammo": ammo,
        "loadout_armour": armour,
        "loadout_weapon": jnp.asarray(
            level0loadout.weapon_vectors(config.weapon, config.gun, config.guns, config.plays_bursts)
        )[ammo],
        "armour_read": jnp.full(config.batch, level0loadout.NOT_SEEN, jnp.int32) if config.armour_seen else None,
        "misread_most": jnp.full(config.batch, config.skills.armour_misread, jnp.float32)
        if config.armour_seen
        else None,
    }


def _with_pellets(model: Any, weapons: list[str]) -> Any:
    """`model`, whose rows are `weapons`, with the pellets of each weapon's ammo; unchanged when all fire bullets."""
    doc = weapon_stats.load()
    counts = np.asarray([weapon_stats.pellets_of(doc, weapon_stats.configure(doc, w).ammo) for w in weapons], np.int32)
    if counts.max() == 1:
        return model
    axis = jnp.arange(int(counts.max()), dtype=jnp.int32)
    return model._replace(pellet_counts=jnp.asarray(counts), pellet_axis=axis)


def _target_fire_fields(config: Level0Config, drawn: Any = None) -> dict[str, Any]:
    """The target's gun and hit model of a new batch: none without `target_fires`. The target fires the drawn target
    weapon with `weapon_draw`, else the configured weapon; its rounds aim at the learner's chest."""
    if not config.target_fires:
        return {}
    base = hit_model(config.weapon, armours=level0loadout.ARMOUR_ITEMS if config.own_armour else None)
    if drawn is None:
        tables, gun = level0guns.initial(level0guns.learner_gun(config.weapon, config.gun), config.batch)
        recoil = level0recoil.table_of(config.weapon)
        tables, recoil = jax.tree.map(lambda a: jnp.broadcast_to(a, (config.batch, *jnp.shape(a))), (tables, recoil))
        base = _with_pellets(base, [config.weapon])._replace(pierce=_pierce_rows([config.weapon]))
    else:
        _, (target, target_factors) = drawn
        tables = jax.vmap(level0weapons.episode_guns)(target, target_factors)
        recoil = jax.vmap(level0weapons.episode_recoil)(target, target_factors)
        gun = jax.vmap(level0weapons.gun_start)(tables)
        cat = level0weapons.catalogue()
        base = base._replace(
            distances=jnp.asarray(cat.distances),
            damages=jnp.asarray(cat.damages),
            factors=jnp.asarray(cat.factors),
            max_ranges=jnp.asarray(cat.guns.cutoff),
            pellet_counts=jnp.asarray(cat.pellets),
            pierce=_pierce_rows(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades()),
            pellet_axis=jnp.arange(int(cat.pellets.max()), dtype=jnp.int32),
        )
    return {
        "target_gun": gun,
        "target_recoil_table": recoil,
        "target_gun_table": tables,
        "target_hit_model": base,
        "target_sees": jnp.zeros(config.batch, jnp.bool_),
    }


def _drawn_health_fields(
    config: Level0Config, key: jax.Array, drawn: Any, launcher_kind: Any = None, second: Any = None
) -> dict[str, Any]:
    (index, factors), (target, target_factors) = drawn
    _, armour = level0loadout.draw(key, config.batch, 1)
    base = hit_model(config.weapon, aim_group=config.aim_group, armours=level0loadout.ARMOUR_ITEMS)
    cat = level0weapons.catalogue()
    blasts = [level0guns.blast_damage(row) for row in config.launcher_mix] if config.mixes_launcher else []
    distances, damages, factor_rows, pellets = level0weapons.launcher_hit_rows(
        blasts, jnp.asarray(cat.distances), jnp.asarray(cat.damages), jnp.asarray(cat.factors), jnp.asarray(cat.pellets)
    )
    model = base._replace(
        distances=distances,
        damages=damages,
        factors=factor_rows,
        # A launcher's blast row has no `maxrange`.
        max_ranges=jnp.concatenate([jnp.asarray(cat.guns.cutoff), jnp.full(len(blasts), jnp.inf, jnp.float32)]),
        armour_acts=jnp.arange(len(cat.pellets) + len(blasts)) < len(cat.pellets),
        pellet_counts=pellets,
        pierce=_pierce_rows(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), len(blasts)),
        pellet_axis=jnp.arange(int(cat.pellets.max()), dtype=jnp.int32),
    )
    played = level0loadout.played_columns(config.guns, drawn=True, bursts=config.plays_bursts)
    vectors = jax.vmap(lambda i, f: level0weapons.own_vector(i, f, played, level0loadout.ARMOUR_ITEMS))(index, factors)
    ammo = index.astype(jnp.int32)
    if launcher_kind is not None:
        # A launcher episode fires its own round: the hit model row after the catalogue's, the launcher's own damage
        # (no perturbation) and its own stat vector.
        launched = launcher_kind > 0
        rows = jnp.stack([level0weapons.launcher_vector(b, played) for b in blasts])
        ammo = jnp.where(launched, len(cat.pellets) + launcher_kind - 1, ammo)
        vectors = jnp.where(launched[:, None], rows[jnp.maximum(launcher_kind - 1, 0)], vectors)
    carried: dict[str, Any] = {}
    if second is not None:
        row = second[1].astype(jnp.int32)
        other = jax.vmap(lambda i, f: level0weapons.own_vector(i, f, played, level0loadout.ARMOUR_ITEMS))(row, factors)
        carried = {
            "guns_ammo": jnp.stack([ammo, row], axis=1),
            "guns_vectors": jnp.stack([vectors, other], axis=1),
        }
    return {
        **carried,
        "hit_model": model,
        "loadout_ammo": ammo,
        "loadout_armour": armour,
        "loadout_weapon": vectors,
        "armour_read": jnp.full(config.batch, level0loadout.NOT_SEEN, jnp.int32) if config.armour_seen else None,
        "misread_most": jnp.full(config.batch, config.skills.armour_misread, jnp.float32)
        if config.armour_seen
        else None,
        "target_weapon": target.astype(jnp.int32),
        "target_factors": target_factors,
    }


def _episode_hits(state: Level0State) -> Any:
    """The hit model of one episode: the shared model, with the episode's ammo and armour picked from it, and with a
    drawn weapon its damage factor."""
    model = state.hit_model
    if model is None:
        return None
    if state.loadout_ammo is None:
        if model.pellet_counts is not None:
            model = model._replace(pellet_mask=model.pellet_axis < model.pellet_counts[0])
        return model
    model = model._replace(shooter=state.loadout_ammo, armour=model.armours[state.loadout_armour])
    if model.pellet_counts is not None:
        model = model._replace(pellet_mask=model.pellet_axis < model.pellet_counts[state.loadout_ammo])
    if state.weapon_factors is None:
        return model
    return model._replace(damage_factor=state.weapon_factors[level0draw.FACTOR_NAMES.index("damage")])


def _taught(intent: IntentArrays, primitives: jax.Array, slides: jax.Array) -> IntentArrays:
    """The intent with what the stage does not teach taken out: no nav-area move, and no primitive or slide
    unless allowed."""
    return intent._replace(
        slide=intent.slide & slides,
        slide_off=jnp.broadcast_to(~slides, jnp.shape(intent.slide)),
        primitive=jnp.where(primitives, intent.primitive, jnp.int32(NO_PRIMITIVE)),
        move_to=jnp.int32(-1),
        primitive_side=jnp.where(primitives, intent.primitive_side, jnp.int32(1)),
        primitive_point=jnp.where(primitives, intent.primitive_point, jnp.zeros(3, jnp.float32)),
    )


def _with_gun_and_bar(motors: MotorState, config: Level0Config, drawn: Any) -> MotorState:
    """The motor states of every episode's two bots with a view kick when a gun is played, and with the stamina bar of
    the learner's weight (`_carried_weights`) when bots move by it."""
    if config.guns != "off":
        motors = motors._replace(punch=jnp.zeros((*motors.yaw.shape, 2), jnp.float32))
    if not config.weight_motion:
        return motors
    weights, row = _carried_weights(config, motors.yaw.shape[0], drawn)
    return with_stamina(motors, jnp.asarray(weights, jnp.float32)[row][:, None])


def _with_lean(motors: MotorState, lean: bool) -> MotorState:
    """The bots' motor states with an upright lean state when the lean switch is on, else unchanged."""
    if not lean:
        return motors
    upright = jnp.zeros(motors.yaw.shape, jnp.float32)
    return motors._replace(lean=upright, lean_offsets=jnp.zeros((*motors.yaw.shape, 3), jnp.float32))


# The half width of the box the game sweeps from the eye along the view, units.
WEAPON_HALF_WIDTH: Final = 2.0


def _with_weapon_lowering(motors: MotorState, lowering: bool) -> MotorState:
    """The bots' motor states with a ready weapon when the weapon-lowering switch is on, else unchanged."""
    if not lowering:
        return motors
    return motors._replace(
        weapon_ready_at=jnp.zeros(motors.yaw.shape, jnp.float32),
        wall_blocked=jnp.zeros(motors.yaw.shape, jnp.bool_),
        wall_check_at=jnp.zeros(motors.yaw.shape, jnp.float32),
    )


def _bipod_in_play(config: Level0Config) -> bool:
    """Whether the learner can be ordered to deploy a bipod: it has orders, a gun and a weapon with one (or it can
    draw one)."""
    weapons = level0weapons.pool().weapons if config.draws_weapon else (config.weapon,)
    return config.orders and config.guns != "off" and any(level0recoil.has_bipod(w) for w in weapons)


def _with_bipod(motors: MotorState, bipod_in_play: bool) -> MotorState:
    """The bots' motor states with a folded bipod when one is in play, else unchanged."""
    if not bipod_in_play:
        return motors
    return motors._replace(
        bipod_stance=jnp.full(motors.yaw.shape, -1, jnp.int32),
        bipod_ready_at=jnp.zeros(motors.yaw.shape, jnp.float32),
        bipod_yaw=jnp.zeros(motors.yaw.shape, jnp.float32),
        bipod_eye=jnp.full(motors.yaw.shape, STAND_EYE_HEIGHT, jnp.float32),
    )


def _sights_in_play(config: Level0Config) -> bool:
    """Whether the learner can be ordered to raise its sights: the switch, orders and a gun."""
    return config.sights and config.orders and config.guns != "off"


def _with_sights(motors: MotorState, sights_in_play: bool) -> MotorState:
    """The bots' motor states with their sights down when any are in play, else unchanged."""
    return motors._replace(sights=jnp.zeros(motors.yaw.shape, jnp.float32)) if sights_in_play else motors


def _gun_aim_in_play(config: Level0Config) -> bool:
    """Whether the learner's gun points beside its view: the switch, orders and a gun."""
    return config.gun_aim and config.orders and config.guns != "off"


def _beside_view(motor: MotorState) -> dict[str, Any]:
    """What `gunaim.kicked` and `gunaim.rounds` read of the bot: its sights and its bipod."""
    return {
        "sights": 0.0 if motor.sights is None else motor.sights,
        "deployed": False if motor.bipod_stance is None else motor.bipod_stance >= 0,
    }


def _sights_ready(state: Level0State) -> Any:
    """Whether the learner's weapon can have its sights up: it has some, and is not reloaded, racked or changed."""
    ready = _recoil_table_of(state).has_sights.astype(jnp.bool_)
    if state.gun is None:
        return ready
    if "out" in state.gun:
        ready = ready & ~level0guns.observe_launcher(state.gun)[1]
    return ready & ~level0guns.observe(_gun_table(state), state.gun)[1] & ~level0guns.racks(state.gun)


def _bipod_surface(state: Level0State, motor: MotorState, prone: Any) -> dict[str, Any]:
    """What the motor needs of the learner's bipod: whether it can deploy where the learner stands and the eye height
    then (`mapgen.sim.bipod.deploy`), and the seconds it takes."""
    grid = (state.sight_solid, state.sight_origin, state.map_id)
    can, eye = bipod.deploy(grid, motor.position, motor.yaw, False if prone is None else prone)
    table = _recoil_table_of(state)
    surface = state.has_hull & table.has_bipod.astype(jnp.bool_) & can
    return {"bipod_surface": surface, "bipod_eye": eye, "bipod_seconds": table.bipod_seconds}


def _body_fits(state: Level0State, motor: MotorState) -> Any:
    """The stances the bot's body fits in where it is (`hullfield.body_fits`): all of them on a map with no hull field.
    None for a bot with no stance state, whose stance is not checked."""
    if motor.stance is None:
        return None
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    fits: Any = hullfield.body_fits(grid, motor.position)
    if state.breaking is not None:
        gone = breakage.broken(state.breaking, state.map_id, state.breaking_taken)
        field = (state.hull_heights, state.hull_origin)
        fits = breakage.stances(state.breaking, state.map_id, gone, field, motor.position, fits)
    return ~state.has_hull | fits


def _lean_room(state: Level0State, motor: MotorState, intent: IntentArrays) -> dict[str, Any]:
    """The `lean_blocked` argument of `motor_step`: whether a wall beside the bot leaves no room for the lean that
    `intent` asks for. Empty without leaning."""
    if motor.lean is None or intent.lean is None:
        return {}
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    blocked = leaning.blocked(grid, motor, eye_height(motor), intent.lean, intent.crouch)
    return {"lean_blocked": state.has_hull & blocked}


def _wall_ahead(state: Level0State, motor: MotorState) -> jax.Array:
    """Whether a wall of the sight field is within the weapon's reach of the bot's eye along its view."""
    yaw, pitch = jnp.radians(motor.yaw), jnp.radians(motor.pitch)
    direction = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
    eye = motor.position + jnp.array([0.0, 0.0, 1.0]) * eye_height(motor)
    # The upgrades of the held gun reach further ahead: a silencer by 8 or 12 units.
    longer = 0.0 if state.gun is None else _gun_table(state).length[state.gun["kit"][0]]
    end = eye + direction * (state.wall_reach + longer + WEAPON_HALF_WIDTH)
    clear = sight_clear((state.sight_solid, state.sight_origin, state.map_id), eye, end)
    result: jax.Array = state.has_hull & ~clear & ~_past_boards(state, eye, end)
    return result


def _with_jump(motors: MotorState, jumps: bool) -> MotorState:
    return with_jump(motors) if jumps else motors


def _with_crouch(motors: MotorState, crouch: bool) -> MotorState:
    """The bots' motor states with a standing eye state when the crouch switch is on, else unchanged."""
    if not crouch:
        return motors
    # The stance state gives an order of prone its change time (`jaxmotor.PRONE_DOWN_SECONDS`).
    return motors._replace(
        eye=jnp.full(motors.yaw.shape, EYE_HEIGHT, jnp.float32),
        stance=jnp.zeros(motors.yaw.shape, jnp.int32),
        stance_until=jnp.full(motors.yaw.shape, NEVER, jnp.float32),
        stance_from=jnp.zeros(motors.yaw.shape, jnp.int32),
        prone_ready_at=jnp.full(motors.yaw.shape, NEVER, jnp.float32),
        crawl_time=jnp.zeros(motors.yaw.shape, jnp.float32),
        prone_yaw=motors.yaw,
    )


def leaned_points(motor: MotorState) -> tuple[jax.Array, jax.Array]:
    """Where a bot's shot starts and where its head is: its position moved by its lean (its position as it is
    without a lean state, so the switch-off path computes exactly what it did before lean)."""
    if motor.lean_offsets is None:
        return motor.position, motor.position
    shot = motor.position + to_world(motor.yaw, motor.lean_offsets[:2])
    head = motor.position + to_world(motor.yaw, motor.lean_offsets[2])
    return shot, head


def _with_switch_history(past: IntentArrays, config: Level0Config) -> IntentArrays:
    """The intent history with a switch column (launcher out) when the stage plays a launcher, a jump column with
    the jump on and a breath column with guns that point beside the view, else without."""
    if _gun_aim_in_play(config):
        past = past._replace(breath=jnp.zeros(past.fire.shape, jnp.bool_))
    if config.jumping:
        past = past._replace(jump=jnp.zeros(past.fire.shape, jnp.bool_))
    return past if not config.has_launcher_inputs else past._replace(switch=jnp.ones(past.fire.shape, jnp.bool_))


def _can_fire(state: Level0State) -> jax.Array:
    """Whether each bot (learner, target) has its eyes out of the water where it stands: under it nobody fires. Read
    from the places and not from `under_water`, which is still 0 on the first step of an episode."""
    if state.under_water is None:
        return jnp.ones(2, jnp.bool_)
    heads = jax.vmap(_eyes_of)(state.motors, state.motors.position)
    return ~drowning.submerged(jnp, state.water[state.map_id], heads)


def _target_fires(state: Level0State) -> jax.Array:
    """Whether the target holds its trigger in this step: it sees the learner, and its eyes are out of the water."""
    return state.target_sees & state.has_target & _can_fire(state)[TARGET]


def _applied(state: Level0State, action: IntentArrays, key: jax.Array) -> tuple[IntentArrays, IntentArrays, Any]:
    """The new intent history, the intent applied this step (held back by the decision noise) and its lag.

    An intent with no view change asks for the motor's own aim: the history keeps its last view changes, and the
    applied intent carries none. With the lean switch off the history holds no lean and a lean intent is dropped;
    with it on, an intent with no lean asks for none."""
    if state.history.lean is None:
        action = action._replace(lean=None)
    elif action.lean is None:
        action = action._replace(lean=jnp.zeros(state.history.lean.shape[1:], jnp.int32))
    # The fire mode is the order's, applied after the history (`level0order.gait_fields`), never the policy's.
    action = action._replace(fire_mode=None)
    if state.history.switch is None:
        action = action._replace(switch=None)
    elif action.switch is None:
        action = action._replace(switch=jnp.ones(state.history.switch.shape[1:], jnp.bool_))
    if state.history.breath is None:
        action = action._replace(breath=None)
    elif action.breath is None:
        action = action._replace(breath=jnp.zeros(state.history.breath.shape[1:], jnp.bool_))
    if state.history.jump is None:
        action = action._replace(jump=None)
    elif action.jump is None:
        action = action._replace(jump=jnp.zeros(state.history.jump.shape[1:], jnp.bool_))
    if state.history.use is None:
        action = action._replace(use=None)
    elif action.use is None:
        action = action._replace(use=jnp.zeros(state.history.use.shape[1:], jnp.bool_))
    scripted = action.view_change is None
    if scripted:
        action = action._replace(view_change=state.history.view_change[0])
    history = jax.tree.map(lambda past, new: jnp.roll(past, 1, axis=0).at[0].set(new), state.history, action)
    size = state.history.fire.shape[0]
    most = jnp.minimum(jnp.floor(state.decision_noise / state.dt + 1e-6).astype(jnp.int32), size - 1)
    drawn = jax.random.randint(key, (), 0, most + 1)
    lag = jnp.minimum(drawn, state.lag + 1)
    applied = _taught(jax.tree.map(lambda past: past[lag], history), state.primitives, state.slides)
    applied = applied._replace(fire=applied.fire & _can_fire(state)[LEARNER])
    if applied.jump is not None:
        # Without a hull field there is no height, so nothing to jump over.
        applied = applied._replace(jump=applied.jump & state.has_hull)
    return history, applied._replace(view_change=None) if scripted else applied, lag


def _held_back(learner: MotorState, applied: IntentArrays, lag: Any, dt: Any) -> MotorState:
    """The learner as its motor aims this step. The motor's own aim (no view change) is held back by the
    decision noise as a view change is: it turns toward the target as of the decision the noise picked, `lag`
    steps ago, so its tracking lag grows by that delay."""
    if applied.view_change is not None:
        return learner
    return learner._replace(tracking_lag=learner.tracking_lag + lag * dt)


def _teacher_one(state: Level0State, action: IntentArrays) -> jax.Array:
    _, k_lag, k_learner, _ = jax.random.split(state.key, 4)
    _, applied, _ = _applied(state, action._replace(view_change=None), k_lag)
    # The label is the turn decided now, from the current view: `step` holds the played view change back by
    # the decision noise, so holding it back here as well would delay the teacher's aim twice.
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    agents, present = _known_agents(state)
    nowhere = jnp.zeros(3, jnp.float32)
    return teacher_view_change(
        learner, applied, state.time, state.dt, agents, present, nowhere, jnp.bool_(False), k_learner
    )


@jax.jit
def teacher_view(state: Level0State, action: IntentArrays) -> jax.Array:
    """The view change (batch x 2, degrees) of the scripted aim of `action` this step, for every episode: the
    behaviour-cloning teacher of the learned aim (`mapgen.sim.jaxmotor.teacher_view_change`). The decision noise
    holds the intent's choices back as `step` does; the turn is the one decided now, since `step` holds the played
    view change back."""
    result: jax.Array = jax.vmap(_teacher_one, in_axes=(EPISODE_AXES, 0))(state, action)
    return result


def _over(state: Level0State) -> jax.Array:
    """Whether the episode (or each episode of a batch) has ended on its goal reward."""
    result: jax.Array = state.reached & state.ends_at_goal
    if state.fall_lost is not None:
        result = result | _dead(state.fall_lost)
    return result


def _health(fall_lost: jax.Array) -> jax.Array:
    """The learner's health, a share of a full health in [0, 1], after the health its falls have cost it
    (`fall_lost`, batch x 2: the learner's column is the first)."""
    left = hullfield.FALL_FULL_HEALTH - fall_lost[..., 0]
    share: jax.Array = health_bit(jnp, left, left > 0.0) / UNHURT
    return share


def _dead(fall_lost: jax.Array) -> jax.Array:
    """Whether the learner's falls have taken all its health."""
    return fall_lost[..., 0] >= hullfield.FALL_FULL_HEALTH


def _step_one(  # noqa: PLR0917 - the pieces of one step
    state: Level0State,
    motion: _Motion,
    positions: jax.Array,
    seen: jax.Array,
    targets: jax.Array,
    fall_health: jax.Array,
    landed: jax.Array,
) -> tuple[Level0State, Observation, Any, Any, StepInfo]:
    """One step of an episode, whose bots the motor moved as `motion` and the mover put at `positions` (learner,
    target), where the learner sees the target when `seen`, and a fall took `fall_health` from it and ended at the speed
    `landed` (0: it did not land). An episode that ends at its goal (a goal reward and `Level0Config.end_at_goal`) ends
    the step the bot first reaches the goal: it is `done` from then on, the bot stays where it stopped and nothing more
    is paid."""
    over = _over(state)
    new, obs, reward, done, info = _play_step(state, motion, positions, seen, targets, fall_health, landed)
    held = state._replace(step=new.step, time=new.time)
    kept = {
        name: jax.tree.map(
            lambda frozen, moved: jnp.where(over, frozen, moved), getattr(held, name), getattr(new, name)
        )
        for name in Level0State._fields
        if name not in SHARED_FIELDS
    }
    new = new._replace(**kept)
    obs = jax.tree.map(lambda frozen, moved: jnp.where(over, frozen, moved), _observe(new, False), obs)
    ended = new.reached & new.ends_at_goal
    # An episode that is over records no more hits, damage or sightings: the policy still acts on its frozen state.
    nothing = {
        name: jnp.where(over, jnp.zeros_like(value), value)
        for name in _NOTHING_WHEN_OVER
        if (value := getattr(info, name)) is not None
    }
    info = info._replace(**nothing, reached=new.reached, goal_done=ended, running=~over, carried_out=new.carried_out)
    if info.killed is not None:
        # The frozen health says if the target died.
        info = info._replace(killed=new.target_health <= 0.0)
    return new, obs, jnp.where(over, 0.0, reward), done | ended, info


def waypoint_reached(
    state: Level0State, position: jax.Array, wanted: jax.Array, waypoint: jax.Array, near: float = REACHED
) -> jax.Array:
    """Whether a bot the mover put at `position` (the motor wanted `wanted`) has reached `waypoint`: within
    `near` along the ground, or within `BLOCKED_REACH` when its hull was stopped by the mesh."""
    distance = jnp.linalg.norm((position - waypoint)[:2])
    blocked = state.has_hull & (jnp.linalg.norm((wanted - position)[:2]) > BLOCKED_SLACK)
    result: jax.Array = (distance <= near) | (blocked & (distance <= BLOCKED_REACH))
    return result


class _Motion(NamedTuple):
    """An episode's step up to the mover: the motor's moves of both bots, before the hull or the nav ground
    stops them."""

    key: Any
    history: Any
    applied: IntentArrays
    lag: Any
    before: Any  # the learner's motor state before the step
    learner: Any  # the learner's motor state after the motor, at the position it wants
    target: Any  # the same for the target
    crouch: Any  # whether the target crouches
    style: Any  # the target's movement style
    walk: Any  # the learner's walk after the motor (None without `weight_motion`)
    view: Any  # 2: the yaw of the learner and of the target, NaN for one that does not own its view


def _target_hits(state: Level0State, learner_stance: Any, learner_yaw: Any) -> Any:
    """The hit model of the target's rounds against the learner: the shared model, with the drawn target weapon's row
    damage factor and pellets when the episode drew one, and the learner's stance and body, which faces where it
    looks."""
    model = state.target_hit_model
    if state.target_weapon is not None:
        model = model._replace(
            shooter=state.target_weapon,
            damage_factor=state.target_factors[level0draw.FACTOR_NAMES.index("damage")],
        )
    if state.own_armour_class is not None and model.armours is not None:
        model = model._replace(armour=model.armours[state.own_armour_class])
    if model.pellet_counts is not None:
        row = 0 if state.target_weapon is None else state.target_weapon
        model = model._replace(pellet_mask=model.pellet_axis < model.pellet_counts[row])
    return model._replace(stance=learner_stance, facing=learner_yaw)


def _pellet_slots(model: Any) -> int:
    """The most pellets that a round of hit model `model` fires (1 without pellets or without a model)."""
    return 1 if model is None or model.pellet_axis is None else len(model.pellet_axis)


def _landed(shooter: MotorState, shots: Any) -> tuple[Any, Any]:
    """Which of the rounds that the gun of `shooter` may fire in the step are on target (R, False from the `shots`
    fired on), and the health that each takes. A motor that played one round (a melee swing) has no axis of rounds."""
    fired = jnp.atleast_1d(shooter.fired)
    on_target = fired & (jnp.arange(len(fired)) < shots)
    if shooter.landing is None:
        return on_target, jnp.zeros(len(fired), jnp.float32)
    return on_target, jnp.where(on_target, jnp.atleast_2d(shooter.landing)[:, 1], 0.0)


# The stat row of a round that no wall lets through: it has the power to reach its target and nothing more.
_NO_PIERCE: Final = {"penetrationpower/0": 1e-3}


@functools.cache
def _wall_costs() -> Any:
    """The costs of `bullet_pierce.wall_costs` on a shut line and on an open one (`roundfield.costs`), read once."""
    return tuple(c.astype(np.float32) for c in roundfield.costs(bullet_pierce.wall_costs()))


def _pierce_rows(weapons: Sequence[str], upgrades: Sequence[Sequence[str]] | None = None, blasts: int = 0) -> Any:
    """`HitModel.pierce` of a model whose rows are `weapons`, each with its `upgrades`, and then `blasts` launchers,
    whose round explodes at the first wall."""
    doc = weapon_stats.load()
    fits = [()] * len(weapons) if upgrades is None else upgrades
    ammos = [doc["ammo"][weapon_stats.configure(doc, w, u).ammo] for w, u in zip(weapons, fits, strict=True)]
    table = bullet_pierce.ammo_pierce_table([*ammos, *[_NO_PIERCE] * blasts])
    return tuple(jnp.asarray(a, jnp.float32) for a in (table.power_x, table.power_y, table.scale_x, table.scale_y))


def _sees_along(start: Any, end: Any, map_id: Any, origin: Any, solid: Any) -> jax.Array:
    """Whether the sight field of the map is open from `start` to `end`: such a line meets no wall."""
    return sight_clear((solid, origin, map_id), start, end)


def _walls_along(start: Any, end: Any, where: tuple[Any, Any], shut: Any, field: tuple[Any, Any]) -> jax.Array:
    """The power that the solids from `start` to `end` take from a round (`bullet_pierce.line_use`). `where` is the map
    and its corner."""
    heights, materials = field
    map_id, origin = where
    grid = (heights, None, origin, map_id)
    return bullet_pierce.line_use(grid, start, end, materials=materials, costs=_wall_costs(), shut=shut)


# Few shooters fire in a step, and few of those at a target behind a wall or on a map with glass that no round breaks.
# Only these read the fields.
_OPEN_LINE: Final = for_some(_sees_along, True)
_WALL_USE: Final = for_some(_walls_along, 0.0)


def _through(state: Level0State, model: Any) -> dict[str, Any]:
    """The `through` argument of `motor_step` for a shooter whose hit model is `model` (None without one): the walls
    on the way of its rounds. On a line that is open in the sight field only glass takes some: what no round breaks,
    and a whole pane, which all the rounds of the step that breaks it pay for.
    Empty where no map has a field."""
    if state.round_materials is None:
        return {}
    field = (state.round_heights, state.round_materials)
    row = 0 if model is None or model.shooter is None else model.shooter

    def passed(shooter: MotorState, end: Any, fires: Any) -> jax.Array:
        start = leaned_points(shooter)[0] + jnp.array([0.0, 0.0, 1.0]) * eye_height(shooter)
        line = (start, end, state.map_id)
        fires = fires & state.has_target & state.has_hull
        shut = ~_OPEN_LINE(fires, (*line, state.sight_origin), state.sight_solid)
        shut &= ~_past_boards(state, start, end, fires)
        clear = fires & (False if state.round_clear is None else state.round_clear)
        used = _WALL_USE(shut | clear, (start, end, (state.map_id, state.round_origin), shut), field)
        if state.breaking is not None:
            panes = breakage.pane_use(state.breaking, state.map_id, state.breaking_taken, start, end, _wall_costs()[0])
            used = used + jnp.where(fires, panes, 0.0)
        if model is None or model.pierce is None:
            factor = (used <= 0.0).astype(jnp.float32)
        else:
            curves = tuple(curve[row] for curve in model.pierce)
            factor = bullet_pierce.factor_after(used, jnp.linalg.norm(end - start), curves)
        return jnp.where(state.has_hull, factor, 1.0)

    return {"through": passed}


def _met(state: Level0State, motion: _Motion, learner: MotorState, target: MotorState) -> tuple[MotorState, MotorState]:
    """`learner` and `target` with the rounds of the step landed. All players move first, and then each round meets the
    other bot where the step has put it, in the stance and with the body it has there. The shooters turned their views
    before that, towards the place that they knew."""
    model = _episode_hits(state)
    if model is not None:
        model = model._replace(facing=body_yaw(target))
    met, landing = land_rounds(
        learner, learner.landing, target.position, model, _melee_of(state), **_through(state, model)
    )
    learner = learner._replace(fired=learner.fired & met, landing=landing)
    theirs = None
    if state.target_gun is not None:
        theirs = _target_hits(state, body_stance(learner, motion.applied.crouch), body_yaw(learner))
    met, landing = land_rounds(target, target.landing, learner.position, theirs, **_through(state, theirs))
    return learner, target._replace(fired=target.fired & met, landing=landing)


class _TargetRounds(NamedTuple):
    """What the target's gun does in a step: its state after it, the rounds it fires, and for each round that may leave
    (R) the health it takes from the learner, the pitch it sets the learner's view punch to (NaN: none) and the hit
    group it hits (under 0: none). A shell punches as one bullet with the damage of all its pellets."""

    gun: Any
    shots: Any
    takes: Any
    punches: Any
    groups: Any


def _round_ticks(gun: dict[str, Any], table: Any, now: Any, rounds: int) -> jax.Array:
    """The server tick at which each of the first `rounds` rounds of a step leaves `gun` (its state after the step),
    counted from the start of the episode."""
    times = now + gun["shot_at"][0] + jnp.arange(rounds) * table.cycle[gun["kit"][0]]
    result: jax.Array = tick_count(times).astype(jnp.int32)
    return result


def _in_order(state: Level0State, takes: Any, shots: Any, gun: dict[str, Any], against: _TargetRounds) -> Any:
    """Which of the learner's and of the target's rounds of a step leave their guns (R each): a round whose shooter an
    earlier one killed does not. `takes` (R) is the health each of the learner's rounds takes from the target."""
    mine, theirs = len(takes), len(against.takes)
    left = jnp.maximum(hullfield.FALL_FULL_HEALTH - state.fall_lost[LEARNER], 0.0)
    leaves = rounds_that_count(
        fired=jnp.concatenate([jnp.arange(mine) < shots, jnp.arange(theirs) < against.shots]),
        tick=jnp.concatenate(
            [
                _round_ticks(gun, _gun_table(state), state.time, mine),
                _round_ticks(against.gun, state.target_gun_table, state.time, theirs),
            ]
        ),
        shooter=jnp.asarray([LEARNER] * mine + [TARGET] * theirs),
        takes=jnp.concatenate(
            [jnp.stack([jnp.zeros(mine), takes], axis=1), jnp.stack([against.takes, jnp.zeros(theirs)], axis=1)]
        ),
        health=jnp.stack([left, jnp.float32(jnp.inf) if state.target_health is None else state.target_health]),
        key=jax.random.fold_in(state.key, 13),
    )
    return leaves[:mine], leaves[mine:]


def _kick_key(key: Any) -> Any:
    """The key of the kicks of a step whose motor phase leaves `key`: the motor needs them before the gun has fired."""
    return jax.random.fold_in(jax.random.split(key)[1], 7)


def _under_order(state: Level0State, applied: IntentArrays) -> IntentArrays:
    """The intents with what the resolved order decides, as under level 1: the speed, the stance and the fire mode,
    which the motor applies, and whether a use press counts."""
    order = resolved_order(state)[0]
    return level0order.with_use(
        applied._replace(**level0order.gait_fields(order)), order, state.motors.position[LEARNER]
    )


def _sights_fields(state: Level0State) -> dict[str, Any]:
    """The motor's arguments for the learner's sights: how long they take, and whether its hands can raise them."""
    if state.motors.sights is None:
        return {}
    return {"sights_seconds": _recoil_table_of(state).sights_seconds, "sights_ready": _sights_ready(state)}


def _bipod_order(state: Level0State, before: MotorState, applied: IntentArrays) -> tuple[IntentArrays, dict[str, Any]]:
    """The intents that the bipod of the learner's weapon allows, and what `motor_step` needs to play it."""
    if applied.bipod is not None:
        # Only a weapon with a bipod takes the order: going prone deploys with no test of the surface.
        applied = applied._replace(bipod=applied.bipod & _recoil_table_of(state).has_bipod.astype(jnp.bool_))
    fields = _bipod_surface(state, before, applied.prone)
    return level0order.held_by_bipod(applied, before.bipod_stance, fields["bipod_surface"]), fields


def _slows(state: Level0State, bot: int) -> dict[str, Any]:
    """What lowers the top speed of `bot` in this step, as inputs of `motor_step`: its reload and its hit factor. A bot
    in a fall is not `grounded`; one on a ladder is."""
    gun, table = (state.gun, _gun_table) if bot == LEARNER else (state.target_gun, lambda s: s.target_gun_table)
    return {
        "reloading": False if gun is None else level0guns.observe(table(state), gun)[1],
        "slowed": None if state.slowed is None else state.slowed[bot],
        "grounded": True if state.fall_speed is None else state.fall_speed[bot] == 0.0,
    }


def _motor_phase(state: Level0State, action: IntentArrays) -> _Motion:  # noqa: PLR0915 - the parts of one step
    key, k_lag, k_learner, k_target = jax.random.split(state.key, 4)
    history, applied, lag = _applied(state, action, k_lag)
    if state.order is not None:
        applied = _under_order(state, applied)
    if state.climb_link is not None:
        applied = standing_on_ladder(applied, state.climb_link[LEARNER] >= 0)
    now = state.time
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    before = learner
    target = jax.tree.map(lambda a: a[TARGET], state.motors)
    moves = jnp.any(state.target_route != state.target_route[0])
    style = target_styles.style_at(state.target_styles, now, moves)
    point, going, crouch, speed = target_styles.target_command(
        style,
        state.style_timing[target_styles.segment(now)],
        now,
        target.position,
        state.target_route[state.target_next],
        state.target_route[jnp.maximum(state.target_next - 1, 0)],
    )
    target_intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(
        has_move_point=going, move_point=point, crouch=crouch, speed=speed
    )
    agents = state.motors.position
    known, known_present = _known_agents(state)
    present = jnp.ones(2, jnp.bool_)
    nowhere = jnp.zeros(3, jnp.float32)
    no_walk = jnp.bool_(False)
    held = _held_back(learner, applied, lag, state.dt)
    if state.weight_motion is not None:
        held = held._replace(walk=state.walk, motion=state.weight_motion)
    lowering: dict[str, Any] = {} if held.weapon_ready_at is None else {"wall_ahead": _wall_ahead(state, before)}
    if state.recoil is not None:
        lowering["kick_ahead"] = level0recoil.kick_before_shot(_recoil_table_of(state), state.recoil)
    if before.bipod_stance is not None:
        applied, bipod = _bipod_order(state, before, applied)
        lowering |= bipod
    lowering |= _sights_fields(state)
    if state.gun is not None:
        # No sprint while rounds of a burst are still to fire.
        lowering["gun_queued"] = state.gun["queue"][0] > 0
    model = _episode_hits(state)
    if state.recoil is not None and _melee_of(state) is None:
        # This step's bullets leave off the view by the weapon's spread, each with its own draw. The learner stands for
        # a puppet, whose bullets do not follow the aim punch.
        turns = level0recoil.rounds_off(
            _recoil_table_of(state),
            state.recoil,
            jax.random.fold_in(k_learner, 7),
            applied.crouch,
            jnp.linalg.norm(state.velocity),
            level0guns.ROUNDS_PER_STEP,
            _pellet_slots(model),
        )
        # The bot cannot answer the kick of a round before the next one of the same step leaves.
        between = level0recoil.kick_between(
            _recoil_table_of(state),
            _kick_key(key),
            level0guns.ROUNDS_PER_STEP,
            crouched=applied.crouch,
            prone=is_prone(learner),
            speed=jnp.linalg.norm(state.velocity),
            lean=0.0 if learner.lean is None else learner.lean,
            deployed=None if learner.bipod_stance is None else learner.bipod_stance >= 0,
            aimed=learner.sights,
            spent=stamina_spent(learner),
            holds=None if learner.gun is None else learner.gun.held,
        )
        turns = replace(turns, turn=turns.turn + between[np.asarray(turns.round)])
        held = held._replace(punch=turns.turn[0])
        lowering["turns"] = turns
    aim_table = None if held.gun is None else _recoil_table_of(state).aim
    learner = motor_step(
        held,
        _with_swing(state, applied),
        now,
        state.dt,
        known,
        known_present,
        nowhere,
        no_walk,
        k_learner,
        hits=model,
        # An ordered peek holds for the order's hold; without orders it holds for the motor's default.
        peek_hold=None if state.order is None else resolved_order(state)[0].primitive_hold,
        climbing=False if state.climb_link is None else state.climb_link[LEARNER] >= 0,
        body_fits=_body_fits(state, before),
        water=water.depth(jnp, state.water[state.map_id], agents[LEARNER]),
        lands_later=True,
        gun_table=aim_table,
        values=state.play_values,
        **_slows(state, LEARNER),
        **lowering,
        **_lean_room(state, before, applied),
    )
    if aim_table is not None and "turns" in lowering:
        # The rounds leave along the gun: beside the view, and the kicks before them turn it more than the view.
        beside = gunaim.rounds(aim_table, learner.gun, lowering["kick_ahead"] + between, **_beside_view(learner))
        away: Any = learner.landing
        away = away._replace(view=away.view + beside[0], directions=away.directions + beside[np.asarray(turns.round)])
        learner = learner._replace(landing=away)
    walk = learner.walk
    learner = learner._replace(tracking_lag=before.tracking_lag, walk=None, motion=None)
    target_hits, target_turns = None, None
    if state.target_gun is not None:
        # The target aims at the learner while it had a clear line to it, and holds the trigger: a new sighting is a
        # new aim target, so the motor holds its aim for the reaction time and draws one aim error.
        sees = state.target_sees & state.has_target
        target_intent = target_intent._replace(
            aim_at=jnp.where(sees, LEARNER, -1).astype(jnp.int32), fire=_target_fires(state)
        )
        target_hits = _target_hits(state, body_stance(learner, applied.crouch), before.yaw)
        # The target's rounds leave by the spread of its weapon. It has no recoil.
        target_turns = level0recoil.rounds_off(
            state.target_recoil_table,
            jax.tree.map(lambda a: a[0], level0recoil.initial(1)),
            jax.random.fold_in(k_target, 7),
            crouch,
            jnp.where(going, speed, 0.0),
            level0guns.ROUNDS_PER_STEP,
            _pellet_slots(target_hits),
        )
    target = motor_step(
        target,
        target_intent,
        now,
        state.dt,
        agents,
        present,
        nowhere,
        no_walk,
        k_target,
        hits=target_hits,
        turns=target_turns,
        body_fits=_body_fits(state, target),
        **_slows(state, TARGET),
        water=water.depth(jnp, state.water[state.map_id], agents[TARGET]),
        lands_later=True,
        values=state.play_values,
    )
    # Where each of the two looks as a ladder reads it (`climb_on_ladders`).
    owned = jnp.stack([view_owned(applied, known_present), view_owned(target_intent, present)])
    view = jnp.where(owned, jnp.stack([learner.yaw, target.yaw]), jnp.nan)
    return _Motion(key, history, applied, lag, before, learner, target, crouch, style, walk, view)


# Episodes whose nav ground is read at a time: each holds a points x areas x links table (256 x 256 x 21 x 2 on the
# biggest maps, about 10 MiB per episode per copy), so a group of 8 keeps a step or a draw at a few hundred MB.
NAV_GROUP: Final = 8
# The step reads the nav ground of all episodes at once when its temporary memory fits this budget, and a group at
# a time above it: the grouped loop costs about three times the step time at a training batch, so it is for the
# biggest maps only. The temporary memory is `NAV_BYTES_PER_LINK` for each bot x area x link (106 bytes measured
# on the compiled step at the biggest table sizes).
NAV_BUDGET_BYTES: Final = 4 * 2**30
NAV_BYTES_PER_LINK: Final = 112


def nav_read_is_grouped(batch: int, bots: int, areas: int, links: int) -> bool:
    """Whether a step of `batch` episodes with `bots` bots each reads the nav ground a group of episodes at a time:
    only when all episodes at once would not fit `NAV_BUDGET_BYTES` and the batch is more than one group. A
    function of static shapes, so a compiled step is deterministic."""
    return batch > NAV_GROUP and batch * bots * areas * links * NAV_BYTES_PER_LINK > NAV_BUDGET_BYTES


def _body_stances(motion: _Motion) -> list[jax.Array]:
    """The stances of the learner's and the target's body after the motor."""
    return [body_stance(motion.learner, motion.applied.crouch), body_stance(motion.target, motion.crouch)]


def _broken(state: Level0State) -> jax.Array:
    """Batch x D: which breakables of each episode's map are broken."""
    gone: jax.Array = jax.vmap(lambda m, taken: breakage.broken(state.breaking, m, taken))(
        state.map_id, state.breaking_taken
    )
    return gone


def _through_broken(  # noqa: PLR0917
    state: Level0State, field: tuple[Any, Any], starts: Any, ends: Any, heights: Any, whole: Any
) -> jax.Array:
    """Where the bots (rows of batch x bots) end their moves on the ground, with what broke out of their way
    (`breakage.move`). `field` is the packed field and the origin of each episode's map, `whole` where they end when
    everything is whole."""
    if state.breaking is None:
        return jnp.asarray(whole)
    bots = len(starts) // len(state.map_id)

    def one(m: Any, gone: Any, corner: Any, start: Any, end: Any, height: Any, whole: Any) -> Any:  # noqa: PLR0917
        return breakage.move(state.breaking, m, gone, (field[0], corner), start, end, height, whole)

    per_bot = (jnp.repeat(a, bots, axis=0) for a in (state.map_id, _broken(state), field[1]))
    moved: jax.Array = jax.vmap(one)(*per_bot, starts, ends, heights, whole)
    return moved


def _ground_batch(state: Level0State, motion: _Motion, targets: bool = True) -> tuple[jax.Array, jax.Array]:
    """Where the bots of every episode (batch x 2 x 3: learner, target) end the step: `grounded` for each, with
    the hull's split move run only for the bots a wall blocked (`wallslide.moves`), and the learner and the
    target, enemies, blocking each other with `Level0Config.bot_collision` (`hullfield.players_move`). Without
    `targets` (no episode of the batch has one), only the learners move and every parked target stays where it is.
    Also the floor each bot falls against (batch x 2, for `_falls`): with `falling` and `bot_collision`, the one
    `hullfield.players_fall` tested it at; otherwise the height of its place."""
    batch = motion.learner.position.shape[0]
    bots = 2 if targets else 1
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]][:bots], axis=1).reshape(-1, 3)
    ends = jnp.stack([motion.learner.position, motion.target.position][:bots], axis=1).reshape(-1, 3)
    stances = jnp.stack(_body_stances(motion)[:bots], axis=1).reshape(-1)
    heights = jnp.asarray(hullfield.STANCE_HEIGHTS, jnp.float32)[stances]

    heights_table, origin = state.hull_heights, state.hull_origin
    if state.passage is not None:
        heights_table, origin = state.passage.heights, state.passage.origin[state.map_id]

    def world(starts: jax.Array, ends: jax.Array) -> jax.Array:
        hull = wallslide.moves(
            heights_table,
            None,
            jnp.repeat(state.map_id, bots),
            jnp.repeat(origin, bots, axis=0),
            starts.reshape(-1, 3),
            ends.reshape(-1, 3),
            heights,
            jnp.repeat(state.has_hull & ~_over(state), bots),
        )
        ways = (starts.reshape(-1, 3), ends.reshape(-1, 3))
        hull = _through_broken(state, (heights_table, origin), *ways, heights, hull).reshape(batch, bots, 3)

        def with_nav() -> jax.Array:
            # `on_ground` builds an area x link array for every bot; all episodes at once that is batch x bots x
            # areas x links, so a group of episodes at a time keeps it bounded.
            def episode(index: jax.Array) -> jax.Array:
                ep = episode_leaves(lambda a: a[index], state)
                return jax.vmap(lambda p: on_ground(ep, p))(ends[index])

            # A batch whose table fits the budget needs no loop: a device loop costs host round trips every step.
            areas, links = state.links.shape[-2:]
            grouped = nav_read_is_grouped(batch, bots, areas, links)
            logger.info("nav ground read for %d episodes: %s", batch, "in groups" if grouped else "all at once")
            if grouped:
                nav = jax.lax.map(episode, jnp.arange(batch), batch_size=NAV_GROUP)
            else:
                nav = jax.vmap(episode)(jnp.arange(batch))
            return jnp.where(state.has_hull[:, None, None], hull, nav)

        if state.motors.airborne_jump is not None:
            # A bot in the air flies: no step up, and walls and roofs at the height of its feet.
            flies = _in_air(state, motion)[:, :bots].reshape(-1)
            air = jax.lax.cond(jnp.any(flies), lambda: _flight(state, motion, *ways, bots), lambda: _no_flight(ways[0]))
            place = jnp.concatenate([air.position[:, :2], air.floor[:, None]], axis=1)
            hull = jnp.where(flies[:, None], place, hull.reshape(-1, 3)).reshape(batch, bots, 3)

        # The nav ground reads every link of the episode's map for each bot, the largest part of a step's memory
        # traffic, and a batch on regions with a mesh throws all of it away: run it only when an episode needs it.
        moved: jax.Array = jax.lax.cond(jnp.all(state.has_hull), lambda: hull, with_nav)
        return moved

    if targets and state.bot_collision is not None:
        # The learner and the target are enemies, so each blocks the other while the target is there.
        players = (
            starts.reshape(batch, bots, 3),
            ends.reshape(batch, bots, 3),
            heights.reshape(batch, bots),
            jnp.broadcast_to(jnp.arange(bots), (batch, bots)),
            jnp.stack([state.bot_collision, state.has_target & state.bot_collision], axis=1),
        )
        if state.fall_speed is None:
            result = hullfield.players_move(*players, world=world)
            floors = result[..., 2]
        else:
            speed = state.fall_speed
            if state.motors.airborne_jump is not None:
                speed = jnp.where(_take_offs(state, motion), -jumping.TAKE_OFF_SPEED, speed)

            def air_height(i: int, z: jax.Array, floor: jax.Array) -> jax.Array:
                dt = state.dt[:, None]
                if state.motors.airborne_jump is not None:
                    return jumping.air_step(z, speed[:, i, None], floor, jnp.inf, False, dt)[0]
                return hullfield.fall_step(z, speed[:, i, None], floor, dt)[0]

            result, floors = hullfield.players_fall(
                *players, world=world, air_height=air_height, falls=~_grounded(state, None)
            )
    else:
        result = world(starts.reshape(batch, bots, 3), ends.reshape(batch, bots, 3))
        floors = result[..., 2]
    if not targets:
        result = jnp.concatenate([result, state.motors.position[:, TARGET][:, None]], axis=1)
        floors = result[..., 2]
    return result, floors


def _bad_gun_seconds(state: Level0State, gun: dict[str, Any], reload: Any, before_clip: Any, before_kind: Any) -> Any:
    """The avoidable bad gun timing of a step, in seconds: a reload begun with rounds in the clip throws away the
    firing time of those rounds; a step that starts empty with no reload begun is dry. The reload that follows a
    clip emptied by firing is not counted: a bot that keeps hitting a target that does not die must make it."""
    tactical = reload & (before_kind == 0) & (before_clip > 0) & (gun["kind"][0] != 0) & (gun["clip"][0] > 0)
    dry = (before_clip == 0) & (before_kind == 0) & (gun["kind"][0] == 0)
    if "out" in state.gun:
        # A launcher with no round left, or one put away, cannot be fired: that is not bad timing.
        spare = level0guns.observe(_gun_table(state), state.gun)[2] > 0
        dry = dry & spare & state.gun["out"][0]
    return (
        jnp.where(tactical, before_clip * _gun_table(state).cycle[gun["kit"][0]], 0.0)
        + jnp.where(dry, state.dt, 0.0)
        + jnp.where(_needless_reload(state, gun, before_clip), state.dt, 0.0)
    )


def _needless_reload(state: Level0State, gun: dict[str, Any], before_clip: Any) -> Any:
    """Whether the gun spends this step in a tactical reload that began with more than `NEEDLESS_RELOAD_SHARE` of
    the magazine in the clip. Rounds in the clip do not change during a tactical reload, so the clip before the step
    is the clip the reload began with. The rounds a reload throws away are charged once at its start; this adds the
    seconds the gun cannot fire for it, so that holding reload in sight never beats firing."""
    full = _gun_table(state).magazine[gun["kit"][0]]
    return (gun["kind"][0] == jaxguns.TACTICAL) & (before_clip > NEEDLESS_RELOAD_SHARE * full)


def _after_hits(state: Level0State, hit: Any, lost: Any) -> tuple[Any, Any, Any]:
    """The target's health, whether it is still there and the health removed this step, after the learner's rounds
    that `hit` it and take `lost` together; all three are unchanged (and the last None) without target health."""
    health = state.target_health
    if health is None:
        return None, state.has_target, None
    taken = jnp.where(hit, lost, 0.0)
    return health - taken, state.has_target & (health - taken > 0.0), jnp.minimum(taken, jnp.maximum(health, 0.0))


def ordered_pace(state: Level0State) -> Any:
    """The speed the episode's goal is placed for: that of the order's stance and gait, else `RUN_SPEED`."""
    return RUN_SPEED if state.order is None else level0order.ordered_speed(state.order)


def goal_distance(state: Level0State) -> Any:
    """The route length from the start to the goal (the goal lies this far along the route): what the episode's
    seconds cover at the goal's share of the pace, so an obedient bot can reach it. An easy episode's goal lies nearer
    (`EASY_GOAL`)."""
    near = 1.0 if state.easy is None else jnp.where(state.easy, EASY_GOAL, 1.0)
    return ordered_pace(state) * state.steps * state.dt * GOAL_FRACTION * near


def ideal_seconds(state: Level0State) -> Any:
    """The seconds a bot needs to come within `REACH_RADIUS` of the goal at the speed of its order's stance and
    gait (the path to the goal less the radius, over the pace, at least one step); None without an order. Arrival
    counts at the radius, so a bot that goes exactly as ordered takes this long. The path is the current order's
    leg (`Level0State.leg_distance`): with a follow-up, each order is graded from where it was given."""
    if state.order is None:
        return None
    distance = goal_distance(state)
    if state.leg_distance is not None:
        # NaN: an episode with one order, whose leg is the whole route to the goal.
        distance = jnp.where(jnp.isnan(state.leg_distance), distance, state.leg_distance)
    return jnp.maximum(distance - REACH_RADIUS, ordered_pace(state) * state.dt) / ordered_pace(state)


class _FollowUp(NamedTuple):
    """One step's follow-up order (`_follow_up`): whether one is still to come before this step's arrival counts
    (`pending`), and the goal, follow-up, leg start and leg length the episode has after the step."""

    pending: Any
    goal: Any
    follow_up: Any
    leg_start: Any
    leg_distance: Any


def _follow_up(state: Level0State, near: Any, time: Any, position: Any, route_at: Any) -> _FollowUp:
    """The follow-up order of one episode this step. An on-arrival follow-up is given when the bot reaches its first
    goal or goes past it (`route_at`, the route place of the bot's area, lies at or beyond the first goal along the
    route), a mid-route one at its drawn time or on that arrival, whichever comes first. Giving it moves the goal to
    the follow-up goal and starts a new leg: its time counts from now, over the route left from the bot to the goal
    (from the first goal on arrival, else from the route point nearest the bot)."""
    if state.follow_up is None:
        return _FollowUp(jnp.bool_(False), state.goal, None, None, None)
    pending = state.follow_up != FOLLOW_NONE
    # A bot that cuts a bend or drops past its first goal never comes within reach of it; without this the
    # follow-up never comes and the last goal can never be reached. Until it is given, `leg_distance` is the
    # first goal's distance along the route.
    arrived = near if route_at is None else near | (state.route_arc[route_at] >= state.leg_distance)
    give = pending & (arrived | ((state.follow_up == FOLLOW_MID_ROUTE) & (time >= state.follow_time)))
    total = jnp.minimum(goal_distance(state), state.route_arc[-1])
    nearest = state.route_arc[jnp.argmin(jnp.linalg.norm(state.route - position, axis=-1))]
    covered = jnp.where(arrived, state.leg_distance, jnp.minimum(nearest, state.leg_distance))
    return _FollowUp(
        pending,
        jnp.where(give, state.follow_goal, state.goal),
        jnp.where(give, FOLLOW_NONE, state.follow_up),
        jnp.where(give, time, state.leg_start),
        jnp.where(give, jnp.maximum(total - covered, 0.0), state.leg_distance),
    )


# The seconds a turn onto an ordered point may take: the exam's limit, and what the `time` term grades a turn against.
# A half turn at the standing turn limit takes less than a second. A first value.
TURN_SECONDS: Final = 1.5


def view_on_point(motor: MotorState, point: Any) -> Any:
    """Whether the view of a bot is within the angle that a hit box at `point` covers (`jaxmotor.hit_box_offset`), the
    angle that would hit a target there."""
    yaw, pitch = look_at(motor.position, point)
    distance = jnp.linalg.norm(point - motor.position)
    return hit_box_offset(_wrap(yaw - motor.yaw), pitch - motor.pitch, distance) <= 1.0


def _time_paid(state: Level0State) -> Any:
    """The `time` cost of a step before its weight's sign: with an order, the weight times the step as a share of
    `ideal_seconds` (of `TURN_SECONDS` for a turn order), so a bot that takes exactly the ideal time pays the weight
    once (a ratio of 1). Without one,
    the weight times the episode's urgency (when it has one) times the step's seconds, in that order."""
    ideal = ideal_seconds(state)
    if ideal is not None:
        ideal = jnp.where(state.turns, TURN_SECONDS, ideal)
        return state.weights[3] * state.dt / ideal
    if state.urgency is None:
        return state.weights[3] * state.dt
    return (state.weights[3] * state.urgency) * state.dt


def _path_paid(state: Level0State, path_error: Any) -> Any:
    """What the path term has charged the episode once this step is paid (a positive sum)."""
    return state.path_paid + state.weights[0] * state.dt * path_error


def _path_reward(state: Level0State, path_error: Any, reached_now: Any) -> Any:
    """The path term of a step. The charges of an episode that ends at its goal are paid back on the step it gets
    there, so path error never makes reaching the goal cost more than missing it."""
    paid = _path_paid(state, path_error)
    return state.path_paid - paid + jnp.where(reached_now & state.ends_at_goal, paid, 0.0)


def _shot_cost(state: Level0State, fired: Any) -> Any:
    """The rounds the `shot` term charges: all of them, but with an order only those fired while it says fire = no
    (under fire = yes accuracy is paid through `hit`)."""
    if state.order is None:
        return fired
    return jnp.where(state.order.fire, 0.0, fired)


def _picks_up(state: Level0State, learner: MotorState, use: Any, time: Any) -> Any:
    """Whether the bot picks up the ordered item this step: it presses `use` (`level0order.with_use`: only while the
    order after the conflict rows asks for a pickup), the item is not yet taken, the step ends within the
    search limit, and the game's use search from the bot's eye along its view finds the item (`jaxdrops._use_search`,
    the use search of `pickup_tick`) with no wall, glass or grate before it. Always False without `orders`."""
    if state.picked is None or use is None:
        return jnp.bool_(False)
    order = resolved_order(state)[0]
    item = jaxdrops.ItemTables(
        kind=jnp.full(1, jaxdrops.GRENADE, jnp.int32),
        pos=jnp.asarray(order.pickup_point, jnp.float32)[None],
        gun=jnp.zeros(1, jnp.int32),
        rounds=jnp.zeros(1, jnp.int32),
        count=jnp.ones(1, jnp.int32),
        grenade_kind=jnp.zeros(1, jnp.int32),
    )
    yaw, pitch = jnp.radians(learner.yaw), jnp.radians(learner.pitch)
    view = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
    eye = learner.position + jnp.array([0.0, 0.0, 1.0]) * eye_height(learner)
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    clear = ~state.has_hull | jaxdrops.hand_reaches(grid, eye[None], item)[0]
    found = jaxdrops._use_search(item, eye, view, clear)[0][0]
    return use & ~state.picked & (time <= state.pickup_search + SLACK) & found


def _unfired(gun: dict[str, Any], rounds: Any, unlimited: Any) -> dict[str, Any]:
    """`gun` (its state after a step) with the last `rounds` rounds of the step still in it: its shooter died first. A
    gun that never runs dry (`unlimited`) is full anyway."""
    kept = jnp.where(unlimited, 0, rounds)
    return {
        **gun,
        "clip": gun["clip"] + kept.astype(gun["clip"].dtype),
        "estimate": gun["estimate"] + kept.astype(gun["estimate"].dtype),
        "shots": gun["shots"] - rounds.astype(gun["shots"].dtype),
    }


def with_empty_second_place(state: Level0State) -> Level0State:
    """`state`, whose bots carry one gun, with an empty place for a second one and no switch order, so that it stacks in
    one batch with a stage that orders switches (`mapgen.sim.rehearsal`)."""
    count = state.step.shape[0]
    own = state.drawn_gun_table
    both, gun = jax.vmap(level0weapons.with_second)(own, own, state.gun, jnp.zeros(count, jnp.bool_))

    def twice(field: Any) -> Any:
        return jax.tree.map(lambda a: jnp.stack([a, a], axis=1), field)

    return state._replace(
        gun=gun,
        drawn_gun_table=both,
        drawn_recoil_table=twice(state.drawn_recoil_table),
        guns_ammo=twice(state.loadout_ammo),
        guns_vectors=twice(state.loadout_weapon),
        switch_times=jnp.full((count, 2), jnp.inf, jnp.float32),
    )


def passive_target(state: Level0State, armed: Level0State) -> Level0State:
    """`state`, whose target never fires, with the target gun fields of `armed`, so that the two stack in one batch
    (`mapgen.sim.rehearsal`). The gun it gets reaches no distance, and a target with such a gun neither turns to the bot
    nor fires (`_target_round`)."""
    count = state.step.shape[0]

    def rows(field: Any) -> Any:
        return jax.tree.map(lambda a: jnp.broadcast_to(a[:1], (count, *a.shape[1:])), field)

    table = rows(armed.target_gun_table)
    return state._replace(
        target_gun=rows(armed.target_gun),
        target_recoil_table=rows(armed.target_recoil_table),
        target_gun_table=table._replace(cutoff=jnp.zeros_like(table.cutoff)),
        target_hit_model=armed.target_hit_model,
        target_sees=jnp.zeros(count, jnp.bool_),
        slowed=jnp.ones((count, 2), jnp.float32) if state.slowed is None else state.slowed,
    )


def _last_group(groups: Any) -> Any:
    """The hit group of the last of a step's rounds that hit (`groups`, R: under 0 for a round that did not); -1 for
    none."""
    at = jnp.where(groups >= 0, jnp.arange(len(groups)), -1)
    return jnp.where(jnp.max(at) >= 0, groups[jnp.argmax(at)], -1.0)


def _after_bullets(state: Level0State, hits: Any, landing: Any, struck: Any) -> Any:
    """The hit factors of the top speed (`Level0State.slowed`) after the step's rounds: the learner's rounds that
    `hits` (R) says hit the target, in the groups of `landing`, and the target's last round that hit the learner, in
    group `struck` (None: it has no gun). A melee hit slows nobody."""
    if state.slowed is None:
        return None
    none = jnp.float32(-1.0)
    given = none
    if landing is not None and _melee_of(state) is None:
        given = _last_group(jnp.where(hits, jnp.atleast_2d(landing)[:, 0], none))
    return speedfactors.after_hit(
        state.slowed, jnp.stack([none if struck is None else struck, given]), state.play_values
    )


def _bipod_of_gun(before: MotorState, learner: MotorState, end: Any) -> dict[str, Any]:
    """What `level0guns.tick` reads of the learner's bipod: whether it is down, whether it changed in this step, and how
    long after the step's end (`end`) it is at rest."""
    if learner.bipod_stance is None:
        return {}
    down = learner.bipod_stance >= 0
    left = 0.0 if learner.bipod_ready_at is None else jnp.maximum(learner.bipod_ready_at - end, 0.0)
    return {"bipod_down": down, "bipod_changed": down != (before.bipod_stance >= 0), "bipod_left": left}


def _on_ladder(state: Level0State, bot: int) -> Any:
    """Whether the move type of `bot` is the ladder's at the start of this step (None: no ladders)."""
    if state.climb_link is None:
        return None
    ends = state.ladder_ends[state.map_id].reshape(-1, 2, 3)
    return on_the_ladder(ends, state.climb_link[bot], state.climb_time[bot], state.dt)


def _target_round(state: Level0State, target: MotorState, key: jax.Array, exposed: Any, distance: Any) -> Any:
    """The target's gun after this step and the rounds it fires (None without `target_fires`). A round that lands takes
    its damage."""
    if state.target_gun is None:
        return None
    gun, shots = level0guns.tick(
        state.target_gun_table,
        state.target_gun,
        unlimited=jnp.bool_(True),
        firing=_target_fires(state),
        reload=jnp.bool_(False),
        key=jax.random.fold_in(key, 11),
        on_ladder=_on_ladder(state, TARGET),
    )
    reach = state.target_gun_table.cutoff[gun["kit"][0]]
    on_target, lost = _landed(target, shots)
    takes = jnp.where(exposed & (distance <= reach), lost, 0.0)
    group = jnp.atleast_2d(target.landing)[:, 0]
    # The game scales the damage of a bot after it has punched the view.
    hit = jnp.where(on_target & exposed & (distance <= reach), group, -1.0)
    return _TargetRounds(gun, shots, takes * state.bot_scale, viewpunch.hit_pitch(group, takes), hit)


# The slack on the time in sight of a peek: one level-0 step on the way out and one on the way back.
WATCH_SLACK: Final = 0.1


def peek_seconds(speed: Any, crouch: Any) -> Any:
    """The seconds a peek takes from cover to the end of its sidestep (`PEEK_OFFSET` units) at an ordered speed and
    stance: a primitive goes at the run speed at most."""
    return PEEK_OFFSET / jnp.maximum(jnp.minimum(limit_speed(speed, crouch), RUN_SPEED), 1.0)


def _carries_out(state: Level0State, clear: Any) -> tuple[Any, Any]:
    """The seconds the watch point has now been in sight without a break, and whether the bot carries out its order in
    this step. `clear` is whether an eye at the watch point and the bot's eye see each other. The watch point is the
    target's place: the target of a peek or a pie corner stands there and never moves.

    - A peek is carried out in the step the bot is back in cover, when it had the watch point in sight for the whole
      ordered hold, and for no longer than the hold and the way out and back take.
    - A pie corner ends at the opening and has no way back: it is carried out once the watch point has been in sight for
      the ordered hold.

    It grades what came of the order, not the keys: a bot that walks out and back in time carries out a peek too."""
    order = state.order
    watched = jnp.where(clear, state.watched + state.dt, 0.0)
    held = order.primitive_hold - state.dt / 2.0
    longest = order.primitive_hold + 2.0 * (peek_seconds(order.speed, order.crouch) + WATCH_SLACK)
    peek = (order.primitive == PEEK) & ~clear & (state.watched >= held) & (state.watched <= longest)
    pie = (order.primitive == PIE_CORNER) & (watched >= held)
    return watched, peek | pie


def _play_step(  # noqa: PLR0915, PLR0917 - the pieces of one step
    state: Level0State,
    motion: _Motion,
    positions: jax.Array,
    seen: jax.Array,
    targets: jax.Array,
    fall_health: jax.Array,
    landed: jax.Array,
) -> tuple[Level0State, Observation, Any, Any, StepInfo]:
    key, history, applied, lag, before, learner, target, _, style, walk, _ = motion
    now = state.time
    # Nothing walks through a wall: the hull moves against the mesh, or onto the nav ground without one.
    learner_wanted, target_wanted = learner.position, target.position
    learner = learner._replace(position=positions[0])
    target = target._replace(position=positions[1])
    learner, target = _met(state, motion, learner, target)
    velocity = (learner.position - before.position) / state.dt
    view_rate = jnp.stack([_wrap(learner.yaw - before.yaw), learner.pitch - before.pitch]) / state.dt
    last = state.route.shape[0] - 1
    reach = REACHED if walk is None else REACHED_WALKING
    reached = waypoint_reached(state, learner.position, learner_wanted, state.route[state.progress], reach)
    progress = jnp.where(reached, jnp.minimum(state.progress + 1, last), state.progress)
    target_reached = waypoint_reached(state, target.position, target_wanted, state.target_route[state.target_next])
    target_next = jnp.where(target_reached, jnp.minimum(state.target_next + 1, last), state.target_next)
    time = now + state.dt
    path_error = jnp.linalg.norm(
        learner.position - _route_point(state.route, state.route_arc, ordered_pace(state) * time)
    )
    # A leaning learner shoots from its leaned shot start and shows its leaned head.
    shot, head = leaned_points(learner)
    area = area_of(state, shot)
    visible = state.visible[state.map_id, area, area_of(state, target.position)]
    gun, aimed = state.gun, learner
    # A lowered weapon fires no round: the gun reads the same ready time as the motor (None without the switch).
    ready_at = learner.weapon_ready_at
    shots: Any = None
    wasted: Any = None
    charged: Any = None
    if gun is not None:
        before_clip, before_kind = gun["clip"][0], gun["kind"][0]
        reload = applied.reload if state.order is None else applied.reload | resolved_order(state)[0].reload
        switching = ordered_switch(state)
        if switching is not None:
            # A reload asked for with the switch was for the gun that goes away.
            reload = reload & ~switching
        kick_key = _kick_key(key)
        key, k_gun = jax.random.split(key)
        burst, semi = level0order.fire_flags(applied.fire_mode)
        gun, shots = level0guns.tick(
            _gun_table(state),
            gun,
            unlimited=state.gun_unlimited,
            firing=applied.fire if ready_at is None else applied.fire & (ready_at <= now + state.dt + SLACK),
            # The reload is the order's (a scripted test policy may still ask with its intent).
            reload=reload,
            key=k_gun,
            switch=applied.switch,
            burst=burst,
            semi=semi,
            next_gun=switching,
            aim_held=False if applied.sights is None else applied.sights,
            count_error=state.habits["ammo_error"],
            on_ladder=_on_ladder(state, LEARNER),
            **_bipod_of_gun(before, learner, now + state.dt),
        )
        recoil, kick = level0recoil.after_shots(
            _recoil_table_of(state._replace(gun=gun)),
            state.recoil,
            shots,
            kick_key,
            state.dt,
            crouched=applied.crouch,
            prone=is_prone(learner),
            # The engine reads the length of the 3D velocity the player has when the round leaves.
            speed=jnp.linalg.norm(velocity, axis=-1),
            lean=0.0 if learner.lean is None else learner.lean,
            deployed=None if learner.bipod_stance is None else learner.bipod_stance >= 0,
            aimed=learner.sights,
            spent=stamina_spent(learner),
            holds=None if learner.gun is None else learner.gun.held,
            # The gun counts this step's time from its start.
            first=jnp.maximum(gun["shot_at"][0], 0.0),
        )
        kicked_yaw, kicked_pitch = clamp_view(learner.yaw + kick[0], learner.pitch + kick[1])
        learner = learner._replace(yaw=kicked_yaw, pitch=kicked_pitch)
        if learner.gun is not None:
            in_hand = _recoil_table_of(state._replace(gun=gun)).aim
            learner = learner._replace(gun=gunaim.kicked(in_hand, learner.gun, kick, **_beside_view(learner)))
        if switching is not None:
            # The step of a switch counts the rounds of the gun in hand after it.
            before_clip = jnp.where(switching, gun["clip"][0], before_clip)
        wasted = _bad_gun_seconds(state, gun, reload, before_clip, before_kind)
        # The reward charges a needless reload's seconds `NEEDLESS_RELOAD_WEIGHT` times over; they are in `wasted` once.
        charged = wasted + (NEEDLESS_RELOAD_WEIGHT - 1.0) * jnp.where(
            _needless_reload(state, gun, before_clip), state.dt, 0.0
        )
    # The target's eye must have a clear line to the learner's eye, whatever the stance switches, so a bot behind cover
    # in a seen area is not hit. On a map without a sight field the area table decides.
    up = jnp.array([0.0, 0.0, 1.0])
    grid = (state.sight_solid, state.sight_origin, state.map_id)
    # `targets` is the batch-wide flag (not mapped by the episode map), so the branch stays a real branch and a
    # step with no target in any episode traces no eye line.
    target_clear = jax.lax.cond(
        targets,
        lambda: sight_clear(grid, target.position + up * EYE_HEIGHT, head + up * eye_height(learner)),
        lambda: jnp.zeros((), jnp.bool_),
    )
    target_clear |= _past_boards(
        state, target.position + up * EYE_HEIGHT, head + up * eye_height(learner), state.has_target
    )
    in_sight = state.has_target & jnp.where(state.has_hull, target_clear, visible)
    # Where the map has a field, that field decides what is in the way of a round (`_through`).
    reachable = state.has_target & (visible | state.has_hull)
    # Every round that the gun fired in the step lands on its own.
    on_target, lost = _landed(learner, 1 if shots is None else shots)
    hits = on_target & reachable
    if gun is not None:
        # A bullet past the gun's `maxrange` does nothing, also where no hit model lands the round.
        hits = hits & (jnp.linalg.norm(target.position - shot) <= _gun_table(state).cutoff[gun["kit"][0]])
    counted = now >= learner.reaction_time
    # The learner's waypoint moves on only near an area centre (`waypoint_reached`), which its move points miss.
    route_at = None
    if state.route_at is not None:
        route_at = route_index(episode_centers(state), state.area_count, state.route, state.route_at, learner.position)
    # Arrival is outcome only: the bot is within reach of the goal, by whatever path it took.
    near = within_reach(learner.position, state.goal)
    follow = _follow_up(state, near, time, learner.position, route_at)
    # Reaching a goal with a follow-up still to come issues the follow-up and nothing else.
    near = near & ~follow.pending
    if state.turns is not None:
        near = jnp.where(state.turns, view_on_point(learner, state.order.aim_point), near)
    reached_now = near & ~state.reached
    by_area = seen_from(state, area_of(state, target.position), head)
    clear = jnp.where(state.has_hull, target_clear, by_area)
    exposed = state.has_target & clear
    enemy = _target_round(state, target, key, exposed, jnp.linalg.norm(learner.position - target.position))
    taken: Any = None
    struck, struck_group = jnp.float32(jnp.nan), None
    if enemy is not None and gun is not None:
        # The learner and the target fire in the order of their rounds, and the dead fire no more.
        mine, theirs = _in_order(state, jnp.where(hits, lost, 0.0), shots, gun, enemy)
        hits, on_target = hits & mine, on_target & mine
        gun = _unfired(gun, shots - jnp.sum(mine), state.gun_unlimited)
        shots = jnp.sum(mine).astype(shots.dtype)
        left = jnp.maximum(hullfield.FALL_FULL_HEALTH - state.fall_lost[LEARNER], 0.0)
        taken = jnp.minimum(jnp.sum(jnp.where(theirs, enemy.takes, 0.0)), left)
        struck = viewpunch.strongest(*jnp.where(theirs, enemy.punches, jnp.nan))
        struck_group = _last_group(jnp.where(theirs, enemy.groups, -1.0))
    hit = jnp.any(hits)
    learner = learner._replace(fired=jnp.any(on_target))
    target_health, has_target, removed = _after_hits(state, hit, jnp.sum(jnp.where(hits, lost, 0.0)))
    # The hit term pays the hit count; with target health it pays the health removed, as a share of a full health.
    paid = hit.astype(jnp.float32) if target_health is None else removed / bullet_damage.FULL_HEALTH
    rounds = (applied.fire if shots is None else shots).astype(jnp.float32)
    against, disobeyed = jnp.bool_(False), None
    watched = carried_out = None
    if state.order is not None:
        # A hit against an order not to fire is no outcome of the order. The first round fired against it is.
        allowed = jnp.asarray(resolved_order(state)[0].fire)
        paid = jnp.where(allowed, paid, 0.0)
        against = ~allowed & (rounds > 0)
        disobeyed = state.disobeyed | against
        against = against & ~state.disobeyed
        watched, does_now = _carries_out(state, clear)
        carried_out = state.carried_out | does_now
    reached_turn = jnp.bool_(False) if state.turns is None else state.turns
    reward = (
        _path_reward(state, path_error, reached_now)
        + state.weights[1] * paid
        + jnp.where(reached_turn, state.weights[11], state.weights[2]) * reached_now.astype(jnp.float32)
        - _time_paid(state) * (~state.reached).astype(jnp.float32)
        - state.weights[4] * fall_health / hullfield.FALL_FULL_HEALTH
        - state.weights[5] * state.dt * exposed.astype(jnp.float32)
        - state.weights[6]
        * _shot_cost(state, (applied.fire if shots is None else shots).astype(jnp.float32))
        * (~hit).astype(jnp.float32)
        - state.weights[8] * (applied.fire if shots is None else shots).astype(jnp.float32) * (~hit).astype(jnp.float32)
        + state.weights[9] * _picks_up(state, learner, applied.use, time).astype(jnp.float32)
    )
    if state.order is not None:
        reward = reward - state.weights[12] * against.astype(jnp.float32)
        reward = reward + state.weights[13] * (carried_out & ~state.carried_out).astype(jnp.float32)
    if taken is not None:
        reward = reward - state.weights[10] * taken / hullfield.FALL_FULL_HEALTH
    if shots is not None:
        reward = reward - state.weights[7] * jnp.where(seen, charged, 0.0).astype(jnp.float32)
    new = state._replace(
        key=key,
        step=state.step + 1,
        time=time,
        # The landing is read this step only; the stored motors keep the shape they had at reset.
        motors=jax.tree.map(
            lambda a, b: jnp.stack([a, b]),
            learner._replace(landing=None),
            target._replace(landing=None, fired=jnp.any(target.fired)),
        ),
        progress=progress,
        order=_route_ordered(
            state._replace(goal=follow.goal, follow_up=follow.follow_up, leg_distance=follow.leg_distance),
            progress,
            route_at,
            learner.position,
        ),
        order_before=None if state.order_late is None else state.order,
        route_at=route_at,
        target_next=target_next,
        history=history,
        lag=lag,
        reached=state.reached | near,
        path_paid=_path_paid(state, path_error),
        goal=follow.goal,
        follow_up=follow.follow_up,
        leg_start=follow.leg_start,
        leg_distance=follow.leg_distance,
        velocity=velocity,
        walk=None
        if walk is None
        else weightmotion.held_back(walk, before.position, learner_wanted, learner.position, state.dt),
        view_rate=view_rate.astype(jnp.float32),
        gun=gun,
        recoil=recoil if gun is not None else None,
        loadout_ammo=state.loadout_ammo if state.guns_ammo is None else state.guns_ammo[gun["kit"][0]],
        loadout_weapon=state.loadout_weapon if state.guns_ammo is None else state.guns_vectors[gun["kit"][0]],
        target_health=target_health,
        has_target=has_target,
        target_gun=None if enemy is None else enemy.gun,
        slowed=_after_bullets(state, hits, learner.landing, struck_group),
        # A gun that reaches no distance is a passive target's (`passive_target`).
        target_sees=None
        if taken is None or enemy is None
        else exposed & (state.target_gun_table.cutoff[enemy.gun["kit"][0]] > 0.0),
        picked=None if state.picked is None else state.picked | _picks_up(state, learner, applied.use, time),
        disobeyed=disobeyed,
        breaking_taken=_after_shots(state, aimed, target, applied.fire if shots is None else shots, enemy),
        view_punch=None
        if state.view_punch is None
        else viewpunch.step(
            state.view_punch,
            state.dt,
            landed=landed,
            side=jax.random.uniform(jax.random.fold_in(key, 13), minval=-1.0, maxval=1.0),
            struck=struck,
            values=state.play_values,
            **_jump_punch(motion),
        ),
        watched=watched,
        carried_out=carried_out,
    )
    new = _remember(new, seen)
    return (
        new,
        _observe(new, False),
        reward,
        new.step >= new.steps,
        StepInfo(
            path_error,
            hit,
            counted,
            new.reached,
            fall_health > 0.0,
            exposed,
            state.map_id,
            style,
            seen,
            jnp.bool_(False),
            shots,
            None if shots is None else jnp.where(seen, wasted, 0.0).astype(jnp.float32),
            None if target_health is None else removed,
            None if target_health is None else target_health <= 0.0,
            None if target_health is None else (applied.fire if shots is None else shots).astype(jnp.float32),
            (applied.fire if shots is None else shots).astype(jnp.float32),
            in_sight,
            reloading=None if gun is None else (gun["kind"][0] != 0) & in_sight,
            order_fire=None if state.order is None else resolved_order(state)[0].fire,
            lowered=None if state.order is None or ready_at is None else ready_at > now + state.dt + SLACK,
            speed=None if state.order is None else jnp.linalg.norm(velocity[:2]),
            reload_asked=None if gun is None or state.order is None else resolved_order(state)[0].reload,
            reload_running=None if gun is None else gun["kind"][0] != 0,
            taken=taken,
            carried_out=carried_out,
            launcher_kind=state.launcher_kind,
            launcher_range=None if state.launcher_kind is None else jnp.linalg.norm(shot - target.position),
            fall_health=fall_health,
            jumped=None if before.airborne_jump is None else motion.learner.airborne_jump & ~before.airborne_jump,
            hand=None if gun is None or state.switch_times is None else gun["hand"][0],
        ),
    )


def _jump_punch(motion: _Motion) -> dict[str, Any]:
    """What a jump of the learner adds to its view punch (`viewpunch.step`): the take-off, and the steeper landing."""
    after = motion.learner.airborne_jump
    if after is None:
        return {}
    takes_off = after & ~motion.before.airborne_jump
    return {"jumped": after, "added": jnp.where(takes_off, jnp.asarray(jumping.TAKE_OFF_PUNCH, jnp.float32), 0.0)}


def _after_shots(state: Level0State, learner: MotorState, target: MotorState, shots: Any, enemy: Any) -> Any:
    """The damage that the breakables of the map have taken after the rounds of the step (None where nothing breaks):
    those on the view of a bot that fires, up to the first wall. `learner` and `target` are the bots before the kick of
    these rounds; what the rounds leave off the view by their spread is left out."""
    if state.breaking is None:
        return None
    table, m = state.breaking, state.map_id

    def met(taken: Any, shooter: MotorState, fires: Any, reach: Any, cause: str) -> Any:
        beside = jnp.zeros(2, jnp.float32) if shooter.gun is None else shooter.gun.off
        yaw, pitch = jnp.radians(shooter.yaw + beside[0]), jnp.radians(shooter.pitch + beside[1])
        ahead = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
        start = leaned_points(shooter)[0] + jnp.array([0.0, 0.0, 1.0]) * eye_height(shooter)
        fires = fires & state.has_hull & ~_over(state)
        sight = (state.sight_solid, state.sight_origin)
        hit = breakage.shot(table, m, taken, fires, start, ahead, jnp.minimum(reach, breakage.FAR), sight)
        return breakage.hurt(table, m, taken, jnp.where(hit, breakage.ONE_ROUND, 0.0), cause, values=state.play_values)

    melee = _melee_of(state)
    reach = breakage.FAR if state.gun is None else _gun_table(state).cutoff[state.gun["kit"][0]]
    if melee is not None:
        # The reach of a firearm in a table with melee weapons is 0. One hit of either breaks everything.
        reach = jnp.where(melee[0] > 0.0, melee[0], reach)
    taken = met(state.breaking_taken, learner, shots > 0, reach, "bullet")
    if enemy is not None:
        reach = state.target_gun_table.cutoff[enemy.gun["kit"][0]]
        taken = met(taken, target, enemy.shots > 0, reach, "bullet")
    return taken


def _at_doors(state: Level0State, motion: _Motion) -> tuple[_Motion, jax.Array]:
    """`motion` with the bots that walk into a closed door held in front of it, and from when each door is open
    (`mapgen.sim.doors.walk_through`)."""
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]], axis=1)
    ends = jnp.stack([motion.learner.position, motion.target.position], axis=1)
    live = jnp.stack([jnp.ones_like(state.has_target), state.has_target], axis=1) & ~_over(state)[:, None]
    gates = jax.tree.map(lambda a: a[state.map_id], state.passage.gates)
    held, doors_open = jax.vmap(walk_through)(
        gates, state.doors_open, starts, ends, live & state.has_hull[:, None], state.time
    )
    learner = motion.learner._replace(position=held[:, LEARNER])
    target = motion.target._replace(position=held[:, TARGET])
    return motion._replace(learner=learner, target=target), doors_open


def _grounded(state: Level0State, climbs: tuple[jax.Array, jax.Array] | None) -> jax.Array:
    """The bots (batch x 2) that cannot be in the air: a bot with no hull field, a parked target, a bot of an
    ended episode and a bot on a ladder last step or (with `climbs`) this step."""
    grounded: jax.Array = ~state.has_hull[:, None] | ~jnp.stack(
        [jnp.ones_like(state.has_target), state.has_target], axis=1
    )
    grounded = grounded | _over(state)[:, None]
    if state.climb_link is not None:
        grounded = grounded | (state.climb_link >= 0)
        if climbs is not None:
            grounded = grounded | (climbs[0] >= 0)
    return grounded


def _take_offs(state: Level0State, motion: _Motion) -> jax.Array:
    """The bots (batch x 2) that jump in this step."""
    after = jnp.stack([motion.learner.airborne_jump, motion.target.airborne_jump], axis=1)
    result: jax.Array = after & ~state.motors.airborne_jump
    return result


def _in_air(state: Level0State, motion: _Motion) -> jax.Array:
    """The bots (batch x 2) that `jumping.fly` moves in this step: those that jump, and those in the air since a step
    before, by a jump or over a ledge."""
    after = jnp.stack([motion.learner.airborne_jump, motion.target.airborne_jump], axis=1)
    return (after | (state.fall_speed != 0.0)) & ~_grounded(state, None)


def _no_flight(starts: jax.Array) -> jumping.Flight:
    still = jnp.zeros(starts.shape[0], jnp.float32)
    return jumping.Flight(starts, still, still, starts[:, 2])


def _flight(  # noqa: PLR0917
    state: Level0State, motion: _Motion, starts: jax.Array, ends: jax.Array, bots: int, head: Any = None
) -> jumping.Flight:
    """The step in the air of the first `bots` bots of every episode (rows of batch x `bots`), whether they are in the
    air or not, from `starts` toward `ends`. `head` (a row each): the head of an enemy under the bot."""
    heights_table, origin = state.hull_heights, state.hull_origin
    if state.passage is not None:
        heights_table, origin = state.passage.heights, state.passage.origin[state.map_id]
    stances = jnp.stack(_body_stances(motion)[:bots], axis=1).reshape(-1)
    heights = jnp.asarray(hullfield.STANCE_HEIGHTS, jnp.float32)[stances]

    def one(m: Any, origin: Any, start: Any, end: Any, speed: Any, up: Any, height: Any, dt: Any, head: Any) -> Any:  # noqa: PLR0917
        return jumping.fly((heights_table, None, origin, m), start, end, speed, up, height, dt, head=head)

    maps, corners = jnp.repeat(state.map_id, bots), jnp.repeat(origin, bots, axis=0)
    flights = (
        starts,
        ends,
        state.fall_speed[:, :bots].reshape(-1),
        _take_offs(state, motion)[:, :bots].reshape(-1),
        heights,
        jnp.repeat(state.dt, bots),
        jnp.full(starts.shape[0], -jnp.inf, jnp.float32) if head is None else head,
    )
    result: jumping.Flight = jax.vmap(one)(maps, corners, *flights)
    if state.breaking is None:
        return result
    gone = jnp.repeat(_broken(state), bots, axis=0)

    def through(m: Any, gone: Any, corner: Any, way: Any, whole: Any) -> jumping.Flight:
        return breakage.fly(state.breaking, m, gone, (heights_table, corner), way, whole)

    opened: jumping.Flight = jax.vmap(through)(maps, gone, corners, flights, result)
    return opened


def _after_slides(
    state: Level0State,
    motion: _Motion,
    new: Level0State,
    positions: jax.Array,
    climbs: tuple[jax.Array, jax.Array] | None,
) -> Level0State:
    """`new` with the slides ended that the world ended on the way to `positions` (`jaxmotor.slide_met`), and what they
    ran into broken (`breakage.slid_into`)."""
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]], axis=1)
    wanted = jnp.stack([motion.learner.position, motion.target.position], axis=1)
    off = jnp.zeros(positions.shape[:2], jnp.bool_)
    if new.fall_speed is not None:
        off = off | ((new.fall_speed != 0.0) & ~_grounded(state, climbs))
    if climbs is not None:
        off = off | (climbs[0] >= 0)
    # The learner's walk and its kit's slide are held apart from the motors.
    motors = [jax.tree.map(lambda leaf, slot=slot: leaf[:, slot], new.motors) for slot in (LEARNER, TARGET)]
    if new.walk is not None:
        motors[LEARNER] = motors[LEARNER]._replace(walk=new.walk, motion=state.weight_motion)
    slides = jnp.stack([jax.vmap(still_slides)(motor, state.time) for motor in motors], axis=1) & ~_over(state)[:, None]
    struck, taken = jnp.zeros_like(off), new.breaking_taken
    if state.breaking is not None:
        height = jnp.float32(hullfield.STANCE_HEIGHTS[STANCES.index("crouch")])

        def hits(m: Any, taken: Any, start: Any, want: Any, at: Any, dt: Any) -> Any:  # noqa: PLR0917
            return jax.vmap(lambda a, b, c: breakage.slid_into(state.breaking, m, taken, a, b, c, height, dt))(
                start, want, at
            )

        lost = jax.vmap(hits)(state.map_id, state.breaking_taken, starts, wanted, positions, state.dt)
        lost = jnp.where(slides[..., None], lost, 0.0)
        struck = (lost > 0.0).any(axis=-1)
        taken = jax.vmap(lambda m, old, more: breakage.hurt(state.breaking, m, old, more, "slide"))(
            state.map_id, taken, lost.max(axis=1)
        )

    def one(motor: Any, bot: tuple[Any, ...], now: Any, dt: Any, values: Any) -> Any:
        start, want, at, falls, hit, slide = bot
        after = slide_met(motor, start, want, at, now, dt, falls, hit, values)
        return jnp.where(slide, after.slide_since, motor.slide_since), after.walk

    since = []
    for slot, motor in enumerate(motors):
        bot = tuple(leaf[:, slot] for leaf in (starts, wanted, positions, off, struck, slides))
        since.append(jax.vmap(one)(motor, bot, state.time, state.dt, state.play_values))
    walk = new.walk
    if walk is not None:
        walk = jax.tree.map(
            lambda old, met: jnp.where(slides[:, LEARNER].reshape((-1,) + (1,) * (old.ndim - 1)), met, old),
            walk,
            since[LEARNER][1],
        )
    ended = new.motors._replace(slide_since=jnp.stack([at for at, _ in since], axis=1))
    return new._replace(motors=ended, walk=walk, breaking_taken=taken)


def _after_flight(
    state: Level0State, new: Level0State, info: StepInfo, climbs: tuple[jax.Array, jax.Array] | None
) -> tuple[Level0State, StepInfo]:
    """`new` and `info` with the jumps of the bots that are down again ended, when the jump is on."""
    if new.motors.airborne_jump is None:
        return new, info
    # A bot on the ground has no speed; in the air it always has some at the end of a step.
    airborne = (new.fall_speed != 0.0) & ~_grounded(state, climbs)
    motors = jumping.flown(new.motors, airborne, (state.time + state.dt)[:, None])
    return new._replace(motors=motors), info._replace(airborne=airborne[:, LEARNER])


def _falls(
    state: Level0State,
    motion: _Motion,
    positions: jax.Array,
    floors: jax.Array,
    climbs: tuple[jax.Array, jax.Array] | None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array], jax.Array]:
    """`positions` (batch x 2 x 3, where the mover and the ladders put the bots) with the bots that walked off a
    ledge in the air (`hullfield.fall_step`), the new fall speed and health lost of each bot, and the speed each bot
    landed at (0: it did not).

    Each bot falls against `floors` (batch x 2, from `_ground_batch`). With `bot_collision` that is the floor
    `hullfield.players_fall` tested the bot at: under its place (under its start when an enemy held it there),
    or the head of an enemy it fell onto. So the fall gives the height the move tested, and a bot never falls
    into an enemy. The bots of `_grounded` are not in the air."""
    before = jnp.stack([motion.before.position, state.motors.position[:, TARGET]], axis=1)
    height, speed, landed = hullfield.fall_step(before[..., 2], state.fall_speed, floors, state.dt[:, None])
    grounded = _grounded(state, climbs)
    if state.motors.airborne_jump is not None:
        flies = _in_air(state, motion)
        ways = (before.reshape(-1, 3), positions.reshape(-1, 3))
        # The place is settled, by the world and by the other player: the flight to it gives the height.
        air = jax.lax.cond(
            jnp.any(flies),
            lambda: _flight(state, motion, *ways, 2, floors.reshape(-1)),
            lambda: _no_flight(ways[0]),
        )
        height = jnp.where(flies, air.position[:, 2].reshape(flies.shape), height)
        speed = jnp.where(flies, air.speed.reshape(flies.shape), speed)
        landed = jnp.where(flies, air.landed.reshape(flies.shape), landed)
    held = jnp.where(grounded, positions[..., 2], height)
    speed = jnp.where(grounded, 0.0, speed)
    landed = jnp.where(grounded, 0.0, landed)
    return (
        positions.at[..., 2].set(held),
        (speed, state.fall_lost + jumping.fall_damage(landed, _beside_bots(state.play_values))),
        landed,
    )


def _episode_values(config: Level0Config, keys: jax.Array) -> settings.PlayValues:
    """The server's values of each episode: the owner server's, or with `Level0Config.draw_server_values` and no
    holdout each drawn from its range (`settings.SETTING_RANGES`), as `settings.sample_settings` draws them."""
    batch = keys.shape[0]
    own = settings.play_values(settings.OWNER_SERVER)
    if not config.draw_server_values or config.holdout:
        fixed: settings.PlayValues = jax.tree.map(lambda value: jnp.full(batch, value, jnp.float32), own)
        return fixed

    def draw(name: str, stream: jax.Array) -> jax.Array:
        r = settings.SETTING_RANGES[name]
        u = jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, SERVER_STREAM), (2,)))(stream)
        if isinstance(r.centre, int):
            other = jnp.floor(r.low + u[:, 1] * (r.high - r.low + 1.0))
        else:
            other = r.low + u[:, 1] * (r.high - r.low)
        return jnp.where(u[:, 0] < r.usual, float(r.centre), other).astype(jnp.float32)

    drawn = {
        name: draw(name, jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, i))
        for i, name in enumerate(settings.PlayValues._fields)
    }
    drawn["fall_speed_fatal"] = jnp.maximum(
        drawn["fall_speed_fatal"], drawn["fall_speed_safe"] + settings.LEAST_FALL_SPAN
    )
    return settings.PlayValues(**drawn)


def _beside_bots(values: settings.PlayValues) -> settings.PlayValues:
    """The episodes' `values` with an axis for their bots."""
    one: settings.PlayValues = jax.tree.map(lambda value: value[:, None], values)
    return one


def _eyes_of(motor: MotorState, at: jax.Array) -> jax.Array:
    """Where the eyes of a bot that stands at `at` are."""
    head = leaned_points(motor._replace(position=at))[1]
    return head + jnp.array([0.0, 0.0, 1.0]) * eye_height(motor)


def _under_water(state: Level0State, motion: _Motion, positions: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The seconds that the eyes of each bot (batch x 2) are under water after this step, and the health it costs."""

    bots = ((LEARNER, motion.learner), (TARGET, motion.target))
    heads = jnp.stack([jax.vmap(_eyes_of)(motor, positions[:, i]) for i, motor in bots], axis=1)
    below = jax.vmap(lambda one, at: drowning.submerged(jnp, state.water[one], at))(state.map_id, heads)
    under, lost = drowning.step(jnp, state.under_water, below, state.dt[:, None])
    return under.astype(jnp.float32), lost.astype(jnp.float32)


def _in_triggers(state: Level0State, positions: jax.Array, lost: jax.Array) -> tuple[jax.Array, Any]:
    """The health that each bot (batch x 2) has lost after the triggers that hurt, `lost` before them, and the new
    state of the triggers."""
    if state.hurting is None:
        return lost, None
    live = ~_over(state)[:, None] & jnp.stack([jnp.ones_like(state.has_target), state.has_target], axis=1)
    health = hullfield.FALL_FULL_HEALTH - lost
    tick = jnp.round((state.time + state.dt) / TICK).astype(jnp.int32)

    def one(m: jax.Array, *rest: Any) -> Any:
        return hurt.step(jnp, jax.tree.map(lambda table: table[m], state.hurts), *rest)

    left, hurting = jax.vmap(one)(state.map_id, positions, health, live & (health > 0.0), state.hurting, tick)
    return (lost + health - left).astype(jnp.float32), hurting


def _hurt_by_place(
    state: Level0State, motion: _Motion, positions: jax.Array, lost: jax.Array
) -> tuple[jax.Array, jax.Array, Any]:
    """The health that each bot has lost (`lost` before it) after the water and the triggers of the place it is at,
    with the state of both."""
    under, drowned = _under_water(state, motion, positions)
    lost, hurting = _in_triggers(state, positions, lost + drowned)
    return lost, under, hurting


def _speed_back(state: Level0State, fall: Any, climbs: Any) -> Level0State:
    """The speed a bullet hit took comes back with each move that ends on the ground, and not on a ladder. `fall` and
    `climbs` are those of `_step_batch`."""
    if state.slowed is None:
        return state
    ground = jnp.ones_like(state.slowed, jnp.bool_) if fall is None else fall[0] == 0.0
    ground = ground if climbs is None else ground & (climbs[0] < 0)
    ground = ground & ~_over(state)[:, None]
    return state._replace(slowed=speedfactors.recovered(state.slowed, ground, state.dt[:, None]))


@jax.jit
def _step_batch(state: Level0State, action: IntentArrays) -> StepResult:
    motion = jax.vmap(_motor_phase, in_axes=(EPISODE_AXES, 0))(state, action)
    if state.passage is not None:
        motion, doors_open = _at_doors(state, motion)
        state = state._replace(doors_open=doors_open)

    # A parked target (no target in the episode) never moves and is never seen. When no episode of the batch
    # has a target, its hull moves and the eye lines to it, a third of the step's memory traffic, are skipped.
    # Only these two small results go through the branch: on a GPU, a branch that returns the whole state
    # copies every array of it on every step.
    targets = jnp.any(state.has_target)
    if state.fall_speed is None:
        positions = jax.lax.cond(
            targets, lambda: _ground_batch(state, motion, True)[0], lambda: _ground_batch(state, motion, False)[0]
        )
        floors = positions[..., 2]
    else:
        # A falling bot also takes out the floor it falls against (`hullfield.players_fall`).
        positions, floors = jax.lax.cond(
            targets, lambda: _ground_batch(state, motion, True), lambda: _ground_batch(state, motion, False)
        )

    def sight() -> jax.Array:
        def one(s: Level0State, at: jax.Array) -> jax.Array:
            return _in_sight(s._replace(motors=s.motors._replace(position=at)))

        result: jax.Array = jax.vmap(one, in_axes=(EPISODE_AXES, 0))(state, positions)
        return result

    climbs: tuple[jax.Array, jax.Array] | None = None
    if state.climb_link is not None:
        # The learner heads for its move point; the target for its route's next point.
        heading = jnp.stack(
            [motion.applied.move_point, state.target_route[jnp.arange(positions.shape[0]), state.target_next]], axis=1
        )
        going = jnp.stack([motion.applied.has_move_point, state.has_target], axis=1)

        # The point in the next area each bot's route takes it to: a ladder is mounted by facing only when the
        # route takes it.
        def route_points(ep: Level0State) -> jax.Array:
            centers, count = episode_centers(ep), ep.area_count
            return jnp.stack(
                [
                    route_ahead(centers, count, ep.route, ep.route_at, ep.motors.position[LEARNER]),
                    route_ahead(centers, count, ep.target_route, ep.target_next, ep.motors.position[TARGET]),
                ]
            )

        ahead = jax.vmap(route_points, in_axes=(EPISODE_AXES,))(state)
        crouched = jnp.stack(_body_stances(motion), axis=1) > 0
        positions, link, time = jax.vmap(climb_ladders, in_axes=(EPISODE_AXES, 0, 0, 0, 0, 0, 0))(
            state, positions, heading, going, ahead, crouched, motion.view
        )
        climbs = (link, time)
    fall: tuple[jax.Array, jax.Array] | None = None
    landed = jnp.zeros(positions.shape[0], jnp.float32)
    if state.fall_speed is not None:
        positions, fall, landings = _falls(state, motion, positions, floors, climbs)
        landed = landings[:, LEARNER]
        lost, under, hurting = _hurt_by_place(state, motion, positions, fall[1])
        fall = (fall[0], lost)
        fall_health = fall[1][:, LEARNER] - state.fall_lost[:, LEARNER]
    else:
        # The bot lands in the tick it leaves the ledge: the health is what a fall from rest over that drop costs.
        fall_health = jumping.drop_damage(motion.before.position[:, 2] - positions[:, LEARNER, 2], state.play_values)
        if climbs is not None:
            climbing = (state.climb_link[:, LEARNER] >= 0) | (climbs[0][:, LEARNER] >= 0)
            fall_health = jnp.where(climbing, 0.0, fall_health)
    seen = jax.lax.cond(targets, sight, lambda: jnp.zeros(positions.shape[0], jnp.bool_))
    new, obs, reward, done, info = jax.vmap(
        _step_one, in_axes=(EPISODE_AXES, 0, 0, 0, None, 0, 0), out_axes=(EPISODE_AXES, 0, 0, 0, 0)
    )(_speed_back(state, fall, climbs), motion, positions, seen, targets, fall_health, landed)
    if climbs is not None:
        # An episode that has ended keeps its bots as they were, on a ladder or not.
        over = _over(state)[:, None]
        new = new._replace(
            climb_link=jnp.where(over, state.climb_link, climbs[0]),
            climb_time=jnp.where(over, state.climb_time, climbs[1]),
        )
    if state.route_at is not None:
        # An episode that has ended keeps its place on the route.
        new = new._replace(route_at=jnp.where(_over(state), state.route_at, new.route_at))
    if fall is not None:
        lost = fall[1] if info.taken is None else fall[1].at[:, LEARNER].add(info.taken)
        new = new._replace(fall_speed=fall[0], fall_lost=lost, under_water=under, hurting=hurting)
        new, info = _after_flight(state, new, info, climbs)
        # The learner's own health follows its falls and the target's rounds, and losing all of it ends the episode.
        obs = obs._replace(health=_health(lost))
        done = done | _dead(lost)
    # Like the eye lines, the exposure is read for the whole batch or not at all: inside the per-episode map
    # a branch on one episode's target would run both sides.
    exposure = jax.lax.cond(
        targets,
        lambda: jax.vmap(_exposure, in_axes=(EPISODE_AXES,))(new),
        lambda: jnp.zeros(positions.shape[0], jnp.float32),
    )
    return StepResult(
        _after_slides(state, motion, new, positions, climbs), obs._replace(exposure=exposure), reward, done, info
    )


@functools.partial(jax.jit, static_argnums=(8, 9, 17, 19))
def _reset_batch(  # noqa: PLR0917
    keys: jax.Array,
    buckets: jax.Array,
    edges: jax.Array,
    centers: jax.Array,
    neighbors: jax.Array,
    counts: jax.Array,
    ranges: jax.Array,
    turn_rate: jax.Array,
    route_points: int,
    history: int,
    vertical: jax.Array,
    terrain: jax.Array,
    shares: jax.Array,
    edge_table: jax.Array,
    edge_count: jax.Array,
    goal_step: jax.Array,
    max_steps: jax.Array,
    candidates: int,
    ends: jax.Array,
    ladder_dt: float,
    kind_draws: jax.Array,
) -> tuple[Any, ...]:
    def one(k: jax.Array, bucket: jax.Array, kind_draw: jax.Array) -> tuple[Any, ...]:
        return _reset_one(
            k,
            centers,
            neighbors,
            counts,
            ranges,
            turn_rate,
            route_points,
            history,
            vertical,
            terrain,
            shares,
            edge_table,
            edge_count,
            bucket,
            edges,
            goal_step,
            max_steps,
            candidates,
            ends,
            ladder_dt,
            kind_draw,
        )

    result: tuple[Any, ...] = jax.vmap(one)(keys, buckets, kind_draws)
    return result


# The fields of `Level0State` that hold a map table, and the `MapTables` field each one is.
TABLE_FIELDS: Final = {
    "centers": "centers",
    "visible": "visible",
    "bounds": "bounds",
    "floors": "floors",
    "links": "links",
    "link_floors": "link_floors",
    "sight": "sight",
    "hull_heights": "hull_heights",
    "sight_solid": "sight_solid",
    "round_heights": "round_heights",
    "round_materials": "round_materials",
    "ladder_ends": "ladder_ends",
    "passage": "passage",
    "breaking": "breaking",
    "water": "water",
    "dark": "dark",
}


def without_tables(state: Level0State) -> Level0State:
    """`state` without its map tables: a compiled reset returns this, so it does not write a copy of every table
    for each batch it draws (`with_tables` puts the shared ones back)."""
    empty: dict[str, Any] = dict.fromkeys(TABLE_FIELDS)
    return state._replace(**empty)


def with_tables(state: Level0State, tables: MapTables) -> Level0State:
    """`state` holding `tables` (the one device copy) in its map table fields."""
    shared: dict[str, Any] = {name: getattr(tables, table) for name, table in TABLE_FIELDS.items()}
    return state._replace(**shared)


def reset(
    key: jax.Array, config: Level0Config, tables: MapTables | None = None, draw_shares: jax.Array | None = None
) -> tuple[Level0State, Observation]:
    """`config.batch` new episodes from `key`: maps of the configured side of the split, routes, targets
    and knobs. With `min_sight_share` set, a setup whose target is rarely in sight is drawn again. A compiled
    caller passes `tables` (`map_tables(config)`) as one of its arguments, and may pass the weapon draw's group
    shares (`draw_shares`, see `reset_counted`)."""
    if isinstance(key, jax.core.Tracer):
        state, obs, _ = reset_counted(key, config, tables=tables, draw_shares=draw_shares)
        return state, obs
    if draw_shares is not None:
        raise Level0EnvError("draw_shares are an argument of a compiled caller's reset only")
    tables = map_tables(config) if tables is None else tables
    state, obs, _ = _compiled_reset(config)(key, tables, knob_range_array(config), weapon_tables(config))
    return with_tables(state, tables), obs


_RESETS: dict[str, Callable[..., tuple[Level0State, Observation, Setups]]] = {}


def reset_setups(key: jax.Array, config: Level0Config) -> Setups:
    """How many setups `reset(key, config)` kept and rejected for each map, from the same compiled program."""
    return _compiled_reset(config)(key, map_tables(config), knob_range_array(config), weapon_tables(config))[2]


class _ConfigArg:
    """Hashable static wrapper around a `Level0Config` for module-level `jax.jit` functions."""

    __slots__ = ("config", "key")

    def __init__(self, config: Level0Config) -> None:
        self.config = config
        self.key = draw_program_key(config)

    def __hash__(self) -> int:
        return hash(self.key)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ConfigArg) and self.key == other.key


class _BoundReset:
    """Binds a static config wrapper to a module-level `jax.jit` reset while forwarding `lower` and `trace`."""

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
def _jit_draw(
    cfg: _ConfigArg,
    k: jax.Array,
    tables: MapTables,
    ranges: jax.Array,
    weapon: dict[str, Any] | None = None,
) -> tuple[Level0State, Observation, Setups]:
    state, obs, setups = reset_counted(k, cfg.config, tables=tables, knob_ranges=ranges, weapon=weapon)
    return without_tables(state), obs, setups


def _compiled_reset(
    config: Level0Config,
) -> Callable[..., tuple[Level0State, Observation, Setups]]:
    """`reset` for `config` as one compiled program taking the key and the maps' tables and returning the state
    without them (`without_tables`), kept by the config text: called eagerly, the draw dispatches a few hundred
    small programs, each compiled on first use. A new key gives the same episodes as the eager draw. The knob
    ranges (`knob_range_array`) are an argument, so configurations that differ only in them share it. The weapon's
    tables (`weapon_tables`) are one too: another weapon is another entry here, but the same
    program text if its tables have the same sizes."""
    cache_key = draw_program_key(config)
    kept = _RESETS.get(cache_key)
    if kept is not None:
        return kept
    fn = _BoundReset(_jit_draw, _ConfigArg(config))
    _RESETS[cache_key] = fn
    return fn


class Setups(NamedTuple):
    """How many setups were kept and rejected for each map of `Level0Config.maps()`, over all the draws."""

    kept: Any
    rejected: Any
    unmet: Any  # episodes still invalid after the last draw (kept as drawn)
    range_fallbacks: Any  # episodes whose range bucket the map did not hold (the target was drawn from any area)
    separation_redraws: Any  # setups drawn again because the target started within `MIN_START_SEPARATION`
    bucket_episodes: Any = None  # per range bucket (`RANGE_NAMES` order): the episodes drawn for it
    bucket_fallbacks: Any = None  # per range bucket: those of them that found no area in the bucket
    fell: Any = None  # per episode: its range bucket was not held (the episode is not a sample of the bucket)
    map_bucket_fallbacks: Any = None  # maps x range buckets: the fallbacks of each bucket on each map


def fallbacks_by_map(setups: Setups, config: Level0Config) -> dict[str, float]:
    """The range fallbacks of each bucket on each map as `map_fallbacks_<map name>_<bucket>` (the regions of one
    stock map add up), sorted by key; a map with none still appears with zeros. Empty when `setups` does not
    count them by map."""
    if setups.map_bucket_fallbacks is None:
        return {}
    counts = np.asarray(setups.map_bucket_fallbacks)
    out: dict[str, float] = {}
    for index, m in enumerate(config.maps()):
        name = m.map_name if isinstance(m, Region) else f"{m.shape}-{m.size}-{m.seed}"
        for b, bucket in enumerate(RANGE_NAMES):
            key = f"map_fallbacks_{name}_{bucket}"
            out[key] = out.get(key, 0.0) + float(counts[index, b])
    return dict(sorted(out.items()))


def setup_totals(setups: Setups) -> dict[str, float]:
    """The counts of `setups` summed over the maps."""
    per_bucket = {}
    if setups.bucket_episodes is not None:
        for index, name in enumerate(RANGE_NAMES):
            per_bucket[f"range_episodes_drawn_{name}"] = float(setups.bucket_episodes[index])
            per_bucket[f"range_fallbacks_{name}"] = float(setups.bucket_fallbacks[index])
    return {
        **per_bucket,
        "setups_kept": float(np.sum(setups.kept)),
        "setups_rejected": float(np.sum(setups.rejected)),
        "setups_unmet": float(np.sum(setups.unmet)),
        "range_fallbacks": float(np.sum(setups.range_fallbacks)),
        "separation_redraws": float(np.sum(setups.separation_redraws)),
    }


def sight_share(state: Level0State, steps: int | None = None, limit: jax.Array | None = None) -> jax.Array:
    """For each episode, the share of its steps in which the target (walking its route at `RUN_SPEED`, or
    standing) is in sight of the agent walking its route at `RUN_SPEED`: the setup's chance to score a hit."""

    steps = int(state.steps[0]) if steps is None else steps
    moments = jnp.arange(steps, dtype=jnp.float32) * state.dt[0]
    # `steps` may be an upper bound (a program shared by episodes of different lengths): with `limit`, only the
    # first `limit` steps count.
    count = jnp.float32(steps) if limit is None else limit.astype(jnp.float32)
    counted = jnp.arange(steps) < (steps if limit is None else limit)

    def seen(s: Level0State, target_arc: jax.Array, t: jax.Array) -> jax.Array:
        me = _route_point(s.route, s.route_arc, RUN_SPEED * t)
        target = _route_point(s.target_route, target_arc, RUN_SPEED * t)
        return seen_from(s, area_of(s, me), target)

    def share(s: Level0State) -> jax.Array:
        target_arc = _arc(s.target_route)
        seen_at = jax.vmap(lambda t: seen(s, target_arc, t))(moments)
        return (seen_at & counted).sum() / count

    shares: jax.Array = map_episodes(share, state)
    return shares


def route_whole(state: Level0State) -> jax.Array:
    """For each episode, whether its route and the target's route move at every point: a walk that found no
    link out of an area (all removed because the hull cannot pass them, or the hull does not fit there) stays
    there, and the bot could never finish it or stands inside solid space."""

    def moves(route: jax.Array) -> jax.Array:
        return jnp.all(jnp.any(route[:, 1:] != route[:, :-1], axis=-1), axis=-1)

    result: jax.Array = moves(state.route) & (moves(state.target_route) | ~state.has_target)
    return result


def _choose(take: jax.Array, new: Level0State, old: Level0State) -> Level0State:
    """`new` where `take` (one flag per episode) is set, else `old`."""
    return episode_leaves(lambda n, o: jnp.where(take.reshape((-1,) + (1,) * (o.ndim - 1)), n, o), new, old)


def _arrived_at_start(state: Level0State) -> Level0State:
    """`state` with the episodes whose bot starts within reach of its goal (no draw made them valid) marked as
    arrived: they are paid no goal and charged no time, rather than paid a goal for standing still."""
    arrived = within_reach(state.motors.position[:, LEARNER], state.goal)
    if state.follow_up is not None:
        # A first goal within reach gives its follow-up on the first step instead.
        arrived = arrived & (state.follow_up == FOLLOW_NONE)
    if state.turns is not None:
        # A turn order is done at the view it asks for, wherever the bot stands.
        arrived = arrived & ~state.turns
    return state._replace(reached=arrived)


def _own_steps(config: Level0Config, knob_ranges: jax.Array | None) -> jax.Array:
    """The steps of the episodes a reset draws: an argument of the compiled reset (`knob_range_array`), else the
    config's own."""
    if knob_ranges is None or knob_ranges.shape[0] <= len(KNOBS) + 1:
        return jnp.int32(config.steps)
    return knob_ranges[len(KNOBS) + 1, 1].astype(jnp.int32)


def reset_counted(
    key: jax.Array,
    config: Level0Config,
    setup: Callable[[Level0State, jax.Array], Level0State] | None = None,
    valid: Callable[[Level0State], jax.Array] | None = None,
    tables: MapTables | None = None,
    *,
    knob_ranges: jax.Array | None = None,
    draw_shares: jax.Array | None = None,
    weapon: dict[str, Any] | None = None,
) -> tuple[Level0State, Observation, Setups]:
    """`reset`, with the number of setups kept and rejected per map. `tables` are the maps' tables (default:
    `map_tables(config)`); a compiled caller passes them as an argument, so its program holds no copy of them.
    `knob_ranges` (default: `knob_range_array(config)`) likewise, so configurations that differ only in their
    ranges share one program (`program_key`). `draw_shares` replaces the weapon draw's group shares
    (`level0draw.adapted_shares`); a traced argument, so a compiled caller serves every value of them. `weapon`
    (default: `weapon_tables(config)`) likewise.

    `setup` changes each drawn state (an exam's scenario) before it is judged. `valid` says which episodes are
    playable (default: the target is in sight for `config.min_sight_share` of the steps, or all when that is 0).
    A drawn walk that stops short (`route_whole`), whose goal is within reach of its start or whose target starts
    within `MIN_START_SEPARATION` of the bot is never valid; all
    are judged before `setup`.
    An episode whose setup is not valid is drawn again, up to `SETUP_ATTEMPTS` draws; the last draw stays if
    none was valid."""
    maps = len(config.maps())
    tables = map_tables(config) if tables is None else tables
    custom_valid = valid
    if valid is None:

        def valid(s: Level0State) -> jax.Array:
            if config.min_sight_share <= 0.0:
                return jnp.ones(s.step.shape, jnp.bool_)
            return sight_share(s, config.step_bound, _own_steps(config, knob_ranges)) >= config.min_sight_share

    # With no setup to move the bots and the default judge (which reads no ray), the ring is cast once, on the
    # episodes kept, not on every draw.
    defer_ring = setup is None and custom_valid is None and config.rays > 0
    draws = SETUP_ATTEMPTS
    buckets = _buckets(key, config)
    kind_draws = _kind_draws(key, config.batch)
    # The first draw uses `key` itself, so an episode that is valid at once is the one a single draw gives.
    draw_keys = jnp.concatenate([key[None], jax.random.split(key, draws)[1:]])

    def draw_at(attempt: jax.Array) -> tuple[Level0State, jax.Array, jax.Array, jax.Array]:
        """The setups of one draw: the state, the range fallbacks, and which are playable and far enough apart."""
        k = draw_keys[attempt]
        drawn, drawn_fell = _draw(
            k,
            config,
            buckets,
            whole_ring=not defer_ring,
            tables=tables,
            kind_draws=kind_draws,
            knob_ranges=knob_ranges,
            draw_shares=draw_shares,
            weapon=weapon,
            launcher_key=_launcher_key(key),
        )
        # The route check judges the drawn walk: a setup may hold a bot or target still on purpose.
        walks = route_whole(drawn) & ~within_reach(drawn.route[:, 0], drawn.goal)
        apart = _apart(drawn)
        walks = walks & apart
        # Every episode carries the placement fields with `orders`, set up or not, so stages stack in one batch.
        drawn = _with_placed_defaults(drawn, config, k)
        drawn = drawn if setup is None else setup(drawn, jax.random.fold_in(k, 1))
        drawn, busy = _ordered_setup(drawn, config, k)
        return drawn, drawn_fell, valid(drawn) & walks & busy, apart

    def more(carry: tuple[Any, ...]) -> jax.Array:
        attempt, _, _, ok, *_ = carry
        more_draws: jax.Array = (attempt < draws) & ~ok.all()
        return more_draws

    def advance(carry: tuple[Any, ...]) -> tuple[Any, ...]:
        attempt, state, fell, ok, kept, rejected, near = carry
        drawn, drawn_fell, good, apart = draw_at(attempt)
        pending = ~ok
        take = pending & ((attempt == 0) | (attempt == draws - 1) | good)
        state = _choose(take, without_tables(drawn), state)
        fell = jnp.where(take, drawn_fell, fell)
        kept = kept.at[drawn.map_id].add((pending & good).astype(jnp.int32))
        rejected = rejected.at[drawn.map_id].add((pending & ~good).astype(jnp.int32))
        near = near.at[drawn.map_id].add((pending & ~apart).astype(jnp.int32))
        return attempt + 1, state, fell, ok | good, kept, rejected, near

    # One loop body serves every draw, the first too, so the compiled program holds the code and buffers of one draw.
    # It stops at the first draw that made every episode valid: the draws after it would take nothing.
    shapes = jax.eval_shape(draw_at, jnp.int32(0))
    empty = (without_tables(shapes[0]), *shapes[1:3])
    state, fell, ok = jax.tree.map(lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), empty)
    count = jnp.zeros(maps, jnp.int32)
    start = (jnp.int32(0), state, fell, ok, count, count, count)
    _, state, fell, ok, kept, rejected, near = jax.lax.while_loop(more, advance, start)
    state = with_tables(state, tables)
    if defer_ring:
        state = jax.vmap(lambda e: _sweep(e, True), in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(state)
    # A bot that starts within reach of its goal (an episode no draw made valid) has already arrived: it is paid no
    # goal and charged no time, rather than paid a goal for standing still.
    unmet = jnp.zeros(maps, jnp.int32).at[state.map_id].add((~ok).astype(jnp.int32))
    fallbacks = jnp.zeros(maps, jnp.int32).at[state.map_id].add(fell.astype(jnp.int32))
    drawn_for = jnp.stack([(buckets == i).sum() for i in range(len(RANGE_NAMES))])
    fell_for = jnp.stack([((buckets == i) & fell).sum() for i in range(len(RANGE_NAMES))])
    by_map = jnp.zeros((maps, len(RANGE_NAMES)), jnp.int32)
    for i in range(len(RANGE_NAMES)):
        by_map = by_map.at[state.map_id, i].add(((buckets == i) & fell).astype(jnp.int32))
    return (
        _arrived_at_start(state),
        map_episodes(_observe, state),
        Setups(kept, rejected, unmet, fallbacks, near, drawn_for, fell_for, fell, by_map),
    )


def _ordered_setup(drawn: Level0State, config: Level0Config, key: jax.Array) -> tuple[Level0State, jax.Array]:
    """The drawn setups with their orders, and which of them leave the bot something to do. The order moves the goal to
    where its gait reaches: on a route that turns back, or at a crawl, that can be within reach of the start."""
    there = _arrived_at_start(drawn).reached
    drawn = with_orders(drawn, config, key)
    return drawn, there | ~_arrived_at_start(drawn).reached


def unmet_range_shares(config: Level0Config) -> list[str]:
    """The range buckets with a share above 0 that no map of `config` can serve: no area is that far from
    another area (at least `MIN_START_SEPARATION` away), so every episode drawn for it would fall back."""
    reach = np.zeros(len(RANGE_NAMES), np.bool_)
    for m in config.maps():
        centers = np.asarray(m.centers, np.float64)
        away = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
        away = away[away >= MIN_START_SEPARATION]
        for i, (_, low, high) in enumerate(RANGE_BUCKETS):
            reach[i] |= bool(((away >= low) & (away < high)).any())
    return [n for i, n in enumerate(RANGE_NAMES) if config.range_shares.get(n, 0.0) > 0.0 and not reach[i]]


def _apart(state: Level0State) -> jax.Array:
    """For each episode, whether the target starts at least `MIN_START_SEPARATION` from the bot (always true
    without a target)."""
    gap = jnp.linalg.norm(state.target_route[:, 0, :2] - state.route[:, 0, :2], axis=-1)
    apart: jax.Array = (gap >= MIN_START_SEPARATION) | ~state.has_target
    return apart


def _buckets(key: jax.Array, config: Level0Config) -> jax.Array:
    """The range bucket index of each episode (-1: no range rule), drawn from `key` alone so that an episode
    keeps its bucket when its setup is drawn again."""
    shares = jnp.asarray([config.range_shares.get(name, 0.0) for name in RANGE_NAMES], jnp.float32)
    u = jax.random.uniform(jax.random.fold_in(key, RANGE_STREAM), (config.batch,))
    below = u[:, None] < jnp.cumsum(shares)[None, :]
    return jnp.where(below.any(axis=1), jnp.argmax(below, axis=1), -1).astype(jnp.int32)


def _kind_draws(key: jax.Array, batch: int) -> jax.Array:
    """The uniform draw of each episode that picks its terrain kind, from `key` alone: the draw a first setup of the
    episode makes, kept when the setup is drawn again (a rejected ladder setup stays a ladder setup)."""
    keys = jax.random.split(key, batch)
    return jax.vmap(lambda k: jax.random.uniform(jax.random.split(jax.random.fold_in(k, 1))[0], ()))(keys)


def _launcher_key(key: jax.Array) -> jax.Array:
    """The key that picks the launchers of a batch from its `key`: the one a first draw makes itself. An episode keeps
    its launcher, or its gun, when its setup is drawn again. A rule that refuses the setups of one more often would
    otherwise change `launcher_share`."""
    return jax.random.split(jax.random.fold_in(key, 9))[0]


def _draw(
    key: jax.Array,
    config: Level0Config,
    buckets: jax.Array,
    whole_ring: bool = True,
    tables: MapTables | None = None,
    *,
    kind_draws: jax.Array | None = None,
    knob_ranges: jax.Array | None = None,
    draw_shares: jax.Array | None = None,
    weapon: dict[str, Any] | None = None,
    launcher_key: jax.Array | None = None,
) -> tuple[Level0State, jax.Array]:
    """`config.batch` new episodes from `key` with the range bucket of each, and which of them found no area in
    their bucket. No validity rule. Without `whole_ring` the ring is left empty for the caller to cast. `tables`
    are the maps' tables (default: `map_tables(config)`), `weapon` the weapon's (default: `weapon_tables(config)`).
    `launcher_key` picks the episodes of a launcher mix that play a launcher, and which one (default: from `key`)."""
    t = map_tables(config) if tables is None else tables
    centers, neighbors, counts, visible, bounds, sight = t.centers, t.links, t.counts, t.visible, t.bounds, t.sight
    half_width, terrain, floors, link_floors = t.half_width, t.terrain, t.floors, t.link_floors
    hull_heights, hull_origin, has_hull = t.hull_heights, t.hull_origin, t.has_hull
    shares = jnp.asarray([config.terrain_shares.get(k, 0.0) for k in TERRAIN_KINDS], jnp.float32)
    ranges = knob_range_array(config) if knob_ranges is None else knob_ranges
    if ranges.shape[0] <= len(KNOBS) and config.urgency and config.urgency_value is not None:
        raise Level0EnvError("the knob ranges lack the urgency row: pass `knob_range_array(config)`")
    fixed_urgency = ranges[len(KNOBS), 0] if ranges.shape[0] > len(KNOBS) else None
    exam_row, exam_goal, exam_group = (
        (ranges[len(KNOBS) + 1], ranges[len(KNOBS) + 2, 0], ranges[len(KNOBS) + 2, 1])
        if ranges.shape[0] > len(KNOBS) + 2
        else (None, None, None)
    )
    strengths = ranges[len(KNOBS) + 3] if ranges.shape[0] > len(KNOBS) + 3 else jnp.asarray(config.low_light_strength)
    skill_rows = (
        ranges[len(KNOBS) + 4 :]
        if ranges.shape[0] > len(KNOBS) + 4
        else jnp.asarray([config.skill_range(name) for name in SKILL_RANGES], jnp.float32)
    )
    ranges = ranges[: len(KNOBS)]
    route_points, history = _route_points(config), _history_length(config)
    seen = _seen_length(config)

    keys = jax.random.split(key, config.batch)
    (
        k_next,
        map_id,
        motors,
        route,
        arc,
        target_route,
        noise,
        past,
        _,
        episode_count,
        fell_back,
        episode_steps,
    ) = _reset_batch(
        keys,
        buckets,
        jnp.asarray([(low, high) for _, low, high in RANGE_BUCKETS], jnp.float32),
        centers,
        t.routes,
        counts,
        ranges,
        jnp.float32(config.turn_rate),
        route_points,
        history,
        jnp.bool_(config.vertical_targets),
        terrain,
        shares,
        t.edge_table,
        t.edge_counts,
        jnp.float32(RUN_SPEED * config.dt * GOAL_ROUTE_SHARE),
        jnp.int32(config.steps) if exam_row is None else exam_row[1].astype(jnp.int32),
        GOAL_CANDIDATES if config.goal_ranges else 1,
        t.ladder_ends,
        config.dt if config.ladder_training else 0.0,
        _kind_draws(key, config.batch) if kind_draws is None else kind_draws,
    )
    batch = config.batch
    # The learner's other knobs have a stream of their own, so they leave the draws above as they were.
    share = jax.random.uniform(jax.random.fold_in(key, SKILL_STREAM), (batch, len(SKILL_RANGES)))
    drawn_skill = skill_rows[:, 0] + share * (skill_rows[:, 1] - skill_rows[:, 0])
    skill = {name: drawn_skill[:, column] for column, name in enumerate(SKILL_RANGES)}
    motors = motors._replace(turn_rate=motors.turn_rate.at[:, LEARNER].set(skill.pop("turn_rate")))
    styles, timing = target_styles.draw(jax.random.fold_in(key, STYLE_STREAM), batch)
    if not config.with_target:
        # The draws above stay as they are, so the learner's episode is the same with or without a target.
        parked = motors.position[:, LEARNER]
        motors = motors._replace(position=motors.position.at[:, TARGET].set(parked))
        target_route = jnp.broadcast_to(parked[:, None], target_route.shape)
    second = _second_draw(config, key)
    guns = _gun_fields(
        config,
        jax.random.fold_in(key, 9),
        drawn := _weapon_draws(config, key, exam_row, draw_shares, exam_group),
        weapon=weapon,
        second=second,
        launcher_key=launcher_key,
    )
    state = Level0State(
        key=k_next,
        step=jnp.zeros(batch, jnp.int32),
        time=jnp.zeros(batch, jnp.float32),
        steps=episode_steps,
        dt=jnp.full(batch, config.dt, jnp.float32),
        weights=jnp.tile(
            jnp.asarray([config.reward_weights.get(t, 0.0) for t in REWARD_TERMS], jnp.float32), (batch, 1)
        ),
        goal=jax.vmap(_route_point)(
            route,
            arc,
            episode_steps.astype(jnp.float32) * jnp.float32(RUN_SPEED * config.dt * GOAL_FRACTION)
            if config.goal_ranges
            else jnp.full(batch, _goal_distance(config) if exam_goal is None else exam_goal, jnp.float32),
        ),
        reached=jnp.zeros(batch, jnp.bool_),
        ends_at_goal=jnp.full(batch, config.end_at_goal and config.reward_weights.get("goal", 0.0) > 0.0, jnp.bool_),
        primitives=jnp.full(batch, config.primitives, jnp.bool_),
        slides=jnp.full(batch, config.stage.features.slide, jnp.bool_),
        wall_reach=jnp.full(batch, config.weapon_reach, jnp.float32) if config.weapon_lowering else None,
        map_id=map_id,
        motors=_with_sights(
            _with_bipod(
                _with_crouch(
                    _with_lean(
                        _with_weapon_lowering(
                            _with_jump(_with_gun_and_bar(motors, config, drawn), config.jumping),
                            config.weapon_lowering,
                        ),
                        config.lean,
                    ),
                    config.crouch or config.orders,
                ),
                _bipod_in_play(config),
            ),
            _sights_in_play(config),
        )._replace(gun=gunaim.initial(motors.yaw.shape) if _gun_aim_in_play(config) else None),
        route=route,
        route_arc=arc,
        progress=jnp.zeros(batch, jnp.int32),
        target_route=target_route,
        target_next=jnp.zeros(batch, jnp.int32),
        decision_noise=noise,
        habits=skill,
        history=_with_switch_history(
            past._replace(
                lean=jnp.zeros(past.fire.shape, jnp.int32) if config.lean else None,
                use=jnp.zeros(past.fire.shape, jnp.bool_) if config.orders else None,
            ),
            config,
        ),
        lag=jnp.zeros(batch, jnp.int32),
        centers=centers,
        area_count=episode_count,
        visible=visible,
        bounds=bounds,
        floors=floors,
        links=neighbors,
        link_floors=link_floors,
        half_width=half_width[map_id],
        sight=sight,
        seen_times=jnp.full((batch, seen), jnp.nan, jnp.float32),
        seen_points=jnp.repeat(motors.position[:, TARGET][:, None], seen, axis=1),
        velocity=jnp.zeros((batch, 3), jnp.float32),
        view_rate=jnp.zeros((batch, 2), jnp.float32),
        target_styles=styles,
        style_timing=timing,
        hull_heights=hull_heights,
        round_heights=t.round_heights,
        round_origin=None if t.round_origin is None else t.round_origin[map_id],
        round_materials=t.round_materials,
        round_clear=None if t.round_clear is None else t.round_clear[map_id],
        hull_origin=hull_origin[map_id],
        sight_solid=t.sight_solid,
        sight_origin=t.sight_origin[map_id],
        has_hull=has_hull[map_id],
        has_target=jnp.full(batch, config.with_target, jnp.bool_),
        ray_dist=jnp.zeros((batch, config.rays), jnp.float32),
        ray_floor=jnp.zeros((batch, config.rays), jnp.float32),
        ray_low=jnp.zeros((batch, config.rays), jnp.float32),
        ray_refresh=jnp.full(batch, config.ray_refresh, jnp.int32),
        ray_stride=rays.stride(config.rays, config.ray_refresh),
        ray_reach=rays.reach_samples(config.ray_step),
        ray_heights=rays.stance_heights(config.ray_crouch),
        **guns,
        **_health_fields(
            config, jax.random.fold_in(key, 10), drawn, guns.get("launcher_kind"), weapon=weapon, second=second
        ),
        **_target_fire_fields(config, drawn),
        **(
            {"own_armour_class": level0loadout.draw(jax.random.fold_in(key, 12), batch, 1)[1]}
            if config.own_armour
            else {}
        ),
        **_weight_fields(config, batch, drawn),
        **_climb_fields(config, t),
        **_trigger_fields(config, t),
        urgency=_episode_urgency(config, key, batch, fixed_urgency),
        bot_collision=jnp.ones(batch, jnp.bool_) if config.bot_collision else None,
        fall_speed=jnp.zeros((batch, 2), jnp.float32) if config.falling else None,
        **_low_light_fields(config, t, k_next, strengths, skill["poor_light"]),
        passage=t.passage,
        doors_open=None
        if t.passage is None
        else jnp.full((batch, t.passage.gates.opens.shape[1]), -jnp.inf, jnp.float32),
        breaking=t.breaking,
        breaking_taken=None if t.breaking is None else jnp.zeros((batch, t.breaking.health.shape[1]), jnp.float32),
        fall_lost=jnp.zeros((batch, 2), jnp.float32) if config.falling else None,
        play_values=_episode_values(config, k_next),
        under_water=jnp.zeros((batch, 2), jnp.float32) if config.falling else None,
        view_punch=viewpunch.initial((batch,)) if config.falling else None,
        bot_scale=jnp.full(batch, config.skills.bot_scale, jnp.float32) if config.falling else None,
        picked=jnp.zeros(batch, jnp.bool_) if config.orders else None,
        pickup_search=jnp.full(batch, config.pickup_search, jnp.float32) if config.orders else None,
        path_paid=jnp.zeros(batch, jnp.float32),
    )
    if state.hit_model is not None or state.target_hit_model is not None:
        state = state._replace(slowed=jnp.ones((batch, 2), jnp.float32))
    result: Level0State = jax.vmap(
        lambda s: _remember(s, None, True if whole_ring else None), in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES
    )(state)
    return result, fell_back


def _low_light_fields(
    config: Level0Config, tables: MapTables, keys: jax.Array, strengths: jax.Array, poor_light: jax.Array
) -> dict[str, Any]:
    """The fields of low light for the episodes of `keys`, with a strength for each from the range `strengths`.
    `poor_light` is the learner's habit, a factor on its chance to miss a target in the dark."""
    if config.low_light is None or tables.dark is None:
        return {}
    look = jax.vmap(lambda k: jax.random.fold_in(k, sightrule.LOW_LIGHT_SEED))(keys)
    strength = strengths[0] + jax.vmap(jax.random.uniform)(look) * (strengths[1] - strengths[0])
    return {
        "dark": tables.dark,
        "miss_dark": strength * jnp.minimum(config.low_light.miss_dark * poor_light, 1.0),
        "look_key": look,
    }


def _episode_urgency(config: Level0Config, key: jax.Array, batch: int, fixed: Any = None) -> Any:
    """Each episode's urgency: none without the switch, the fixed value when the config has one, else a draw."""
    if not config.urgency:
        return None
    if config.urgency_value is not None:
        return jnp.full((batch,), config.urgency_value if fixed is None else fixed, jnp.float32)
    return jax.random.uniform(jax.random.fold_in(key, URGENCY_STREAM), (batch,), jnp.float32)


def _placed(state: Level0State, config: Level0Config) -> level0orderinput.Placed:
    """What the order sampler reads of the placed episodes of `state` (a batch)."""
    centers = state.centers[state.map_id]
    target = state.motors.position[:, TARGET]
    area = jax.vmap(_area_of)(centers, state.area_count, target)
    obs = map_episodes(lambda one: _observe(one, False), state) if config.order_stage == "positional" else None
    position = state.motors.position[:, LEARNER]
    batch = position.shape[0]
    if obs is None:
        waypoint = state.goal
        corner, side = jnp.zeros(batch, jnp.bool_), jnp.ones(batch, jnp.float32)
    else:
        waypoint = obs.waypoint
        corner, side = state.placed_corner, state.placed_side  # drawn by the scenario setup
    if state.gun is None:
        loadable, by_round = jnp.zeros(batch, jnp.bool_), jnp.zeros(batch, jnp.bool_)
    else:
        if state.drawn_gun_table is None:
            capacity = jaxguns.capacity(state.gun_table)[state.gun["kit"][:, 0]]
            spare = jax.vmap(lambda g: level0guns.observe(state.gun_table, g)[2])(state.gun)
            by_round = state.gun_table.by_round[state.gun["kit"][:, 0]]
        else:
            drawn = state.drawn_gun_table
            capacity, by_round = jaxguns.capacity(drawn)[:, 0], drawn.by_round[:, 0]
            spare = jax.vmap(lambda t, g: level0guns.observe(t, g)[2])(drawn, state.gun)
        loadable = (state.gun["estimate"][:, 0] < capacity) & (spare > 0)
    return level0orderinput.Placed(
        position=position,
        goal=state.goal,
        waypoint=waypoint,
        aim_point=centers[jnp.arange(batch), area],
        throw_area=area,
        corner=corner,
        side=side,
        can_load=loadable,
        round_by_round=by_round,
        yaw=state.motors.yaw[:, LEARNER],
        easy=state.easy,
    )


def _with_placed_defaults(state: Level0State, config: Level0Config, key: jax.Array) -> Level0State:
    """With `orders`, `state` marked as a peek on side +1 until a scenario setup draws its own kind and side."""
    if not config.orders:
        return state
    return state._replace(
        placed_corner=jnp.zeros(config.batch, jnp.bool_),
        placed_side=jnp.ones(config.batch, jnp.float32),
        easy=easy_episodes(state, config, key),
        turns=jnp.zeros(config.batch, jnp.bool_),
        disobeyed=jnp.zeros(config.batch, jnp.bool_),
        watched=jnp.zeros(config.batch, jnp.float32),
        carried_out=jnp.zeros(config.batch, jnp.bool_),
    )


def _goal_end(state: Level0State) -> Any:
    """The index into the route (one episode) of the point that ends the route segment the current order's goal
    lies on, as `_route_point` placed the goal: the goal distance along the route, or the first leg's distance while a
    follow-up is still to come."""
    distance = jnp.minimum(goal_distance(state), state.route_arc[-1])
    if state.follow_up is not None:
        distance = jnp.where(state.follow_up != FOLLOW_NONE, state.leg_distance, distance)
    arc = state.route_arc
    d = jnp.clip(distance, 0.0, arc[-1])
    return jnp.clip(jnp.searchsorted(arc, d, side="right", method="compare_all"), 1, state.route.shape[0] - 1)


def _short_of_goal(state: Level0State, index: Any, point: Any) -> tuple[Any, Any]:
    """`point`, the route point `index`, or the route point that ends the goal's segment (`_goal_end`) when `index`
    lies past it, and whether the point is that end. The order is a destination order: the bot does not see the goal,
    so a move point further on would lead a bot that cuts toward it past a goal at a bend. The order stops at the end
    of the goal's segment, not at the goal itself: a goal on a drop or a ladder lies in the air between two floors,
    and the bot passes it on its way down to, or up to, the end of the segment."""
    end = _goal_end(state)
    return jnp.where(index >= end, state.route[end], point), index >= end


def _route_ordered(state: Level0State, progress: Any, route_at: Any, position: Any) -> Any:
    """One episode's order, when the episode issues its order along the route (`route_order`), with its move point
    in the route's next area after the one the bot at `position` stands in (`route_ahead`, searched from the route
    place `route_at`, and no further than the end of the goal's segment, `_short_of_goal`), else as it is. The
    point moves on as soon as the bot enters that area, not when it comes within `REACHED` of a centre: a bot steered
    to each centre in turn would brake at every one, and one heading for the foot area's centre would not face the
    ladder it is to mount. The search does not start at the waypoint `progress`: on a route into a dead end and back,
    the waypoint at the start's centre is already in the dead end, and a search from it would find the start area's
    later visit and skip the dead end, where the goal can lie."""
    if state.route_order is None:
        return state.order
    index = progress if route_at is None else route_at
    centers = episode_centers(state)
    at, ahead = _route_ahead_at(centers, state.area_count, state.route, index, position)
    ahead, _ = _short_of_goal(state, at, ahead)
    # In the area that holds the goal the point is the goal: a route that turns back there (a ladder's top and the
    # way down again) would otherwise point away from the goal as soon as the bot enters the area.
    # A goal out of vertical reach of the bot's floor is not one the bot can walk to from here.
    same_area = _area_of(centers, state.area_count, position) == _area_of(centers, state.area_count, state.goal)
    in_goal_area = same_area & (jnp.abs(position[2] - state.goal[2]) <= VERTICAL_GAP)
    ahead = jnp.where(in_goal_area, state.goal, ahead)
    point = jnp.where(state.route_order, ahead, state.order.move_point)
    return state.order._replace(move_point=point)


def _ordered_now(state: Level0State) -> Any:
    """The orders of a batch issued again from where each learner stands now (`_route_ordered`)."""
    return jax.vmap(
        lambda ep: _route_ordered(ep, ep.progress, ep.route_at, ep.motors.position[LEARNER]), in_axes=(EPISODE_AXES,)
    )(state)


def easy_episodes(state: Level0State, config: Level0Config, key: jax.Array) -> jax.Array:
    """Which episodes start easy (`Level0Config.easy_share`), drawn from `key` alone."""
    drawn = jax.random.uniform(jax.random.fold_in(key, EASY_STREAM), (state.step.shape[0],))
    easy: jax.Array = drawn < config.easy_share
    return easy


def with_orders(state: Level0State, config: Level0Config, key: jax.Array) -> Level0State:
    """`state` with each episode's order from the sampler of the config's stage, drawn from the placed bots, target
    and route: after an exam has moved them. Without `config.orders` the state is returned as it is."""
    if not config.orders:
        return state
    keys = jax.random.split(jax.random.fold_in(key, ORDER_STREAM), state.step.shape[0])
    aims = jnp.zeros(state.step.shape[0], jnp.bool_)
    if _sights_in_play(config) and config.order_stage != "movement":
        aims = jax.random.uniform(jax.random.fold_in(key, SIGHTS_STREAM), aims.shape) < SIGHTS_SHARE
        first = jax.vmap(_recoil_table_of, in_axes=(EPISODE_AXES,))(state)
        aims = aims & jnp.asarray(first.has_sights, jnp.bool_)

    def ordered(state: Level0State) -> Any:
        order = level0orderinput.sample_orders(config.order_stage, keys, _placed(state, config))
        # A sprint keeps the sights down.
        sprints = level0orderinput.speed_class(order.speed) == len(level0orderinput.SPEEDS)
        return order._replace(sights=aims & ~sprints) if _sights_in_play(config) else order

    order = ordered(state)
    # The goal lies where the ordered gait reaches in the episode (a walk's is nearer than a run's), and the order
    # that moves to the goal is drawn again for it: the draws are the same, so the speed and stance do not change.
    state = state._replace(order=order, allow_reload_sprint=jnp.full(state.step.shape[0], config.allow_reload_sprint))
    state = state._replace(goal=jax.vmap(_route_point)(state.route, state.route_arc, goal_distance(state)))
    order = ordered(state)
    if _bipod_in_play(config):
        asked = jax.random.uniform(jax.random.fold_in(key, BIPOD_STREAM), (state.step.shape[0],)) < BIPOD_SHARE
        fires = config.order_stage != "movement"
        own = jax.vmap(_recoil_table_of, in_axes=(EPISODE_AXES,))(state)
        order = order._replace(bipod=asked & fires & jnp.asarray(own.has_bipod, jnp.bool_))
    # An order to walk a route points at its next area, as level 1's do, not at the far goal: the bot sees the order and
    # no route, and walks straight to its move point, so a far goal behind a wall would leave it no way round. Arrival
    # and time are still graded at the goal.
    follows = jnp.full(state.step.shape[0], config.order_stage in {"movement", "aim", "move-and-shoot"})
    turns = jnp.full(state.step.shape[0], config.order_stage == "turn")
    state = state._replace(order=order, route_order=follows, turns=turns)
    state = _with_follow_ups(state, config, jax.random.fold_in(key, FOLLOW_STREAM))
    drawn = jax.random.uniform(jax.random.fold_in(key, RELOAD_STREAM), (state.step.shape[0],))
    below = jnp.where(drawn < TACTICAL_RELOAD_SHARE, TACTICAL_RELOAD_BELOW, 0.0).astype(jnp.float32)
    state = state._replace(tactical_reload_below=below)
    if state.gun is not None:
        there = jax.random.uniform(jax.random.fold_in(key, MODE_STREAM), (state.step.shape[0],)) >= MODE_CHANGE_SHARE
        asked = jax.vmap(_asked_mode, in_axes=(EPISODE_AXES,))(state)
        mode = jnp.where(there[:, None], asked, state.gun["fire_mode"])
        state = state._replace(gun={**state.gun, "fire_mode": mode})
    if state.guns_ammo is not None:
        state = state._replace(switch_times=_switch_times(state, jax.random.fold_in(key, SWITCH_STREAM)))
    order = _ordered_now(state)
    # The bot has its first order when the episode starts; only the changes after it are on their way.
    waits = jax.random.uniform(jax.random.fold_in(key, LATENCY_STREAM), (state.step.shape[0],))
    return state._replace(order=order, order_before=order, order_late=waits * state.dt < config.order_latency)


def _asked_mode(state: Level0State) -> Any:
    """The fire mode that the order of one episode asks for, of the gun in hand."""
    assert state.gun is not None
    return jaxguns.ordered_mode(
        jaxguns.agent_tables(_gun_table(state), state.gun["kit"]), *level0order.fire_flags(state.order.fire_mode)
    )


def _switch_times(state: Level0State, key: jax.Array) -> Any:
    """When each episode's order asks for the other gun (batch x 2): once at a uniform time of the first half, and in
    half of the episodes once more in the second half. Infinite for a bot with one gun and for a second switch that does
    not come."""
    batch = state.step.shape[0]
    k_first, k_second, k_back = jax.random.split(key, 3)
    # Whole steps, so that each time is the start of a step.
    half = state.steps // 2
    first = jnp.floor(jax.random.uniform(k_first, (batch,)) * half)
    second = half + jnp.floor(jax.random.uniform(k_second, (batch,)) * half)
    back = jax.random.uniform(k_back, (batch,)) < SWITCH_BACK_SHARE
    steps = jnp.stack([first, jnp.where(back, second, jnp.inf)], axis=1)
    carried = state.gun["list_kit"][:, 0, 1] >= 0
    return jnp.where(carried[:, None], steps * state.dt[:, None], jnp.inf).astype(jnp.float32)


def _with_follow_ups(state: Level0State, config: Level0Config, key: jax.Array) -> Level0State:
    """`state` with each episode's follow-up order drawn (`Level0Config.follow_up_share`, movement orders only): half
    the share on arrival and half mid-route. An episode with one has its first goal at a drawn share
    (`FIRST_GOAL_SHARES`) of the usual goal distance, and the follow-up goal at the usual goal. A mid-route follow-up
    is given at a uniform time within the first leg's `ideal_seconds`."""
    batch = state.step.shape[0]
    total = goal_distance(state)
    share = config.follow_up_share if config.order_stage == "movement" else 0.0
    k_kind, k_share, k_time = jax.random.split(key, 3)
    u = jax.random.uniform(k_kind, (batch,))
    kind = jnp.where(u < share / 2.0, FOLLOW_ON_ARRIVAL, jnp.where(u < share, FOLLOW_MID_ROUTE, FOLLOW_NONE)).astype(
        jnp.int32
    )
    low, high = FIRST_GOAL_SHARES
    first = jnp.where(
        kind != FOLLOW_NONE, total * jax.random.uniform(k_share, (batch,), minval=low, maxval=high), total
    )
    state = state._replace(
        follow_up=kind,
        follow_goal=state.goal,
        goal=jax.vmap(_route_point)(state.route, state.route_arc, first),
        leg_start=jnp.zeros(batch, jnp.float32),
        leg_distance=jnp.where(kind != FOLLOW_NONE, first, jnp.nan).astype(jnp.float32),
    )
    return state._replace(follow_time=jax.random.uniform(k_time, (batch,)) * ideal_seconds(state))


def _trigger_fields(config: Level0Config, tables: MapTables) -> dict[str, Any]:
    """The triggers that hurt, for a new batch in which nobody has touched one yet."""
    if not config.falling or tables.hurts is None:
        return {}
    count = tables.hurts[2].shape[1]
    touched = jnp.zeros((config.batch, 2, count), jnp.bool_)
    return {"hurts": tables.hurts, "hurting": (jnp.zeros((config.batch, count), jnp.int32), touched, touched)}


def _climb_fields(config: Level0Config, tables: MapTables) -> dict[str, Any]:
    """The ladder fields of a new batch: only the shared ladder table without `ladder_training`, else also no bot
    on a ladder, and each learner at the route's start. With `orders` the learner's place on the route is kept
    without ladders too: a movement order's move point is searched from it (`_route_ordered`)."""
    if not config.ladder_training:
        start = {"route_at": jnp.zeros(config.batch, jnp.int32)} if config.orders else {}
        return {"ladder_ends": tables.ladder_ends, "water": tables.water, **start}
    return {
        "ladder_ends": tables.ladder_ends,
        "water": tables.water,
        "climb_link": jnp.full((config.batch, 2), -1, jnp.int32),
        "climb_time": jnp.zeros((config.batch, 2), jnp.int32),
        "route_at": jnp.zeros(config.batch, jnp.int32),
    }


def ladder_seconds(foot: Any, top: Any) -> tuple[Any, Any, Any]:
    """The mount, climb and dismount seconds of a ladder from `foot` to `top` (the measured values of
    `mapgen.sim.ladders`, by direction, and the climb at `LADDER_SPEED`)."""
    up = top[..., 2] > foot[..., 2]
    mount = jnp.where(up, ladders.MOUNT_UP_SECONDS, ladders.MOUNT_DOWN_SECONDS)
    dismount = jnp.where(up, ladders.DISMOUNT_UP_SECONDS, ladders.DISMOUNT_DOWN_SECONDS)
    return mount, jnp.abs(top[..., 2] - foot[..., 2]) / LADDER_SPEED, dismount


def on_the_ladder(ends: Any, link: Any, steps: Any, dt: Any) -> Any:
    """Whether each bot's move type is the ladder's: from the end of its mount to the end of its climb. `ends` is
    K x 2 x 3 (foot and top of each slot), `link` and `steps` are `climb_link` and `climb_time`. The dismount seconds
    are the fall to the floor after the bot has left the ladder."""
    foot_top = ends[jnp.maximum(link, 0)]
    mount, climb, _ = ladder_seconds(foot_top[..., 0, :], foot_top[..., 1, :])
    seconds = steps * dt
    return (link >= 0) & (seconds >= mount) & (seconds < mount + climb)


def ladder_steps(foot: Any, top: Any, dt: Any) -> Any:
    """The whole steps a bot spends on a ladder from `foot` to `top`: its mount, climb and dismount seconds rounded
    up to steps of `dt`. `climb_ladders` counts steps and `_timed_arc` allows the same number."""
    mount, climb, dismount = ladder_seconds(foot, top)
    return jnp.ceil((mount + climb + dismount) / dt).astype(jnp.int32)


# The least dot product between a bot's horizontal direction and the ladder's direction for a mount by facing: the
# server's `ladder_mountdot` (default 0.5, read from `server_srv.so`: the `ConVar` built at offset 0x11ffc9 of
# its global initialiser has the default string "0.5"). `CINSGameMovement::OnLadder` (0x2232a0) lets a player on the
# ground in the standing stance (stance 0) mount only when the horizontal view direction dotted with the ladder
# face's normal is at least this value (60 degrees). The bot's move direction stands in for the view direction.
MOUNT_COSINE: Final = 0.5


def ladder_faces(state: Level0State, here: jax.Array, far: jax.Array, centers: jax.Array) -> jax.Array:
    """`ladder_face_directions` on one episode's map."""
    return ladder_face_directions(state.bounds[state.map_id], here, far, centers)


def ladder_face_directions(bounds: jax.Array, here: jax.Array, far: jax.Array, centers: jax.Array) -> jax.Array:
    """The horizontal unit direction into the face of each ladder of area `here` (its neighbour slots `far`): the
    axis along which the two areas' rectangles are apart (the nav ladder's face is on that border), pointing to the
    far area. An area without a rectangle, or a zero gap on both axes, falls back to the centre-to-centre direction."""
    src, dst = bounds[here][None, :], bounds[jnp.maximum(far, 0)]
    gap_x = jnp.maximum(src[:, 0] - dst[:, 2], dst[:, 0] - src[:, 2])
    gap_y = jnp.maximum(src[:, 1] - dst[:, 3], dst[:, 1] - src[:, 3])
    run = (centers[jnp.maximum(far, 0)] - centers[here])[:, :2]
    side = jnp.stack(
        [dst[:, 0] + dst[:, 2] - src[:, 0] - src[:, 2], dst[:, 1] + dst[:, 3] - src[:, 1] - src[:, 3]], axis=-1
    )
    along_x = gap_x >= gap_y
    face = jnp.where(
        along_x[:, None],
        jnp.stack([jnp.sign(side[:, 0]), jnp.zeros_like(side[:, 0])], axis=-1),
        jnp.stack([jnp.zeros_like(side[:, 1]), jnp.sign(side[:, 1])], axis=-1),
    )
    has_rect = (src[:, 2] > src[:, 0]) & (src[:, 3] > src[:, 1]) & (dst[:, 2] > dst[:, 0]) & (dst[:, 3] > dst[:, 1])
    usable = has_rect & (jnp.maximum(gap_x, gap_y) >= 0.0) & (jnp.linalg.norm(face, axis=-1) > 0.0)
    unit_run = run / jnp.maximum(jnp.linalg.norm(run, axis=-1, keepdims=True), 1e-6)
    out: jax.Array = jnp.where(usable[:, None], face, unit_run)
    return out


class EpisodeLadders(NamedTuple):
    """The ladders of one map as `climb_on_ladders` reads them: `ends` R x D x 2 x 3 (each row is one area's ladder
    slots: foot and top, NaN for an unused slot), `links` R x D (the area at each slot's other end), `areas` R (each
    row's area), `bounds` A x 4, `centers` A x 3, `area_count` (the areas in use) and `dt` (the step in seconds)."""

    ends: jax.Array
    links: jax.Array
    areas: jax.Array
    bounds: jax.Array
    centers: jax.Array
    area_count: jax.Array
    dt: Any


def climb_ladders(  # noqa: PLR0917 - mapped over the bots by position
    state: Level0State,
    positions: jax.Array,
    heading: jax.Array,
    going: jax.Array,
    ahead: jax.Array,
    crouched: jax.Array,
    view: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """`climb_on_ladders` on one episode's ladders and its two bots' `climb_link` and `climb_time`."""
    ladders = EpisodeLadders(
        state.ladder_ends[state.map_id],
        state.links[state.map_id],
        jnp.arange(state.links.shape[1]),
        state.bounds[state.map_id],
        episode_centers(state),
        state.area_count,
        state.dt,
    )
    link, time = state.climb_link, state.climb_time
    return climb_on_ladders(ladders, positions, heading, going, ahead, crouched, view, link, time)


def climb_on_ladders(  # noqa: PLR0917 - mapped over the bots by position
    state: EpisodeLadders,
    positions: jax.Array,
    heading: jax.Array,
    going: jax.Array,
    ahead: jax.Array,
    crouched: jax.Array,
    view: jax.Array,
    climb_link: jax.Array,
    climb_time: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The bots (N x 3 `positions`, where the mover put them this step) with the ladders of one map (`state`)
    applied, and their new `climb_link` and `climb_time`.

    A bot not on a ladder mounts a ladder link when it is within `LADDER_REACH` of the link's foot (in x and y, and
    less than a stair step above or below it; the nearest such foot counts), its route takes it (`ahead`, the point of
    its route it heads for) to the area at the link's other end, it moves (`going`, toward `heading`) into the ladder,
    and it looks (`view`, the yaw in degrees, or NaN for a bot that looks where it goes) within `MOUNT_COSINE` of the
    ladder's face (`ladder_faces`), from the near side of the foot or within the hull's half width past it (its hull
    still touches the ladder), and only standing (`crouched` False). It then stands at the foot for the mount time,
    moves straight up or down at `LADDER_SPEED`, stands at the far end for the dismount time, and steps off there: the
    next step the motor moves it from the far end. The step it steps off counts the time it has been on the ladder."""
    links = state.links.reshape(-1)
    degree = state.links.shape[1]
    centers, count = state.centers, state.area_count
    flat_ends = state.ends.reshape(-1, 2, 3)

    def one(  # noqa: PLR0917 - mapped over the bots by position
        position: jax.Array,
        point: jax.Array,
        wants: jax.Array,
        link: jax.Array,
        time: jax.Array,
        route_point: jax.Array,
        crouch: jax.Array,
        yaw: jax.Array,
    ) -> Any:
        # The ladder whose foot the bot is at and whose far area its route goes to. The bot's own area does not count:
        # at the edge of a large area the nearest centre is that of a small area beside it.
        offsets = position - flat_ends[:, 0]
        reach = jnp.linalg.norm(offsets[:, :2], axis=-1)
        near = (reach <= LADDER_REACH) & (jnp.abs(offsets[:, 2]) <= STEP_HEIGHT)  # False for a NaN foot
        takes = (links >= 0) & (links == _area_of(centers, count, route_point))
        found = near & takes
        slot = jnp.argmin(jnp.where(found, reach, jnp.inf))
        # It moves into the ladder and looks at it, on the near side of the foot, as the game mounts it. Where the move
        # point's nearest area lies does not matter.
        face = ladder_face_directions(state.bounds, state.areas[slot // degree], links[slot][None], centers)[0]
        heading_xy = (point - position)[:2]
        looks = jnp.stack([jnp.cos(jnp.radians(yaw)), jnp.sin(jnp.radians(yaw))])
        looks = jnp.where(jnp.isnan(yaw), heading_xy / jnp.maximum(jnp.linalg.norm(heading_xy), 1e-6), looks)
        facing = (face @ looks >= MOUNT_COSINE) & (face @ heading_xy > 0.0) & ~crouch
        approaching = offsets[slot, :2] @ face <= hullfield.HULL_HALF_WIDTH
        mounts = found[slot] & facing & approaching & wants & (link < 0)
        link = jnp.where(mounts, slot, link)
        on = link >= 0
        bottom, top = flat_ends[jnp.maximum(link, 0), 0], flat_ends[jnp.maximum(link, 0), 1]
        # The step it mounts starts its time on the ladder; each later step adds one step's time.
        # Steps are counted whole, so the step it leaves on is `ladder_steps`, the count `_timed_arc` allows.
        steps = jnp.where(on & mounts, 0, jnp.where(on, time + 1, 0)).astype(jnp.int32)
        mount, climb, _ = ladder_seconds(bottom, top)
        share = jnp.clip((steps * state.dt - mount) / jnp.maximum(climb, 1e-6), 0.0, 1.0)
        at = bottom + (top - bottom) * share
        off = on & (steps >= ladder_steps(bottom, top, state.dt))
        new_position = jnp.where(on, at, position)
        return new_position, jnp.where(off, -1, link).astype(jnp.int32), steps

    result: tuple[jax.Array, jax.Array, jax.Array] = jax.vmap(one)(
        positions, heading, going, climb_link, climb_time, ahead, crouched, view
    )
    return result


def step(state: Level0State, action: IntentArrays) -> StepResult:
    """Play one step of every episode with the policy's intents `action` (leading batch axis)."""
    result: StepResult = _step_batch(state, action)
    return result


Policy = Callable[[Observation, jax.Array], IntentArrays]


def scripted_policy(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted level-0 controller: walk to the route's next waypoint, aim at the target and keep
    firing. The gun model limits the rounds; the motor turns the view back from each kick."""
    batch = obs.time.shape[0]
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_),
        move_point=obs.waypoint,
        aim_at=jnp.full(batch, TARGET, jnp.int32),
        fire=jnp.ones(batch, jnp.bool_),
        # It reloads only when its order says so (level 1 decides when).
        reload=scripted_reload(obs),
    )


def scripted_reload(obs: Observation) -> jax.Array:
    """The scripted bot's reload request: its order's reload (after the conflict rows), never one of its own, as level
    0 reloads only when level 1 orders it. False without an order."""
    if obs.order is None:
        return jnp.zeros(obs.time.shape[0], jnp.bool_)
    return jnp.asarray(obs.order.reload, jnp.bool_)


def walking_policy(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted controller of the movement stage: walk to the route's next waypoint (with orders, the order's
    move point: the scripted bot and the learner follow the same orders) and look nowhere in
    particular, so a target on the map never pulls the view and nothing is fired."""
    intents = scripted_policy(obs, key)._replace(
        aim_at=jnp.full(obs.time.shape[0], -1, jnp.int32), fire=jnp.zeros(obs.time.shape[0], jnp.bool_)
    )
    return intents if obs.order is None else intents._replace(move_point=obs.order.move_point)


# The policies that hold no state and close over nothing, so `rollout` can compile them into one scan (a policy
# built per call, such as a trained network's, would compile again on every call).
_SCANNABLE_POLICIES: Final[set[Any]] = {scripted_policy, walking_policy}


def scannable(policy: Policy) -> Policy:
    """Marks a module's own `policy` as one that `rollout` may compile into its scan."""
    _SCANNABLE_POLICIES.add(policy)
    return policy


class Rollout(NamedTuple):
    """Every step of a batch of episodes: leading axes steps, then batch."""

    observations: Observation
    actions: IntentArrays
    rewards: Any
    info: StepInfo
    # Each episode's own step limit (None: every episode runs the whole rollout).
    lengths: Any = None
    # Each episode's goal point (batch x 3, Hammer units), for a rollout that knows it (None: not recorded).
    goal: Any = None
    # How many ticks of full-speed walking along the route the goal lies at (batch; fractional).
    goal_tick: Any = None


def rollout(key: jax.Array, config: Level0Config, policy: Policy) -> Rollout:
    """Play `config.batch` whole episodes with `policy`. The observations are those the actions saw."""
    k_reset, k_policy = jax.random.split(key)
    state, obs = reset(k_reset, config)
    # An episode with a follow-up order ends at the follow-up's goal, the usual goal along the route.
    lengths, goal = state.steps, state.goal if state.follow_goal is None else state.follow_goal
    goal_tick = (
        lengths.astype(jnp.float32) * jnp.float32(GOAL_FRACTION)
        if config.goal_ranges or config.orders  # with orders the goal lies 0.8 of the episode at the ordered pace
        else jnp.full(lengths.shape, _goal_distance(config) / (RUN_SPEED * config.dt), jnp.float32)
    )
    # Scan to the bound the programs are sized for, then keep the episode's own steps: the first `config.steps` of a
    # longer scan are those of a scan of exactly that length (a split of keys keeps its first keys), so every
    # held-out weapon and class shares one compiled scan.
    keys = jax.random.split(k_policy, config.step_bound)
    if policy in _SCANNABLE_POLICIES:
        observations, actions, rewards, infos = _scan_steps(policy, state, obs, keys)
        if config.step_bound != config.steps:
            observations, actions, rewards, infos = jax.tree.map(
                lambda leaf: leaf[: config.steps], (observations, actions, rewards, infos)
            )
        return Rollout(observations, actions, rewards, infos, lengths, goal, goal_tick)
    keys = keys[: config.steps]
    observations, actions, rewards, infos = [], [], [], []
    for k in keys:
        action = policy(obs, k)
        result = step(state, action)
        observations.append(obs)
        actions.append(action)
        rewards.append(result.reward)
        infos.append(result.info)
        state, obs = result.state, result.observation

    def stack(items: list[Any]) -> Any:
        return jax.tree.map(lambda *xs: jnp.stack(xs), *items)

    return Rollout(stack(observations), stack(actions), jnp.stack(rewards), stack(infos), lengths, goal, goal_tick)


@functools.partial(jax.jit, static_argnums=(0,))
def _scan_steps(
    policy: Policy, state: Level0State, obs: Observation, keys: jax.Array
) -> tuple[Observation, IntentArrays, jax.Array, StepInfo]:
    """Every step of a rollout as one compiled `lax.scan`, so a GPU pays one launch per rollout, not one per step."""

    def body(carry: tuple[Level0State, Observation], k: jax.Array) -> Any:
        state, obs = carry
        action = policy(obs, k)
        result = _step_batch(state, action)
        return (result.state, result.observation), (obs, action, result.reward, result.info)

    _, out = jax.lax.scan(body, (state, obs), keys)
    return out


# The ground speed (units per second) from which a step counts as a run: halfway between the walk and the run speed.
RUN_FLOOR: Final = (WALK_SPEED + RUN_SPEED) / 2


# The keys `order_fire_scores` can report.
ORDER_FIRE_KEYS: Final = ("fire_on_target_run", "ordered_fire_rate", "rounds_against_order")


def order_fire_scores(info: StepInfo, dt: float) -> dict[str, float]:
    """How the fire matches the order (empty without `orders`; steps are the first axis).

    `rounds_against_order` is the mean rounds per episode fired while the order, after the conflict rows, says
    fire = no. `ordered_fire_rate` is the rounds per second over the counted steps in
    sight where the order says fire = yes, leaving out the steps with the weapon lowered: a lowered weapon fires
    nothing whatever the bot does, so those steps say nothing of it (left out when no step qualifies).
    `fire_on_target_run` is the share of the rounds fired in sight at a ground speed of at least `RUN_FLOOR` that the
    simulator scored as hits (left out when there is none): a bot may shoot at the ordered run speed."""
    if info.order_fire is None or info.fired is None:
        return {}
    fired = np.asarray(info.fired, np.float64)
    ordered = np.asarray(info.order_fire, np.bool_)
    out = {"rounds_against_order": float((fired * ~ordered).sum() / max(fired.shape[1], 1))}
    lowered = np.zeros_like(ordered) if info.lowered is None else np.asarray(info.lowered, np.bool_)
    steps = np.asarray(info.counted) & np.asarray(info.in_sight) & ordered & ~lowered
    running = (
        np.asarray(info.counted)
        & np.asarray(info.in_sight)
        & (fired > 0)
        & (np.asarray(info.speed, np.float64) >= RUN_FLOOR)
    )
    if running.any():
        out["fire_on_target_run"] = float(np.asarray(info.hit)[running].mean())
    if steps.any():
        out["ordered_fire_rate"] = float((fired * steps).sum() / (steps.sum() * dt))
    return out


def sight_scores(info: StepInfo, dt: float) -> dict[str, float]:
    """The hit measures that leave out the steps with the target out of sight (steps are the first axis).

    `hit_rate_in_sight` is the hits over the counted steps in sight that ask for fire (`fire_asked`);
    `hits_per_visible_second` is the hits over the seconds of those steps; `sight_share` is the share of counted
    steps with the target in sight; `fire_rate` is the rounds fired in the counted steps in sight per second of them
    (left out when the info has no count); `reload_share` is the share of those steps with a reload under way (left
    out without a gun)."""
    counted = np.asarray(info.counted)
    seen = counted & np.asarray(info.in_sight)
    asked = fire_asked(info) & np.asarray(info.in_sight)
    hits, chances = int((np.asarray(info.hit) & asked).sum()), int(asked.sum())
    visible = int(seen.sum())
    fire = {}
    if info.reloading is not None:
        fire["reload_share"] = float((np.asarray(info.reloading) & seen).sum() / max(visible, 1))
    if info.fired is not None:
        fire["fire_rate"] = float((np.asarray(info.fired, np.float64) * seen).sum() / max(visible * dt, 1e-9))
    return {
        **fire,
        **order_fire_scores(info, dt),
        "hit_rate_in_sight": float(hits / max(chances, 1)),
        "hits_per_visible_second": float(hits / max(chances * dt, 1e-9)),
        "sight_share": float(visible / max(int(counted.sum()), 1)),
    }


def kill_scores(played: Rollout, dt: float) -> dict[str, float]:
    """The measures of a target that can die (`Level0Config.target_health`); empty without it.

    `time_to_kill` is the mean seconds until the target is dead (the episode length for an episode that does not
    kill it); lower is better. `damage_per_round` is the health removed over the rounds fired, summed over the
    episodes (0 with no round fired); higher is better."""
    info = played.info
    if info.damage is None:
        return {}
    killed = np.asarray(info.killed)
    steps = killed.shape[0]
    first = np.where(killed.any(axis=0), (killed.argmax(axis=0) + 1) * dt, steps * dt)
    return {
        "time_to_kill": float(first.mean()),
        "damage_per_round": float(np.asarray(info.damage).sum() / max(float(np.asarray(info.rounds).sum()), 1.0)),
    }


def reward_breakdown(played: Rollout, weights: Mapping[str, float]) -> dict[str, float]:
    """The mean over the episodes of what the goal and fall terms paid and what the rest of the return is.

    `goal` is the goal weight on the step the bot first reached its goal, `fall` minus the fall weight times
    the share of a full health its falls cost, both over each episode's own steps. `rest` is the mean return less those
    two: the time cost, plus the hit term when the stage weights it. The three sum to the mean return of
    `trainer.episode_returns`."""
    info = played.info
    rewards = np.asarray(played.rewards, np.float64)
    reached = np.asarray(info.reached)
    lost = np.asarray(info.fall_health, np.float64) / hullfield.FALL_FULL_HEALTH
    if played.lengths is not None:
        inside = np.arange(rewards.shape[0])[:, None] < np.asarray(played.lengths)[None, :]
    else:
        inside = np.ones(rewards.shape, bool)
    first = reached & ~np.concatenate([np.zeros_like(reached[:1]), reached[:-1]]) & inside
    goal = float(weights.get("goal", 0.0)) * first.sum(axis=0)
    fall = -float(weights.get("fall", 0.0)) * (lost * inside).sum(axis=0)
    total = np.where(inside, rewards, 0.0).sum(axis=0)
    return {
        "reward_goal": float(goal.mean()),
        "reward_fall": float(fall.mean()),
        "reward_rest": float((total - goal - fall).mean()),
    }


def launcher_counts(played: Rollout, config: Level0Config) -> dict[str, float]:
    """The launcher diagnostics of a rollout of a stage with a launcher mix (none without one), as counts: for each
    range bucket (`mapgen.sim.ranges`, by the distance at the shot) the launcher rounds fired and the hits among them
    (`launcher_rounds_<bucket>`, `launcher_hits_<bucket>`), and the launcher rounds fired inside their arming
    distance (`launcher_rounds_inside_arming`)."""
    info = played.info
    if info.launcher_kind is None or not config.mixes_launcher:
        return {}
    kind = np.asarray(info.launcher_kind)
    distance = np.asarray(info.launcher_range)
    rounds = (np.asarray(info.fired) > 0) & (kind > 0)
    hits = rounds & np.asarray(info.hit)
    arming = np.asarray([0.0, *(level0guns.launcher_values(row)["arming_distance"] for row in config.launcher_mix)])
    out = {"launcher_rounds_inside_arming": float((rounds & (distance < arming[kind])).sum())}
    for name, low, high in RANGE_BUCKETS:
        chosen = rounds & (distance >= low) & (distance < high)
        out[f"launcher_rounds_{name}"] = float(chosen.sum())
        out[f"launcher_hits_{name}"] = float((hits & chosen).sum())
    return dict(sorted(out.items()))


def launcher_rates(counts: Mapping[str, float]) -> dict[str, float | None]:
    """`launcher_hit_rate_<bucket>` from the counts of `launcher_counts`: the hits over the rounds fired in the
    bucket, None when no round was fired there (not measured, never 0)."""
    if not counts:
        return {}
    return {
        f"launcher_hit_rate_{name}": (
            round(counts[f"launcher_hits_{name}"] / counts[f"launcher_rounds_{name}"], 4)
            if counts[f"launcher_rounds_{name}"]
            else None
        )
        for name, _, _ in RANGE_BUCKETS
    }


def launcher_scores(played: Rollout, config: Level0Config) -> dict[str, float | None]:
    """The counts and the hit rates of the launcher diagnostics of a rollout (`launcher_counts`, `launcher_rates`).
    They are diagnostics, not rules: the stage still scores a shot by the gun's hit-box test, which a real round's
    flight and arming do not follow."""
    counts = launcher_counts(played, config)
    return dict(sorted({**counts, **launcher_rates(counts)}.items()))


def mean_path_error(info: StepInfo) -> float:
    """The mean path-following error (units) over the steps the episodes were running."""
    error = np.asarray(info.path_error, np.float64)
    if info.running is None:
        return float(error.mean())
    running = np.asarray(info.running, np.bool_)
    return float((error * running).sum() / max(int(running.sum()), 1))


def scores(played: Rollout, dt: float = 0.1) -> dict[str, float]:
    """The mean path-following error (units), the hit rate over the counted steps of a rollout and the hit
    measures of the steps in sight (`sight_scores`)."""
    info = played.info
    counted = np.asarray(info.counted)
    hits = np.asarray(info.hit) & counted
    return {
        "path_error": mean_path_error(info),
        "hit_rate": float(hits.sum() / max(int(counted.sum()), 1)),
        **sight_scores(info, dt),
        **kill_scores(played, dt),
    }


__all__ = [
    "KNOBS",
    "LEARNER",
    "LEVEL0_STAGE",
    "LINE_DIRECTIONS",
    "LINE_RANGE",
    "ORDER_FIRE_KEYS",
    "TARGET",
    "Level0Config",
    "Level0EnvError",
    "Level0State",
    "MapTables",
    "Observation",
    "Policy",
    "Rollout",
    "Setups",
    "StepInfo",
    "StepResult",
    "kill_scores",
    "launcher_counts",
    "launcher_rates",
    "launcher_scores",
    "level0_input",
    "map_tables",
    "mean_path_error",
    "order_fire_scores",
    "peek_line_point",
    "placed",
    "practice_reload",
    "reset",
    "reset_counted",
    "reset_setups",
    "reward_breakdown",
    "rollout",
    "scannable",
    "scores",
    "scripted_policy",
    "scripted_reload",
    "setup_totals",
    "sight_scores",
    "sight_share",
    "step",
    "teacher_view",
    "with_tables",
    "within_reach",
    "without_tables",
]
