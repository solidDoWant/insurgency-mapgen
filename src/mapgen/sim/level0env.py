"""The level-0 training environment: short micro-scenarios on micro-maps, with skill knobs sampled per episode.

Each episode puts one learning agent (id 0) and one passive target (id 1) on a micro-map of
`mapgen.sim.micromaps`, or on a region of a stock map (`mapgen.sim.regions`) when the configuration
has `region_sources`: the areas have their own heights, so routes climb stairs and ladders. The agent
has a route, a seeded walk over the map's areas, and is scored on how close it stays to where the route
says it should be at each moment (the route walked at `MAX_SPEED`). The target walks its own seeded
walk with no reversals at `MAX_SPEED` and never shoots. The agent is also scored on hits: a step where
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
 sets it; `mapgen.sim.positionalexam`), and the target never fires.

`reset(key, config)` and `step(state, action)` work on a batch of episodes; `scripted_policy` is the
scripted level-0 controller with the signature of a policy, `policy(obs, key) -> action`.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import hullfield, hullroutes, jaxcache, level0guns, level0recoil, rays, target_styles
from mapgen.sim.core import TICK
from mapgen.sim.curriculum import LEVEL0_STAGE, TERRAIN_KINDS
from mapgen.sim.features import CurriculumStage
from mapgen.sim.guns import Gun
from mapgen.sim.jaxmotor import (
    NO_PRIMITIVE,
    PEEK,
    PIE_CORNER,
    IntentArrays,
    MotorState,
    idle_intents,
    lagged_point,
    motor_state,
    motor_step,
    teacher_view_change,
    to_world,
)
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.map import EYE_HEIGHT
from mapgen.sim.micromaps import JITTER, SPACING, MicroMap, micro_maps, split
from mapgen.sim.ranges import RANGE_BUCKETS, RANGE_NAMES
from mapgen.sim.regions import LINK_SAMPLES, MAX_AREAS, RADIUS, SIGHT_GRID, Region, RegionSource, sample_regions
from mapgen.sim.settings import DEFAULT_KNOBS
from mapgen.sim.terrain import edge_terrain

logger = logging.getLogger(__name__)

# Folded into a reset key to draw the target's movement styles without moving any other draw.
STYLE_STREAM = 0x57
# Folded into a reset key to draw each episode's range bucket, once for all the redraws of its setup.
RANGE_STREAM = 0x58

jaxcache.configure()

LEARNER, TARGET = 0, 1
# The knobs the stage samples, in the order of `Observation.knobs`.
KNOBS: Final = ("reaction_time", "aim_spread", "tracking_lag", "decision_noise")
# A bot this close to a waypoint, measured along the ground, has reached it: the ground sets the bot's height,
# which need not equal the height of the area centre the waypoint is at.
REACHED: Final = 1.0
# A bot whose hull the mesh stopped this step has reached a waypoint this close: the nav mesh puts some
# waypoints nearer a wall corner than the hull's half width, so the hull can never come within `REACHED`.
BLOCKED_REACH: Final = hullfield.CELL
# The mesh stopped a hull when it ends a step this far (units, along the ground) from where the motor moved it.
BLOCKED_SLACK: Final = 0.5
# Route points are counted for areas no closer than this, so a region of small nav areas still has enough.
MIN_ROUTE_SPACING: Final = 32.0
# A target on another floor is at least this many units above or below the bot.
VERTICAL_GAP: Final = 48.0
# The target starts at least this far (units, centre to centre) from the bot's start: three hull widths (a hull is
# 34 wide), about the closest two players stand when neither is pushing the other, and clear of an overlap.
MIN_START_SEPARATION: Final = 100.0
# The goal of an episode is the route's point that the scripted mover reaches after this share of the episode.
GOAL_FRACTION: Final = 0.8
# The bot has reached the goal within this distance of it.
REACH_RADIUS: Final = 48.0


def within_reach(position: Any, goal: Any) -> Any:
    """Whether `position` (last axis x, y, z) is within `REACH_RADIUS` of `goal` along the ground and less than
    `VERTICAL_GAP` from it in height: the ground sets a bot's height, which differs from the height of the area
    centre the goal is at."""
    offset = jnp.asarray(position) - jnp.asarray(goal)
    return (jnp.linalg.norm(offset[..., :2], axis=-1) <= REACH_RADIUS) & (jnp.abs(offset[..., 2]) < VERTICAL_GAP)


# The bot has fallen when it is this far below the route's point of that moment.
FALL_DEPTH: Final = 96.0
# Reward terms in the order of `Level0State.weights`. Only the first two are required; the rest default to 0.
REWARD_TERMS: Final = ("path_error", "hit", "goal", "time", "fall", "exposed")
# An episode is playable when the target is in sight from the scripted route for at least this share of the steps.
MIN_SIGHT_SHARE: Final = 0.3
# A setup that fails its validity rule is drawn again this many times at most, then the last draw is kept.
SETUP_ATTEMPTS: Final = 8


class Level0EnvError(ValueError):
    """A configuration the environment cannot run."""


RAY_STEP: Final = rays.STEP
DEFAULT_RAY_STEP: Final = 32.0


@dataclass(frozen=True)
class Level0Config:
    """The configuration of the level-0 stage: maps, episode length, knob ranges and reward weights."""

    stage: CurriculumStage = LEVEL0_STAGE
    batch: int = 64
    # Play the hold-out maps (exams) instead of the training maps.
    holdout: bool = False
    episode_seconds: float = 5.0
    dt: float = 0.1
    map_sizes: Mapping[str, tuple[int, ...]] = field(
        default_factory=lambda: {"corridor": (4, 8, 16), "corner": (4, 8, 16), "rooms": (2, 3)}
    )
    map_seeds: int = 4
    # name -> (lowest, highest), sampled uniformly per agent and episode; lower is better for each.
    knob_ranges: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "reaction_time": (0.15, 0.6),
            "aim_spread": (0.5, 4.0),
            "tracking_lag": (0.05, 0.3),
            "decision_noise": (0.0, 0.2),
        }
    )
    turn_rate: float = DEFAULT_KNOBS.turn_rate
    # Reward per step: -path_error x (units from the route's point) + hit x (1 on a hit).
    # Optional terms (0 when absent): + goal x (1 on the step the bot first reaches the goal), - time x
    # (seconds until it has), - fall x (1 for each step it is fallen).
    # `exposed`: - exposed x (1 for each step the target's area sees the agent's).
    reward_weights: Mapping[str, float] = field(default_factory=lambda: {"path_error": 0.01, "hit": 1.0})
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
    terrain_shares: Mapping[str, float] = field(default_factory=lambda: {"slope": 0.15, "stairs": 0.15, "drop": 0.15})
    # The share of episodes whose target starts in each range bucket (`mapgen.sim.ranges`), measured from the bot's
    # start; the remainder is drawn without a range rule. A bucket no setup of the drawn map holds falls back to
    # any area (counted in `Setups.range_fallbacks`).
    range_shares: Mapping[str, float] = field(
        default_factory=lambda: {name: 1 / len(RANGE_NAMES) for name in RANGE_NAMES}
    )
    # The ring of local perception rays (`mapgen.sim.rays`): how many (0 gives the policy none) and how many decisions
    # a full sweep of the ring takes (each decision refreshes 1/`ray_refresh` of it; the rest keep their values).
    # The defaults (with rays on) are the in-game setting: 2,560 traces a second for 32 rays.
    rays: int = 0
    ray_refresh: int = 8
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
    # With `guns` full: the share of episodes (0 to 1) whose gun starts with a clip drawn uniformly from 1 to the
    # magazine size (the bot's estimate starts right), so a bot meets an empty gun early in an episode.
    start_rounds: float = 0.0
    # Let the hull walk through a displacement flagged "no hull collision" (a player falls through it), as the game
    # does. Off: such a displacement counts as solid ground, as it always did. The default follows
    # `hullfield.HONOUR_NO_HULL_ENV`, so the training fields and the route links switch together.
    honour_no_hull: bool = field(default_factory=hullfield.honour_no_hull_setting)
    # Let the learner lean (the Q and E keys, `IntentArrays.lean`). Off: no bot has a lean state and a lean intent
    # changes nothing. On: the target's view of the learner and the learner's shots and sight start from the leaned
    # head and shot start (`mapgen.sim.jaxmotor.lean_shot_offset`).
    lean: bool = False
    # Let the learner crouch by choice (`IntentArrays.crouch` from the policy). On: the learner has an eye height
    # that follows its stance, which its sight, its exposure and the target's sight of its head use. Off: its eye
    # is always the standing one.
    crouch: bool = False
    # A folder that keeps the sampled regions between runs (see `sample_regions`).
    region_cache: Path | None = field(default=None, compare=False, repr=False)
    _regions: dict[bool, tuple[Region, ...]] = field(default_factory=dict, init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if sorted(self.knob_ranges) != sorted(KNOBS):
            raise Level0EnvError(f"knob_ranges must name exactly {list(KNOBS)}")
        for name, (low, high) in self.knob_ranges.items():
            if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low <= high):
                raise Level0EnvError(f"knob range {name} must be finite with 0 <= low <= high, not {(low, high)}")
        names = set(self.reward_weights)
        if not {"hit", "path_error"} <= names or not names <= set(REWARD_TERMS):
            raise Level0EnvError(f"reward_weights must name hit and path_error, and may name {list(REWARD_TERMS[2:])}")
        shares = self.terrain_shares
        if not set(shares) <= set(TERRAIN_KINDS) - {"flat"} or not all(v >= 0.0 for v in shares.values()):
            raise Level0EnvError("terrain_shares must name non-flat terrain kinds with shares of 0 or more")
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
        if self.batch < 1 or not (self.dt > 0.0) or not (self.episode_seconds >= self.dt):
            raise Level0EnvError("batch must be at least 1 and episode_seconds at least one step of dt > 0")

    def _check_gun(self) -> None:
        if self.guns not in level0guns.GUN_MODES:
            raise Level0EnvError(f"guns must be one of {list(level0guns.GUN_MODES)}, not {self.guns!r}")
        if not 0.0 <= self.start_rounds <= 1.0:
            raise Level0EnvError(f"start_rounds must be a share from 0 to 1, not {self.start_rounds}")
        if self.guns != "off":
            if abs(self.dt - TICK) > 1e-9:
                raise Level0EnvError(f"a gun plays in steps of {TICK} s, not dt {self.dt}")
            try:
                level0guns.learner_gun(self.weapon, self.gun)
            except ValueError as error:
                raise Level0EnvError(str(error)) from error

    @property
    def steps(self) -> int:
        return round(self.episode_seconds / self.dt)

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
                )
            return self._regions[self.holdout]
        training, holdout = split(micro_maps(dict(self.map_sizes), self.map_seeds))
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
    magazines: Any = None  # the carried magazines that hold rounds (the loose rounds of a round-by-round weapon)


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
    primitives: Any  # the intents may carry a primitive
    slides: Any  # the intents may carry a slide (the stage's `slide` switch)
    map_id: Any  # index into `Level0Config.maps()`
    motors: MotorState  # batch x 2 (learner, target)
    route: Any  # R x 3
    route_arc: Any  # R: route length up to each point
    progress: Any  # the learner's next waypoint
    followed: Any  # the next route point the learner has not passed within REACH_RADIUS (it counts the goal's walk)
    target_route: Any  # R x 3
    target_next: Any
    decision_noise: Any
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
    hull_origin: Any  # 2 or 3: the corner of the episode's map's field, and the base height of a packed one
    has_hull: Any  # the episode's map has a field: the hull moves against the mesh, else on the nav ground
    has_target: Any  # the episode has a target (else it is parked, unseen and unhittable)
    ray_dist: Any  # N: the ring's last values (`mapgen.sim.rays`), N = 0 without a ring
    ray_floor: Any  # N
    ray_low: Any  # N
    ray_refresh: Any  # the decisions a full sweep of the ring takes
    # The learner's gun (None with `guns` off): its state as `mapgen.sim.jaxguns` keeps it with one agent, the gun
    # catalogue of one row (shared), and whether the rounds are unlimited (the `aim` mode).
    gun: Any = None
    gun_table: Any = None
    gun_unlimited: Any = None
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
    "gun_table",
    "recoil_table",
    "ray_stride",
    "ray_reach",
    "ray_heights",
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
    stripped = [s._replace(**dict.fromkeys(SHARED_FIELDS)) for s in states]  # type: ignore[arg-type]
    result: Level0State = jax.tree.map(fn, *stripped)._replace(**shared)
    return result


class StepInfo(NamedTuple):
    """The terms behind a step's reward."""

    path_error: Any
    hit: Any
    # The step began after the reaction time: it counts for the hit rate.
    counted: Any
    reached: Any  # the bot has reached the goal by the end of the step
    fell: Any  # the bot is fallen at the end of the step
    exposed: Any  # the target's eye sees the agent's eye
    map_id: Any  # index into `Level0Config.maps()` of the map the episode is played on
    style: Any  # the target's movement style this step (index of `target_styles.STYLES`)
    in_sight: Any  # the agent's eye sees the target at the end of the step (what its hit needs)
    goal_done: Any = False  # the episode has ended on its goal reward: the bots are frozen from the next step on
    # With a gun (else None): the rounds the gun fired this step, and whether the step is a badly timed one for the
    # gun: the enemy is in sight and the bot began a reload with rounds still in the clip, or the clip began the
    # step empty.
    shots: Any = None
    bad_reload: Any = None


class StepResult(NamedTuple):
    state: Level0State
    observation: Observation
    reward: Any
    done: Any
    info: StepInfo


def _route_points(config: Level0Config) -> int:
    """Route points enough for an episode at `MAX_SPEED` on the shortest possible area spacing."""
    spacing = SPACING - 2 * JITTER if config.region_sources is None and config.fixed_maps is None else MIN_ROUTE_SPACING
    return max(math.ceil(MAX_SPEED * config.episode_seconds / spacing) + 2, config.min_route_points or 0)


def route_points(config: Level0Config) -> int:
    """How many points each route of the configuration has."""
    return _route_points(config)


def _goal_distance(config: Level0Config) -> float:
    return MAX_SPEED * config.episode_seconds * GOAL_FRACTION


def _history_length(config: Level0Config) -> int:
    return math.floor(config.knob_ranges["decision_noise"][1] / config.dt + 1e-6) + 1


def _seen_length(config: Level0Config) -> int:
    """Target positions enough to look back the longest tracking lag and one step before it."""
    return math.ceil(config.knob_ranges["tracking_lag"][1] / config.dt - 1e-6) + 3


def _wrap(degrees: Any) -> Any:
    return (degrees + 180.0) % 360.0 - 180.0


# The walkable ground is the strip along each link and the disc at each centre, this share of the median
# link length wide on each side: the same ground the replay player draws.
GROUND_HALF_WIDTH: Final = 0.275


def _half_width(m: MicroMap | Region) -> float:
    spans = sorted(
        float(np.linalg.norm(m.centers[a][:2] - m.centers[b][:2])) for a, near in enumerate(m.neighbors) for b in near
    )
    return GROUND_HALF_WIDTH * (spans[len(spans) // 2] if spans else 100.0)


def _terrain_array(maps: tuple[MicroMap | Region, ...], degree: int, areas: int) -> np.ndarray:
    """For each map, area and neighbour slot, the index in `TERRAIN_KINDS` of the edge there; -1 where no edge."""
    out = np.full((len(maps), areas, degree), -1, np.int8)
    for i, m in enumerate(maps):
        kinds = getattr(m, "edge_kinds", {})
        for a, near in enumerate(m.neighbors):
            for slot, b in enumerate(near):
                delta = np.asarray(m.centers[b], float) - np.asarray(m.centers[a], float)
                kind = edge_terrain(kinds.get((a, b), "walk"), float(delta[2]), float(np.hypot(delta[0], delta[1])))
                out[i, a, slot] = TERRAIN_KINDS.index(kind)
    return out


def _edge_table(terrain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each terrain kind, the flat indices (into `terrain`) of its edges, padded with 0, and how many there
    are: drawing an edge of a kind is then one random index, not a scan of every edge of every map."""
    kinds = len(TERRAIN_KINDS)
    flat = terrain.reshape(-1)
    counts = np.asarray([int((flat == k).sum()) for k in range(kinds)], np.int32)
    table = np.zeros((kinds, max(1, int(counts.max()))), np.int32)
    for k in range(kinds):
        table[k, : counts[k]] = np.flatnonzero(flat == k)
    return table, counts


def table_shape(config: Level0Config) -> tuple[int, int]:
    """The areas and neighbour slots each map's table of the configuration is padded to."""
    maps = config.maps()
    areas = max(*(len(m.centers) for m in maps), config.min_areas or 0)
    degree = max(*(len(n) for m in maps for n in m.neighbors), config.min_degree or 0)
    return areas, degree


def hull_cells(config: Level0Config) -> tuple[int, int]:
    """The cells along x and y each map's hull field of the configuration is padded to."""
    floors = _hull_arrays(config.maps(), config.region_sources, config.honour_no_hull, config.min_hull_cells)[0]
    return floors.shape[1], floors.shape[2]


def _map_arrays(maps: tuple[MicroMap | Region, ...], areas: int, degree: int) -> tuple[np.ndarray, ...]:
    centers = np.zeros((len(maps), areas, 3), np.float32)
    neighbors = np.full((len(maps), areas, degree), -1, np.int32)
    counts = np.zeros(len(maps), np.int32)
    # A micro-map is open ground: every area sees every other.
    visible = np.ones((len(maps), areas, areas), np.bool_)
    bounds = np.zeros((len(maps), areas, 4), np.float32)
    sight = np.ones((len(maps), areas, areas, SIGHT_GRID, SIGHT_GRID), np.bool_)
    floors = np.zeros((len(maps), areas, SIGHT_GRID, SIGHT_GRID), np.float32)
    link_floors = np.zeros((len(maps), areas, degree, LINK_SAMPLES), np.float32)
    along = np.linspace(0.0, 1.0, LINK_SAMPLES, dtype=np.float32)
    for i, m in enumerate(maps):
        centers[i, : len(m.centers)] = m.centers
        # Without a mesh the floor of a link runs straight from one centre height to the other.
        heights = np.asarray(m.centers, np.float32)[:, 2]
        for a, near in enumerate(m.neighbors):
            for j, b in enumerate(near):
                link_floors[i, a, j] = heights[a] + (heights[b] - heights[a]) * along
        floors[i, : len(m.centers)] = np.asarray(m.centers, np.float32)[:, 2, None, None]
        counts[i] = len(m.centers)
        for a, near in enumerate(m.neighbors):
            neighbors[i, a, : len(near)] = near
        if isinstance(m, Region):
            n = len(m.centers)
            visible[i, :n, :n] = m.visible
            if m.sight is None or m.bounds is None:
                sight[i, :n, :n] = m.visible[:, :, None, None]
            else:
                sight[i, :n, :n] = m.sight
                bounds[i, :n] = m.bounds
                if m.floors is not None:
                    floors[i, :n] = m.floors
            if m.link_floors is not None:
                for a, near in enumerate(m.neighbors):
                    link_floors[i, a, : len(near)] = m.link_floors[a, : len(near)]
    half_width = np.asarray([_half_width(m) for m in maps], np.float32)
    terrain = _terrain_array(maps, degree, areas)
    return centers, neighbors, counts, visible, bounds, sight, half_width, terrain, floors, link_floors


# The hull fields built in this process, by region name: a field depends only on the region and its mesh.
_FIELDS: dict[tuple[str, tuple[int, ...], bool], hullfield.HullField] = {}
# The gathered triangles of the last mesh of each stock map, with the mesh they were gathered from.
_TRIANGLES: dict[tuple[str, bool], tuple[object, hullfield.MeshTriangles]] = {}


def _triangles(map_name: str, mesh: CollisionMesh, honour_no_hull: bool = False) -> hullfield.MeshTriangles:
    """The triangles of `mesh`, gathered once for all the regions cut from its map."""
    key = (map_name, honour_no_hull)
    kept = _TRIANGLES.get(key)
    if kept is None or kept[0] is not mesh:
        kept = (mesh, hullfield.mesh_triangles(mesh, honour_no_hull=honour_no_hull))
        _TRIANGLES[key] = kept
    return kept[1]


def _hull_arrays(
    maps: tuple[MicroMap | Region, ...],
    sources: Mapping[str, RegionSource] | None,
    honour_no_hull: bool = False,
    min_cells: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each map, its hull field padded to the largest (floors -inf past its end), its corner, and whether
    it has one: a region whose source has a collision mesh does, a micro-map does not."""
    fields: list[hullfield.HullField | None] = []
    for m in maps:
        mesh = None if sources is None or not isinstance(m, Region) else sources[m.map_name].mesh
        if mesh is None or not isinstance(m, Region) or m.bounds is None:
            fields.append(None)
            continue
        if (m.name, m.area_ids, honour_no_hull) not in _FIELDS:
            box = np.concatenate([m.bounds[:, :2].min(axis=0), m.bounds[:, 2:].max(axis=0)]).astype(np.float64)
            box += np.array([-1.0, -1.0, 1.0, 1.0]) * hullfield.PAD
            span = (float(m.centers[:, 2].min()) - hullfield.PAD * 4, float(m.centers[:, 2].max()) + hullfield.PAD * 4)
            # The field depends only on the region and its mesh, so it is built on the host even when the
            # caller is being traced.
            with jax.ensure_compile_time_eval():
                triangles = _triangles(m.map_name, mesh, honour_no_hull)
                _FIELDS[m.name, m.area_ids, honour_no_hull] = hullfield.build_field(triangles, box, span)
        fields.append(_FIELDS[m.name, m.area_ids, honour_no_hull])
    nx = max([f.floors.shape[0] for f in fields if f is not None], default=1)
    ny = max([f.floors.shape[1] for f in fields if f is not None], default=1)
    if min_cells is not None:
        nx, ny = max(nx, min_cells[0]), max(ny, min_cells[1])
    floors = np.full((len(maps), nx, ny, hullfield.LAYERS), -np.inf, np.float32)
    free = np.zeros((len(maps), nx, ny, hullfield.LAYERS), np.float32)
    origin = np.zeros((len(maps), 2), np.float32)
    has = np.zeros(len(maps), np.bool_)
    for i, f in enumerate(fields):
        if f is not None:
            floors[i, : f.floors.shape[0], : f.floors.shape[1]] = f.floors
            free[i, : f.free.shape[0], : f.free.shape[1]] = f.free
            origin[i], has[i] = f.origin, True
    return floors, free, origin, has


# The nav links a standing hull passes on each region's field, by region name and its areas (area x neighbour slot).
_PASSABLE: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}


def route_links(
    maps: tuple[MicroMap | Region, ...], neighbors: np.ndarray, hulls: tuple[np.ndarray, ...]
) -> np.ndarray:
    """`neighbors` with the links a route may take: on a map with a hull field (`hulls`, from `_hull_arrays`),
    only the links `hullroutes.passable_links` keeps; the others become -1. A route needs the motor to follow it, and
    the motor cannot jump or climb a ladder."""
    floors, free, origin, has = hulls
    out = neighbors.copy()
    for i, m in enumerate(maps):
        if not has[i]:
            continue
        key = (m.name, tuple(getattr(m, "area_ids", ())))
        if key not in _PASSABLE:
            # The table depends only on the region and its field, so it is computed on the host even when
            # the caller is being traced.
            with jax.ensure_compile_time_eval():
                _PASSABLE[key] = _passable(m, (floors[i], free[i], origin[i]))
            total = sum(len(near) for near in m.neighbors)
            removed = total - int(_PASSABLE[key].sum())
            logger.info("route links of %s: %d of %d removed (the hull cannot pass them)", m.name, removed, total)
        ok = _PASSABLE[key]
        part = out[i, : ok.shape[0], : ok.shape[1]]
        out[i, : ok.shape[0], : ok.shape[1]] = np.where(ok, part, -1)
    return out


def _passable(m: MicroMap | Region, grid: tuple[np.ndarray, ...]) -> np.ndarray:
    degree = max((len(near) for near in m.neighbors), default=0)
    ok = np.zeros((len(m.centers), degree), np.bool_)
    slots = [(a, slot, b) for a, near in enumerate(m.neighbors) for slot, b in enumerate(near)]
    passes = hullroutes.passable_links(grid, np.asarray(m.centers, np.float32), [(a, b) for a, _, b in slots])
    for (a, slot, _), good in zip(slots, passes, strict=True):
        ok[a, slot] = good
    return ok


def grounded(state: Level0State, start: jax.Array, end: jax.Array, crouched: jax.Array) -> jax.Array:
    """Where a bot standing at `start` that the motor moved to `end` ends the step. On a map with a hull field,
    its hull (crouched or standing) moves against the collision mesh (`hullfield.hull_move_substeps`): it cannot
    end inside solid space, climbs at most a stair step and falls down a drop. Without a field it is put on the
    nav ground (`on_ground`)."""
    height = jnp.where(crouched, hullfield.STANCE_HEIGHTS[1], hullfield.STANCE_HEIGHTS[0])
    hull = hullfield.hull_move_substeps((state.hull_heights, None, state.hull_origin, state.map_id), start, end, height)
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
    nearest = start + along * t[..., None]
    offset = point[:2] - nearest
    distance = jnp.linalg.norm(offset, axis=-1)
    pulled = nearest + offset * (jnp.minimum(state.half_width, distance) / jnp.maximum(distance, 1e-6))[..., None]
    floor = jnp.where(links >= 0, link_floor_at(state.link_floors[state.map_id], t), centers[:, None, 2])
    cost = jnp.where(here[:, None], jnp.maximum(distance - state.half_width, 0.0), jnp.inf)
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
    x0, y0, x1, y1 = state.bounds[state.map_id, area]
    last = SIGHT_GRID - 1
    ix = jnp.clip(jnp.round((point[0] - x0) / jnp.maximum(x1 - x0, 1e-3) * last), 0, last).astype(jnp.int32)
    iy = jnp.clip(jnp.round((point[1] - y0) / jnp.maximum(y1 - y0, 1e-3) * last), 0, last).astype(jnp.int32)
    return jnp.asarray(state.sight[state.map_id, target_area, area, ix, iy])


def area_of(state: Level0State, point: jax.Array) -> jax.Array:
    """The index of the area of `state`'s map nearest `point`."""
    return _area_of(episode_centers(state), state.area_count, point)


def episode_centers(state: Level0State) -> jax.Array:
    """A x 3: the area centres of the episode's map (`state` is one episode, inside `map_episodes`)."""
    return jnp.asarray(state.centers[state.map_id])


def _area_of(centers: jax.Array, count: jax.Array, point: jax.Array) -> jax.Array:
    """The index of the area whose centre is nearest `point` in 3D, among the first `count` areas."""
    distance = jnp.linalg.norm(centers - point, axis=-1)
    return jnp.argmin(jnp.where(jnp.arange(centers.shape[0]) < count, distance, jnp.inf))


def _walk(
    key: jax.Array, start: jax.Array, neighbors: jax.Array, length: int, previous: jax.Array | int = -1
) -> jax.Array:
    """A seeded walk of `length` areas from `start` that turns back only at a dead end (`previous` is the area
    it came from, -1 for none), and stays where no link leads out."""

    # The walk is unrolled: on a GPU each pass of a device loop is a launch of its own, and a reset walks three
    # routes for each of its setup draws. The draws of `jax.random.categorical` (Gumbel noise and an argmax)
    # are made before the walk, so the unrolled steps hold no random generator and compile quickly.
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

    _, rest = jax.lax.scan(one, (start, jnp.int32(previous), start), noise, unroll=True)
    return jnp.concatenate([start[None], rest])


def _arc(points: jax.Array) -> jax.Array:
    lengths = jnp.linalg.norm(points[1:] - points[:-1], axis=-1)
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
) -> tuple[Any, ...]:
    k_map, k_start, k_route, k_tstart, k_troute, k_knobs, k_yaw, k_next = jax.random.split(key, 8)
    map_id = jax.random.randint(k_map, (), 0, centers.shape[0])
    start = jax.random.randint(k_start, (), 0, counts[map_id])
    # Stratify by terrain: a share of the episodes starts on an edge of a drawn kind, picked among all such edges
    # of all maps. The kind flat (or one no map has) leaves the map and start as drawn above.
    k_kind, k_edge = jax.random.split(jax.random.fold_in(key, 1))
    kind = jax.random.uniform(k_kind, ()) < jnp.cumsum(shares)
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
    target_start = jax.random.categorical(k_tstart, jnp.where(allowed, 0.0, -jnp.inf))
    plain = _walk(k_route, start, neighbors[map_id], route_points)
    first = neighbors[map_id][start, f_slot]
    onward = _walk(k_route, first, neighbors[map_id], route_points - 1, start)
    route = centers[map_id][jnp.where(forced, jnp.concatenate([start[None], onward]), plain)]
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
    return k_next, map_id, motors, route, _arc(route), target_route, knobs[3], past, centers[map_id], count, fallback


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


def eye_height(motor: MotorState) -> jax.Array:
    """The height of a bot's eye above its origin: its stance's, or the standing one without an eye state."""
    return jnp.float32(EYE_HEIGHT) if motor.eye is None else motor.eye


def sight_clear(grid: tuple[Any, ...], from_eye: jax.Array, to_eye: jax.Array) -> jax.Array:
    """Whether the line between two eyes stays in open space of the hull field `grid`: a bot that crouches
    behind low cover is hidden from an eye that sees over it standing."""
    return hullfield.hull_sight(grid, from_eye, to_eye)


def _in_sight(state: Level0State) -> jax.Array:
    """Whether the learner's eye sees the target now. A leaning learner looks from where its shots start, and a
    crouched one from its lower eye."""
    mine = jax.tree.map(lambda a: a[LEARNER], state.motors)
    learner, _ = leaned_points(mine)
    target = state.motors.position[TARGET]
    by_area = seen_from(state, area_of(state, learner), target)
    # The area table is coarser than the walls: the eye line must also stay in open space of the hull field.
    up = jnp.array([0.0, 0.0, 1.0])
    clear = sight_clear(
        (state.hull_heights, None, state.hull_origin, state.map_id),
        learner + up * eye_height(mine),
        target + up * EYE_HEIGHT,
    )
    result: jax.Array = state.has_target & by_area & (clear | ~state.has_hull)
    return result


def _remember(state: Level0State, seen: jax.Array | None = None, ring: bool | None = False) -> Level0State:
    """`state` with the target's position added to the agent's memory when it is in sight (`seen`, else
    `_in_sight`), and unchanged when it is not: the agent knows only what it sees. `ring`: False casts this
    decision's share of the ring, True the whole ring (a reset), None none (the caller casts it later)."""
    if seen is None:
        seen = _in_sight(state)
    times = jnp.roll(state.seen_times, 1).at[0].set(state.time)
    points = jnp.roll(state.seen_points, 1, axis=0).at[0].set(state.motors.position[TARGET])
    state = state._replace(
        seen_times=jnp.where(seen, times, state.seen_times),
        seen_points=jnp.where(seen, points, state.seen_points),
    )
    return state if ring is None else _sweep(state, ring)


def _sweep(state: Level0State, whole_ring: bool = False) -> Level0State:
    """`state` with this decision's share of the ring's rays cast anew from the bot's place (all of them with
    `whole_ring`, as at a reset); the other rays keep their values."""
    count = state.ray_dist.shape[-1]
    if count == 0:
        return state
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    slots = jnp.arange(count) if whole_ring else rays.due(state.ray_stride, state.ray_refresh, state.step)
    dist, floor, low = rays.cast(
        grid, learner.position, learner.yaw, count, slots=slots, reach=state.ray_reach, heights=state.ray_heights
    )
    open_ground = ~state.has_hull
    dist, floor, low = (jnp.where(open_ground, v, 0.0) for v in (dist, floor, low))
    dist = jnp.where(open_ground, 1.0, dist)
    return state._replace(
        ray_dist=state.ray_dist.at[slots].set(dist),
        ray_floor=state.ray_floor.at[slots].set(floor),
        ray_low=state.ray_low.at[slots].set(low),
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
    """The share of the target's body points the learner's eye sees now. The area table must show the target,
    and where the map has a hull field each point's line must also stay in open space; without a field the
    share is 0 or 1. A leaning learner looks from where its shots start."""
    mine = jax.tree.map(lambda a: a[LEARNER], state.motors)
    learner, _ = leaned_points(mine)
    target = state.motors.position[TARGET]
    by_area = seen_from(state, area_of(state, learner), target)
    eye = jnp.array([0.0, 0.0, 1.0]) * eye_height(mine)
    heights = jnp.asarray(EXPOSURE_HEIGHTS, jnp.float32) * hullfield.STANCE_HEIGHTS[0]
    grid = (state.hull_heights, None, state.hull_origin, state.map_id)
    clear = jax.vmap(lambda h: hullfield.hull_sight(grid, learner + eye, target + jnp.array([0.0, 0.0, 1.0]) * h))(
        heights
    )
    share = jnp.where(state.has_hull, clear.mean(), 1.0)
    result: jax.Array = jnp.where(state.has_target & by_area, share, 0.0).astype(jnp.float32)
    return result


def _observe(state: Level0State, exposed: bool = True) -> Observation:
    """What the agent sees. With `exposed` false the exposure is left 0, for a caller that fills it in for the
    whole batch at once."""
    learner = jax.tree.map(lambda a: a[LEARNER], state.motors)
    target = jax.tree.map(lambda a: a[TARGET], state.motors)
    knobs = jnp.stack([learner.reaction_time, learner.aim_spread, learner.tracking_lag, state.decision_noise])
    learner_area = area_of(state, learner.position)
    target_area = area_of(state, target.position)
    when = state.time - learner.tracking_lag
    never = ~jnp.isfinite(state.seen_times[0])
    seen = jnp.where(never, learner.position, lagged_point(state.seen_times, state.seen_points, when))
    before = jnp.where(never, learner.position, lagged_point(state.seen_times, state.seen_points, when - state.dt))
    return Observation(
        time=state.time,
        position=learner.position,
        yaw=learner.yaw,
        pitch=learner.pitch,
        knobs=knobs,
        waypoint=state.route[state.progress],
        route_point=_route_point(state.route, state.route_arc, MAX_SPEED * state.time),
        target_position=target.position,
        target_visible=state.has_target & state.visible[state.map_id, learner_area, target_area],
        target_seen=seen,
        target_velocity=jnp.where(state.has_target, (seen - before) / state.dt - state.velocity, 0.0),
        target_age=jnp.where(never, 0.0, state.time - state.seen_times[0]).astype(jnp.float32),
        target_never_seen=never,
        view_rate=state.view_rate,
        speed=jnp.linalg.norm(state.velocity[:2]),
        # A fall of more than a stair step in one step is the air: a descent of stairs stays within it.
        on_ground=state.velocity[2] * state.dt > -hullfield.STEP_HEIGHT,
        exposure=_exposure(state) if exposed else jnp.zeros((), jnp.float32),
        last_choices=jnp.stack(
            [
                state.history.fire[0],
                state.history.primitive[0] == PEEK,
                state.history.primitive[0] == PIE_CORNER,
                state.history.primitive_side[0] > 0,
            ]
        ).astype(jnp.float32),
        ray_dist=state.ray_dist,
        ray_floor=state.ray_floor,
        ray_low=state.ray_low,
        **_gun_observation(state),
    )


def _gun_observation(state: Level0State) -> dict[str, Any]:
    if state.gun is None:
        return {}
    estimate, reloading, magazines = level0guns.observe(state.gun_table, state.gun)
    return {
        "ammo_estimate": estimate,
        "reloading": reloading,
        "magazines": magazines,
        "shot_wait": level0guns.shot_wait(state.gun),
    }


def _gun_fields(config: Level0Config, key: jax.Array) -> dict[str, Any]:
    """The gun's fields of a new batch: none with `guns` off."""
    if config.guns == "off":
        return {}
    tables, gun = level0guns.initial(level0guns.learner_gun(config.weapon, config.gun), config.batch)
    if config.guns == "full" and config.start_rounds > 0.0:
        gun = level0guns.partial_start(tables, gun, config.start_rounds, key)
    return {
        "gun": gun,
        "gun_table": tables,
        "gun_unlimited": jnp.full(config.batch, config.guns == "aim", jnp.bool_),
        "recoil": level0recoil.initial(config.batch),
        "recoil_table": level0recoil.table_of(
            config.weapon, cycle=level0guns.learner_gun(config.weapon, config.gun).cycle
        ),
    }


def _taught(intent: IntentArrays, primitives: jax.Array, slides: jax.Array) -> IntentArrays:
    """The intent with what the stage does not teach taken out: no nav-area move, and no primitive or slide
    unless allowed."""
    return intent._replace(
        slide=intent.slide & slides,
        primitive=jnp.where(primitives, intent.primitive, jnp.int32(NO_PRIMITIVE)),
        move_to=jnp.int32(-1),
        primitive_side=jnp.where(primitives, intent.primitive_side, jnp.int32(1)),
        primitive_point=jnp.where(primitives, intent.primitive_point, jnp.zeros(3, jnp.float32)),
    )


def _with_lean(motors: MotorState, lean: bool) -> MotorState:
    """The bots' motor states with an upright lean state when the lean switch is on, else unchanged."""
    if not lean:
        return motors
    upright = jnp.zeros(motors.yaw.shape, jnp.float32)
    return motors._replace(lean=upright, lean_offsets=jnp.zeros((*motors.yaw.shape, 3), jnp.float32))


def _with_crouch(motors: MotorState, crouch: bool) -> MotorState:
    """The bots' motor states with a standing eye state when the crouch switch is on, else unchanged."""
    if not crouch:
        return motors
    return motors._replace(eye=jnp.full(motors.yaw.shape, EYE_HEIGHT, jnp.float32))


def leaned_points(motor: MotorState) -> tuple[jax.Array, jax.Array]:
    """Where a bot's shot starts and where its head is: its position moved by its lean (its position as it is
    without a lean state, so the switch-off path computes exactly what it did before lean)."""
    if motor.lean_offsets is None:
        return motor.position, motor.position
    shot = motor.position + to_world(motor.yaw, motor.lean_offsets[:2])
    head = motor.position + to_world(motor.yaw, motor.lean_offsets[2])
    return shot, head


def _applied(state: Level0State, action: IntentArrays, key: jax.Array) -> tuple[IntentArrays, IntentArrays, Any]:
    """The new intent history, the intent applied this step (held back by the decision noise) and its lag.

    An intent with no view change asks for the motor's own aim: the history keeps its last view changes, and the
    applied intent carries none. With the lean switch off the history holds no lean and a lean intent is dropped;
    with it on, an intent with no lean asks for none."""
    if state.history.lean is None:
        action = action._replace(lean=None)
    elif action.lean is None:
        action = action._replace(lean=jnp.zeros(state.history.lean.shape[1:], jnp.int32))
    scripted = action.view_change is None
    if scripted:
        action = action._replace(view_change=state.history.view_change[0])
    history = jax.tree.map(lambda past, new: jnp.roll(past, 1, axis=0).at[0].set(new), state.history, action)
    size = state.history.fire.shape[0]
    most = jnp.minimum(jnp.floor(state.decision_noise / state.dt + 1e-6).astype(jnp.int32), size - 1)
    drawn = jax.random.randint(key, (), 0, most + 1)
    lag = jnp.minimum(drawn, state.lag + 1)
    applied = _taught(jax.tree.map(lambda past: past[lag], history), state.primitives, state.slides)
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


def _followed_to_goal(state: Level0State, progress: jax.Array) -> jax.Array:
    """Whether the learner, whose route points are passed up to `progress` (`Level0State.followed`), has walked
    the route up to the goal: being near the goal point is not enough when the route comes back to its start."""
    distance = MAX_SPEED * state.steps * state.dt * GOAL_FRACTION
    last = state.route.shape[0] - 1
    needed = jnp.minimum(jnp.searchsorted(state.route_arc, distance - 1e-3, side="left", method="compare_all"), last)
    result: jax.Array = progress >= needed
    return result


def _over(state: Level0State) -> jax.Array:
    """Whether the episode (or each episode of a batch) has ended on its goal reward."""
    result: jax.Array = state.reached & (state.weights[..., 2] > 0.0)
    return result


def _step_one(
    state: Level0State, motion: _Motion, positions: jax.Array, seen: jax.Array
) -> tuple[Level0State, Observation, Any, Any, StepInfo]:
    """One step of an episode, whose bots the motor moved as `motion` and the mover put at `positions` (learner,
    target), where the learner sees the target when `seen`. An episode with a goal reward ends the step the bot
    first reaches the goal: it is `done` from then on, the bot stays where it stopped and nothing more is paid."""
    over = _over(state)
    new, obs, reward, done, info = _play_step(state, motion, positions, seen)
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
    ended = new.reached & (new.weights[2] > 0.0)
    info = info._replace(reached=new.reached, goal_done=ended)
    return new, obs, jnp.where(over, 0.0, reward), done | ended, info


def waypoint_reached(state: Level0State, position: jax.Array, wanted: jax.Array, waypoint: jax.Array) -> jax.Array:
    """Whether a bot the mover put at `position` (the motor wanted `wanted`) has reached `waypoint`: within
    `REACHED` along the ground, or within `BLOCKED_REACH` when its hull was stopped by the mesh."""
    distance = jnp.linalg.norm((position - waypoint)[:2])
    blocked = state.has_hull & (jnp.linalg.norm((wanted - position)[:2]) > BLOCKED_SLACK)
    result: jax.Array = (distance <= REACHED) | (blocked & (distance <= BLOCKED_REACH))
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


def _motor_phase(state: Level0State, action: IntentArrays) -> _Motion:
    key, k_lag, k_learner, k_target = jax.random.split(state.key, 4)
    history, applied, lag = _applied(state, action, k_lag)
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
    if state.recoil is not None:
        # This step's bullets leave off the view by the aim punch of the earlier rounds and the weapon's spread.
        held = held._replace(
            punch=level0recoil.bullets_off(
                state.recoil_table,
                state.recoil,
                jax.random.fold_in(k_learner, 7),
                applied.crouch,
                jnp.linalg.norm(state.velocity),
            )
        )
    learner = motor_step(
        held,
        applied,
        now,
        state.dt,
        known,
        known_present,
        nowhere,
        no_walk,
        k_learner,
    )._replace(tracking_lag=before.tracking_lag)
    target = motor_step(target, target_intent, now, state.dt, agents, present, nowhere, no_walk, k_target)
    return _Motion(key, history, applied, lag, before, learner, target, crouch, style)


def _ground_batch(state: Level0State, motion: _Motion, targets: bool = True) -> jax.Array:
    """Where the bots of every episode (batch x 2 x 3: learner, target) end the step: `grounded` for each, with
    the hull's split move run only for the bots a wall blocked (`hullfield.hull_moves`). Without `targets` (no
    episode of the batch has one), only the learners move and every parked target stays where it is."""
    batch = motion.learner.position.shape[0]
    bots = 2 if targets else 1
    starts = jnp.stack([motion.before.position, state.motors.position[:, TARGET]][:bots], axis=1).reshape(-1, 3)
    ends = jnp.stack([motion.learner.position, motion.target.position][:bots], axis=1).reshape(-1, 3)
    crouched = jnp.stack([motion.applied.crouch, motion.crouch][:bots], axis=1).reshape(-1)
    heights = jnp.where(crouched, hullfield.STANCE_HEIGHTS[1], hullfield.STANCE_HEIGHTS[0])
    hull = hullfield.hull_moves(
        state.hull_heights,
        None,
        jnp.repeat(state.map_id, bots),
        jnp.repeat(state.hull_origin, bots, axis=0),
        starts,
        ends,
        heights,
        jnp.repeat(state.has_hull & ~_over(state), bots),
    ).reshape(batch, bots, 3)

    def with_nav() -> jax.Array:
        nav = jax.vmap(lambda s, e: jax.vmap(lambda p: on_ground(s, p))(e), in_axes=(EPISODE_AXES, 0))(
            state, ends.reshape(batch, bots, 3)
        )
        return jnp.where(state.has_hull[:, None, None], hull, nav)

    # The nav ground reads every link of the episode's map for each bot, the largest part of a step's memory
    # traffic, and a batch on regions with a mesh throws all of it away: run it only when an episode needs it.
    result: jax.Array = jax.lax.cond(jnp.all(state.has_hull), lambda: hull, with_nav)
    if not targets:
        result = jnp.concatenate([result, state.motors.position[:, TARGET][:, None]], axis=1)
    return result


def _play_step(
    state: Level0State, motion: _Motion, positions: jax.Array, seen: jax.Array
) -> tuple[Level0State, Observation, Any, Any, StepInfo]:
    key, history, applied, lag, before, learner, target, _, style = motion
    now = state.time
    # Nothing walks through a wall: the hull moves against the mesh, or onto the nav ground without one.
    learner_wanted, target_wanted = learner.position, target.position
    learner = learner._replace(position=positions[0])
    target = target._replace(position=positions[1])
    velocity = (learner.position - before.position) / state.dt
    view_rate = jnp.stack([_wrap(learner.yaw - before.yaw), learner.pitch - before.pitch]) / state.dt
    last = state.route.shape[0] - 1
    reached = waypoint_reached(state, learner.position, learner_wanted, state.route[state.progress])
    progress = jnp.where(reached, jnp.minimum(state.progress + 1, last), state.progress)
    target_reached = waypoint_reached(state, target.position, target_wanted, state.target_route[state.target_next])
    target_next = jnp.where(target_reached, jnp.minimum(state.target_next + 1, last), state.target_next)
    time = now + state.dt
    path_error = jnp.linalg.norm(learner.position - _route_point(state.route, state.route_arc, MAX_SPEED * time))
    # A leaning learner shoots from its leaned shot start and shows its leaned head.
    shot, head = leaned_points(learner)
    area = area_of(state, shot)
    visible = state.visible[state.map_id, area, area_of(state, target.position)]
    gun = state.gun
    shots: Any = None
    bad_reload_start: Any = None
    clip_empty: Any = None
    if gun is not None:
        before_clip, before_kind = gun["clip"][0], gun["kind"][0]
        key, k_gun = jax.random.split(key)
        gun, shots = level0guns.tick(
            state.gun_table,
            gun,
            unlimited=state.gun_unlimited,
            firing=applied.fire,
            reload=applied.reload,
            sees=visible & state.has_target,
            key=k_gun,
        )
        recoil, kick = level0recoil.after_shots(
            state.recoil_table, state.recoil, shots, jax.random.fold_in(k_gun, 7), state.dt
        )
        learner = learner._replace(
            yaw=learner.yaw + kick[0], pitch=learner.pitch + kick[1], fired=learner.fired & (shots > 0)
        )
        bad_reload_start = (
            applied.reload & (before_kind == 0) & (before_clip > 0) & (gun["kind"][0] != 0) & (gun["clip"][0] > 0)
        )
        clip_empty = before_clip == 0
    hit = learner.fired & visible & state.has_target
    counted = now >= learner.reaction_time
    # The walk counts each route point passed within REACH_RADIUS, not within a waypoint's exact radius: a learner
    # that follows the route by its pace point (or cuts a corner) walks it as much as one that lands on each point.
    followed = jnp.where(
        within_reach(learner.position, state.route[state.followed]),
        jnp.minimum(state.followed + 1, last),
        state.followed,
    )
    near = within_reach(learner.position, state.goal) & _followed_to_goal(state, followed)
    reached_now = near & ~state.reached
    route_now = _route_point(state.route, state.route_arc, MAX_SPEED * time)
    fell = learner.position[2] < route_now[2] - FALL_DEPTH
    exposed = state.has_target & seen_from(state, area_of(state, target.position), head)
    if learner.eye is not None:
        # The target's eye must also see the learner's own eye over the cover of the hull field.
        up = jnp.array([0.0, 0.0, 1.0])
        grid = (state.hull_heights, None, state.hull_origin, state.map_id)
        exposed = exposed & (
            sight_clear(grid, target.position + up * EYE_HEIGHT, head + up * learner.eye) | ~state.has_hull
        )
    reward = (
        -state.weights[0] * path_error
        + state.weights[1] * hit.astype(jnp.float32)
        + state.weights[2] * reached_now.astype(jnp.float32)
        - state.weights[3] * state.dt * (~state.reached).astype(jnp.float32)
        - state.weights[4] * fell.astype(jnp.float32)
        - state.weights[5] * exposed.astype(jnp.float32)
    )
    new = state._replace(
        key=key,
        step=state.step + 1,
        time=time,
        motors=jax.tree.map(lambda a, b: jnp.stack([a, b]), learner, target),
        progress=progress,
        followed=followed,
        target_next=target_next,
        history=history,
        lag=lag,
        reached=state.reached | near,
        velocity=velocity,
        view_rate=view_rate.astype(jnp.float32),
        gun=gun,
        recoil=recoil if gun is not None else None,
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
            fell,
            exposed,
            state.map_id,
            style,
            seen,
            jnp.bool_(False),
            shots,
            None if shots is None else seen & (bad_reload_start | clip_empty),
        ),
    )


@jax.jit
def _step_batch(state: Level0State, action: IntentArrays) -> StepResult:
    motion = jax.vmap(_motor_phase, in_axes=(EPISODE_AXES, 0))(state, action)

    # A parked target (no target in the episode) never moves and is never seen. When no episode of the batch
    # has a target, its hull moves and the eye lines to it, a third of the step's memory traffic, are skipped.
    # Only these two small results go through the branch: on a GPU, a branch that returns the whole state
    # copies every array of it on every step.
    targets = jnp.any(state.has_target)
    positions = jax.lax.cond(
        targets, lambda: _ground_batch(state, motion, True), lambda: _ground_batch(state, motion, False)
    )

    def sight() -> jax.Array:
        def one(s: Level0State, at: jax.Array) -> jax.Array:
            return _in_sight(s._replace(motors=s.motors._replace(position=at)))

        result: jax.Array = jax.vmap(one, in_axes=(EPISODE_AXES, 0))(state, positions)
        return result

    seen = jax.lax.cond(targets, sight, lambda: jnp.zeros(positions.shape[0], jnp.bool_))
    new, obs, reward, done, info = jax.vmap(
        _step_one, in_axes=(EPISODE_AXES, 0, 0, 0), out_axes=(EPISODE_AXES, 0, 0, 0, 0)
    )(state, motion, positions, seen)
    # Like the eye lines, the exposure is read for the whole batch or not at all: inside the per-episode map
    # a branch on one episode's target would run both sides.
    exposure = jax.lax.cond(
        targets,
        lambda: jax.vmap(_exposure, in_axes=(EPISODE_AXES,))(new),
        lambda: jnp.zeros(positions.shape[0], jnp.float32),
    )
    return StepResult(new, obs._replace(exposure=exposure), reward, done, info)


@functools.partial(jax.jit, static_argnums=(8, 9))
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
) -> tuple[Any, ...]:
    def one(k: jax.Array, bucket: jax.Array) -> tuple[Any, ...]:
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
        )

    result: tuple[Any, ...] = jax.vmap(one)(keys, buckets)
    return result


class MapTables(NamedTuple):
    """The tables of the maps a configuration plays, padded to one shape, as device arrays. `map_tables` builds
    them once for each set of maps; a compiled program takes them as an argument, so all programs share one copy
    instead of each holding its own as constants."""

    centers: Any  # M x A x 3
    links: Any  # M x A x D: the areas next to each area, -1 where none
    counts: Any  # M: the areas of each map
    visible: Any  # M x A x A
    bounds: Any  # M x A x 4
    sight: Any  # M x A x A x G x G
    half_width: Any  # M
    terrain: Any  # M x A x D: the terrain kind of each link a route may take, -1 elsewhere
    floors: Any  # M x A x G x G
    link_floors: Any  # M x A x D x LINK_SAMPLES
    hull_heights: Any  # M x X x Y x L x 2: the packed hull fields (`hullfield.pack_fields`)
    hull_origin: Any  # M x 3
    has_hull: Any  # M
    routes: Any  # M x A x D: `links` with only the links a route may take (`route_links`)
    edge_table: Any  # the links of each terrain kind (`_edge_table`)
    edge_counts: Any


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


# The tables built in this process, by the contents of the maps and the settings that shape them.
_TABLES: dict[tuple[Any, ...], MapTables] = {}


def map_tables(config: Level0Config) -> MapTables:
    """The tables of `config`'s maps on the device, built once for equal maps and settings even when the configs
    are new objects, and even when the caller is being traced."""
    maps = tuple(config.maps())
    shape = table_shape(config)
    cache_key = (
        _maps_fingerprint(maps),
        shape,
        config.region_sources is None,
        config.honour_no_hull,
        config.min_hull_cells,
    )
    kept = _TABLES.get(cache_key)
    if kept is not None:
        return kept
    with jax.ensure_compile_time_eval():
        arrays = _map_arrays(maps, *shape)
        hulls = _hull_arrays(maps, config.region_sources, config.honour_no_hull, config.min_hull_cells)
        hull_heights, hull_origin = hullfield.pack_fields(*hulls[:3])
        routes = route_links(maps, arrays[1], hulls)
        # A route starts on a drawn terrain kind only along a link it may take.
        terrain = np.where(routes >= 0, arrays[7], -1).astype(arrays[7].dtype)
        table, count_of = _edge_table(terrain)
        centers, neighbors, counts, visible, bounds, sight, half_width, _, floors, link_floors = arrays
        host = MapTables(
            centers=centers,
            links=neighbors,
            counts=counts,
            visible=visible,
            bounds=bounds,
            sight=sight,
            half_width=half_width,
            terrain=terrain,
            floors=floors,
            link_floors=link_floors,
            hull_heights=hull_heights,
            hull_origin=hull_origin,
            has_hull=hulls[3],
            routes=routes,
            edge_table=table,
            edge_counts=count_of,
        )
        # Only the device copy is kept: the host arrays are dropped when this returns.
        tables = MapTables._make(jax.device_put(np.asarray(a)) for a in host)
    _TABLES[cache_key] = tables
    return tables


def reset(key: jax.Array, config: Level0Config, tables: MapTables | None = None) -> tuple[Level0State, Observation]:
    """`config.batch` new episodes from `key`: maps of the configured side of the split, routes, targets
    and knobs. With `min_sight_share` set, a setup whose target is rarely in sight is drawn again. A compiled
    caller passes `tables` (`map_tables(config)`) as one of its arguments."""
    if isinstance(key, jax.core.Tracer):
        state, obs, _ = reset_counted(key, config, tables=tables)
        return state, obs
    tables = map_tables(config) if tables is None else tables
    state, obs, _ = _compiled_reset(config)(key, tables)
    return with_tables(state, tables), obs


_RESETS: dict[str, Callable[[jax.Array, MapTables], tuple[Level0State, Observation, Setups]]] = {}


def _maps_fingerprint(maps: tuple[MicroMap | Region, ...]) -> bytes:
    """A digest of the maps' contents: equal maps give equal bytes even when the objects are new."""
    digest = hashlib.sha256()
    for m in maps:
        digest.update(repr((type(m).__name__, getattr(m, "name", None), m.neighbors)).encode())
        digest.update(np.ascontiguousarray(m.centers).tobytes())
        for name in ("visible", "sight", "bounds", "floors", "link_floors"):
            table = getattr(m, name, None)
            if table is not None:
                digest.update(name.encode())
                digest.update(np.ascontiguousarray(table).tobytes())
        digest.update(repr(getattr(m, "area_ids", None)).encode())
        digest.update(repr(getattr(m, "edge_kinds", None)).encode())
    return digest.digest()


def reset_setups(key: jax.Array, config: Level0Config) -> Setups:
    """How many setups `reset(key, config)` kept and rejected for each map, from the same compiled program."""
    return _compiled_reset(config)(key, map_tables(config))[2]


def _compiled_reset(config: Level0Config) -> Callable[[jax.Array, MapTables], tuple[Level0State, Observation, Setups]]:
    """`reset` for `config` as one compiled program taking the key and the maps' tables and returning the state
    without them (`without_tables`), kept by the config text: called eagerly, the draw dispatches a few hundred
    small programs, each compiled on first use. A new key gives the same episodes as the eager draw."""
    cache_key = repr(config)
    kept = _RESETS.get(cache_key)
    if kept is not None:
        return kept

    def draw(k: jax.Array, tables: MapTables) -> tuple[Level0State, Observation, Setups]:
        state, obs, setups = reset_counted(k, config, tables=tables)
        return without_tables(state), obs, setups

    fn = jax.jit(draw)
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


def sight_share(state: Level0State, steps: int | None = None) -> jax.Array:
    """For each episode, the share of its steps in which the target (walking its route at `MAX_SPEED`, or
    standing) is in sight of the agent walking its route at `MAX_SPEED`: the setup's chance to score a hit."""

    steps = int(state.steps[0]) if steps is None else steps
    moments = jnp.arange(steps, dtype=jnp.float32) * state.dt[0]

    def seen(s: Level0State, target_arc: jax.Array, t: jax.Array) -> jax.Array:
        me = _route_point(s.route, s.route_arc, MAX_SPEED * t)
        target = _route_point(s.target_route, target_arc, MAX_SPEED * t)
        return seen_from(s, area_of(s, me), target)

    def share(s: Level0State) -> jax.Array:
        target_arc = _arc(s.target_route)
        return jax.vmap(lambda t: seen(s, target_arc, t))(moments).mean()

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


def reset_counted(
    key: jax.Array,
    config: Level0Config,
    setup: Callable[[Level0State, jax.Array], Level0State] | None = None,
    valid: Callable[[Level0State], jax.Array] | None = None,
    tables: MapTables | None = None,
) -> tuple[Level0State, Observation, Setups]:
    """`reset`, with the number of setups kept and rejected per map. `tables` are the maps' tables (default:
    `map_tables(config)`); a compiled caller passes them as an argument, so its program holds no copy of them.

    `setup` changes each drawn state (an exam's scenario) before it is judged. `valid` says which episodes are
    playable (default: the target is in sight for `config.min_sight_share` of the steps, or all when that is 0).
    A drawn walk that stops short (`route_whole`), whose goal is within reach of its start or whose target starts
    within `MIN_START_SEPARATION` of the bot is never valid; all
    are judged before `setup`.
    An episode whose setup is not valid is drawn again, up to `SETUP_ATTEMPTS` draws; the last draw stays if
    none was valid."""
    maps = len(config.maps())
    custom_valid = valid
    if valid is None:

        def valid(s: Level0State) -> jax.Array:
            if config.min_sight_share <= 0.0:
                return jnp.ones(s.step.shape, jnp.bool_)
            return sight_share(s, config.steps) >= config.min_sight_share

    # With no setup to move the bots and the default judge (which reads no ray), the ring is cast once, on the
    # episodes kept, not on every draw.
    defer_ring = setup is None and custom_valid is None and config.rays > 0
    draws = SETUP_ATTEMPTS
    state: Level0State | None = None
    fell = jnp.zeros(config.batch, jnp.bool_)
    buckets = _buckets(key, config)
    ok = jnp.zeros(config.batch, jnp.bool_)
    kept = jnp.zeros(maps, jnp.int32)
    rejected = jnp.zeros(maps, jnp.int32)
    near = jnp.zeros(maps, jnp.int32)
    for attempt, split_key in enumerate(jax.random.split(key, draws)):
        # The first draw uses `key` itself, so an episode that is valid at once is the one a single draw gives.
        k = key if attempt == 0 else split_key
        drawn, drawn_fell = _draw(k, config, buckets, whole_ring=not defer_ring, tables=tables)
        # The route check judges the drawn walk: a setup may hold a bot or target still on purpose.
        walks = route_whole(drawn) & ~within_reach(drawn.route[:, 0], drawn.goal)
        apart = _apart(drawn)
        walks = walks & apart
        if setup is not None:
            drawn = setup(drawn, jax.random.fold_in(k, 1))
        good = valid(drawn) & walks
        pending = ~ok
        last = attempt == draws - 1
        take = pending if (state is None or last) else pending & good
        state = drawn if state is None else _choose(take, drawn, state)
        fell = drawn_fell if attempt == 0 else jnp.where(take, drawn_fell, fell)
        kept = kept.at[drawn.map_id].add((pending & good).astype(jnp.int32))
        rejected = rejected.at[drawn.map_id].add((pending & ~good).astype(jnp.int32))
        near = near.at[drawn.map_id].add((pending & ~apart).astype(jnp.int32))
        ok = ok | good
        # Under `jit` the draws are all taken; eagerly, stop at the first draw that made every episode valid.
        if not isinstance(ok, jax.core.Tracer) and bool(ok.all()):
            break
    assert state is not None
    if defer_ring:
        state = jax.vmap(lambda e: _sweep(e, True), in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES)(state)
    unmet = jnp.zeros(maps, jnp.int32).at[state.map_id].add((~ok).astype(jnp.int32))
    fallbacks = jnp.zeros(maps, jnp.int32).at[state.map_id].add(fell.astype(jnp.int32))
    drawn_for = jnp.stack([(buckets == i).sum() for i in range(len(RANGE_NAMES))])
    fell_for = jnp.stack([((buckets == i) & fell).sum() for i in range(len(RANGE_NAMES))])
    return state, map_episodes(_observe, state), Setups(kept, rejected, unmet, fallbacks, near, drawn_for, fell_for)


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


def _draw(
    key: jax.Array,
    config: Level0Config,
    buckets: jax.Array,
    whole_ring: bool = True,
    tables: MapTables | None = None,
) -> tuple[Level0State, jax.Array]:
    """`config.batch` new episodes from `key` with the range bucket of each, and which of them found no area in
    their bucket. No validity rule. Without `whole_ring` the ring is left empty for the caller to cast. `tables`
    are the maps' tables (default: `map_tables(config)`)."""
    t = map_tables(config) if tables is None else tables
    centers, neighbors, counts, visible, bounds, sight = t.centers, t.links, t.counts, t.visible, t.bounds, t.sight
    half_width, terrain, floors, link_floors = t.half_width, t.terrain, t.floors, t.link_floors
    hull_heights, hull_origin, has_hull = t.hull_heights, t.hull_origin, t.has_hull
    shares = jnp.asarray([config.terrain_shares.get(k, 0.0) for k in TERRAIN_KINDS], jnp.float32)
    ranges = jnp.asarray([config.knob_ranges[name] for name in KNOBS], jnp.float32)
    route_points, history = _route_points(config), _history_length(config)
    seen = _seen_length(config)

    keys = jax.random.split(key, config.batch)
    k_next, map_id, motors, route, arc, target_route, noise, past, _, episode_count, fell_back = _reset_batch(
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
    )
    batch = config.batch
    styles, timing = target_styles.draw(jax.random.fold_in(key, STYLE_STREAM), batch)
    if not config.with_target:
        # The draws above stay as they are, so the learner's episode is the same with or without a target.
        parked = motors.position[:, LEARNER]
        motors = motors._replace(position=motors.position.at[:, TARGET].set(parked))
        target_route = jnp.broadcast_to(parked[:, None], target_route.shape)
    state = Level0State(
        key=k_next,
        step=jnp.zeros(batch, jnp.int32),
        time=jnp.zeros(batch, jnp.float32),
        steps=jnp.full(batch, config.steps, jnp.int32),
        dt=jnp.full(batch, config.dt, jnp.float32),
        weights=jnp.tile(
            jnp.asarray([config.reward_weights.get(t, 0.0) for t in REWARD_TERMS], jnp.float32), (batch, 1)
        ),
        goal=jax.vmap(_route_point, in_axes=(0, 0, None))(route, arc, jnp.float32(_goal_distance(config))),
        reached=jnp.zeros(batch, jnp.bool_),
        primitives=jnp.full(batch, config.primitives, jnp.bool_),
        slides=jnp.full(batch, config.stage.features.slide, jnp.bool_),
        map_id=map_id,
        motors=_with_crouch(
            _with_lean(
                motors if config.guns == "off" else motors._replace(punch=jnp.zeros((batch, 2, 2), jnp.float32)),
                config.lean,
            ),
            config.crouch,
        ),
        route=route,
        route_arc=arc,
        progress=jnp.zeros(batch, jnp.int32),
        followed=jnp.zeros(batch, jnp.int32),
        target_route=target_route,
        target_next=jnp.zeros(batch, jnp.int32),
        decision_noise=noise,
        history=past if not config.lean else past._replace(lean=jnp.zeros(past.fire.shape, jnp.int32)),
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
        hull_origin=hull_origin[map_id],
        has_hull=has_hull[map_id],
        has_target=jnp.full(batch, config.with_target, jnp.bool_),
        ray_dist=jnp.zeros((batch, config.rays), jnp.float32),
        ray_floor=jnp.zeros((batch, config.rays), jnp.float32),
        ray_low=jnp.zeros((batch, config.rays), jnp.float32),
        ray_refresh=jnp.full(batch, config.ray_refresh, jnp.int32),
        ray_stride=rays.stride(config.rays, config.ray_refresh),
        ray_reach=rays.reach_samples(config.ray_step),
        ray_heights=rays.stance_heights(config.ray_crouch),
        **_gun_fields(config, jax.random.fold_in(key, 9)),
    )
    result: Level0State = jax.vmap(
        lambda s: _remember(s, None, True if whole_ring else None), in_axes=(EPISODE_AXES,), out_axes=EPISODE_AXES
    )(state)
    return result, fell_back


def step(state: Level0State, action: IntentArrays) -> StepResult:
    """Play one step of every episode with the policy's intents `action` (leading batch axis)."""
    result: StepResult = _step_batch(state, action)
    return result


Policy = Callable[[Observation, jax.Array], IntentArrays]


def scripted_policy(obs: Observation, key: jax.Array) -> IntentArrays:
    """The scripted level-0 controller: walk to the route's next waypoint, aim at the target and fire."""
    batch = obs.time.shape[0]
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_),
        move_point=obs.waypoint,
        aim_at=jnp.full(batch, TARGET, jnp.int32),
        fire=jnp.ones(batch, jnp.bool_),
        # With a gun the scripted bot reloads once its own count says the gun is empty.
        reload=jnp.zeros(batch, jnp.bool_) if obs.ammo_estimate is None else obs.ammo_estimate < 0.5,
    )


class Rollout(NamedTuple):
    """Every step of a batch of episodes: leading axes steps, then batch."""

    observations: Observation
    actions: IntentArrays
    rewards: Any
    info: StepInfo


def rollout(key: jax.Array, config: Level0Config, policy: Policy) -> Rollout:
    """Play `config.batch` whole episodes with `policy`. The observations are those the actions saw."""
    k_reset, k_policy = jax.random.split(key)
    state, obs = reset(k_reset, config)
    observations, actions, rewards, infos = [], [], [], []
    for k in jax.random.split(k_policy, config.steps):
        action = policy(obs, k)
        result = step(state, action)
        observations.append(obs)
        actions.append(action)
        rewards.append(result.reward)
        infos.append(result.info)
        state, obs = result.state, result.observation

    def stack(items: list[Any]) -> Any:
        return jax.tree.map(lambda *xs: jnp.stack(xs), *items)

    return Rollout(stack(observations), stack(actions), jnp.stack(rewards), stack(infos))


def sight_scores(info: StepInfo, dt: float) -> dict[str, float]:
    """The hit measures that leave out the steps with the target out of sight (steps are the first axis).

    `hit_rate_in_sight` is the hits over the counted steps in sight; `hits_per_visible_second` is the hits over
    the seconds of those steps; `sight_share` is the share of counted steps with the target in sight."""
    counted = np.asarray(info.counted)
    seen = counted & np.asarray(info.in_sight)
    hits = np.asarray(info.hit) & seen
    visible = int(seen.sum())
    return {
        "hit_rate_in_sight": float(hits.sum() / max(visible, 1)),
        "hits_per_visible_second": float(hits.sum() / max(visible * dt, 1e-9)),
        "sight_share": float(visible / max(int(counted.sum()), 1)),
    }


def scores(played: Rollout, dt: float = 0.1) -> dict[str, float]:
    """The mean path-following error (units), the hit rate over the counted steps of a rollout and the hit
    measures of the steps in sight (`sight_scores`)."""
    info = played.info
    counted = np.asarray(info.counted)
    hits = np.asarray(info.hit) & counted
    return {
        "path_error": float(np.mean(np.asarray(info.path_error))),
        "hit_rate": float(hits.sum() / max(int(counted.sum()), 1)),
        **sight_scores(info, dt),
    }


__all__ = [
    "KNOBS",
    "LEARNER",
    "LEVEL0_STAGE",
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
    "map_tables",
    "placed",
    "reset",
    "reset_counted",
    "reset_setups",
    "rollout",
    "scores",
    "scripted_policy",
    "setup_totals",
    "sight_scores",
    "sight_share",
    "step",
    "teacher_view",
    "with_tables",
    "within_reach",
    "without_tables",
]
