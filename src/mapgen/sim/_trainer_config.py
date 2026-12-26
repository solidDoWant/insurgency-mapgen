"""Configuration, constants, reward weights, and feature encoding helpers for the level-0 trainer."""

from __future__ import annotations

import gc
import math
import subprocess
from pathlib import Path
from typing import Any, Final, Literal

import jax
import jax.numpy as jnp
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.analyze.output import dumps
from mapgen.corpus.roles import refuse_generated_maps
from mapgen.sim import (
    bullet_damage,
    level0env,
    level0io,
    level0orderinput,
    rays,
    weapon_stats,
)
from mapgen.sim.curriculum import (
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_POSITIONAL,
    MIN_RATE_EPISODES,
    MOVEMENT_REWARD,
    POSITIONAL_TIME_COST,
    STAGE_REWARD_TERMS,
    stage_reward_terms,
)
from mapgen.sim.jaxmotor import (
    PEEK,
    PIE_CORNER,
    RAISE_SECONDS,
    IntentArrays,
)
from mapgen.sim.level0env import TARGET, Observation, level0_input
from mapgen.sim.level0order import may_walk
from mapgen.sim.limits import (
    RUN_SPEED,
)
from mapgen.sim.micromaps import SPACING
from mapgen.sim.regions import (
    STOCK_MAPS,
)
from mapgen.sim.removedkeys import reject_removed_keys
from mapgen.workerpool import trim_heap

CHECKPOINT_DIR: Final = "checkpoints"
REPLAY_DIR: Final = "replays"
CONFIG_NAME: Final = "config.yaml"
METRICS_NAME: Final = "metrics.jsonl"
EXAMS_NAME: Final = "exams.json"
# Where a cached scripted score of the movement stage keeps the episodes behind it.
EPISODES_KEY: Final = "exam_episodes_played"
TIMING_NAME: Final = (
    "timing.jsonl"  # wall-clock time of each logged step, kept apart so metrics.jsonl stays reproducible
)
RUN_INFO_NAME: Final = "run.json"
EXAMS_SCHEMA: Final = "trainer_exams"
EXAMS_VERSION: Final = 2
REPLAY_SCHEMA: Final = "trainer_replay"
REPLAY_VERSION: Final = 3
LIGHT_SUFFIX: Final = ".light.json"
KEYFRAME_SECONDS: Final = 1.0
REPLAY_UNITS: Final = 1000.0  # Hammer units per trajectory unit of the replay videos

# Positions reach the network relative to the bot and in units of the micro-maps' area spacing.
SCALE: Final = SPACING
# Velocities reach the network in units of the run speed, view rates in units of `VIEW_RATE_SCALE`.
VELOCITY_SCALE: Final = RUN_SPEED
VIEW_RATE_SCALE: Final = 360.0
FEATURES: Final = 3 * 3 + 5 + len(level0env.KNOBS) + len(level0env.SKILL_RANGES) + 3 + 2 + 3 + 2
# The extra inputs of `TrainConfig.senses`: speed, on-ground flag, target exposure, the last choice bits and the
# gun (rounds, reloading, magazines, time to the next shot, whether the aim punch has settled).
SENSE_FEATURES: Final = 1 + 1 + 1 + 4 + 5
# The extra inputs of `TrainConfig.weapon_lowering`: the weapon is lowered, and the seconds until it is ready.
WEAPON_FEATURES: Final = 2
# The extra inputs of `TrainConfig.episode_loadout`: the stat vector of the bot's own weapon.
LOADOUT_FEATURES: Final = level0io.OWN_WEAPON_FEATURES
# The extra inputs of `TrainConfig.armour_seen`: the armour vector of the class the bot reads off the target (all zero
# when the target is not in sight).
ARMOUR_FEATURES: Final = len(weapon_stats.ARMOUR_LAYOUT)
# The extra inputs of `TrainConfig.own_armour`: the one-hot of the armour class the bot wears itself.
OWN_ARMOUR_FEATURES: Final = level0io.OWN_ARMOUR_FEATURES
# The extra input of `TrainConfig.own_weight`: the carried weight over the heaviest kit.
OWN_WEIGHT_FEATURES: Final = level0io.OWN_WEIGHT_FEATURES
# The extra input of `TrainConfig.urgency`: the episode's urgency in [0, 1].
URGENCY_FEATURES: Final = 1
# The inputs of `ladder_training`: the route's next link is a ladder, its horizontal direction and its way (up or down).
LADDER_FEATURES: Final = 4
# The inputs of `orders`: the episode's order (`mapgen.sim.level0orderinput.order_features`).
ORDER_FEATURES: Final = level0orderinput.ORDER_FEATURES
# A run with `orders` refuses only `urgency`, which stops at level 1. The bot knows its own kit, so level 1 gives its
# armour class and weight (`own_armour`, `own_weight`; `level0hook.Level0Hook`). With `armour_seen` level 0 reads the
# target's armour class off the target's model itself, only while the target is in sight (`level0loadout.glance`).
# `episode_loadout` and `weapon_draw` are not refused: their input is the bot's own weapon's stat vector, which
# the bot knows (`level0io.Level0Input.own_weapon`). `senses` and
# `falling` are not refused: with `orders` the input is level 0's own one, which holds none of their inputs (the sense
# inputs, the bot's health), so they change only what the environment does (a fall still costs health).
# `ladder_training` is not refused: level 1's order has a route, so level 0 reads its next link
# (`level0io.next_link_input`).
# The inputs of `ladder_training` with `orders`: the order's next link (`level0io.NEXT_LINK_FEATURES`).
NEXT_LINK_FEATURES: Final = level0io.NEXT_LINK_FEATURES
# The inputs of `orders`: the route point after the order's move point (`level0io.LOOKAHEAD_FEATURES`).
LOOKAHEAD_FEATURES: Final = level0io.LOOKAHEAD_FEATURES
# The gun inputs' scales: rounds, spare magazines and seconds of wait (a longer wait reads the same).
AMMO_SCALE: Final = 30.0
MAGAZINE_SCALE: Final = 8.0
SHOT_WAIT_CAP: Final = 4.0


# The stream of the run's key the minibatch shuffles come from.
SHUFFLE_STREAM = 1
# The value of a state is this times the value head's output. Adam's step has a fixed size whatever the return is. A
# head that gave the scaled return itself (`TrainConfig.return_scale`) overshot the small returns of the stages that
# pay for hits alone, and explained less of them than a value of 0 does.
VALUE_GAIN: Final = 0.1
# Returns with less variance than this are all the same but for rounding (one hit in a million steps gives more).
NO_VARIANCE: Final = 1e-7
# The stream of the rollout key that a sliced rollout's slice keys come from (apart from the shuffle's).
SLICE_STREAM = 2


CRITIC_CONTEXT_FEATURES: Final = 5


def feature_count(
    senses: bool = False,
    weapon_lowering: bool = False,
    episode_loadout: bool = False,
    urgency: bool = False,
    ladders: bool = False,
    *,
    orders: bool = False,
    launcher: bool = False,
    health: bool = False,
    armour_seen: bool = False,
    own_armour: bool = False,
    own_weight: bool = False,
) -> int:
    """The width of `features(obs, senses)` of an observation with the weapon inputs when `weapon_lowering`, the
    own weapon's stat vector when `episode_loadout`, the armour read off the target when `armour_seen`, the urgency
    input when `urgency` and the next link's inputs when `ladders` and the order's inputs when `orders` and the
    launcher's when `launcher`. With `orders` the input is level 0's own one
    (`level0io.level0_features`: the bot's own state, the launcher's inputs when on, the own
    weapon's stat vector when `episode_loadout`, the armour read when `armour_seen`, its own armour class and weight
    when `own_armour` and `own_weight`, the next link when `ladders`, the lookahead, and the order) and the
    other switches add nothing."""
    if orders:
        return (
            level0io.OWN_FEATURES
            + (LAUNCHER_FEATURES if launcher else 0)
            + (LOADOUT_FEATURES if episode_loadout else 0)
            + (ARMOUR_FEATURES if armour_seen else 0)
            + (OWN_ARMOUR_FEATURES if own_armour else 0)
            + (OWN_WEIGHT_FEATURES if own_weight else 0)
            + (NEXT_LINK_FEATURES if ladders else 0)
            + LOOKAHEAD_FEATURES
            + ORDER_FEATURES
        )
    return (
        FEATURES
        + (SENSE_FEATURES if senses else 0)
        + (WEAPON_FEATURES if weapon_lowering else 0)
        + (LOADOUT_FEATURES if episode_loadout else 0)
        + (ARMOUR_FEATURES if armour_seen else 0)
        + (OWN_ARMOUR_FEATURES if own_armour else 0)
        + (OWN_WEIGHT_FEATURES if own_weight else 0)
        + (URGENCY_FEATURES if urgency else 0)
        + (LADDER_FEATURES if ladders else 0)
        + (LAUNCHER_FEATURES if launcher else 0)
        + (HEALTH_FEATURES if health else 0)
    )


# The action layout is level 0's one output (`mapgen.sim.level0io`), which the level-1 hook decodes the same way.
MOVE: Final = level0io.MOVE
VIEW: Final = level0io.VIEW  # the yaw and pitch change of the tick, in units of `episode_record.VIEW_SCALE` degrees
GAUSSIAN: Final = level0io.GAUSSIAN
# Fire, peek, pie corner, side (set: right, clear: left), the reserved jump and use; the reload is the order's.
CHOICES: Final = level0io.CHOICES
ACTION: Final = level0io.ACTION
# The choices after `ACTION` that a policy with `lean` on also makes: slide, lean left, lean right. The slide bit
# comes first so the columns keep the place `to_intent` reads them from; the environment drops a slide unless the
# stage's `slide` switch is on.
LEAN_CHOICES: Final = level0io.LEAN_CHOICES
# The choice a policy with a `launcher` also makes, after the `LEAN_CHOICES` columns (which stay, so the switch column
# has one place): put the launcher away (clear) or take it out (set).
SWITCH_CHOICES: Final = level0io.SWITCH_CHOICES
# The extra inputs of `TrainConfig.launcher`: the launcher is out, and a switch is still under way.
LAUNCHER_FEATURES: Final = level0io.LAUNCHER_FEATURES
# The extra input of a run with `Level0Config.falling`: the bot's own health, a share of a full health.
HEALTH_FEATURES: Final = 1
LOG_2PI_E: Final = math.log(2 * math.pi * math.e)


def _commit() -> str:
    """The commit of the code that trains, or "unknown" outside a git checkout."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def release_compiled_memory() -> None:
    """Drops every compiled program and returns the allocator's free pages to the system. What is needed again is
    compiled again (same results); call it where a stage of work ends and the next compiles other programs."""
    gc.collect()
    jax.clear_caches()
    trim_heap()


WRITER_THREAD: Final = "replay-writer"
# Record jobs waiting for the writer thread before a new one waits for the oldest.
MAX_PENDING_WRITES: Final = 2


def _write_document(path: Path, document: dict[str, Any]) -> None:
    path.write_bytes(dumps(document))


def stage_reward_weights(config: TrainConfig, stage: str) -> dict[str, float]:
    """The reward weights (`Level0Config.reward_weights`) of the level-0 sub-stage named `stage`: the config's
    weight for each outcome term the stage trains with (`curriculum.STAGE_REWARD_TERMS`), 0 for the required terms
    it does not. No weight grades how the bot played (`curriculum.OUTCOME_TERMS`)."""
    weights = {
        "hit": config.reward_hit,
        "goal": config.reward_goal,
        "time": config.reward_time,
        "fall": config.reward_fall,
        "taken": config.reward_taken,
        "against_order": config.reward_against_order,
        "carried_out": config.reward_carried_out,
    }
    if stage == LEVEL0_MOVE_AND_SHOOT.name:
        weights["hit"] *= config.reward_move_and_shoot_hit
    # The target's rounds cost health only where it fires (`Level0Config.target_fires`).
    terms = tuple(t for t in stage_reward_terms(stage, config.orders) if t != "taken")
    if config.target_fires and "taken" in STAGE_REWARD_TERMS[stage] and "taken" not in terms:
        # The damage is charged in the shooting stages.
        terms = (*terms, "taken")
    if config.urgency and stage == LEVEL0_POSITIONAL.name:
        # With urgency (not with orders, which refuse it) the positional stage pays for time too, so a slow pie is
        # not always the best choice.
        weights["time"] = config.reward_positional_time
        terms = (*terms, "time")
    return {"path_error": 0.0, "hit": 0.0} | {term: weights[term] for term in terms}


def _aim_stats(info: level0env.StepInfo) -> Any:
    """What the skill estimate reads from a step: the reward the hit term paid and the rounds missed in sight, per
    episode (the last axis)."""
    paid = info.hit.astype(jnp.float32) if info.damage is None else info.damage / bullet_damage.FULL_HEALTH
    missed = info.fired * (info.hit_sight & ~info.hit).astype(jnp.float32)
    return jnp.stack([paid.astype(jnp.float32), missed], axis=-1)


def next_skill(skill: Any, paid: Any, misses: Any, smoothing: float) -> Any:
    """`skill` moved `smoothing` of the way to this batch's reward paid per round missed in sight; the first
    measurement (`skill` below 0) is taken whole. Unchanged when the batch missed no round in sight."""
    measured = paid / jnp.maximum(misses, 1.0)
    moved = jnp.where(skill < 0, measured, (1.0 - smoothing) * skill + smoothing * measured)
    return jnp.where(misses > 0, moved, skill)


class TrainerError(Exception):
    """The run folder or its configuration is not usable."""


# At full speed the movement goal (`level0env.GOAL_FRACTION` of the episode) is 170 x 9 x 0.8 = 1224 units along the
# route, the length of a realistic movement; the other stages keep short episodes.
MOVEMENT_EPISODE_SECONDS: Final = 9.0
DEFAULT_EPISODE_SECONDS: Final = 5.0


RAY_STEP: Final = rays.STEP
DEFAULT_RAY_STEP: Final = 32.0


# The keys of the warm starts that no longer exist: the level-2 scripted commander and the level-0 cloning.
REMOVED_KEYS: Final = frozenset(
    {
        "level2_warm_start_floor",
        "bc_steps",
        "bc_episodes",
        "bc_batch",
        "bc_policy_rounds",
        "bc_plateau_exams",
        "aim_bc_steps",
        "aim_bc_plateau_exams",
    }
)
WARM_START_REMOVED: Final = "the warm start was removed; training starts from the initialized policy"
CONTRACT_REMOVED: Final = "level-2 orders always follow the level contract; delete the key"


class TrainConfig(BaseModel):
    """`config.yaml`: every setting of a run. Unknown keys are an error."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 1
    # Adds the bot's own speed, on-ground flag, the share of the target in sight and its last choices to the
    # network input. Off keeps the input, and so the checkpoints, of runs before it.
    senses: bool = False
    # The ring of local perception rays the policy sees (`mapgen.sim.rays`): how many (0: none) and the decisions a
    # full sweep takes. The input grows by 3 numbers per ray, so a run with rays does not load a checkpoint without.
    rays: int = Field(default=0, ge=0)
    ray_refresh: int = Field(default=8, ge=1)
    # Cheaper rays that change what the policy sees (`Level0Config.ray_step`, `ray_crouch`).
    ray_step: float = Field(default=DEFAULT_RAY_STEP, gt=0.0)
    ray_crouch: bool = False
    hidden: int = Field(default=64, ge=1)
    # The shape of the level-0 network. `depth` is the hidden layers of each head; `layer_norm` normalises each
    # hidden layer before its activation. The defaults are the original network, so its checkpoints still load.
    depth: int = Field(default=2, ge=1)
    activation: Literal["tanh", "silu"] = "tanh"
    layer_norm: bool = False
    # How the network reads the ring of local perception rays: `concat` leaves them in the flat input, `conv`
    # runs a circular 1-D convolution over the ring first. With no rays it has no effect.
    ring_encoder: Literal["concat", "conv"] = "concat"
    # PPO: iterations, episodes per iteration, full-batch updates per iteration.
    ppo_iterations: int = Field(default=100, ge=0)
    rollout_episodes: int = Field(default=64, ge=1)
    # Level-2 PPO plays the episodes of an iteration in this many worker processes (1 plays them in turn); the
    # result does not depend on it.
    rollout_workers: int = Field(default=1, ge=1)
    ppo_epochs: int = Field(default=4, ge=1)
    # Each update sums the gradient over slices of this many episodes of the rollout, one slice at a time: the
    # update's memory then does not grow with the episode count, and the result is the full-batch gradient up to
    # float rounding (the sums run in another order). 0: the whole batch at once. The rollout plays slices of this
    # size too, each slice with its own random stream: so the chunk size changes the random numbers a rollout
    # draws (not the update's result for a given rollout).
    ppo_chunk_episodes: int = Field(default=0, ge=0)
    # PPO minibatches: each epoch shuffles the episodes and splits them into this many equal groups, one optimiser
    # step per group (1: one step per epoch on the whole batch). Chunks apply inside each group.
    ppo_minibatches: int = Field(default=1, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    ppo_learning_rate: float = Field(default=3e-4, gt=0)
    max_grad_norm: float = Field(default=0.5, gt=0)
    clip_epsilon: float = Field(default=0.2, gt=0)
    gamma: float = Field(default=0.99, ge=0, le=1)
    gae_lambda: float = Field(default=0.95, ge=0, le=1)
    value_coef: float = Field(default=0.5, ge=0)
    # The critic also reads the share of the episode left and the goal relative to the bot (`critic_context`); the
    # actor does not. The movement stage turns it on.
    critic_context: bool = False
    # A stage that starts from another stage's checkpoint first trains the critic alone, on rollouts of the carried
    # actor, until the best explained variance of the last `critic_warmup_patience` iterations is less than
    # `critic_warmup_min_gain` above the best one before them (at most `critic_warmup_iterations`; 0: no warm-up). Only
    # then does the actor update. Each source of a mix has its own explained variance, and all must have stopped.
    critic_warmup_iterations: int = Field(default=30, ge=0)
    critic_warmup_min_gain: float = Field(default=0.01, gt=0)
    critic_warmup_patience: int = Field(default=5, ge=1)
    # The value predicts returns times this, so that its loss does not swamp the policy's gradient.
    return_scale: float = Field(default=0.02, gt=0)
    entropy_coef: float = Field(default=0.0, ge=0)
    # PPO stability. The learning rate falls linearly from `ppo_learning_rate` to `ppo_lr_final_fraction` of it
    # over the first `ppo_lr_decay_iterations` PPO iterations of each level-0 stage and stays there (0: constant).
    # Every stage starts again at the full rate and counts its own iterations; `aim_lr_decay_iterations` and its
    # siblings give one stage a decay length of its own (unset: the shared one). Once the approximate KL divergence
    # from the rollout's policy passes `target_kl`, the iteration's later epochs are skipped. `value_clip`
    # limits how far the value prediction can move from the rollout's value in one iteration, in the value head's
    # units (the return times `return_scale`). `None` turns a guard off.
    ppo_lr_decay_iterations: int = Field(default=0, ge=0)
    ppo_lr_final_fraction: float = Field(default=0.1, ge=0, le=1)
    aim_lr_decay_iterations: int | None = Field(default=None, ge=0)
    shoot_lr_decay_iterations: int | None = Field(default=None, ge=0)
    positional_lr_decay_iterations: int | None = Field(default=None, ge=0)
    grenade_lr_decay_iterations: int | None = Field(default=None, ge=0)
    target_kl: float | None = Field(default=None, gt=0)
    value_clip: float | None = Field(default=None, gt=0)
    # Optional RL upgrade controls (defaults preserve legacy checkpoints and training behavior).
    sim_backend: Literal["core", "legacy"] = "legacy"
    use_bf16: bool = False
    donate_buffers: bool = False
    gru_hidden: int = Field(default=0, ge=0)
    use_obs_norm: bool = False
    obs_clip: float = Field(default=10.0, gt=0)
    use_popart: bool = False
    popart_beta: float | None = None
    symlog_obs: bool = False
    use_symlog_value: bool = False
    twohot_bins: int = Field(default=255, ge=2)
    action_dist: Literal["gaussian", "tanh_gaussian", "beta"] = "gaussian"
    auto_reset_horizon: int | None = Field(default=None, ge=1)
    initial_log_std: float = -1.5
    # A floor on the move noise's log standard deviation, so the policy keeps exploring (None: no floor).
    # It never applies to the view-angle heads (`min_log_std_view`).
    min_log_std: float | None = None
    # A floor on the view-angle heads' (yaw and pitch) log standard deviation in every stage, with a range of its
    # own (None: no floor). Without a floor or an `entropy_coef` the view noise can shrink until exploring stops.
    min_log_std_view: float | None = None
    # The level-0 reward weights, outcomes only (`curriculum.OUTCOME_TERMS`; `docs/dev/sim-trainer.md`). Each
    # sub-stage uses its own outcome terms (`curriculum.STAGE_REWARD_TERMS`, read by `stage_reward_weights`).
    reward_goal: float = Field(default=MOVEMENT_REWARD["goal"], gt=0)
    reward_fall: float = Field(default=MOVEMENT_REWARD["fall"], gt=0)
    reward_time: float = Field(default=MOVEMENT_REWARD["time"], gt=0)
    reward_hit: float = Field(default=1.0, gt=0)
    # How many times `reward_hit` a hit pays in the move-and-shoot stage, the only one that pays both hits and the goal.
    # Aiming at the target and firing make a bot arrive later (a prone bot that fires stands still), so at 1 a bot that
    # looks ahead and never fires earns as much as one that shoots.
    reward_move_and_shoot_hit: float = Field(default=3.0, gt=0)
    # The weight of the health the target's rounds take from the bot, per full health (the same scale as a hit's
    # share of the target's health); used only with `target_fires`.
    reward_taken: float = Field(default=1.0, gt=0)
    # The positional stage with `orders`: what the first round fired against an order not to fire costs, and what a peek
    # or a pie corner that was carried out pays (each once an episode, on the scale of a target killed: 1).
    reward_against_order: float = Field(default=0.5, gt=0)
    reward_carried_out: float = Field(default=0.5, gt=0)
    # The positional stage's time weight per second, used only with `urgency` (which multiplies it by the urgency;
    # `orders` refuses `urgency`).
    reward_positional_time: float = Field(default=POSITIONAL_TIME_COST, gt=0)
    # The episode length in seconds. Unset: the movement stage plays `MOVEMENT_EPISODE_SECONDS` (its goal is a
    # point of the route, so the route must be long enough to be worth following), the positional
    # stage with `orders` `positionalstage.ORDER_EPISODE_SECONDS`, the other stages 5.
    episode_seconds: float | None = Field(default=None, gt=0)
    # The learner's gun in the stage this config trains (`mapgen.sim.level0guns`): the aim stage plays `aim`, the
    # move-and-shoot stage `full`; `start_rounds` is `Level0Config.start_rounds` (only with `full`).
    guns: Literal["off", "aim", "full"] = "off"
    # Let the bot lean (`Level0Config.lean`): the network gets the `LEAN_CHOICES` more choices. Off by default.
    lean: bool = False
    # Model the forced weapon lowering (`Level0Config.weapon_lowering`) and show the bot whether its weapon is lowered
    # and the seconds until it is ready: the input grows by `WEAPON_FEATURES`, so a run with it does not load a
    # checkpoint without. Off by default.
    weapon_lowering: bool = False
    # Let an order raise the bot's sights (`Level0Config.sights`, only with `orders` and a gun). The input always has
    # its two numbers. Off by default.
    sights: bool = False
    # Let the bot's gun point beside its view (`Level0Config.gun_aim`, only with `orders` and a gun).
    gun_aim: bool = False
    # Draw each episode's ammo and the target's armour (`Level0Config.episode_loadout`, which needs the target's
    # health, so this turns that on too) and show the bot its own weapon's stat vector: the input grows by
    # `LOADOUT_FEATURES`, so a run with it does not load a checkpoint without. Works with `orders`: the bot knows its
    # own weapon. Off by default.
    episode_loadout: bool = False
    # With `episode_loadout`: also show the bot its read of the target's armour class (`Level0Config.armour_seen`):
    # the input grows by `ARMOUR_FEATURES`. Allowed with `orders`: level 0 reads it itself. Off by default.
    armour_seen: bool = False
    # Give the bot an armour class of its own for each episode (`Level0Config.own_armour`): with `target_fires` the
    # target's rounds take the class's hit-group damage factor; the input grows by `OWN_ARMOUR_FEATURES`, the
    # class one-hot. Off by default.
    own_armour: bool = False
    # The bot's carried weight (the kit weight of its weapon) sets its acceleration, deceleration and friction
    # (`Level0Config.own_weight`); the input grows by `OWN_WEIGHT_FEATURES`, the weight over the maximum.
    # Off by default.
    own_weight: bool = False
    # With `episode_loadout` and a gun: each episode plays a weapon drawn from the pool of `mapgen.sim.level0draw`,
    # perturbed (`Level0Config.weapon_draw`), and the bot reads that gun's stat vector. Off by default.
    weapon_draw: bool = False
    # Play one fixed weapon on purpose. A `curriculum: level0` run has aim and shooting stages, which must train across
    # weapons (`episode_loadout` and `weapon_draw`); without both switches the config is refused unless this is set.
    # For unit tests and profile runs only. Off by default.
    fixed_weapon: bool = False
    # With `weapon_draw` in a curriculum run: after each checkpoint's per-class exam, a stage's training draw moves
    # its group shares toward the classes that lag (`level0draw.adapted_shares`), and the exam records them as
    # `draw_shares`. Off: the draw keeps its equal shares.
    adapt_draw_shares: bool = False
    # Draw each episode's urgency (`Level0Config.urgency`): the bot sees it, every stage's `time` reward term is
    # multiplied by it (with `orders`, which refuses it, `time` grades the ordered stance and gait instead), and the
    # positional stage gets a time term (`reward_positional_time`). The input grows by
    # `URGENCY_FEATURES`, so a run with it does not load a checkpoint without. Off by default.
    urgency: bool = False
    # Give each episode an order (`Level0Config.orders`) and show it to the bot: the input grows by `ORDER_FEATURES`,
    # so a run with it does not load a checkpoint without. Off by default.
    orders: bool = False
    # With `orders`: the share of movement episodes that get a follow-up order on the same route
    # (`Level0Config.follow_up_share`), half on arrival at a nearer first goal and half mid-route.
    follow_up_share: float = Field(default=0.25, ge=0.0, le=1.0)
    # Play this row of the launcher table (`Level0Config.launcher`) and show the bot whether it is out and whether a
    # switch is under way: the input grows by `LAUNCHER_FEATURES` and the network gets `SWITCH_CHOICES` more choice,
    # so a run with it does not load a checkpoint without. None: no launcher.
    launcher: str | None = None
    # A mix of rifle and launcher episodes (`Level0Config.launcher_mix`): the aim and move-and-shoot stages play a
    # `launcher_share` of their episodes with a launcher drawn from these rows. Every stage reads the launcher inputs
    # (zeros where it plays none) and the network gets the switch choice, so a run with it does not load a checkpoint
    # without. Exclusive with `launcher`. Empty: no mix.
    launcher_mix: tuple[str, ...] = ()
    launcher_share: float = 0.0
    # Let the learner and the target block each other as enemy players do (`Level0Config.bot_collision`). Off by
    # default.
    bot_collision: bool = False
    # Let a bot that walks off a ledge fall over time and lose health on landing (`Level0Config.falling`), and show the
    # bot its own health: the input grows by `HEALTH_FEATURES`, so a run with it does not load a checkpoint
    # without (not with `orders`, whose input has no health). Off by default.
    falling: bool = False
    # Let the bot jump (`Level0Config.jumping`; needs `falling`): the network can choose the jump. Off by default: the
    # choice is there and never taken.
    jumping: bool = False
    # Let the target fire back at the bot in the shooting stages (`Level0Config.target_fires`; needs `falling`, whose
    # health the damage comes off): the bot's death ends the episode, and the `taken` term charges the damage. It
    # changes no input, so a checkpoint loads either way. Off by default.
    target_fires: bool = False
    # Put low cover on the stock-map regions (`Level0Config.low_cover`). Off by default.
    low_cover: bool = False
    start_rounds: float = Field(default=0.0, ge=0.0, le=1.0)
    checkpoint_every: int = Field(default=50, ge=1)
    log_every: int = Field(default=10, ge=1)
    # Write a `memory` line to `timing.jsonl` every this many steps of a stage (0: only at logged steps). Steps
    # run in calls that end at each of those steps, so the results are the same as without it.
    memory_every: int = Field(default=0, ge=0)
    # Drop the exams' compiled programs after each checkpoint (they compile again at the next one): the same results,
    # less memory held between checkpoints, more compile time.
    free_exam_programs: bool = False
    exam_seed: int = 7
    exam_episodes: int = Field(default=MIN_RATE_EPISODES, ge=1)
    # The corpus folder: when set, the PPO steps and the exams play regions of the stock maps.
    # Without it every step plays micro-maps.
    corpus: str | None = None
    # A folder `mapgen sim export-regions` wrote: the same regions as `corpus`, with no game file present.
    # Set at most one of the two.
    region_files: str | None = None
    region_count: int = Field(default=64, ge=1)
    # A folder `mapgen sim export-regions` wrote for maps outside the corpus, and their names. With `ladder_training`
    # on, the movement stage also samples training regions from them (never hold-out ones: the split is by map name,
    # and these maps are not in it). Needs `corpus` or `region_files`. Nothing from these maps is committed.
    extra_region_files: str | None = None
    extra_region_maps: tuple[str, ...] = ()
    # A folder `mapgen sim export-regions` wrote for community (workshop) maps: every map in it joins the movement
    # stage's regions, split by map name (`regions.COMMUNITY_HELD_OUT_MAPS` are held out). The folder may lack the
    # hull files; the first start builds them. Needs `corpus` or `region_files`. Nothing from these maps is committed.
    community_region_files: str | None = None
    # Judge the ladder rules of the movement stage like the other terrain kinds.
    ladder_training: bool = False
    # A folder that keeps the sampled regions between starts (the curriculum run sets it to `regions/` in the run
    # folder); a changed source, count, seed or split samples again.
    region_cache: str | None = None
    # The stock maps the regions come from (all thirteen when empty), for `corpus` and `region_files`: at least one
    # held-out and one training map.
    region_maps: tuple[str, ...] = ()
    # `movement` trains the first sub-stage: the reward counts the path only (no hits), and each exam adds the
    # reach rate, time and fall rate by terrain kind (`mapgen.sim.movementexam`).
    stage: Literal["aim", "movement"] = "aim"
    # `level0` runs the level-0 sub-stages in order (`mapgen.sim.curriculum_trainer`) instead of one stage:
    # each skill takes `skill_iterations` steps at most, movement `ppo_iterations`, aim `aim_iterations`, move-and-shoot
    # `shoot_iterations`, positional `positional_iterations` and grenades `grenade_iterations`.
    # `continue_after_cap` lets a stage that hit its step cap without passing hand its best checkpoint to the next.
    curriculum: Literal["level0", "level1", "level2"] | None = None
    skill_iterations: int = Field(default=100, ge=1)
    aim_iterations: int = Field(default=100, ge=1)
    grenade_iterations: int = Field(default=100, ge=1)
    # The grenade stage draws its throws from the maps, which takes far longer than a training step. So it keeps the
    # throws of `grenade_pool_batches` batches, and each step picks its batch from them at random. A new batch takes the
    # place of the oldest every `grenade_pool_steps` steps. 1 and 1 draw every batch anew.
    grenade_pool_batches: int = Field(default=4, ge=1, le=32)
    grenade_pool_steps: int = Field(default=32, ge=1)
    shoot_iterations: int = Field(default=100, ge=1)
    positional_iterations: int = Field(default=100, ge=1)
    continue_after_cap: bool = False
    # `advance_on_fail` goes on to the next stage from the best checkpoint of a stage that failed for any reason
    # (cap, collapse, plateau without a pass, forgot an earlier stage). The stage stays failed and so does the run.
    advance_on_fail: bool = False
    # The level-0 curriculum: from the second stage on, this share of each training batch is episodes of the
    # earlier stages that passed, split evenly (a fixed count per stage), each with its own stage's scenarios,
    # switches and reward. 0 trains on the stage's own episodes only.
    rehearsal_share: float = Field(default=0.25, ge=0, lt=1)
    # An exam whose learner fires less than this share of the scripted shooter's rate (rounds per second in sight)
    # writes a warning to the run log and sets `fires_too_little` in its results. An alert only: no pass rule reads it.
    fire_rate_alert_share: float = Field(default=0.25, ge=0, le=1)
    # Roll out each part of a rehearsed batch for its own stage's steps, not all of it for the longest stage's
    # (`rehearsal.rollout_parts`). It changes the training results (the noise each part draws, and the entropy
    # term over the steps after a short episode's end), so it is off by default.
    rehearsal_own_lengths: bool = False
    # A smoke run: every curriculum stage counts as passed, so the hand-over of each stage to the next, with its
    # rehearsal, runs as in a full run. The run's verdict is then not a result.
    force_pass: bool = False
    # `run_to_cap` trains each curriculum stage to its step cap: the plateau and the collapse do not end it (a
    # comparison run that shows the whole curve). The best checkpoint still hands over to the next stage.
    run_to_cap: bool = False
    # End a stage as failed when its main metric (or its fire rate against the scripted shooter's) is under the warm
    # start on two exams in a row. The `collapse` alert is logged either way.
    stop_on_collapse: bool = False
    # The level-2 curriculum: the compiled maps to train on and to hold out (never both), with `region_files` the names
    # of maps in that export. Without them `corpus` or `region_files` gives the calibration's split of the stock maps.
    # Teams, rounds per environment and seconds per round, the exam's rounds and seconds, and the PPO iterations of
    # each stage (`level2_iterations`).
    level2_train_maps: tuple[str, ...] = ()
    level2_holdout_maps: tuple[str, ...] = ()
    # The stages (from 0) without a route to the objective that this run accepts, by map name. Any other such stage
    # of a training or hold-out map stops the run.
    level2_routeless_stages: dict[str, tuple[int, ...]] = Field(default_factory=dict)
    level2_attackers: int = Field(default=6, ge=1)
    # The defenders of the exams, which play each of these counts and pass only when every one passes; the fewest
    # and the most a training round draws; and the share of the rounds that draw the most. The engine plays 15 stock
    # bots against six players and 5 against one; the owner's server runs 25.
    level2_exam_defenders: tuple[int, ...] = Field(default=(15, 25), min_length=1)
    level2_defender_range: tuple[int, int] = (5, 25)
    level2_most_defenders_share: float = Field(default=0.5, ge=0, le=1)
    # The most bots a level-2 team may have; measure a larger team with `mapgen sim infer-bench --team-size`.
    max_team_bots: int = Field(default=25, ge=1, le=25)
    level2_rounds: int = Field(default=4, ge=1)
    # The most environments that play in one loop on the device (`mapgen.sim.sidebyside`), 1: one after the other. It
    # changes the speed and the memory of a run, not what is played.
    level2_group_size: int = Field(default=1, ge=1)
    level2_seconds: float = Field(default=60.0, gt=0)
    level2_exam_rounds: int = Field(default=4, ge=1)
    # The fewest rounds on each map in the exam cells of the learning rule, whose verdict is an interval. The other
    # cells play `level2_exam_rounds`. 0: the rule cells play no more than those.
    level2_exam_rule_rounds: int = Field(default=0, ge=0)
    level2_exam_seconds: float = Field(default=60.0, gt=0)
    level2_iterations: int = Field(default=100, ge=1)
    # The level-1 run (`curriculum: level1`): the fields of `Level1Config` and `Level1TrainConfig` that a config may
    # set (`mapgen.sim.level1run`); the regions come from `corpus` or `region_files` as at level 0.
    level1: dict[str, Any] = Field(default_factory=dict)
    # The level-2 run (`curriculum: level2`): the lower levels it plays over, `level1` and `level0`, each `scripted` or
    # a mapping with the `path` and `sha256` of a checkpoint, and switches of `Level2Config`
    # (`mapgen.sim.level2pin.ENVIRONMENT_KEYS`).
    level2: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _no_removed_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            reject_removed_keys(data, REMOVED_KEYS, WARM_START_REMOVED, ValueError)
            reject_removed_keys(data, {"level2_contract"}, CONTRACT_REMOVED, ValueError)
        return data

    @model_validator(mode="after")
    def _armour_needs_loadout_and_no_orders(self) -> TrainConfig:
        if self.armour_seen and not self.episode_loadout:
            raise ValueError("armour_seen needs episode_loadout")
        if self.adapt_draw_shares and not self.weapon_draw:
            raise ValueError("adapt_draw_shares needs weapon_draw")
        if self.orders:
            self._check_orders()
        # A curriculum turns the target's fire on in the stages that play it; every stage reads the same inputs.
        if self.own_armour and not self.target_fires and self.curriculum != "level0":
            raise ValueError("own_armour needs target_fires: the armour only scales the target's rounds")
        if self.curriculum == "level0" and not self.fixed_weapon:
            missing = [k for k in ("episode_loadout", "weapon_draw") if not getattr(self, k)]
            if missing:
                raise ValueError(
                    f"curriculum: level0 has aim and shooting stages, which train across weapons: turn on "
                    f"{' and '.join(missing)} (or set fixed_weapon: true to play one fixed weapon on purpose)"
                )
        return self

    @model_validator(mode="after")
    def _level2_teams(self) -> TrainConfig:
        fewest, most = self.level2_defender_range
        if not 1 <= fewest <= most:
            raise ValueError("level2_defender_range must be (fewest, most), with at least 1 defender")
        exams = self.level2_exam_defenders
        if min(exams) < 1 or len(set(exams)) < len(exams):
            raise ValueError("level2_exam_defenders must be different counts of at least 1 defender")
        if max(self.level2_attackers, *exams, most) > self.max_team_bots:
            raise ValueError(
                f"level2_attackers, level2_exam_defenders and level2_defender_range are at most max_team_bots "
                f"({self.max_team_bots})"
            )
        return self

    @model_validator(mode="after")
    def _one_region_folder(self) -> TrainConfig:
        if self.corpus is not None and self.region_files is not None:
            raise ValueError("set corpus or region_files, not both")
        if (self.extra_region_files is None) != (not self.extra_region_maps):
            raise ValueError("set extra_region_files and extra_region_maps together")
        if self.extra_region_files is not None and not (self.ladder_training and (self.corpus or self.region_files)):
            raise ValueError("extra regions need ladder_training and a corpus or region_files")
        if self.community_region_files is not None and not (self.corpus or self.region_files):
            raise ValueError("community_region_files needs a corpus or region_files")
        if set(self.extra_region_maps) & set(STOCK_MAPS):
            raise ValueError("extra_region_maps must name maps outside the stock maps")
        refuse_generated_maps(self.region_maps, "region_maps")
        refuse_generated_maps(self.extra_region_maps, "extra_region_maps")
        if self.level2 and self.curriculum != "level2":
            raise ValueError("the level2 settings need curriculum: level2")
        if self.level2:
            from mapgen.sim.level2pin import environment_of, parse_lower_levels  # noqa: PLC0415

            parse_lower_levels(self.level2)
            environment_of(self.level2)
        if self.curriculum == "level1" or self.level1:
            if self.curriculum != "level1":
                raise ValueError("the level1 settings need curriculum: level1")
            from mapgen.sim.level1run import check_level1  # noqa: PLC0415 - imports the level-1 trainer

            check_level1(self.level1)
        if self.rollout_episodes % self.ppo_minibatches:
            raise ValueError(f"ppo_minibatches ({self.ppo_minibatches}) must divide rollout_episodes")
        return self

    def _check_orders(self) -> None:
        """Refuse what a run with `orders` cannot have: urgency."""
        if self.urgency:
            raise ValueError("orders and urgency cannot both be on: urgency stops at level 1, the order has no urgency")

    @property
    def steps(self) -> int:
        return self.ppo_iterations

    @property
    def seconds(self) -> float:
        """The episode length in force: the setting, or the stage's own length when unset."""
        if self.episode_seconds is not None:
            return self.episode_seconds
        return MOVEMENT_EPISODE_SECONDS if self.stage == "movement" else DEFAULT_EPISODE_SECONDS


def read_yaml_mapping(path: Path) -> dict[str, Any]:
    """The top-level map of a config file (safe YAML)."""
    try:
        data = YAML(typ="safe", pure=True).load(path.read_text(encoding="utf-8"))
    except (OSError, YAMLError) as error:
        raise TrainerError(f"{path}: {error}") from error
    return dict(data) if data is not None else {}


def read_config(path: Path) -> TrainConfig:
    """Read and validate a config file (safe YAML)."""
    try:
        data = YAML(typ="safe", pure=True).load(path.read_text(encoding="utf-8"))
        return TrainConfig.model_validate(data if data is not None else {})
    except (OSError, YAMLError, ValueError) as error:
        raise TrainerError(f"{path}: {error}") from error


def _view_error(obs: Observation) -> Any:
    """Where the seen target is from the view: the sine and cosine of the yaw error and the pitch error in
    units of a quarter turn. These are what the scripted aim turns by, so the policy need not derive them
    from the target's offset and its own view angles."""
    offset = obs.target_seen - obs.position
    yaw = jnp.arctan2(offset[..., 1], offset[..., 0]) - jnp.deg2rad(obs.yaw)
    flat = jnp.linalg.norm(offset[..., :2], axis=-1)
    pitch = jnp.arctan2(offset[..., 2], flat) - jnp.deg2rad(obs.pitch)
    return jnp.stack([jnp.sin(yaw), jnp.cos(yaw), pitch / (jnp.pi / 2)], axis=-1)


# Seconds of target memory age the network distinguishes; older reads the same.
AGE_CAP: Final = 5.0


def _weapon_features(obs: Observation) -> list[Any]:
    """The weapon-lowering inputs: lowered, and the wait in raise times. Nothing when the observation has none."""
    if obs.weapon_wait is None:
        return []
    return [
        (obs.weapon_wait > 0.0).astype(jnp.float32)[..., None],
        (jnp.minimum(obs.weapon_wait, RAISE_SECONDS) / RAISE_SECONDS)[..., None],
    ]


def _loadout_features(obs: Observation) -> list[Any]:
    """The weapon and armour inputs: the stat vector of the own weapon, then the armour vector of the class read
    when the observation holds one (a target out of sight reads all zero). Nothing when the observation has none."""
    parts = [] if obs.own_weapon is None else [jnp.asarray(obs.own_weapon, jnp.float32)]
    if obs.armour_seen is not None:
        parts.append(jnp.asarray(obs.armour_seen, jnp.float32))
    if obs.own_armour is not None:
        parts.append(jnp.asarray(obs.own_armour, jnp.float32))
    if obs.own_weight is not None:
        parts.append(jnp.asarray(obs.own_weight, jnp.float32))
    return parts


def _gun_features(obs: Observation) -> list[Any]:
    """The bot's own gun as inputs: its estimate of the rounds, whether it reloads, the magazines it carries, the
    time to the next shot and whether its aim punch has settled (which does not turn the bot's bullets). All zero
    where the stage plays no gun."""
    if obs.ammo_estimate is None:
        return [jnp.zeros((*obs.time.shape, 5), jnp.float32)]
    settled = jnp.ones(obs.time.shape, jnp.float32) if obs.recoil_settled is None else obs.recoil_settled
    return [
        (obs.ammo_estimate / AMMO_SCALE)[..., None],
        obs.reloading.astype(jnp.float32)[..., None],
        (obs.magazines / MAGAZINE_SCALE)[..., None],
        (jnp.minimum(obs.shot_wait, SHOT_WAIT_CAP) / SHOT_WAIT_CAP)[..., None],
        jnp.asarray(settled, jnp.float32)[..., None],
    ]


def _launcher_features(obs: Observation) -> list[Any]:
    """The launcher inputs: it is out, and a switch is under way. Nothing when the observation has none."""
    if obs.launcher_out is None:
        return []
    return [
        jnp.asarray(obs.launcher_out, jnp.float32)[..., None],
        jnp.asarray(obs.launcher_switching, jnp.float32)[..., None],
    ]


def features(obs: Observation, senses: bool = False) -> Any:
    """The network input of each observation in a batch: `feature_count(senses)` numbers. The target is where the
    bot saw it `tracking_lag` seconds ago, never where it is now. With `senses` the input ends with the bot's own
    speed (in run speeds), its on-ground flag, the share of the target in sight and its last choice bits.

    With an order in the observation (`orders` on) the input is what level 0 reads under level 1, built by the same
    function (`level0io.level0_features`): the bot's own state and the order, nothing else."""
    if obs.order is not None:
        return level0io.level0_features(level0_input(obs), obs.order)

    def relative(point: Any) -> Any:
        return (point - obs.position) / SCALE

    yaw, pitch = jnp.deg2rad(obs.yaw), jnp.deg2rad(obs.pitch)
    angles = jnp.stack([jnp.sin(yaw), jnp.cos(yaw), jnp.sin(pitch), jnp.cos(pitch), obs.time], axis=-1)
    parts = [
        relative(obs.waypoint),
        relative(obs.route_point),
        relative(obs.target_seen),
        angles,
        obs.knobs,
        # The knobs that `obs.knobs` does not hold: the turn rate and the habits.
        level0io.skill_features(obs.skill)[..., -len(level0env.SKILL_RANGES) :],
        _view_error(obs),
        obs.target_velocity / VELOCITY_SCALE,
        obs.view_rate / VIEW_RATE_SCALE,
        (jnp.minimum(obs.target_age, AGE_CAP) / AGE_CAP)[..., None],
        obs.target_never_seen.astype(jnp.float32)[..., None],
        obs.ray_dist,
        obs.ray_floor,
        obs.ray_low,
    ]
    if senses:
        parts += [
            (obs.speed / VELOCITY_SCALE)[..., None],
            obs.on_ground.astype(jnp.float32)[..., None],
            obs.exposure[..., None],
            obs.last_choices,
            *_gun_features(obs),
        ]
    parts += _weapon_features(obs)
    parts += _loadout_features(obs)
    parts += _launcher_features(obs)
    if obs.health is not None:
        parts.append(jnp.asarray(obs.health, jnp.float32)[..., None])
    if obs.urgency is not None:
        parts.append(jnp.asarray(obs.urgency, jnp.float32)[..., None])
    if obs.next_link is not None:
        parts.append(obs.next_link)
    return jnp.concatenate(parts, axis=-1).astype(jnp.float32)


def positional_bits(actions: IntentArrays) -> Any:
    """The choice bits of intents: fire, peek, pie corner, right side, jump, use, breath (the inverse of `to_intent`).
    The reload is not one: level 0 takes it from its order."""
    kinds = actions.primitive
    use = jnp.zeros_like(actions.fire) if actions.use is None else actions.use
    jump = jnp.zeros_like(actions.fire) if actions.jump is None else actions.jump
    breath = jnp.zeros_like(actions.fire) if actions.breath is None else actions.breath
    columns = [actions.fire, kinds == PEEK, kinds == PIE_CORNER, actions.primitive_side > 0, jump, use, breath]
    return jnp.stack(columns, axis=-1).astype(jnp.float32)


def teacher_actions(state: level0env.Level0State, obs: Observation, intents: IntentArrays) -> Any:
    """The actions of the scripted `intents` in the policy's layout: the move offset, the teacher's view change
    (`level0env.teacher_view`, the scripted aim as a view change) and the choice bits, in the scales level 0's one
    decode reads (`level0io.MOVE_SCALE`, `level0io.VIEW_SCALE`)."""
    move = (intents.move_point - obs.position) / level0io.MOVE_SCALE
    view = level0env.teacher_view(state, intents) / level0io.VIEW_SCALE
    columns = [move, view, positional_bits(intents)]
    if obs.launcher_out is not None:
        # The labels are as wide as `extra_choices`. The teacher never slides or leans, and keeps the
        # launcher as it is: the switch label is 1 while it stays out (and with no launcher), or what the teacher
        # asks for.
        out = jnp.asarray(obs.launcher_out)
        asked = out if intents.switch is None else jnp.asarray(intents.switch)
        columns.append(jnp.zeros((*move.shape[:-1], LEAN_CHOICES), jnp.float32))
        columns.append(asked.astype(jnp.float32)[..., None])
    return jnp.concatenate(columns, axis=-1)


def to_intent(obs: Observation, action: Any) -> IntentArrays:
    """The level-0 intents of a batch of actions: move to an offset of the bot, turn the view, fire, use. The decode is
    level 0's one decode (`level0io.action_intents`), which the level-1 hook uses too.

    The intent always names the target: the motor holds the view still for the reaction time after it first
    appears and fires only with the view on it. A peek (about where the target was seen) or a pie corner
    (around the offset point) replaces the move; the environment drops them unless its stage lets the intents
    carry a primitive.

    The environment drops a jump unless its `jumping` switch is on.

    An action with one more column than `ACTION` (the slide bit, after the choices) also asks for a slide, which
    the environment drops unless the stage's `slide` switch is on. Two more after it (`LEAN_CHOICES` in all) ask
    for a lean left and a lean right (both or neither: upright); the environment drops a lean unless its `lean`
    switch is on. One more after those (`SWITCH_CHOICES`) asks for the launcher out (set) or away (clear). The
    usual `ACTION` columns decode as before. There is no crouch, gait or fire-mode column: the motor applies those from
    the order.

    A peek is about the line to where the target was seen; with an order (`orders` on) about the order's primitive
    point, as under level 1, which gives level 0 no target.
    """
    order = obs.order
    return level0io.action_intents(
        obs.position,
        action,
        (lambda: level0env.peek_line_point(obs)) if order is None else (lambda: order.primitive_point),
        lambda batch: jnp.full(batch, TARGET, jnp.int32),
        walks=None if order is None else may_walk(order),
        jumps=True,
    )
