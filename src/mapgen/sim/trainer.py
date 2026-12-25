"""The trainer: the level-0 policy, trained with PPO from the initialized network, in a run folder.

The environment is the level-0 curriculum stage of `mapgen.sim.level0env`: one learning bot follows a
route on a micro-map and shoots at a passive target, with skill knobs sampled per episode. The policy is
small and reactive: a Flax MLP reads the current observation only (relative positions of the next
waypoint, the route's point and the target as seen `tracking_lag` seconds ago, the view angles, the episode
time, the knobs, the target's velocity relative to the bot and the view's yaw and pitch rates). It gives a
Gaussian move offset, a Gaussian view change (yaw and pitch for the tick, like a mouse; the motor clips it to
the turn limit) and Bernoulli choices: fire, peek, pie corner, side, the reserved jump and use. There is no aim choice:
the policy aims by turning its view (the operator's decision on the level-0 gate). A separate MLP head gives the value.

Each step is one PPO iteration: a batch of whole episodes played on the device (`lax.scan` over
`level0env.step`, no host transfer inside), then `ppo_epochs` full-batch updates. The aim, positional and grenade

The host runs several steps in one call of one compiled function (`Trainer.train_steps`): the key of each
step, the reset of its episodes, the rollout, the advantages and every update stay on the device, and the
logged numbers are only copied to the host at a `log_every` step. So the host's work per call is fixed and
does not grow with the steps in it.

Libraries: Flax for the network and its `serialization` for the checkpoints; Optax (Adam, with gradient
clipping and a learning-rate schedule) for the optimiser; rlax, DeepMind's maintained JAX RL library, for the
PPO parts it covers (the clipped surrogate loss and generalized advantage estimation). The device is
`jax.default_backend()`.

The run folder holds everything needed to read the run, and the trainer writes nothing outside it:

    config.yaml            the run settings (the trainer never changes it)
    checkpoints/step-N.msgpack   parameters, optimiser state and step; resume starts from the last one
    checkpoints/step-N.fingerprint.json   the layout and model versions the checkpoint was trained against
    metrics.jsonl          one line per logged step: the losses, and for PPO the return and episode count
    exams.json             the exam of each checkpoint on the training and the hold-out maps
    replays/step-N.json    the exam episodes on the training maps at each checkpoint
    replays/step-N.episode-K.light.json   the light record of each of those episodes (the seed, the action
                           codes and a keyframe every second), which `mapgen.sim.resim` re-runs on demand
    timing.jsonl           per logged step: the wall-clock time, the samples (environment steps) per second
                           since the last line, and the device's use and peak memory when it reports them
    run.json               the device and its memory

Every draw is a function of the seed and the step, and a checkpoint is written every `checkpoint_every`
steps. A stopped run (SIGTERM, or `stop_after_steps`) saves a checkpoint first, and a
resumed run gives the same files as an uninterrupted one, except `timing.jsonl` and `run.json`, which hold
the wall clock and the machine. Everything else depends on the seed and config only.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import json
import math
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
import rlax
from flax import linen, serialization
from pydantic import BaseModel, ConfigDict, Field, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.corpus.roles import refuse_generated_maps
from mapgen.report.episode_schema import LIGHT_SCHEMA
from mapgen.sim import (
    bullet_damage,
    episode_record,
    fingerprint,
    level0env,
    level0io,
    level0orderinput,
    level0reference,
    level0tables,
    movementexam,
    rays,
    setuptiming,
    weapon_stats,
)
from mapgen.sim.breakage import attached
from mapgen.sim.curriculum import (
    AIM_SKILL_SMOOTHING,
    LEVEL0_AIM,
    LEVEL0_MOVE_AND_SHOOT,
    LEVEL0_MOVEMENT,
    LEVEL0_POSITIONAL,
    LEVEL0_STAGE,
    MIN_RATE_EPISODES,
    MOVEMENT_REWARD,
    POSITIONAL_TIME_COST,
    STAGE_REWARD_TERMS,
    stage_reward_terms,
)
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.jaxmotor import (
    PEEK,
    PIE_CORNER,
    RAISE_SECONDS,
    IntentArrays,
)
from mapgen.sim.level0env import TARGET, Level0Config, Observation, Policy, level0_input
from mapgen.sim.level0exam import exam_config
from mapgen.sim.level0order import may_walk
from mapgen.sim.limits import (
    AIM_ERROR_DEG,
    AIM_MAX_ERROR_DEG,
    AIM_OFFSET_UNITS,
    AIM_TAIL_DF,
    AIM_VERTICAL_OFFSET_UNITS,
    AIM_VERTICAL_RATIO,
    RUN_SPEED,
)
from mapgen.sim.micromaps import SPACING
from mapgen.sim.nvml import read_gpu
from mapgen.sim.overfit import overfit_gaps
from mapgen.sim.regions import (
    LONG_MAX_AREAS,
    LONG_RADIUS,
    MAX_AREAS,
    RADIUS,
    REGION_HELD_OUT_MAPS,
    STOCK_MAPS,
    Region,
    community_held_out,
    community_map_names,
    ladder_counts,
    shared_sources,
    training_ladder_total,
)
from mapgen.sim.removedkeys import reject_removed_keys
from mapgen.sim.rl_dist import (
    beta_log_prob,
    beta_mode,
    beta_sample,
    tanh_gaussian_entropy_proxy,
    tanh_gaussian_log_prob,
    tanh_gaussian_mode,
    tanh_gaussian_sample,
)
from mapgen.sim.rl_league import HERStrategy, her_relabel
from mapgen.sim.rl_norm import (
    PopArtState,
    RunningStats,
    init_popart,
    init_running_stats,
    normalize_obs,
    popart_denormalize,
    popart_normalize,
    popart_update,
    symlog,
    twohot_decode,
    twohot_encode,
    update_running_stats,
)
from mapgen.sim.rl_ppo import cast_bf16, cast_fp32, compute_gae
from mapgen.sim.rl_rnn import GRUCellBlock, init_gru_carry
from mapgen.sim.settings import DEFAULT_KNOBS, HUMAN_AIM, HUMAN_LIMITS_VERSION_OFFSET, HUMAN_TURN, TRAINING_LOW_LIGHT
from mapgen.sim.skillsources import starts_group
from mapgen.sim.walls import outside_areas, wall_slices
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


def activation_function(name: str) -> Callable[[Any], Any]:
    """The hidden-layer activation of the level-0 network by its config name."""
    return linen.silu if name == "silu" else linen.tanh


RING_CHANNELS: Final = 8
RING_KERNEL: Final = 3


def split_ring(x: Any, rays: int, after_rays: int = 0) -> tuple[Any, Any]:
    """The features without the ring, and the ring as `(..., rays, 3)`: the three runs of `rays` values (distance,
    floor, crouch gain) that end `after_rays` features before the end of `x`, laid out as `features` puts them."""
    end = x.shape[-1] - after_rays
    runs = x[..., end - 3 * rays : end]
    ring = jnp.swapaxes(runs.reshape(*runs.shape[:-1], 3, rays), -1, -2)
    return jnp.concatenate([x[..., : end - 3 * rays], x[..., end:]], axis=-1), ring


class RingLayer(linen.Module):
    """One circular 1-D convolution of kernel `RING_KERNEL` over a ring `(..., rays, channels)`, written as each
    slot's window (the slot before it, itself and the slot after it, wrapping within the ring) and one matrix
    multiply. Its parameters have the names, shapes and initialisers of `linen.Conv`, so checkpoints of the
    convolution load as they are. The GPU runs a convolution over these small rings as many slow kernels. The
    window is built from fixed rolls, not a gather, because a gather's gradient is a slow scatter-add."""

    features: int

    @linen.compact
    def __call__(self, ring: Any) -> Any:
        channels = ring.shape[-1]
        kernel = self.param(
            "kernel", linen.initializers.lecun_normal(), (RING_KERNEL, channels, self.features), jnp.float32
        )
        bias = self.param("bias", linen.initializers.zeros_init(), (self.features,), jnp.float32)
        flat = jnp.concatenate([jnp.roll(ring, 1, axis=-2), ring, jnp.roll(ring, -1, axis=-2)], axis=-1)
        return flat @ kernel.reshape(RING_KERNEL * channels, self.features) + bias


class RingEncoder(linen.Module):
    """Two 1-D convolutions over a ring of rays, `(..., rays, 3)` in (distance, floor height, crouch gain), the
    same weights in every direction. The ring wraps, so turning the ring by one slot turns the output by one slot."""

    @linen.compact
    def __call__(self, ring: Any) -> Any:
        for layer in range(2):
            ring = linen.tanh(RingLayer(RING_CHANNELS, name=f"Conv_{layer}")(ring))
        return ring


class Level0Net(linen.Module):
    """The level-0 actor-critic: features in; the mean of the move and view change, the choice logits, their
    log-std and the values out. The values are one per reward term (`level0env.REWARD_TERMS`, in the value head's
    units), each the return that term alone would pay; `Trainer._apply` weighs them by the episode's own reward
    weights. So an episode is valued by the reward it is paid, whichever stage drew it. With
    `ring_encoder="conv"` and `rays` above zero, the `3 * rays` ring features
    (ending `after_rays` before the end of the input) go through a `RingEncoder`, and the flattened result
    replaces them in the input of the dense layers."""

    hidden: int
    initial_log_std: float = -1.5
    depth: int = 2
    activation: str = "tanh"
    layer_norm: bool = False
    rays: int = 0
    # How many features follow the rays in the input (the senses, when on).
    after_rays: int = 0
    ring_encoder: str = "concat"
    # Choices after the `CHOICES` (`LEAN_CHOICES` with lean on).
    extra_choices: int = 0
    # The network can choose the jump (`TrainConfig.jumping`).
    jumps: bool = False
    # The network can choose to hold its breath (`TrainConfig.gun_aim`).
    breath: bool = False
    # How many trailing inputs only the critic reads (`CRITIC_CONTEXT_FEATURES` with `critic_context` on): the
    # actor never sees them, so the policy still acts on what the bot can sense.
    critic_inputs: int = 0
    # Compact GRU hidden size on the actor backbone (0: feedforward only).
    gru_hidden: int = 0
    # Compress continuous observations with `rl_norm.symlog` before encoding.
    symlog_obs: bool = False
    # Number of two-hot symlog bins per reward-term value head (0: scalar value per term).
    value_bins: int = 0
    # Continuous action distribution: "gaussian" (legacy), "tanh_gaussian", or "beta".
    action_dist: str = "gaussian"

    def init_carry(self, batch_size: int, dtype: Any = jnp.float32) -> jax.Array:
        """Allocate a zero-initialized GRU hidden state of shape `(batch_size, gru_hidden)`."""
        return init_gru_carry(batch_size, max(self.gru_hidden, 0), dtype=dtype)

    def _head(self, x: Any) -> Any:
        for _ in range(self.depth):
            x = linen.Dense(self.hidden)(x)
            if self.layer_norm:
                x = linen.LayerNorm()(x)
            x = activation_function(self.activation)(x)
        return x

    @linen.compact
    def __call__(
        self,
        x: Any,
        carry: Any = None,
        prev_done: Any = None,
        *,
        return_carry: bool = False,
    ) -> tuple[Any, ...]:
        context = None
        if self.critic_inputs:
            x, context = x[..., : -self.critic_inputs], x[..., -self.critic_inputs :]
        if self.symlog_obs:
            x = symlog(x).astype(x.dtype)
            if context is not None:
                context = symlog(context).astype(context.dtype)
        if self.ring_encoder == "conv" and self.rays > 0:
            flat, ring = split_ring(x, self.rays, self.after_rays)
            encoded = RingEncoder()(ring)
            x = jnp.concatenate([flat, encoded.reshape(*ring.shape[:-2], -1)], axis=-1)
        actor = self._head(x)
        new_carry: Any = None
        if self.gru_hidden > 0:
            lead = actor.shape[:-1]
            flat_n = 1
            for dim in lead:
                flat_n *= dim
            c_in = (
                init_gru_carry(flat_n, self.gru_hidden, dtype=actor.dtype)
                if carry is None
                else jnp.asarray(carry, dtype=actor.dtype).reshape((flat_n, self.gru_hidden))
            )
            d_in = (
                jnp.zeros((flat_n,), dtype=jnp.bool_)
                if prev_done is None
                else jnp.asarray(prev_done, dtype=jnp.bool_).reshape((flat_n,))
            )
            c_out, a_out = GRUCellBlock(hidden_size=self.gru_hidden, name="gru")(
                c_in, actor.reshape((flat_n, actor.shape[-1])), d_in
            )
            new_carry = c_out.reshape((*lead, self.gru_hidden))
            actor = a_out.reshape((*lead, self.gru_hidden))
        cont_dim = 2 * GAUSSIAN if self.action_dist == "beta" else GAUSSIAN
        mean = linen.Dense(cont_dim)(actor)
        choices = linen.Dense(CHOICES + self.extra_choices)(actor)
        logits = level0io.with_reserved_off(choices, self.jumps, self.breath)
        critic = self._head(x if context is None else jnp.concatenate([x, context], axis=-1))
        # Zero at the start, so a term the network has never been paid for is valued at 0, not at a random value.
        zeros = linen.initializers.zeros_init()
        n_terms = len(level0env.REWARD_TERMS)
        if self.value_bins > 0:
            raw_v = linen.Dense(n_terms * self.value_bins, kernel_init=zeros, bias_init=zeros)(critic)
            value = raw_v.reshape((*critic.shape[:-1], n_terms, self.value_bins))
        else:
            value = linen.Dense(n_terms, kernel_init=zeros, bias_init=zeros)(critic)
        log_std = self.param("log_std", linen.initializers.constant(self.initial_log_std), (GAUSSIAN,))
        if return_carry and self.gru_hidden > 0:
            return mean, logits, log_std, value, new_carry
        return mean, logits, log_std, value


def extra_choices(config: TrainConfig) -> int:
    """How many choices follow the `CHOICES` in the network's action: none, the slide and lean ones with `lean`, and
    with a `launcher` those and the switch one (the lean columns stay, so the switch column has one place)."""
    if config.launcher is not None or config.launcher_mix:
        return LEAN_CHOICES + SWITCH_CHOICES
    return LEAN_CHOICES if config.lean else 0


def choice_bits(action: Any, width: int) -> Any:
    """The `width` choice bits of actions, with the choices the actions leave out (a teacher that never leans)
    taken as not chosen."""
    bits = action[..., GAUSSIAN : GAUSSIAN + width]
    missing = width - bits.shape[-1]
    if missing <= 0:
        return bits
    return jnp.concatenate([bits, jnp.zeros((*bits.shape[:-1], missing), bits.dtype)], axis=-1)


def _clone_distinct_buffers[T](tree: T) -> T:
    """Copy every JAX array leaf so donated parameter and optimizer leaves never alias."""
    return jax.tree.map(lambda x: jnp.array(x, copy=True) if isinstance(x, jax.Array) else x, tree)


def _beta_concentrations(raw: Any) -> tuple[jax.Array, jax.Array]:
    a_raw, b_raw = jnp.split(jnp.asarray(raw, dtype=jnp.float32), 2, axis=-1)
    return jax.nn.softplus(a_raw) + 1.0, jax.nn.softplus(b_raw) + 1.0


def _beta_entropy(alpha: jax.Array, beta: jax.Array, min_c: float = 1.0, max_c: float = 1e4) -> jax.Array:
    a = jnp.clip(alpha.astype(jnp.float32), min_c, max_c)
    b = jnp.clip(beta.astype(jnp.float32), min_c, max_c)
    lb = jax.lax.lgamma(a) + jax.lax.lgamma(b) - jax.lax.lgamma(a + b)
    ent = lb - (a - 1.0) * jax.lax.digamma(a) - (b - 1.0) * jax.lax.digamma(b) + (a + b - 2.0) * jax.lax.digamma(a + b)
    return jnp.sum(ent, axis=-1)


def _sample_continuous(key: Any, mean: Any, log_std: Any, action_dist: str = "gaussian") -> jax.Array:
    if action_dist == "tanh_gaussian":
        ls = jnp.broadcast_to(jnp.asarray(log_std, jnp.float32), mean.shape)
        action, _ = tanh_gaussian_sample(key, mean, ls)
        return action
    if action_dist == "beta":
        alpha, beta = _beta_concentrations(mean)
        return beta_sample(key, alpha, beta)
    return jnp.asarray(mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape))


def _continuous_mode(mean: Any, action_dist: str = "gaussian") -> jax.Array:
    if action_dist == "tanh_gaussian":
        return tanh_gaussian_mode(mean)
    if action_dist == "beta":
        alpha, beta = _beta_concentrations(mean)
        return beta_mode(alpha, beta)
    return jnp.asarray(mean)


def _log_prob(mean: Any, logits: Any, log_std: Any, action: Any, action_dist: str = "gaussian") -> Any:
    move = action[..., :GAUSSIAN]
    if action_dist == "tanh_gaussian":
        ls = jnp.broadcast_to(jnp.asarray(log_std, jnp.float32), mean.shape)
        cont_lp = tanh_gaussian_log_prob(mean, ls, move)
    elif action_dist == "beta":
        alpha, beta = _beta_concentrations(mean)
        cont_lp = beta_log_prob(alpha, beta, move)
    else:
        gaussian = -0.5 * (((move - mean) / jnp.exp(log_std)) ** 2 + 2 * log_std + math.log(2 * math.pi))
        cont_lp = jnp.sum(gaussian, axis=-1)
    bits = choice_bits(action, logits.shape[-1])
    bernoulli = bits * jax.nn.log_sigmoid(logits) + (1 - bits) * jax.nn.log_sigmoid(-logits)
    return cont_lp + jnp.sum(bernoulli, axis=-1)


def _episode_ends(lengths: Any, rewards: Any, gamma: float, steps: int | None) -> tuple[Any, Any, Any]:
    """Which steps count, the rewards and the discounts of a rollout of `rewards.shape[0]` steps.

    Episodes have a fixed length and end at the last step, so nothing is bootstrapped past it. With `steps` set,
    each episode (its length in `lengths`) ends at its own step: later steps earn nothing and are not counted."""
    if steps is None:
        return jnp.ones_like(rewards, dtype=jnp.bool_), rewards, jnp.full_like(rewards, gamma).at[-1].set(0.0)
    at = jnp.arange(steps)[:, None]
    valid = at < lengths[None, :]
    return valid, jnp.where(valid, rewards, 0.0), jnp.where(at == lengths[None, :] - 1, 0.0, gamma)


def add_counts(total: Any, more: Any) -> Any:
    """`total + more` where either may be a device array; a host zero is skipped so the sum makes no transfer."""
    if isinstance(total, int) and total == 0:
        return more
    if isinstance(more, int) and more == 0:
        return total
    return total + more


def episode_returns(played: level0env.Rollout, dtype: Any = None) -> Any:
    """The summed reward of each episode over its own steps only (the steps after its limit earn nothing)."""
    rewards = np.asarray(played.rewards, dtype)
    if played.lengths is not None:
        at = np.arange(rewards.shape[0])[:, None]
        rewards = np.where(at < np.asarray(played.lengths)[None, :], rewards, 0)
    return rewards.sum(axis=0)


def _standardise(values: Any, weight: Any | None) -> Any:
    """`values` with mean 0 and deviation 1 (over the samples whose `weight` is 1 when given)."""
    if weight is None:
        return (values - values.mean()) / (values.std() + 1e-8)
    average = _weighted_mean(weight)
    centred = values - average(values)
    return centred / (jnp.sqrt(average(centred**2)) + 1e-8)


def _standardise_by_source(advantages: Any, valid: Any, sources: tuple[int, ...], weighted: bool) -> Any:
    """`advantages` (steps by episodes) flattened, each source's episodes (`sources` counts them in order, along the
    episode axis) standardised on its own, so that every source has the same scale in the update."""
    parts = []
    start = 0
    for count in sources:
        block = slice(start, start + count)
        start += count
        part = advantages[:, block]
        parts.append(
            _standardise(part.reshape(-1), valid[:, block].reshape(-1) if weighted else None).reshape(part.shape)
        )
    return jnp.concatenate(parts, axis=1).reshape(-1)


def _unseen_explained(
    rewards: Any, discounts: Any, values: Any, valid: Any, sources: tuple[int, ...] | None
) -> dict[str, Any]:
    """`unseen_explained_<i>`: how much of the variance of source i's returns the critic explains on this batch before
    it trains on it (source 0 is the stage's own episodes, then the rehearsed ones in order; steps by episodes).

    The returns are the ones the episodes paid, without the critic's own estimate. A source whose episodes all paid the
    same has no variance to explain, so its value is 0, not the 1 or the large negative number of a division by
    nothing."""

    def back(later: Any, step: Any) -> tuple[Any, Any]:
        total = step[0] + step[1] * later
        return total, total

    _, returns = jax.lax.scan(back, jnp.zeros_like(rewards[0]), (rewards, discounts), reverse=True)
    out = {}
    start = 0
    for i, count in enumerate(sources or (rewards.shape[1],)):
        block = slice(start, start + count)
        start += count
        weight = valid[:, block].reshape(-1).astype(jnp.float32)
        paid = returns[:, block].reshape(-1)
        variance = _weighted_variance(paid, weight)
        left = _weighted_variance(paid - values[:, block].reshape(-1), weight)
        some = variance > NO_VARIANCE
        out[f"unseen_explained_{i}"] = jnp.where(some, 1.0 - left / jnp.where(some, variance, 1.0), 0.0)
    return out


def _policy_loss(ratio: Any, advantage: Any, epsilon: float, weight: Any | None) -> Any:
    """The clipped surrogate policy loss, over the samples whose `weight` is 1 when given."""
    if weight is None:
        return rlax.clipped_surrogate_pg_loss(ratio, advantage, epsilon)
    clipped = jnp.clip(ratio, 1.0 - epsilon, 1.0 + epsilon)
    return -_weighted_mean(weight)(jnp.minimum(ratio * advantage, clipped * advantage))


def _full_batch_grad(loss_fn: Callable[[Any], tuple[Any, Any]]) -> Callable[[Any], tuple[Any, Any]]:
    """`loss_fn`'s terms and gradient, from the whole batch at once."""

    def grad_terms(params: Any) -> tuple[Any, Any]:
        (_, terms), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        return terms, grads

    return grad_terms


def _weighted_mean(weight: Any) -> Any:
    """The mean over the samples whose `weight` is 1 (a mask), of a vector of one value per sample."""
    total = jnp.sum(weight)
    return lambda values: jnp.sum(weight * values) / total


def _entropy(
    logits: Any, log_std: Any, weight: Any | None = None, *, mean: Any = None, action_dist: str = "gaussian"
) -> Any:
    """The policy's entropy; with `weight` (a 0/1 mask), the choices' part averages over the counted samples."""
    p = jax.nn.sigmoid(logits)
    bernoulli = jnp.sum(-(p * jax.nn.log_sigmoid(logits) + (1 - p) * jax.nn.log_sigmoid(-logits)), axis=-1)
    choices = jnp.mean(bernoulli) if weight is None else _weighted_mean(weight)(bernoulli)
    if action_dist == "tanh_gaussian" and mean is not None:
        ls = jnp.broadcast_to(jnp.asarray(log_std, jnp.float32), mean.shape)
        cont = tanh_gaussian_entropy_proxy(mean, ls)
        cont_mean = jnp.mean(cont) if weight is None else _weighted_mean(weight)(cont)
        return cont_mean + choices
    if action_dist == "beta" and mean is not None:
        alpha, beta = _beta_concentrations(mean)
        cont = _beta_entropy(alpha, beta)
        cont_mean = jnp.mean(cont) if weight is None else _weighted_mean(weight)(cont)
        return cont_mean + choices
    return jnp.sum(log_std + 0.5 * LOG_2PI_E) + choices


def auto_reset_rollout(
    key: jax.Array,
    env_state: Any,
    obs: Any,
    *,
    step_fn: Callable[[Any, Any], tuple[Any, Any, jax.Array, jax.Array, jax.Array, dict[str, Any]]],
    reset_fn: Callable[[jax.Array], tuple[Any, Any]],
    policy_fn: Callable[[jax.Array, Any], tuple[Any, jax.Array]],
    horizon: int,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    bootstrap_value_fn: Callable[[Any], jax.Array] | None = None,
) -> tuple[Any, Any, dict[str, jax.Array]]:
    """Run a fixed-horizon auto-resetting rollout with terminated vs truncated GAE bootstrapping."""

    def _scan_step(carry: tuple[Any, Any], step_key: jax.Array) -> tuple[tuple[Any, Any], dict[str, Any]]:
        k_pol, k_rst = jax.random.split(step_key)
        state, cur_obs = carry
        action, value = policy_fn(k_pol, cur_obs)
        next_state, next_obs, reward, terminated, truncated, info = step_fn(state, action)
        done = jnp.asarray(terminated, jnp.bool_) | jnp.asarray(truncated, jnp.bool_)
        final_obs = info.get("final_obs", next_obs)
        boot_v = (
            bootstrap_value_fn(final_obs).astype(jnp.float32)
            if bootstrap_value_fn is not None
            else value.astype(jnp.float32)
        )
        rst_state, rst_obs = reset_fn(k_rst)
        out_state = jax.tree.map(
            lambda r, n: jnp.where(done.reshape((*done.shape, *((1,) * (r.ndim - done.ndim)))), r, n),
            rst_state,
            next_state,
        )
        out_obs = jax.tree.map(
            lambda r, n: jnp.where(done.reshape((*done.shape, *((1,) * (r.ndim - done.ndim)))), r, n),
            rst_obs,
            next_obs,
        )
        return (out_state, out_obs), {
            "obs": cur_obs,
            "action": action,
            "value": value.astype(jnp.float32),
            "bootstrap_value": boot_v,
            "reward": reward.astype(jnp.float32),
            "terminated": jnp.asarray(terminated, jnp.bool_),
            "truncated": jnp.asarray(truncated, jnp.bool_),
        }

    keys = jax.random.split(key, horizon)
    (final_state, final_obs), traj = jax.lax.scan(_scan_step, (env_state, obs), keys)
    adv, returns = compute_gae(
        traj["reward"],
        traj["value"],
        traj["bootstrap_value"],
        traj["terminated"],
        traj["truncated"],
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    traj["advantages"] = adv
    traj["returns"] = returns
    return final_state, final_obs, traj


def relabel_level0_her(
    key: jax.Array,
    achieved_goals: jax.Array,
    desired_goals: jax.Array,
    rewards: jax.Array,
    dones: jax.Array,
    *,
    strategy: HERStrategy = "future",
    relabel_prob: float = 0.8,
    goal_tolerance: float = 1e-3,
    achieved_fn: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Apply sparse outcome-only HER relabeling (`rl_league.her_relabel`) to a level-0 rollout."""
    return her_relabel(
        key,
        achieved_goals,
        desired_goals,
        rewards,
        dones,
        strategy=strategy,
        relabel_prob=relabel_prob,
        goal_tolerance=goal_tolerance,
        achieved_fn=achieved_fn,
    )


def _weighted_variance(values: Any, weight: Any) -> Any:
    """The variance of `values` over the samples whose `weight` is 1."""
    average = _weighted_mean(weight)
    return average((values - average(values)) ** 2)


def _greedy(mean: Any, logits: Any, *, action_dist: str = "gaussian") -> Any:
    """The greedy action, its move offset and view change on the grids of the light replay record."""
    cont = _continuous_mode(mean, action_dist)
    move = episode_record.snap(cont[..., :MOVE])
    view = episode_record.snap_view(cont[..., MOVE:GAUSSIAN])
    return jnp.concatenate([move, view, (logits > 0).astype(jnp.float32)], axis=-1)


def greedy_order_policy(c: TrainConfig) -> Callable[[Any, level0io.Level0Input, Any], Any]:
    """The greedy action of the level-0 network of `c` for one bot from its own input and its order: the input
    `level0io.level0_features` builds, and the action the trainer's greedy policy takes. This is the network
    `mapgen.sim.level0hook.learned_level0` plays under level 1. Only a network trained with `orders` reads that
    input."""
    if not c.orders:
        raise TrainerError("only a level-0 network trained with orders reads its own input and the order")
    net = level0_net(c)

    def apply(params: Any, own: level0io.Level0Input, order: Any) -> Any:
        mean, logits = net.apply(params, level0io.level0_features(own, order)[None])[:2]
        return _greedy(mean, logits)[0]

    return apply


def restore_checked(target: Any, data: bytes) -> Any:
    """`target` filled from the msgpack checkpoint `data`. Raises `TrainerError` when an array of the checkpoint
    has another shape than the same array of `target`: a level-0 checkpoint of an older network layout (the one
    with an aim choice and no view change, or other features) is refused, never loaded into the wrong places."""
    try:
        loaded = serialization.from_bytes(target, data)
    except (ValueError, KeyError, TypeError) as error:
        raise TrainerError(f"not a usable checkpoint: {error}") from error
    expected = jax.tree_util.tree_flatten_with_path(target)[0]
    found = jax.tree_util.tree_leaves(loaded)
    for (path, want), got in zip(expected, found, strict=True):
        if np.shape(want) != np.shape(got):
            raise TrainerError(
                f"the checkpoint is of another network layout: {jax.tree_util.keystr(path)} has shape "
                f"{np.shape(got)}, this trainer's has {np.shape(want)} (a level-0 checkpoint from before the "
                "learned view change must be trained again)"
            )
    return loaded


def _fit_critic_context(want: Any, got: Any) -> Any:
    """`got` (checkpoint parameters) with each kernel that differs from `want` only by the critic-only inputs
    resized to `want`'s rows. Those inputs are the trailing rows of the critic's first layer: a stage with
    `critic_context` off drops them, one with it on adds them as zeros, so the actor and the rest of the critic
    carry over unchanged."""
    if isinstance(want, dict) and isinstance(got, dict):
        return {k: _fit_critic_context(want[k], v) if k in want else v for k, v in got.items()}
    have, need = np.shape(got), np.shape(want)
    if len(have) == 2 and len(need) == 2 and have[1] == need[1] and abs(have[0] - need[0]) == CRITIC_CONTEXT_FEATURES:
        array = np.asarray(got)
        if have[0] > need[0]:
            return array[: need[0]]
        return np.concatenate([array, np.zeros((need[0] - have[0], need[1]), array.dtype)], axis=0)
    return got


def _is_critic_leaf(path: Any, depth: int) -> bool:
    """Whether the parameter at `path` (in a `Level0Net`) belongs to the critic alone. The modules number in the
    order the network creates them: the actor's `depth` dense layers, the mean and logits heads, then the critic's
    `depth` dense layers and the value head. Layer norms count apart: the actor's first, then the critic's."""
    names = [getattr(k, "key", None) for k in path]
    module = next((n for n in names if isinstance(n, str) and "_" in n), "")
    kind, _, number = module.rpartition("_")
    if not number.isdigit():
        return False
    return (kind == "Dense" and int(number) >= depth + 2) or (kind == "LayerNorm" and int(number) >= depth)


def _critic_part(before: Any, after: Any, depth: int) -> Any:
    """`after` for the critic's parameters and `before` for every other one (the actor's, the ring encoder's and
    `log_std`)."""
    return jax.tree_util.tree_map_with_path(
        lambda path, old, new: new if _is_critic_leaf(path, depth) else old, before, after
    )


def level0_checkpoint(data: bytes) -> bytes:
    """The `{"params": ...}` checkpoint of the level-0 network inside any stage checkpoint.

    A stage that adds a head (grenades) stores `{"level0": ..., "throw": ...}` under `params`; the other stages
    store the level-0 parameters themselves. Both give bytes `Trainer.params_from_bytes` reads, so an earlier
    stage's exam can run on a later stage's checkpoint."""
    stored = serialization.msgpack_restore(data)["params"]
    if isinstance(stored, dict) and "level0" in stored:
        return bytes(serialization.msgpack_serialize({"params": stored["level0"]}))
    return data


def lr_schedule(config: TrainConfig, decay_iterations: int) -> Any:
    """The PPO learning rate by iteration of one stage: full at iteration 0, `ppo_lr_final_fraction` of it from
    `decay_iterations` on (0: always full)."""
    if decay_iterations <= 0:
        return optax.constant_schedule(config.ppo_learning_rate)
    return optax.linear_schedule(
        config.ppo_learning_rate, config.ppo_learning_rate * config.ppo_lr_final_fraction, decay_iterations
    )


def stage_checkpoint(stage: str, state: _State) -> bytes:
    """A PPO stage's checkpoint: the weights (what a later stage warm-starts from) and, under `resume`, the
    optimiser state and the iteration of this stage, so a resumed run continues the learning-rate schedule and
    Adam's moments exactly."""
    resume: dict[str, Any] = {"stage": stage, "opt_state": state.opt_state, "iteration": state.step}
    if state.aim_skill is not None:
        resume["aim_skill"] = np.float32(state.aim_skill)
    return bytes(serialization.to_bytes({"params": state.params, "resume": resume}))


def reset_log_std(params: Any, value: float) -> Any:
    """`params` with the noise of every Gaussian head (the move and the view) at `value`. Without a reset the noise
    a stage's PPO left in them reaches the next group's first stage: a view head noisy enough to turn at the limit
    every tick never finds the target."""
    log_std = params["params"]["log_std"]
    return {**params, "params": {**params["params"], "log_std": jnp.full_like(log_std, value)}}


def stage_start(trainer: Trainer, stage: str, checkpoint: bytes | None) -> _State:
    """The state a PPO stage starts from. A checkpoint this stage saved resumes where it stopped; any other
    (the previous stage's, or none) gives its weights, a new optimiser and iteration 0. The noise (`log_std`) is
    reset at the first stage of each skill-source group and carried inside it (`starts_group`)."""
    params = trainer._initial().params if checkpoint is None else trainer.params_from_bytes(checkpoint)
    saved = None
    if checkpoint is not None:
        try:
            saved = serialization.msgpack_restore(checkpoint).get("resume")
        except (ValueError, KeyError, TypeError, AttributeError):
            saved = None
    if isinstance(saved, dict) and saved.get("stage") == stage:
        fresh = trainer.ppo_optimizer.init(params)
        target: dict[str, Any] = {"stage": stage, "opt_state": fresh, "iteration": 0}
        if "aim_skill" in saved:
            target["aim_skill"] = np.float32(0.0)
        loaded = restore_checked({"params": params, "resume": target}, checkpoint or b"")
        resume = loaded["resume"]
        skill = jnp.float32(resume["aim_skill"]) if "aim_skill" in resume else None
        return _State(loaded["params"], resume["opt_state"], int(resume["iteration"]), skill)
    previous = saved.get("stage") if isinstance(saved, dict) else None
    if starts_group(previous if isinstance(previous, str) else None, stage):
        params = reset_log_std(params, trainer.config.initial_log_std)
    return _State(params, trainer.ppo_optimizer.init(params), 0)


def _episode_end(goal_done: Any) -> dict[str, Any]:
    """Where an episode ended, as the frame a player shows it at: the frame after the first step that ended it on
    its goal reward (the bots are frozen from there), or the last frame when only the time limit ended it."""
    ticks = len(goal_done)
    if not ticks:
        return {"tick": 0, "kind": "time"}
    done = np.flatnonzero(goal_done)
    if done.size:
        return {"tick": min(int(done[0]) + 1, ticks - 1), "kind": "goal"}
    return {"tick": ticks - 1, "kind": "time"}


@dataclass
class _State:
    params: Any
    opt_state: Any
    step: int
    # The aim stage's estimate of the reward paid per round missed in sight (a diagnostic); None until
    # the first batch has measured it.
    aim_skill: Any = None


def first_exam_program(env: Level0Config) -> str:
    """A short name of the compiled reset program of `env`, to tell the splits' programs apart in the log."""
    return hashlib.sha256(level0env.program_key(env).encode()).hexdigest()[:12]


def level0_net(c: TrainConfig) -> Level0Net:
    """The level-0 network of a configuration."""
    return Level0Net(
        hidden=c.hidden,
        initial_log_std=c.initial_log_std,
        depth=c.depth,
        activation=c.activation,
        layer_norm=c.layer_norm,
        rays=c.rays,
        after_rays=(
            ORDER_FEATURES
            + LOOKAHEAD_FEATURES
            + (NEXT_LINK_FEATURES if c.ladder_training else 0)
            + (LOADOUT_FEATURES if c.episode_loadout else 0)
            + (ARMOUR_FEATURES if c.armour_seen else 0)
            + (OWN_ARMOUR_FEATURES if c.own_armour else 0)
            + (OWN_WEIGHT_FEATURES if c.own_weight else 0)
            if c.orders
            else (SENSE_FEATURES if c.senses else 0)
            + (WEAPON_FEATURES if c.weapon_lowering else 0)
            + (LOADOUT_FEATURES if c.episode_loadout else 0)
            + (ARMOUR_FEATURES if c.armour_seen else 0)
            + (OWN_ARMOUR_FEATURES if c.own_armour else 0)
            + (OWN_WEIGHT_FEATURES if c.own_weight else 0)
            + (URGENCY_FEATURES if c.urgency else 0)
            + (LADDER_FEATURES if c.ladder_training else 0)
        )
        + (LAUNCHER_FEATURES if c.launcher is not None or c.launcher_mix else 0)
        + (HEALTH_FEATURES if c.falling and not c.orders else 0),
        ring_encoder=c.ring_encoder,
        extra_choices=extra_choices(c),
        jumps=c.jumping,
        breath=c.gun_aim,
        critic_inputs=CRITIC_CONTEXT_FEATURES if c.critic_context else 0,
        gru_hidden=c.gru_hidden,
        symlog_obs=c.symlog_obs,
        value_bins=c.twohot_bins if c.use_symlog_value else 0,
        action_dist=c.action_dist,
    )


def plain_width(c: TrainConfig) -> int:
    """The width of `features(obs)` for a configuration, with its ray features: what the actor reads."""
    return feature_count(
        c.senses,
        c.weapon_lowering,
        c.episode_loadout,
        c.urgency,
        c.ladder_training,
        orders=c.orders,
        launcher=c.launcher is not None or bool(c.launcher_mix),
        health=c.falling and not c.orders,
        armour_seen=c.armour_seen,
        own_armour=c.own_armour,
        own_weight=c.own_weight,
    ) + rays.ray_features(c.rays)


def critic_context(state: level0env.Level0State, obs: Observation) -> Any:
    """What only the critic reads (`TrainConfig.critic_context`): the share of the episode's own step limit still
    to play, and the goal relative to the bot (its three offsets and its distance, in `SCALE` units). The return
    of a step is the goal reward less the time to reach it, so it depends on both; the actor's input has neither
    (it sees the next waypoint, not the goal), which leaves the value mostly unexplained."""
    left = jnp.clip((state.steps - state.step) / jnp.maximum(state.steps, 1), 0.0, 1.0)
    offset = (state.goal - obs.position) / SCALE
    return jnp.concatenate([left[..., None], offset, jnp.linalg.norm(offset, axis=-1, keepdims=True)], axis=-1).astype(
        jnp.float32
    )


def value_input(x: Any, c: TrainConfig, state: level0env.Level0State, obs: Observation) -> Any:
    """The actor's features `x` with what the value reads after them: the critic's own inputs (with
    `critic_context`) and the episode's reward weights, which weigh the network's value of each reward term."""
    if c.critic_context:
        x = jnp.concatenate([x, critic_context(state, obs)], axis=-1)
    return jnp.concatenate([x, jnp.asarray(state.weights, jnp.float32)], axis=-1)


def with_term_values(params: Any, goal_weight: float) -> Any:
    """The level-0 `params` (`{"params": ...}`) of a network with one value output, as a network with one value
    per reward term. That value was mostly the movement return, so it becomes the goal term's value over
    `goal_weight` and `VALUE_GAIN`: an episode paid the movement reward is valued as before, and one paid only for
    other terms (hits) at 0. Other parameters are returned as they are."""
    inner = params.get("params") if isinstance(params, dict) else None
    if not isinstance(inner, dict):
        return params
    for name, layer in inner.items():
        if not str(name).startswith("Dense_") or not isinstance(layer, dict) or "kernel" not in layer:
            continue
        kernel = layer["kernel"]
        if np.ndim(kernel) != 2 or np.shape(kernel)[1] != 1:
            continue
        goal = level0env.REWARD_TERMS.index("goal")
        terms = len(level0env.REWARD_TERMS)
        wide = np.zeros((np.shape(kernel)[0], terms), np.float32)
        wide[:, goal] = np.asarray(kernel, np.float32)[:, 0] / (goal_weight * VALUE_GAIN)
        bias = np.zeros(terms, np.float32)
        bias[goal] = float(np.asarray(layer["bias"]).reshape(-1)[0]) / (goal_weight * VALUE_GAIN)
        return {**params, "params": {**inner, name: {**layer, "kernel": wide, "bias": bias}}}
    return params


def initial_params(net: Level0Net, c: TrainConfig) -> Any:
    """The freshly initialised parameters of `net`, with the input width the configuration gives."""
    return net.init(jax.random.key(c.seed), jnp.zeros((1, plain_width(c) + net.critic_inputs)))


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


@functools.partial(jax.jit, static_argnums=(0,), static_argnames=("steps", "parts", "own_episodes", "sources"))
def _jit_ppo_step(  # noqa: PLR0917 - mirrors Trainer._ppo positional and keyword arguments
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    env_state: Any,
    obs: Observation,
    key: Any,
    *,
    iteration: Any = 0,
    steps: int | None = None,
    parts: tuple[tuple[int, int], ...] | None = None,
    own_episodes: int | None = None,
    sources: tuple[int, ...] | None = None,
    skill: Any = None,
    critic_only: bool = False,
) -> tuple[Any, Any, Any]:
    return trainer._ppo(
        params,
        opt_state,
        env_state,
        obs,
        key,
        iteration=iteration,
        steps=steps,
        parts=parts,
        own_episodes=own_episodes,
        sources=sources,
        skill=skill,
        critic_only=critic_only,
    )


@functools.partial(
    jax.jit,
    static_argnums=(0,),
    static_argnames=("steps", "parts", "own_episodes", "sources"),
    donate_argnums=(1, 2),
)
def _jit_ppo_step_donated(  # noqa: PLR0917 - mirrors Trainer._ppo with donated buffers
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    env_state: Any,
    obs: Observation,
    key: Any,
    *,
    iteration: Any = 0,
    steps: int | None = None,
    parts: tuple[tuple[int, int], ...] | None = None,
    own_episodes: int | None = None,
    sources: tuple[int, ...] | None = None,
    skill: Any = None,
    critic_only: bool = False,
) -> tuple[Any, Any, Any]:
    return trainer._ppo(
        params,
        opt_state,
        env_state,
        obs,
        key,
        iteration=iteration,
        steps=steps,
        parts=parts,
        own_episodes=own_episodes,
        sources=sources,
        skill=skill,
        critic_only=critic_only,
    )


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_ppo_steps(  # noqa: PLR0917 - mirrors Trainer._ppo_loop positional arguments
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    base: Any,
    first: Any,
    count: Any,
    tables: level0env.MapTables,
    skill: Any,
) -> tuple[Any, ...]:
    return trainer._ppo_loop(params, opt_state, base, first, count, tables, skill)


@functools.partial(jax.jit, static_argnums=(0,), donate_argnums=(1, 2))
def _jit_ppo_steps_donated(  # noqa: PLR0917 - mirrors Trainer._ppo_loop with donated buffers
    trainer: Trainer,
    params: Any,
    opt_state: Any,
    base: Any,
    first: Any,
    count: Any,
    tables: level0env.MapTables,
    skill: Any,
) -> tuple[Any, ...]:
    return trainer._ppo_loop(params, opt_state, base, first, count, tables, skill)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_act(trainer: Trainer, params: Any, obs: Observation) -> jax.Array:
    mean, logits = trainer._apply(params, features(obs, trainer.config.senses))[:2]
    return _greedy(mean, logits, action_dist=trainer.config.action_dist)


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_intent(trainer: Trainer, params: Any, obs: Observation) -> IntentArrays:
    return to_intent(obs, _jit_act(trainer, params, obs))


class Trainer:
    """One run in one folder. `run` trains from the last checkpoint (or the start) up to `config.steps`."""

    # While an exam judges the policy at one urgency (`mapgen.sim.urgencyexam`), the urgency of every episode.
    exam_urgency: float | None = None

    def __init__(
        self,
        run_dir: Path,
        config: TrainConfig | None = None,
        *,
        lr_decay: int | None = None,
        stage_name: str | None = None,
    ) -> None:
        """`lr_decay`: the stage's own learning-rate decay length in PPO iterations (None: the config's shared one).
        `stage_name`: the curriculum stage this trainer records for (None: the one the config names)."""
        self.run_dir = run_dir
        self.stage_name = stage_name
        # Replay files are encoded and written here when `background_writes` is set (a training run), so the device
        # keeps training meanwhile; `flush_writes` waits for them.
        self.background_writes = False
        self._writer: ThreadPoolExecutor | None = None
        self._pending: list[Future[None]] = []
        self._scripted = ScriptedReference()
        self._first_exam_done = False
        self.config = config if config is not None else read_config(run_dir / CONFIG_NAME)
        c = self.config
        self.net = level0_net(c)
        # Adam with a unit step: the step size of each iteration comes from `ppo_schedule`, so the optimiser
        # state (and every checkpoint) has the same shape whether or not the learning rate decays.
        self.ppo_optimizer = optax.chain(optax.clip_by_global_norm(c.max_grad_norm), optax.adam(1.0))
        self.ppo_schedule = lr_schedule(c, c.ppo_lr_decay_iterations if lr_decay is None else lr_decay)
        with contextlib.ExitStack() as setup:
            if not setuptiming.writing():
                # Alone (not a curriculum stage, which writes them to its own log), each setup part goes to this
                # run's timing log when it ends, so a stopped setup still shows the maps it finished.
                run_dir.mkdir(parents=True, exist_ok=True)
                setup.enter_context(setuptiming.written_to(run_dir / TIMING_NAME, phase="setup", step=0))
            stock = c.corpus or c.region_files
            # Level 0 plays without plants (ledger rows `sight.plants` and `sight.view_brushes`).
            self.sources = (
                None
                if stock is None
                else attached(
                    shared_sources(Path(stock), c.region_maps or STOCK_MAPS, exported=c.corpus is None, plants=False),
                    Path(stock),
                    exported=c.corpus is None,
                )
            )
            self.community_names: tuple[str, ...] = ()
            if c.community_region_files is not None and c.stage == "movement" and self.sources is not None:
                folder = Path(c.community_region_files)
                self.community_names = community_map_names(folder)
                refuse_generated_maps(self.community_names, "community_region_files")
                taken = set(self.community_names) & (set(self.sources) | set(c.extra_region_maps))
                if taken:
                    raise ValueError(f"community_region_files holds maps already in use: {sorted(taken)}")
                more = shared_sources(folder, self.community_names, exported=True, plants=False)
                self.sources = {**self.sources, **attached(more, folder, exported=True)}
            if c.extra_region_files is not None and c.stage == "movement" and self.sources is not None:
                folder = Path(c.extra_region_files)
                more = shared_sources(folder, c.extra_region_maps, exported=True, plants=False)
                self.sources = {**self.sources, **attached(more, folder, exported=True)}
        # Training draws how strong low light is in each episode; the exams keep the default, one strength.
        self.env = replace(self._env(c.rollout_episodes), low_light_strength=TRAINING_LOW_LIGHT)
        self.stop = threading.Event()
        # `critic_only` is traced, so the critic's warm-up and the training after it share one program.
        self._ppo_step = _BoundJit(_jit_ppo_step_donated if c.donate_buffers else _jit_ppo_step, self)
        self._ppo_steps = _BoundJit(_jit_ppo_steps_donated if c.donate_buffers else _jit_ppo_steps, self)
        self._act = _BoundJit(_jit_act, self)
        self.obs_stats: RunningStats | None = init_running_stats((plain_width(c),)) if c.use_obs_norm else None
        self.popart_state: PopArtState | None = init_popart((len(level0env.REWARD_TERMS),)) if c.use_popart else None
        # The greedy policy as intents in one compiled call: run op by op, building them costs more than the network.
        self._intent: Callable[[Any, Observation], IntentArrays] = _BoundJit(_jit_intent, self)
        self._ppo_compiled = False
        self._tables: level0env.MapTables | None = None
        self.episodes_per_minute: float | None = None
        self._ladder_cover_counts: dict[str, int] | None = None

    def _reward_weights(self) -> dict[str, float]:
        stage = LEVEL0_MOVEMENT if self.config.stage == "movement" else LEVEL0_AIM
        return stage_reward_weights(self.config, stage.name)

    def _env(self, batch: int) -> Level0Config:
        """The environment of PPO and the exams: regions of the stock maps when the run has a corpus."""
        c = self.config
        return Level0Config(
            # The movement stage's exam is the one that plays the ladder micro-maps.
            stage=LEVEL0_MOVEMENT.stage if c.stage == "movement" else LEVEL0_STAGE,
            batch=batch,
            skill_ranges=level0env.SKILL_RANGES,
            draw_server_values=True,
            episode_seconds=c.seconds,
            region_sources=self.sources,
            held_out=(
                tuple(sorted(REGION_HELD_OUT_MAPS | community_held_out(self.community_names)))
                if self.community_names
                else None
            ),
            region_count=c.region_count,
            ladder_training=c.ladder_training,
            cover_ladders=c.stage == "movement",
            # Ladders are a share of the training episodes like the other non-flat kinds.
            terrain_shares=level0env.LADDER_TRAINING_SHARES if c.ladder_training else level0env.DEFAULT_TERRAIN_SHARES,
            split_region_maps=c.extra_region_maps if c.stage == "movement" and self.sources is not None else (),
            region_seed=c.seed,
            # The aim stage trains and examines long range, which the default regions are too small to hold.
            region_radius=LONG_RADIUS if c.stage == "aim" else RADIUS,
            region_max_areas=LONG_MAX_AREAS if c.stage == "aim" else MAX_AREAS,
            require_ranges=c.stage == "aim" and self.sources is not None,
            region_cache=None if c.region_cache is None else Path(c.region_cache),
            reward_weights=self._reward_weights(),
            # Movement's whole task is the goal; a stage with a target plays on after it, so that arriving never
            # costs the hits the rest of the episode could pay.
            end_at_goal=c.stage == "movement",
            # Walking the route is the whole movement task. The target joins it only as an obstacle that blocks the
            # bot (`bot_collision`): the movement reward has no hit, exposure or shot term and its teacher never
            # looks at it.
            with_target=c.stage != "movement" or c.bot_collision,
            goal_ranges=c.stage == "movement",
            rays=c.rays,
            ray_refresh=c.ray_refresh,
            ray_step=c.ray_step,
            ray_crouch=c.ray_crouch,
            guns=c.guns,
            lean=c.lean,
            weapon_lowering=c.weapon_lowering,
            sights=c.sights,
            gun_aim=c.gun_aim,
            episode_loadout=c.episode_loadout,
            armour_seen=c.armour_seen,
            own_armour=c.own_armour,
            own_weight=c.own_weight,
            target_health=c.episode_loadout,
            weapon_draw=c.weapon_draw,
            urgency=c.urgency,
            orders=c.orders,
            order_stage="movement" if c.stage == "movement" else "aim",
            follow_up_share=c.follow_up_share if c.stage == "movement" else 0.0,
            bot_collision=c.bot_collision,
            falling=c.falling,
            jumping=c.jumping,
            target_fires=c.target_fires and c.guns != "off",
            urgency_value=self.exam_urgency,
            low_cover=c.low_cover,
            launcher=c.launcher,
            launcher_mix=c.launcher_mix,
            launcher_share=c.launcher_share,
            start_rounds=c.start_rounds,
        )

    def _raw_value_logits(self, params: Any, x: Any) -> jax.Array:
        """Return raw two-hot value logits `(*lead, n_terms, value_bins)` for exact cross-entropy training."""
        terms = len(level0env.REWARD_TERMS)
        if x.shape[-1] == plain_width(self.config) + self.net.critic_inputs + terms:
            x = x[..., :-terms]
        if self.net.critic_inputs and x.shape[-1] == plain_width(self.config):
            x = jnp.concatenate([x, jnp.zeros((*x.shape[:-1], self.net.critic_inputs), x.dtype)], axis=-1)
        if self.config.use_bf16:
            _, _, _, values_r = self.net.apply(cast_bf16(params), cast_bf16(x))  # ty: ignore[invalid-assignment]
            return values_r.astype(jnp.float32)
        _, _, _, values = self.net.apply(params, x)  # ty: ignore[invalid-assignment]
        return jnp.asarray(values, dtype=jnp.float32)

    def _apply(self, params: Any, x: Any) -> tuple[Any, Any, Any, Any]:
        """The network's outputs for `x`, with the value of each sample's own reward. `x` ends with the episode's
        reward weights (`value_input`) where the value is read; acting gives no weights and gets a value of 0."""
        terms = len(level0env.REWARD_TERMS)
        weights = None
        if x.shape[-1] == plain_width(self.config) + self.net.critic_inputs + terms:
            x, weights = x[..., :-terms], x[..., -terms:]
        if self.net.critic_inputs and x.shape[-1] == plain_width(self.config):
            # Acting has no goal or limit to give: the value is not read there.
            x = jnp.concatenate([x, jnp.zeros((*x.shape[:-1], self.net.critic_inputs), x.dtype)], axis=-1)
        if self.config.use_bf16:
            mean_r, logits_r, log_std_r, values_r = self.net.apply(cast_bf16(params), cast_bf16(x))  # ty: ignore[invalid-assignment]
            mean = mean_r.astype(jnp.float32)
            logits = logits_r.astype(jnp.float32)
            log_std = log_std_r.astype(jnp.float32)
            values = values_r.astype(jnp.float32)
        else:
            mean, logits, log_std, values = self.net.apply(params, x)  # ty: ignore[invalid-assignment]
        if self.net.value_bins > 0:
            values = twohot_decode(values, from_logits=True, use_symlog=True)
        elif self.popart_state is not None:
            values = popart_denormalize(values, self.popart_state)
        value = (
            jnp.zeros(values.shape[:-1], values.dtype)
            if weights is None
            else VALUE_GAIN * jnp.sum(values * weights, axis=-1)
        )
        move_floor, view_floor = self.config.min_log_std, self.config.min_log_std_view
        if move_floor is not None or view_floor is not None:
            # The move and view heads have floors of their own: a floor sized for the move noise would keep the aim
            # too noisy to hit.
            move, view = log_std[..., :MOVE], log_std[..., MOVE:]
            if move_floor is not None:
                move = jnp.maximum(move, move_floor)
            if view_floor is not None:
                view = jnp.maximum(view, view_floor)
            log_std = jnp.concatenate([move, view], -1)
        return mean, logits, log_std, value

    # PPO.

    def _collect(
        self,
        params: Any,
        env_state: Any,
        obs: Observation,
        key: Any,
        steps: int | None = None,
        *,
        parts: tuple[tuple[int, int], ...] | None = None,
    ) -> tuple[Any, ...]:
        if parts is not None:
            return self._collect_parts(params, env_state, obs, key, parts)
        size, episodes = self.config.ppo_chunk_episodes, env_state.steps.shape[0]
        if 0 < size < episodes:
            return self._collect_slices(params, env_state, obs, key, steps, size)
        return self._collect_whole(params, env_state, obs, key, steps)

    def _collect_slices(  # noqa: PLR0917 - the arguments of `_collect_whole` and the slice size
        self, params: Any, env_state: Any, obs: Observation, key: Any, steps: int | None, size: int
    ) -> tuple[Any, ...]:
        """`_collect_whole` of slices of `size` episodes (the last one filled up), one after the other, joined
        along the episode axis. The step reads the maps' tables per episode, and a whole batch's copies of them
        (the compiler keeps them for the whole rollout) grow with the batch times the tables' size; a slice's do
        not. Each slice draws from its own stream of `key`, apart from the minibatch shuffle's."""
        episodes = env_state.steps.shape[0]
        count = -(-episodes // size)
        # The last slice is filled up with copies of the batch's last episode; its results are dropped.
        pick = jnp.minimum(jnp.arange(count * size), episodes - 1)
        stacked_state = level0env.episode_leaves(lambda a: a[pick].reshape(count, size, *a.shape[1:]), env_state)
        stacked_obs = jax.tree.map(lambda a: a[pick].reshape(count, size, *a.shape[1:]), obs)
        slice_keys = jax.random.fold_in(key, SLICE_STREAM)

        def one(_: Any, index: Any) -> tuple[None, Any]:
            state = level0env.episode_leaves(lambda a: a[index], stacked_state)
            seen = jax.tree.map(lambda a: a[index], stacked_obs)
            return None, self._collect_whole(params, state, seen, jax.random.fold_in(slice_keys, index), steps)

        _, slices = jax.lax.scan(one, None, jnp.arange(count))
        # (slices, steps, size, ...) -> (steps, episodes, ...)
        return tuple(
            jnp.moveaxis(a, 0, 1).reshape(a.shape[1], count * size, *a.shape[3:])[:, :episodes] for a in slices
        )

    def update_obs_stats(self, obs_batch: jax.Array) -> jax.Array:
        """Normalize `obs_batch` with running EMA stats and update stats in float32."""
        if self.obs_stats is None:
            self.obs_stats = init_running_stats(obs_batch.shape[-1:])
        normed = normalize_obs(obs_batch, self.obs_stats, clip=self.config.obs_clip)
        self.obs_stats = update_running_stats(self.obs_stats, obs_batch)
        return normed

    def popart_rescale_value_head(self, params: Any, targets: jax.Array) -> tuple[Any, jax.Array]:
        """Update PopArt statistics and rescale the value head kernel/bias in-place to preserve outputs."""
        if self.popart_state is None:
            self.popart_state = init_popart((len(level0env.REWARD_TERMS),))
        inner = params["params"]
        # The value head is the last Dense layer created by `Level0Net` (highest Dense_k index).
        dense_names = [n for n in inner if str(n).startswith("Dense_")]
        v_name = max(dense_names, key=lambda n: int(str(n).split("_")[1]))
        v_layer = inner[v_name]
        new_pa, new_k, new_b = popart_update(
            self.popart_state,
            v_layer["kernel"],
            v_layer["bias"],
            targets,
            beta=self.config.popart_beta,
        )
        self.popart_state = new_pa
        new_params = {**params, "params": {**inner, v_name: {**v_layer, "kernel": new_k, "bias": new_b}}}
        return new_params, popart_normalize(targets, new_pa)

    def _collect_whole(
        self, params: Any, env_state: Any, obs: Observation, key: Any, steps: int | None
    ) -> tuple[Any, ...]:
        dist = self.config.action_dist

        def body(carry: Any, k: Any) -> tuple[Any, Any]:
            state, observation = carry
            x = value_input(features(observation, self.config.senses), self.config, state, observation)
            mean, logits, log_std, value = self._apply(params, x)
            k_move, k_bits = jax.random.split(k)
            move = _sample_continuous(k_move, mean, log_std, dist)
            bits = jax.random.bernoulli(k_bits, jax.nn.sigmoid(logits)).astype(jnp.float32)
            action = jnp.concatenate([move, bits], axis=-1)
            result = level0env.step(state, to_intent(observation, action))
            lp = _log_prob(mean, logits, log_std, action, dist)
            out = (x, action, lp, value, result.reward, _aim_stats(result.info))
            return (result.state, result.observation), out

        keys = jax.random.split(key, self.env.steps if steps is None else steps)
        _, trajectory = jax.lax.scan(body, (env_state, obs), keys)
        return tuple(trajectory)

    def _collect_parts(
        self, params: Any, env_state: Any, obs: Observation, key: Any, parts: tuple[tuple[int, int], ...]
    ) -> tuple[Any, ...]:
        """`_collect` of each run of `parts` ((episodes, steps), in the batch's order) for its own steps, each
        trajectory padded with zeros to the longest run's steps and joined along the episode axis. Every part
        plays with `key`, so the parts draw from the same streams as a rollout of each on its own."""
        longest = max(n for _, n in parts)
        pieces = []
        start = 0
        for size, n in parts:
            end = start + size
            state = level0env.episode_leaves(lambda a, lo=start, hi=end: a[lo:hi], env_state)
            seen = jax.tree.map(lambda a, lo=start, hi=end: a[lo:hi], obs)
            trajectory = self._collect(params, state, seen, key, n)
            pieces.append(tuple(jnp.pad(a, [(0, longest - n)] + [(0, 0)] * (a.ndim - 1)) for a in trajectory))
            start = end
        return tuple(jnp.concatenate(leaves, axis=1) for leaves in zip(*pieces, strict=True))

    def _ppo(
        self,
        params: Any,
        opt_state: Any,
        env_state: Any,
        obs: Observation,
        key: Any,
        *,
        iteration: Any = 0,
        steps: int | None = None,
        parts: tuple[tuple[int, int], ...] | None = None,
        own_episodes: int | None = None,
        sources: tuple[int, ...] | None = None,
        skill: Any = None,
        critic_only: bool = False,
    ) -> tuple[Any, Any, Any]:
        """One PPO iteration (with `critic_only`, the critic alone: `_update`); `iteration` counts the stage's PPO
        iterations from 0 and sets the learning rate.

        `steps` is set for a batch that mixes episodes of different lengths: the rollout runs that many steps, and
        each episode counts only its own `env_state.steps` first ones (nothing after its end is rewarded,
        bootstrapped or trained on). `parts` ((episodes, steps) runs, as `rehearsal.rollout_parts` gives) rolls
        out each run for its own steps only (`_collect_parts`). `own_episodes` is how many of the batch's first
        episodes are the stage's own (the rest are rehearsed from earlier stages); the logged `own_return` is
        their mean return. `sources` is the episodes of each source in the batch's order (the stage's own, then each
        rehearsed stage); the advantages are standardised within each source, so a source whose rewards are small
        is not drowned out by one whose rewards are large. With `skill` (the aim stage's running estimate,
        below 0 when unmeasured; a diagnostic that no reward reads) the logged values carry the moved estimate
        (`aim_skill`)."""
        if steps is None and self.env.goal_ranges:
            # Episodes of different lengths (each its route's time limit): the rollout runs the longest, and each
            # episode counts only its own steps.
            steps = self.env.steps
        collected = self._collect(params, env_state, obs, key, steps, parts=parts)
        params, opt_state, logged = self._update(
            params,
            opt_state,
            lengths=env_state.steps,
            rollout=collected,
            iteration=iteration,
            steps=steps,
            shuffle_key=jax.random.fold_in(key, SHUFFLE_STREAM) if self.config.ppo_minibatches > 1 else None,
            own_episodes=own_episodes,
            sources=sources,
            critic_only=critic_only,
        )
        if skill is not None:
            logged = {
                **logged,
                "aim_skill": next_skill(skill, logged["aim_paid"], logged["aim_missed"], AIM_SKILL_SMOOTHING),
            }
        return params, opt_state, logged

    def _advantages(self, rewards: Any, discounts: Any, values: Any) -> Any:
        """The advantage of each step (steps x episodes) that PPO updates on, from scaled rewards and values."""
        bootstrap = jnp.concatenate([values, jnp.zeros_like(values[:1])])
        gae = jax.vmap(rlax.truncated_generalized_advantage_estimation, in_axes=(1, 1, None, 1), out_axes=1)
        return gae(rewards, discounts, self.config.gae_lambda, bootstrap)

    def _update(
        self,
        params: Any,
        opt_state: Any,
        *,
        lengths: Any,
        rollout: tuple[Any, ...],
        iteration: Any,
        steps: int | None,
        shuffle_key: Any = None,
        own_episodes: int | None = None,
        sources: tuple[int, ...] | None = None,
        critic_only: bool = False,
    ) -> tuple[Any, Any, Any]:
        """The PPO epochs on a collected `rollout` (features, actions, log-probs, values and rewards, each with
        the step axis first and the episode axis second); `lengths` is each episode's step count. With
        `critic_only` the advantages are zero, so the policy loss has no gradient, and the actor's parameters (and
        the ring encoder the two share) are put back to the ones the call got: only the critic learns."""
        c = self.config
        start_params = params
        x, actions, old_logp, values, rewards, *extra = rollout
        old_values = values.reshape(-1)
        valid, rewards, discounts = _episode_ends(lengths, rewards, c.gamma, steps)
        stats = jnp.sum(extra[0] * valid[..., None], axis=(0, 1)) if extra else jnp.zeros(2)
        values = values / c.return_scale
        advantages = self._advantages(rewards, discounts, values)
        targets = advantages + values
        weight = valid.reshape(-1).astype(jnp.float32)
        if sources is not None and len(sources) > 1:
            flat_adv = _standardise_by_source(advantages, valid.astype(jnp.float32), sources, steps is not None)
        else:
            flat_adv = _standardise(advantages.reshape(-1), None if steps is None else weight)
        flat_adv = jnp.where(critic_only, 0.0, flat_adv)
        x, actions = x.reshape(-1, x.shape[-1]), actions.reshape(-1, actions.shape[-1])
        old_logp, targets = old_logp.reshape(-1), targets.reshape(-1) * c.return_scale
        data = (x, actions, old_logp, targets, flat_adv, old_values, weight)
        episodes = rewards.shape[1]
        learning_rate = self.ppo_schedule(iteration)
        if c.ppo_minibatches > 1:
            if episodes % c.ppo_minibatches:
                raise TrainerError(f"ppo_minibatches {c.ppo_minibatches} does not divide the {episodes} episodes")
            epoch = self._minibatch_epoch(data, steps, episodes, learning_rate, shuffle_key)
            start = (params, opt_state, jnp.asarray(False))
            (params, opt_state, _), terms = jax.lax.scan(epoch, start, jax.random.split(shuffle_key, c.ppo_epochs))
        else:
            grad_terms = self._grad_terms(data, steps, episodes)
            epoch = self._epoch(grad_terms, learning_rate)
            start = (params, opt_state, jnp.asarray(False))
            (params, opt_state, _), terms = jax.lax.scan(epoch, start, None, length=c.ppo_epochs)
        critic_alone = _critic_part(start_params, params, self.net.depth)
        params = jax.tree.map(lambda alone, new: jnp.where(critic_only, alone, new), critic_alone, params)
        logged = {name: value[-1] for name, value in terms.items() if name != "updated"}
        logged |= {
            "epochs": jnp.sum(terms["updated"]),
            "return": jnp.mean(jnp.sum(rewards, axis=0)),
            # The stage's own episodes only: the exam's reward, without the rehearsed episodes' other rewards.
            "own_return": jnp.mean(jnp.sum(rewards[:, :own_episodes], axis=0)),
            "learning_rate": jnp.asarray(learning_rate),
            **_unseen_explained(rewards, discounts, values, valid, sources),
            # The reward the hit term paid and the rounds missed in sight, summed over the counted steps.
            "aim_paid": stats[0],
            "aim_missed": stats[1],
            # The episodes' own lengths, not the rollout's padded length.
            "episode_length": jnp.asarray(float(self.env.steps))
            if steps is None
            else jnp.mean(lengths.astype(jnp.float32)),
            "samples": jnp.sum(valid).astype(jnp.int32),
        }
        return params, opt_state, logged

    def _epoch(self, grad_terms: Callable[[Any], tuple[Any, Any]], learning_rate: Any) -> Callable[..., Any]:
        """The scan body of one full-batch epoch: one optimiser step from the gradient `grad_terms` gives."""

        def epoch(carry: Any, _: Any) -> tuple[Any, Any]:
            p, s, stopped = carry
            terms, grads = grad_terms(p)
            return self._step(p, s, stopped, terms, grads=grads, learning_rate=learning_rate)

        return epoch

    def _step(self, p: Any, s: Any, stopped: Any, terms: Any, *, grads: Any, learning_rate: Any) -> tuple[Any, Any]:
        """One optimiser step; past `target_kl` the step and the later ones are skipped."""
        c = self.config
        grads_fp32 = cast_fp32(grads)
        updates, new_s = self.ppo_optimizer.update(grads_fp32, s, p)
        new_p = optax.apply_updates(p, jax.tree.map(lambda u: u * learning_rate, updates))
        if c.target_kl is not None:
            # The KL of the parameters this step starts from: past the target, this and later steps are skipped.
            stopped = stopped | (terms["kl"] > c.target_kl)
            new_p = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_p, p)
            new_s = jax.tree.map(lambda new, old: jnp.where(stopped, old, new), new_s, s)
        logged = {**terms, "grad_norm": optax.global_norm(grads_fp32), "updated": 1.0 - stopped.astype(jnp.float32)}
        return (new_p, new_s, stopped), logged

    def _minibatch_epoch(
        self, data: tuple[Any, ...], steps: int | None, episodes: int, learning_rate: Any, key: Any
    ) -> Callable[..., Any]:
        """The scan body of one epoch of minibatches: the episodes are shuffled with the epoch's key and split
        into `ppo_minibatches` equal groups, and each group (whole episodes, with their advantages and targets)
        takes one optimiser step. The logged terms are the minibatches' mean."""
        c = self.config
        count = c.ppo_minibatches
        size = episodes // count
        steps_per_episode = data[0].shape[0] // episodes

        def take(a: Any, index: Any) -> Any:
            return a.reshape(steps_per_episode, episodes, *a.shape[1:])[:, index].reshape(-1, *a.shape[1:])

        def epoch(carry: Any, epoch_key: Any) -> tuple[Any, Any]:
            groups = jax.random.permutation(epoch_key, episodes).reshape(count, size)

            def minibatch(inner: Any, index: Any) -> tuple[Any, Any]:
                p, s, stopped = inner
                part = tuple(take(a, index) for a in data)
                terms, grads = self._grad_terms(part, steps, size)(p)
                return self._step(p, s, stopped, terms, grads=grads, learning_rate=learning_rate)

            carry, logged = jax.lax.scan(minibatch, carry, groups)
            mean = {name: jnp.mean(value, axis=0) for name, value in logged.items() if name != "updated"}
            return carry, {**mean, "updated": jnp.mean(logged["updated"])}

        return epoch

    def _grad_terms(self, data: tuple[Any, ...], steps: int | None, episodes: int) -> Callable[[Any], tuple[Any, Any]]:
        """The loss terms and gradient of `data` (`episodes` whole episodes), at once or by slices of
        `ppo_chunk_episodes` episodes."""
        c = self.config
        if 0 < c.ppo_chunk_episodes < episodes:
            return self._chunked_grad(data[:6], data[6], steps, -(-episodes // c.ppo_chunk_episodes))
        return _full_batch_grad(self._loss(data, steps))

    def _loss(self, data: tuple[Any, ...], steps: int | None) -> Callable[[Any], tuple[Any, Any]]:
        """The PPO loss over `data` as a function of the parameters, giving the loss and its terms."""
        c = self.config
        x, actions, old_logp, targets, flat_adv, old_values, weight = data
        mean_of = jnp.mean if steps is None else _weighted_mean(weight)

        def loss_fn(p: Any) -> tuple[Any, Any]:
            mean, logits, log_std, value = self._apply(p, x)
            log_ratio = _log_prob(mean, logits, log_std, actions, c.action_dist) - old_logp
            ratio = jnp.exp(log_ratio)
            policy = _policy_loss(ratio, flat_adv, c.clip_epsilon, None if steps is None else weight)
            if c.use_symlog_value and self.net.value_bins > 0:
                terms = len(level0env.REWARD_TERMS)
                rw = x[..., -terms:]
                raw_logits = self._raw_value_logits(p, x)
                # Weighted expected target logits across reward terms for exact differentiable CE loss.
                rw_sq = jnp.maximum(jnp.sum(rw * rw, axis=-1, keepdims=True), 1e-8)
                per_term_target = targets[..., None] * (rw / rw_sq)
                target_probs = twohot_encode(
                    per_term_target / VALUE_GAIN, num_bins=self.net.value_bins, use_symlog=True
                )
                ce = -jnp.sum(target_probs * jax.nn.log_softmax(raw_logits, axis=-1), axis=-1)
                value_loss = mean_of(jnp.mean(ce, axis=-1))
            else:
                value_loss = mean_of((value - targets) ** 2)
                if c.value_clip is not None:
                    clipped = old_values + jnp.clip(value - old_values, -c.value_clip, c.value_clip)
                    value_loss = mean_of(jnp.maximum((value - targets) ** 2, (clipped - targets) ** 2))
            entropy = _entropy(logits, log_std, None if steps is None else weight, mean=mean, action_dist=c.action_dist)
            if steps is None:
                explained = 1.0 - jnp.var(targets - value) / (jnp.var(targets) + 1e-8)
            else:
                explained = 1.0 - _weighted_variance(targets - value, weight) / (
                    _weighted_variance(targets, weight) + 1e-8
                )
            total = policy + c.value_coef * value_loss - c.entropy_coef * entropy
            terms = {
                "policy_loss": policy,
                "value_loss": value_loss,
                "entropy": entropy,
                "kl": mean_of(ratio - 1.0 - log_ratio),
                "clip_fraction": mean_of(jnp.abs(ratio - 1.0) > c.clip_epsilon),
                "explained_variance": explained,
            }
            return total, terms

        return loss_fn

    def _chunked_grad(
        self,
        batch: tuple[Any, ...],
        weight: Any,
        steps: int | None,
        chunks: int,
    ) -> Callable[[Any], tuple[Any, Any]]:
        """A function of the parameters giving the loss terms and gradient of the whole batch, summed over
        `chunks` slices that go through the network one after the other (the slice's activations are freed
        before the next). Every term is a sum over samples divided by the whole batch's count, so the slices add up
        to the full-batch loss; the batch is padded with samples that count for nothing."""
        c = self.config
        x, actions, old_logp, targets, advantage, old_values = batch
        n = x.shape[0]
        size = -(-n // chunks)
        pad = size * chunks - n

        def split(a: Any) -> Any:
            a = jnp.concatenate([a, jnp.zeros((pad, *a.shape[1:]), a.dtype)]) if pad else a
            return a.reshape(chunks, size, *a.shape[1:])

        counted = split(jnp.ones(n, jnp.float32) if steps is None else weight)
        total = jnp.sum(counted)
        pieces = (split(x), split(actions), split(old_logp), split(targets), split(advantage), split(old_values))
        target_variance = jnp.var(targets) if steps is None else _weighted_variance(targets, weight)

        def grad_terms(params: Any) -> tuple[Any, Any]:
            def slice_loss(p: Any, piece: Any, w: Any) -> tuple[Any, Any]:
                xs, acts, old, tgt, adv, old_v = piece
                mean, logits, log_std, value = self._apply(p, xs)
                log_ratio = _log_prob(mean, logits, log_std, acts, c.action_dist) - old
                ratio = jnp.exp(log_ratio)
                clipped_ratio = jnp.clip(ratio, 1.0 - c.clip_epsilon, 1.0 + c.clip_epsilon)
                policy = -jnp.sum(w * jnp.minimum(ratio * adv, clipped_ratio * adv)) / total
                error = (value - tgt) ** 2
                if c.value_clip is not None:
                    clipped = old_v + jnp.clip(value - old_v, -c.value_clip, c.value_clip)
                    error = jnp.maximum(error, (clipped - tgt) ** 2)
                value_loss = jnp.sum(w * error) / total
                p_bit = jax.nn.sigmoid(logits)
                bernoulli = -(p_bit * jax.nn.log_sigmoid(logits) + (1 - p_bit) * jax.nn.log_sigmoid(-logits))
                entropy = jnp.sum(log_std + 0.5 * LOG_2PI_E) / chunks + jnp.sum(w * jnp.sum(bernoulli, axis=-1)) / total
                loss = policy + c.value_coef * value_loss - c.entropy_coef * entropy
                difference = (tgt - value) * w
                terms = {
                    "policy_loss": policy,
                    "value_loss": value_loss,
                    "entropy": entropy,
                    "kl": jnp.sum(w * (ratio - 1.0 - log_ratio)) / total,
                    "clip_fraction": jnp.sum(w * (jnp.abs(ratio - 1.0) > c.clip_epsilon)) / total,
                    "difference_sum": jnp.sum(difference),
                    "difference_squares": jnp.sum(difference**2),
                }
                return loss, terms

            def one(carry: Any, index: Any) -> tuple[Any, Any]:
                grads, terms = carry
                piece = jax.tree.map(lambda a: a[index], pieces)
                (_, new_terms), g = jax.value_and_grad(slice_loss, has_aux=True)(params, piece, counted[index])
                return (jax.tree.map(jnp.add, grads, g), jax.tree.map(jnp.add, terms, new_terms)), None

            zero_terms = {
                name: jnp.zeros(())
                for name in (
                    "policy_loss",
                    "value_loss",
                    "entropy",
                    "kl",
                    "clip_fraction",
                    "difference_sum",
                    "difference_squares",
                )
            }
            start = (jax.tree.map(jnp.zeros_like, params), zero_terms)
            (grads, terms), _ = jax.lax.scan(one, start, jnp.arange(chunks))
            mean_difference = terms.pop("difference_sum") / total
            variance = terms.pop("difference_squares") / total - mean_difference**2
            terms["explained_variance"] = 1.0 - variance / (target_variance + 1e-8)
            return terms, grads

        return grad_terms

    def _ppo_loop(  # noqa: PLR0917 - positional, so `jax.jit` can mark them static or traced
        self, params: Any, opt_state: Any, base: Any, first: Any, count: Any, tables: level0env.MapTables, skill: Any
    ) -> tuple[Any, ...]:
        """`count` PPO iterations from step `first`, in one device call: reset, rollout, advantages, updates.

        `count` is an argument, not a constant, so one compiled function serves every count. `tables` are the
        env's map tables (`level0env.map_tables`): an argument, so the program holds no copy of them.
        """

        def iteration(p: Any, s: Any, step: Any, skill_: Any) -> tuple[Any, Any, Any]:
            k_reset, k_play = jax.random.split(jax.random.fold_in(base, step))
            env_state, obs = level0env.reset(k_reset, self.env, tables)
            return self._ppo(p, s, env_state, obs, k_play, iteration=step, skill=skill_)

        def one(i: Any, carry: tuple[Any, Any, Any]) -> tuple[Any, Any, Any]:
            p, s, before = carry
            params_, opt_, logged_ = iteration(p, s, first + i, before["aim_skill"])
            # `samples` adds up over the call's iterations; every other number is the last iteration's.
            return params_, opt_, {**logged_, "samples": logged_["samples"] + before["samples"]}

        done: tuple[Any, ...] = jax.lax.fori_loop(1, count, one, iteration(params, opt_state, first, skill))
        return done

    def _map_tables(self) -> level0env.MapTables:
        """The training env's map tables, looked up once: `level0env.map_tables` hashes every map's arrays to find
        them again, which is host work the device would wait for before each call."""
        if self._tables is None:
            self._tables = level0env.map_tables(self.env)
        return self._tables

    def train_steps(self, state: _State, base: Any, count: int) -> tuple[_State, dict[str, Any], int]:
        """`count` steps from `state`, in one device call.

        Returns the new state, the logged numbers of the last step (still on the device) and the episodes
        played. Every result is the same as `count` single steps.
        """
        logged: dict[str, Any] = {}
        played = 0
        self.samples_played = 0
        aim_skill = state.aim_skill
        while count > 0:
            n = count
            first, many = jax.device_put(np.int32(state.step)), jax.device_put(np.int32(n))
            skill = jnp.float32(-1.0) if aim_skill is None else aim_skill
            p_in = _clone_distinct_buffers(state.params) if self.config.donate_buffers else state.params
            s_in = _clone_distinct_buffers(state.opt_state) if self.config.donate_buffers else state.opt_state
            params, opt_state, logged = self._ppo_steps(p_in, s_in, base, first, many, self._map_tables(), skill)
            aim_skill = logged["aim_skill"]
            if not self._ppo_compiled:
                self._ppo_compiled = True
                trim_heap()  # the compile above has just finished: its garbage is the largest free block
            played += n * self.env.batch
            self.samples_played = add_counts(self.samples_played, logged["samples"])  # stays on the device
            state = _State(params, opt_state, state.step + n, aim_skill)
            count -= n
        return state, logged, played

    # The run folder.

    def _initial(self) -> _State:
        params = initial_params(self.net, self.config)
        return _State(params, self.ppo_optimizer.init(params), 0)

    def _checkpoint_path(self, step: int) -> Path:
        return self.run_dir / CHECKPOINT_DIR / f"step-{step:08d}.msgpack"

    def checkpoints(self) -> list[Path]:
        return sorted((self.run_dir / CHECKPOINT_DIR).glob("step-*.msgpack"))

    @staticmethod
    def state_bytes(state: _State) -> bytes:
        return serialization.to_bytes({"params": state.params, "opt_state": state.opt_state, "step": state.step})

    def state_from_bytes(self, data: bytes) -> _State:
        """The state of a checkpoint's bytes. Raises `TrainerError` when they are not a usable checkpoint."""
        try:
            int(serialization.msgpack_restore(data)["step"])
            template = self._initial()
        except (ValueError, KeyError, TypeError) as error:
            raise TrainerError(f"not a usable checkpoint: {error}") from error
        target = {"params": template.params, "opt_state": template.opt_state, "step": 0}
        loaded = restore_checked(target, data)
        return _State(loaded["params"], loaded["opt_state"], int(loaded["step"]))

    def params_from_bytes(self, data: bytes) -> Any:
        """The network parameters of a stage checkpoint (`{"params": ...}`), the warm start of a later stage.
        Raises `TrainerError` when the checkpoint is of another network layout. A network with one value output
        is read as one with a value per reward term (`with_term_values`)."""
        template = {"params": self._initial().params}
        try:
            stored = serialization.msgpack_restore(data)
        except (ValueError, KeyError, TypeError) as error:
            raise TrainerError(f"not a usable checkpoint: {error}") from error
        if isinstance(stored, dict) and isinstance(stored.get("params"), dict):
            widened = with_term_values(stored["params"], self.config.reward_goal)
            stored["params"] = _fit_critic_context(template["params"], widened)
            data = bytes(serialization.msgpack_serialize(stored))
        loaded: Any = restore_checked(template, data)["params"]
        return loaded

    def _save(self, state: _State) -> None:
        path = self._checkpoint_path(state.step)
        path.parent.mkdir(exist_ok=True)
        write_bytes_atomic(path, self.state_bytes(state))
        fingerprint.write_sidecar(path, fingerprint.level0_fingerprint(self.config, state.params))

    def _load(self, path: Path) -> _State:
        refusal = fingerprint.order_interface_refusal(path, self.config)
        if refusal is not None:
            raise TrainerError(refusal)
        try:
            template = self._initial()
            target = {"params": template.params, "opt_state": template.opt_state, "step": 0}
            loaded = restore_checked(target, path.read_bytes())
        except (OSError, ValueError, KeyError) as error:
            raise TrainerError(f"{path}: not a usable checkpoint: {error}") from error
        except TrainerError as error:
            raise TrainerError(f"{path}: {error}") from error
        return _State(loaded["params"], loaded["opt_state"], int(loaded["step"]))

    def _trim(self, step: int) -> list[dict[str, Any]]:
        """Drop the metrics and exams after `step` (left by a stopped run); return the kept exams."""
        metrics = self.run_dir / METRICS_NAME
        if metrics.exists():
            kept = [
                line for line in metrics.read_text(encoding="utf-8").splitlines() if json.loads(line)["step"] <= step
            ]
            write_bytes_atomic(metrics, "".join(f"{line}\n" for line in kept).encode())
        timing = self.run_dir / TIMING_NAME
        if timing.exists():
            lines = [x for x in timing.read_text(encoding="utf-8").splitlines() if json.loads(x)["step"] <= step]
            write_bytes_atomic(timing, "".join(f"{x}\n" for x in lines).encode())
        exams = self.run_dir / EXAMS_NAME
        if not exams.exists():
            return []
        document = json.loads(exams.read_text(encoding="utf-8"))
        return [e for e in document["exams"] if e["step"] <= step]

    def _write_exams(self, exams: list[dict[str, Any]]) -> None:
        document = {"schema": EXAMS_SCHEMA, "version": EXAMS_VERSION + HUMAN_LIMITS_VERSION_OFFSET, "exams": exams}
        write_bytes_atomic(self.run_dir / EXAMS_NAME, dumps(document))

    def _play(self, policy: level0env.Policy, holdout: bool) -> level0env.Rollout:
        c = self.config
        env = self._split_env(holdout=holdout)
        return level0env.rollout(jax.random.key(c.exam_seed), env, policy)

    def _split_env(self, *, holdout: bool) -> Level0Config:
        """The configuration `_play` rolls out on one split."""
        env = replace(self._env(self.config.exam_episodes), holdout=holdout)
        return exam_config(env, "mixed", self.config.exam_episodes) if holdout else env

    def _first_exam_marks(self, policy: level0env.Policy, step: int) -> Callable[[str], None]:
        """Walk the one-time work of the exam's first rollout, which plays the training split (the training maps,
        their tables, one reset, one step), timing each part and the memory after it in `timing.jsonl`, and return
        the marker for the caller to note the end of that rollout. The reset records the digest of the program it
        compiled (`first_exam_program`). The programs and tables it builds are the ones the rollout then reuses."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        sink = setuptiming.written_to(self.run_dir / TIMING_NAME, phase="first_exam", step=step)
        with sink:
            marks = setuptiming.Marks("first_exam")
            c = self.config
            env = self._split_env(holdout=False)
            env.maps()
            marks("maps")
            level0tables.map_tables(env)
            marks("tables")
            state, obs = level0env.reset(jax.random.key(c.exam_seed), env)
            np.asarray(state.time)
            marks("reset", program=first_exam_program(env))
            np.asarray(level0env.step(state, policy(obs, jax.random.key(0))).reward)
            marks("step")

        def after_rollout(name: str) -> None:
            with setuptiming.written_to(self.run_dir / TIMING_NAME, phase="first_exam", step=step):
                marks(name)

        return after_rollout

    def _score(self, played: level0env.Rollout) -> dict[str, float]:
        result = level0env.scores(played, self.env.dt)
        result["return"] = float(np.mean(episode_returns(played)))
        if self.config.stage == "movement":
            result.update(level0env.reward_breakdown(played, self._reward_weights()))
        return {name: round(value, 4) for name, value in sorted(result.items())}

    def _exam(self, state: _State, exams: list[dict[str, Any]]) -> tuple[dict[str, Any], level0env.Rollout]:
        """Score the greedy policy and the scripted controller on the training and the hold-out maps."""

        def policy(obs: Observation, _key: Any) -> IntentArrays:
            return self._intent(state.params, obs)

        entry: dict[str, Any] = {"step": state.step, "phase": "ppo"}
        replay = None
        marks = None
        if not self._first_exam_done:
            self._first_exam_done = True
            marks = self._first_exam_marks(policy, state.step)
        for split in ("training", "holdout"):
            played = self._play(policy, split == "holdout")
            if marks is not None:
                jax.tree.map(lambda a: a.block_until_ready(), played)
                marks("rollout")
                marks = None
            replay = played if split == "training" else replay
            entry[split] = {
                "policy": self._score(played),
                "scripted": self._scripted.get(
                    split, self._scripted_scores, split == "holdout", context=(self.config, self.env, self.exam_urgency)
                ),
            }
            if self.config.stage == "movement":
                env = replace(self._env(self.config.exam_episodes), holdout=split == "holdout")
                sat = movementexam.sit_episodes(policy, env, self.config.exam_seed, holdout=split == "holdout")
                entry[split]["policy"].update(movementexam.scores(sat))
                # Both bots play the same episodes, so the pass rule can compare them one by one.
                entry[split]["se"] = movementexam.paired_errors(sat, entry[split]["scripted"].pop(EPISODES_KEY))
        if self.config.stage == "movement":
            # Information only: no pass rule reads it.
            entry["overfit"] = overfit_gaps(entry["training"]["policy"], entry["holdout"]["policy"])
        warm = next((e for e in exams if e["step"] == 0), None)
        # Information only: no pass rule reads it (the stage's return rule compares with the scripted controller).
        entry["improved_over_warm_start"] = (
            None
            if warm is None or state.step <= 0
            else entry["training"]["policy"]["return"] > warm["training"]["policy"]["return"]
        )
        assert replay is not None
        return entry, replay

    @property
    def _teacher(self) -> Policy:
        """The scripted controller of the stage. With orders it is a reference that reads only what the learner reads
        (`level0reference`). Without them, a target that only blocks the bot (the movement stage with
        `bot_collision`) is never looked at or fired at."""
        if self.config.orders:
            return level0reference.walks if self.config.stage == "movement" else level0reference.walks_and_shoots
        obstacle = self.config.stage == "movement" and self.config.bot_collision
        return level0env.walking_policy if obstacle else level0env.scripted_policy

    def _scripted_scores(self, holdout: bool) -> dict[str, Any]:
        """The scripted controller's exam scores; they do not depend on the policy, so an exam computes them once. In
        the movement stage the episodes behind them are under `EPISODES_KEY`."""
        scores: dict[str, Any] = self._score(self._play(self._teacher, holdout))
        if self.config.stage == "movement":
            env = replace(self._env(self.config.exam_episodes), holdout=holdout)
            sat = movementexam.sit_episodes(self._teacher, env, self.config.exam_seed, holdout=holdout)
            scores |= {**movementexam.scores(sat), EPISODES_KEY: sat}
        return scores

    def _stage_name(self) -> str:
        """The curriculum sub-stage this run trains, by the name `stages.json` gives it."""
        if self.stage_name is not None:
            return self.stage_name
        return LEVEL0_MOVEMENT.name if self.config.stage == "movement" else LEVEL0_AIM.name

    def _ground_extras(self, region: Any) -> dict[str, Any]:
        """What the player draws besides the areas: the wall slices of a region's collision mesh and the drops."""
        if not isinstance(region, Region):
            return {}
        source = self.sources.get(region.map_name) if self.sources else None
        drops = sorted(
            [a, b]
            for (a, b), kind in region.edge_kinds.items()
            if kind == "drop" and float(region.centers[a][2]) > float(region.centers[b][2])
        )
        walls = wall_slices(source.mesh, region) if source is not None and source.mesh is not None else []
        outside = outside_areas(source.sim.areas, region) if source is not None else []
        outline = np.round(region.bounds, 1).tolist() if region.bounds is not None else []
        return {"drops": drops, "walls": walls, "outside": outside, "outline": outline}

    @staticmethod
    def _source_of(region: Any) -> dict[str, Any]:
        """Which stock map a region came from and where: its map name, anchor area id and area ids."""
        if not isinstance(region, Region):
            return {}
        return {
            "map_name": region.map_name,
            "anchor": int(region.anchor),
            "area_ids": sorted(map(int, region.area_ids)),
        }

    def _put(self, path: Path, document: dict[str, Any]) -> None:
        """Write `document` to `path`: at once, or on the writer thread (the document is not touched again)."""
        if not self.background_writes or threading.current_thread().name.startswith(WRITER_THREAD):
            path.write_bytes(dumps(document))
            return
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix=WRITER_THREAD)
        self._prune_pending()
        self._pending.append(self._writer.submit(_write_document, path, document))

    def _prune_pending(self) -> None:
        """Drop the futures of finished writes that succeeded, so a long run does not hold them to the flush. A
        failed write stays, so the flush still raises its error."""
        self._pending = [f for f in self._pending if not f.done() or f.cancelled() or f.exception() is not None]

    def write_records(self, run_dir: Path, step: int, play: Callable[[], level0env.Rollout]) -> None:
        """The replay and light records of the rollout `play` makes, named by `step`. In a training run the rollout
        (a loop of device calls) and the files run on the writer thread, so the training thread goes on at once;
        `play` must read only values that stay as they are (the parameters of the checkpoint)."""
        self.run_dir = run_dir
        (run_dir / REPLAY_DIR).mkdir(exist_ok=True)
        at = _State(None, None, step)

        def job() -> None:
            played = play()
            self._write_replay(at, played)
            self._write_light(at, played)

        self._run_or_queue(job)

    def _run_or_queue(self, job: Callable[[], None]) -> None:
        """Run `job` at once, or in a training run on the writer thread. At most `MAX_PENDING_WRITES` jobs are
        queued: with that many waiting, this call waits for the oldest, so a writer slower than the checkpoint
        interval holds a bounded amount of memory."""
        if not self.background_writes:
            job()
            return
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix=WRITER_THREAD)
        self._prune_pending()
        waiting = [f for f in self._pending if not f.done()]
        if len(waiting) >= MAX_PENDING_WRITES:
            waiting[0].result()  # raises the writer's error here
        self._pending.append(self._writer.submit(job))

    def write_played(self, run_dir: Path, step: int, played: level0env.Rollout) -> None:
        """The replay and light records of a rollout already played, named by `step`. In a training run the numpy
        building, the JSON encoding and the files all run on the writer thread, so the training thread goes on at
        once; `played` is never changed after this call."""
        self.run_dir = run_dir
        (run_dir / REPLAY_DIR).mkdir(exist_ok=True)
        at = _State(None, None, step)

        def job() -> None:
            self._write_replay(at, played)
            self._write_light(at, played)

        self._run_or_queue(job)

    def flush_writes(self) -> None:
        """Wait for the queued replay files and stop the writer thread; the first write error is raised here."""
        pending, self._pending = self._pending, []
        writer, self._writer = self._writer, None
        try:
            for future in pending:
                future.result()
        finally:
            # An idle writer thread would stay alive to the end of the process; the next write starts a new one.
            if writer is not None:
                writer.shutdown(wait=True)

    def _write_replay(self, state: _State, played: level0env.Rollout) -> None:
        folder = self.run_dir / REPLAY_DIR
        folder.mkdir(exist_ok=True)
        obs = played.observations

        def track(points: Any) -> np.ndarray[Any, Any]:
            return np.asarray(points, np.float64).transpose(1, 0, 2)  # episodes x steps x 3, Hammer units

        bot, target = track(obs.position), track(obs.target_position)
        # The ground of the rounds: the map each played episode recorded, whatever reset made it.
        env = replace(self._env(self.config.exam_episodes), holdout=False)
        episode_map = np.asarray(played.info.map_id)[0]
        document = {
            "schema": REPLAY_SCHEMA,
            "version": REPLAY_VERSION,
            "step": state.step,
            "stage": self._stage_name(),
            # Set only when the movement stage's target is an obstacle, so the player draws it.
            **({"target_obstacle": True} if self.config.stage == "movement" and self.config.bot_collision else {}),
            "area_maps": [
                {
                    "areas": np.round(np.asarray(m.centers, np.float64), 1).tolist(),
                    "links": sorted({(min(a, b), max(a, b)) for a, near in enumerate(m.neighbors) for b in near}),
                    **self._ground_extras(m),
                    **self._source_of(m),
                }
                for m in env.maps()
            ],
            "episode_map": episode_map.astype(int).tolist(),
            # The keys that `mapgen sim exam-replays` draws: the bot's track and one target point per
            # episode (where the moving target ends), in its trajectory units of 1,000 Hammer units.
            "time_step": self.env.dt,
            "positions": np.round(bot[:, :, :2] / REPLAY_UNITS, 5).tolist(),
            "targets": np.round(target[:, -1, :2] / REPLAY_UNITS, 5).tolist(),
            # The whole episode in Hammer units.
            "bot": np.round(bot, 2).tolist(),
            "route_points": np.round(track(obs.route_point), 2).tolist(),
            # The point each episode's bot is to reach and how many ticks of full-speed walking along the route it
            # lies at (the route goes on past it), and whether the bot reached it by the end by the env's own rule.
            # Left out when not known.
            **self._goal_fields(played),
            "target_track": np.round(target, 2).tolist(),
            "hits": np.asarray(played.info.hit).T.astype(int).tolist(),
            # The summed reward of each episode, the number the player header shows.
            "returns": np.round(episode_returns(played, np.float64), 4).tolist(),
        }
        self._put(folder / f"step-{state.step:08d}.json", document)

    @staticmethod
    def _goal_fields(played: level0env.Rollout) -> dict[str, Any]:
        if played.goal is None or played.goal_tick is None:
            return {}
        return {
            "goals": np.round(np.asarray(played.goal, np.float64), 2).tolist(),
            "goal_ticks": np.round(np.asarray(played.goal_tick, np.float64), 3).tolist(),
            "goal_reached": Trainer._reached_by_limit(played).tolist(),
        }

    @staticmethod
    def _reached_by_limit(played: level0env.Rollout) -> np.ndarray:
        """Whether each episode reached its goal by its own last scored step (its step limit, when it has one)."""
        reached: np.ndarray = np.asarray(played.info.reached, dtype=bool)  # steps x episodes
        if played.lengths is None:
            return np.asarray(reached[-1], dtype=bool)
        last = np.clip(np.asarray(played.lengths, np.int64) - 1, 0, reached.shape[0] - 1)
        return np.asarray(reached[last, np.arange(reached.shape[1])], dtype=bool)

    def _write_light(self, state: _State, played: level0env.Rollout) -> None:
        """One light record per exam episode: the seed, the action code of each bot at each tick and the
        positions of both bots about every second. Nothing is instrumented while training or in the exam."""
        folder = self.run_dir / REPLAY_DIR
        obs, actions = played.observations, played.actions
        position = np.asarray(obs.position, np.float64)  # steps x episodes x 3
        target = np.asarray(obs.target_position, np.float64)
        offsets = (np.asarray(actions.move_point, np.float64) - position) / SCALE
        views = np.asarray(actions.view_change, np.float64) / episode_record.VIEW_SCALE
        fire = np.asarray(actions.fire)
        # Where the learner's view points at the start of each tick, and whether it saw the target at its end.
        yaw, pitch = np.asarray(obs.yaw, np.float64), np.asarray(obs.pitch, np.float64)
        seen = np.asarray(played.info.in_sight)
        goal_done = np.asarray(played.info.goal_done)  # steps x episodes
        every = max(round(KEYFRAME_SECONDS / self.env.dt), 1)
        commit = _commit()
        maps = replace(self._env(self.config.exam_episodes), holdout=False).maps()
        episode_map = np.asarray(played.info.map_id)[0]
        for episode in range(position.shape[1]):
            index = int(episode_map[episode])
            source = self._source_of(maps[index]) if 0 <= index < len(maps) else {}
            codes = [
                [episode_record.encode(offsets[t, episode], views[t, episode], bool(fire[t, episode])), 0]
                for t in range(position.shape[0])
            ]
            keyframes = [
                {"tick": t, "positions": np.round([position[t, episode], target[t, episode]], 2).tolist()}
                for t in range(0, position.shape[0], every)
            ]
            document = {
                "schema": LIGHT_SCHEMA,
                "seed": self.config.exam_seed,
                "episode": episode,
                "checkpoint_step": state.step,
                "commit": commit,
                "dt": self.env.dt,
                "bots": 2,
                "actions": codes,
                "keyframes": keyframes,
                # The height of each bot at every tick, so a player never draws a line between keyframes.
                "heights": np.round(np.stack([position[:, episode, 2], target[:, episode, 2]], axis=1), 2).tolist(),
                # The learner's view (yaw, pitch in degrees) at every tick, and 1 where the target is in its sight.
                "views": np.round(np.stack([yaw[:, episode], pitch[:, episode]], axis=1), 2).tolist(),
                "seen": seen[:, episode].astype(int).tolist(),
                "end": _episode_end(goal_done[:, episode]),
                **(
                    {"goal": np.round(np.asarray(played.goal, np.float64)[episode], 2).tolist()}
                    if played.goal is not None
                    else {}
                ),
                **{k: v for k, v in source.items() if k != "area_ids"},
            }
            name = f"step-{state.step:08d}.episode-{episode}{LIGHT_SUFFIX}"
            self._put(folder / name, document)

    def load_params(self, step: int) -> Any:
        """The network parameters of the checkpoint at `step`; `TrainerError` when it is missing or unusable."""
        path = self._checkpoint_path(step)
        if not path.exists():
            raise TrainerError(f"{path} is missing")
        return self._load(path).params

    def policy_outputs(
        self, params: Any, obs: Observation, state: level0env.Level0State | None = None
    ) -> dict[str, Any]:
        """What the policy at `params` makes of a batch of one observation: its value (in return units), the
        probabilities of the four fire and peek choices (best first, as `[code, probability]` with code
        `2 * peek + fire`; the three most likely are kept) and its entropy. A critic with `critic_context` reads the
        goal and the time left, so it needs the episode's `state`; `TrainerError` without it."""
        x = features(obs, self.config.senses)
        if state is None:
            if self.config.critic_context:
                raise TrainerError("this critic reads the goal and the time left: pass the episode's state")
            own = self.env.reward_weights
            weights = jnp.asarray([[own.get(t, 0.0) for t in level0env.REWARD_TERMS]] * x.shape[0], jnp.float32)
            x = jnp.concatenate([x, weights], axis=-1)
        else:
            x = value_input(x, self.config, state, obs)
        _, logits, log_std, value = self._apply(params, x)
        p_fire, p_peek = (float(q) for q in np.asarray(jax.nn.sigmoid(logits))[0][:2])
        choices = [
            [2 * k + f, (p_peek if k else 1 - p_peek) * (p_fire if f else 1 - p_fire)] for k in (0, 1) for f in (0, 1)
        ]
        top = sorted(choices, key=lambda c: (-c[1], c[0]))[:3]
        return {
            "value": float(value[0]) / self.config.return_scale,
            "top_actions": [[int(c[0]), round(c[1], 4)] for c in top],
            "entropy": float(_entropy(logits, log_std)),
        }

    def _checkpoint(self, state: _State, exams: list[dict[str, Any]]) -> None:
        self._save(state)
        entry, played = self._exam(state, exams)
        exams.append(entry)
        self._write_exams(exams)
        self._write_replay(state, played)
        self._write_light(state, played)

    def _log(self, state: _State, logged: dict[str, Any], rate: tuple[float, Any] | None = None) -> None:
        """Append the logged numbers of `state`; `rate` is the wall time and the samples since the last line."""
        c = self.config
        usage = device_usage()  # read while the device still runs the queued steps
        line: dict[str, Any] = {
            "step": state.step,
            "stage": self._stage_name(),
            "phase": "ppo",
        }
        line.update({name: round(float(value), 6) for name, value in logged.items() if name != "samples"})
        line.update(self._ladder_cover())
        if state.step > 0:
            line["episodes"] = state.step * c.rollout_episodes
            line["env_steps"] = state.step * c.rollout_episodes * self.env.steps
        timing: dict[str, Any] = dict(usage)
        if rate is not None and (counted := int(rate[1])) > 0:  # the one host read of the samples
            timing["samples_per_second"] = round(counted / max(rate[0], 1e-9), 1)
        write_log_line(self.run_dir, line, timing)

    def _ladder_cover(self) -> dict[str, int]:
        """With ladder training on regions: the distinct ladders the training regions hold and the ladders the
        training side has, for every logged line (they do not change during a run)."""
        c = self.config
        if self._ladder_cover_counts is None:
            counts: dict[str, int] = {}
            if c.ladder_training and self.sources is not None:
                drawn = [m for m in self.env.maps() if isinstance(m, Region)]
                counts = {
                    "ladders_distinct": ladder_counts(drawn)[0],
                    "ladders_available": training_ladder_total(
                        self.sources,
                        split_maps=self.env.split_region_maps,
                        held_out=self.env.held_out,
                        radius=self.env.region_radius,
                    ),
                }
            self._ladder_cover_counts = counts
        return self._ladder_cover_counts

    def _write_run_info(self) -> None:
        write_run_info(self.run_dir)

    def run(self, stop_after_steps: int | None = None) -> int:
        """Train to `config.steps`, or stop with a checkpoint after `stop_after_steps` steps. Return the step."""
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # First: a new run is told from an old one by its files, and a refused resume changes none of them.
        self._write_run_info()
        existing = self.checkpoints()
        if existing:
            state = self._load(existing[-1])
            exams = self._trim(state.step)
        else:
            state = self._initial()
            (self.run_dir / METRICS_NAME).write_text("", encoding="utf-8")
            exams = []
            self._checkpoint(state, exams)
        base = jax.random.key(self.config.seed + 1)
        done = episodes = 0
        started = time.monotonic()
        steps = self.config.steps
        c = self.config
        last, samples = started, 0
        while state.step < steps:
            if self.stop.is_set() or (stop_after_steps is not None and done >= stop_after_steps):
                break
            # Run up to the next step that is logged or checkpointed, or the stop, in one call.
            ahead = [steps] + [state.step // n * n + n for n in (c.log_every, c.checkpoint_every)]
            if stop_after_steps is not None:
                ahead.append(state.step + stop_after_steps - done)
            count = min(a for a in ahead if a > state.step) - state.step
            state, logged, played = self.train_steps(state, base, count)
            done += count
            episodes += played
            samples = add_counts(samples, self.samples_played)
            if state.step % c.log_every == 0 or state.step == steps:
                self._log(state, logged, (time.monotonic() - last, samples))
                last, samples = time.monotonic(), 0
            if state.step % c.checkpoint_every == 0 or state.step == steps:
                self._checkpoint(state, exams)
        if episodes:
            self.episodes_per_minute = episodes / max(time.monotonic() - started, 1e-9) * 60
            print(f"trainer: {episodes} episodes, {self.episodes_per_minute:.0f} episodes per minute", file=sys.stderr)
        stopped = self.stop.is_set() or (stop_after_steps is not None and done >= stop_after_steps)
        if stopped and not self._checkpoint_path(state.step).exists():
            self._save(state)  # no exam or replay off the schedule, so a resumed run writes the same files
        return state.step


def _limits_mode(turn: bool, aim: bool) -> str:
    return "all" if turn and aim else "turn" if turn else "aim" if aim else "off"


# The parameters of the measured aim model (`mapgen.sim.limits`), recorded with a run so that a resume with another
# model is refused.
AIM_MODEL: Final[dict[str, float]] = {
    "aim_spread": AIM_ERROR_DEG,
    "max_error_deg": AIM_MAX_ERROR_DEG,
    "tail_df": AIM_TAIL_DF,
    "offset_units": AIM_OFFSET_UNITS,
    "vertical_ratio": AIM_VERTICAL_RATIO,
    "vertical_offset_units": AIM_VERTICAL_OFFSET_UNITS,
}


def record_human_limits(run_dir: Path) -> dict[str, Any]:
    """Record the human-limits switch (the turn rate and the aim spread each on or off) and the values it gives
    in `run.json` and return the file's content.

    A new run has no file and records the current switch. A run made before the switch existed counts as off:
    its file has no record, or it has no file but already holds checkpoints, metrics or stages. A record of
    the older single switch (`on` only) means both parts. Raises `TrainerError` when the run records a
    different switch for either part, or, with the aim on, a different aim model."""
    path = run_dir / RUN_INFO_NAME
    info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    limits = {
        "on": HUMAN_TURN or HUMAN_AIM,
        "mode": _limits_mode(HUMAN_TURN, HUMAN_AIM),
        "turn": HUMAN_TURN,
        "aim": HUMAN_AIM,
        "turn_rate": DEFAULT_KNOBS.turn_rate,
        "aim_spread": DEFAULT_KNOBS.aim_spread,
        "aim_model": AIM_MODEL,
    }
    started = any((run_dir / CHECKPOINT_DIR).glob("step-*.msgpack")) or any(
        (run_dir / name).exists() for name in ("metrics.jsonl", "stages.json")
    )
    recorded = info.get("human_limits", {"on": False}) if info or started else limits
    old_on = bool(recorded.get("on"))
    rec_turn = bool(recorded.get("turn", old_on))
    rec_aim = bool(recorded.get("aim", old_on))
    if (rec_turn, rec_aim) != (HUMAN_TURN, HUMAN_AIM):
        raise TrainerError(
            f"{path} records MAPGEN_HUMAN_LIMITS {_limits_mode(rec_turn, rec_aim)}, but it is "
            f"{_limits_mode(HUMAN_TURN, HUMAN_AIM)} now; a run cannot mix different limits"
        )
    if HUMAN_AIM and recorded.get("aim_model") != AIM_MODEL:
        raise TrainerError(
            f"{path} records the aim model {recorded.get('aim_model')!r}, but the aim model is {AIM_MODEL!r} now; "
            "a run cannot mix different aim models"
        )
    info["human_limits"] = limits
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(info))
    return info


def write_run_info(run_dir: Path) -> None:
    """`run.json`: the commit, the device JAX trains on and its memory (when JAX reports them), the command
    that resumes the run and the human-limits switch with the values it gives, merged into what the file already
    holds. Raises `TrainerError` when the file records a different switch."""
    path = run_dir / RUN_INFO_NAME
    info = record_human_limits(run_dir)
    device = jax.devices()[0]
    info["commit"] = _commit()
    info["device"] = f"{device.platform}: {device.device_kind}"
    info["resume_command"] = f"mapgen sim train --config {run_dir / CONFIG_NAME} --run-dir {run_dir}"
    stats = device.memory_stats() if hasattr(device, "memory_stats") else None
    if stats and isinstance(stats.get("bytes_limit"), int):
        info["device_memory_bytes"] = stats["bytes_limit"]
    path.write_bytes(dumps(info))


def write_log_line(run_dir: Path, line: dict[str, Any], timing: dict[str, Any] | None = None) -> None:
    """Append one line to `metrics.jsonl`, and the wall-clock time of the same step and `timing` (the rate and
    the device's use, which depend on the machine) to `timing.jsonl`."""
    with (run_dir / METRICS_NAME).open("a", encoding="utf-8") as metrics:
        metrics.write(json.dumps(line, sort_keys=True) + "\n")
    stamp = {**(timing or {}), **drain_compiles(), "step": line["step"], "time": round(time.time(), 3)}
    with (run_dir / TIMING_NAME).open("a", encoding="utf-8") as out:
        out.write(json.dumps(stamp, sort_keys=True) + "\n")


def device_usage() -> dict[str, Any]:
    """The default device's use in percent and its peak memory in bytes, for the ones it reports.

    JAX reports the peak memory; the use of an NVIDIA GPU comes from NVML (one session, no process).
    """
    device = jax.devices()[0]
    usage: dict[str, Any] = {}
    stats = device.memory_stats() if hasattr(device, "memory_stats") else None
    if stats and isinstance(stats.get("peak_bytes_in_use"), int):
        usage["device_memory_peak_bytes"] = stats["peak_bytes_in_use"]
    if device.platform == "gpu":
        reading = read_gpu(device.id)
        if reading is not None:
            usage["device_use_percent"] = float(reading.utilisation)
    return usage


HUMAN_LIMITS_STAMP: Final = "# MAPGEN_HUMAN_LIMITS="


def prepare_run(run_dir: Path, config: Path | None) -> None:
    """Make the run folder and copy a given config file into it as `config.yaml` (a run keeps its config)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir / CONFIG_NAME
    if config is not None and config.resolve() != target.resolve():
        text = config.read_text(encoding="utf-8")
        if target.exists() and strip_human_limits(target.read_text(encoding="utf-8")) != strip_human_limits(text):
            raise TrainerError(f"{target} exists and differs from {config}; a run keeps its config")
        record_human_limits(run_dir)  # before the copy, so a refused resume leaves the config as it was
        target.write_text(stamp_human_limits(text), encoding="utf-8")
    else:
        record_human_limits(run_dir)


def stamp_human_limits(text: str) -> str:
    """The config text with a trailing comment that names the human-limits switch it runs under."""
    return f"{strip_human_limits(text)}\n{HUMAN_LIMITS_STAMP}{_limits_mode(HUMAN_TURN, HUMAN_AIM)}\n"


def strip_human_limits(text: str) -> str:
    """The config text without the comment `stamp_human_limits` adds and without trailing newlines, so two
    texts of the same config compare equal."""
    kept = "".join(line for line in text.splitlines(keepends=True) if not line.startswith(HUMAN_LIMITS_STAMP))
    return kept.rstrip("\n")


def train(run_dir: Path, *, config: Path | None = None) -> int:
    """Train in `run_dir` (a given config file is copied there as `config.yaml`); SIGTERM stops with a checkpoint."""
    prepare_run(run_dir, config)
    trainer = Trainer(run_dir)
    previous = signal.signal(signal.SIGTERM, lambda *_: trainer.stop.set())
    try:
        return trainer.run()
    finally:
        signal.signal(signal.SIGTERM, previous)
