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
import json
import signal
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import optax
import rlax
from flax import serialization

from mapgen.analyze.output import dumps
from mapgen.atomic import write_bytes_atomic
from mapgen.corpus.roles import refuse_generated_maps
from mapgen.report.episode_schema import LIGHT_SCHEMA
from mapgen.sim import (
    episode_record,
    fingerprint,
    level0env,
    level0reference,
    level0tables,
    movementexam,
    setuptiming,
)
from mapgen.sim._trainer_config import (
    ACTION,  # noqa: F401
    AGE_CAP,  # noqa: F401
    AMMO_SCALE,  # noqa: F401
    ARMOUR_FEATURES,  # noqa: F401
    CHECKPOINT_DIR,
    CHOICES,  # noqa: F401
    CONFIG_NAME,
    CONTRACT_REMOVED,  # noqa: F401
    CRITIC_CONTEXT_FEATURES,  # noqa: F401
    DEFAULT_EPISODE_SECONDS,  # noqa: F401
    DEFAULT_RAY_STEP,  # noqa: F401
    EPISODES_KEY,
    EXAMS_NAME,
    EXAMS_SCHEMA,
    EXAMS_VERSION,
    FEATURES,  # noqa: F401
    GAUSSIAN,  # noqa: F401
    HEALTH_FEATURES,  # noqa: F401
    KEYFRAME_SECONDS,
    LADDER_FEATURES,  # noqa: F401
    LAUNCHER_FEATURES,  # noqa: F401
    LEAN_CHOICES,  # noqa: F401
    LIGHT_SUFFIX,
    LOADOUT_FEATURES,  # noqa: F401
    LOG_2PI_E,
    LOOKAHEAD_FEATURES,  # noqa: F401
    MAGAZINE_SCALE,  # noqa: F401
    MAX_PENDING_WRITES,
    METRICS_NAME,
    MOVE,
    MOVEMENT_EPISODE_SECONDS,  # noqa: F401
    NEXT_LINK_FEATURES,  # noqa: F401
    NO_VARIANCE,  # noqa: F401
    ORDER_FEATURES,  # noqa: F401
    OWN_ARMOUR_FEATURES,  # noqa: F401
    OWN_WEIGHT_FEATURES,  # noqa: F401
    RAY_STEP,  # noqa: F401
    REMOVED_KEYS,  # noqa: F401
    REPLAY_DIR,
    REPLAY_SCHEMA,
    REPLAY_UNITS,
    REPLAY_VERSION,
    RUN_INFO_NAME,
    SCALE,
    SENSE_FEATURES,  # noqa: F401
    SHOT_WAIT_CAP,  # noqa: F401
    SHUFFLE_STREAM,
    SLICE_STREAM,
    SWITCH_CHOICES,  # noqa: F401
    TIMING_NAME,
    URGENCY_FEATURES,  # noqa: F401
    VALUE_GAIN,
    VELOCITY_SCALE,  # noqa: F401
    VIEW,  # noqa: F401
    VIEW_RATE_SCALE,  # noqa: F401
    WARM_START_REMOVED,  # noqa: F401
    WEAPON_FEATURES,  # noqa: F401
    WRITER_THREAD,
    TrainConfig,
    TrainerError,
    _aim_stats,
    _commit,
    _gun_features,  # noqa: F401
    _launcher_features,  # noqa: F401
    _loadout_features,  # noqa: F401
    _view_error,  # noqa: F401
    _weapon_features,  # noqa: F401
    _write_document,
    feature_count,  # noqa: F401
    features,
    next_skill,
    positional_bits,  # noqa: F401
    read_config,
    read_yaml_mapping,  # noqa: F401
    release_compiled_memory,  # noqa: F401
    stage_reward_weights,
    teacher_actions,  # noqa: F401
    to_intent,
)
from mapgen.sim._trainer_net import (
    RING_CHANNELS,  # noqa: F401
    RING_KERNEL,  # noqa: F401
    Level0Net,  # noqa: F401
    RingEncoder,  # noqa: F401
    RingLayer,  # noqa: F401
    _beta_concentrations,  # noqa: F401
    _beta_entropy,  # noqa: F401
    _BoundJit,
    _clone_distinct_buffers,
    _continuous_mode,  # noqa: F401
    _critic_part,
    _entropy,
    _episode_end,
    _episode_ends,
    _fit_critic_context,
    _full_batch_grad,
    _greedy,  # noqa: F401
    _is_critic_leaf,  # noqa: F401
    _jit_act,
    _jit_intent,
    _jit_ppo_step,
    _jit_ppo_step_donated,
    _jit_ppo_steps,
    _jit_ppo_steps_donated,
    _log_prob,
    _policy_loss,
    _sample_continuous,
    _standardise,
    _standardise_by_source,
    _State,
    _unseen_explained,
    _weighted_mean,
    _weighted_variance,
    activation_function,  # noqa: F401
    add_counts,
    auto_reset_rollout,  # noqa: F401
    choice_bits,  # noqa: F401
    critic_context,  # noqa: F401
    episode_returns,
    extra_choices,  # noqa: F401
    first_exam_program,
    greedy_order_policy,  # noqa: F401
    initial_params,
    level0_checkpoint,  # noqa: F401
    level0_net,
    lr_schedule,
    plain_width,
    relabel_level0_her,  # noqa: F401
    reset_log_std,
    restore_checked,
    split_ring,  # noqa: F401
    stage_checkpoint,  # noqa: F401
    value_input,
    with_term_values,
)
from mapgen.sim.breakage import attached
from mapgen.sim.curriculum import (
    AIM_SKILL_SMOOTHING,
    LEVEL0_AIM,
    LEVEL0_MOVEMENT,
    LEVEL0_STAGE,
)
from mapgen.sim.examcache import ScriptedReference
from mapgen.sim.jaxcache import drain_compiles
from mapgen.sim.jaxmotor import (
    IntentArrays,
)
from mapgen.sim.level0env import Level0Config, Observation, Policy, level0_input  # noqa: F401
from mapgen.sim.level0exam import exam_config
from mapgen.sim.limits import (
    AIM_ERROR_DEG,
    AIM_MAX_ERROR_DEG,
    AIM_OFFSET_UNITS,
    AIM_TAIL_DF,
    AIM_VERTICAL_OFFSET_UNITS,
    AIM_VERTICAL_RATIO,
)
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
from mapgen.sim.rl_norm import (
    PopArtState,
    RunningStats,
    init_popart,
    init_running_stats,
    normalize_obs,
    popart_denormalize,
    popart_normalize,
    popart_update,
    twohot_decode,
    twohot_encode,
    update_running_stats,
)
from mapgen.sim.rl_ppo import cast_bf16, cast_fp32
from mapgen.sim.settings import DEFAULT_KNOBS, HUMAN_AIM, HUMAN_LIMITS_VERSION_OFFSET, HUMAN_TURN, TRAINING_LOW_LIGHT
from mapgen.sim.skillsources import starts_group
from mapgen.sim.walls import outside_areas, wall_slices
from mapgen.workerpool import trim_heap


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
