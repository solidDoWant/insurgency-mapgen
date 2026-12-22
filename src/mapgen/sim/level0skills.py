"""The level-0 skill stages: one thing to learn each, played on the level-0 environment.

A `Skill` says how its episodes are placed, which order they give, which outcomes they pay and which scripted bot its
exam compares the learner with. `draw` places a batch of them. `mapgen.sim.skillstage` trains and examines them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import bullet_damage, level0env, level0reference
from mapgen.sim.curriculum import LEVEL0_LADDERS, LEVEL0_WALK, MOVEMENT_REWARD, TRACK_RANGES, WALK_KINDS
from mapgen.sim.jaxmotor import look_at
from mapgen.sim.level0env import LEARNER, TARGET, Level0Config, Level0State, Observation, Policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.micromaps import LADDER_SIZES

# How far to the side of the target the bot of an easy episode looks at the start (degrees).
EASY_SIDE: Final = 10.0
# A view this near the target (degrees) follows it.
FOLLOW_ANGLE: Final = 5.0
_MOVE_REWARDS: Final = {name: weight for name, weight in MOVEMENT_REWARD.items() if name != "hit"}


def _facing(state: Level0State, key: jax.Array) -> Level0State:
    """The bot of each easy episode starts with its view near the target; the others look where they were drawn."""
    here, there = state.motors.position[:, LEARNER], state.motors.position[:, TARGET]
    yaw, pitch = jax.vmap(look_at)(here, there)
    yaw = yaw + EASY_SIDE * jax.random.uniform(key, yaw.shape, minval=-1.0, maxval=1.0)
    motors = state.motors
    return state._replace(
        motors=motors._replace(
            yaw=motors.yaw.at[:, LEARNER].set(jnp.where(state.easy, yaw, motors.yaw[:, LEARNER])),
            pitch=motors.pitch.at[:, LEARNER].set(jnp.where(state.easy, pitch, motors.pitch[:, LEARNER])),
        )
    )


def _still_target(state: Level0State, key: jax.Array) -> Level0State:
    """The target of each episode stands where it starts."""
    state = _facing(state, key)
    start = state.motors.position[:, TARGET]
    held = jnp.broadcast_to(start[:, None, :], state.target_route.shape)
    return state._replace(target_route=held)


def _seen_at_start(state: Level0State) -> jax.Array:
    seen: jax.Array = level0env.map_episodes(level0env._in_sight, state)
    return seen


def view_error(state: Level0State) -> Any:
    """For each episode, the angle (degrees) between the bot's view and the line to its target."""

    def angle(episode: Level0State) -> Any:
        learner = jax.tree.map(lambda leaf: leaf[LEARNER], episode.motors)
        yaw, pitch = look_at(learner.position, episode.motors.position[TARGET])
        across = (yaw - learner.yaw + 180.0) % 360.0 - 180.0
        return jnp.hypot(across * jnp.cos(jnp.radians(pitch)), pitch - learner.pitch)

    return level0env.map_episodes(angle, state)


def followed(info: Any, off: Any) -> Any:
    """The share of each episode in which the bot's view was within `FOLLOW_ANGLE` of its target. A bot that
    spins and shoots hits now and then; it does not follow."""
    del info
    return (jnp.asarray(off) <= FOLLOW_ANGLE).mean(axis=0)


def reached(info: level0env.StepInfo, off: Any = None) -> Any:
    """1 for each episode (the last axis of the steps' `info`) that got where its order sent it, else 0."""
    return jnp.asarray(info.reached)[-1].astype(jnp.float32)


def removed(info: level0env.StepInfo, off: Any = None) -> Any:
    """The health each episode took from its target, as a share of a full health."""
    return jnp.asarray(info.damage).sum(axis=0) / bullet_damage.FULL_HEALTH


@dataclass(frozen=True)
class Skill:
    """One skill: the changes to the environment's configuration, how a drawn episode is changed (`setup`) and which
    drawn episodes are playable (`valid`), the outcomes it pays and the main exam number of each episode (`measure`)."""

    name: str
    order_stage: str
    rewards: Mapping[str, float]
    measure: Callable[..., Any]
    seconds: float
    easy_share: float = 0.5
    config: Mapping[str, Any] = field(default_factory=dict)
    # What the training stage and its exam change beyond `config`, which the learnability probe leaves out.
    stage_config: Mapping[str, Any] = field(default_factory=dict)
    # The scripted bot the exam compares the learner with, a policy of `mapgen.sim.level0reference`.
    reference: Policy = level0reference.walks
    # The exam plays this many times the configured exam episodes (a skill examined by terrain kind needs more).
    exam_batches: int = 1
    setup: Callable[[Level0State, jax.Array], Level0State] | None = None
    valid: Callable[[Level0State], jax.Array] | None = None

    def environment(self, base: Level0Config, *, exam: bool = False) -> Level0Config:
        """`base` with the skill's switches; an `exam` has no easy episodes."""
        return replace(
            base,
            orders=True,
            order_stage=self.order_stage,
            easy_share=0.0 if exam else self.easy_share,
            reward_weights={"path_error": 0.0, "hit": 0.0, **self.rewards},
            episode_seconds=self.seconds,
            **self.config,
        )

    def stage_environment(self, base: Level0Config) -> Level0Config:
        """`environment` as the skill's training stage plays it. `base` holds the run's maps and switches; the
        skill's own small maps are for a run without regions."""
        return replace(self.environment(base), **self.stage_config)

    def exam_environment(self, training: Level0Config, episodes: int, *, holdout: bool) -> Level0Config:
        """The configuration of the skill's exam from `training` (`stage_environment`): no easy episode, and on the
        hold-out maps when `holdout`."""
        config = exam_config(training, "mixed", episodes * self.exam_batches)
        return replace(config, easy_share=0.0, holdout=holdout)


SKILLS: Final[dict[str, Skill]] = {
    s.name: s
    for s in (
        Skill(
            name="walk",
            order_stage="movement",
            rewards=_MOVE_REWARDS,
            measure=reached,
            seconds=4.0,
            config={"with_target": False, "end_at_goal": True},
            stage_config={
                "stage": LEVEL0_WALK.stage,
                "follow_up_share": 0.25,
                "terrain_shares": dict.fromkeys(WALK_KINDS, 1.0 / len(WALK_KINDS)),
            },
            exam_batches=len(WALK_KINDS),
        ),
        Skill(
            name="ladders",
            order_stage="movement",
            rewards=_MOVE_REWARDS,
            measure=reached,
            seconds=6.0,
            config={
                "with_target": False,
                "end_at_goal": True,
                "ladder_training": True,
                "map_sizes": {"ladder": LADDER_SIZES},
                "terrain_shares": {"ladder": 1.0},
            },
            stage_config={"stage": LEVEL0_LADDERS.stage},
        ),
        Skill(
            name="turn",
            order_stage="turn",
            rewards={"on_point": 1.0, "time": 0.2},
            measure=reached,
            seconds=level0env.TURN_SECONDS,
            reference=level0reference.walks_and_shoots,
            config={"with_target": False, "end_at_goal": True},
        ),
        Skill(
            name="static-fire",
            order_stage="static-fire",
            rewards={"hit": 1.0, "against_order": 0.5},
            measure=removed,
            seconds=3.0,
            config={"guns": "full", "target_health": True, "end_at_goal": False},
            setup=_still_target,
            valid=_seen_at_start,
            reference=level0reference.walks_and_shoots,
        ),
        Skill(
            name="track",
            order_stage="track",
            stage_config={"range_shares": dict.fromkeys(TRACK_RANGES, 1.0 / len(TRACK_RANGES))},
            rewards={"hit": 1.0},
            measure=followed,
            seconds=3.0,
            config={"guns": "full", "target_health": True, "end_at_goal": False},
            setup=_facing,
            valid=_seen_at_start,
            reference=level0reference.walks_and_shoots,
        ),
    )
}


def draw(
    skill: Skill, key: jax.Array, config: Level0Config, tables: level0env.MapTables
) -> tuple[Level0State, Observation]:
    """A batch of the skill's episodes."""
    state, obs, _ = level0env.reset_counted(key, config, skill.setup, skill.valid, tables)
    return level0env.without_tables(state), obs


__all__ = ["SKILLS", "Skill", "draw"]
