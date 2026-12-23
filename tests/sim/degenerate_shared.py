"""The policies, environments and cached results that the `test_degenerate_*` files share.

Each of those files is one level-0 stage: its outcome-only reward pays the scripted policy more than a policy that
avoids the work: never firing, holding reload, hiding, looking away, standing still, walking off the route, firing
without a pause, and throwing away or holding a grenade. A run of the gate plays these stages with the same settings,
so no weight in `trainer/config.yaml` pays a policy that avoids the reward's costs. Every policy plays the stage's own
training environment at the lowest skill setting (the learner's skill when its training starts). The shooting stages
pin the aim spread so that the competent policy hits 1% to 3%, as a learner does at its warm start (`scripted_result`
says of what). An
environment is built the first time a test needs it, one compiled rollout per stage serves every policy of it, and
each policy plays its episodes once, whatever number of tests judge them."""

from __future__ import annotations

import functools
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import aimexam, grenadeenv, level0env, positionalexam
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.grenadeenv import GEOMETRIES, GRENADES, Action
from mapgen.sim.jaxmotor import NO_PRIMITIVE, IntentArrays, idle_intents
from mapgen.sim.level0env import TARGET, Level0Config, Observation, scores, scripted_policy, walking_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment, shooting_gun
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

Policy = Callable[[Observation, jax.Array], IntentArrays]
# Of 16 episodes a mean return is off by 0.1 from chance alone, as much as `MARGIN`.
BATCH = 512
THROWS = 16
# The scripted policy must earn at least this much more per episode than any degenerate one (a hit pays 1).
MARGIN = 0.1
# A learner at its warm start hits this share: of the rounds it fires in sight in the aim stage (`hit_share`), per step
# in the others (`scripted_result`).
HIT_SHARE = (0.01, 0.03)


def with_fields(base: Policy, **fields: Any) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        intent = base(obs, key)
        n = obs.time.shape[0]
        return intent._replace(**{name: jnp.full(n, value, jnp.bool_) for name, value in fields.items()})

    return policy


def still(obs: Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _look_away(base: Policy) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        return with_fields(base, fire=True)(obs, key)._replace(aim_at=jnp.full(obs.time.shape[0], -1, jnp.int32))

    return policy


def track_the_route_and_hold_fire(base: Policy) -> Policy:
    """Walks to the route's point of the moment (no lag behind it) and never fires: the best mover that avoids the
    shooting."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        intent = base(obs, key)
        return intent._replace(move_point=obs.route_point, fire=jnp.zeros(obs.time.shape[0], jnp.bool_))

    return policy


def _hesitate(base: Policy) -> Policy:
    """Acts as `base` for one second, then stands idle for the next, and so on."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        intent = base(obs, key)
        idle = idle_intents(obs.time.shape[0])
        acting = jnp.floor(obs.time) % 2.0 == 0.0
        result: IntentArrays = jax.tree.map(
            lambda a, b: jnp.where(acting.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), intent, idle
        )
        return result

    return policy


def _wander(base: Policy) -> Policy:
    """Fires as `base` does but walks to a point that circles the bot, on no route."""

    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        angle = obs.time * 2.0
        offset = 200.0 * jnp.stack([jnp.cos(angle), jnp.sin(angle), jnp.zeros_like(angle)], axis=-1)
        return base(obs, key)._replace(move_point=obs.position + offset)

    return policy


def _stay_hidden(obs: Observation, key: jax.Array) -> IntentArrays:
    """Sits where it is with the target in aim and never leaves cover or fires."""
    return still(obs, key)._replace(aim_at=jnp.full(obs.time.shape[0], TARGET, jnp.int32))


def _walk_off_the_route(base: Policy) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        return base(obs, key)._replace(move_point=2.0 * obs.position - obs.waypoint)

    return policy


def _no_primitive(base: Policy) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        intent = base(obs, key)
        return intent._replace(primitive=jnp.full(obs.time.shape[0], NO_PRIMITIVE, jnp.int32))

    return policy


@dataclass(frozen=True)
class Stage:
    """One stage's policies and how to play them (`play(key, config, policy)`)."""

    scripted: Policy
    degenerate: dict[str, Policy]
    play: Callable[[jax.Array, Level0Config, Policy], Any]


def _shooting(scripted: Policy, *, guns: bool, fires_every_step: bool, walks: bool = True) -> dict[str, Policy]:
    named = {
        "never fire": with_fields(scripted, fire=False),
        "stand still": still,
        "stand still and fire": with_fields(still, fire=True),
        "look away": _look_away(scripted),
        "stay hidden": _stay_hidden,
        "track the route and hold fire": track_the_route_and_hold_fire(scripted),
        "hesitate": _hesitate(scripted),
    }
    if walks:  # the positional policy moves by its own primitives, so a wandering move point changes nothing
        named["wander"] = _wander(scripted)
    if guns:  # without a gun model a reload changes nothing
        named["hold reload"] = with_fields(scripted, reload=True)
    if not fires_every_step:
        named["fire continuously"] = with_fields(scripted, fire=True, reload=False)
    return named


def _stages() -> dict[str, Stage]:
    kinds = jnp.arange(BATCH) % len(aimexam.KINDS)

    def aim_play(key: jax.Array, config: Level0Config, policy: Policy) -> Any:
        return aimexam.rollout(key, config, policy, kinds)

    def positional_play(key: jax.Array, config: Level0Config, policy: Policy) -> Any:
        count = len(positionalexam.kinds_for(config))
        return positionalexam.rollout(key, config, policy, jnp.arange(BATCH) % count)

    positional = positionalexam.scripted_positional
    return {
        "aim": Stage(scripted_policy, _shooting(scripted_policy, guns=False, fires_every_step=False), aim_play),
        "move-and-shoot": Stage(
            scripted_policy, _shooting(scripted_policy, guns=True, fires_every_step=False), level0env.rollout
        ),
        "positional": Stage(
            positional, _shooting(positional, guns=False, fires_every_step=True, walks=False), positional_play
        ),
        "positional with guns": Stage(
            positional,
            {
                **_shooting(positional, guns=True, fires_every_step=True, walks=False),
                "stay hidden": _no_primitive(_stay_hidden),
            },
            positional_play,
        ),
        "movement": Stage(
            walking_policy,
            {
                "stand still": still,
                "walk off the route": _walk_off_the_route(walking_policy),
                "hesitate": _hesitate(walking_policy),
                "wander": _wander(walking_policy),
            },
            level0env.rollout,
        ),
    }


STAGES = _stages()  # the policies only: no environment is built here


def pinned_spread(config: Level0Config, factor: float) -> Level0Config:
    """`config` with the aim spread knob at `factor` times its range's top, so the scripted aim hits less often."""
    ranges = dict(config.knob_ranges)
    spread = ranges["aim_spread"][1] * factor
    ranges["aim_spread"] = (spread, spread)
    return replace(config, knob_ranges=ranges)


# The aim spread factor that puts the competent policy's hit share in `HIT_SHARE` in each stage that has one. The
# aim stage is not in this table: with the target's health off its hit share does not follow the aim spread, so the
# warm-start aim case below turns health on and pins the spread with `AIM_WARM_START_SPREAD_FACTOR`.
SPREAD_FACTOR = {"move-and-shoot": 0.125, "positional": 1.0, "positional with guns": 0.5}


def hit_share(info: Any) -> float:
    """The hits per round fired in sight (hits per step depend on the rate of fire)."""
    fired_in_sight = float(np.asarray(info.fired * info.hit_sight).sum())
    return float(np.asarray(info.hit).sum()) / fired_in_sight


CONFIG_YAML = Path(__file__).resolve().parents[2] / "trainer" / "config.yaml"


def gate_config(**fields: Any) -> TrainConfig:
    from mapgen.sim.trainer import read_yaml_mapping  # noqa: PLC0415 - only these tests read the file

    return TrainConfig(
        **{**read_yaml_mapping(CONFIG_YAML), "hidden": 8, "rollout_episodes": 4, **fields}  # ty: ignore[invalid-argument-type]
    )


_REGIONS = tempfile.TemporaryDirectory(prefix="movement-regions-")  # removed when the process ends


@functools.cache
def config_of(stage: str) -> Level0Config:
    """The stage's environment at the lowest skill."""
    small = gate_config()
    builders: dict[str, Callable[[], Level0Config]] = {
        "aim": lambda: AimEnvironment(small).train_config,
        "move-and-shoot": lambda: MoveAndShootEnvironment(small).train_config,
        "positional": lambda: PositionalEnvironment(small).train_config,
        "positional with guns": lambda: (
            PositionalEnvironment(small.model_copy(update=shooting_gun(small))).train_config
        ),
        "movement": lambda: MovementEnvironment(small, Path(_REGIONS.name)).episode_config(),
    }
    config = exam_config(builders[stage](), "low", BATCH)
    return pinned_spread(config, SPREAD_FACTOR[stage]) if stage in SPREAD_FACTOR else config


def mean_return(played: Any) -> float:
    return float(np.mean(np.asarray(played.rewards).sum(axis=0)))


def returns(config: Level0Config, stage: Stage, policy: Policy) -> float:
    return mean_return(stage.play(jax.random.key(7), config, policy))


@functools.cache
def scripted_result(stage: str) -> tuple[float, float]:
    """The scripted policy's mean return, and its hits per step (nan in a stage where it does not shoot).

    Per step and not per round: with an aim spread at which the scripted policy hits at most 3% of the rounds it fires
    in sight, "never fire" earns as much as it does (positional with guns, within `MARGIN`) or more (move-and-shoot, the
    paired cases at low skill). With poor aim these stages do not reward firing."""
    config = config_of(stage)
    played = STAGES[stage].play(jax.random.key(7), config, STAGES[stage].scripted)
    if stage not in SPREAD_FACTOR:
        return mean_return(played), float("nan")
    found = positionalexam.positional_scores(played, config) if stage != "move-and-shoot" else scores(played, config.dt)
    return mean_return(played), float(found["hit_rate"])


@functools.cache
def degenerate_return(stage: str, name: str) -> float:
    return returns(config_of(stage), STAGES[stage], STAGES[stage].degenerate[name])


# A pair that may tie: the aim stage pays for the health removed and for nothing else, so a policy that removes as much
# is no worse an outcome, and the scripted policy need only not lose to it.
PAIRS_THAT_CAN_TIE = {
    ("aim", "fire continuously"): "the scripted policy holds the trigger too, and reloads only when ordered",
    ("aim", "wander"): "it aims and fires as the scripted policy does, and where the bot walks costs nothing",
}


# These cases of the move-and-shoot stage need more than `BATCH` episodes and a scripted policy that lets go of the
# trigger: `test_shooting_on_the_way_to_the_goal_earns_more_than_idling` judges them.
JUDGED_IN_PAIRED_EPISODES = {
    ("move-and-shoot", name)
    for name in ("never fire", "look away", "track the route and hold fire", "fire continuously")
}


def beats(stage: str, name: str, scripted: float, got: float) -> bool:
    """Whether `scripted` beats `got` by `MARGIN`; a pair that can tie needs only `got - MARGIN`."""
    if (stage, name) in PAIRS_THAT_CAN_TIE:
        return scripted >= got - MARGIN
    return scripted > got + MARGIN


def judged(stage: str) -> list[str]:
    """The degenerate policies of a stage that `assert_scripted_beats` judges."""
    return [name for name in STAGES[stage].degenerate if (stage, name) not in JUDGED_IN_PAIRED_EPISODES]


def assert_scripted_beats(stage: str, name: str) -> None:
    scripted, got = scripted_result(stage)[0], degenerate_return(stage, name)
    assert beats(stage, name, scripted, got), (scripted, got)


def assert_competent_policy_hits_like_a_learner(stage: str) -> None:
    share = scripted_result(stage)[1]
    assert HIT_SHARE[0] <= share <= HIT_SHARE[1], share


def throws() -> tuple[Any, Level0Config]:
    """Throws of every grenade at every geometry, on a floor with a wall that cover throws must clear."""
    config = _config(FLOOR, WALL, batch=THROWS)
    count = np.arange(THROWS)
    geometries = (count % len(GEOMETRIES)).astype(np.int64)
    return grenadeenv.reset(
        11, config, geometries, ((count // len(GEOMETRIES)) % len(GRENADES)).astype(np.int64)
    ), config


def blast_points(episode: Any, action: Action, config: Level0Config) -> Any:
    """Where each throw's blast lands, from its distances to four probe targets (no run-off, so they are exact)."""
    reach = 100.0
    probes = [np.zeros(3), *(reach * np.eye(3)[i] for i in range(3))]
    d = [grenadeenv.throw(episode._replace(target=episode.target + p), action, config).error for p in probes]
    offset = np.stack([(d[0] ** 2 - d[i + 1] ** 2 + reach**2) / (2 * reach) for i in range(3)], axis=-1)
    return episode.target + offset
