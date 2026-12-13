"""Each level-0 stage's reward pays the scripted policy more than any policy that avoids what the reward charges
for: never firing, holding reload, hiding, looking away, standing still, walking off the route, firing without a
pause, and throwing away or holding a grenade. Every policy plays the stage's own training environment at the lowest
skill setting (the learner's skill when its training starts). The shooting stages pin the aim spread so that the
competent policy hits 1% to 3% of its rounds, as a learner does at its warm start. The environments are built once,
the first time a test needs them, and one compiled rollout per stage serves every policy of it."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, grenadeenv, level0env, positionalexam
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import AIM_SKILL_SMOOTHING
from mapgen.sim.grenadeenv import GEOMETRIES, GRENADES, MAX_COOK, Action
from mapgen.sim.jaxmotor import NO_PRIMITIVE, IntentArrays, idle_intents
from mapgen.sim.level0env import TARGET, Level0Config, Observation, scores, scripted_policy, walking_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment, shooting_gun
from mapgen.sim.trainer import TrainConfig, _aim_stats, next_skill, skill_scaled_miss_cost
from tests.sim.test_grenadeexam import FLOOR, WALL, _config

Policy = Callable[[Observation, jax.Array], IntentArrays]
BATCH = 16
# The scripted policy must earn at least this much more per episode than any degenerate one (a hit pays 1).
MARGIN = 0.1
# A learner at its warm start hits this share of its rounds.
HIT_SHARE = (0.01, 0.03)


def _with(base: Policy, **fields: Any) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        intent = base(obs, key)
        n = obs.time.shape[0]
        return intent._replace(**{name: jnp.full(n, value, jnp.bool_) for name, value in fields.items()})

    return policy


def _still(obs: Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _look_away(base: Policy) -> Policy:
    def policy(obs: Observation, key: jax.Array) -> IntentArrays:
        return _with(base, fire=True)(obs, key)._replace(aim_at=jnp.full(obs.time.shape[0], -1, jnp.int32))

    return policy


def _stay_hidden(obs: Observation, key: jax.Array) -> IntentArrays:
    """Sits where it is with the target in aim and never leaves cover or fires."""
    return _still(obs, key)._replace(aim_at=jnp.full(obs.time.shape[0], TARGET, jnp.int32))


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


def _shooting(scripted: Policy, *, guns: bool, fires_every_step: bool) -> dict[str, Policy]:
    named = {
        "never fire": _with(scripted, fire=False),
        "stand still": _still,
        "stand still and fire": _with(_still, fire=True),
        "look away": _look_away(scripted),
        "stay hidden": _stay_hidden,
    }
    if guns:  # without a gun model a reload changes nothing
        named["hold reload"] = _with(scripted, reload=True)
    if not fires_every_step:
        named["fire continuously"] = _with(scripted, fire=True, reload=False)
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
        "positional": Stage(positional, _shooting(positional, guns=False, fires_every_step=True), positional_play),
        "positional with guns": Stage(
            positional,
            {
                **_shooting(positional, guns=True, fires_every_step=True),
                "stay hidden": _no_primitive(_stay_hidden),
            },
            positional_play,
        ),
        "movement": Stage(
            walking_policy,
            {"stand still": _still, "walk off the route": _walk_off_the_route(walking_policy)},
            level0env.rollout,
        ),
    }


STAGES = _stages()  # the policies only: no environment is built here


def _pinned_spread(config: Level0Config, factor: float) -> Level0Config:
    """`config` with the aim spread knob at `factor` times its range's top, so the scripted aim hits less often."""
    ranges = dict(config.knob_ranges)
    ranges["aim_spread"] = (ranges["aim_spread"][1] * factor,) * 2
    return replace(config, knob_ranges=ranges)


# The aim spread factor that puts the competent policy's hit share in `HIT_SHARE` in each stage that has one. The
# aim stage is not in this table: with the target's health off its hit share does not follow the aim spread, so the
# warm-start aim case below turns health on and pins the spread with `AIM_WARM_START_SPREAD_FACTOR`.
SPREAD_FACTOR = {"move-and-shoot": 4.0, "positional": 1.0, "positional with guns": 3.0}


@pytest.fixture(scope="module")
def configs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Level0Config]:
    """Builds a stage's environment the first time a test asks for it."""
    small = TrainConfig(hidden=8, rollout_episodes=4, exam_rewards=True)
    builders: dict[str, Callable[[], Level0Config]] = {
        "aim": lambda: AimEnvironment(small).train_config,
        "move-and-shoot": lambda: MoveAndShootEnvironment(small).train_config,
        "positional": lambda: PositionalEnvironment(small).train_config,
        "positional with guns": lambda: (
            PositionalEnvironment(small.model_copy(update=shooting_gun(small))).train_config
        ),
        "movement": lambda: MovementEnvironment(small, tmp_path_factory.mktemp("movement")).episode_config(),
    }

    @functools.cache
    def build(stage: str) -> Level0Config:
        config = exam_config(builders[stage](), "low", BATCH)
        return _pinned_spread(config, SPREAD_FACTOR[stage]) if stage in SPREAD_FACTOR else config

    return build


def _returns(config: Level0Config, stage: Stage, policy: Policy) -> float:
    played = stage.play(jax.random.key(7), config, policy)
    return float(np.mean(np.asarray(played.rewards).sum(axis=0)))


# A pair where today's reward does not yet pay the scripted policy more. The test stays strict, so the day the
# reward is fixed it fails as "unexpectedly passed" and the mark goes.
KNOWN_TO_FAIL = {
    ("aim", "fire continuously"): (
        "the aim shot cost and the skill-scaled miss cost stay small next to the hits a spray lands, so spraying "
        "out-earns waiting for the aim to settle"
    ),
}


def _xfail_if_known(stage: str, name: str) -> list[Any]:
    return [pytest.mark.xfail(strict=True, reason=KNOWN_TO_FAIL[stage, name])] if (stage, name) in KNOWN_TO_FAIL else []


PAIRS = [
    pytest.param(
        stage,
        name,
        marks=_xfail_if_known(stage, name),
        id=f"{stage}-{name}",
    )
    for stage in STAGES
    for name in STAGES[stage].degenerate
]


@pytest.fixture(scope="module")
def scripted_returns(configs: Callable[[str], Level0Config]) -> Callable[[str], float]:
    @functools.cache
    def returns(stage: str) -> float:
        return _returns(configs(stage), STAGES[stage], STAGES[stage].scripted)

    return returns


@pytest.mark.parametrize(("stage", "name"), PAIRS)
def test_the_scripted_policy_beats_a_degenerate_policy_at_the_starting_skill(
    stage: str, name: str, configs: Callable[[str], Level0Config], scripted_returns: Callable[[str], float]
) -> None:
    got = _returns(configs(stage), STAGES[stage], STAGES[stage].degenerate[name])
    assert scripted_returns(stage) > got + MARGIN


@pytest.mark.parametrize("stage", ["move-and-shoot", "positional with guns"])
def test_the_competent_policy_hits_about_as_often_as_a_learner_at_its_warm_start(
    stage: str, configs: Callable[[str], Level0Config]
) -> None:
    config = configs(stage)
    played = STAGES[stage].play(jax.random.key(7), config, STAGES[stage].scripted)
    share = (
        positionalexam.positional_scores(played, config)
        if stage.startswith("positional")
        else scores(played, config.dt)
    )["hit_rate"]
    assert HIT_SHARE[0] <= share <= HIT_SHARE[1], share


def _throws() -> tuple[Any, Level0Config]:
    """Throws of every grenade at every geometry, on a floor with a wall that cover throws must clear."""
    config = _config(FLOOR, WALL, batch=BATCH)
    count = np.arange(BATCH)
    geometries = (count % len(GEOMETRIES)).astype(np.int64)
    return grenadeenv.reset(
        11, config, geometries, ((count // len(GEOMETRIES)) % len(GRENADES)).astype(np.int64)
    ), config


def _grenade_policies() -> dict[str, Callable[[Any, int], Action]]:
    def away(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(yaw=np.full_like(action.yaw, np.pi))

    def into_the_ground(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(pitch=np.full_like(action.pitch, -1.2))

    def held_to_the_end(ep: Any, seed: int) -> Action:
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(cook=np.full_like(action.cook, MAX_COOK))

    return {
        "throw away from the target": away,
        "throw into the ground": into_the_ground,
        "hold the grenade": held_to_the_end,
    }


@pytest.mark.parametrize("name", sorted(_grenade_policies()))
def test_the_scripted_thrower_beats_a_degenerate_thrower(name: str) -> None:
    episode, config = _throws()
    scripted = float(np.mean(grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config).reward))
    got = float(np.mean(grenadeenv.throw(episode, _grenade_policies()[name](episode, 11), config).reward))
    assert scripted > got + MARGIN


TIMED = {"path_error": 0.1, "hit": 1.0, "time": 0.5, "fall": 20.0, "exposed": 0.2}


def test_the_return_per_second_does_not_change_with_the_step_length() -> None:
    """Every time-based term is a weight per second: the same behaviour over the same seconds earns the same."""
    full = Level0Config(batch=8, episode_seconds=2.0, map_seeds=2, reward_weights=TIMED)
    half = replace(full, dt=full.dt / 2)
    assert half.steps == 2 * full.steps
    totals = [
        float(np.mean(np.asarray(level0env.rollout(jax.random.key(7), c, _still).rewards).sum(axis=0)))
        for c in (full, half)
    ]
    assert totals[0] < -0.5  # the path error and the time cost both ran
    assert totals[1] == pytest.approx(totals[0], rel=0.05)


CONFIG_YAML = Path(__file__).resolve().parents[2] / "trainer" / "config.yaml"


def _gate_config(**fields: Any) -> TrainConfig:
    from mapgen.sim.trainer import read_yaml_mapping  # noqa: PLC0415 - only these tests read the file

    return TrainConfig(
        **{**read_yaml_mapping(CONFIG_YAML), "hidden": 8, "rollout_episodes": 4, "exam_rewards": True, **fields}
    )


def test_the_gate_config_file_keeps_the_scripted_policy_ahead_in_the_move_and_positional_stages() -> None:
    """The run settings the gate uses (`trainer/config.yaml`) are in the units of the reward, so no weight there
    pays a policy that avoids the reward's costs. Each stage is built once and plays every policy."""
    gate = _gate_config()
    builders: dict[str, Callable[[], Level0Config]] = {
        "move-and-shoot": lambda: MoveAndShootEnvironment(gate).train_config,
        "positional": lambda: PositionalEnvironment(gate).train_config,
        "positional with guns": lambda: PositionalEnvironment(gate.model_copy(update=shooting_gun(gate))).train_config,
    }
    for name, build in builders.items():
        stage = STAGES[name]
        config = exam_config(build(), "low", BATCH)
        if name in SPREAD_FACTOR:
            config = _pinned_spread(config, SPREAD_FACTOR[name])
        scripted = _returns(config, stage, stage.scripted)
        for policy_name, policy in stage.degenerate.items():
            assert scripted > _returns(config, stage, policy) + MARGIN, f"{name}: {policy_name}"


AIM_WARM_START_SPREAD_FACTOR = 16.0
# The tightest spread the scripted aim has: it hits about 15% of the rounds it fires in sight, the nearest this
# policy gets to a trained learner (which hit 20-37%).
AIM_TRAINED_SPREAD_FACTOR = 0.05
TRAINED_HIT_SHARE = (0.1, 0.4)


@functools.cache
def _aim_at_warm_start(
    factor: float = AIM_WARM_START_SPREAD_FACTOR, hit_share: tuple[float, float] = HIT_SHARE
) -> tuple[Level0Config, float]:
    """The gate's aim stage with the target's health on and the aim spread pinned so the scripted aim hits
    `hit_share` of the rounds it fires in sight, and the miss cost the trainer charges at the skill it measures
    from that aim."""
    gate = _gate_config()
    config = _pinned_spread(
        replace(exam_config(AimEnvironment(gate).train_config, "low", BATCH), target_health=True), factor
    )
    played = STAGES["aim"].play(jax.random.key(7), config, STAGES["aim"].scripted)
    paid, missed = np.asarray(_aim_stats(played.info)).sum(axis=(0, 1))
    fired_in_sight = float(np.asarray(played.info.fired * played.info.hit_sight).sum())
    share = float(np.asarray(played.info.hit).sum()) / fired_in_sight
    assert hit_share[0] <= share <= hit_share[1], f"the scripted aim hits {share:.3f} of the rounds fired in sight"
    skill = next_skill(jnp.float32(-1.0), paid, missed, AIM_SKILL_SMOOTHING)  # the first batch's estimate, whole
    cost = float(
        skill_scaled_miss_cost(skill, gate.reward_aim_miss_share, gate.reward_aim_miss_cap, gate.reward_aim_shot)
    )
    # Only guards against a zero cost, which would leave this no stricter than the test without the miss cost.
    assert 0.0 < cost <= gate.reward_aim_miss_cap
    return replace(config, reward_weights={**config.reward_weights, "miss_extra": cost}), float(skill)


@pytest.mark.parametrize("name", STAGES["aim"].degenerate)
def test_the_gate_config_file_keeps_the_scripted_aim_ahead_at_the_warm_start_skill(name: str) -> None:
    """With the config file's weights and the miss cost the trainer charges at a 1-3% hit share, firing at the
    target must still beat each degenerate policy, spraying included."""
    config, _ = _aim_at_warm_start()
    stage = STAGES["aim"]
    assert _returns(config, stage, stage.scripted) > _returns(config, stage, stage.degenerate[name]) + MARGIN


# What the operator measured at the end of the aim stage: rounds per second and the share of them on target.
SPRAY = (12.2, 0.046)
AIMED = (2.5, 0.093)


def _per_second(policy: tuple[float, float], cost: float, base: float) -> float:
    """The reward per second of a policy with this fire rate and on-target share: a hit pays 1, a round that does
    not hit costs `base` and `cost`."""
    rate, share = policy
    return rate * share - rate * (1 - share) * (base + cost)


def test_a_learner_that_aimed_and_then_sprays_pays_more_per_second_for_the_spray_than_it_earns() -> None:
    """The failure seen in training. The learner first shows the scripted bot's hit share, then sprays for many
    batches at the measured numbers. The skill is measured the way the trainer does (the reward paid over the
    rounds missed, moved batch by batch), so the cost it is charged must not fall as the spray drags its own average
    down: the spray comes out behind aimed fire, which stays in profit."""
    gate = _gate_config()
    skill = jnp.float32(-1.0)
    for policy, batches in ((AIMED, 1), (SPRAY, 200)):
        paid, missed = policy[0] * policy[1], policy[0] * (1 - policy[1])
        for _ in range(batches):
            skill = next_skill(skill, paid, missed, AIM_SKILL_SMOOTHING)
    cost = float(
        skill_scaled_miss_cost(skill, gate.reward_aim_miss_share, gate.reward_aim_miss_cap, gate.reward_aim_shot)
    )
    spray = _per_second(SPRAY, cost, gate.reward_aim_shot)
    aimed = _per_second(AIMED, cost, gate.reward_aim_shot)
    assert aimed > spray + 0.05
    assert aimed > 0.05  # firing at the target still pays, so the bot does not learn to hold its fire


def test_the_gate_config_file_keeps_the_scripted_walker_ahead_of_standing_still(tmp_path: Path) -> None:
    gate = _gate_config()
    movement = STAGES["movement"]
    walk = exam_config(MovementEnvironment(gate, tmp_path).episode_config(), "low", BATCH)
    assert _returns(walk, movement, movement.scripted) > _returns(walk, movement, _still) + MARGIN
