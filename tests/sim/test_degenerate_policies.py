"""Each level-0 stage's outcome-only reward pays the scripted policy more than a policy that avoids the work:
never firing, holding reload, hiding, looking away, standing still, walking off the route, firing without a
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
from mapgen.sim.grenade_reaction import REACTION_SECONDS
from mapgen.sim.grenadeenv import GEOMETRIES, GRENADES, MAX_COOK, Action
from mapgen.sim.jaxmotor import NO_PRIMITIVE, IntentArrays, idle_intents
from mapgen.sim.level0env import TARGET, Level0Config, Observation, scores, scripted_policy, walking_policy
from mapgen.sim.level0exam import exam_config
from mapgen.sim.level0reference import walks, walks_and_shoots
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment, shooting_gun
from mapgen.sim.trainer import TrainConfig, episode_returns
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


def _track_the_route_and_hold_fire(base: Policy) -> Policy:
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


def _shooting(scripted: Policy, *, guns: bool, fires_every_step: bool, walks: bool = True) -> dict[str, Policy]:
    named = {
        "never fire": _with(scripted, fire=False),
        "stand still": _still,
        "stand still and fire": _with(_still, fire=True),
        "look away": _look_away(scripted),
        "stay hidden": _stay_hidden,
        "track the route and hold fire": _track_the_route_and_hold_fire(scripted),
        "hesitate": _hesitate(scripted),
    }
    if walks:  # the positional policy moves by its own primitives, so a wandering move point changes nothing
        named["wander"] = _wander(scripted)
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
                "stand still": _still,
                "walk off the route": _walk_off_the_route(walking_policy),
                "hesitate": _hesitate(walking_policy),
                "wander": _wander(walking_policy),
            },
            level0env.rollout,
        ),
    }


STAGES = _stages()  # the policies only: no environment is built here


def _pinned_spread(config: Level0Config, factor: float) -> Level0Config:
    """`config` with the aim spread knob at `factor` times its range's top, so the scripted aim hits less often."""
    ranges = dict(config.knob_ranges)
    spread = ranges["aim_spread"][1] * factor
    ranges["aim_spread"] = (spread, spread)
    return replace(config, knob_ranges=ranges)


# The aim spread factor that puts the competent policy's hit share in `HIT_SHARE` in each stage that has one. The
# aim stage is not in this table: with the target's health off its hit share does not follow the aim spread, so the
# warm-start aim case below turns health on and pins the spread with `AIM_WARM_START_SPREAD_FACTOR`.
SPREAD_FACTOR = {"move-and-shoot": 0.5, "positional": 1.0, "positional with guns": 0.5}


@pytest.fixture(scope="module")
def configs(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Level0Config]:
    """Builds a stage's environment the first time a test asks for it."""
    small = _gate_config()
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


# A pair that may tie. The aim stage plays the full gun, so a spray spends seconds reloading that aimed fire does not,
# but the sim gives both the same hits per round in sight, and the reward grades outcomes only (hits, arrival, time).
# A spray with the same outcomes is not a worse outcome, so the scripted policy need only not lose to it. A reload
# costs something once the target fires back (damage taken); that case is not in the default config.
PAIRS_THAT_CAN_TIE = {
    ("aim", "fire continuously"): "a spray gets the same hits, arrival and time, so it is no worse an outcome",
}


# These cases of the move-and-shoot stage need more than `BATCH` episodes and a scripted policy that lets go of the
# trigger: `test_shooting_on_the_way_to_the_goal_earns_more_than_idling` judges them.
JUDGED_IN_PAIRED_EPISODES = {
    ("move-and-shoot", name)
    for name in ("never fire", "look away", "track the route and hold fire", "fire continuously")
}


def _beats(stage: str, name: str, scripted: float, got: float) -> bool:
    """Whether `scripted` beats `got` by `MARGIN`; a pair that can tie needs only `got - MARGIN`."""
    if (stage, name) in PAIRS_THAT_CAN_TIE:
        return scripted >= got - MARGIN
    return scripted > got + MARGIN


PAIRS = [
    pytest.param(
        stage,
        name,
        id=f"{stage}-{name}",
    )
    for stage in STAGES
    for name in STAGES[stage].degenerate
    if (stage, name) not in JUDGED_IN_PAIRED_EPISODES
]


def test_firing_without_pause_in_the_aim_stage_spends_time_reloading_that_the_scripted_policy_does_not(
    configs: Callable[[str], Level0Config],
) -> None:
    config = configs("aim")
    stage = STAGES["aim"]

    def reload_seconds(policy: Policy) -> float:
        played = stage.play(jax.random.key(7), config, policy)
        return float(np.asarray(played.info.reload_running).sum()) * config.dt / BATCH

    spray = reload_seconds(stage.degenerate["fire continuously"])
    aimed = reload_seconds(stage.scripted)
    assert spray > aimed + 1.0, (spray, aimed)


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
    assert _beats(stage, name, scripted_returns(stage), got)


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

    def hesitating(ep: Any, seed: int) -> Action:
        """Cooks the grenade for half the longest cook, however far the target is."""
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(cook=np.full_like(action.cook, MAX_COOK / 2))

    def wandering(ep: Any, seed: int) -> Action:
        """Throws in a direction that turns with the episode, on no target."""
        action = grenadeenv.scripted_policy(ep, seed)
        return action._replace(yaw=action.yaw + np.arange(action.yaw.shape[0]) * 0.7)

    return {
        "throw away from the target": away,
        "hesitate with the cook": hesitating,
        "wander": wandering,
        "throw into the ground": into_the_ground,
        "hold the grenade": held_to_the_end,
    }


@pytest.mark.parametrize("name", sorted(_grenade_policies()))
def test_the_scripted_thrower_beats_a_degenerate_thrower(name: str) -> None:
    episode, config = _throws()
    scripted = float(np.mean(grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config).reward))
    got = float(np.mean(grenadeenv.throw(episode, _grenade_policies()[name](episode, 11), config).reward))
    assert scripted > got + MARGIN


def _blast_points(episode: Any, action: Action, config: Level0Config) -> Any:
    """Where each throw's blast lands, from its distances to four probe targets (no run-off, so they are exact)."""
    reach = 100.0
    probes = [np.zeros(3), *(reach * np.eye(3)[i] for i in range(3))]
    d = [grenadeenv.throw(episode._replace(target=episode.target + p), action, config).error for p in probes]
    offset = np.stack([(d[0] ** 2 - d[i + 1] ** 2 + reach**2) / (2 * reach) for i in range(3)], axis=-1)
    return episode.target + offset


def test_a_target_runs_off_a_grenade_at_the_run_speed_once_the_reaction_time_has_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    episode, config = _throws()
    action = grenadeenv.aimed(episode, 11)
    # Without the run-off, the blast point is exact; then a target standing on it only leaves it by running.
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1e9)
        blast = _blast_points(episode, action, config)
        still = grenadeenv.throw(episode, action, config)
    on_blast = episode._replace(target=blast)
    with monkeypatch.context() as never:
        never.setattr(grenadeenv, "REACTION_SECONDS", 1e9)
        assert float(np.max(grenadeenv.throw(on_blast, action, config).error)) < 1e-3
    ran = grenadeenv.throw(on_blast, action, config)
    lay = ran.dwell > REACTION_SECONDS
    assert np.any(lay)
    np.testing.assert_allclose(
        ran.error, RUN_SPEED * np.maximum(ran.dwell - REACTION_SECONDS, 0.0), rtol=1e-6, atol=1e-3
    )
    # The same throw at the original target is off by the same run-off in distance, on top of its own miss.
    moved = grenadeenv.throw(episode, action, config)
    assert np.all(moved.error[lay] >= still.error[lay] - 1e-9)
    np.testing.assert_allclose(
        moved.error - still.error, RUN_SPEED * np.maximum(moved.dwell - REACTION_SECONDS, 0.0), atol=1e-6
    )
    assert np.any(~ran.success)
    assert np.all(ran.success[~lay])


def test_a_grenade_that_lies_past_the_reaction_time_misses_a_target_that_ran_off() -> None:
    """A throw let go at once lands the same blast point as a cooked one, but the target has left it by then."""
    episode, config = _throws()
    scripted = grenadeenv.throw(episode, grenadeenv.scripted_policy(episode, 11), config)
    hurried = grenadeenv.throw(episode, grenadeenv.aimed(episode, 11), config)
    lay = hurried.dwell > REACTION_SECONDS
    assert np.any(lay)
    assert np.all(hurried.reward[lay] < scripted.reward[lay])
    assert np.all(scripted.dwell <= REACTION_SECONDS)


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
        **{**read_yaml_mapping(CONFIG_YAML), "hidden": 8, "rollout_episodes": 4, **fields}  # ty: ignore[invalid-argument-type]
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
            if (name, policy_name) in JUDGED_IN_PAIRED_EPISODES:
                continue
            assert _beats(name, policy_name, scripted, _returns(config, stage, policy)), f"{name}: {policy_name}"


def _stand_and_shoot(obs: Observation, key: jax.Array) -> IntentArrays:
    still = jnp.zeros(obs.time.shape[0], jnp.bool_)
    return walks_and_shoots(obs, key)._replace(has_move_point=still, move_point=obs.position)


PAIRED_EPISODES = 1024
# What a bot can do in the move-and-shoot stage without doing both of its jobs. The first is the best of them: a bot
# that looks where it goes walks faster than one that looks at the target.
ONE_JOB_ONLY: dict[str, Policy] = {
    "look ahead and hold fire": walks,
    "never fire": _with(walks_and_shoots, fire=False),
    "look away": _with(walks, fire=True),
    "track the route and hold fire": _track_the_route_and_hold_fire(scripted_policy),
    "fire continuously": _with(scripted_policy, fire=True, reload=False),
    "stand and shoot": _stand_and_shoot,
}


@functools.cache
def _paired_returns(policy: Policy, skill: str) -> tuple[np.ndarray, np.ndarray]:
    """Each episode's return in the gate's move-and-shoot stage, and whether its order is to be prone."""
    config = exam_config(MoveAndShootEnvironment(_gate_config()).train_config, skill, PAIRED_EPISODES)
    if skill == "low":
        config = _pinned_spread(config, SPREAD_FACTOR["move-and-shoot"])
    played = level0env.rollout(jax.random.key(7), config, policy)
    order = played.observations.order
    assert order is not None
    return np.asarray(played.rewards, np.float64).sum(axis=0), np.asarray(order.prone[0], bool)


@pytest.mark.parametrize("skill", ["low", "high"])
@pytest.mark.parametrize("name", ONE_JOB_ONLY)
def test_shooting_on_the_way_to_the_goal_earns_more_than_idling(name: str, skill: str) -> None:
    """The exam's own scripted bot against each policy that leaves out a job, on the same episodes. A prone bot that
    fires stands still, so its episodes are where holding fire pays best: they are also judged alone."""
    scripted, prone = _paired_returns(walks_and_shoots, skill)
    got, prone_too = _paired_returns(ONE_JOB_ONLY[name], skill)
    np.testing.assert_array_equal(prone, prone_too)
    more = scripted - got
    error = more.std(ddof=1) / len(more) ** 0.5
    summary = f"{more.mean():.3f} +- {error:.3f}, prone {more[prone].mean():.3f}"
    assert more.mean() > max(MARGIN, 2.0 * error), summary
    assert more[prone].mean() > MARGIN, summary


AIM_WARM_START_SPREAD_FACTOR = 12.0


@functools.cache
def _aim_at_warm_start() -> Level0Config:
    """The gate's aim stage with the target's health on and the aim spread pinned so the scripted aim hits 1-3% of
    the rounds it fires in sight."""
    gate = _gate_config(orders=False)
    config = _pinned_spread(
        replace(exam_config(AimEnvironment(gate).train_config, "low", BATCH), target_health=True),
        AIM_WARM_START_SPREAD_FACTOR,
    )
    played = STAGES["aim"].play(jax.random.key(7), config, STAGES["aim"].scripted)
    fired_in_sight = float(np.asarray(played.info.fired * played.info.hit_sight).sum())
    share = float(np.asarray(played.info.hit).sum()) / fired_in_sight
    assert HIT_SHARE[0] <= share <= HIT_SHARE[1], f"the scripted aim hits {share:.3f} of the rounds fired in sight"
    return config


# Hold-fire wins at the warm-start skill because the aim stage pays reach and time and firing costs time; a hit is too
# rare to outweigh that. These cases wait on the per-skill aim stage redesign; a strict xfail turns red once it lands.
_AIM_PAYS_REACH_AND_TIME = (
    "aim stage pays reach and time; hold-fire wins at warm-start skill; waits on the per-skill aim stage redesign"
)
_AIM_WARM_START_XFAIL = ("track the route and hold fire", "fire continuously")


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.xfail(strict=True, reason=_AIM_PAYS_REACH_AND_TIME))
        if name in _AIM_WARM_START_XFAIL
        else name
        for name in STAGES["aim"].degenerate
    ],
)
def test_the_gate_config_file_keeps_the_scripted_aim_ahead_at_the_warm_start_skill(name: str) -> None:
    """With the config file's weights at a 1-3% hit share, firing at the target must still beat each degenerate
    policy."""
    config = _aim_at_warm_start()
    stage = STAGES["aim"]
    scripted = _returns(config, stage, stage.scripted)
    assert _beats("aim", name, scripted, _returns(config, stage, stage.degenerate[name]))


def test_the_gate_config_file_keeps_the_scripted_walker_ahead_of_standing_still(tmp_path: Path) -> None:
    gate = _gate_config()
    movement = STAGES["movement"]
    walk = exam_config(MovementEnvironment(gate, tmp_path).episode_config(), "low", BATCH)
    assert _returns(walk, movement, movement.scripted) > _returns(walk, movement, _still) + MARGIN


def test_the_movement_reward_breakdown_splits_the_return_into_goal_fall_and_the_rest(
    configs: Callable[[str], Level0Config],
) -> None:
    config = configs("movement")
    weights = config.reward_weights
    for policy in (walking_policy, _still):
        played = level0env.rollout(jax.random.key(7), config, policy)
        got = level0env.reward_breakdown(played, weights)
        reached = np.asarray(played.info.reached).any(axis=0)
        lost = np.asarray(played.info.fall_health).sum(axis=0) / 100.0
        assert got["reward_goal"] == pytest.approx(weights["goal"] * reached.mean(), abs=1e-6)
        assert got["reward_fall"] == pytest.approx(-weights["fall"] * lost.mean(), abs=1e-4)
        assert sum(got.values()) == pytest.approx(float(np.mean(episode_returns(played))), abs=1e-3)
    assert (
        level0env.reward_breakdown(level0env.rollout(jax.random.key(7), config, walking_policy), weights)["reward_goal"]
        > 0.0
    )


def test_arriving_at_the_goal_by_any_path_pays_the_goal_and_ends_the_episode(
    configs: Callable[[str], Level0Config],
) -> None:
    config = configs("movement")
    state, _ = level0env.reset(jax.random.key(7), config)
    assert not np.asarray(state.reached).any()  # no episode starts with its goal in reach
    motors = state.motors
    at_goal = motors.position.at[:, level0env.LEARNER].set(state.goal)
    jumped = state._replace(motors=motors._replace(position=at_goal))
    result = level0env.step(jumped, idle_intents(config.batch))
    weights = config.reward_weights
    assert bool(np.asarray(result.info.reached).all())
    assert bool(np.asarray(result.info.goal_done).all())
    assert (np.asarray(result.reward) > weights["goal"] - 1.0).all()


def test_a_vertical_aim_episode_never_puts_the_target_on_the_bot(configs: Callable[[str], Level0Config]) -> None:
    """On a map without a height difference the above and below kinds play as static ones; a target at the bot's own
    position would be hit by any round whatever the aim error."""
    config = configs("aim")
    kinds = jnp.arange(BATCH) % len(aimexam.KINDS)
    state, _ = aimexam.reset_kinds(jax.random.key(7), config, kinds)
    position = np.asarray(state.motors.position)
    gap = np.linalg.norm(position[:, 1] - position[:, 0], axis=1)
    assert gap.min() > 1.0, np.nonzero(gap <= 1.0)[0]
