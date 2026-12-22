"""A scripted reference of level 0 does what the learner's own inputs tell it to do, and nothing else.

The learner's inputs are the numbers that `trainer.features` gives its network. So each leaf of the observation and of
its order is changed alone here: an episode whose inputs stay the same must get the same action."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import (
    curriculum_run,
    episodetable,
    grenadeenv,
    grenadestage,
    level0io,
    level0orderinput,
    level0reference,
    weapon_stats,
)
from mapgen.sim.jaxmotor import NO_PRIMITIVE
from mapgen.sim.level0env import KNOBS, TARGET, Observation, level0_input
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.skillstage import SkillEnvironment
from mapgen.sim.trainer import features, positional_bits, read_config, to_intent

GATE_CONFIG = Path(__file__).parents[2] / "trainer" / "config.yaml"
BATCH = 64
RAYS = 4
# What a cheating reference could want to know. The learner is given none of it.
HIDDEN = ("target_position", "target_visible", "waypoint", "route_point", "target_velocity", "time", "exposure")


def _observation() -> Observation:
    """Episodes with every input of the learner in it: each with an order of one of the stages, half of them with the
    target in sight."""
    draw = np.random.default_rng(3)

    def number(*shape: int, scale: float = 1.0) -> Any:
        return jnp.asarray(draw.normal(size=(BATCH, *shape)) * scale, jnp.float32)

    def flag() -> Any:
        return jnp.asarray(draw.random(BATCH) < 0.5)

    position = number(3, scale=300.0)
    placed = level0orderinput.Placed(
        position=position,
        goal=position + number(3, scale=300.0),
        waypoint=position + number(3, scale=100.0),
        aim_point=position + number(3, scale=300.0),
        throw_area=jnp.zeros(BATCH, jnp.int32),
        corner=flag(),
        side=jnp.where(flag(), 1.0, -1.0),
        can_load=flag(),
        round_by_round=flag(),
    )
    keys = jax.random.split(jax.random.key(1), BATCH)
    stages = [level0orderinput.sample_orders(name, keys, placed) for name in level0orderinput.STAGES]
    which = np.arange(BATCH) % len(stages)
    order = jax.tree.map(lambda *each: jnp.stack(each)[which, np.arange(BATCH)], *stages)
    seen = jnp.asarray(np.arange(BATCH) // len(stages) % 2 == 0)
    target = position + number(3, scale=200.0)
    # Every fourth sighting is straight ahead, so some bots have the view on the target.
    ahead = jnp.degrees(jnp.arctan2(target[:, 1] - position[:, 1], target[:, 0] - position[:, 0]))
    up = jnp.degrees(jnp.arctan2(target[:, 2] - position[:, 2], jnp.linalg.norm((target - position)[:, :2], axis=-1)))
    aims = jnp.asarray(np.arange(BATCH) % 3 == 0)
    return Observation(
        time=number() ** 2,
        position=position,
        yaw=jnp.where(aims, ahead, number(scale=90.0)),
        pitch=jnp.where(aims, up, number(scale=20.0)),
        knobs=number(len(KNOBS)),
        waypoint=placed.waypoint,
        route_point=position + number(3, scale=100.0),
        target_position=target + 5.0,
        target_visible=seen,
        target_seen=jnp.where(seen[:, None], target, position),
        target_velocity=number(3, scale=100.0),
        target_age=jnp.where(seen, 0.0, 1.0),
        target_never_seen=~seen & flag(),
        view_rate=number(2),
        speed=number(),
        on_ground=flag(),
        exposure=number() ** 2,
        last_choices=number(4),
        ray_dist=number(RAYS),
        ray_floor=number(RAYS),
        ray_low=number(RAYS),
        ammo_estimate=number() ** 2,
        reloading=flag(),
        weapon_wait=number(),
        own_weapon=number(len(weapon_stats.LAYOUT)),
        order=order,
        lookahead=number(level0io.LOOKAHEAD_FEATURES),
        velocity=number(3, scale=100.0),
        crouched=flag(),
        prone=flag(),
        health=number() ** 2,
    )


def _changed(leaf: Any) -> Any:
    """Another value of `leaf` in every episode."""
    if leaf.dtype == jnp.bool_:
        return ~leaf
    if jnp.issubdtype(leaf.dtype, jnp.integer):
        return np.where(leaf > 0, leaf - 1, leaf + 1).astype(leaf.dtype)
    return jnp.where(jnp.isfinite(leaf), leaf, 0.0) + 37.0


def _same(one: Any, two: Any) -> np.ndarray:
    """The episodes (rows) in which every leaf of `one` and `two` is the same number."""
    rows = [
        np.array_equal(a, b, equal_nan=np.issubdtype(np.asarray(a).dtype, np.floating))
        for pair in zip(jax.tree.leaves(one), jax.tree.leaves(two), strict=True)
        for a, b in zip(np.asarray(pair[0]), np.asarray(pair[1]), strict=True)
    ]
    return np.array(rows).reshape(-1, len(jax.tree.leaves(one)[0])).all(axis=0)


def _read_beyond_the_inputs(act: Any, inputs: Any, known: Any, hidden_leaves: int = len(HIDDEN)) -> dict[str, int]:
    """The leaves of `known` that change what `act` does in an episode whose `inputs` they do not change, with the
    number of such episodes. It fails when fewer than `hidden_leaves` leaves are hidden from the inputs in some episode:
    the check would then prove little."""
    flat, tree = jax.tree_util.tree_flatten_with_path(known)
    numbers, does = inputs(known), act(known)
    found, hidden = {}, 0
    for i, (path, leaf) in enumerate(flat):
        other = jax.tree.unflatten(tree, [_changed(leaf) if j == i else x for j, (_, x) in enumerate(flat)])
        same = _same(numbers, inputs(other))
        hidden += int(same.any())
        if wrong := int((same & ~_same(does, act(other))).sum()):
            found[jax.tree_util.keystr(path)] = wrong
    assert hidden >= hidden_leaves
    return found


def _known_policy(reference: Any) -> Any:
    return lambda obs: reference(level0_input(obs), obs.order)


@pytest.mark.parametrize("name", level0reference.REFERENCES)
def test_a_reference_reads_only_what_the_network_reads(name: str) -> None:
    act = _known_policy(level0reference.REFERENCES[name])
    assert _read_beyond_the_inputs(act, features, _observation()) == {}


@pytest.mark.parametrize("field", HIDDEN)
def test_a_reference_that_reads_one_more_field_is_found(field: str) -> None:
    def cheats(obs: Observation) -> Any:
        intents = _known_policy(level0reference.walk_and_shoot)(obs)
        extra = jnp.asarray(getattr(obs, field), jnp.float32).reshape(BATCH, -1).sum(axis=-1)
        return intents._replace(view_change=intents.view_change + extra[:, None])

    assert set(_read_beyond_the_inputs(cheats, features, _observation())) == {f".{field}"}


def test_a_reference_that_reads_an_input_out_of_sight_is_found() -> None:
    def cheats(obs: Observation) -> Any:
        intents = _known_policy(level0reference.walk_and_shoot)(obs)
        return intents._replace(move_point=obs.target_seen)

    assert ".target_seen" in _read_beyond_the_inputs(cheats, features, _observation())


@pytest.mark.parametrize("name", level0reference.REFERENCES)
def test_a_reference_answers_in_the_learners_own_actions(name: str) -> None:
    obs = _observation()
    intents = _known_policy(level0reference.REFERENCES[name])(obs)
    move = (intents.move_point - obs.position) / level0io.MOVE_SCALE
    view = intents.view_change / level0io.VIEW_SCALE
    decoded = to_intent(obs, jnp.concatenate([move, view, positional_bits(intents)], axis=-1))
    for field, wanted in decoded._asdict().items():
        got = getattr(intents, field)
        if field == "jump" and got is None:  # a reference never jumps, and the decoded action must say so
            assert not np.asarray(wanted).any()
            continue
        assert (got is None) == (wanted is None), field
        if got is None:
            continue
        rows = np.ones(BATCH, np.bool_)
        if field == "primitive_point":  # nothing reads the point of a primitive that is not asked for
            rows = np.asarray(intents.primitive) != NO_PRIMITIVE
        np.testing.assert_allclose(np.asarray(got)[rows], np.asarray(wanted)[rows], rtol=1e-4, atol=1e-2, err_msg=field)


def test_the_shooting_reference_fires_only_as_ordered_at_a_target_it_sees() -> None:
    obs = _observation()
    fires = np.asarray(_known_policy(level0reference.walk_and_shoot)(obs).fire)
    seen = np.asarray(level0_input(obs).target_in_sight) & (np.asarray(obs.order.aim_at) == TARGET)
    assert fires.any()
    assert not fires[~(seen & np.asarray(obs.order.fire))].any()


def _throws() -> grenadeenv.Episode:
    draw = np.random.default_rng(4)
    count = np.arange(BATCH)
    origin, offset = draw.normal(size=(BATCH, 3)) * 300.0, draw.normal(size=(BATCH, 3)) * 300.0
    return grenadeenv.Episode(
        grenade=count % len(grenadeenv.GRENADES),
        geometry=count // 2 % len(grenadeenv.GEOMETRIES),
        map_id=np.zeros(BATCH, np.int64),
        origin=origin,
        target=origin + offset,
        bearing=np.arctan2(offset[:, 1], offset[:, 0]),
        distance=np.linalg.norm(offset[:, :2], axis=1),
        rise=offset[:, 2],
        prone=np.zeros(BATCH, np.bool_),
        velocity=np.zeros((BATCH, 3)),
    )


def _throw_inputs(ep: grenadeenv.Episode) -> Any:
    return grenadestage.features(ep, orders=True)


def test_the_reference_thrower_reads_only_what_the_throw_network_reads() -> None:
    def act(ep: grenadeenv.Episode) -> Any:
        return grenadestage.reference_thrower(ep, 0)

    # The map, the bearing, lying prone and the thrower's own speed: the network is given none of them.
    assert _read_beyond_the_inputs(act, _throw_inputs, _throws(), hidden_leaves=4) == {}


def test_a_thrower_that_knows_it_moves_is_found() -> None:
    def cheats(ep: grenadeenv.Episode) -> Any:
        return grenadeenv.scripted_policy(ep, 0)

    assert ".velocity" in _read_beyond_the_inputs(cheats, _throw_inputs, _throws(), hidden_leaves=4)


def test_every_stage_of_the_gate_run_is_judged_against_such_a_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = read_config(GATE_CONFIG).model_copy(update={"hidden": 8, "rollout_episodes": 2, "exam_episodes": 2})
    environments = curriculum_run.environments(config, tmp_path)
    allowed = {"walks", "walks_and_shoots", "stops_and_shoots", "reference_thrower"}
    for name, env in environments.items():
        played: list[Any] = []
        if isinstance(env, MovementEnvironment):
            played.append(env.trainer._teacher)
        elif isinstance(env, SkillEnvironment):
            played.append(env.skill.reference)
        else:
            throws = isinstance(env, grenadestage.GrenadeEnvironment)
            # The positional stage keeps the numbers of each episode beside its scores.
            scores = {episodetable.TABLE: ({}, {})} if isinstance(env, PositionalEnvironment) else {}
            score, nothing = ("_table", ({"return": np.zeros(2)}, {})) if throws else ("_score", scores)
            monkeypatch.setattr(env, score, lambda policy, *_, p=played, n=nothing: p.append(policy) or n)
            env.exam(env.start(None))
        # The learner's own player is no function of a module: it is made for the exam.
        scripted = {p.__name__ for p in played if getattr(p, "__closure__", True) is None}
        assert scripted, name
        assert scripted <= allowed, name
