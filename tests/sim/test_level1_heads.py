"""The level-1 action heads: masks that remove only impossible choices, the intents they map to, and the switch."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mapgen.sim import level1guns
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import ALL_KINDS, FIRE, INCENDIARY, KINDS, ExplosiveFeatures
from mapgen.sim.explosives import ExplosiveTables, build_tables
from mapgen.sim.jaxbatch import JaxEngagement
from mapgen.sim.jaxexplosives import LYING, SET_OFF
from mapgen.sim.jaxguns import agent_tables, switch_seconds
from mapgen.sim.jaxmotor import FIRE_BURST, NO_PRIMITIVE, PEEK, IntentArrays, idle_intents
from mapgen.sim.kits import kit_guns
from mapgen.sim.level1areanet import AreaNet
from mapgen.sim.level1env import (
    LEARNER_TEAM,
    Action,
    Level1Env,
    Level1EnvError,
    Observation,
    _with_orders,
    no_action,
    scripted_commands,
)
from mapgen.sim.level1heads import (
    AIM_GOAL,
    AIM_MOVE,
    AIM_NONE,
    BUNDLE_KIND_INDEX,
    CHARGE_KIND_INDEX,
    CHOICE_ORDER,
    HEAD_SIZES,
    HOLD_SECONDS,
    LAUNCHER_KIND_INDEX,
    MASKED_LOGIT,
    NEARBY,
    PRIMITIVES,
    PRONE,
    RUN,
    SLOTS,
    SPRINT,
    THROW_CACHE,
    THROW_KINDS,
    THROW_TARGETS,
    Choices,
    choose,
    fire_mask,
    head_logits,
    head_masks,
    heads_terms,
    hold_mask,
    orders_from_choices,
    pack_choices,
    pack_masks,
    pickup_mask,
    primitive_mask,
    row_points,
    scripted_choices,
    stance_mask,
)
from mapgen.sim.level1learned import LearnedLevel1Policy, flat_input
from mapgen.sim.level1policy import ScriptedLevel1Policy
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED, WALK_SPEED
from mapgen.sim.policy import TeamOrders
from mapgen.sim.weaponlights import OWN_FIELDS
from tests.sim.test_grenadeexam import _box, _mesh
from tests.sim.test_level0hook import _fixture_field, _plug
from tests.sim.test_level1env import (
    _config,
    _goto,
    _gun_state,
    _region_map,
    _tables,
    no_action_batch,
    stand_in_secondary,
)

ROWS = 6


def _tables_with_a_floor() -> ExplosiveTables:
    """A grenade lies where it lands, so its world needs a ground: a flat one, at the height of the lowest area."""
    low = min(area.center[2] for area in _region_map().areas)
    return build_tables(_region_map(), _mesh(_box((-9000.0, -9000.0, low - 20.0), (9000.0, 9000.0, low))))


def _env(heads: bool = True, **kw: Any) -> Level1Env:
    return Level1Env(_region_map(), _config(0, heads=heads, area_rows=ROWS, **kw), 3, explosive_tables=_tables())


@functools.cache
def _first_observation() -> Observation:
    env = _env()
    env.play(None, seconds=0.5)
    return env.observation()


def _obs(env: Level1Env | None = None) -> Observation:
    if env is None:
        return _first_observation()
    env.play(None, seconds=0.5)
    return env.observation()


def _choices(shape: tuple[int, int], **kw: int) -> Choices:
    zero = jnp.zeros(shape, jnp.int32)
    base = dict.fromkeys(HEAD_SIZES, zero)
    base.update({k: zero + v for k, v in kw.items()})
    return Choices(**base)


def test_a_dry_gun_of_a_learner_stays_dry_until_its_head_orders_the_reload_and_then_loads_once() -> None:
    # The round outlasts the wait and the reload: nobody reloads in a round that is over.
    config = replace(_config(0, heads=True, area_rows=ROWS), episode_seconds=20.0)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables())
    _obs(env)
    own = next(s for s in env.batch.hook_state if "gun_kit" in s)
    for name in ("gun_clip", "gun_estimate"):
        own[name] = np.zeros_like(np.asarray(own[name]))
    shape = np.asarray(env.observation().alive).shape
    # Only the first learner of each round gets the order.
    first = np.arange(shape[1]) == 0

    def play(seconds: float, reload: int) -> tuple[np.ndarray[Any, Any], int]:
        """The rounds in each learner's gun after `seconds` of one choice of the reload head, and the reloads begun."""
        begun, busy = 0, _gun_state(env)["kind"][:, : shape[1]] != 0
        for _ in range(round(seconds / TICK)):
            obs = env.observation()
            # The order stands while the gun is dry. A dry reload leaves the chamber's round to a later one, so an order
            # that stays would top the gun up with a second magazine, as the reload key does in the game.
            assert bool(head_masks(obs)["reload"][..., 1].all())
            asked = jnp.asarray(first * reload) * (jnp.asarray(obs.ammo) == 0)
            orders = orders_from_choices(obs, _choices(shape)._replace(reload=asked), jnp.zeros(shape, jnp.int32))
            env.step(no_action_batch(env)._replace(orders=orders))
            now = _gun_state(env)["kind"][:, : shape[1]] != 0
            begun, busy = begun + int((now & ~busy).sum()), now
        return _gun_state(env)["clip"][:, : shape[1]], begun

    clip, begun = play(3.0, 0)
    assert not clip.any()
    assert begun == 0
    spares = np.asarray(env.observation().magazines)
    assert (spares > 0).all()
    clip, begun = play(6.0, 1)
    assert (clip[:, first] > 0).all()
    assert not clip[:, ~first].any()
    assert begun == shape[0] * int(first.sum())
    np.testing.assert_array_equal(np.asarray(env.observation().magazines), spares - first)


def test_head_sizes_match_the_design_table() -> None:
    assert HEAD_SIZES == {
        "speed": 3,
        "stance": 3,
        "aim": 8,
        "fire": 2,
        "primitive": 5,
        "primitive_hold": 4,
        "reload": 2,
        "throw": 1 + 8 * 13,
        "urgency": 3,
        "pickup": 5,
        "switch": 1 + level1guns.ROWS,
        "fire_mode": 3,
        "bipod": 2,
        "siderail": 2,
        "night_vision": 2,
        "charge": 4,
        "sights": 2,
        "suicide": 2,
    }


@given(known=st.lists(st.booleans(), min_size=1, max_size=1))
@settings(max_examples=8, deadline=None)
def test_the_aim_mask_removes_exactly_the_empty_enemy_slots(known: list[bool]) -> None:
    obs = _obs()
    enemy_known = jnp.broadcast_to(jnp.asarray(known), np.asarray(obs.enemy_known).shape)
    mask = np.asarray(head_masks(obs._replace(enemy_known=enemy_known))["aim"])
    expected = [True, *known, *([False] * (SLOTS - len(known))), True, True, False]  # no cache in this stage
    assert mask.shape[-1] == len(expected)
    assert (mask == np.asarray(expected)).all()


def test_the_primitive_mask_leaves_only_none_without_an_aim_point() -> None:
    aim = jnp.asarray([AIM_NONE, 1, AIM_GOAL, AIM_MOVE])
    mask = np.asarray(primitive_mask(aim))
    assert mask.shape == (4, PRIMITIVES)
    assert mask[0].tolist() == [True] + [False] * (PRIMITIVES - 1)
    assert mask[1:].all()


@pytest.mark.parametrize(
    ("ammo", "capacity", "mags", "can_reload"),
    [
        (29.0, 30.0, 2, True),
        (30.0, 30.0, 2, False),
        (29.0, 30.0, 0, False),
        (0.0, 30.0, 1, True),
        (31.0, 30.0, 1, False),
    ],
)
def test_the_reload_mask_removes_a_full_gun_and_a_missing_magazine(
    ammo: float, capacity: float, mags: int, can_reload: bool
) -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    obs = obs._replace(
        ammo=jnp.full(shape, ammo), magazine_capacity=jnp.full(shape, capacity), magazines=jnp.full(shape, mags)
    )
    mask = np.asarray(head_masks(obs)["reload"])
    assert (mask[..., 0]).all()
    assert (mask[..., 1] == can_reload).all()


def test_the_throw_mask_needs_a_held_kind_and_a_target_the_table_reaches() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    kinds = np.zeros((*shape, len(ALL_KINDS)), np.int32)
    none = np.asarray(head_masks(obs._replace(explosives_held=jnp.asarray(kinds)))["throw"])
    assert none[..., 0].all()
    assert not none[..., 1:].any()
    kinds[..., 1] = 2  # smoke only
    features = np.asarray(obs.area_features).copy()
    col = FEATURES.index("throw_reach")
    features[..., col] = 0.0
    features[..., 2, col] = 1.0  # only row 2 is reached
    known = jnp.zeros(np.asarray(obs.enemy_known).shape, jnp.bool_)
    held = obs._replace(explosives_held=jnp.asarray(kinds), area_features=jnp.asarray(features), enemy_known=known)
    mask = np.asarray(head_masks(held)["throw"])[..., 1:].reshape(*shape, len(THROW_KINDS), THROW_TARGETS)
    allowed = np.zeros((*shape, len(THROW_KINDS), THROW_TARGETS), bool)
    allowed[..., 1, SLOTS + 2] = True  # smoke at the nearby row 2
    assert (mask == allowed).all()


def test_the_throw_head_has_a_choice_for_each_kind_and_target() -> None:
    # The enemy slots, the nearby areas and the cache.
    assert HEAD_SIZES["throw"] == 1 + len(THROW_KINDS) * (SLOTS + NEARBY + 1)


def test_a_launcher_shot_needs_a_round_and_a_target_but_no_throw_table() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    held = np.zeros((*shape, len(ALL_KINDS)), np.int32)
    held[..., KINDS.index("launcher")] = 1
    features = np.asarray(obs.area_features).copy()
    features[..., FEATURES.index("throw_reach")] = 0.0  # no hand throw reaches anywhere
    known = jnp.zeros(np.asarray(obs.enemy_known).shape, jnp.bool_)
    probe = obs._replace(
        explosives_held=jnp.asarray(held),
        area_features=jnp.asarray(features),
        enemy_known=known,
    )
    mask = np.asarray(head_masks(probe)["throw"])[..., 1:].reshape(*shape, len(THROW_KINDS), THROW_TARGETS)
    shot = mask[..., LAUNCHER_KIND_INDEX, :]
    assert not mask[..., :LAUNCHER_KIND_INDEX, :].any()
    assert shot[..., SLOTS:].any(axis=-1).all()  # the nearby rows that exist
    assert not shot[..., :SLOTS].any()  # an enemy slot nobody holds
    known_all = probe._replace(enemy_known=jnp.ones(np.asarray(obs.enemy_known).shape, jnp.bool_))
    mask = np.asarray(head_masks(known_all)["throw"])[..., 1:].reshape(*shape, len(THROW_KINDS), THROW_TARGETS)
    assert mask[..., LAUNCHER_KIND_INDEX, :SLOTS].any(axis=-1).all()  # an enemy slot that is known
    none = held * 0
    assert not np.asarray(head_masks(probe._replace(explosives_held=jnp.asarray(none)))["throw"])[..., 1:].any()


def test_a_launcher_choice_orders_a_launcher_shot_at_the_area_of_its_target() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    code = 1 + LAUNCHER_KIND_INDEX * THROW_TARGETS + SLOTS + 2
    orders = orders_from_choices(obs, _choices(shape, throw=code), jnp.zeros(shape, jnp.int32))
    assert (np.asarray(orders.throw_kind) == KINDS.index("launcher")).all()
    assert (np.asarray(orders.throw_area) == np.asarray(obs.area_ids)[..., 2]).all()
    skills = _with_intent(obs, throw_kind=jnp.full(shape, 2, jnp.int32), throw_area=jnp.asarray(obs.area_ids)[..., 2])
    # The skills' launcher shot is a launcher choice; an enemy slot may share the area, so compare what it orders.
    chosen = scripted_choices(skills)
    assert ((np.asarray(chosen.throw) - 1) // THROW_TARGETS == LAUNCHER_KIND_INDEX).all()
    again = orders_from_choices(obs, chosen, jnp.zeros(shape, jnp.int32))
    assert (np.asarray(again.throw_kind) == KINDS.index("launcher")).all()
    assert (np.asarray(again.throw_area) == np.asarray(obs.area_ids)[..., 2]).all()


def test_the_choices_map_to_level_0_intents() -> None:
    env = _env()
    obs = _obs(env)
    shape = np.asarray(obs.alive).shape
    orders = orders_from_choices(
        obs, _choices(shape, speed=0, stance=1, fire=1, reload=1, primitive=4, aim=AIM_MOVE), jnp.ones(shape, jnp.int32)
    )
    assert (np.asarray(orders.speed) == np.float32(WALK_SPEED)).all()
    assert np.asarray(orders.crouch).all()
    assert np.asarray(orders.fire).all()
    assert np.asarray(orders.reload).all()
    assert (np.asarray(orders.primitive) == 2).all()  # strafe? primitive 4 = 1 + 3: peek to the right
    assert (np.asarray(orders.primitive_side) == 1).all()
    assert np.asarray(orders.has_aim_point).all()
    rest = orders_from_choices(obs, _choices(shape, speed=1), jnp.zeros(shape, jnp.int32))
    assert (np.asarray(rest.speed) == np.float32(RUN_SPEED)).all()
    assert (np.asarray(rest.primitive) == NO_PRIMITIVE).all()
    assert not np.asarray(rest.has_aim_point).any()
    assert (np.asarray(rest.throw_kind) == -1).all()


def test_the_speed_head_opens_every_gait_and_a_sprint_order_drops_fire() -> None:
    env = _env()
    obs = _obs(env)
    shape = np.asarray(obs.alive).shape
    assert np.asarray(head_masks(obs)["speed"]).all()
    orders = orders_from_choices(obs, _choices(shape, speed=SPRINT, fire=1), jnp.zeros(shape, jnp.int32))
    assert (np.asarray(orders.speed) == np.float32(SPRINT_SPEED)).all()
    assert not np.asarray(orders.fire).any()
    run = orders_from_choices(obs, _choices(shape, speed=RUN, fire=1), jnp.zeros(shape, jnp.int32))
    assert np.asarray(run.fire).all()


def test_a_throw_choice_names_the_kind_and_the_area_of_its_row() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    # smoke (second kind) at the third nearby row
    code = 1 + 1 * THROW_TARGETS + SLOTS + 2
    orders = orders_from_choices(obs, _choices(shape, throw=code), jnp.zeros(shape, jnp.int32))
    assert (np.asarray(orders.throw_kind) == 1).all()
    assert (np.asarray(orders.throw_area) == np.asarray(obs.area_ids)[..., 2]).all()


def test_sampled_choices_never_fall_on_a_masked_choice() -> None:
    env = _env()
    obs = _obs(env)
    net = AreaNet(action_heads=True, urgency=True)
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs))
    out: Any = net.apply(params, obs.area_features, obs.area_mask, flat_input(obs))
    logits = out[2]
    masks = head_masks(obs)
    for seed in range(20):
        c = choose(obs, logits, jax.random.PRNGKey(seed))
        for name, mask in masks.items():
            picked = np.asarray(getattr(c, name))
            assert np.take_along_axis(np.asarray(mask), picked[..., None], axis=-1).all()
        allowed = np.asarray(primitive_mask(c.aim))
        assert np.take_along_axis(allowed, np.asarray(c.primitive)[..., None], axis=-1).all()
        held = np.asarray(hold_mask(c.primitive))
        assert np.take_along_axis(held, np.asarray(c.primitive_hold)[..., None], axis=-1).all()
        fired = np.asarray(fire_mask(masks["fire"], c.speed))
        assert np.take_along_axis(fired, np.asarray(c.fire)[..., None], axis=-1).all()


def test_a_sampled_sprint_never_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    from mapgen.sim import level1heads  # noqa: PLC0415

    obs = _obs()
    shape = np.asarray(obs.alive).shape
    real = level1heads.head_masks

    def open_sprint(o: Observation) -> dict[str, Any]:
        masks = real(o)
        return {**masks, "speed": jnp.ones_like(masks["speed"])}

    monkeypatch.setattr(level1heads, "head_masks", open_sprint)
    logits = _zero_logits(shape)
    sprints = 0
    for seed in range(30):
        c = choose(obs, logits, jax.random.PRNGKey(seed))
        sprint = np.asarray(c.speed) == SPRINT
        sprints += int(sprint.sum())
        assert not np.asarray(c.fire)[sprint].any()
    assert sprints > 0


def test_the_net_has_a_head_for_each_choice_and_none_with_the_switch_off() -> None:
    obs = _obs()
    flat = jnp.concatenate([flat_input(obs), jnp.zeros((*np.shape(obs.alive), level1guns.TAIL))], axis=-1)
    net = AreaNet(action_heads=True, urgency=True, pickup=True, switch=True, guns=True, gun_orders=True)
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat)
    out: Any = net.apply(params, obs.area_features, obs.area_mask, flat)
    logits = out[2]
    assert {k: v.shape[-1] for k, v in logits.items()} == HEAD_SIZES
    plain = AreaNet(action_heads=True)
    plain_out: Any = plain.apply(
        plain.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat),
        obs.area_features,
        obs.area_mask,
        flat,
    )
    assert "urgency" not in plain_out[2]
    assert "pickup" not in plain_out[2]
    assert "switch" not in plain_out[2]
    assert "fire_mode" not in plain_out[2]
    assert not {"bipod", "siderail", "night_vision", "charge", "sights"} & set(plain_out[2])


def test_the_learned_policy_sends_orders_that_the_environment_takes() -> None:
    env = _env()
    obs = _obs(env)
    net = AreaNet(action_heads=True)
    params = net.init(jax.random.PRNGKey(0), obs.area_features, obs.area_mask, flat_input(obs))
    action = LearnedLevel1Policy(params, net)(obs)
    assert action.orders is not None
    env.step(action)


def test_orders_reach_level_0_and_replace_the_skills_intents() -> None:
    seen: list[Any] = []

    def level0(intents: IntentArrays) -> TeamOrders:
        jax.debug.callback(
            lambda c, r: seen.append((np.asarray(c).copy(), np.asarray(r).copy())), intents.crouch, intents.reload
        )
        return scripted_commands(intents)

    env = Level1Env(
        _region_map(), _config(0, heads=True, area_rows=ROWS), 3, explosive_tables=_tables(), commands=level0
    )
    obs = _obs(env)
    shape = np.asarray(obs.alive).shape
    action = _goto(env, 0)
    orders = orders_from_choices(obs, _choices(shape, stance=1, reload=1), jnp.zeros(shape, jnp.int32))
    env.step(action._replace(orders=orders))
    crouch, reload = seen[-1]
    assert crouch.all()
    assert reload.all()


def test_the_switch_decides_whether_an_action_carries_orders() -> None:
    off, on = _env(heads=False), _env()
    orders = no_action(on.learners, heads=True).orders
    rounds = on.config.rounds
    shaped = jax.tree.map(lambda x: jnp.broadcast_to(x, (rounds, *x.shape)), orders)
    with pytest.raises(Level1EnvError):
        off.set_action(_goto(off, 0)._replace(orders=shaped))
    with pytest.raises(Level1EnvError):
        on.set_action(_goto(on, 0))
    assert len(jax.tree.leaves(no_action(2))) == 4
    assert len(jax.tree.leaves(no_action(2, heads=True))) == 4 + len(jax.tree.leaves(orders))


def _with_intent(obs: Observation, **fields: Any) -> Observation:
    """`obs` with the skills' last intent set as given (and no aim slot unless `aim_slot` is given)."""
    rounds, learners = np.asarray(obs.alive).shape
    base = jax.tree.map(lambda x: jnp.broadcast_to(x, (rounds, *x.shape)), idle_intents(learners))
    slot = fields.pop("aim_slot", -1)
    return obs._replace(
        skill_intent=base._replace(**fields), skill_aim_slot=jnp.full((rounds, learners), slot, jnp.int32)
    )


def test_the_scripted_choices_are_the_skills_intents_written_in_the_heads() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    full = {
        k: jnp.full(shape, v) for k, v in {"crouch": True, "fire": True, "primitive": PEEK, "primitive_side": 1}.items()
    }
    c = scripted_choices(_with_intent(obs, speed=jnp.full(shape, WALK_SPEED, jnp.float32), aim_slot=2, **full))
    assert (np.asarray(c.speed) == 0).all()
    assert (np.asarray(c.stance) == 1).all()
    assert (np.asarray(c.fire) == 1).all()
    assert (np.asarray(c.aim) == 3).all()  # enemy slot 2
    assert (np.asarray(c.primitive) == 1 + 2 * (PEEK - 1) + 1).all()
    assert (np.asarray(c.throw) == 0).all()
    assert (np.asarray(c.urgency) == 1).all()
    idle = scripted_choices(_with_intent(obs, speed=jnp.full(shape, RUN_SPEED, jnp.float32)))
    assert (np.asarray(idle.speed) == RUN).all()
    assert (np.asarray(idle.stance) == 0).all()
    assert (np.asarray(idle.fire) == 0).all()
    assert (np.asarray(idle.aim) == AIM_NONE).all()
    assert (np.asarray(idle.primitive) == 0).all()


def test_a_throw_intent_of_the_skills_is_the_matching_throw_choice() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    area = np.asarray(obs.area_ids)[..., 3]
    thrown = _with_intent(obs, throw_kind=jnp.full(shape, 3, jnp.int32), throw_area=jnp.asarray(area))
    code = np.asarray(scripted_choices(thrown).throw)
    assert (code == 1 + 2 * THROW_TARGETS + SLOTS + 3).all()  # flash at the nearby row 3


def test_the_scripted_policy_plays_the_same_with_the_heads_on_and_off() -> None:
    def positions(heads: bool) -> Any:
        env = _env(heads=heads)
        env.play(ScriptedLevel1Policy(env), seconds=2.0)
        return np.asarray(env.batch.positions)

    np.testing.assert_allclose(positions(True), positions(False), rtol=1e-6, atol=1e-4)


def test_a_bot_holding_a_grenade_has_a_throw_choice_open_in_the_real_environment() -> None:
    env = _env()
    obs = _obs(env)
    held = np.asarray(obs.explosives_held)
    assert (held[..., 0] > 0).all()  # the stage gives each learner a grenade
    reach = np.asarray(obs.area_features)[..., FEATURES.index("throw_reach")]
    assert (reach[np.asarray(obs.area_mask)] > 0.5).any()
    frag = np.asarray(head_masks(obs)["throw"])[..., 1 : 1 + THROW_TARGETS]
    assert frag.any(axis=-1).all()


def test_an_aim_point_at_an_enemy_slot_lands_on_the_enemy() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    where = np.asarray(obs.enemy_position)[..., :1, :]  # relative to the bot
    offset = np.asarray([40.0, -25.0, 10.0], np.float32)
    far = obs._replace(
        enemy_position=jnp.asarray(where),
        enemy_known=jnp.ones(np.asarray(where).shape[:-1], jnp.bool_),
        area_offset=jnp.broadcast_to(jnp.asarray(offset), (*shape, 3)),
    )
    orders = orders_from_choices(far, _choices(shape, aim=1), jnp.zeros(shape, jnp.int32))
    expected = np.asarray(obs.position) + where[..., 0, :]
    np.testing.assert_allclose(np.asarray(orders.aim_point), expected, atol=1e-3)


def test_the_area_rows_and_the_enemy_slots_share_the_bot_as_their_origin() -> None:
    env = _env()
    env.play(ScriptedLevel1Policy(env), seconds=0.5)
    obs = env.observation()
    centre = np.asarray(row_points(obs))[..., 0, :]  # the bot's own area, from the bot
    np.testing.assert_allclose(centre, -np.asarray(obs.area_offset), atol=1e-3)
    assert (np.abs(np.asarray(obs.area_offset)).max(axis=-1) > 1.0).any()  # a bot off its area's centre


def _zero_logits(shape: tuple[int, ...]) -> dict[str, Any]:
    return {n: jnp.zeros((*shape, k), jnp.float32) for n, k in HEAD_SIZES.items()}


def test_fire_is_masked_when_the_speed_head_chose_sprint() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    logits = _zero_logits(shape)
    sprint = np.asarray(head_logits(obs, logits, {"speed": jnp.full(shape, SPRINT)})["fire"])
    run = np.asarray(head_logits(obs, logits, {"speed": jnp.full(shape, RUN)})["fire"])
    assert (sprint[..., 1] == MASKED_LOGIT).all()
    assert (sprint[..., 0] == 0).all()
    assert (run == 0).all()


def test_the_loss_scores_fire_under_a_sprint_as_impossible_and_the_hold_by_its_primitive() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    logits = _zero_logits(shape)
    mask = pack_masks(head_masks(obs))
    fires = heads_terms(logits, pack_choices(_choices(shape, speed=SPRINT, fire=1)), mask).nll["fire"]
    quiet = heads_terms(logits, pack_choices(_choices(shape, speed=SPRINT, fire=0)), mask).nll["fire"]
    assert (np.asarray(fires) > 1e6).all()
    assert np.allclose(np.asarray(quiet), 0.0)
    held = heads_terms(logits, pack_choices(_choices(shape, aim=AIM_MOVE, primitive=1, primitive_hold=3)), mask)
    assert np.allclose(np.asarray(held.nll["primitive_hold"]), np.log(len(HOLD_SECONDS)), atol=1e-4)
    none = heads_terms(logits, pack_choices(_choices(shape, primitive=0, primitive_hold=3)), mask)
    assert (np.asarray(none.nll["primitive_hold"]) > 1e6).all()


def test_the_hold_head_is_free_only_with_a_primitive_and_gives_the_hold_seconds() -> None:
    primitive = jnp.asarray([[0, 1, 6]])
    allowed = np.asarray(hold_mask(primitive))
    assert allowed[0, 0].tolist() == [True, False, False, False]
    assert allowed[0, 1].all()
    assert allowed[0, 2].all()
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    for k, seconds in enumerate((0.4, 1.0, 2.0, 4.0)):
        orders = orders_from_choices(obs, _choices(shape, primitive_hold=k), jnp.zeros(shape, jnp.int32))
        assert (np.asarray(orders.primitive_hold) == np.float32(seconds)).all()


def test_the_fire_mask_keeps_the_hold_fire_choice_under_every_speed() -> None:
    both = jnp.ones((1, 1, 2), jnp.bool_)
    assert np.asarray(fire_mask(both, jnp.asarray([[RUN]]))).all()
    assert np.asarray(fire_mask(both, jnp.asarray([[SPRINT]]))).tolist() == [[[True, False]]]


def test_fire_is_masked_for_a_round_not_in_play_and_a_weapon_lower_zone_and_for_nothing_shorter() -> None:
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    ones, zeros = jnp.ones(shape, jnp.bool_), jnp.zeros(shape, jnp.bool_)
    base = obs._replace(round_in_play=ones, in_weapon_lower_zone=zeros, weapon_lowered=ones)
    assert np.asarray(head_masks(base)["fire"]).all()
    assert not np.asarray(head_masks(base._replace(round_in_play=zeros))["fire"])[..., 1].any()
    assert not np.asarray(head_masks(base._replace(in_weapon_lower_zone=ones))["fire"])[..., 1].any()


def test_a_pickup_choice_needs_a_known_item() -> None:
    known = jnp.asarray([[[True, False, True]]])
    assert np.asarray(pickup_mask(known)).tolist() == [[[True, True, False, True]]]


def test_the_heads_are_chosen_in_the_order_the_masks_need() -> None:
    assert CHOICE_ORDER[:8] == ("speed", "stance", "aim", "fire", "primitive", "primitive_hold", "reload", "throw")
    obs = _obs()
    shape = np.asarray(obs.alive).shape
    logits = _zero_logits(shape)
    for name in ("primitive", "primitive_hold"):
        logits[name] = jnp.zeros_like(logits[name]).at[..., -1].set(5.0)
    logits["aim"] = jnp.zeros_like(logits["aim"]).at[..., AIM_NONE].set(5.0)
    c = choose(obs, logits)
    assert (np.asarray(c.primitive) == 0).all()
    assert (np.asarray(c.primitive_hold) == 0).all()


def _second_gun_env(monkeypatch: pytest.MonkeyPatch, *, plugged: bool = False) -> Level1Env:
    """An env whose bots carry a second gun; `plugged`: the learners play a level 0 that takes orders."""
    stand_in_secondary(monkeypatch)
    config = _config(1, heads=True, area_rows=ROWS, secondary_gun=True)
    return Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=_plug("scripted") if plugged else None,
        hull_field=_fixture_field() if plugged else None,
    )


def _engagement(env: Level1Env) -> JaxEngagement:
    return next(h for h in env.batch.hooks if isinstance(h, JaxEngagement))


@pytest.mark.parametrize("plugged", [False, True])
def test_a_switch_order_puts_the_secondary_in_hand_and_holds_fire_for_the_switch_time(
    monkeypatch: pytest.MonkeyPatch, *, plugged: bool
) -> None:
    env = _second_gun_env(monkeypatch, plugged=plugged)
    obs = _obs(env)
    shape = np.asarray(obs.alive).shape
    learners = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    asked = np.zeros(shape, np.int32)
    # The row that shows the second place of the learner's gun list.
    asked[:, 0] = 1 + (np.asarray(obs.gun_place)[:, 0] == 1).argmax(axis=-1)
    choices = _choices(shape)._replace(switch=jnp.asarray(asked))
    orders = orders_from_choices(obs, choices, jnp.zeros(shape, jnp.int32))
    assert np.asarray(orders.switch_to).tolist() == [[1, *[-1] * (shape[1] - 1)]] * shape[0]
    hook = _engagement(env)
    tables = hook._guns
    assert tables is not None
    before = _gun_state(env)
    # The switch time comes from the engagement's own rule, so it holds whatever the holster and draw times are.
    expected = np.asarray(
        switch_seconds(
            agent_tables(tables, jnp.asarray(before["kit"])),
            agent_tables(tables, jnp.asarray(before["list_kit"][..., 1])),
            racked=jnp.asarray(before["list_racked"][..., 1]),
        )
    )[:, learners[0]]
    assert (expected > TICK).all()
    none_asked = orders_from_choices(obs, _choices(shape), jnp.zeros(shape, jnp.int32))
    first, second = before["kit"][:, learners[0]], before["list_kit"][:, learners[0], 1]
    wait = np.full(len(first), np.nan)
    # An order reaches a level 0 a step late in some rounds, so each round is read in the tick of its switch.
    for step in range(3):
        env.step(_goto(env, 0)._replace(orders=orders if step == 0 else none_asked))
        after = _gun_state(env)
        swapped = np.isnan(wait) & (after["kit"][:, learners[0]] == second)
        wait[swapped] = after["wait"][swapped, learners[0]]
    # One tick of the switch has passed: the secondary fires no sooner than the rest of the switch time.
    np.testing.assert_allclose(wait, expected - TICK, atol=1e-5)
    assert (after["kit"][:, learners[0]] == second).all()
    assert (after["list_kit"][:, learners[0], 0] == first).all()
    # The learner not asked keeps its primary.
    assert (after["kit"][:, learners[1]] == before["kit"][:, learners[1]]).all()
    assert (after["shots"][:, learners[0]] == 0).all()


def test_the_switch_mask_leaves_only_the_guns_that_are_put_away(monkeypatch: pytest.MonkeyPatch) -> None:
    without = np.asarray(head_masks(_first_observation())["switch"])
    assert without[..., 0].all()
    assert not without[..., 1:].any()
    obs = _obs(_second_gun_env(monkeypatch))
    mask = np.asarray(head_masks(obs)["switch"])
    assert mask[..., 0].all()
    # The class kit has two guns, and the first one is in hand.
    assert (mask[..., 1:] == (np.asarray(obs.gun_place) == 1)).all()


def test_a_bot_lies_down_only_with_a_level_0_and_not_in_a_sprint_or_a_primitive() -> None:
    obs = _first_observation()
    shape = np.asarray(obs.alive).shape
    assert np.asarray(head_masks(obs)["stance"])[0, 0].tolist() == [True, True, False]
    able = obs._replace(can_prone=jnp.ones(shape, bool))
    mask = head_masks(able)["stance"]
    assert np.asarray(mask).all()
    assert np.asarray(stance_mask(mask, jnp.full(shape, RUN))).all()
    assert np.asarray(stance_mask(mask, jnp.full(shape, SPRINT)))[0, 0].tolist() == [True, True, False]
    aim = jnp.full(shape, AIM_MOVE)
    assert np.asarray(primitive_mask(aim, jnp.full(shape, 1))).all()
    assert not np.asarray(primitive_mask(aim, jnp.full(shape, PRONE)))[..., 1:].any()
    # The scores that a sampler and a loss use hold the same rules.
    logits = {name: jnp.zeros((*shape, size)) for name, size in HEAD_SIZES.items()}
    logits["stance"] = logits["stance"].at[..., PRONE].set(5.0)
    logits["primitive"] = logits["primitive"].at[..., 1].set(5.0)
    lying = choose(able, {**logits, "speed": logits["speed"].at[..., RUN].set(5.0)})
    assert (np.asarray(lying.stance) == PRONE).all()
    assert (np.asarray(lying.primitive) == 0).all()
    fast = choose(able, {**logits, "speed": logits["speed"].at[..., SPRINT].set(5.0)})
    assert (np.asarray(fast.stance) != PRONE).all()
    packed = pack_masks(head_masks(able))
    for wrong in (
        _choices(shape, stance=PRONE, speed=SPRINT),
        _choices(shape, stance=PRONE, aim=AIM_MOVE, primitive=1),
    ):
        assert (np.asarray(heads_terms(logits, pack_choices(wrong), packed).log_prob) < -1e8).all()


@pytest.mark.parametrize("plugged", [False, True])
def test_a_prone_order_lays_the_bot_down_and_level_1_reads_it(*, plugged: bool) -> None:
    config = _config(1, heads=True, area_rows=ROWS, level0_state=True, contract=True, order_latency=0.0)
    env = Level1Env(
        _region_map(),
        config,
        3,
        explosive_tables=_tables(),
        level0=_plug("scripted") if plugged else None,
        hull_field=_fixture_field() if plugged else None,
    )
    obs = _obs(env)
    shape = np.asarray(obs.alive).shape
    assert (np.asarray(obs.can_prone) == plugged).all()
    asked = np.zeros(shape, np.int32)
    asked[:, 0] = PRONE
    orders = orders_from_choices(obs, _choices(shape)._replace(stance=jnp.asarray(asked)), jnp.zeros(shape, jnp.int32))
    for _ in range(3):
        env.step(_goto(env, 0)._replace(orders=orders))
    seen = env.observation()
    assert (np.asarray(seen.own_prone) == (plugged & (asked == PRONE))).all()
    assert not np.asarray(seen.own_crouch).any()


def test_the_fire_mode_and_the_bipod_are_ordered_only_with_a_gun_that_has_them() -> None:
    obs = _first_observation()
    shape = np.asarray(obs.alive).shape
    masks = head_masks(obs)
    # With no level 0 that carries them out, only the weapon's own mode and a folded bipod.
    assert not np.asarray(masks["fire_mode"])[..., 1:].any()
    assert not np.asarray(masks["bipod"])[..., 1].any()
    burst = jnp.broadcast_to(jnp.array([True, False, True]), (*shape, 3))
    armed = head_masks(obs._replace(gun_modes=burst, has_bipod=jnp.ones(shape, bool)))
    assert np.asarray(armed["fire_mode"])[0, 0].tolist() == [True, False, True]
    assert np.asarray(armed["bipod"]).all()
    asked = _choices(shape)._replace(fire_mode=jnp.full(shape, 2), bipod=jnp.ones(shape, jnp.int32))
    orders = orders_from_choices(obs, asked, jnp.zeros(shape, jnp.int32))
    assert (np.asarray(orders.fire_mode) == FIRE_BURST).all()
    assert np.asarray(orders.bipod).all()


def test_a_bot_with_sights_raises_them_by_its_own_choice_and_any_other_by_the_rule() -> None:
    obs = _first_observation()
    shape = np.asarray(obs.alive).shape
    assert not np.asarray(head_masks(obs)["sights"])[..., 1].any()
    has = obs._replace(has_sights=jnp.ones(shape, bool))
    assert np.asarray(head_masks(has)["sights"]).all()
    row = jnp.zeros(shape, jnp.int32)
    held = idle_intents(shape[-1])
    # Each order fires, which raises the sights by the rule.
    for seen, choice, up in ((has, 0, False), (has, 1, True), (obs, 0, True)):
        asked = _choices(shape)._replace(fire=jnp.ones(shape, jnp.int32), sights=jnp.full(shape, choice))
        orders = orders_from_choices(seen, asked, row)._replace(aim_agent=jnp.full(shape, -1))
        assert (
            np.asarray(jax.vmap(_with_orders, (None, 0))(held, orders).sights).tolist() == np.full(shape, up).tolist()
        )


def test_the_light_heads_open_only_for_what_the_bot_has() -> None:
    obs = _first_observation()
    shape = np.asarray(obs.alive).shape
    for has, open_heads in ((None, set()), ("has_laser", {"siderail"}), ("has_goggles", {"night_vision"})):
        lights = np.zeros((*shape, len(OWN_FIELDS)), np.float32)
        if has is not None:
            lights[..., OWN_FIELDS.index(has)] = 1.0
        masks = head_masks(obs._replace(own_lights=jnp.asarray(lights)))
        assert {n for n in ("siderail", "night_vision") if np.asarray(masks[n])[..., 1].any()} == open_heads


def test_an_order_of_level_1_switches_the_light_and_the_goggles_until_the_next_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def with_lights(*args: Any, **kwargs: Any) -> list[Any]:
        return [replace(gun, flashlight=True) for gun in kit_guns(*args, **kwargs)]

    # The fixed class kits have no light on any gun.
    monkeypatch.setattr("mapgen.sim.level1env.kit_guns", with_lights)
    env = _env(contract=True, combat=True)
    env.batch.state["night_vision_gear"] = np.ones_like(np.asarray(env.batch.state["night_vision_gear"]))
    env.play(None, seconds=0.3)
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    still = no_action(env.learners)
    action = Action(*(jnp.broadcast_to(x, (env.config.rounds, *x.shape)) for x in still if x is not None))
    mine = env.batch.team == LEARNER_TEAM

    def on(**asked: int) -> tuple[bool, bool, float, float]:
        orders = orders_from_choices(obs, _choices(shape, **asked), jnp.zeros(shape, jnp.int32))
        env.step(action._replace(orders=orders))
        env.step()  # no new decision: the switches stay
        # What shines, not only what was ordered.
        light = np.asarray(env.batch.state["siderail_on"])
        goggles = np.asarray(env.batch.state["night_vision_order"])
        assert not light[:, ~mine].any()
        assert not goggles[:, ~mine].any()
        own = np.asarray(env.observation().own_lights)
        lit, worn = (float(own[..., OWN_FIELDS.index(name)].mean()) for name in ("siderail_on", "goggles_on"))
        return bool(light[:, mine].all()), bool(goggles[:, mine].all()), lit, worn

    assert on(siderail=1, night_vision=1) == (True, True, 1.0, 1.0)
    assert on(siderail=1) == (True, False, 1.0, 0.0)
    assert on() == (False, False, 0.0, 0.0)


def test_a_choice_of_level_1_kills_the_bot_itself() -> None:
    env = _env(contract=True, combat=True)
    env.play(None, seconds=0.3)
    obs = env.observation()
    shape = np.asarray(obs.alive).shape
    assert np.asarray(head_masks(obs)["suicide"]).all()
    assert not np.asarray(scripted_choices(obs).suicide).any()
    still = no_action(env.learners)
    action = Action(*(jnp.broadcast_to(x, (env.config.rounds, *x.shape)) for x in still if x is not None))
    first = np.zeros(shape, np.int32)
    first[:, 0] = 1
    choices = _choices(shape)._replace(suicide=jnp.asarray(first))
    env.step(action._replace(orders=orders_from_choices(obs, choices, jnp.zeros(shape, jnp.int32))))
    mine = np.flatnonzero(env.batch.team == LEARNER_TEAM)
    assert not np.asarray(env.batch.state["alive"])[:, mine[0]].any()
    assert np.asarray(env.batch.state["alive"])[:, mine[1:]].all()


def test_a_charge_is_thrown_where_its_own_reach_goes_and_set_off_only_while_it_lies() -> None:
    obs = _first_observation()
    shape = np.asarray(obs.alive).shape
    features = np.array(obs.area_features)
    features[..., FEATURES.index("throw_reach")] = 0.0  # no grenade gets anywhere
    held = np.ones(np.asarray(obs.explosives_held).shape, np.int32)
    # Frags and charges are on, so the observation has the reach of a bundle and what belongs to a charge: taken out
    # here, and put back below.
    assert obs.bundle_reach is not None
    assert obs.charge_reach is not None
    obs = obs._replace(area_features=jnp.asarray(features), explosives_held=jnp.asarray(held), bundle_reach=None)
    obs = obs._replace(charge_reach=None, own_charge=None, own_plant=None)
    first = 1 + CHARGE_KIND_INDEX * THROW_TARGETS
    nearby = slice(first + SLOTS, first + SLOTS + NEARBY)
    reach = np.zeros((*shape, ROWS + 1), bool)  # the last column is the weapon cache
    reach[..., 1] = reach[..., -1] = True
    masks = head_masks(
        obs._replace(
            charge_reach=jnp.asarray(reach),
            cache_stands=jnp.ones(shape[0], jnp.bool_),
            own_charge=jnp.asarray([[True, False]] * shape[0]),
            own_plant=jnp.asarray([[False, True]] * shape[0]),
        )
    )
    assert np.flatnonzero(np.asarray(masks["throw"])[0, 0, nearby]).tolist() == [1]
    assert np.asarray(masks["throw"])[..., first + THROW_CACHE].all()
    # Nothing, set it off, plant one, take it back: the first bot's charge lies, the second stands at a surface.
    assert np.asarray(masks["charge"])[0].tolist() == [[True, True, False, True], [True, False, True, False]]
    # A bundle has its own reach too, and the reach of a charge says nothing about it.
    bundle = np.asarray(head_masks(obs._replace(bundle_reach=jnp.asarray(reach)))["throw"])
    start = 1 + BUNDLE_KIND_INDEX * THROW_TARGETS
    assert np.flatnonzero(bundle[0, 0, start + SLOTS : start + SLOTS + NEARBY]).tolist() == [1]
    assert not np.asarray(masks["throw"])[..., start : start + THROW_TARGETS].any()
    without = head_masks(obs)
    assert not np.asarray(without["throw"])[..., first:].any()
    assert not np.asarray(without["charge"])[..., 1:].any()
    orders = orders_from_choices(obs, _choices(shape, charge=1, throw=nearby.start + 1), jnp.zeros(shape, jnp.int32))
    assert np.asarray(orders.detonate).all()
    assert not np.asarray(orders.plant | orders.take_back).any()
    assert (np.asarray(orders.throw_kind) == KINDS.index("c4")).all()


def _with_charges(own_hold: bool) -> Level1Env:
    config = _config(0, heads=True, area_rows=ROWS, charge_hold=own_hold)
    on = replace(config.stage.features.explosives, c4=True)
    config = replace(config, stage=replace(config.stage, features=replace(config.stage.features, explosives=on)))
    return Level1Env(_region_map(), config, 3, explosive_tables=_tables())


@pytest.mark.parametrize("hold", [True, False])
def test_an_order_of_level_1_sets_its_charge_off_and_the_training_holds_it_near_the_bot(hold: bool) -> None:
    env = _with_charges(hold)
    env.play(None, seconds=0.5)
    learner = int(env._players[0])
    own = env.batch.hook_state[env.batch.hooks.index(env._explosives)]
    spot = np.asarray(env.batch.positions)[:, learner] + np.asarray([300.0, 0.0, 0.0])
    own["charge_state"][:, learner] = LYING
    own["charge_at"][:, learner] = spot
    own["charge_area"][:, learner] = np.asarray(env.batch.state["area_index"])[:, learner]
    obs = env.observation()
    assert np.asarray(obs.own_charge)[:, 0].all()
    np.testing.assert_allclose(np.asarray(obs.own_charge_position)[:, 0], [[300.0, 0.0, 0.0]] * 2, atol=1e-3)
    choices = scripted_choices(obs)._replace(charge=jnp.ones(np.asarray(obs.alive).shape, jnp.int32))
    action = ScriptedLevel1Policy(env)(obs)
    env.step(action._replace(orders=orders_from_choices(obs, choices, jnp.asarray(action.area))))
    after = np.asarray(env.batch.hook_state[env.batch.hooks.index(env._explosives)]["charge_state"])[:, learner]
    assert (after == (LYING if hold else SET_OFF)).all()


@pytest.mark.parametrize("kind", [FIRE, INCENDIARY])
def test_a_bot_that_carries_only_a_fire_grenade_can_throw_it_and_it_burns_at_the_chosen_place(kind: int) -> None:
    config = _config(0, heads=True, area_rows=ROWS, scripted_fire=False, kit=((ALL_KINDS[kind], 1),))
    on = replace(config.stage.features, explosives=ExplosiveFeatures(fire=True, fuse_timing=True))
    config = replace(config, stage=replace(config.stage, features=on), episode_seconds=20.0)
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables_with_a_floor())
    env.play(None, seconds=0.5)
    obs = env.observation()
    mask = np.asarray(head_masks(obs)["throw"])[..., 1:].reshape(*obs.alive.shape, len(THROW_KINDS), THROW_TARGETS)
    row = THROW_KINDS.index(kind)
    assert not np.delete(mask, row, axis=2).any(), "it holds nothing else"
    assert not np.asarray(head_masks(obs._replace(molotov_reach=None, incendiary_reach=None))["throw"])[..., 1:].any()
    # The first nearby area within its reach that is not the bot's own.
    target = SLOTS + 1 + int(np.argmax(mask[0, 0, row, SLOTS + 1 : SLOTS + NEARBY]))
    assert mask[0, 0, row, target]
    choices = scripted_choices(obs)
    code = np.zeros(obs.alive.shape, np.int32)
    code[0, 0] = 1 + row * THROW_TARGETS + target
    action = ScriptedLevel1Policy(env)(obs)
    orders = orders_from_choices(obs, choices._replace(throw=jnp.asarray(code)), jnp.asarray(action.area))
    area = int(np.asarray(orders.throw_area)[0, 0])
    assert int(np.asarray(orders.throw_kind)[0, 0]) == kind
    env.step(action._replace(orders=orders))
    burnt = False
    for _ in range(80):
        env.step()
        started = np.asarray(env.batch.state["fire_start"])[0] >= 0
        if started.any():
            burnt = True
            break
    assert burnt, "nothing burns"
    state = env.batch.state
    assert (np.asarray(state["fire_kind"])[0][started] == kind).all()
    center = next(np.asarray(a.center) for a in env.sim_map.areas if a.id == area)
    gap = np.linalg.norm(np.asarray(state["fire_center"])[0][started][:, :2] - center[:2], axis=-1)
    assert gap.min() < 150.0
    assert int(np.asarray(state["explosive_count"])[0, env._players[0], kind]) == 0
