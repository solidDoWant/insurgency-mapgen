"""Every order that level 1 can give, level 0 has practised, and the other way round.

A network that gets an input value it never saw in training does something nobody chose, and practice for an order that
nobody gives is lost. So one table holds, for each field of the order, the values that some choice of the level-1 heads
gives and the values that the level-0 stages draw. A value on one side only fails, unless `ONE_SIDED` names it with the
issue that settles it; an entry that is settled fails too, so the list stays true.

What the body carries out before level 0 reads the order is applied first, as in play: the launcher comes out
(`level0launcher.carried_out`), and an order for the charge becomes an aim and a move (`level0order.with_charge`).

A point can lie in the same range at both levels and still stand for something else, so what a primitive's point and a
throw's target are is compared too. That a move point is the next area of the route in each stage is in
`test_movement_route_orders`."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import (
    level0env,
    level0hook,
    level0launcher,
    level0orderinput,
    level1env,
    level1guns,
    level1heads,
    level1utility,
    shootstage,
)
from mapgen.sim.areafeatures import FEATURES
from mapgen.sim.explosive_use import ALL_KINDS, ExplosiveFeatures
from mapgen.sim.grenadeenv import GRENADES, Episode
from mapgen.sim.grenadestage import throw_orders
from mapgen.sim.jaxmotor import (
    FIRE_WEAPON,
    NO_PRIMITIVE,
    PEEK,
    PIE_CORNER,
    idle_intents,
)
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0order import ChargePlaces, Order, with_charge
from mapgen.sim.level0orderinput import Placed, sample_orders, speed_class, with_area_move_point
from mapgen.sim.trainer import read_config
from mapgen.sim.weaponlights import OWN_FIELDS

Values = dict[str, set[Any]]
HEADS, TRAINING = "level 1 only", "level 0 only"
GATE_CONFIG: Final = Path(__file__).parents[2] / "trainer" / "config.yaml"
SPRINT: Final = 3  # as `level0orderinput.speed_class` counts
# (field, value, the side that has it): the issue that settles it.
ONE_SIDED: Final[dict[tuple[str, Any, str], str]] = {
}
# What both sides miss: no head orders it and no stage practises it. (field, value): the issue.
NEITHER: Final = {("has_pickup", True): "#3957"}
SLOTS, ROWS = level1heads.SLOTS, 16


def _values(orders: Order) -> Values:
    """The values of each order field that a head could choose, over a batch of orders. A field that is None is at its
    default. The side and the hold count only while a primitive is asked, and its point only without a throw: that turns
    the aim to its own target."""
    size = np.asarray(orders.fire).shape[0]

    def column(name: str, default: Any) -> np.ndarray[Any, Any]:
        leaf = getattr(orders, name)
        return np.broadcast_to(np.asarray(default if leaf is None else leaf), (size,))

    primitive = column("primitive", NO_PRIMITIVE)
    on = primitive != NO_PRIMITIVE
    moves = column("has_move_point", False)
    thrown = column("throw_kind", -1) >= 0
    at_aim = np.all(np.asarray(orders.primitive_point) == np.asarray(orders.aim_point), axis=-1)
    target, point = column("aim_at", -1) >= 0, column("has_aim_point", False)
    aim = np.where(target & point, "target and point", np.where(target, "target", np.where(point, "point", "none")))
    return {
        "speed": set(np.asarray(speed_class(orders.speed)).tolist()),
        "aim": set(aim.tolist()),
        "has_move_point": set(moves.tolist()),
        "has_move_point_in_a_peek": set(moves[primitive == PEEK].tolist()),
        "has_move_point_in_a_corner": set(moves[primitive == PIE_CORNER].tolist()),
        "primitive": set(primitive.tolist()),
        "primitive_at": set(np.where(at_aim, "aim point", "another point")[on & ~thrown].tolist()),
        "primitive_side": set(column("primitive_side", 1)[on].tolist()),
        "primitive_hold": {round(float(h), 3) for h in column("primitive_hold", 0.0)[on]},
        "throw_at": set(np.where(column("throw_area", -1) >= 0, "area", "aim point")[thrown].tolist()),
        "throw_kind": set(column("throw_kind", -1).tolist()),
        "fire_mode": set(column("fire_mode", FIRE_WEAPON).tolist()),
        **{
            name: {bool(v) for v in column(name, False)}
            for name in (
                "crouch",
                "fire",
                "reload",
                "slide",
                "has_pickup",
                "prone",
                "bipod",
                "detonate",
                "sights",
            )
        },
        "switch_to": {bool(place >= 0) for place in column("switch_to", -1)},
    }


def _open_observation() -> Any:
    """What one bot sees when every head has every choice it can ever have: enemies in each slot, one of them out of
    sight, all grenades, stamina, a half-empty magazine and items on the ground."""
    one = (1, 1)
    features = np.zeros((*one, ROWS, len(FEATURES)), np.float32)
    features[..., FEATURES.index("rel_x")] = np.arange(ROWS) * 4.0
    features[..., FEATURES.index("throw_reach")] = 1.0
    enemies = np.zeros((*one, SLOTS, 3), np.float32)
    enemies[..., 0] = np.arange(1, SLOTS + 1) * 512.0
    there = np.ones((*one, SLOTS), np.bool_)
    items = level1heads.ITEM_SLOTS
    return SimpleNamespace(
        alive=np.ones(one, np.bool_),
        position=np.zeros((*one, 3), np.float32),
        area_features=features,
        area_offset=np.zeros((*one, 3), np.float32),
        area_ids=np.arange(1, ROWS + 1)[None, None],
        area_mask=np.ones((*one, ROWS), np.bool_),
        goal_area=np.full(one, 2),
        enemy_position=enemies,
        enemy_known=there,
        enemy_in_sight=there & (np.arange(SLOTS) > 0),
        explosives_held=np.ones((*one, len(ALL_KINDS)), np.int32),
        ammo=np.full(one, 5),
        magazine_capacity=np.full(one, 30),
        magazines=np.full(one, 3),
        stamina=np.ones(one, np.float32),
        round_in_play=None,
        in_weapon_lower_zone=None,
        gun_rows=np.zeros((*one, level1guns.ROWS, len(level1guns.FIELDS)), np.float32),
        gun_mask=np.ones((*one, level1guns.ROWS), np.bool_),
        gun_place=np.arange(level1guns.ROWS)[None, None],
        item_known=np.ones((*one, items), np.bool_),
        item_not_found=None,
        item_position=np.zeros((*one, items, 3), np.float32),
        cache_position=np.full((*one, 3), 50.0, np.float32),
        cache_area=np.full(1, 3),
        cache_reach=np.ones(one, np.bool_),
        cache_stands=np.ones(1, np.bool_),
        gun_modes=np.ones((*one, 3), np.bool_),
        has_bipod=np.ones(one, np.bool_),
        own_bipod_down=np.zeros(one, np.bool_),
        has_sights=np.ones(one, np.bool_),
        own_lights=np.ones((*one, len(OWN_FIELDS)), np.float32),
        own_charge=np.ones(one, np.bool_),
        own_plant=np.ones(one, np.bool_),
        charge_reach=np.ones((*one, ROWS + 1), np.bool_),
        molotov_reach=np.ones((*one, ROWS + 1), np.bool_),
        incendiary_reach=np.ones((*one, ROWS + 1), np.bool_),
        can_prone=np.ones(one, np.bool_),
        bundle_reach=np.ones((*one, ROWS + 1), np.bool_),
    )


def _charge_places(near: bool = False) -> ChargePlaces:
    """A bot that can plant and whose charge lies, with both places out of the hand's reach or in it."""
    there = jnp.asarray([[0.0, 0.0, 0.0] if near else [500.0, 0.0, 0.0]], jnp.float32)
    yes = jnp.ones(1, jnp.bool_)
    return ChargePlaces(jnp.zeros((1, 3)), jnp.zeros((1, 3)), yes, there, yes, there)


def _switch_is_ordered() -> bool:
    """Whether the stages that train a switch order, at the gate run's `weapon_draw`, give some episode one."""
    gate = read_config(GATE_CONFIG)
    config = Level0Config(
        batch=64,
        orders=True,
        guns="full",
        weapon_draw=gate.weapon_draw,
        episode_loadout=gate.episode_loadout,
        target_health=gate.episode_loadout,
    )
    config = replace(config, switch_share=shootstage.switch_share(config))
    state = level0env.reset(jax.random.key(0), config)[0]
    if state.switch_times is None:
        return False
    for at in state.switch_times.T:  # the switch, and the switch back
        its_time = state._replace(time=jnp.where(jnp.isfinite(at), at, -1.0))
        if bool(jnp.any(jax.vmap(level0env.ordered_switch, in_axes=(level0env.EPISODE_AXES,))(its_time))):
            return True
    return False


@cache
def _given() -> Values:
    """The values that a choice of the heads gives in the order that level 0 reads. Each head goes through all its
    possible choices while the others walk, stand, aim at the enemy in slot 1 and, for the side and the hold, peek."""
    obs = _open_observation()
    masks = {**level1heads.head_masks(obs), "primitive": np.ones((1, 1, level1heads.PRIMITIVES), np.bool_)}
    compiled: Any = level1heads.orders_from_choices
    found: Values = defaultdict(set)
    one, no = jnp.ones((1, 3), jnp.float32), jnp.zeros(1, jnp.bool_)
    placed = Placed(one, one, one, one, jnp.zeros(1, jnp.int32), no, jnp.ones(1), ~no, no)
    for primitive in range(level1heads.PRIMITIVES):
        base = dict.fromkeys(level1heads.HEAD_NAMES, 0) | {"aim": 2, "primitive": primitive}
        for head in level1heads.HEAD_NAMES if primitive in {0, level1heads.PRIMITIVES - 1} else ("primitive_hold",):
            for choice in np.flatnonzero(np.asarray(masks[head])[0, 0]).tolist():
                picked = {name: np.full((1, 1), value) for name, value in (base | {head: choice}).items()}
                heads = compiled.__wrapped__(obs, level1heads.Choices(**picked), np.zeros((1, 1), np.int32))
                row = jax.tree.map(lambda leaf: jnp.asarray(leaf)[0], heads)
                # The environment turns the slot aimed at into the agent that stands there.
                intents = level1env._with_orders(idle_intents(1), row._replace(aim_agent=row.aim_slot))
                order = level0hook._order_of(intents, (row.has_pickup, row.pickup_point, jnp.zeros(1, jnp.int32)))
                # The order names the area that the bot stands in, or another one.
                there = order._replace(move_to=jnp.ones(1, jnp.int32), move_next=jnp.full(1, -1))
                there = jax.tree.map(jnp.atleast_1d, there)  # some fields hold one value for all bots
                # Level 0 takes the launcher out for its order, and never reads it as a throw.
                away = jax.tree.map(jnp.asarray, level0launcher.fresh((1,)))
                there = level0launcher.carried_out(there, away, jnp.float32(0.0))
                there = jax.vmap(with_charge)(there, _charge_places())
                for stays in (True, False):
                    read = with_area_move_point(there, jnp.ones((1, 3)), jnp.ones(1, jnp.bool_), jnp.array([stays]))
                    # Level 0 reads the order after the conflict rows, in play as in training.
                    applied = jax.vmap(level0orderinput._resolved)(read, placed)
                    for field, values in _values(applied).items():
                        found[field] |= values
    return dict(found)


@cache
def _practised() -> Values:
    """The values that the level-0 stages draw: the orders of each stage's sampler, what the environment adds (a reload
    step by step, `level0env.practice_reload`, a bipod, `level0env.BIPOD_SHARE`, and the sights,
    `level0env.SIGHTS_SHARE`), the switches that the move-and-shoot and positional stages order
    (`shootstage.switch_share`), and the throws of the grenade stage."""
    n = 512
    point = jnp.ones((n, 3), jnp.float32)
    corner = jnp.arange(n) % 2 == 0
    side = jnp.where(jnp.arange(n) % 4 < 2, 1.0, -1.0)
    no = jnp.zeros(n, jnp.bool_)
    placed = Placed(point, 2 * point, point, 3 * point, jnp.ones(n, jnp.int32), corner, side, ~no, no)
    keys = jax.random.split(jax.random.key(0), n)
    found: Values = {"reload": {True}, "bipod": {True}, "sights": {True}}
    if _switch_is_ordered():
        found["switch_to"] = {True}
    batches = [sample_orders(stage, keys, placed) for stage in level0orderinput.STAGES]
    count = 4 * len(GRENADES)
    spot = np.ones((count, 3), np.float32)
    zero = np.zeros(count)
    throws = Episode(np.arange(count) % len(GRENADES), zero, zero, spot, spot, zero, np.arange(count) // 2, zero)
    for orders in (*batches, throw_orders(throws)):
        for field, values in _values(orders).items():
            found[field] = found.get(field, set()) | values
    return found


def _one_sided(given: Values, practised: Values) -> set[tuple[str, Any, str]]:
    return {
        (field, value, side)
        for field in given.keys() | practised.keys()
        for side, mine, other in ((HEADS, given, practised), (TRAINING, practised, given))
        for value in mine.get(field, set()) - other.get(field, set())
    }


def test_level_1_gives_the_order_values_that_level_0_practises() -> None:
    assert _one_sided(_given(), _practised()) == set(ONE_SIDED)


@pytest.mark.parametrize("flag", ["plant", "take_back"])
@pytest.mark.parametrize("near", [False, True])
def test_a_charge_order_reaches_level_0_as_an_aim_and_a_move_alone(flag: str, near: bool) -> None:
    """Level 0 has no input for the two flags, so an order for the charge gives it no value of its own."""
    zero = jnp.zeros(3, jnp.float32)
    base: Any = level0orderinput._blank(zero, None)._replace(plant=jnp.bool_(False), take_back=jnp.bool_(False))
    asked = base._replace(**{flag: jnp.bool_(True)})
    batch = jax.tree.map(lambda leaf: jnp.asarray(leaf)[None], asked)
    read: Any = jax.tree.map(lambda leaf: leaf[0], jax.vmap(with_charge)(batch, _charge_places(near)))
    assert bool(getattr(read, flag))
    # A bot plants where it stands, and goes to a charge that the hand does not reach.
    stands = flag == "plant" or near
    assert bool(read.has_move_point) != stands
    assert bool(read.has_aim_point) == stands
    with_flag = level0orderinput.order_features(read, zero)
    without = level0orderinput.order_features(read._replace(**{flag: jnp.bool_(False)}), zero)
    np.testing.assert_array_equal(with_flag, without)


def test_what_neither_side_has_is_named() -> None:
    given, practised = _given(), _practised()
    for field, value in NEITHER:
        assert value not in given[field] | practised[field], f"{field} has {value} now: take it off the list"
    switches = {field for field, values in given.items() if values <= {False} and practised[field] <= {False}}
    # The network slides by itself, and a peek replaces the move that is asked with it.
    assert switches - {"slide", "has_move_point_in_a_peek"} == {field for field, _ in NEITHER}


def test_a_value_on_one_side_only_is_found() -> None:
    given, practised = _given(), _practised()
    for field, values in practised.items():
        for value in values & given[field]:
            cut = {**practised, field: values - {value}}
            assert _one_sided(given, cut) - _one_sided(given, practised) == {(field, value, HEADS)}
            cut = {**given, field: given[field] - {value}}
            assert _one_sided(cut, practised) - _one_sided(given, practised) == {(field, value, TRAINING)}


@pytest.mark.parametrize(
    ("on", "kinds"),
    [
        ({"frag": True}, {"frag", "bundle"}),
        ({"c4": True, "fire": True}, {"c4", "fire", "incendiary"}),
        ({}, set()),
    ],
)
def test_the_exam_orders_the_kinds_whose_switch_is_on(on: dict[str, bool], kinds: set[str]) -> None:
    features: Any = SimpleNamespace(explosives=ExplosiveFeatures(**on), flash=False)
    config: Any = SimpleNamespace(stage=SimpleNamespace(features=features))
    assert set(level1utility.stage_kinds(config)) == kinds
