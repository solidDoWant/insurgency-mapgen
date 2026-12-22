"""Level 0 under level 1: the stateful interface and the order latency."""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.geometry.collision import load_collision_mesh
from mapgen.sim import level0env, weightmotion
from mapgen.sim.constants import TICK
from mapgen.sim.curriculum import LEVEL1
from mapgen.sim.hullfield import GRAVITY, PAD, HullField, build_field
from mapgen.sim.jaxbatch import round_keys, step_traces
from mapgen.sim.jaxbullets import BulletHits
from mapgen.sim.jaxmotor import (
    CROUCH_EYE_HEIGHT,
    CROUCH_SECONDS,
    LEAN_NONE,
    LEAN_RIGHT,
    PEEK,
    PIE_CORNER,
    STAND_EYE_HEIGHT,
    IntentArrays,
    idle_intents,
)
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0hook import (
    LEARNED_ACTION,
    Level0,
    Level0Carry,
    Level0Hook,
    Level0Input,
    Level0Switches,
    delayed_order,
    frozen_level0,
    latency_steps,
    learned_carry,
    learned_level0,
    level0_carry,
    level0_features,
    order_queue,
    own_rays,
    scripted_level0,
    under_order_rules,
    waits_less,
)
from mapgen.sim.level0io import GAUSSIAN, lookahead_input
from mapgen.sim.level0order import (
    CHANGED,
    DRAW_SECONDS,
    KEPT,
    PICKUP_NONE,
    ROW_WIDTH,
    Order,
    may_walk,
    order_from_intents,
    to_intents,
)
from mapgen.sim.level0orderinput import with_area_move_point
from mapgen.sim.level0tables import region_hull_field
from mapgen.sim.level1env import (
    OPPONENT_TEAM,
    Action,
    Level0Plug,
    Level1Config,
    Level1Env,
    Level1EnvError,
    level1_envs,
    no_action,
)
from mapgen.sim.level1own import PRIMITIVE_DONE, PRIMITIVE_NONE, PRIMITIVE_UNDER_WAY
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED, WALK_SPEED
from mapgen.sim.rays import RANGE, reach_samples, stance_heights
from mapgen.sim.regions import Region, RegionSource
from tests.sim.test_hull_clip import _yard
from tests.sim.test_hullfield import _boxes
from tests.sim.test_level1env import BSP, _config, _goto, _region_map, _source, _tables, no_action_batch


def _order(move_x: float = 0.0, fire: bool = False) -> Order:
    one = jax.tree.map(lambda leaf: leaf[0], idle_intents(1))
    intents = one._replace(
        has_move_point=jnp.asarray(True),
        move_point=jnp.asarray([move_x, 0.0, 0.0], jnp.float32),
        fire=jnp.asarray(fire),
    )
    return order_from_intents(
        intents,
        primitive_hold=jnp.float32(0.0),
        has_pickup=jnp.asarray(False),
        pickup_point=jnp.zeros(3, jnp.float32),
        pickup_status=jnp.int32(PICKUP_NONE),
    )


def _own() -> Level0Input:
    return Level0Input(
        position=jnp.zeros(3, jnp.float32),
        view=jnp.zeros(2, jnp.float32),
        velocity=jnp.zeros(3, jnp.float32),
        crouched=jnp.asarray(False),
        ammo_estimate=jnp.float32(30.0),
        reloading=jnp.asarray(False),
        weapon_ready=jnp.asarray(True),
        rays=jnp.zeros((4, 2), jnp.float32),
        now=jnp.float32(0.0),
        sprint_time=jnp.float32(0.0),
        round_by_round=jnp.asarray(False),
        throw_point=jnp.zeros(3, jnp.float32),
        lookahead=lookahead_input(jnp.zeros(3, jnp.float32), jnp.zeros(3, jnp.float32), jnp.asarray(False)),
    )


def test_the_scripted_level0_passes_the_order_through_and_keeps_no_memory() -> None:
    order = _order(120.0, fire=True)
    out, carry = scripted_level0(None, (), _own(), order)
    assert carry == ()
    assert bool(out.fire)
    assert np.asarray(out.move_point).tolist() == [120.0, 0.0, 0.0]


def _toy_level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    out, _ = scripted_level0(None, (), own, order)
    step = carry + 1
    return out._replace(move_point=out.move_point + params["push"] * step), step


def test_a_frozen_level0_keeps_its_carry_and_passes_no_gradient_to_its_params() -> None:
    params = {"push": jnp.float32(2.0)}

    def loss(p: Any, freeze: bool) -> jax.Array:
        fn = frozen_level0(_toy_level0, p) if freeze else lambda c, o, r: _toy_level0(p, c, o, r)
        out, _ = fn(jnp.int32(2), _own(), _order())
        return jnp.sum(out.move_point)

    assert float(jax.grad(loss)(params, False)["push"]) == 9.0
    assert float(jax.grad(loss)(params, True)["push"]) == 0.0
    _, carry = frozen_level0(_toy_level0, params)(jnp.int32(2), _own(), _order())
    assert int(carry) == 3


def _push(value: Any = 2.0, dtype: Any = np.float32) -> dict[str, Any]:
    return {"push": np.asarray(value, dtype)}


def _pushes_twice(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    return _toy_level0({"push": 2 * params["push"]}, carry, own, order)


def _wrapped(level0: Any, params: Any, **rules: bool) -> Any:
    return frozen_level0(under_order_rules(level0, **rules), params)


def test_a_level0_wrapped_twice_with_the_same_params_is_equal() -> None:
    first, second = _wrapped(_toy_level0, _push()), _wrapped(_toy_level0, _push())
    assert first == second
    assert hash(first) == hash(second)
    assert _wrapped(_toy_level0, None) == _wrapped(_toy_level0, None)


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(lambda: _wrapped(_toy_level0, _push(np.nextafter(np.float32(2), np.float32(3)))), id="last bit"),
        pytest.param(lambda: _wrapped(_toy_level0, _push(dtype=np.float16)), id="type"),
        pytest.param(lambda: _wrapped(_toy_level0, {"push": _push()["push"][None]}), id="shape"),
        pytest.param(lambda: _wrapped(_toy_level0, {"pull": _push()["push"]}), id="name"),
        pytest.param(lambda: _wrapped(_toy_level0, jax.tree.map(jnp.asarray, _push())), id="device array"),
        pytest.param(lambda: _wrapped(_toy_level0, None), id="no params"),
        pytest.param(lambda: _wrapped(_pushes_twice, _push()), id="level 0"),
        pytest.param(lambda: _wrapped(_toy_level0, _push(), allow_reload_sprint=True), id="order rules"),
        pytest.param(lambda: frozen_level0(_toy_level0, _push()), id="no order rules"),
    ],
)
def test_a_level0_wrapped_with_anything_else_is_not_equal(other: Callable[[], Any]) -> None:
    assert _wrapped(_toy_level0, _push()) != other()


def test_positive_and_negative_zero_params_are_not_equal() -> None:
    assert _wrapped(_toy_level0, _push(0.0)) != _wrapped(_toy_level0, _push(-0.0))


def test_a_weak_typed_param_is_not_equal_to_a_strong_typed_one_of_the_same_bytes() -> None:
    weak, strong = jnp.asarray(2.0), jnp.float32(2.0)
    assert (weak.weak_type, strong.weak_type) == (True, False)
    assert weak.dtype == strong.dtype
    assert _wrapped(_toy_level0, {"push": weak}) != _wrapped(_toy_level0, {"push": strong})


@pytest.mark.parametrize("make", [lambda: float("2.0"), lambda: jax.random.key(3)], ids=["Python number", "random key"])
def test_a_param_whose_bytes_are_not_read_equals_only_itself(make: Callable[[], Any]) -> None:
    held = make()
    frozen = _wrapped(_toy_level0, {"push": 2.0, "held": held})
    out, _ = frozen_level0(_toy_level0, {"push": 2.0, "held": held})(jnp.int32(0), _own(), _order(0.0))
    assert float(out.move_point[0]) == 2.0
    assert frozen == _wrapped(_toy_level0, {"push": 2.0, "held": held})
    assert frozen != _wrapped(_toy_level0, {"push": 2.0, "held": make()})


def test_a_write_to_the_callers_params_changes_neither_a_frozen_level0_nor_what_it_equals() -> None:
    params = _push()
    frozen = frozen_level0(_toy_level0, params)
    params["push"][...] = 5.0
    out, _ = frozen(jnp.int32(0), _own(), _order(0.0))
    assert float(out.move_point[0]) == 2.0
    assert frozen == frozen_level0(_toy_level0, _push())
    assert frozen != frozen_level0(_toy_level0, params)


@pytest.mark.parametrize("latency", [0.0, 0.03, 0.0625, 0.1, 0.10000001, 0.25])
def test_an_order_reaches_the_motor_after_the_latency_on_average(latency: float) -> None:
    bots, steps = 4000, latency_steps(latency, 0.1)
    most = math.ceil(steps)
    early = jnp.asarray(waits_less(round_keys(1, 0, 1), bots, steps)[0])
    queue: Any = jnp.zeros((bots, most), jnp.int32) if most else ()
    waited = np.full(bots, np.inf)
    for step in range(most + 1):
        # A new order at each step, so an order that is skipped or played twice shows.
        out, queue = jax.vmap(delayed_order)(queue, jnp.full(bots, step + 1), early)
        assert (np.asarray(out) == np.maximum(step + 1 - most + np.asarray(early), 0)).all()
        waited = np.where((np.asarray(out) > 0) & np.isinf(waited), step * 0.1, waited)
    assert waited.mean() == pytest.approx(latency, abs=0.003)


def test_a_round_delays_its_orders_the_same_in_every_batch() -> None:
    whole = waits_less(round_keys(1, 0, 40), 6, 0.6)
    parts = [waits_less(round_keys(1, first, 8), 6, 0.6) for first in range(0, 40, 8)]
    assert np.array_equal(whole, np.concatenate(parts))
    assert not np.array_equal(whole[:8], whole[8:16])


def test_an_order_takes_effect_after_the_queued_steps() -> None:
    queue = order_queue(_order(0.0), 1)
    first, queue = delayed_order(queue, _order(50.0))
    second, queue = delayed_order(queue, _order(70.0))
    assert float(first.move_point[0]) == 0.0
    assert float(second.move_point[0]) == 50.0
    now, empty = delayed_order(order_queue(_order(0.0), 0), _order(30.0))
    assert float(now.move_point[0]) == 30.0
    assert empty == ()


def test_the_default_order_latency_is_the_measured_live_delay_and_a_negative_one_is_refused() -> None:
    assert Level1Config().order_latency == 0.0625
    with pytest.raises(Level1EnvError, match="order_latency"):
        Level1Config(order_latency=-0.01)


def _linear(params: Any, own: Level0Input, order: Order) -> jax.Array:
    """A test stub for a level-0 network: one linear layer over `level0_features`."""
    out: jax.Array = params["w"] @ level0_features(own, order) + params["b"]
    return out


def _width() -> int:
    return int(level0_features(_own()._replace(rays=jnp.zeros((0, 3))), _order()).shape[0])


def _params(bias: list[float]) -> dict[str, jax.Array]:
    return {"w": jnp.zeros((LEARNED_ACTION, _width()), jnp.float32), "b": jnp.asarray(bias, jnp.float32)}


# Move along +x and fire, or along -x and hold fire (the level-0 trainer's action: move, view, then the choices).
EAST_FIRING = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
WEST_HOLDING = [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


@functools.cache
def _fixture_field() -> HullField:
    """The hull field of the fixture map, from its own collision mesh."""
    corners = np.asarray([c for a in _source().areas for c in a.corners], np.float64)
    box = np.concatenate([corners[:, :2].min(axis=0) - PAD, corners[:, :2].max(axis=0) + PAD])
    span = (float(corners[:, 2].min()) - 4 * PAD, float(corners[:, 2].max()) + 4 * PAD)
    return build_field(load_collision_mesh(BSP), box, span)


class _Memory(NamedTuple):
    """The carry of `_one_of`: which of its level 0s plays, and the memory of each that keeps one."""

    which: jax.Array
    output: jax.Array  # a learned level 0's last output
    crouched: jax.Array  # `_crouches`
    steps: jax.Array  # `_counts`


def _one_of(level0s: dict[str, tuple[Level0, str | None]]) -> Level0:
    """A level 0 that plays the one of `level0s` its carry names, with the params of that name. An env compiles its
    ticks for each level-0 function (about 15 s), so the tests' level 0s share one and differ in their carry.
    With each level 0 stands the `_Memory` field it keeps its own carry in, or None. All must return the same fields."""

    def play(name: str, level0: Level0, field: str | None) -> Any:
        def branch(params: Any, carry: _Memory, own: Level0Input, order: Order) -> tuple[IntentArrays, _Memory]:
            out, after = level0((params or {}).get(name), () if field is None else getattr(carry, field), own, order)
            # No lean asked is an upright bot, which has a number.
            out = out._replace(lean=jnp.int32(LEAN_NONE) if out.lean is None else out.lean)
            return out, carry if field is None else carry._replace(**{field: after})

        return branch

    branches = [play(name, *entry) for name, entry in level0s.items()]

    def level0(params: Any, carry: _Memory, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        return jax.lax.switch(carry.which, branches, params, carry, own, order)  # type: ignore[no-any-return]

    return level0


def _plug(name: str, switches: Level0Switches | None = None) -> Level0Plug:
    """The plug of the level 0 `name` of `_ORDERED` or `_STEERED`."""
    level0s, level0, params = _boards()[name in _STEERED]
    memory = _Memory(
        jnp.int32(list(level0s).index(name)), learned_carry(LEARNED_ACTION), jnp.bool_(False), jnp.int32(0)
    )
    return Level0Plug(level0, params, memory, switches=switches or Level0Switches())


@functools.cache
def _boards() -> tuple[tuple[dict[str, tuple[Level0, str | None]], Level0, Any], ...]:
    params = {"learned east": _params(EAST_FIRING), "learned west": _params(WEST_HOLDING)}
    return (_ORDERED, _one_of(_ORDERED), None), (_STEERED, _one_of(_STEERED), params)


# One switch does nothing to a level 0 that does not use it, so the lean and the crouch tests share their ticks.
LEAN_AND_CROUCH = Level0Switches(lean=True, crouch=True)


@functools.cache
def _pillar_field() -> HullField:
    """Open ground with a thin pillar on the line from the first learner (512.5, 0) to its opponent (262.5, 0): it hides
    the upright head. The sight test runs in the hull field, whose obstacles are grown by the player's hull, so the
    pillar stands near the opponent, where the leaned eye (about 27 units to the side) has the widest margin past it."""
    ground = (-800.0, -300.0, -20.0, 800.0, 300.0, 0.0)
    pillar = (300.0, -2.0, 0.0, 310.0, 2.0, 200.0)
    return build_field(_boxes(ground, pillar), np.array([-780.0, -280.0, 780.0, 280.0]), (-100.0, 300.0))


def _env_of(plug: Level0Plug | None, seed: int = 3, stage: int = 1, **config: Any) -> Level1Env:
    """An env whose learners play `plug`, with opponents that shoot unless `config` says otherwise. It stands on the
    fixture map, and with `LEAN_AND_CROUCH` on the ground with the pillar."""
    lean_and_crouch = plug is not None and plug.switches == LEAN_AND_CROUCH
    return Level1Env(
        _region_map(),
        dataclasses.replace(_config(stage), **{"opponents": "shooting", **config}),
        seed,
        explosive_tables=_tables(),
        level0=plug,
        hull_field=_pillar_field() if lean_and_crouch else _fixture_field(),
    )


def _to_another_area(env: Level1Env) -> Action:
    """An order for each learner to go to an area that it does not stand in. `no_action_batch` orders it to stay."""
    ids = np.array([area.id for area in env.sim_map.areas])
    here = np.asarray(env.batch.area_ids)[:, : env.learners]
    return _goto(env, 0)._replace(area=jnp.asarray(np.where(here == ids[0], ids[1], ids[0]), jnp.int32))


def _play(plug: Level0Plug | None, ticks: int = 10, seed: int = 3, *, goes: bool = False, **config: Any) -> Level1Env:
    """The environment after `ticks` steps with an order to stay, or with one for another area (`goes`)."""
    env = _env_of(plug, seed, **config)
    action = _to_another_area(env) if goes else no_action_batch(env)
    for _ in range(ticks):
        env.step(action)
    return env


def _rounds_fired(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.observation().ammo)


def _learner_xy(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.asarray(env.batch.positions)[:, : env.learners, :2]


def test_learned_level0_moves_and_fires_the_learners_in_level1env() -> None:
    # Longer than the first draw of the guns, so that they fire.
    east, west = (_play(_plug(name), ticks=25, goes=True) for name in ("learned east", "learned west"))
    # The scripted level 0 stays: with an order to go, it would walk one of the two ways too.
    scripted = _play(_plug("scripted"), ticks=25)
    gap = np.linalg.norm(_learner_xy(east) - _learner_xy(west), axis=-1)
    assert (gap > 50.0).all(), gap
    assert not np.array_equal(_rounds_fired(east), _rounds_fired(west))
    for learned in (east, west):
        moved = np.linalg.norm(_learner_xy(learned) - _learner_xy(scripted), axis=-1)
        assert (moved > 50.0).all(), moved


def test_a_learner_starts_no_life_with_a_reload_although_its_orders_arrive_late() -> None:
    env = _env_of(_plug("scripted"))

    def reloads() -> bool:
        busy = []
        for _ in range(4):
            env.step(no_action_batch(env))
            own = next(own for own in env.batch.hook_state if "gun_kind" in own)
            busy.append(np.asarray(own["gun_kind"])[:, : env.learners] != 0)
        return bool(np.any(busy))

    assert not reloads()
    # Every learner dies with an empty gun and comes back with a full one.
    env.batch.state["respawns"] = np.asarray(env.batch.state["respawns"]) + 1
    env.batch.state["ammo_estimate"] = np.zeros_like(np.asarray(env.batch.state["ammo_estimate"]))
    assert not reloads()


def _bytes(env: Level1Env) -> bytes:
    obs = env.observation()
    return b"".join(np.asarray(leaf).tobytes() for leaf in (*obs, env.batch.positions) if leaf is not None)


def test_a_learned_level0_in_level1env_gives_the_same_bytes_twice_and_no_gradient_to_its_params() -> None:
    assert _bytes(_play(_plug("learned east"))) == _bytes(_play(_plug("learned east")))
    level0 = learned_level0(_linear)
    own = _own()._replace(rays=jnp.zeros((0, 3)))

    def moved(params: Any, freeze: bool) -> jax.Array:
        play = frozen_level0(level0, params) if freeze else lambda c, o, r: level0(params, c, o, r)
        out, _ = play(learned_carry(LEARNED_ACTION), own, _order())
        return jnp.sum(out.move_point)

    params = _params(EAST_FIRING)
    assert float(jnp.abs(jax.grad(moved)(params, False)["b"]).sum()) > 0.0
    frozen = jax.grad(moved)(params, True)
    assert all(float(jnp.abs(g).sum()) == 0.0 for g in jax.tree.leaves(frozen))


def _landed(view_error: Any) -> int:
    bullets = BulletHits(["weapon_m4a1", "weapon_m4a1"], [0.1, 0.1], aim_spread=[0.0, 0.0])
    _, landed, *_ = bullets.tick(
        key=jax.random.PRNGKey(0),
        shots=jnp.asarray([1, 0]),
        target=jnp.asarray([1, 0]),
        distance=jnp.asarray([500.0, 500.0]),
        stance=jnp.asarray([0, 0]),
        aim_group=jnp.asarray(bullets.initial_aim(1, 2)[0]),
        spread_tan=jnp.zeros(2),
        view_error=view_error,
    )
    return int(landed[0])


def test_a_round_of_a_motor_turned_bot_goes_along_its_view() -> None:
    on_target = jnp.zeros((2, 2), jnp.float32)
    off_target = jnp.asarray([[0.3, 0.0], [0.0, 0.0]], jnp.float32)
    assert _landed(on_target) == 1
    assert _landed(off_target) == 0


def _wall_field() -> HullField:
    ground = (-300.0, -300.0, -20.0, 300.0, 300.0, 0.0)
    wall = (100.0, -300.0, 0.0, 120.0, 300.0, 200.0)
    return build_field(_boxes(ground, wall), np.array([-200.0, -200.0, 200.0, 200.0]), (-100.0, 300.0))


def test_the_ray_ring_reads_a_wall_of_the_hull_field_and_open_space_without_one() -> None:
    position, yaw = jnp.zeros((1, 3), jnp.float32), jnp.zeros(1, jnp.float32)
    open_ring = np.asarray(own_rays(None, position, yaw, 8))
    assert (open_ring[..., 0] == 1.0).all()
    walled = np.asarray(own_rays(_wall_field(), position, yaw, 8))
    # The first ray looks along the view (+x) and stops at the wall 100 units away; the one behind runs free.
    assert walled[0, 0, 0] < 100.0 / RANGE
    assert walled[0, 4, 0] > 150.0 / RANGE


def _seen(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """A level 0 that carries out exactly the order it is given."""
    del params, carry, own
    return to_intents(order), ()


def _step(carry: Level0Carry, order: Order, now: float, **own: Any) -> tuple[IntentArrays, Level0Carry]:
    out, after = under_order_rules(_seen)(None, carry, _own()._replace(now=jnp.float32(now), **own), order)
    return out, after


def test_the_order_rules_resolve_the_order_before_level0_sees_it_and_record_the_row() -> None:
    fire_and_reload = _order(fire=True)._replace(reload=jnp.asarray(True))
    out, carry = _step(level0_carry(), fire_and_reload, 0.0)
    # A magazine reload wins over fire: no round leaves.
    assert not bool(out.fire)
    assert bool(out.reload)
    assert int(carry.flag) == CHANGED
    assert np.flatnonzero(np.asarray(carry.row)).tolist() == [3]
    out, carry = _step(level0_carry(), fire_and_reload, 0.0, round_by_round=jnp.asarray(True))
    # Fire interrupts a round-by-round reload.
    assert bool(out.fire)
    assert not bool(out.reload)


def test_the_order_rules_hold_fire_through_a_throw_and_the_draw_after_it() -> None:
    fire = _order(fire=True)
    throw = fire._replace(throw_kind=jnp.int32(0), throw_area=jnp.int32(5))
    out, carry = _step(level0_carry(), throw, 0.0, throw_point=jnp.asarray([10.0, 0.0, 0.0]))
    assert not bool(out.fire)
    assert bool(carry.throwing)
    assert (int(carry.throw_kind), int(carry.throw_area)) == (0, 5)
    # The pressed throw stays though the order no longer throws, and is released at this step.
    out, carry = _step(carry, fire, 0.1)
    assert int(out.throw_kind) == 0
    assert not bool(carry.throwing)
    assert float(carry.draw_ready_at) == pytest.approx(0.1 + DRAW_SECONDS)
    out, carry = _step(carry, fire, 0.7)
    assert not bool(out.fire)
    out, carry = _step(carry, fire, 0.1 + DRAW_SECONDS + 0.1)
    assert bool(out.fire)


def test_the_order_rules_keep_the_start_of_a_repeated_primitive_and_restart_a_new_one() -> None:
    peek = _order()._replace(primitive=jnp.int32(PEEK), primitive_hold=jnp.float32(1.0))
    _, carry = _step(level0_carry(), peek, 0.0)
    _, carry = _step(carry, peek, 0.5)
    assert float(carry.primitive_since) == 0.0
    _, carry = _step(carry, peek._replace(primitive_hold=jnp.float32(2.0)), 1.0)
    assert float(carry.primitive_since) == 1.0
    assert float(carry.last_order.primitive_hold) == 2.0


def test_the_level0_hook_in_level1env_keeps_the_order_rules_carry_of_each_learner() -> None:
    env = _play(_plug("learned east"), ticks=3)
    hook = env._level0_hook
    assert hook is not None
    state = env.batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
    carry: Level0Carry = tree["carry"]
    rows = np.asarray(carry.row)
    assert rows.shape == (*np.asarray(env.batch.positions).shape[:1], env.learners, ROW_WIDTH)
    # Every learner's last order was resolved: exactly one entry of its row vector is set.
    assert (rows.sum(axis=-1) == 1).all()
    # The learned level 0's own memory is its last output, which fires.
    assert (np.asarray(carry.net.output)[..., GAUSSIAN] > 0.5).all()


def test_level_1_reads_the_state_of_the_plugged_level0_and_its_motor() -> None:
    # A level 0 that crouches whatever level 1 orders: a copy played from the orders would say it stands.
    env = _env_of(_plug("crouches", LEAN_AND_CROUCH), heads=True, level0_state=True, order_latency=0.0)
    action = _no_orders(env)
    env.step(action)
    seen = env.observation()
    motor, carry = _hook_part(env, "motor"), _hook_part(env, "carry")
    count = np.shape(seen.own_speed)[1]
    assert np.array_equal(np.asarray(seen.primitive_kind), np.asarray(motor.primitive)[:, :count])
    assert np.array_equal(np.asarray(seen.conflict_flag), np.asarray(carry.flag))
    assert np.array_equal(np.asarray(seen.conflict_rows), np.asarray(carry.row))
    for _ in range(6):
        env.step(action)
    assert np.asarray(env.observation().own_crouch).all()


def test_the_hold_level_1_reads_is_what_the_motor_has_left_of_it() -> None:
    env = _env_of(_plug("scripted"), heads=True, level0_state=True, order_latency=0.0)
    action = _peeks(env, 1.0)
    states, left = [], []
    for _ in range(18):
        env.step(action)
        seen = env.observation()
        states.append(np.asarray(seen.primitive_state)[0, 0])
        left.append(float(np.asarray(seen.hold_left)[0, 0]))
    assert states[0] == PRIMITIVE_UNDER_WAY
    assert states[-1] == PRIMITIVE_DONE
    # The bot needs a moment to step out, and only then the hold runs down.
    assert left[0] == pytest.approx(1.0)
    done = states.index(PRIMITIVE_DONE)
    assert done * 0.1 > 1.0
    assert (np.diff(left[:done]) <= 1e-5).all()
    assert left[done] == 0.0
    # A bot that came back to life since then has a new body with nothing under way.
    env.batch.state["respawns"] = np.asarray(env.batch.state["respawns"]) + 1
    assert (np.asarray(env.observation().primitive_state) == PRIMITIVE_NONE).all()


def test_a_level0_without_combat_is_refused() -> None:
    with pytest.raises(Level1EnvError, match="combat"):
        Level1Env(
            _region_map(), _config(1, combat=False), 3, explosive_tables=_tables(), level0=Level0Plug(scripted_level0)
        )


def _east_when_ordered(speed: float = RUN_SPEED) -> Level0:
    """A level 0 that walks east at `speed` once level 1's order (an area to go to) reaches it, and stands before."""

    def level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        del params
        ordered = order.move_to >= 0
        out = to_intents(order)._replace(
            move_to=jnp.int32(-1),
            has_move_point=jnp.bool_(True),
            move_point=jnp.where(ordered, own.position + jnp.asarray([2000.0, 0.0, 0.0]), own.position),
            speed=jnp.float32(speed),
        )
        return out, carry

    return level0


def _east_at_its_params(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    out, carry = _east_when_ordered()(None, carry, own, order)
    return out._replace(speed=params["speed"]), carry


def test_envs_share_the_steps_of_equal_params_and_play_other_params_as_they_are() -> None:
    def moved(speed: float) -> tuple[float, int]:
        before = step_traces()
        plug = Level0Plug(_east_at_its_params, {"speed": jnp.float32(speed)})
        start = _learner_xy(_play(plug, ticks=0))
        return float(np.abs(_learner_xy(_play(plug, ticks=6, goes=True)) - start).max()), step_traces() - before

    run, _ = moved(RUN_SPEED)
    again, traces = moved(RUN_SPEED)
    walk, others = moved(WALK_SPEED)
    assert again == run
    assert traces == 0
    assert others > 0
    assert 0.0 < walk < run


def test_a_run_order_covers_more_ground_than_a_walk_order() -> None:
    covered = []
    for name in ("walk east when ordered", "east when ordered"):
        env = _play(_plug(name), ticks=6, goes=True)
        before = _play(_plug(name), ticks=0)
        covered.append(np.linalg.norm(_learner_xy(env) - _learner_xy(before), axis=-1))
    walk, run = covered
    assert (walk > 10.0).all(), walk
    assert (run > walk * 1.5).all(), (walk, run)


def _reloads_and_throws(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    del params
    out = to_intents(order)._replace(reload=jnp.bool_(True), throw_kind=jnp.int32(0), throw_area=order.move_to)
    return out, carry


def test_the_learners_requests_come_from_level0_not_from_level1() -> None:
    asking = _play(_plug("reloads and throws"), ticks=1)
    learners = asking.learners
    # Level 0 asks: the reload or the throw it presses goes to the batch (a throw wins over a reload).
    asked = np.asarray(asking.batch.state["reload_request"])[:, :learners] | (
        np.asarray(asking.batch.state["throw_request_kind"])[:, :learners] >= 0
    )
    assert asked.all()
    # The throw cancels the reload under way in the gun.
    assert np.asarray(asking.batch.state["reload_cancel"])[:, :learners].all()
    quiet = _play(_plug("scripted"), ticks=1)
    assert not np.asarray(quiet.batch.state["reload_request"])[:, :learners].any()
    assert (np.asarray(quiet.batch.state["throw_request_kind"])[:, :learners] == -1).all()


def _crouches(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Crouches, and remembers whether it stood crouched when it decided."""
    del params, carry
    return to_intents(order)._replace(crouch=jnp.bool_(True)), jnp.asarray(own.crouched)


def _read_crouched(env: Level1Env) -> np.ndarray[Any, Any]:
    """Whether each learner's level 0 read itself crouched at its last decision (the carry of `_crouches`)."""
    hook = env._level0_hook
    assert hook is not None
    state = env.batch.hook_state[0]
    tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
    read: np.ndarray[Any, Any] = np.asarray(tree["carry"].net.crouched)
    return read


def _turned_off_target(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Aims at the order's target and then turns its view 0.3 rad to the left, every step."""
    del params, own
    return to_intents(order)._replace(view_change=jnp.asarray([17.2, 0.0], jnp.float32)), carry


def _dealt_by_step(plug: Level0Plug, ticks: int = 30, **config: Any) -> list[float]:
    """The damage the learners deal in each step."""
    env = _env_of(plug, **config)
    return [float(np.asarray(env.step(no_action_batch(env)).dealt).sum()) for _ in range(ticks)]


def _dealt(plug: Level0Plug, ticks: int = 30) -> float:
    return sum(_dealt_by_step(plug, ticks))


def test_a_learners_view_off_target_lands_fewer_rounds_than_on_target() -> None:
    on_target = _dealt(_plug("scripted"))
    off_target = _dealt(_plug("off target"))
    assert on_target > 0.0
    assert off_target < on_target, (on_target, off_target)


def _leans_right(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Carries out the order leaning right, every step."""
    del params, own
    return to_intents(order)._replace(lean=jnp.int32(LEAN_RIGHT)), carry


def _holds_fire(lean: int) -> Level0:
    """Carries out the order with this lean, but never fires."""

    def level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        del params, own
        return to_intents(order)._replace(lean=jnp.int32(lean), fire=jnp.asarray(False)), carry

    return level0


def _motor(env: Level1Env) -> Any:
    """The learners' motor states in the level-0 hook (R x L leaves)."""
    hook = env._level0_hook
    assert hook is not None
    state = env.batch.hook_state[0]
    return jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])["motor"]


def _fires_looking_down(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Fires every step, never reloads, and keeps its view pitched down at the floor in front of it."""
    del params, own
    down = jnp.asarray([0.0, -30.0], jnp.float32)
    return to_intents(order)._replace(fire=jnp.bool_(True), reload=jnp.bool_(False), view_change=down), carry


def _sprints_and_slides(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Sprints east and asks for a slide every step."""
    del params, order
    out = to_intents(_order())._replace(
        move_to=jnp.int32(-1),
        has_move_point=jnp.bool_(True),
        move_point=own.position + jnp.asarray([2000.0, 0.0, 0.0]),
        speed=jnp.float32(SPRINT_SPEED),
        slide=jnp.bool_(True),
    )
    return out, carry


def _counts(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """Counts its own steps in its carry."""
    del params, own
    return to_intents(order), carry + 1


def _east_when_it_has_a_move_point(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """A level 0 that walks east only when its order carries a move point, as one trained on move points does."""
    del params
    out = to_intents(order)._replace(
        move_to=jnp.int32(-1),
        has_move_point=jnp.bool_(True),
        move_point=jnp.where(order.has_move_point, own.position + jnp.asarray([2000.0, 0.0, 0.0]), own.position),
        speed=jnp.float32(RUN_SPEED),
    )
    return out, carry


# The level 0s that leave the view to the motor, and those that turn it themselves (`view_change`).
_ORDERED: dict[str, tuple[Level0, str | None]] = {
    "scripted": (scripted_level0, None),
    "east when ordered": (_east_when_ordered(), None),
    "walk east when ordered": (_east_when_ordered(WALK_SPEED), None),
    "east when it has a move point": (_east_when_it_has_a_move_point, None),
    "reloads and throws": (_reloads_and_throws, None),
    "crouches": (_crouches, "crouched"),
    "leans right": (_leans_right, None),
    "holds fire": (_holds_fire(LEAN_NONE), None),
    "leans right, holds fire": (_holds_fire(LEAN_RIGHT), None),
    "counts": (_counts, "steps"),
}
_STEERED: dict[str, tuple[Level0, str | None]] = {
    "learned east": (learned_level0(_linear), "output"),
    "learned west": (learned_level0(_linear), "output"),
    "off target": (_turned_off_target, None),
    "looks down": (_fires_looking_down, None),
}


def test_an_area_order_reaches_a_learned_level0_with_a_move_point() -> None:
    env = _env_of(_plug("east when it has a move point"))
    start = _learner_xy(env)
    action = _to_another_area(env)
    for _ in range(8):
        env.step(action)
    assert (np.abs(_learner_xy(env) - start) > 1.0).any()


def _area_order(move_to: int, has_point: bool, point: float = 0.0) -> Order:
    return _order()._replace(
        move_to=jnp.int32(move_to),
        has_move_point=jnp.bool_(has_point),
        move_point=jnp.asarray([point, 0.0, 0.0], jnp.float32),
    )


@pytest.mark.parametrize(
    ("move_to", "has_point", "found", "expect_has", "expect_x"),
    [
        (4, False, True, True, 70.0),  # an area order gets the area's centre
        (4, True, True, True, 5.0),  # an order with its own point keeps it
        (-1, False, False, False, 0.0),  # no move at all stays without a point
        (4, False, False, False, 0.0),  # an unknown area gives no point
    ],
)
def test_the_move_point_of_an_area_order_is_the_area_centre(
    move_to: int, has_point: bool, found: bool, expect_has: bool, expect_x: float
) -> None:
    center = jnp.asarray([70.0, 0.0, 0.0], jnp.float32)
    order = _area_order(move_to, has_point, 5.0 if has_point else 0.0)
    out = with_area_move_point(order, center, jnp.asarray(found), stays=jnp.bool_(False))
    assert bool(out.has_move_point) is expect_has
    assert float(out.move_point[0]) == expect_x


@pytest.mark.parametrize(
    ("change", "stays"),
    [({}, True), ({"move_next": jnp.int32(5)}, False), ({"primitive": jnp.int32(PIE_CORNER)}, False)],
    ids=["its own area", "passing through it", "a corner to go round"],
)
def test_an_order_for_the_area_the_bot_stood_in_is_an_order_to_stay(change: dict[str, Any], stays: bool) -> None:
    order = _area_order(4, has_point=False)._replace(**change)
    out = with_area_move_point(order, jnp.asarray([70.0, 0.0, 0.0]), jnp.asarray(True), stays=jnp.bool_(True))
    assert bool(out.has_move_point) is not stays
    assert int(out.move_to) == (-1 if stays else 4)


def test_a_corner_goes_round_the_named_areas_point_while_the_bot_watches_its_aim_point() -> None:
    corner = _area_order(4, has_point=False)._replace(
        primitive=jnp.int32(PIE_CORNER),
        has_aim_point=jnp.bool_(True),
        aim_point=jnp.asarray([900.0, 0.0, 0.0]),
        primitive_point=jnp.asarray([900.0, 0.0, 0.0]),
    )
    order = with_area_move_point(corner, jnp.asarray([70.0, 0.0, 0.0]), jnp.asarray(True), stays=jnp.bool_(True))
    out, carry = under_order_rules(scripted_level0)(None, level0_carry(), _own(), order)
    np.testing.assert_array_equal(out.primitive_point, [70.0, 0.0, 0.0])
    np.testing.assert_array_equal(out.aim_point, [900.0, 0.0, 0.0])
    assert int(carry.flag) == KEPT


def test_a_learner_stays_only_in_the_area_it_stood_in_when_the_order_began() -> None:
    hook, _ = _hook_and_bots()
    batch = _play(_plug("scripted"), ticks=1).batch
    area = 0
    aside = batch._centers[area] + jnp.asarray([5.0, 0.0, 0.0])
    assert int(batch.area_at(aside[None])[0]) == area
    named = int(hook.policies._ids[area])
    order = jax.tree.map(lambda leaf: jnp.asarray(leaf)[None], _area_order(named, False))
    out, kept = hook._with_move_points(batch, order, aside[None], (jnp.array([-1]), jnp.array([False])))
    assert not bool(may_walk(out)[0])
    # The order goes on, and the bot still stays.
    assert not bool(hook._with_move_points(batch, order, aside[None], kept)[0].has_move_point[0])
    # A bot that came from elsewhere under the same order walks on to the point, out of the way of the next.
    arrives, _ = hook._with_move_points(batch, order, aside[None], (jnp.array([named]), jnp.array([False])))
    np.testing.assert_array_equal(arrives.move_point[0], batch._centers[area])


def _hook_and_bots() -> tuple[Level0Hook, dict[str, Any]]:
    """The level 0 hook of a played level 1 environment, and the state of its first round's learners as the
    hook's tick sees them."""
    env = _play(_plug("scripted"), ticks=1)
    hook = env._level0_hook
    assert hook is not None
    state = env.batch.hook_state[env.batch.hooks.index(hook)]
    mine = jax.tree_util.tree_unflatten(hook._tree, [jax.tree.map(lambda x: x[0], state[n]) for n in hook._names])
    return hook, mine


def test_a_bot_that_respawns_mid_fall_starts_on_the_ground_again() -> None:
    hook, mine = _hook_and_bots()
    falling = {**mine, "fall_speed": jnp.full_like(mine["fall_speed"], 300.0)}
    back = hook._renew(falling, jnp.ones(mine["fall_speed"].shape, bool), jnp.zeros_like(mine["motor"].position))
    same = hook._renew(falling, jnp.zeros(mine["fall_speed"].shape, bool), jnp.zeros_like(mine["motor"].position))
    assert np.asarray(back["fall_speed"]).tolist() == [0.0] * mine["fall_speed"].shape[0]
    assert np.asarray(same["fall_speed"]).tolist() == [300.0] * mine["fall_speed"].shape[0]


def _fall_from(
    hook: Level0Hook, mine: dict[str, Any], *, climb_link: Any = None, live: Any = None
) -> tuple[float, float, float]:
    """The height, fall speed and landing speed of the first learner after one tick that starts 100 units above
    the ground it is over (the hull move put its height at 50)."""
    count = mine["fall_speed"].shape[0]
    placed, speed, landed = hook._fall(
        jnp.full(count, 100.0),
        jnp.zeros(count),
        jnp.full((count, 3), 50.0),
        mine,
        climb_link=jnp.full(count, -1, jnp.int32) if climb_link is None else climb_link,
        live=jnp.ones(count, jnp.bool_) if live is None else live,
    )
    return float(placed[0, 2]), float(speed[0]), float(landed[0])


def test_a_bot_over_a_drop_falls_by_gravity_and_other_bots_stay_where_the_move_put_them() -> None:
    hook, mine = _hook_and_bots()
    height, speed, _ = _fall_from(hook, mine)
    assert speed == pytest.approx(GRAVITY * TICK, rel=1e-5)
    assert height == pytest.approx(100.0 - 0.5 * GRAVITY * TICK**2, rel=1e-5)
    ladder = jnp.zeros(mine["fall_speed"].shape, jnp.int32)
    dead = jnp.zeros(mine["fall_speed"].shape, jnp.bool_)
    on_ladder_before = {**mine, "climb_link": ladder}
    no_field = copy.copy(hook)
    no_field.field = None
    cases = [
        _fall_from(hook, mine, climb_link=ladder),
        _fall_from(hook, on_ladder_before),
        _fall_from(hook, mine, live=dead),
        _fall_from(no_field, mine),
    ]
    assert cases == [(50.0, 0.0, 0.0)] * 4


def test_a_bot_lands_at_the_speed_it_fell_to() -> None:
    hook, mine = _hook_and_bots()
    count = mine["fall_speed"].shape[0]
    falling = {**mine, "fall_speed": jnp.full(count, 400.0)}
    placed, speed, landed = hook._fall(
        jnp.full(count, 1.0),
        jnp.zeros(count),
        jnp.full((count, 3), 1.0),
        falling,
        climb_link=jnp.full(count, -1, jnp.int32),
        live=jnp.ones(count, jnp.bool_),
    )
    assert float(placed[0, 2]) == 0.0
    assert float(speed[0]) == 0.0
    assert float(landed[0]) == pytest.approx(math.sqrt(400.0**2 + 2 * GRAVITY * 1.0), rel=1e-5)


def _opponent_rows(env: Level1Env) -> np.ndarray[Any, Any]:
    return np.flatnonzero(np.asarray(env.batch.team) == OPPONENT_TEAM)


def _stand_and_look(opponents: str, ticks: int = 6) -> Level1Env:
    env = _env_of(_plug("scripted"), opponents=opponents)
    for _ in range(ticks):
        env.step(no_action_batch(env))
    return env


def test_a_passive_opponent_holds_its_fire_and_a_shooting_one_does_not() -> None:
    passive, shooting = _stand_and_look("passive"), _stand_and_look("shooting")
    held = np.asarray(passive.batch.state["fire_hold"])[:, _opponent_rows(passive)]
    open_ = np.asarray(shooting.batch.state["fire_hold"])[:, _opponent_rows(shooting)]
    assert held.all()
    assert not open_.any()


def test_a_passive_opponent_with_no_walk_stays_where_it_stands() -> None:
    env = _stand_and_look("passive", ticks=0)
    # Off the centre of its area, where a bot that walked to its area's centre would show.
    env.batch.positions[:, _opponent_rows(env), 1] += 30.0
    start = np.asarray(env.batch.positions)[:, _opponent_rows(env)].copy()
    for _ in range(10):
        env.step(no_action_batch(env))
    end = np.asarray(env.batch.positions)[:, _opponent_rows(env)]
    assert np.allclose(end[..., :2], start[..., :2], atol=1e-3)


def _first_moves(latency: float) -> tuple[np.ndarray[Any, Any], Level1Env]:
    """R x L: the step at which each learner first moves (-1: never), and the env."""
    env = _env_of(_plug("east when ordered"), order_latency=latency)
    start = _learner_xy(env)
    action = _to_another_area(env)
    first = np.full(start.shape[:-1], -1)
    for step in range(6):
        env.step(action)
        moved = (np.abs(_learner_xy(env) - start) > 1.0).any(axis=-1)
        first = np.where((first < 0) & moved, step, first)
    return first, env


def _no_orders(env: Level1Env) -> Any:
    """The action of an env with heads whose learners get no order."""
    rounds = env.config.rounds
    return jax.tree.map(lambda x: jnp.broadcast_to(x, (rounds, *x.shape)), no_action(env.learners, heads=True))


def _peeks(env: Level1Env, hold: Any) -> Any:
    """An action that orders every learner to peek for `hold` seconds."""
    action = _no_orders(env)
    assert action.orders is not None
    shape = np.shape(action.orders.active)
    orders = action.orders._replace(
        active=np.ones(shape, bool),
        primitive=np.full(shape, PEEK),
        primitive_side=np.ones(shape, np.int32),
        primitive_hold=np.broadcast_to(np.asarray(hold, np.float32), shape),
        aim_point=np.asarray(env.batch.positions)[:, : shape[1]] + np.array([100.0, 0.0, 0.0]),
        has_aim_point=np.ones(shape, bool),
    )
    return action._replace(orders=orders)


def _hook_part(env: Level1Env, name: str) -> Any:
    hook, own = env._level0_hook, env.batch.hook_state[0]
    assert hook is not None
    return jax.tree_util.tree_unflatten(hook._tree, [own[n] for n in hook._names])[name]


@pytest.mark.parametrize("latency", [0.0, 0.0625, 0.1, 0.25])
def test_an_order_first_moves_the_learner_after_the_order_latency(latency: float) -> None:
    moved, env = _first_moves(latency)
    steps = latency_steps(latency, 0.1)
    early = waits_less(env.batch.keys, len(env.batch.team), steps)[:, : moved.shape[1]]
    assert np.array_equal(moved, math.ceil(steps) - early)
    if latency == 0.0625:
        assert set(moved.ravel().tolist()) == {0, 1}


def test_the_hold_that_level_1_orders_is_the_hold_that_the_motor_plays() -> None:
    env = _env_of(_plug("scripted"), heads=True, order_latency=0.0)
    learners = _learner_xy(env).shape[1]
    holds = np.where(np.arange(learners) % 2 == 0, 2.0, 0.4)
    env.step(_peeks(env, holds))
    motor = _hook_part(env, "motor")
    played = np.asarray(motor.primitive_hold)[:, :learners]
    np.testing.assert_allclose(played, np.broadcast_to(holds, played.shape))


def _looks_down(switches: Level0Switches | None = None) -> Level1Env:
    """Learners that look down and hold the trigger, in a round long enough for each to draw and rack its gun. Their
    opponents do not shoot."""
    return _env_of(_plug("looks down", switches), opponents="passive", episode_seconds=9.0)


def test_a_learner_whose_weapon_meets_a_wall_fires_no_rounds_with_weapon_lowering() -> None:
    # The view points 18 degrees down, so the floor is about 200 units from the eye along it. With a reach past
    # that, the floor is the wall the weapon meets and the weapon lowers.
    lowered = _looks_down(Level0Switches(weapon_lowering=True, weapon_reach=300.0))
    raised = _looks_down()
    # `_rounds_fired` reads the ammunition left, so a learner that fired no round still has what it started with.
    start = _rounds_fired(raised)
    for _ in range(70):
        lowered.step(no_action_batch(lowered))
        raised.step(no_action_batch(raised))
    assert (_rounds_fired(raised) < start).all(), (start, _rounds_fired(raised))
    assert (_rounds_fired(lowered) == start).all(), (start, _rounds_fired(lowered))


def test_a_long_attachment_meets_the_wall_sooner_than_the_bare_gun() -> None:
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    # The same view as above, about 200 units from the floor: the bare gun has no reach, 300 units of upgrades do.
    bare, long = (_looks_down(Level0Switches(weapon_lowering=True)) for _ in range(2))
    start = _rounds_fired(bare)
    engagement = next(h for h in long.batch.hooks if isinstance(h, JaxEngagement))
    assert engagement._guns is not None
    engagement._guns = engagement._guns._replace(length=jnp.full_like(engagement._guns.length, 300.0))
    for _ in range(70):
        bare.step(no_action_batch(bare))
        long.step(no_action_batch(long))
    assert (_rounds_fired(bare) < start).all(), (start, _rounds_fired(bare))
    assert (_rounds_fired(long) == start).all(), (start, _rounds_fired(long))


def test_level0s_stance_goes_into_the_batch_and_back_into_its_input() -> None:
    env = _play(_plug("crouches", Level0Switches(crouch=False)), ticks=2)
    learners = env.learners
    alive = np.asarray(env.batch.alive)[:, :learners]
    assert alive.any()
    assert (np.asarray(env.batch.state["crouched"])[:, :learners] == alive).all()
    # Without the crouch switch the motor has no eye state, and level 0 reads itself standing, as in its own
    # environment (`level0env.is_crouched`).
    assert not _read_crouched(env)[alive].any()
    low = _env_of(_plug("crouches", LEAN_AND_CROUCH))
    for _ in range(math.ceil(CROUCH_SECONDS / TICK) + 1):
        low.step(no_action_batch(low))
    # With it, once the eye has gone down, level 0 reads the motor's low stance.
    alive = np.asarray(low.batch.alive)[:, :learners]
    assert alive.any()
    assert _read_crouched(low)[alive].all()
    standing = _play(_plug("scripted"), ticks=2)
    assert not np.asarray(standing.batch.state["crouched"])[:, :learners].any()


def test_the_batch_sees_from_the_eye_the_motor_lowered() -> None:
    low = _env_of(_plug("crouches", LEAN_AND_CROUCH))
    for _ in range(math.ceil(CROUCH_SECONDS / TICK) + 1):
        low.step(no_action_batch(low))
    learners = low.learners
    alive = np.asarray(low.batch.alive)[:, :learners]
    assert alive.any()
    # The batch's sight looks from where the hook says each eye is: the learners' crouched eyes, the others' standing.
    offset = np.asarray(low.batch.state["eye_offset"])
    assert offset[:, :learners, 2][alive] == pytest.approx(CROUCH_EYE_HEIGHT)
    assert offset[:, learners:, 2] == pytest.approx(STAND_EYE_HEIGHT)
    standing = _play(_plug("scripted"), ticks=2)
    assert np.asarray(standing.batch.state["eye_offset"])[:, :learners, 2] == pytest.approx(STAND_EYE_HEIGHT)


def _shot_from(plug: Level0Plug, ticks: int = 10) -> np.ndarray[Any, Any]:
    """How far each living learner's shot start is from its position after `ticks` steps."""
    env = _play(plug, ticks)
    learners = env.learners
    state = env.batch.state
    alive = np.asarray(env.batch.alive)[:, :learners]
    offset: np.ndarray[Any, Any] = (
        np.asarray(state["shot_from"])[:, :learners] - np.asarray(state["positions"])[:, :learners]
    )
    return offset[alive]


def test_a_level0_lean_moves_the_learners_shot_start_and_the_rounds_that_land() -> None:
    lean = LEAN_AND_CROUCH
    # The opponents only stand there, so that every learner lives to fire, in enough rounds for some to hit.
    # The lean puts the shot start off the line to the opponent, so the two learners land different rounds. Both kill
    # it in the end, so compare step by step.
    leaning = _dealt_by_step(_plug("leans right", lean), opponents="passive", rounds=8)
    upright = _dealt_by_step(_plug("scripted", lean), opponents="passive", rounds=8)
    assert sum(leaning) > 0.0
    assert sum(upright) > 0.0
    assert leaning != upright, (leaning, upright)
    # With the lean switch off, the same order to lean changes no round. Both play without the pillar.
    off = _dealt_by_step(_plug("scripted"), opponents="passive", rounds=8)
    assert sum(off) > 0.0
    assert _dealt_by_step(_plug("leans right"), opponents="passive", rounds=8) == off
    # The shot start moves to the side of a leaning learner only, and only with the lean switch.
    assert (np.linalg.norm(_shot_from(_plug("leans right", lean)), axis=-1) > 5.0).all()
    assert (_shot_from(_plug("leans right")) == 0.0).all()
    assert (_shot_from(_plug("scripted", lean)) == 0.0).all()


def _hits_taken_behind_the_pillar(plug: Level0Plug, ticks: int = 80) -> float:
    """The health that the first learner of the first round loses to the opponent on the other side of the pillar."""
    env = _env_of(plug, episode_seconds=9.0)
    # The two are alone in their round: the second opponent stands where it shoots past the pillar.
    alive = np.array(env.batch.state["alive"])
    alive[0, [1, 3]] = False
    env.batch.state["alive"] = alive
    return float(sum(np.asarray(env.step(no_action_batch(env)).taken)[0, 0] for _ in range(ticks)))


def test_a_pillar_hides_an_upright_learner_and_not_a_leaning_one() -> None:
    # The learners hold their fire, so the opponent lives, and the round is long enough for it to draw its gun.
    lean = LEAN_AND_CROUCH
    assert _hits_taken_behind_the_pillar(_plug("holds fire", lean)) == 0.0
    assert _hits_taken_behind_the_pillar(_plug("leans right, holds fire", lean)) > 0.0


def _learners_crouched(env: Level1Env) -> np.ndarray[Any, Any]:
    crouched: np.ndarray[Any, Any] = np.asarray(env.batch.state["crouched"])[:, : env.learners]
    return crouched


def test_with_the_crouch_switch_a_learner_counts_as_crouched_only_once_its_eye_has_gone_down() -> None:
    env = _env_of(_plug("crouches", LEAN_AND_CROUCH))
    env.step(no_action_batch(env))
    # One step is less than half of the crouch time: the eye is still nearer the standing height.
    assert TICK < CROUCH_SECONDS / 2
    assert not _learners_crouched(env).any()
    for _ in range(math.ceil(CROUCH_SECONDS / TICK) - 1):
        env.step(no_action_batch(env))
    alive = np.asarray(env.batch.alive)[:, : env.learners]
    assert alive.any()
    assert (_learners_crouched(env) == alive).all()


@functools.cache
def _slide_run(slide: bool) -> tuple[bool, bool]:
    """Learners that sprint east on open ground and ask for a slide every step, with the stage's slide switch and level
    0's crouch switch: whether any learner slid, and whether the first learner of the first round counted as crouched
    at some step."""
    stage = LEVEL1[1].stage
    stage = dataclasses.replace(stage, features=dataclasses.replace(stage.features, slide=slide))
    ground = (-3000.0, -300.0, -20.0, 3000.0, 300.0, 0.0)
    # A wall between the first learner of the first round (x 512.5, running east) and the opponent at x 262.5
    # hides it, so it lives through its sprint and the slide after it.
    wall = (380.0, -300.0, 0.0, 400.0, 300.0, 300.0)
    field = build_field(_boxes(ground, wall), np.array([-2980.0, -280.0, 2980.0, 280.0]), (-100.0, 300.0))
    config = dataclasses.replace(_config(1), stage=stage)
    plug = Level0Plug(_sprints_and_slides, switches=Level0Switches(crouch=True))
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables(), level0=plug, hull_field=field)
    crouched = False
    for _ in range(25):
        env.step(no_action_batch(env))
        crouched |= bool(_learners_crouched(env)[0, 0])
    assert np.asarray(env.batch.alive)[0, 0]
    return bool((~np.isnan(np.asarray(_motor(env).slide_since))).any()), crouched


def test_a_slide_intent_slides_only_with_the_stage_slide_switch() -> None:
    assert _slide_run(True)[0]
    assert not _slide_run(False)[0]


def test_with_the_crouch_switch_a_slide_counts_as_crouched_without_a_crouch_intent() -> None:
    assert _slide_run(True)[1]
    assert not _slide_run(False)[1]


def test_a_respawned_learner_starts_level0_over() -> None:
    env = _env_of(_plug("counts"), stage=2)
    hook = env._level0_hook
    assert hook is not None
    learners = env.learners
    for step in range(1, 30):
        if step == 5:
            # The first learner of the first round dies, whoever wins the fights of the others.
            alive = np.array(env.batch.state["alive"])
            alive[0, 0] = False
            env.batch.state["alive"] = alive
        env.step(no_action_batch(env))
        back = np.asarray(env.batch.state["respawns"])[:, :learners] > 0
        if back.any():
            # The hook sees the respawn at its next step and starts that bot's level 0 from its first carry.
            env.step(no_action_batch(env))
            state = env.batch.hook_state[0]
            tree = jax.tree_util.tree_unflatten(hook._tree, [state[n] for n in hook._names])
            counts = np.asarray(tree["carry"].net.steps)
            assert (counts[back] == 1).all(), counts[back]
            assert (counts[~back] == step + 1).all(), counts[~back]
            return
    pytest.fail("no learner came back to life")


@functools.cache
def _run_east_at_a_wall() -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """The learners' places (steps + 1 x R x L x 2) while they run east for six steps, and their velocities before
    and after the last one. A wall stands 30 units east of the first learner's spawn in the first round (512.5, 0);
    every other way is clear."""
    ground = (-800.0, -300.0, -20.0, 800.0, 300.0, 0.0)
    wall = (545.0, -300.0, 0.0, 565.0, 300.0, 200.0)
    field = build_field(_boxes(ground, wall), np.array([-780.0, -280.0, 780.0, 280.0]), (-100.0, 300.0))
    config = _config(1)
    plug = _plug("east when ordered")
    env = Level1Env(_region_map(), config, 3, explosive_tables=_tables(), level0=plug, hull_field=field)
    places, velocities = [_learner_xy(env).copy()], []
    action = _to_another_area(env)
    for _ in range(6):
        env.step(action)
        places.append(_learner_xy(env).copy())
        velocities.append(np.array(_motor(env).walk.velocity)[:, : env.learners])
    return np.stack(places), np.stack(velocities[-2:])


def test_an_order_through_a_wall_stops_the_learner_at_the_wall() -> None:
    places, _ = _run_east_at_a_wall()
    start, moved = places[0], places[-1][..., 0] - places[0][..., 0]
    # Five steps from a stand: about 66 units east in the open, stopped by the wall's west face.
    assert (moved[:, 1] > 45.0).all(), moved
    assert (start[:, 0, 0] + moved[:, 0] < 545.0 - 10.0).all(), moved


def test_a_learner_that_a_wall_stops_in_level_1_keeps_only_the_speed_it_made() -> None:
    places, (before, velocity) = _run_east_at_a_wall()
    made = (places[-1] - places[-2]) / TICK
    np.testing.assert_allclose(velocity[0, 0], made[0, 0], atol=0.5)
    # The others keep the speed at the end of the tick. The way they made is the mean over it, so it lies between the
    # speeds at its start and its end.
    low, high = np.minimum(before, velocity), np.maximum(before, velocity)
    open_way = np.ones(made.shape[:2], bool)
    open_way[0, 0] = False
    assert (made[open_way] >= low[open_way] - 0.05).all(), (before, made, velocity)
    assert (made[open_way] <= high[open_way] + 0.05).all(), (before, made, velocity)
    # Only the first learner of the first round meets the wall, head-on: no speed is left toward it.
    toward_wall = velocity[..., 0].ravel()
    assert abs(toward_wall[0]) < 1.0, velocity
    assert toward_wall[1:].tolist() == pytest.approx([RUN_SPEED] * (toward_wall.size - 1), rel=0.01)


def test_a_bot_moves_by_the_weight_of_its_drawn_kit() -> None:
    env = _env_of(_plug("east when ordered"))
    heavy = np.asarray(weightmotion.curves_at(320.0), np.float32)
    assert not np.allclose(np.asarray(_motor(env).motion), heavy)
    env.batch.state["kit_motion"] = np.tile(heavy, (*np.asarray(env.batch.state["alive"]).shape, 1))
    env.step(no_action_batch(env))
    np.testing.assert_allclose(np.asarray(_motor(env).motion), np.broadcast_to(heavy, _motor(env).motion.shape))


def test_level1_envs_casts_the_learners_ray_ring_on_the_region_hull_field() -> None:
    mesh = load_collision_mesh(BSP)
    sources = {"fixture_checkpoint": RegionSource(_source(), mesh)}
    (env,) = level1_envs(sources, _config(0), 5, count=1, level0=Level0Plug(scripted_level0), rays=8)
    hook = env._level0_hook
    assert hook is not None
    env.step(no_action_batch(env))
    positions = jnp.asarray(np.asarray(env.batch.positions)[0, : env.learners])
    ring = np.asarray(own_rays(hook.field, positions, jnp.zeros(env.learners), 8))
    # The fixture's walls are within the ray range of every spot in it, so the ring is not open space.
    assert (ring[..., 0] < 1.0).any()


@functools.cache
def _learners_in_a_yard() -> tuple[Any, HullField]:
    """Level 0 episodes with a ring of eight rays in a yard, and the yard's hull field."""
    source = _yard("yard_coop")
    config = replace(
        Level0Config(batch=3, episode_seconds=2.0, rays=8),
        region_sources={"yard_coop": source},
        region_count=1,
        held_out=(),
    )
    region = config.maps()[0]
    assert isinstance(region, Region)
    field = region_hull_field(region, source)
    assert field is not None
    return level0env.reset(jax.random.key(3), config)[0], field


@pytest.mark.parametrize("step", [32.0, 48.0])
@pytest.mark.parametrize("crouch", [False, True])
def test_the_hook_ray_ring_equals_the_ring_level0_casts_on_the_same_field(step: float, crouch: bool) -> None:
    state, field = _learners_in_a_yard()
    # The ring settings as a reset with `ray_step` and `ray_crouch` puts them in the state; a reset for each compiles
    # for 8 s.
    state = state._replace(ray_reach=reach_samples(step), ray_heights=stance_heights(crouch))
    # The whole ring cast from where the learners stand.
    state = jax.vmap(
        lambda s: level0env._sweep(s, True), in_axes=(level0env.EPISODE_AXES,), out_axes=level0env.EPISODE_AXES
    )(state)
    learner = jax.tree.map(lambda a: a[:, level0env.LEARNER], state.motors)
    ring = np.asarray(own_rays(field, learner.position, learner.yaw, 8, step=step, crouch=crouch))
    cast = np.stack([np.asarray(v) for v in (state.ray_dist, state.ray_floor, state.ray_low)], axis=-1)
    # Level 0 reads the field as packed heights (a quarter unit apart); the hook reads it whole.
    np.testing.assert_allclose(ring, cast, atol=0.01)
    assert (cast[..., 0] < 1.0).any()


def test_an_aim_punch_in_the_batch_state_lifts_a_stock_bots_rounds_above_its_view() -> None:
    from mapgen.sim.jaxbatch import JaxEngagement  # noqa: PLC0415

    core = {
        "view": jnp.asarray([[0.0, 0.0], [np.nan, np.nan]], jnp.float32),
        "positions": jnp.asarray([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], jnp.float32),
        "aim_punch": jnp.asarray([1.5, 0.0], jnp.float32),
        "kick_ahead": jnp.zeros((2, 2), jnp.float32),
    }
    error = np.asarray(JaxEngagement._view_error(core, jnp.asarray([1, 0])))
    assert error[0, 0] == pytest.approx(0.0)
    assert error[0, 1] == pytest.approx(math.radians(1.5))
    assert np.isnan(error[1]).all()


def test_a_learner_holding_the_trigger_in_level_1_kicks_its_view_up_by_each_round() -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    climb = parity_world.climb_level1()
    # The weapon's vertical kick is 2 to 3 degrees a round, and 45 to 60 percent of it turns the view.
    assert 0.5 < climb < 4.0


def test_a_learners_aim_punch_builds_up_and_clears_on_respawn_but_never_reaches_the_engagement() -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    held = parity_world.hold_level1()
    assert held.own_punch > 0.0
    assert held.bullet_punch == 0.0
    assert parity_world.hold_level1(respawn=True).own_punch == 0.0


def test_the_rounds_of_a_burst_held_in_level_1_land_as_without_recoil_when_the_view_holds_still() -> None:
    from tests.sim import parity_world  # noqa: PLC0415

    # The whole kick goes to the aim punch, so the view holds still. A round that left up by the punch of
    # the third round already would pass over the enemy's head.
    still = parity_world.hold_level1(ticks=18, punch_share=1.0)
    none = parity_world.hold_level1(ticks=18, punch_share=1.0, kick=0.0)
    assert still.own_punch > 5.0
    assert none.own_punch == 0.0
    burst = still.lost[int(np.argmax(still.lost > 0.0)) :]
    assert len(burst) >= 10
    assert (burst > 0.0).all()
    assert still.lost.tolist() == none.lost.tolist()


def test_the_batch_knows_which_way_each_bodys_motor_faces() -> None:
    env = _play(Level0Plug(scripted_level0), ticks=2)
    learners = env.learners
    alive = np.asarray(env.batch.alive)[:, :learners]
    assert alive.any()
    body, view = np.asarray(env.batch.state["body_yaw"]), np.asarray(env.batch.state["view"])
    np.testing.assert_array_equal(body[:, :learners][alive], view[:, :learners, 0][alive])
    assert np.isfinite(body[:, :learners][alive]).all()
