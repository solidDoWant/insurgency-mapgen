"""Level 1 reaches the launcher through its throw head: the shot flies from the bot and costs its round."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0launcher
from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS, ExplosiveFeatures
from mapgen.sim.guns import GUNS
from mapgen.sim.jaxexplosives import JaxExplosives
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.launcher_flight import KIT_LAUNCHERS, under_gun
from mapgen.sim.launchers import load_table
from mapgen.sim.level0hook import Level0Hook, Level0Switches, scripted_level0
from mapgen.sim.level0io import Level0Input
from mapgen.sim.level0order import Order
from mapgen.sim.level1env import DEFAULT_KIT, Action, Level0Plug, Level1Env, Observation
from mapgen.sim.level1heads import LAUNCHER_KIND_INDEX, THROW_KINDS, head_masks
from tests.sim.test_level0hook import _fixture_field
from tests.sim.test_level1env import _config, _region_map, _tables
from tests.sim.test_level1policy import _two_away
from tests.sim.test_level1utility import _blast_tick, _thrower

pytestmark = pytest.mark.xdist_group("level1trainer")

LAUNCHER = KINDS.index("launcher")


def _env(launcher: bool, level0: Level0Plug | None = None) -> Level1Env:
    kit = (*DEFAULT_KIT, ("launcher", 1)) if launcher else DEFAULT_KIT
    config = _config(0, contract=True, heads=True, area_rows=6, kit=kit)
    features = replace(config.stage.features, explosives=ExplosiveFeatures(frag=True, smoke=True, launcher=launcher))
    stage = replace(config.stage, features=features)
    env = Level1Env(
        _region_map(),
        replace(config, stage=stage, episode_seconds=6.0),
        3,
        explosive_tables=_tables(),
        level0=level0,
        hull_field=None if level0 is None else _fixture_field(),
    )
    env.play(None, seconds=0.5)
    return env


def test_a_launcher_choice_of_the_throw_head_fires_the_round_and_it_goes_off() -> None:
    env = _env(launcher=True)
    obs = env.observation()
    assert (np.asarray(obs.explosives_held)[..., LAUNCHER] == 1).all()
    assert np.asarray(head_masks(obs)["throw"])[..., 1:].any()
    start = int(np.asarray(obs.area)[0, 0])
    target = _two_away(env, start)
    env.play(_thrower(env, LAUNCHER, target), seconds=5.0)
    assert (np.asarray(env.observation().explosives_held)[..., LAUNCHER] == 0).all()
    assert _blast_tick(env) > 0


def test_the_throw_head_offers_no_launcher_shot_with_the_launcher_switch_off() -> None:
    env = _env(launcher=False)
    obs = env.observation()
    assert (np.asarray(obs.explosives_held)[..., LAUNCHER] == 0).all()
    mask = np.asarray(head_masks(obs)["throw"])[..., 1:]
    per_kind = mask.reshape(*mask.shape[:-1], len(THROW_KINDS), -1)
    assert not per_kind[..., LAUNCHER_KIND_INDEX, :].any()


def _marksman(turn: float, *, gun_aim: bool = False) -> Level0Plug:
    """A level 0 that stands, turns its view to the point of its order plus `turn` degrees, and presses fire only with
    a launcher that its inputs show as out, up and loaded."""

    def level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        intents, carry = scripted_level0(params, carry, own, order)
        line = order.aim_point - own.position - jnp.array([0.0, 0.0, 64.0])
        yaw = jnp.degrees(jnp.arctan2(line[1], line[0])) + turn
        pitch = jnp.degrees(jnp.arctan2(line[2], jnp.hypot(line[0], line[1])))
        off = jnp.array([(yaw - own.view[0] + 180.0) % 360.0 - 180.0, pitch - own.view[1]])
        steady = (jnp.abs(off) < 0.5).all()
        up = own.launcher_out & ~own.launcher_switching & ~own.reloading & (own.ammo_estimate > 0)
        return intents._replace(view_change=off.astype(jnp.float32), fire=order.fire & up & steady), carry

    return Level0Plug(level0, switches=Level0Switches(launcher=True, gun_aim=gun_aim))


def _orders(env: Level1Env, area: int, wanted: Callable[[int], bool]) -> Callable[[Observation], Action]:
    """The scripted thrower, but it orders the launcher at `area` at every decision for which `wanted(tick)` holds."""
    centre = np.asarray(next(a for a in env.sim_map.areas if a.id == area).center, np.float32)

    def policy(obs: Observation) -> Action:
        on = wanted(int(env.batch.tick))
        action = _thrower(env, LAUNCHER if on else -1, area if on else -1)(obs)
        shape = np.asarray(obs.alive).shape
        orders = action.orders._replace(
            aim_slot=jnp.full(shape, -1, jnp.int32),
            aim_agent=jnp.full(shape, -1, jnp.int32),
            has_aim_point=jnp.full(shape, on),
            aim_point=jnp.broadcast_to(jnp.asarray(centre), (*shape, 3)),
            fire=jnp.full(shape, on),
            # The heads give the whole order, the aim and the fire too.
            active=jnp.full(shape, on),
            throw_only=jnp.zeros(shape, jnp.bool_),
        )
        return action._replace(orders=orders)

    return policy


def _explosives(env: Level1Env) -> dict[str, np.ndarray]:
    own = next(o for h, o in zip(env.batch.hooks, env.batch.hook_state, strict=True) if isinstance(h, JaxExplosives))
    slot = np.asarray(own["command_state"]).shape[1] - len(env.batch.team) + int(env._players[0])
    return {k: np.asarray(own[k])[0, slot] for k in ("launch_point", "launch_origin", "blast_tick")}


@pytest.mark.parametrize("turn", [0.0, 60.0])
def test_level_0_takes_the_launcher_out_and_the_round_follows_its_view(turn: float) -> None:
    env = _env(launcher=True, level0=_marksman(turn))
    area = _two_away(env, int(np.asarray(env.observation().area)[0, 0]))
    policy = _orders(env, area, lambda _: True)
    start = int(env.batch.tick)
    learner = int(env._players[0])
    shot_at, view = None, None
    while shot_at is None and int(env.batch.tick) < start + 50:
        view = np.asarray(env.batch.state["view"])[0, learner]
        env.play(policy, seconds=TICK)
        # The bots fire no gun while the launcher is in their hands.
        if np.asarray(env.observation().explosives_held)[0, 0, LAUNCHER] == 0:
            shot_at = int(env.batch.tick)
    assert shot_at is not None
    assert view is not None
    times = level0launcher.times_of("weapon_rpg7")
    # The rifle is put away first, then the launcher comes out.
    holster = GUNS["weapon_m4a1"].holster
    assert holster is not None
    assert (shot_at - start) * TICK >= holster + times.take_out
    fired = _explosives(env)
    line = fired["launch_point"] - fired["launch_origin"]
    yaw = np.degrees(np.arctan2(line[1], line[0]))
    # The rocket's own wobble turns it by a few degrees; an aim of the explosives' own would ignore `turn`.
    assert abs((yaw - view[0] + 180.0) % 360.0 - 180.0) < 10.0


def test_a_launcher_that_points_beside_the_view_sends_its_round_along_itself() -> None:
    env = _env(launcher=True, level0=_marksman(60.0, gun_aim=True))
    area = _two_away(env, int(np.asarray(env.observation().area)[0, 0]))
    policy, learner = _orders(env, area, lambda _: True), int(env._players[0])
    beside: list[float] = []
    for _ in range(50):
        env.play(policy, seconds=TICK)
        line = np.asarray(env.batch.state["launch_direction"])[0, learner]
        if np.isfinite(line).all():
            yaw = np.degrees(np.arctan2(line[1], line[0]))
            beside.append((yaw - np.asarray(env.batch.state["view"])[0, learner, 0] + 180.0) % 360.0 - 180.0)
    assert beside
    # The turn moved the free aim of the launcher, whose edge is 10.25 degrees, ahead of the view.
    assert 2.0 < max(np.abs(beside)) < 10.25


def test_an_order_that_ends_before_the_shot_puts_the_launcher_away_unfired() -> None:
    env = _env(launcher=True, level0=_marksman(0.0))
    area = _two_away(env, int(np.asarray(env.observation().area)[0, 0]))
    start = int(env.batch.tick)
    env.play(_orders(env, area, lambda tick: tick < start + 5), seconds=5.0)
    assert (np.asarray(env.observation().explosives_held)[0, 0, LAUNCHER]) == 1
    free = np.asarray(env.batch.state["hands_free_at"])[0, int(env._players[0])]
    assert start * TICK < free < int(env.batch.tick) * TICK


def test_the_hands_go_through_the_measured_times_of_the_launcher() -> None:
    times = level0launcher.Times(take_out=1.0, put_away=0.5, put_away_after_fire=0.3, reload=2.0)
    hands, held, shown = level0launcher.fresh((1,)), 2, []
    for k in range(60):
        now = jnp.float32(k * TICK)
        hands = level0launcher.step(
            hands,
            times,
            wants=jnp.array([True]),
            held=jnp.array([held]),
            free=jnp.array([True]),
            now=now,
            holster=jnp.array([0.5]),
        )
        if bool(level0launcher.ready(hands, now)[0]):
            shown.append(k)
            held -= 1
    # The gun is away after 0.5 s and the launcher out 1 s later; the shot is seen a step later, then 2 s of reload.
    assert shown == [15, 36]
    assert not bool(hands.out[0])


def test_each_bot_takes_out_the_launcher_of_its_kit_in_its_own_time() -> None:
    times, count = level0launcher.kit_times(), len(KIT_LAUNCHERS)
    hands = level0launcher.step(
        level0launcher.fresh((count,)),
        times,
        wants=jnp.array([True] * count),
        held=jnp.array([1] * count),
        free=jnp.array([True] * count),
        now=jnp.float32(0.0),
        holster=jnp.array([0.5] * count),
    )
    alone = [level0launcher.times_of(name).take_out for name in KIT_LAUNCHERS]
    # The rows of one launcher have the same times: three M79, five M203 and two GP-25.
    assert len(set(alone)) == len({load_table()[name]["weapon"].split("_")[1] for name in KIT_LAUNCHERS})
    # The gun stays in the hands for a launcher under it, so there is no holster.
    away = [0.0 if under_gun(load_table()[name]) else 0.5 for name in KIT_LAUNCHERS]
    np.testing.assert_allclose(np.asarray(hands.until), [a + t for a, t in zip(away, alone, strict=True)], rtol=1e-6)


def test_a_bot_puts_its_empty_rpg_away_before_the_launcher_under_its_gun_comes_out() -> None:
    rpg, m203 = KIT_LAUNCHERS.index("weapon_rpg7"), KIT_LAUNCHERS.index("weapon_m203_he+underbarrel_m203_he")
    first, second = (level0launcher.times_of(KIT_LAUNCHERS[row]) for row in (rpg, m203))
    hands, held, shots = level0launcher.fresh((1,)), 3, []
    for k in range(200):
        now = jnp.float32(k * TICK)
        launcher = jnp.array([rpg if held == 3 else m203])
        row = level0launcher.hands_on(hands, launcher)
        hands = level0launcher.step(
            hands,
            level0launcher.Times(*(cell[row] for cell in level0launcher.kit_times())),
            wants=jnp.array([True]),
            held=jnp.array([held]),
            free=jnp.array([True]),
            now=now,
            holster=jnp.array([0.5]),
            launcher=launcher,
        )
        if bool(level0launcher.ready(hands, now)[0]):
            shots.append((k * TICK, int(hands.launcher[0])))
            held -= 1
    assert [row for _, row in shots] == [rpg, m203, m203]
    times = np.diff([0.0, *(at for at, _ in shots)])
    due = [0.5 + first.take_out, first.put_away_after_fire + second.take_out, second.reload]
    # Each move starts and ends on a step.
    np.testing.assert_allclose(times, due, atol=4 * TICK)
    assert not bool(hands.out[0])


def test_the_hands_are_free_after_a_launcher_under_a_gun_without_a_second_draw() -> None:
    hands = level0launcher.fresh((1,))._replace(until=np.array([5.0], np.float32))
    assert float(level0launcher.hands_free_at(hands, 0.0, 4.0)[0]) == pytest.approx(5.0)
    assert float(level0launcher.hands_free_at(hands, 0.0, 4.0, 0.6)[0]) == pytest.approx(4.4)


def test_a_launcher_that_was_put_away_empty_is_reloaded_before_its_next_shot() -> None:
    times = level0launcher.times_of("weapon_m79")

    def step(hands: Any, now: float, *, held: int, wants: bool) -> Any:
        return level0launcher.step(
            hands,
            times,
            wants=jnp.array([wants]),
            held=jnp.array([held]),
            free=jnp.array([True]),
            now=jnp.float32(now),
            holster=jnp.array([0.0]),
        )

    hands = step(level0launcher.fresh((1,)), 0.0, held=6, wants=True)
    hands = step(hands, 2.0, held=6, wants=True)
    assert bool(level0launcher.ready(hands, 2.0)[0])
    # It fires while its order ends: away without a reload.
    hands = step(hands, 2.1, held=5, wants=False)
    assert not bool(hands.out[0])
    hands = step(hands, 5.0, held=5, wants=True)
    up = 5.1 + times.take_out
    hands = step(hands, up, held=5, wants=True)
    assert bool(hands.reloading[0])
    assert not bool(level0launcher.ready(hands, up)[0])
    loaded = up + times.reload
    assert float(hands.until[0]) == pytest.approx(loaded)
    assert bool(level0launcher.ready(step(hands, loaded + 0.1, held=5, wants=True), loaded + 0.1)[0])


def test_a_law_is_taken_out_and_put_away_in_the_times_of_its_own_view_model() -> None:
    times = level0launcher.times_of("weapon_law")
    assert times == level0launcher.Times(1.0468, 1.0, 1.2903, 0.0, True)
    assert tuple(float(column[KIT_LAUNCHERS.index("weapon_law")]) for column in level0launcher.kit_times()) == (
        pytest.approx([float(cell) for cell in times])
    )


class _Pressed(NamedTuple):
    fire: Any
    bipod: Any


def test_a_launcher_in_the_hands_blocks_no_jump_and_deploys_no_bipod_of_the_gun() -> None:
    # Two learners, the first with its launcher out, and a scripted bot. The hands of all three are busy.
    hands = level0launcher.fresh((2,))._replace(out=jnp.array([True, False]))
    has_bipod = SimpleNamespace(has_bipod=jnp.array([True, True]))
    hook: Any = SimpleNamespace(
        _players=jnp.arange(3), _learners=2, recoil_tables=has_bipod, _recoil_in_hand=lambda core: has_bipod
    )
    core = {"hands_free_at": jnp.full(3, 2.0)}
    asked: Any = _Pressed(fire=jnp.zeros(3, bool), bipod=jnp.ones(3, bool))
    now = jnp.float32(1.0)
    assert Level0Hook._no_throw_runs(hook, core, hands, now).tolist() == [True, False, False]
    assert Level0Hook._no_throw_runs(hook, core, None, now).tolist() == [False, False, False]
    assert Level0Hook._bipod_in_hand(hook, core, asked, hands, now).bipod.tolist() == [False, True, False]
    assert Level0Hook._bipod_in_hand(hook, core, asked, None, now).bipod.tolist() == [True, True, False]


def test_a_learner_that_reloads_its_launcher_counts_as_reloading() -> None:
    # Two learners and a scripted bot: the first reloads its launcher, the bot its gun.
    hands = level0launcher.fresh((2,))._replace(reloading=jnp.array([True, False]))
    hook: Any = SimpleNamespace(_players=jnp.arange(3), _learners=2)
    core = {"reloading": jnp.array([False, False, True])}
    assert Level0Hook._reloads(hook, core, hands).tolist() == [True, False, True]
    assert Level0Hook._reloads(hook, core, None).tolist() == [False, False, True]
