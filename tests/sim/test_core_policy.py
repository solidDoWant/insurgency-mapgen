"""A model of the simulator's core reads the same inputs in the game as in its training, except the named ones."""

from __future__ import annotations

import dataclasses
import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.core_policy import (
    CORE_OUTPUTS,
    LOWER_DIR,
    CoreModel,
    CoreModelError,
    _in_view,
    core_inputs,
    core_intents,
    input_vectors,
    load_core_model,
    missing_inputs,
    unreported,
    weapon_ids,
)
from mapgen.sim.core import train_runner
from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    MAX_PITCH_DELTA_DEG,
    MAX_YAW_DELTA_DEG,
    PICKUP_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
)
from mapgen.sim.core.checkpoint import META_NAME, compute_checkpoint_digest, load_core_policy, save_core_checkpoint
from mapgen.sim.core.explosives import DEFAULT_THROW_SPEED, view_throw_velocity
from mapgen.sim.core.hierarchy import eval_frozen_policy_single
from mapgen.sim.core.map_bridge import (
    MapSpec,
    default_game_weapon_stats_doc,
    default_game_weapon_timings_doc,
    extract_weapon_row,
    map_spec_from_simmap,
)
from mapgen.sim.core.movement import MAX_VIEW_PITCH, _apply_view_fractions
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import STANCE_CROUCH, STANCE_PRONE, TEAM_SECURITY, BucketCaps, SimState
from mapgen.sim.core.step import build_obs, obs_dim, sim_reset
from mapgen.sim.core.train_runner import DEFAULT_STRIDES, CoreLevel, CoreTrainConfig, _build_checkpoint_extra_meta
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.policy import BodyState, CarriedGun, Contact, GunCount, ObjectiveState, Observation, Shot, Sound
from mapgen.sim.rl_trainer_core import ActionDistMode, RecurrentActorCritic, TrainerConfig, init_train_state
from tests.sim.test_core_map_bridge import _corridor_simmap

RAYS = 16
MAGAZINE = 30
# In the hands of player 0 in each round.
GUNS = ("weapon_akm", "weapon_svd", "weapon_m249")
WIDTH = obs_dim(BucketCaps(rays=RAYS))
# The inputs and outputs of a level-0 model without and with pick-up orders.
PLAIN = (WIDTH, FLAT_ACTION_DIM)
PICKUP = (WIDTH + PICKUP_ORDER_OBS_DIM, PICKUP_ACTION_DIM)
HEARD = {"loudest_shot", "loudest_footstep"}


ENV = EnvSpec(
    obs_spec=ArraySpec(shape=(WIDTH,), dtype=jnp.float32),
    action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
    batch_size=1,
    num_agents=1,
    max_episode_steps=2,
)


def save_model(
    path: Path,
    extra: dict[str, Any] | None = None,
    dist: ActionDistMode = "tanh_gaussian",
    level: CoreLevel = "level1",
    seed: int = 0,
    *,
    sizes: tuple[int, int] = PLAIN,
) -> Path:
    """A tiny untrained model in core's own format."""
    inputs, outputs = sizes

    def reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        return jnp.zeros(1), jnp.zeros((1, inputs), jnp.float32)

    env = replace(
        ENV, obs_spec=replace(ENV.obs_spec, shape=(inputs,)), action_spec=replace(ENV.action_spec, shape=(outputs,))
    )
    state = init_train_state(jax.random.key(seed), env, reset, None, TrainerConfig(hidden_dim=8, action_dist=dist))
    # Inputs whose mean in the training is not 0, as after a real run.
    mean = jnp.linspace(-0.5, 0.5, inputs)
    state = state._replace(obs_stats=state.obs_stats._replace(mean=mean, var=jnp.full(inputs, 0.25)))
    return save_core_checkpoint(
        path,
        state,
        level=level,
        obs_dim=inputs,
        action_dim=outputs,
        config=CoreTrainConfig(num_rays=RAYS, hidden_dim=8, action_dist=dist),
        step=1,
        prng_key=jax.random.key(1),
        extra_meta=extra,
    )


@pytest.fixture(scope="module")
def saved(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return save_model(tmp_path_factory.mktemp("model") / "latest")


@pytest.fixture(scope="module")
def model(saved: Path) -> CoreModel:
    return load_core_model(saved)


@pytest.fixture(scope="module")
def spec() -> MapSpec:
    return map_spec_from_simmap(replace(_corridor_simmap(), doors=()), num_agents=4, num_rays=RAYS)


@pytest.fixture(scope="module")
def situation(spec: MapSpec) -> SimState:
    return jax.jit(lambda: rounds(spec))()


def rounds(spec: MapSpec) -> SimState:
    """Three rounds of core with its own sight and rays, where each input that the plugin lacks has its own value.

    Slots 0 and 1 attack. Player 0 looks at the enemies in the first two rounds and away from them in the third."""
    state, _ = sim_reset(jax.random.key(3), spec.tables, spec.config, batch_size=3, rules=spec.rules)
    state = state._replace(tick=jnp.asarray([5, 700, 8000], jnp.int32))
    a = state.agents
    own, enemies = jnp.asarray([True, False, False, False]), jnp.asarray([False, False, True, True])
    agents = a._replace(
        pos=a.pos.at[:, 2:].set(jnp.asarray([[400.0, 40.0, 24.0], [560.0, 120.0, 0.0]])),
        vel=jnp.where(own[:, None], jnp.asarray([90.0, -40.0, 12.0]), jnp.asarray([150.0, 20.0, 0.0]))
        * jnp.ones_like(a.vel),
        yaw=a.yaw.at[:, 0].set(jnp.asarray([10.0, -30.0, 170.0])),
        pitch=a.pitch.at[:, 0].set(jnp.asarray([5.0, -12.0, 3.0])),
        health=a.health.at[:, 0].set(64.0),
        alive=jnp.ones_like(a.alive),
        stance=jnp.where(own, STANCE_PRONE, STANCE_CROUCH).astype(jnp.int8) * jnp.ones_like(a.stance),
        stamina=a.motor.stamina_max * 0.4,
        on_ground=jnp.broadcast_to(~own, a.on_ground.shape),
        motor=a.motor._replace(
            lean=jnp.full_like(a.motor.lean, 0.5), crouch_frac=jnp.full_like(a.motor.crouch_frac, 0.7)
        ),
        weapon=a.weapon._replace(
            weapon_id=a.weapon.weapon_id.at[:, 0].set(jnp.asarray([weapon_ids()[name] for name in GUNS])),
            sights_up=jnp.full_like(a.weapon.sights_up, 0.6),
            ammo_in_clip=jnp.full_like(a.weapon.ammo_in_clip, 17),
            ammo_reserve=jnp.full_like(a.weapon.ammo_reserve, 2 * MAGAZINE),
            reload_kind=a.weapon.reload_kind.at[:, 0].set(jnp.asarray([0, 1, 0], jnp.int8)),
            fire_cooldown=jnp.where(enemies, 0.05, 0.0) * jnp.ones_like(a.weapon.fire_cooldown),
        ),
        frag_stock=jnp.full_like(a.frag_stock, 3),
        throw_busy_timer=jnp.full_like(a.throw_busy_timer, 1.0),
    )
    seen = step_perception(
        jax.random.key(9), agents, state.perception, state.world, spec.tables, spec.config, tick=state.tick
    )
    return state._replace(
        agents=agents,
        perception=seen._replace(
            blind_ticks=jnp.full_like(seen.blind_ticks, 5),
            # A deaf player hears nothing, so one round only.
            deaf_ticks=seen.deaf_ticks.at[1].set(5),
            suppression=jnp.full_like(seen.suppression, 40.0),
        ),
        objectives=state.objectives._replace(
            stage=jnp.asarray([0, 1, 1], jnp.int16),
            capture_progress=jnp.full(3, 0.5, jnp.float32),
            cache_health=jnp.full(3, 30.0, jnp.float32),
            counterattack=jnp.ones(3, jnp.bool_),
        ),
    )


def reports(state: SimState, spec: MapSpec) -> list[Observation]:
    """What the plugin would report of player 0 of each round: world places, and enemies on all sides."""
    a = jax.device_get(state.agents)
    shift = np.append(np.asarray(spec.origin_xy, np.float64), 0.0)

    def place(row: int, slot: int) -> tuple[float, float, float]:
        x, y, z = (float(v) for v in a.pos[row, slot] + shift)
        return (x, y, z)

    return [
        Observation(
            time=int(state.tick[row]) * spec.config.dt,
            player=5 + row,
            position=place(row, 0),
            nav_area=0,
            view=(float(a.yaw[row, 0]), -float(a.pitch[row, 0])),
            health=int(a.health[row, 0]),
            enemies=tuple(Contact(slot, place(row, slot)) for slot in (2, 3)),
            allies=(Contact(1, place(row, 1)),),
            objective=ObjectiveState(
                int(state.objectives.stage[row]),
                (0.0, 0.0, 0.0),
                float(state.objectives.capture_progress[row]),
                contested=False,
                counterattack=bool(state.objectives.counterattack[row]),
            ),
            body=BodyState(
                velocity=(float(a.vel[row, 0, 0]), float(a.vel[row, 0, 1]), float(a.vel[row, 0, 2])),
                stance=int(a.stance[row, 0]),
                on_ground=bool(a.on_ground[row, 0]),
                stamina=float(a.stamina[row, 0] / a.motor.stamina_max[row, 0]),
                lean=float(a.motor.lean[row, 0]),
                crouch_share=float(a.motor.crouch_frac[row, 0]),
                sights=float(a.weapon.sights_up[row, 0]),
                frags=int(a.frag_stock[row, 0]),
                throw_left=float(a.throw_busy_timer[row, 0]),
            ),
            gun=gun,
            guns=(CarriedGun("weapon_m9", gun), CarriedGun(GUNS[row], gun, held=True)),
            sounds=tuple(
                Sound(
                    3,
                    place(row, slot),
                    float(np.hypot(*a.vel[row, slot, :2])) if a.on_ground[row, slot] else 0.0,
                    Shot("weapon_ak74", 5.0, new=bool(a.weapon.fire_cooldown[row, slot] > 0)),
                )
                for slot in (2, 3)
            ),
        )
        for row in range(3)
        for gun in (GunCount(16, 2, MAGAZINE, bool(a.weapon.reload_kind[row, 0]), chambered=True),)
    ]


def test_the_table_names_each_input_of_core() -> None:
    assert sum(field.width for field in core_inputs(RAYS)) == WIDTH
    assert sum(field.width for field in core_inputs(0)) == obs_dim(replace(BucketCaps(), rays=0))


def test_each_weapon_has_the_row_of_core(spec: MapSpec) -> None:
    table = spec.tables.weapon_tables
    doc = default_game_weapon_stats_doc()
    cocking = default_game_weapon_timings_doc()["cocking"]
    weapons = doc["weapons"]
    ammo = doc["ammo"]
    assert len(weapon_ids()) == len(table.clip_size)
    for name, row in weapon_ids().items():
        vals = weapons[name]["values"]
        if "rounds_per_minute" in vals:
            rpm = vals["rounds_per_minute"]
            assert float(table.fire_interval[row]) == pytest.approx(max(1 / 64, 60 / rpm)), name
        else:
            parsed = extract_weapon_row(weapons[name], ammo, weapon_name=name, cocking_map=cocking)
            assert parsed is not None, name
            assert float(table.fire_interval[row]) == pytest.approx(float(parsed["interval"])), name


def test_only_the_named_inputs_differ_from_the_training(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    ticks = spec.rules.round_time_ticks
    inputs = jax.jit(lambda state: build_obs(state, spec.config, max_ticks=ticks, tables=spec.tables))
    core = np.asarray(inputs(situation))[:, 0]
    game = np.asarray(input_vectors(reports(situation, spec), TEAM_SECURITY, spec, model))
    missing = missing_inputs(RAYS)
    differs = {int(i) for i in np.flatnonzero((np.abs(core - game) > 1e-4).any(axis=0))}
    # A deaf player of core hears nothing, and the plugin doesn't tell that a puppet is deaf.
    heard = _places("loudest_shot") + _places("loudest_footstep")
    assert differs == set(missing) | set(heard)
    np.testing.assert_allclose(core[[0, 2]][:, heard], game[[0, 2]][:, heard], atol=1e-4)
    assert not core[1, heard].any()
    for place, field in missing.items():
        # Without an enemy in sight, core gives no stance either.
        assert set(game[:, place].tolist()) == {field.stand_in}, field.name
    # An input that is 0 on both sides would prove nothing.
    start = 0
    for field in core_inputs(RAYS):
        # The players of the situation are in the air, so that a wrong stand-in shows.
        assert field.gap or field.name == "on_ground" or core[:, start : start + field.width].any(), field.name
        start += field.width


def _places(name: str) -> list[int]:
    start = 0
    for field in core_inputs(RAYS):
        if field.name == name:
            return list(range(start, start + field.width))
        start += field.width
    raise KeyError(name)


def _hears(spec: MapSpec, model: CoreModel, o: Observation, *sounds: Sound) -> tuple[list[float], list[float]]:
    """The inputs of the loudest shot and step: ahead, right, loudness. Nothing else of the vector may change."""
    silent, vector = np.asarray(
        input_vectors([replace(o, sounds=()), replace(o, sounds=sounds)], TEAM_SECURITY, spec, model)
    )
    shot, step = _places("loudest_shot"), _places("loudest_footstep")
    assert not silent[shot + step].any()
    assert set(np.flatnonzero(silent != vector)) <= {*shot, *step}
    return vector[shot].tolist(), vector[step].tolist()


def test_a_puppet_hears_by_the_rule_of_core(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    me = replace(reports(situation, spec)[0], view=(0.0, 0.0), enemies=())
    x, y, z = me.position
    ak, nothing = Shot("weapon_ak74", 0.05), [0.0, 0.0, 0.0]

    def shot(distance: float, what: Shot = ak) -> list[float]:
        # To the right of a view along +x.
        return _hears(spec, model, me, Sound(3, (x, y - distance, z), shot=what))[0]

    def step(distance: float, speed: float) -> list[float]:
        return _hears(spec, model, me, Sound(3, (x + distance, y, z), speed))[1]

    assert shot(1400.0) == pytest.approx([0.0, 1.0, 0.5], abs=1e-3)
    assert shot(2900.0) == nothing
    assert shot(490.0, replace(ak, silenced=True)) == pytest.approx([0.0, 1.0, 0.5], abs=1e-3)
    assert shot(1000.0, replace(ak, silenced=True)) == nothing
    assert step(500.0, 100.0) == pytest.approx([1.0, 0.0, 0.5], abs=1e-3)
    assert step(1500.0, 300.0) == step(500.0, 9.0) == nothing
    # A new shot is heard once however old it is, then until the gun can fire again.
    interval = float(spec.tables.weapon_tables.fire_interval[weapon_ids()["weapon_ak74"]])
    assert shot(100.0, replace(ak, age=9.0)) != nothing
    assert shot(100.0, replace(ak, age=interval * 0.9, new=False)) != nothing
    assert shot(100.0, replace(ak, age=interval * 1.1, new=False)) == nothing
    # Of a gun that core doesn't know only the new shot, of a launcher none.
    assert shot(100.0, Shot("weapon_new", 0.01)) != nothing
    assert shot(100.0, Shot("weapon_new", 0.01, new=False)) == nothing
    assert shot(100.0, Shot("weapon_rpg7", 0.01)) == nothing
    # The loudest counts, and the two kinds are apart.
    far, near = Sound(3, (x + 900.0, y, z), 90.0, ak), Sound(3, (x, y + 300.0, z), 90.0)
    assert _hears(spec, model, me, near, far)[0][:2] == pytest.approx([1.0, 0.0], abs=1e-3)
    assert _hears(spec, model, me, far, near)[1][:2] == pytest.approx([0.0, -1.0], abs=1e-3)
    dead = np.asarray(input_vectors([replace(me, health=0, sounds=(near, far))], TEAM_SECURITY, spec, model))[0]
    assert not dead[_places("loudest_shot") + _places("loudest_footstep")].any()


def test_what_a_request_leaves_out_is_named_and_gets_its_stand_in(
    spec: MapSpec, model: CoreModel, situation: SimState
) -> None:
    seen = reports(situation, spec)
    assert unreported(seen) == set()
    full = np.asarray(input_vectors(seen, TEAM_SECURITY, spec, model))
    places, start = {}, 0
    for field in core_inputs(RAYS):
        places[field.name] = (slice(start, start + field.width), field)
        start += field.width
    names = [name for name, (_, field) in places.items() if field.reported]
    field_of = {"frag_stock": "frags", "throw_busy": "throw_left"}
    fields = {field_of.get(name, name) for name in names}
    assert fields == {f.name for f in dataclasses.fields(BodyState)} | {"counterattack", *HEARD}
    # A rested puppet on the ground, not an exhausted one in the air.
    assert {name for name in names if places[name][1].stand_in == 1.0} == {"stamina", "on_ground"}
    assert {name for name in names if places[name][1].stand_in == 0.0} == set(names) - {
        "stamina",
        "on_ground",
        "frag_stock",
    }
    mute = [replace(o, sounds=None) for o in seen]
    assert unreported(mute) == HEARD
    vectors = np.asarray(input_vectors(mute, TEAM_SECURITY, spec, model))
    assert not vectors[:, [place for name in HEARD for place in _places(name)]].any()
    for name in sorted(set(names) - HEARD):
        less = [
            replace(o, objective=replace(o.objective, counterattack=None))
            if name == "counterattack" and o.objective is not None
            else replace(o, body=replace(o.body or BodyState(), **{field_of.get(name, name): None}))
            for o in seen
        ]
        assert unreported(less) == {name}
        vectors = np.asarray(input_vectors(less, TEAM_SECURITY, spec, model))
        place, field = places[name]
        assert set(vectors[:, place].ravel().tolist()) == {field.stand_in}, name
        assert np.flatnonzero((vectors != full).any(axis=0)).tolist() == list(range(place.start, place.stop)), name
    assert unreported([replace(o, body=None) for o in seen]) == set(names) - {"counterattack", *HEARD}
    # Between two objectives there is no counterattack to report.
    assert unreported([replace(o, objective=None) for o in seen]) == set()


def test_a_longer_throw_and_more_frags_than_core_knows_fill_their_inputs(
    spec: MapSpec, model: CoreModel, situation: SimState
) -> None:
    (seen, *_) = reports(situation, spec)
    assert seen.body is not None
    rows = [replace(seen, body=replace(seen.body, frags=n, throw_left=left)) for n, left in ((9, 3.7), (0, 0.0))]
    place = [field.name for field in core_inputs(RAYS) for _ in range(field.width)].index("frag_stock")
    read = np.asarray(input_vectors(rows, TEAM_SECURITY, spec, model))[:, place : place + 2]
    assert read == pytest.approx(np.asarray([[1.0, 1.0], [0.0, 0.0]]))


def test_a_dead_puppet_stands_still(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    dead = [replace(o, health=0) for o in reports(situation, spec)]
    assert not np.asarray(input_vectors(dead, TEAM_SECURITY, spec, model))[:, 3:6].any()


def test_each_output_gives_the_orders_of_the_table(spec: MapSpec, situation: SimState) -> None:
    assert len(CORE_OUTPUTS) == FLAT_ACTION_DIM
    seen = reports(situation, spec)[:1]
    for place, output in enumerate(CORE_OUTPUTS):
        idle = np.zeros((1, FLAT_ACTION_DIM), np.float32)
        if output.name == "sprint":
            idle[0, 0] = 1.0
        before = core_intents(jnp.asarray(idle), seen)[0]
        changed = set()
        for value in (-1.0, 1.0):
            action = idle.copy()
            action[0, place] = value
            after = core_intents(jnp.asarray(action), seen)[0]
            changed |= {name for name in vars(before) if getattr(before, name) != getattr(after, name)}
        assert changed == set(output.orders), output.name
        assert output.orders or output.gap, output.name


def test_an_order_to_throw_goes_along_the_view_of_core(spec: MapSpec, situation: SimState) -> None:
    action = np.zeros((2, FLAT_ACTION_DIM), np.float32)
    action[:, 2], action[:, 3], action[:, 12] = 0.6, 0.5, (0.6, 0.4)
    seen = [replace(o, view=(170.0, 20.0)) for o in reports(situation, spec)[:2]]
    thrown, kept = core_intents(jnp.asarray(action), seen, ticks=3.0)
    # After the turn of one tick of core, and up: the plugin's 20 degrees are down.
    assert thrown.throw_kind == "frag"
    assert thrown.throw_view is not None
    assert thrown.throw_view == pytest.approx((170.0 + 0.6 * MAX_YAW_DELTA_DEG, -20.0 + 0.5 * MAX_PITCH_DELTA_DEG, 0.0))
    assert (kept.throw_kind, kept.throw_view) == (None, None)
    yaw, pitch = (jnp.full((1, 1), v) for v in thrown.throw_view[:2])
    velocity = np.asarray(view_throw_velocity(yaw, pitch))[0, 0]
    assert velocity[2] < 0.0
    assert float(np.linalg.norm(velocity)) == pytest.approx(DEFAULT_THROW_SPEED, abs=0.1)
    # Core stops the view before it is straight down.
    up = action[:1].copy()
    up[0, 3] = -1.0
    (steep,) = core_intents(jnp.asarray(up), [replace(seen[0], view=(0.0, 88.0))])
    assert steep.throw_view is not None
    assert steep.throw_view[1] == -MAX_VIEW_PITCH


def test_the_puppet_fires_along_its_view_also_with_nobody_in_it(spec: MapSpec, situation: SimState) -> None:
    action = np.zeros((3, FLAT_ACTION_DIM), np.float32)
    action[:, 9] = 1.0
    seen = reports(situation, spec)
    # The third puppet looks away from everybody.
    assert [bool(_in_view(o)) for o in seen] == [True, True, False]
    intents = core_intents(jnp.asarray(action), seen)
    assert [i.fire for i in intents] == [True] * 3
    intents += core_intents(jnp.zeros_like(action), seen)
    assert [i.fire for i in intents[3:]] == [False] * 3
    # An aim target would make the plugin hold the view for the reaction time.
    assert {(i.fire_along_view, i.aim_at, i.aim_point, i.primitive) for i in intents} == {(True, None, None, None)}


@pytest.mark.parametrize("move", [(1.0, 0.0), (-1.0, 0.0), (0.0, 0.5), (0.6, -0.8)])
def test_a_puppet_walks_as_fast_as_in_core(spec: MapSpec, situation: SimState, move: tuple[float, float]) -> None:
    o = replace(reports(situation, spec)[0], view=(30.0, 0.0))
    action = np.zeros((1, FLAT_ACTION_DIM), np.float32)
    action[0, :2] = move
    intent = core_intents(jnp.asarray(action), [o])[0]
    share = float(jnp.linalg.norm(_apply_view_fractions(jnp.asarray(move), jnp.float32(30.0))))
    assert intent.speed == pytest.approx(share * RUN_SPEED, rel=1e-4)
    assert intent.move_point is not None
    way = np.subtract(intent.move_point, o.position)[:2]
    assert way / np.hypot(*way) == pytest.approx(np.asarray(move) / np.hypot(*move), abs=1e-4)


def test_loose_rounds_count_one_by_one(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    place = sum(field.width for field in core_inputs(RAYS)[: [f.name for f in core_inputs(RAYS)].index("spare_rounds")])
    gun = GunCount(5, 12, 8, False)
    o = replace(reports(situation, spec)[0], gun=gun)
    held = [
        replace(o, guns=(CarriedGun("weapon_akm", gun), CarriedGun(name, gun, held=True)))
        for name in ("weapon_m590", "weapon_akm", "weapon_of_a_mod")
    ]
    spares = input_vectors(held, TEAM_SECURITY, spec, model)[:, place] * 120.0
    assert spares.tolist() == pytest.approx([12.0, 96.0, 96.0])


def test_a_model_plays_from_the_reports(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    seen = reports(situation, spec)
    actions, hidden, _ = model.policy.act_fn(input_vectors(seen, TEAM_SECURITY, spec, model))
    assert hidden.shape == (3, 8)
    assert len(core_intents(actions, seen)) == 3


def test_a_model_without_names_takes_the_values_of_today(model: CoreModel, spec: MapSpec) -> None:
    assert (model.dt, model.stride, model.max_ticks) == (spec.config.dt, DEFAULT_STRIDES["level1"], None)


def test_the_values_that_core_writes_are_read(tmp_path: Path, spec: MapSpec) -> None:
    extra = _build_checkpoint_extra_meta([spec], stride=4, max_ticks=1200)
    own = load_core_model(save_model(tmp_path / "own", {**extra, "dt": 0.05}))
    assert (own.dt, own.stride, own.max_ticks, own.rays) == (0.05, 4, 1200, RAYS)


def test_a_beta_model_loads_only_with_a_layout(tmp_path: Path, spec: MapSpec) -> None:
    with pytest.raises(CoreModelError, match="beta"):
        load_core_model(save_model(tmp_path / "old", dist="beta"))
    extra = _build_checkpoint_extra_meta([spec], stride=4, max_ticks=1200)
    model = load_core_model(save_model(tmp_path / "new", extra, "beta"))
    # The trainer samples from -1..1 and the loaded model answers there too.
    assert RecurrentActorCritic.from_spec(ENV, TrainerConfig(action_dist="beta")).beta_signed
    actions, _, raw = model.policy.act_fn(jnp.linspace(-3.0, 3.0, 4 * WIDTH).reshape(4, WIDTH))
    assert raw.shape == (4, 2 * FLAT_ACTION_DIM)
    assert float(actions.min()) < 0.0 < float(actions.max())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m: m.update(schema_version=99), "schema_version"),
        (lambda m: m.update(level="level7"), "level7"),
        (lambda m: m.update(level="level2"), "commands a team"),
        (lambda m: m.update(extra_meta={"commander_mode": True}), "commands a team"),
        (lambda m: m.update(extra_meta={"action_space": "commander_orders"}), "commands a team"),
        (lambda m: m.update(extra_meta={"action_space": "other"}), "action_space is 'other'"),
        (lambda m: m.update(extra_meta={"lower_checkpoint": "/runs/l0/latest"}), "Copy the level-0 model to"),
        (lambda m: m.update(level="level0", extra_meta={"lower_checkpoint": "/runs/l0"}), "only level 1 has"),
        (lambda m: m.update(obs_dim=WIDTH + 7), "inputs"),
        (lambda m: m.update(action_dim=FLAT_ACTION_DIM + 1), "outputs"),
        (lambda m: m["config"].update(num_rays=32), "inputs"),
        (lambda m: m.update(extra_meta={"obs_layout_version": 99}), "layout"),
        (lambda m: m.update(extra_meta={"dt": 0}), "dt"),
    ],
)
def test_a_model_that_does_not_fit_is_refused(
    saved: Path, tmp_path: Path, change: Callable[[dict[str, Any]], None], message: str
) -> None:
    for file in saved.iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    meta = json.loads((saved / META_NAME).read_text())
    change(meta)
    (tmp_path / META_NAME).write_text(json.dumps(meta))
    with pytest.raises(CoreModelError, match=message):
        load_core_model(tmp_path)


@pytest.mark.parametrize("dist", ["tanh_gaussian", "beta"])
@pytest.mark.parametrize("sizes", [PLAIN, PICKUP], ids=["plain", "pick-up orders"])
@pytest.mark.parametrize("below", [False, True], ids=["alone", "lower"])
def test_a_level_0_model_acts_as_in_core(
    tmp_path: Path,
    spec: MapSpec,
    caplog: pytest.LogCaptureFixture,
    *,
    dist: ActionDistMode,
    sizes: tuple[int, int],
    below: bool,
) -> None:
    folder = tmp_path / LOWER_DIR if below else tmp_path
    if below:
        save_model(tmp_path, {"lower_checkpoint": "/runs/l0/latest"})
    save_model(folder, _build_checkpoint_extra_meta([spec], stride=1, max_ticks=1200), dist, "level0", sizes=sizes)
    loaded = load_core_model(tmp_path)
    model = loaded.lower if below else loaded
    assert model is not None
    assert caplog.text.count("pick-up output is not carried out") == (sizes == PICKUP)

    seen = jax.random.normal(jax.random.key(2), (4, WIDTH))
    hidden = jax.random.normal(jax.random.key(3), (4, 8))
    fresh = jnp.asarray([True, False, False, True])
    actions, after, _ = model.policy.act_fn(seen, hidden, prev_done=fresh)
    # Core's own function fills in the missing order, and its environment reads only the first actions as movement.
    wanted, wanted_after = eval_frozen_policy_single(load_core_policy(folder), seen, hidden, fresh)
    assert wanted.shape == (4, sizes[1])
    assert actions.shape == (4, FLAT_ACTION_DIM)
    np.testing.assert_allclose(actions, wanted[:, :FLAT_ACTION_DIM], atol=1e-6)
    np.testing.assert_allclose(after, wanted_after, atol=1e-6)


@pytest.mark.parametrize(
    ("level", "sizes", "message"),
    [
        ("level0", (PICKUP[0], PLAIN[1]), f"outputs, expected {PICKUP[1]} for its"),
        ("level0", (PLAIN[0], PICKUP[1]), f"outputs, expected {PLAIN[1]} for its"),
        ("level0", (WIDTH + 1, PLAIN[1]), "inputs, expected"),
        ("level1", PICKUP, "inputs, expected .* for level1"),
    ],
)
def test_a_model_with_half_of_the_pickup_orders_is_refused(
    tmp_path: Path, level: CoreLevel, sizes: tuple[int, int], message: str
) -> None:
    with pytest.raises(CoreModelError, match=message):
        load_core_model(save_model(tmp_path / "latest", level=level, sizes=sizes))


def test_a_commander_that_core_saves_is_refused(tmp_path: Path, spec: MapSpec) -> None:
    extra = _build_checkpoint_extra_meta([spec], stride=10, max_ticks=1200, level="level2")
    with pytest.raises(CoreModelError, match="commands a team"):
        load_core_model(save_model(tmp_path / "latest", extra, level="level2"))


@pytest.mark.parametrize(
    ("level", "extra", "message"),
    [("level1", {}, "expected level0"), ("level0", {"dt": 0.05}, r"ticks of 0\.05 s")],
)
def test_a_lower_model_that_does_not_fit_is_refused(
    tmp_path: Path, level: CoreLevel, extra: dict[str, Any], message: str
) -> None:
    folder = save_model(tmp_path / "latest", {"lower_checkpoint": "/runs/l0/latest"})
    save_model(folder / LOWER_DIR, extra, level=level)
    with pytest.raises(CoreModelError, match=message):
        load_core_model(folder)


def test_a_lower_model_of_another_training_is_refused(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    trained = save_model(tmp_path / "l0", level="level0", seed=1)
    named = {"lower_checkpoint": str(trained), "lower_checkpoint_digest": compute_checkpoint_digest(trained)}
    folder = save_model(tmp_path / "latest", named)
    shutil.copytree(trained, folder / LOWER_DIR)
    load_core_model(folder)
    assert "digest" not in caplog.text
    # It has the same shape and settings, only other weights.
    save_model(folder / LOWER_DIR, level="level0", seed=2)
    with pytest.raises(CoreModelError, match=f"lower is not the level-0 model .* {named['lower_checkpoint_digest']}"):
        load_core_model(folder)
    older = save_model(tmp_path / "older", {"lower_checkpoint": str(trained)})
    shutil.copytree(trained, older / LOWER_DIR)
    load_core_model(older)
    assert "names no digest of its level-0 model" in caplog.text


def test_core_still_has_the_digest_of_one_map() -> None:
    # Core gives it no public name. `build.core_players` imports it, so without it the brain can't load any model.
    assert callable(getattr(train_runner, "_compute_single_map_digest", None)), (
        "mapgen.sim.core.train_runner._compute_single_map_digest is gone. mapgen.build.core_players checks the map "
        "files of a model with it: import core's new function there"
    )
