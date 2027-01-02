"""A model of the simulator's core reads the same inputs in the game as in its training, except the named ones."""

from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import core_policy
from mapgen.build.core_players import ROWS, CorePlayers
from mapgen.build.core_policy import (
    BODY_FIELDS,
    CORE_OUTPUTS,
    FULL_CACHE,
    LOWER_DIR,
    MATES,
    OBJECTIVE_FIELDS,
    OF_THE_GUNS,
    OF_THE_OBJECTIVE,
    READY_SECONDS,
    SENSE_VALUES,
    CoreModel,
    Hands,
    _gun_slots,
    _in_view,
    _with_legacy_obs_adapter,
    core_inputs,
    core_intents,
    input_vectors,
    live_enemy_set_slots,
    live_l1_utility_mask,
    live_ordnance_mask,
    load_core_model,
    missing_inputs,
    model_action_layout_version,
    unreported,
    weapon_ids,
)
from mapgen.build.puppet_throw import ORDNANCE, REFUSED_AFTER, HandIntent, ThrowOrders, WireThrow
from mapgen.sim.constants import TICK
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    FLAT_BINARY_ACTION_INDICES,
    FLAT_CATEGORICAL_ACTION_SLICES,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_FIRE_IDX,
    FLAT_SIDERAIL_IDX,
    FLAT_THROW_UNDERHAND_IDX,
    FLAT_WEAPON_SLOT_SLICE,
    LEGACY_ACTION_LAYOUT_VERSION,
    LEGACY_FLAT_ACTION_DIM,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V2_FLAT_ACTION_DIM,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    LEGACY_V3_FLAT_ACTION_DIM,
    LEGACY_V4_ACTION_LAYOUT_VERSION,
    LEGACY_V4_FLAT_ACTION_DIM,
    MAX_PITCH_DELTA_DEG,
    MAX_YAW_DELTA_DEG,
    PICKUP_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
    decode_flat_action,
)
from mapgen.sim.core.checkpoint import compute_checkpoint_digest, save_core_checkpoint
from mapgen.sim.core.exams_eval import _decode_per_agent_flat_actions
from mapgen.sim.core.explosives import (
    DEFAULT_THROW_SPEED,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_NONE,
    ORD_SMOKE,
    l1_utility_action_mask,
    latch_ordered_utility_kind,
    ordnance_action_mask,
    view_throw_velocity,
)
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    L1_BINARY_ACTION_INDICES,
    L1_CATEGORICAL_ACTION_SLICES,
    L1_DIRECTIVE_DIM,
    L1_UTILITY_SLICE,
    decode_l1_directive_xy_yaw,
    project_l1_directive_obs_xy_yaw,
)
from mapgen.sim.core.map_bridge import (
    MapSpec,
    default_game_weapon_stats_doc,
    default_game_weapon_timings_doc,
    extract_weapon_row,
    map_spec_from_simmap,
)
from mapgen.sim.core.movement import MAX_VIEW_PITCH, _apply_view_fractions
from mapgen.sim.core.sight import DEFAULT_FLASH_FULL_TICKS, step_perception
from mapgen.sim.core.state import (
    STANCE_CROUCH,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    BucketCaps,
    GearToggleState,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step import build_obs, l0_obs_dim, obs_dim, sim_reset, sim_step
from mapgen.sim.core.step_obs import (
    COOKING_OBS_DIM,
    ENEMY_SET_DIM,
    ENEMY_SET_K,
    ENEMY_SLOT_DIM,
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_ENEMY_OBS_DIM,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    OBS_LAYOUT_VERSION,
    ORDNANCE_STOCK_OBS_DIM,
    slice_l0_obs,
)
from mapgen.sim.core.train_runner import DEFAULT_STRIDES, CoreLevel, CoreTrainConfig
from mapgen.sim.deafness import MUFFLED
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.intent import Intent
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.limits import RUN_SPEED
from mapgen.sim.map import MAX_RANGE
from mapgen.sim.policy import BodyState, CarriedGun, Contact, GunCount, ObjectiveState, Observation, Shot, Sound
from mapgen.sim.rl_trainer_core import ActionDistMode, TrainerConfig, init_train_state
from tests.sim.test_core_map_bridge import _corridor_simmap

RAYS = 16
MAGAZINE = 30
# In the hands of player 0 in each round, and the other gun that it has, with its rounds.
GUNS = ("weapon_akm", "weapon_m9", "weapon_m249")
OTHER_GUNS = (("weapon_m9", 12), ("weapon_akm", 25), None)
# The teammates of player 0; slots 2 and 3 are the enemies.
ALLIES = (1, 4, 5, 6, 7)
# The stock of each ordnance choice (none, frag, smoke, flash, incendiary, C4, rocket, 40 mm, 40 mm smoke) of player 0.
STOCKS = ((0, 3, 2, 0, 0, 1, 0, 0, 0), (0, 3, 0, 1, 4, 0, 1, 0, 0), (0, 3, 1, 0, 0, 2, 0, 3, 2))
# Inputs that must be on in one round and off or other in another.
VARIED = (
    "on_ladder",
    "stance_changing",
    "active_slot",
    "has_other_slot",
    "other_slot_ammo",
    "reload_elapsed",
    "weapon_ready",
    "gun_lowered",
    "crawl_blocks_reload",
    "has_light",
    "has_laser",
    "siderail_on",
    "round_time_rem",
    "counterattack_time_rem",
    "in_capture_zone",
    "objective_contested",
    "is_cache",
    "own_team_alive_frac",
    "vis_allies_count",
    "teammates",
)
WIDTH = obs_dim(BucketCaps(rays=RAYS))
L0_WIDTH = l0_obs_dim(BucketCaps(rays=RAYS))
# The inputs and outputs of a level-0 model without and with pick-up orders.
PLAIN = (L0_WIDTH, FLAT_ACTION_DIM)
PICKUP = (L0_WIDTH + PICKUP_ORDER_OBS_DIM, PICKUP_ACTION_DIM)
L1_PLAIN = (WIDTH, FLAT_ACTION_DIM)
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
    sizes: tuple[int, int] | None = None,
    pickup_order_prob: float = 0.0,
    bias: float | jax.Array = 0.0,
) -> Path:
    """A tiny untrained model in core's own format."""
    inputs, outputs = (PLAIN if level == "level0" else L1_PLAIN) if sizes is None else sizes

    def reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        return jnp.zeros(1), jnp.zeros((1, inputs), jnp.float32)

    env = replace(
        ENV, obs_spec=replace(ENV.obs_spec, shape=(inputs,)), action_spec=replace(ENV.action_spec, shape=(outputs,))
    )
    binary: tuple[int, ...] = ()
    choices: tuple[tuple[int, int], ...] = ()
    if dist == "hybrid_bernoulli":
        flat = outputs == FLAT_ACTION_DIM
        binary = FLAT_BINARY_ACTION_INDICES if flat else L1_BINARY_ACTION_INDICES
        choices = FLAT_CATEGORICAL_ACTION_SLICES if flat else L1_CATEGORICAL_ACTION_SLICES
        extra = {"binary_action_indices": list(binary), "categorical_action_slices": [list(c) for c in choices]} | (
            extra or {}
        )
    trainer = TrainerConfig(
        hidden_dim=8, action_dist=dist, binary_action_indices=binary, categorical_action_slices=choices
    )
    state = init_train_state(jax.random.key(seed), env, reset, None, trainer)
    state = state._replace(params=state.params._replace(pi_b=state.params.pi_b + bias))
    # Inputs whose mean in the training is not 0, as after a real run.
    mean = jnp.linspace(-0.5, 0.5, inputs)
    state = state._replace(obs_stats=state.obs_stats._replace(mean=mean, var=jnp.full(inputs, 0.25)))
    return save_core_checkpoint(
        path,
        state,
        level=level,
        obs_dim=inputs,
        action_dim=outputs,
        config=CoreTrainConfig(num_rays=RAYS, hidden_dim=8, action_dist=dist, pickup_order_prob=pickup_order_prob),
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
    spec = map_spec_from_simmap(replace(_corridor_simmap(), doors=()), num_agents=8, num_rays=RAYS)
    zones = spec.tables.objective_zones
    assert zones is not None
    # The first zone holds the whole map, so that it is contested; the cache of the second is far from the puppet.
    return spec._replace(
        tables=spec.tables._replace(objective_zones=zones.at[0, 3].set(1000.0), objective_area_mask=None)
    )


@pytest.fixture(scope="module")
def core_vectors(spec: MapSpec) -> Any:
    """Core's own inputs of player 0, compiled once for any zones."""
    ticks = spec.rules.round_time_ticks
    inputs = jax.jit(lambda state, tables: build_obs(state, spec.config, max_ticks=ticks, tables=tables)[:, 0])
    return lambda state, tables: np.asarray(inputs(state, tables))


@pytest.fixture(scope="module")
def situation(spec: MapSpec) -> SimState:
    return jax.jit(lambda: rounds(spec))()


def rounds(spec: MapSpec) -> SimState:
    """Three rounds of core with its own sight and rays, where each input has its own value.

    Player 0 looks at the enemies in the first two rounds and away from them in the third, where one teammate stands."""
    state, _ = sim_reset(jax.random.key(3), spec.tables, spec.config, batch_size=3, rules=spec.rules)
    state = state._replace(tick=jnp.asarray([5, 700, 8000], jnp.int32))
    a = state.agents
    own, enemies = jnp.arange(8) == 0, (jnp.arange(8) == 2) | (jnp.arange(8) == 3)
    places = [[280.0, 80.0, 0.0], [200.0, 70.0, 0.0], [330.0, 100.0, 0.0], [250.0, 60.0, 0.0], [10.0, 80.0, 0.0]]
    guns = [weapon_ids()[name] for name in GUNS]
    others = [-1 if other is None else weapon_ids()[other[0]] for other in OTHER_GUNS]
    agents = a._replace(
        pos=a.pos.at[:, 2:4]
        .set(jnp.asarray([[400.0, 40.0, 24.0], [560.0, 120.0, 0.0]]))
        .at[:, jnp.asarray(ALLIES)]
        .set(jnp.asarray(places)),
        team=jnp.broadcast_to(jnp.where(enemies, TEAM_INSURGENT, TEAM_SECURITY), a.team.shape).astype(a.team.dtype),
        vel=jnp.where(own[:, None], jnp.asarray([90.0, -40.0, 12.0]), jnp.asarray([150.0, 20.0, 0.0]))
        * jnp.ones_like(a.vel),
        yaw=a.yaw.at[:, 0].set(jnp.asarray([10.0, -30.0, 170.0])),
        pitch=a.pitch.at[:, 0].set(jnp.asarray([5.0, -12.0, 3.0])),
        health=a.health.at[:, 0].set(64.0),
        # A dead teammate in the first round and two in the third.
        alive=jnp.ones_like(a.alive).at[0, 5].set(False).at[2, 5:7].set(False),
        stance=jnp.where(own, STANCE_PRONE, STANCE_CROUCH).astype(jnp.int8) * jnp.ones_like(a.stance),
        stamina=a.motor.stamina_max * 0.4,
        # The gun is lowered in the first round by a ladder, the air and a crawl, in the second only by a wall.
        on_ground=jnp.broadcast_to(~own, a.on_ground.shape).at[1:, 0].set(True),
        on_ladder=a.on_ladder.at[0, 0].set(True),
        motor=a.motor._replace(
            lean=jnp.full_like(a.motor.lean, 0.5),
            crouch_frac=jnp.full_like(a.motor.crouch_frac, 0.7),
            stance_timer=a.motor.stance_timer.at[0, 0].set(0.4),
            wall_blocked=a.motor.wall_blocked.at[1, 0].set(True),
            crawl_time=a.motor.crawl_time.at[0, 0].set(1.0),
        ),
        weapon=a.weapon._replace(
            weapon_id=a.weapon.weapon_id.at[:, 0].set(jnp.asarray(guns)),
            slot=a.weapon.slot.at[1, 0].set(1),
            other_slot_weapon_id=a.weapon.other_slot_weapon_id.at[:, 0].set(jnp.asarray(others)),
            other_slot_clip=a.weapon.other_slot_clip.at[:, 0].set(
                jnp.asarray([0 if other is None else other[1] for other in OTHER_GUNS], jnp.int16)
            ),
            reload_elapsed=a.weapon.reload_elapsed.at[:, 0].set(jnp.asarray([2.0, 3.0, 4.0])),
            sights_up=jnp.full_like(a.weapon.sights_up, 0.6),
            ammo_in_clip=jnp.full_like(a.weapon.ammo_in_clip, 17).at[2, 0].set(0),
            ammo_reserve=jnp.full_like(a.weapon.ammo_reserve, 2 * MAGAZINE),
            reload_kind=a.weapon.reload_kind.at[:, 0].set(jnp.asarray([0, 1, 0], jnp.int8)),
            fire_cooldown=(jnp.where(enemies, 0.05, 0.0) * jnp.ones_like(a.weapon.fire_cooldown))
            .at[:, 0]
            .set(jnp.asarray([1.5, 2.0, 0.0])),
        ),
        frag_stock=jnp.full_like(a.frag_stock, 3),
        # Each kind is on in one round, and no round has them all. The frags are those of `frag_stock`.
        ordnance_stock=a.ordnance_stock.at[:, 0].set(jnp.asarray(STOCKS, a.ordnance_stock.dtype)),
        throw_busy_timer=jnp.full_like(a.throw_busy_timer, 1.0),
    )
    seen = step_perception(
        jax.random.key(9), agents, state.perception, state.world, spec.tables, spec.config, tick=state.tick
    )
    return state._replace(
        agents=agents,
        perception=seen._replace(
            blind_ticks=jnp.full_like(seen.blind_ticks, 5),
            # One round with full hearing, one with none, one with half.
            deaf_ticks=seen.deaf_ticks.at[1:].set(5),
            deaf_hearing_scale=seen.deaf_hearing_scale.at[2].set(MUFFLED),
            suppression=jnp.full_like(seen.suppression, 40.0),
        ),
        objectives=state.objectives._replace(
            stage=jnp.asarray([0, 1, 1], jnp.int16),
            capture_progress=jnp.full(3, 0.5, jnp.float32),
            cache_health=jnp.full(3, 30.0, jnp.float32),
            counterattack=jnp.asarray([False, True, True]),
            counter_ticks=jnp.asarray([6000, 600, 900], jnp.int32),
        ),
        gear=GearToggleState(
            has_light=jnp.zeros_like(agents.alive).at[:2, 0].set(True),
            light_on=jnp.zeros_like(agents.alive).at[0, 0].set(True),
            laser_on=jnp.zeros_like(agents.alive).at[2, 0].set(True),
            nvg_on=jnp.zeros_like(agents.alive),
            has_laser=jnp.zeros_like(agents.alive).at[2, 0].set(True),
            has_nvg=jnp.zeros_like(agents.alive),
        ),
    )


def reports(state: SimState, spec: MapSpec) -> list[Observation]:
    """What the plugin would report of player 0 of each round: world places, and enemies on all sides."""
    a, gear, objectives = jax.device_get((state.agents, state.gear, state.objectives))
    dt = spec.config.dt
    shift = np.append(np.asarray(spec.origin_xy, np.float64), 0.0)

    def place(row: int, slot: int) -> tuple[float, float, float]:
        x, y, z = (float(v) for v in a.pos[row, slot] + shift)
        return (x, y, z)

    def carried(row: int, gun: GunCount) -> tuple[CarriedGun, ...]:
        slot = int(a.weapon.slot[row, 0])
        held = CarriedGun(GUNS[row], gun, place=slot, held=True)
        other = OTHER_GUNS[row]
        if other is None:
            return (held,)
        rounds = GunCount(other[1] - 1, 1, MAGAZINE, False, chambered=True)
        return (CarriedGun(other[0], rounds, place=1 - slot), held)

    def clock(row: int, counterattack: bool) -> float:
        running = bool(objectives.counterattack[row]) == counterattack
        return int(objectives.counter_ticks[row]) * dt if running else 0.0

    name_by_wid = {wid: name for name, wid in weapon_ids().items()}
    return [
        Observation(
            time=int(state.tick[row]) * spec.config.dt,
            player=5 + row,
            position=place(row, 0),
            nav_area=0,
            view=(float(a.yaw[row, 0]), -float(a.pitch[row, 0])),
            health=int(a.health[row, 0]),
            enemies=tuple(
                Contact(
                    slot,
                    place(row, slot),
                    int(a.stance[row, slot]),
                    yaw=float(a.yaw[row, slot]),
                    weapon=name_by_wid.get(int(a.weapon.weapon_id[row, slot])),
                )
                for slot in (2, 3)
            ),
            allies=tuple(
                Contact(slot, place(row, slot), int(a.stance[row, slot])) for slot in ALLIES if a.alive[row, slot]
            ),
            team_alive=1 + int(a.alive[row, list(ALLIES)].sum()),
            team_size=1 + len(ALLIES),
            objective=ObjectiveState(
                int(state.objectives.stage[row]),
                (0.0, 0.0, 0.0),
                float(state.objectives.capture_progress[row]),
                contested=row == 0,
                counterattack=bool(state.objectives.counterattack[row]),
                cache_health=float(state.objectives.cache_health[row]) / FULL_CACHE,
                is_cache=row > 0,
                round_left=clock(row, False),
                counterattack_left=clock(row, True),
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
                ordnance=tuple(int(n) for n in a.ordnance_stock[row, 0, 1:]),
                throw_left=float(a.throw_busy_timer[row, 0]),
                # So near its end, a flash hides nobody.
                blind=1e-9 * int(state.perception.blind_ticks[row, 0]),
                deaf=spec.config.dt * int(state.perception.deaf_ticks[row, 0]),
                deaf_share=float(state.perception.deaf_hearing_scale[row, 0]) if row else 1.0,
                suppression=float(state.perception.suppression[row, 0]) / MAX_LEVEL,
                on_ladder=bool(a.on_ladder[row, 0]),
                stance_changing=bool(a.motor.stance_timer[row, 0] > 0),
                gun_lowered=row < 2,
                fire_left=float(a.weapon.fire_cooldown[row, 0]),
                reload_time=float(a.weapon.reload_elapsed[row, 0]) if a.weapon.reload_kind[row, 0] else 0.0,
                crawl_blocks_reload=row == 0,
                in_zone=row == 0,
                has_light=bool(gear.has_light[row, 0]),
                light_on=bool(gear.light_on[row, 0]),
                has_laser=bool(gear.has_laser[row, 0]),
                laser_on=bool(gear.laser_on[row, 0]),
            ),
            gun=gun,
            guns=carried(row, gun),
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
        for clip in (int(a.weapon.ammo_in_clip[row, 0]),)
        for gun in (
            GunCount(
                max(clip - 1, 0),
                2,
                MAGAZINE,
                bool(a.weapon.reload_kind[row, 0]),
                chambered=(clip > 0),
            ),
        )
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


def test_only_the_named_inputs_differ_from_the_training(
    spec: MapSpec, model: CoreModel, situation: SimState, core_vectors: Any
) -> None:
    core = core_vectors(situation, spec.tables)
    game = np.asarray(input_vectors(reports(situation, spec), TEAM_SECURITY, spec, model))
    missing = missing_inputs(RAYS)
    differs = {int(i) for i in np.flatnonzero((np.abs(core - game) > 1e-4).any(axis=0))}
    assert differs <= set(missing)
    # The three rounds hear all, nothing and half, on both sides.
    assert [bool(row.any()) for row in core[:, HEARD_PLACES]] == [True, False, True]
    shot = _places("loudest_shot")[-1]
    assert 0 < core[2, shot] < core[0, shot]
    for place, field in missing.items():
        # Without an enemy in sight, core gives no stance either.
        assert set(game[:, place].tolist()) == {field.stand_in}, field.name
    # An input that is 0 on both sides would prove nothing. Nobody holds a grenade or has a charge out here:
    # `test_a_held_grenade_reads_as_in_core` compares those.
    for field in core_inputs(RAYS):
        assert field.gap or field.name in ("cooking", "c4_active") or core[:, _places(field.name)].any(), field.name
    for name in VARIED:
        assert len(np.unique(core[:, _places(name)], axis=0)) > 1, name


def _places(name: str) -> list[int]:
    start = 0
    for field in core_inputs(RAYS):
        if field.name == name:
            return list(range(start, start + field.width))
        start += field.width
    raise KeyError(name)


HEARD_PLACES = _places("loudest_shot") + _places("loudest_footstep")
TEAM_PLACES = _places("own_team_alive_frac") + _places("vis_allies_count") + _places("teammates")


@pytest.mark.parametrize(
    "case",
    [
        (None, 1000.0, 0.0, (1, 1, 0)),
        (None, 10.0, 0.0, (1, 0, 0)),
        # Around an enemy, with a teammate in it.
        ((400.0, 40.0, 24.0), 250.0, 0.0, (0, 1, 0)),
        ((0.0, 0.0, 5000.0), 10.0, 0.0, (0, 0, 0)),
        (None, 1000.0, 1.0, (1, 0, 1)),
    ],
)
def test_the_capture_zone_reads_as_in_core(
    spec: MapSpec,
    model: CoreModel,
    situation: SimState,
    core_vectors: Any,
    case: tuple[tuple[float, float, float] | None, float, float, tuple[int, int, int]],
) -> None:
    center, radius, cache, flags = case
    zones = spec.tables.objective_zones
    assert zones is not None
    middle = situation.agents.pos[0, 0] if center is None else jnp.asarray(center)
    row = jnp.concatenate([middle, jnp.asarray([radius, cache])]).astype(zones.dtype)
    tables: SimStaticTables = spec.tables._replace(
        objective_zones=jnp.broadcast_to(row, zones.shape), objective_area_mask=None
    )
    core = core_vectors(situation, tables)
    names = ("in_capture_zone", "objective_contested", "is_cache")
    assert [int(core[0, _places(name)[0]]) for name in names] == list(flags)
    seen = []
    for o, read in zip(reports(situation, spec), core, strict=True):
        inside, contested, is_cache = (bool(read[_places(name)[0]]) for name in names)
        assert o.body is not None
        assert o.objective is not None
        objective = replace(o.objective, contested=contested, is_cache=is_cache)
        seen.append(replace(o, body=replace(o.body, in_zone=inside), objective=objective))
    game = np.asarray(input_vectors(seen, TEAM_SECURITY, spec._replace(tables=tables), model))
    missing = set(missing_inputs(RAYS))
    keep = [i for i in range(core.shape[1]) if i not in missing]
    assert game[:, keep] == pytest.approx(core[:, keep], abs=1e-4)


def test_teammates_change_only_their_own_inputs(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    o = reports(situation, spec)[1]
    assert o.objective is not None
    o = replace(o, objective=replace(o.objective, contested=False))
    x, y, z = o.position
    yaw = np.radians(o.view[0])

    def ahead(distance: float) -> Contact:
        return Contact(9, (x + distance * float(np.cos(yaw)), y + distance * float(np.sin(yaw)), z), 1)

    assert o.body is not None
    rows = [
        replace(o, allies=(ahead(100.0), ahead(-100.0), ahead(MAX_RANGE + 1.0))),
        replace(o, allies=()),
        # A flash hides them as it hides the enemies.
        replace(o, allies=(ahead(100.0),), body=replace(o.body, blind=DEFAULT_FLASH_FULL_TICKS * TICK)),
    ]
    near, alone, blind = np.asarray(input_vectors(rows, TEAM_SECURITY, spec, model))
    assert set(np.flatnonzero(near != alone)) <= set(TEAM_PLACES)
    count = _places("vis_allies_count")
    assert [float(v[count][0]) for v in (near, alone, blind)] == pytest.approx([math.tanh(1 / 4), 0.0, 0.0])
    assert near[_places("teammates")][:2] == pytest.approx([1.0, 1.0], abs=1e-4)
    assert not blind[_places("teammates")].any()


def test_the_share_of_the_team_is_that_of_the_plugin(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    o = reports(situation, spec)[0]
    assert o.objective is not None
    assert o.body is not None
    # Contested by a teammate in sight and one out of it, while the puppet is outside.
    out = replace(o, body=replace(o.body, in_zone=False), allies=o.allies[:1])
    rows = [
        replace(out, team_alive=2, team_size=4),
        replace(out, team_alive=40, team_size=MATES + 18),
        replace(out, health=0, allies=(), team_alive=3, team_size=6),
    ]
    vectors = np.asarray(input_vectors(rows, TEAM_SECURITY, spec, model))
    share = vectors[:, _places("own_team_alive_frac")[0]]
    assert share[[0, 2]].tolist() == [0.5, 0.5]
    assert share[1] == pytest.approx(0.8, abs=0.02)
    assert vectors[:, _places("objective_contested")[0]].tolist() == [1.0, 1.0, 1.0]
    assert vectors[:, _places("in_capture_zone")[0]].tolist() == [0.0, 0.0, 0.0]


def test_the_crawl_rule_is_the_one_of_the_plugin(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    weapons = spec.tables.weapon_tables
    # A table by which every gun reloads in a crawl: the game has said otherwise.
    weapons = weapons._replace(can_reload_crawl=jnp.ones_like(weapons.clip_size, jnp.bool_))
    other = spec._replace(tables=spec.tables._replace(weapon_tables=weapons))
    vectors = np.asarray(input_vectors(reports(situation, spec), TEAM_SECURITY, other, model))
    assert vectors[:, _places("crawl_blocks_reload")[0]].tolist() == [1.0, 0.0, 0.0]


def test_the_place_of_a_gun_is_its_slot() -> None:
    gun = GunCount(5, 1, 15, False)
    akm, m9 = CarriedGun("weapon_akm", gun, place=0), CarriedGun("weapon_m9", gun, place=1)
    lone = CarriedGun("weapon_m9", gun, place=0)
    under, second = CarriedGun("weapon_gp25_he", gun, under_barrel=True), CarriedGun("weapon_ak74", gun)

    def slots(*guns: CarriedGun) -> tuple[int, str | None, str | None]:
        seen = Observation(0.0, 1, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 100, guns=guns)
        active, first, other = _gun_slots(seen)
        return active, None if first is None else first.weapon, None if other is None else other.weapon

    def held(carried: CarriedGun) -> CarriedGun:
        return replace(carried, held=True)

    both = ("weapon_akm", "weapon_m9")
    assert slots(held(akm), m9) == (0, *both)
    assert slots(akm, held(m9)) == (1, *both)
    # Without a primary the game gives the pistol place 0.
    assert slots(held(lone)) == (0, "weapon_m9", None)
    assert slots(held(akm)) == (0, "weapon_akm", None)
    # A knife or a grenade, a launcher under the barrel, and a second primary in the hands.
    assert slots(akm, m9) == (0, *both)
    assert slots(akm, m9, held(under)) == (0, *both)
    assert slots(akm, m9, held(second)) == (0, *both)
    assert slots() == (0, None, None)


def test_the_slot_and_the_light_orders_go_to_the_gun_that_has_them(spec: MapSpec, situation: SimState) -> None:
    seen = reports(situation, spec)
    assert seen[2].body is not None
    seen[2] = replace(seen[2], body=replace(seen[2].body, has_light=None, light_on=None, has_laser=None, laser_on=None))
    assert seen[0].body is not None
    assert seen[1].body is not None
    seen[1] = replace(seen[1], body=replace(seen[1].body, has_light=False))

    def orders(slot_choice: int | None, light: float) -> list[tuple[int | None, bool, bool]]:
        action = np.zeros((3, FLAT_ACTION_DIM), np.float32)
        if slot_choice is not None:
            action[:, FLAT_WEAPON_SLOT_SLICE[0] + slot_choice] = 1.0
        action[:, FLAT_SIDERAIL_IDX] = light
        return [(i.weapon_place, i.siderail, i.knife) for i in core_intents(jnp.asarray(action), seen)]

    # The rounds hold the primary with a pistol, the pistol with a primary, and a gun alone.
    # Choice 2=secondary, 1=primary, 0=keep, 3=knife.
    assert orders(2, 1.0) == [(1, True, False), (None, False, False), (None, False, False)]
    assert orders(1, -1.0) == [(None, False, False), (0, False, False), (None, False, False)]
    assert orders(0, 0.0) == [(None, False, False)] * 3
    assert orders(3, -1.0) == [(None, False, True)] * 3
    # A laser is enough for the order, without a flashlight.
    assert seen[1].body is not None
    seen[1] = replace(seen[1], body=replace(seen[1].body, has_laser=True))
    assert orders(1, 1.0)[1][1] is True
    assert orders(1, -1.0)[1][1] is False


def test_a_held_melee_weapon_has_its_own_slot(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    me = reports(situation, spec)[0]
    first = CarriedGun("weapon_m4a1", GunCount(9, 3, 30, False), place=0)
    second = CarriedGun("weapon_m9", GunCount(15, 2, 15, False), place=1)
    gun_out = replace(me, gun=first.count, guns=(replace(first, held=True), second), melee="carried")
    knife_out = replace(me, gun=None, guns=(first, second), melee="held")
    vectors = np.asarray(input_vectors([gun_out, replace(gun_out, melee=None), knife_out], TEAM_SECURITY, spec, model))
    at = [f.name for f in core_inputs(RAYS) for _ in range(f.width)].index("active_slot")
    assert vectors[0].tolist() == vectors[1].tolist()
    assert vectors[0][at] == 0.0
    assert vectors[2][at] == 1.0
    # The weapon and its rounds stay those of the first gun, as in core.
    assert np.delete(vectors[2], at).tolist() == np.delete(vectors[0], at).tolist()
    # A model of an older layout reads the request as before.
    old = replace(
        model, policy=model.policy._replace(meta={**model.policy.meta, "extra_meta": {"obs_layout_version": 7}})
    )
    without = input_vectors([replace(knife_out, melee=None)], TEAM_SECURITY, spec, old)
    assert np.asarray(input_vectors([knife_out], TEAM_SECURITY, spec, old)).tolist() == np.asarray(without).tolist()


def test_a_newer_current_layout_leaves_the_melee_weapon_of_a_model(
    monkeypatch: pytest.MonkeyPatch, spec: MapSpec, model: CoreModel, situation: SimState
) -> None:
    me = reports(situation, spec)[0]
    first = CarriedGun("weapon_m4a1", GunCount(9, 3, 30, False), place=0)
    knife_out = replace(me, gun=None, guns=(first,), melee="held")
    meta = {**model.policy.meta, "extra_meta": {"obs_layout_version": 8, "action_layout_version": 5}}
    old = replace(model, policy=model.policy._replace(meta=meta))
    unnamed_meta = {**model.policy.meta, "extra_meta": {}, "action_dim": FLAT_ACTION_DIM}
    unnamed = replace(model, policy=model.policy._replace(meta=unnamed_meta))
    action = np.zeros((1, FLAT_ACTION_DIM), np.float32)
    action[0, FLAT_WEAPON_SLOT_SLICE[0] + 3] = 1.0

    def served() -> tuple[Any, ...]:
        vectors = np.asarray(input_vectors([knife_out], TEAM_SECURITY, spec, old)).tolist()
        slots = np.asarray(live_enemy_set_slots([knife_out], TEAM_SECURITY, spec, old)).tolist()
        layout = model_action_layout_version(old)
        intents = core_intents(action, [knife_out], action_layout_version=layout)
        return vectors, slots, layout, [i.to_dict() for i in intents]

    before = served()
    assert before[3][0]["knife"] is True
    named = model_action_layout_version(unnamed)
    monkeypatch.setattr(core_policy, "OBS_LAYOUT_VERSION", 9)
    monkeypatch.setattr(core_policy, "ACTION_LAYOUT_VERSION", 6)
    assert served() == before
    assert model_action_layout_version(unnamed) == named == 5


def test_a_flash_hides_the_enemies_as_often_as_in_core(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    seen = reports(situation, spec)[0]

    def share(blind: float) -> float:
        """How often the puppet still sees an enemy."""
        body = seen.body
        assert body is not None
        steps = [replace(seen, time=k / 10, body=replace(body, blind=blind)) for k in range(400)]
        vectors = np.asarray(input_vectors(steps, TEAM_SECURITY, spec, model))
        assert vectors[:, _places("blind")].all() == (blind > 0)
        sees, near = (vectors[:, _places(name)].any(axis=1) for name in ("enemies_in_sight", "enemies"))
        assert (sees == near).all()
        return float(near.mean())

    assert share(0.0) == 1.0
    assert share(DEFAULT_FLASH_FULL_TICKS * TICK) == 0.0
    assert share(DEFAULT_FLASH_FULL_TICKS * TICK / 4) == pytest.approx(0.75, abs=0.07)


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
    body = me.body or BodyState()
    deaf = replace(me, body=replace(body, deaf=0.05, deaf_share=0.0), sounds=(near, far))
    assert not np.asarray(input_vectors([deaf], TEAM_SECURITY, spec, model))[0][HEARD_PLACES].any()
    # With half its hearing left, a sound is as loud as at twice the distance, and the ranges halve.
    whole, me = me, replace(me, body=replace(body, deaf=0.05, deaf_share=MUFFLED))
    assert shot(700.0) == pytest.approx([0.0, 1.0, 0.5], abs=1e-3)
    assert step(250.0, 100.0) == pytest.approx([1.0, 0.0, 0.5], abs=1e-3)
    assert shot(1450.0) == step(760.0, 300.0) == nothing
    # The share counts only while the puppet is deaf.
    me = replace(whole, body=replace(body, deaf=0.0, deaf_share=MUFFLED))
    assert shot(1400.0) == pytest.approx([0.0, 1.0, 0.5], abs=1e-3)
    me = whole
    dead = np.asarray(input_vectors([replace(me, health=0, sounds=(near, far))], TEAM_SECURITY, spec, model))[0]
    assert not dead[_places("loudest_shot") + _places("loudest_footstep")].any()


def _without(o: Observation, name: str) -> Observation:
    """The request without the value that fills the input `name`."""
    if name in OF_THE_OBJECTIVE:
        assert o.objective is not None
        return replace(o, objective=replace(o.objective, **{OBJECTIVE_FIELDS.get(name, name): None}))
    if name in ("enemies", "teammates"):
        key = "enemies" if name == "enemies" else "allies"
        return replace(o, **{key: tuple(replace(c, stance=None) for c in getattr(o, key))})
    if name == "own_team_alive_frac":
        return replace(o, team_alive=None, team_size=None)
    if name in OF_THE_GUNS:
        return replace(o, guns=None)
    if name == "siderail_on":
        return replace(o, body=replace(o.body or BodyState(), light_on=None, laser_on=None))
    field = BODY_FIELDS.get(name, (name, None))[0]
    return replace(o, body=replace(o.body or BodyState(), **{field: None}))


def _changes_too(name: str) -> set[int]:
    """The other inputs that change when a request leaves out the value of `name`."""
    others = {
        # A deaf puppet hears again.
        "deaf": HEARD_PLACES,
        # Without the flag of the counterattack, the clock of the round counts.
        "counterattack": _places("counterattack_time_rem"),
        # Only a prone player of core crawls.
        "stance": _places("crawl_blocks_reload"),
        # Without a mounted flashlight or laser, siderail_on is also off.
        "has_light": _places("siderail_on"),
        "has_laser": _places("siderail_on"),
        # Without the list, the held gun is not known.
        **dict.fromkeys(OF_THE_GUNS, _places("weapon_stats")),
    }
    return set(others.get(name, ()))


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
    shares = {field.name for field in SENSE_VALUES}
    field_of = {name: field for name, (field, _) in BODY_FIELDS.items()}
    # Not of the body (siderail_on combines light_on and laser_on).
    named = {*OF_THE_OBJECTIVE, *OF_THE_GUNS, "enemies", "teammates", "own_team_alive_frac", *HEARD}
    of_body = ({field_of.get(name, name) for name in names if name not in named} - {"siderail_on"}) | {
        "light_on",
        "laser_on",
    }
    # Not inputs: the mask of the ordnance reads `charge_out`, and the fields of a switch add to two other inputs.
    assert of_body | shares | {"charge_out", "drawing", "draw_next", "draw_first"} == set(
        BodyState.__dataclass_fields__
    )
    # A rested puppet on the ground, not an exhausted one in the air, with its whole team.
    whole = {"stamina", "on_ground", "cache_health", "own_team_alive_frac"}
    assert {name for name in names if places[name][1].stand_in == 1.0} == whole
    other = {*whole, "frag_stock", "is_cache"}
    assert {name for name in names if places[name][1].stand_in == 0.0} == set(names) - other
    mute = [replace(o, sounds=None) for o in seen]
    assert unreported(mute) == HEARD
    vectors = np.asarray(input_vectors(mute, TEAM_SECURITY, spec, model))
    assert not vectors[:, [place for name in HEARD for place in _places(name)]].any()
    for name in sorted(set(names) - HEARD):
        less = [_without(o, name) for o in seen]
        # One list fills all inputs of the guns.
        gone = list(OF_THE_GUNS) if name in OF_THE_GUNS else [name]
        assert unreported(less) == set(gone)
        vectors = np.asarray(input_vectors(less, TEAM_SECURITY, spec, model))
        place, field = places[name]
        own = list(range(place.start, place.stop))
        if name == "cache_health":
            is_cache_rows = vectors[:, places["is_cache"][0]].ravel() > 0.5
            assert set(vectors[is_cache_rows, place].ravel().tolist()) == {field.stand_in}, name
            assert set(vectors[~is_cache_rows, place].ravel().tolist()) == {0.0}, name
        elif name == "is_cache":
            # The map's own.
            own = []
        elif name == "gun_lowered":
            # Core still lowers the gun in the air, on a ladder and in a blocked crawl; a wall only the plugin tells.
            assert vectors[:, place].ravel().tolist() == [1.0, 0.0, 0.0]
        elif name in ("teammates", "enemies"):
            own = own[5::6] if name == "teammates" else own[7::ENEMY_SLOT_DIM]
            assert not vectors[:, own].any()
        else:
            for part in gone:
                assert set(vectors[:, places[part][0]].ravel().tolist()) == {places[part][1].stand_in}, part
        changed = set(np.flatnonzero((vectors != full).any(axis=0)).tolist())
        expected = {p for part in gone for p in _places(part)} if name in OF_THE_GUNS else set(own)
        expected |= _changes_too(name)
        # Some stances of teammates/enemies are 0 already.
        assert changed <= expected if name in ("enemies", "teammates", *OF_THE_GUNS) else changed == expected, name
    from_body = {n for n in names if n not in named} | shares
    assert unreported([replace(o, body=None) for o in seen]) == from_body
    # Of a deaf puppet with an unknown share, the model hears nothing.
    less = [replace(o, body=replace(o.body or BodyState(), deaf_share=None)) for o in seen]
    assert unreported(less) == shares
    heard = np.asarray(input_vectors(less, TEAM_SECURITY, spec, model))[:, HEARD_PLACES]
    assert [bool(row.any()) for row in heard] == [True, False, False]
    # Between two objectives there is no counterattack and no cache to report.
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
    assert not np.asarray(input_vectors(dead, TEAM_SECURITY, spec, model))[:, 0:3].any()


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


def test_nothing_but_the_model_decides_about_its_shot() -> None:
    """The plugin holds no shot along the view, also not for a teammate in the line, so the table names no gap."""
    assert next(o for o in CORE_OUTPUTS if o.name == "fire").gap == ""


def test_an_order_to_throw_goes_along_the_view_of_core(spec: MapSpec, situation: SimState) -> None:
    action = np.zeros((2, FLAT_ACTION_DIM), np.float32)
    action[:, 2], action[:, 3], action[:, FLAT_DEPLOY_UTILITY_IDX] = 0.6, 0.5, (0.6, 0.4)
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
    action[:, FLAT_FIRE_IDX] = 1.0
    seen = reports(situation, spec)
    # The third puppet looks away from everybody.
    assert [bool(_in_view(o, o.enemies, 1)) for o in seen] == [True, True, False]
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
    assert intent.move_point is not None
    assert intent.speed is not None
    way = np.subtract(intent.move_point, o.position)[:2]
    way /= np.hypot(*way)
    assert way == pytest.approx(np.asarray(move) / np.hypot(*move), abs=1e-4)
    # The game itself slows a step to the side or back, so the order must not.
    game = intent.speed * _apply_view_fractions(jnp.asarray(way, jnp.float32), jnp.float32(30.0))
    core = RUN_SPEED * _apply_view_fractions(jnp.asarray(move), jnp.float32(30.0))
    assert np.asarray(game) == pytest.approx(np.asarray(core), rel=1e-3, abs=1e-2)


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


def test_the_ordnance_mask_is_that_of_core(spec: MapSpec, situation: SimState) -> None:
    a, world = situation.agents, situation.world
    # No frag in the second round. A charge of the puppet lies in the third, one of a teammate in the first.
    state = situation._replace(
        agents=a._replace(
            frag_stock=a.frag_stock.at[1, 0].set(0), ordnance_stock=a.ordnance_stock.at[1, 0, ORD_FRAG].set(0)
        ),
        world=world._replace(
            ordnance_active=world.ordnance_active.at[jnp.asarray([0, 2]), 0].set(True),
            ordnance_kind=world.ordnance_kind.at[jnp.asarray([0, 2]), 0].set(ORD_C4),
            ordnance_owner=world.ordnance_owner.at[0, 0].set(1).at[2, 0].set(0),
        ),
    )
    seen = [
        replace(o, body=replace(o.body or BodyState(), charge_out=row == 2))
        for row, o in enumerate(reports(state, spec))
    ]
    core = np.asarray(ordnance_action_mask(state.agents, state.pickups, state.world))[:, 0]
    assert live_ordnance_mask(seen).tolist() == core.tolist()
    assert core[:, ORD_C4].tolist() == [True, False, False]
    assert core[:, ORD_FRAG].tolist() == [True, False, True]
    # A request without the stocks tells the frags alone.
    old = [replace(o, body=replace(o.body or BodyState(), ordnance=None, charge_out=None)) for o in seen]
    assert [np.flatnonzero(row).tolist() for row in live_ordnance_mask(old)] == [[0, 1], [0], [0, 1]]
    assert np.flatnonzero(live_ordnance_mask([replace(seen[0], body=None)])[0]).tolist() == [0, 1]


@pytest.mark.parametrize("kind", range(1, NUM_ORD_KINDS))
def test_each_kind_is_a_throw_along_the_view(spec: MapSpec, situation: SimState, kind: int) -> None:
    action = np.zeros((1, FLAT_ACTION_DIM), np.float32)
    action[0, FLAT_DEPLOY_UTILITY_IDX] = 1.0  # deploy_ordered_utility
    o = replace(reports(situation, spec)[0], view=(30.0, 0.0))
    (intent,) = core_intents(jnp.asarray(action), [o], ordered_utility_kind=np.asarray([kind], dtype=np.int8))
    assert intent.throw_kind == ORDNANCE[kind - 1]
    orders = ThrowOrders()

    def wire(state: str | None) -> WireThrow | None:
        return orders.step(5, intent, state, time=o.time, position=o.position, center=lambda _: o.position)

    throw = wire(None)
    assert throw is not None
    assert throw.along_view
    assert (throw.round or throw.kind) == intent.throw_kind
    assert (throw.arcs[0].yaw, throw.arcs[0].pitch) == pytest.approx((30.0, 0.0))
    # While the hands are busy, no new order.
    assert wire("drawing") is None
    assert wire("armed") is None


def _save_steered(folder: Path) -> Path:
    """A level 1 with the level 0 that it steers: L1 owns the 10-way utility head (none biased off so stocks decide),
    and L0 deploys L1's ordered utility via slot 12."""
    deploy_l0 = jnp.zeros(FLAT_ACTION_DIM).at[FLAT_DEPLOY_UTILITY_IDX].set(20.0)
    l0 = save_model(
        folder / "l0",
        {"dt": 0.1, "stride": 1},
        "hybrid_bernoulli",
        level="level0",
        sizes=(L0_WIDTH + L1_DIRECTIVE_DIM, FLAT_ACTION_DIM),
        seed=1,
        bias=deploy_l0,
    )
    meta = {
        "dt": 0.1,
        "stride": 6,
        "action_space": "l1_directive",
        "lower_checkpoint": "/runs/l0",
        "lower_checkpoint_digest": compute_checkpoint_digest(l0),
    }
    none_l1 = jnp.zeros(L1_ACTION_DIM).at[L1_UTILITY_SLICE[0]].set(-20.0)
    l1 = save_model(folder / "l1", meta, "hybrid_bernoulli", sizes=(WIDTH, L1_ACTION_DIM), seed=2, bias=none_l1)
    shutil.copytree(l0, l1 / LOWER_DIR)
    return l1


def test_a_level_1_and_its_level_0_choose_as_in_core(
    tmp_path: Path, spec: MapSpec, situation: SimState, core_vectors: Any
) -> None:
    model = load_core_model(_save_steered(tmp_path))
    assert model.lower is not None
    players = CorePlayers(model, replace(_corridor_simmap(), doors=()))
    players.spec = spec
    fed: list[tuple[jax.Array, jax.Array | None]] = []

    def spy(act: Callable[..., Any]) -> Callable[..., Any]:
        def inner(obs: jax.Array, hidden: jax.Array, **kwargs: Any) -> Any:
            masks = kwargs.get("categorical_masks", ())
            fed.append((obs, masks[0] if masks else None))
            return act(obs, hidden, **kwargs)

        return inner

    players._act = spy(players._act)  # ty: ignore[invalid-assignment]
    players._act_lower = spy(players._act_lower)  # ty: ignore[invalid-assignment, invalid-argument-type]
    seen = reports(situation, spec)
    everybody = [*seen, *(replace(seen[0], health=0) for _ in range(ROWS - len(seen)))]
    fresh = np.ones(ROWS, np.bool_)
    actions, _ = players.decide(everybody, players.no_memory(), fresh)
    directive = players.anchor_directives(everybody, actions)
    lower, _ = players.act_lower(everybody, players.no_memory(model.lower), fresh, directive)

    # The same in core.
    a = situation.agents
    pos, yaw = a.pos[:, 0, :2], a.yaw[:, 0]
    obs = jnp.asarray(core_vectors(situation, spec.tables))
    mask_l1 = l1_utility_action_mask(a, situation.pickups, situation.world)[:, 0]
    done = jnp.ones(len(seen), jnp.bool_)
    act_1, _, _ = model.policy.act_fn(obs, prev_done=done, categorical_masks=(mask_l1,))
    order = decode_l1_directive_xy_yaw(act_1, pos, yaw)
    dir_obs = project_l1_directive_obs_xy_yaw(order, pos, yaw)
    obs_0 = jnp.concatenate([slice_l0_obs(obs, BucketCaps(rays=RAYS)), dir_obs], axis=-1)
    act_0, _, _ = model.lower.policy.act_fn(obs_0, prev_done=done)

    assert fed[0][1] is not None
    assert np.asarray(fed[0][1][: len(seen)]).tolist() == mask_l1.tolist()
    for (inputs, _masks), core in zip(fed, (obs, obs_0), strict=True):
        assert np.asarray(inputs[: len(seen)]) == pytest.approx(np.asarray(core), abs=1e-4)
    # The kind of level 1 reaches level 0 as one of eight flags.
    kinds_1 = np.asarray(order.utility_kind)
    assert (kinds_1 > 0).all()
    assert np.asarray(fed[1][0])[: len(seen), -(NUM_ORD_KINDS - 1) :].argmax(axis=-1).tolist() == (kinds_1 - 1).tolist()
    chosen = np.asarray(
        decode_flat_action(act_0, len(seen), 1, ordered_utility_kind=order.utility_kind).ordnance.throw_kind
    )[:, 0]
    live = [
        i.throw_kind
        for i in core_intents(lower, seen, ordered_utility_kind=np.asarray(directive.utility_kind, dtype=np.int8))
    ]
    assert live == [None if k == 0 else ORDNANCE[k - 1] for k in chosen.tolist()]
    # The stocks differ, so the choices do too, and not all of them are frags.
    assert len(set(live) - {None, "frag"}) >= 1
    assert len(set(live)) >= 2


def test_legacy_v12d_l0_gets_real_ordnance_stock_and_decodes_9way_head(
    tmp_path: Path, spec: MapSpec, situation: SimState
) -> None:
    """Legacy v12d (obs_layout_version=6, action_layout_version=2) receives real stock and keeps its 9-way head."""
    enemy_delta = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM
    l0_v6_width = L0_WIDTH - enemy_delta - COOKING_OBS_DIM + ORDNANCE_STOCK_OBS_DIM
    ckpt = save_model(
        tmp_path / "v12d_l0",
        {
            "obs_layout_version": LEGACY_V6_OBS_LAYOUT_VERSION,
            "action_layout_version": LEGACY_V2_ACTION_LAYOUT_VERSION,
            "dt": 0.1,
            "stride": 1,
        },
        "tanh_gaussian",
        level="level0",
        sizes=(l0_v6_width, LEGACY_V2_FLAT_ACTION_DIM),
        seed=11,
    )
    loaded = load_core_model(ckpt)
    assert model_action_layout_version(loaded) == LEGACY_V2_ACTION_LAYOUT_VERSION

    seen = reports(situation, spec)
    vecs = np.asarray(input_vectors(seen, TEAM_SECURITY, spec, loaded))
    assert vecs.shape == (len(seen), l0_v6_width)
    # Trailing 7 entries are real non-frag ordnance stock (not zeros!).
    stock_tail = vecs[:, -ORDNANCE_STOCK_OBS_DIM:]
    assert (stock_tail > 0.0).any()
    assert stock_tail[0, 0] > 0.0  # round 0 has 2 smoke
    assert stock_tail[2, 5] > 0.0  # round 2 has 3 gl_40mm
    assert stock_tail[2, 6] > 0.0  # round 2 has 2 gl_40mm_smoke

    # Policy forward pass preserves all 25 v2 action outputs (does not clip to 16).
    acts_out, _, _ = loaded.policy.act_fn(jnp.asarray(vecs), prev_done=jnp.ones(len(seen), dtype=jnp.bool_))
    assert acts_out.shape == (len(seen), LEGACY_V2_FLAT_ACTION_DIM)

    # Verify v2 9-way ordnance head + slot-13 C4 detonate decoding without v3 deploy/underhand overlap.
    v2_actions = np.zeros((3, LEGACY_V2_FLAT_ACTION_DIM), dtype=np.float32)
    # Row 0: gl_40mm (index 7 in 0..8 -> slot 16+7=23), slot 12=-1, slot 13=0 -> gl_40mm, detonate=False
    v2_actions[0, 16 + 7] = 1.0
    # Row 1: gl_40mm_smoke (index 8 -> slot 16+8=24), slot 12=1.0, slot 13=1.0 -> gl_40mm_smoke, detonate=True
    v2_actions[1, 12] = 1.0
    v2_actions[1, 13] = 1.0
    v2_actions[1, 16 + 8] = 1.0
    # Row 2: ORD_NONE (index 0 -> slot 16=1.0) even with slot 12=1.0, slot 13=1.0 -> None throw, detonate=True
    v2_actions[2, 12] = 1.0
    v2_actions[2, 13] = 1.0
    v2_actions[2, 16 + 0] = 1.0
    intents = core_intents(v2_actions, seen, action_layout_version=LEGACY_V2_ACTION_LAYOUT_VERSION)
    assert [i.throw_kind for i in intents] == ["gl_40mm", "gl_40mm_smoke", None]
    assert [i.detonate for i in intents] == [False, True, True]


def test_legacy_v10e_v6_still_emits_detonate_c4_live(tmp_path: Path, spec: MapSpec, situation: SimState) -> None:
    """Legacy v10e/v6 (action_layout_version < 2) preserves slot-13 detonate_c4 and slot-12 throw_frag live."""
    enemy_delta = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM
    l0_v5_width = L0_WIDTH - enemy_delta - COOKING_OBS_DIM
    ckpt = save_model(
        tmp_path / "v10e_l0",
        {
            "obs_layout_version": LEGACY_OBS_LAYOUT_VERSION,
            "action_layout_version": LEGACY_ACTION_LAYOUT_VERSION,
            "dt": 0.1,
            "stride": 1,
        },
        "tanh_gaussian",
        level="level0",
        sizes=(l0_v5_width, LEGACY_FLAT_ACTION_DIM),
        seed=12,
    )
    loaded = load_core_model(ckpt)
    assert model_action_layout_version(loaded) == LEGACY_ACTION_LAYOUT_VERSION

    seen = reports(situation, spec)
    v1_actions = np.zeros((3, LEGACY_FLAT_ACTION_DIM), dtype=np.float32)
    v1_actions[0, 13] = 1.0  # detonate_c4 ON
    v1_actions[1, 12] = 1.0  # throw_frag ON, detonate_c4 OFF
    v1_actions[1, 13] = -1.0
    v1_actions[2, 12] = 1.0  # both ON
    v1_actions[2, 13] = 1.0
    intents = core_intents(v1_actions, seen, action_layout_version=LEGACY_ACTION_LAYOUT_VERSION)
    assert [i.detonate for i in intents] == [True, False, True]
    assert [i.throw_kind for i in intents] == [None, "frag", "frag"]
    assert all(not i.knife for i in intents)


def test_legacy_v3_and_v4_discrete_slot_melee_parity(tmp_path: Path, spec: MapSpec, situation: SimState) -> None:
    """Verify v3 (16-dim continuous switch_slot) legacy parity and v4 (19-dim 4-way slot + knife) live output."""
    ckpt_v3 = save_model(
        tmp_path / "v13_l0",
        {
            "obs_layout_version": OBS_LAYOUT_VERSION,
            "action_layout_version": LEGACY_V3_ACTION_LAYOUT_VERSION,
            "dt": 0.1,
            "stride": 1,
        },
        "tanh_gaussian",
        level="level0",
        sizes=(L0_WIDTH, LEGACY_V3_FLAT_ACTION_DIM),
        seed=13,
    )
    loaded_v3 = load_core_model(ckpt_v3)
    assert model_action_layout_version(loaded_v3) == LEGACY_V3_ACTION_LAYOUT_VERSION

    seen = reports(situation, spec)
    # v3: channel 14 continuous switch_slot (< -1/3 -> primary, > 1/3 -> secondary, else keep), channel 15 siderail.
    v3_actions = np.zeros((3, LEGACY_V3_FLAT_ACTION_DIM), dtype=np.float32)
    v3_actions[0, 14] = 1.0  # switch to secondary (place=1)
    v3_actions[0, 15] = 1.0  # siderail ON
    v3_actions[1, 14] = -1.0  # switch to primary (place=0)
    v3_actions[2, 14] = 0.0  # keep
    intents_v3 = core_intents(v3_actions, seen, action_layout_version=LEGACY_V3_ACTION_LAYOUT_VERSION)
    assert [(i.weapon_place, i.siderail, i.knife) for i in intents_v3] == [
        (1, True, False),
        (0, False, False),
        (None, False, False),
    ]
    # Legacy v3 to_dict omits "knife" key completely.
    assert all("knife" not in i.to_dict() for i in intents_v3)

    # v5: discrete 4-way slot slice [16:20] (0=keep, 1=primary, 2=secondary, 3=knife), channel 20 siderail.
    v5_actions = np.zeros((3, FLAT_ACTION_DIM), dtype=np.float32)
    v5_actions[0, FLAT_WEAPON_SLOT_SLICE[0] + 3] = 1.0  # knife
    v5_actions[0, FLAT_FIRE_IDX] = 1.0  # fire strikes with knife
    v5_actions[1, FLAT_WEAPON_SLOT_SLICE[0] + 1] = 1.0  # primary
    v5_actions[2, FLAT_WEAPON_SLOT_SLICE[0] + 0] = 1.0  # keep
    intents_v5 = core_intents(v5_actions, seen, action_layout_version=ACTION_LAYOUT_VERSION)
    assert intents_v5[0].knife is True
    assert intents_v5[0].weapon_place is None
    assert intents_v5[0].fire is True
    assert intents_v5[0].to_dict()["knife"] is True
    assert intents_v5[1].knife is False
    assert intents_v5[1].weapon_place == 0
    assert intents_v5[2].knife is False
    assert intents_v5[2].weapon_place is None

    # Legacy v4 (19-dim): discrete 4-way slot slice [14:18], channel 18 siderail.
    v4_actions = np.zeros((3, LEGACY_V4_FLAT_ACTION_DIM), dtype=np.float32)
    v4_actions[0, 14 + 3] = 1.0  # knife
    v4_actions[0, 9] = 1.0  # fire strikes with knife
    v4_actions[1, 14 + 1] = 1.0  # primary
    v4_actions[2, 14 + 0] = 1.0  # keep
    intents_v4 = core_intents(v4_actions, seen, action_layout_version=LEGACY_V4_ACTION_LAYOUT_VERSION)
    assert intents_v4[0].knife is True
    assert intents_v4[0].weapon_place is None
    assert intents_v4[0].fire is True

    # SimAction decoder parity: v5 4-way [keep, primary, secondary, knife] vs v3 continuous.
    v5_ba = np.zeros((1, 4, FLAT_ACTION_DIM), dtype=np.float32)
    for idx in range(4):
        v5_ba[0, idx, FLAT_WEAPON_SLOT_SLICE[0] + idx] = 1.0
    act_v5 = _decode_per_agent_flat_actions(jnp.asarray(v5_ba), action_layout_version=ACTION_LAYOUT_VERSION)
    assert act_v5.combat.switch_slot[0].tolist() == [-1, 0, 1, 2]

    v3_ba = np.zeros((1, 3, LEGACY_V3_FLAT_ACTION_DIM), dtype=np.float32)
    v3_ba[0, 0, 14] = -1.0
    v3_ba[0, 1, 14] = 0.0
    v3_ba[0, 2, 14] = 1.0
    act_v3 = _decode_per_agent_flat_actions(jnp.asarray(v3_ba), action_layout_version=LEGACY_V3_ACTION_LAYOUT_VERSION)
    assert act_v3.combat.switch_slot[0].tolist() == [0, -1, 1]


def test_exam_decoder_legacy_v12d_and_v10e_parity() -> None:
    """Exam/livematch flat decoders preserve legacy v12d 9-way/C4 and v10e/v6 C4 detonate with materialized bools."""
    # 1. Legacy v12d (25-dim, action_layout_version=2): 9-way ordnance [16:25] + slot-13 C4 detonate.
    v2_ba = np.zeros((1, 3, LEGACY_V2_FLAT_ACTION_DIM), dtype=np.float32)
    v2_ba[0, 0, 16 + ORD_C4] = 1.0  # agent 0 throws C4
    v2_ba[0, 1, 12] = 1.0  # slot 12 ON but 9-way picks ORD_NONE -> no throw
    v2_ba[0, 1, 13] = 1.0  # slot 13 ON -> detonate_c4=True
    v2_ba[0, 1, 16 + 0] = 1.0
    v2_ba[0, 2, 16 + 7] = 1.0  # agent 2 fires gl_40mm
    act_v2 = _decode_per_agent_flat_actions(jnp.asarray(v2_ba), action_layout_version=LEGACY_V2_ACTION_LAYOUT_VERSION)
    assert act_v2.ordnance.throw_kind[0].tolist() == [ORD_C4, 0, 7]
    assert act_v2.ordnance.detonate_c4[0].tolist() == [False, True, False]
    assert act_v2.ordnance.hold_cook is not None
    assert act_v2.ordnance.throw_underhand is not None
    assert act_v2.ordnance.immediate_throw is not None
    assert bool(jnp.all(act_v2.ordnance.immediate_throw))

    # 2. Legacy v10e/v6 (16-dim, action_layout_version=1): slot-12 throw_frag + slot-13 detonate_c4.
    v1_ba = np.zeros((1, 2, LEGACY_FLAT_ACTION_DIM), dtype=np.float32)
    v1_ba[0, 0, 13] = 1.0  # detonate_c4 ON, no frag
    v1_ba[0, 1, 12] = 1.0  # throw_frag ON, detonate_c4 ON
    v1_ba[0, 1, 13] = 1.0
    act_v1 = _decode_per_agent_flat_actions(jnp.asarray(v1_ba), action_layout_version=LEGACY_ACTION_LAYOUT_VERSION)
    assert act_v1.ordnance.throw_kind[0].tolist() == [0, ORD_FRAG]
    assert act_v1.ordnance.detonate_c4[0].tolist() == [True, True]
    assert act_v1.ordnance.immediate_throw is not None
    assert bool(jnp.all(act_v1.ordnance.immediate_throw))


# The ordnance choices of the cooked grenades and the ticks of the hold: a short one, a long one, past the fuse's start,
# underhand, one whose order level 1 takes back, and one whose thrower dies.
HOLDS: Final = {
    "short": (1, False, 3, None, None),
    "long": (1, False, 40, None, None),
    "underhand": (1, True, 30, None, None),
    "smoke": (2, False, 45, None, None),
    "withdrawn": (1, False, 35, 10, None),
    "death": (1, False, 60, None, 30),
}


@pytest.fixture(scope="module")
def stepped(spec: MapSpec, situation: SimState) -> Any:
    """One tick of core's round, and an observation of the puppet for the brain."""
    rules = spec.rules

    def step(state: SimState, flat: jax.Array, kind: jax.Array) -> SimState:
        action = decode_flat_action(
            flat, 1, 8, ordered_utility_kind=latch_ordered_utility_kind(kind, state.agents.cooking_kind[:, 0])[:, None]
        )
        return sim_step(jax.random.key(7), state, action, spec.tables, spec.config, rules=rules)[0]

    # The second round of `situation` stands on no ladder. Only the numbers of the throw are compared.
    return jax.jit(step), reports(situation, spec)[1]


class _Plugin:
    """The plugin's side of a throw: the button goes down 1.2 s after the order and up again 1.77 s later at the
    earliest, underhand 1.53 s."""

    def __init__(self, base: Observation, kind: int, *, underhand: bool) -> None:
        self.base, self.kind = base, kind
        self.earliest = 1.53 if underhand else 1.77
        self.ordered: float | None = None
        self.let_go: float | None = None
        self.holding = True

    def request(self, time: float) -> tuple[Observation, str | None, float | None]:
        """The observation at `time`, and what the plugin says of the throw and of `held`."""
        ordered = self.ordered
        running = ordered is not None and (self.let_go is None or time < self.let_go + 0.3)
        down = 0.0 if ordered is None else time - ordered - 1.2
        if running and self.let_go is None and not self.holding and down >= self.earliest - 1e-6:
            self.let_go = time
        held = down if running and self.let_go is None and down >= -1e-6 else None
        count = 2 - (ordered is not None and (running or self.let_go is not None))
        left = 0.0 if ordered is None else max(ordered + 2.9 - time, 0.1 if running else 0.0)
        frags = count if self.kind == ORD_FRAG else 2
        body = replace(
            self.base.body or BodyState(),
            frags=frags,
            ordnance=(frags, count if self.kind == ORD_SMOKE else 2, 0, 0, 0, 0, 0, 0),
            throw_left=left,
        )
        return replace(self.base, time=time, body=body), "armed" if running else None, held

    def answer(self, time: float, intent: Intent) -> None:
        self.holding = isinstance(intent, HandIntent) and intent.throw_hold
        if self.ordered is None and self.holding:
            self.ordered = time


@pytest.mark.parametrize("case", HOLDS)
def test_a_held_grenade_reads_as_in_core(
    spec: MapSpec, model: CoreModel, core_vectors: Any, stepped: Any, case: str
) -> None:
    kind, underhand, hold, withdrawn, death = HOLDS[case]
    state, _ = sim_reset(jax.random.key(3), spec.tables, spec.config, batch_size=1, rules=spec.rules)
    a = state.agents
    state = state._replace(
        agents=a._replace(
            frag_stock=jnp.full_like(a.frag_stock, 2),
            ordnance_stock=jnp.zeros_like(a.ordnance_stock).at[:, 0, ORD_SMOKE].set(2),
        )
    )
    step, base = stepped
    names = [field.name for field in core_inputs(RAYS) for _ in range(field.width)]
    compared = [i for i, n in enumerate(names) if n in ("frag_stock", "throw_busy", "cooking", "ordnance_stock")]
    hands, plugin = Hands(1, 0.1), _Plugin(base, kind, underhand=underhand)
    released = []
    for tick in range(90):
        time = round(tick * 0.1, 1)
        alive = death is None or tick < death
        o, throw_state, held = plugin.request(time)
        o = o if alive else replace(o, health=0)
        if alive:
            seen = hands.see(0, o, throw_state, held)
            live = np.asarray(input_vectors([seen], TEAM_SECURITY, spec, model, hands=hands.table()))[0]
            core = core_vectors(state, spec.tables)[0]
            assert live[compared] == pytest.approx(core[compared], abs=1e-5), f"tick {tick}"
        else:
            hands.reset(0)
            assert hands.kind[0] == ORD_NONE
            break
        level1 = 0 if withdrawn is not None and tick >= withdrawn else kind
        flat = np.zeros((1, FLAT_ACTION_DIM), np.float32)
        flat[0, FLAT_DEPLOY_UTILITY_IDX] = float(tick < hold)
        flat[0, FLAT_THROW_UNDERHAND_IDX] = 1.0 if underhand and tick == 0 else -1.0
        latched = int(hands.kind[0]) or level1
        (intent,) = core_intents(
            jnp.asarray(flat),
            [seen],
            ordered_utility_kind=np.asarray([latched], np.int8),
            hand=lambda _, code, under, seen=seen: hands.act(0, seen, code, under),
        )
        if isinstance(intent, HandIntent):
            assert (intent.throw_kind, intent.underhand) == (ORDNANCE[kind - 1], underhand)
        plugin.answer(time, intent)
        if death is not None and tick + 1 >= death:
            state = state._replace(agents=state.agents._replace(health=state.agents.health.at[:, 0].set(0.0)))
            state = state._replace(agents=state.agents._replace(alive=state.agents.alive.at[:, 0].set(False)))
        before = int(state.agents.cooking_kind[0, 0])
        state = step(state, jnp.asarray(flat), jnp.asarray([level1], jnp.int8))
        if before and not int(state.agents.cooking_kind[0, 0]):
            released.append(tick)
        if isinstance(intent, HandIntent) and not intent.throw_hold and hands.kind[0] == ORD_NONE:
            assert released == [tick]
    if death is None:
        assert released == [max(hold, {False: 29, True: 27}[underhand])]


def test_only_a_report_ends_a_hold_that_the_plugin_refused_and_the_charge_has_a_reach() -> None:
    o = Observation(0.0, 0, (0.0, 0.0, 0.0), 0, (0.0, 0.0), 100, body=BodyState(ordnance=(1, 0, 0, 0, 0, 0, 0, 0)))
    hands = Hands(1, 0.1)
    assert hands.act(0, o, ORD_FRAG, False) == (ORD_FRAG, True, False)
    hands.see(0, replace(o, time=REFUSED_AFTER), None, None)
    assert hands.kind[0] == ORD_FRAG
    hands.see(0, replace(o, time=REFUSED_AFTER + 0.1), None, None)
    assert hands.kind[0] == ORD_NONE
    # Core's reach of the detonator.
    laid = replace(o, body=BodyState(charge_out=True))
    for x, near in ((0.0, True), (2500.0, True), (2501.0, False)):
        hands.see(0, replace(laid, position=(x, 0.0, 0.0)), None, None)
        assert hands.near[0] == near
    seen = [laid, laid]
    assert live_l1_utility_mask(seen, np.asarray([True, False], np.bool_))[:, -1].tolist() == [True, False]


def test_the_order_of_a_held_grenade_goes_with_each_answer() -> None:
    orders = ThrowOrders()
    for state, hold in ((None, True), ("drawing", True), ("armed", False)):
        intent = HandIntent(throw_kind="frag", throw_view=(30.0, 5.0, 0.0), throw_hold=hold, underhand=True)
        throw = orders.step(5, intent, state, time=0.0, position=(0.0, 0.0, 0.0), center=lambda _: (0.0, 0.0, 0.0))
        assert throw is not None
        assert (throw.kind, throw.hold, throw.underhand) == ("frag", hold, True)


def test_contact_yaw_and_weapon_roundtrip_and_legacy_v7_parity(
    tmp_path: Path, spec: MapSpec, situation: SimState
) -> None:
    """Contact(yaw, weapon) round-trips cleanly, defaults when omitted, and legacy v7 checkpoints still load."""
    full_c = Contact(id=7, position=(10.0, 20.0, 30.0), stance=1, yaw=135.5, weapon="weapon_mosin")
    raw_full = full_c.to_dict()
    assert raw_full == {"id": 7, "position": [10.0, 20.0, 30.0], "stance": 1, "yaw": 135.5, "weapon": "weapon_mosin"}
    assert Contact.from_dict(raw_full) == full_c

    minimal_raw = {"id": 3, "position": [1.0, 2.0, 3.0]}
    minimal_c = Contact.from_dict(minimal_raw)
    assert minimal_c == Contact(id=3, position=(1.0, 2.0, 3.0), stance=None, yaw=None, weapon=None)
    assert minimal_c.to_dict() == minimal_raw

    # Legacy v7 checkpoint (without enemy_attn) loads cleanly and runs against v8 live input_vectors.
    enemy_delta = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM
    l0_v7_width = L0_WIDTH - enemy_delta
    ckpt_v7 = save_model(
        tmp_path / "legacy_v7_l0",
        {"obs_layout_version": LEGACY_V7_OBS_LAYOUT_VERSION, "dt": 0.1, "stride": 1},
        "tanh_gaussian",
        level="level0",
        sizes=(l0_v7_width, FLAT_ACTION_DIM),
        seed=17,
    )
    loaded_v7 = load_core_model(ckpt_v7)
    seen = reports(situation, spec)
    vecs = input_vectors(seen, TEAM_SECURITY, spec, loaded_v7)
    acts_v7, hidden_v7, logits_v7 = loaded_v7.policy.act_fn(vecs, prev_done=jnp.ones(len(seen), dtype=jnp.bool_))
    assert acts_v7.shape == (len(seen), FLAT_ACTION_DIM)
    assert hidden_v7.shape == (len(seen), 8)
    assert np.all(np.isfinite(np.asarray(logits_v7)))

    # Enemy-set v8 contact yaw & theater weapon properties flow cleanly into input_vectors.
    o = seen[0]
    x, y, z = o.position
    yaw_rad = math.radians(o.view[0])
    fwd = (math.cos(yaw_rad), math.sin(yaw_rad))
    near_pistol = Contact(
        10,
        (x + 150.0 * fwd[0], y + 150.0 * fwd[1], z),
        stance=0,
        yaw=o.view[0],  # facing away from observer -> facing_me_cos ~ -1.0
        weapon="weapon_makarov",
    )
    far_sniper = Contact(
        11,
        (x + 900.0 * fwd[0], y + 900.0 * fwd[1], z),
        stance=2,
        yaw=(o.view[0] + 180.0) % 360.0,  # facing directly at observer -> facing_me_cos ~ +1.0
        weapon="weapon_mosin",
    )
    unknown_c = Contact(
        12,
        (x + 400.0 * fwd[0], y + 400.0 * fwd[1], z),
        stance=1,
        yaw=None,
        weapon=None,
    )
    obs_custom = replace(o, enemies=(near_pistol, unknown_c, far_sniper))
    vec = np.asarray(input_vectors([obs_custom], TEAM_SECURITY, spec, load_core_model(save_model(tmp_path / "v8_m"))))[
        0
    ]
    enemy_slots = vec[_places("enemies")].reshape(ENEMY_SET_K, ENEMY_SLOT_DIM)
    assert enemy_slots[0, 0] == pytest.approx(1.0)
    assert enemy_slots[1, 0] == pytest.approx(1.0)
    assert enemy_slots[2, 0] == pytest.approx(1.0)
    assert enemy_slots[3, 0] == pytest.approx(0.0)
    # Slot 0 (nearest, pistol facing away): facing_me_cos ~ -1.0, weapon_known == 1.0
    assert enemy_slots[0, 8] == pytest.approx(-1.0, abs=1e-4)
    assert enemy_slots[0, 9] == pytest.approx(1.0)
    # Slot 1 (unknown yaw & weapon): facing_me_cos == 0.0, weapon_known == 0.0, weapon props == 0.0
    assert enemy_slots[1, 8] == pytest.approx(0.0, abs=1e-5)
    assert np.allclose(enemy_slots[1, 9:14], 0.0, atol=1e-6)
    # Slot 2 (distant sniper facing directly at bot): facing_me_cos ~ +1.0, weapon_known == 1.0, higher damage/range
    assert enemy_slots[2, 8] == pytest.approx(1.0, abs=1e-4)
    assert enemy_slots[2, 9] == pytest.approx(1.0)
    assert float(enemy_slots[2, 10]) > float(enemy_slots[0, 10])  # higher damage
    assert float(enemy_slots[2, 11]) > float(enemy_slots[0, 11])  # longer falloff_end range


def test_live_launcher_enemy_slots_and_legacy_count_conversion(
    tmp_path: Path, spec: MapSpec, situation: SimState
) -> None:
    """Live launchers populate enemy weapon stats and legacy v7/v6/v5 adapters restore clip(n/16, 0, 1) counts."""
    o = reports(situation, spec)[0]
    x, y, z = o.position
    yaw_rad = math.radians(o.view[0])
    fwd = (math.cos(yaw_rad), math.sin(yaw_rad))
    rpg_c = Contact(
        20,
        (x + 250.0 * fwd[0], y + 250.0 * fwd[1], z),
        stance=0,
        yaw=(o.view[0] + 180.0) % 360.0,
        weapon="weapon_rpg7",
    )
    m203_c = Contact(
        21,
        (x + 350.0 * fwd[0], y + 350.0 * fwd[1], z),
        stance=1,
        yaw=(o.view[0] + 180.0) % 360.0,
        weapon="weapon_m203_he",
    )
    obs_launch = replace(o, enemies=(rpg_c, m203_c))
    vec_launch = np.asarray(
        input_vectors([obs_launch], TEAM_SECURITY, spec, load_core_model(save_model(tmp_path / "v8_launch")))
    )[0]
    l_slots = vec_launch[_places("enemies")].reshape(ENEMY_SET_K, ENEMY_SLOT_DIM)
    assert l_slots[0, 9] == pytest.approx(1.0)
    assert l_slots[0, 10] == pytest.approx(math.tanh(230.0 / 100.0), abs=1e-4)
    assert l_slots[0, 13] == pytest.approx(math.tanh(1.0 / 30.0), abs=1e-4)
    assert l_slots[1, 9] == pytest.approx(1.0)
    assert l_slots[1, 10] == pytest.approx(math.tanh(170.0 / 100.0), abs=1e-4)
    assert l_slots[1, 13] == pytest.approx(math.tanh(1.0 / 30.0), abs=1e-4)

    enemy_delta = ENEMY_SET_DIM - LEGACY_V7_ENEMY_OBS_DIM
    l0_v7_width = L0_WIDTH - enemy_delta
    v8_allies_idx = int(_places("vis_allies_count")[0])
    v7_allies_idx = v8_allies_idx - enemy_delta
    counts = (1, 2, 5, 16)
    raw_v8 = np.zeros((len(counts), L0_WIDTH), dtype=np.float32)
    for i, n in enumerate(counts):
        raw_v8[i, 34] = float(np.tanh(n / 4.0))
        raw_v8[i, v8_allies_idx] = float(np.tanh(n / 4.0))
    expected_counts = np.asarray([min(n / 16.0, 1.0) for n in counts], dtype=np.float32)

    captured: list[np.ndarray] = []

    def _spy_act(obs_in: jax.Array, *_a: object, **_kw: object) -> tuple[jax.Array, jax.Array, jax.Array]:
        captured.append(np.asarray(obs_in))
        return jnp.zeros((int(obs_in.shape[0]), FLAT_ACTION_DIM)), jnp.zeros((int(obs_in.shape[0]), 8)), obs_in

    for layout_ver, width in (
        (LEGACY_V7_OBS_LAYOUT_VERSION, l0_v7_width),
        (LEGACY_V6_OBS_LAYOUT_VERSION, l0_v7_width - COOKING_OBS_DIM + ORDNANCE_STOCK_OBS_DIM),
        (LEGACY_OBS_LAYOUT_VERSION, l0_v7_width - COOKING_OBS_DIM),
    ):
        captured.clear()
        ckpt = save_model(
            tmp_path / f"legacy_counts_v{layout_ver}",
            {"obs_layout_version": layout_ver, "dt": 0.1, "stride": 1},
            "tanh_gaussian",
            level="level0",
            sizes=(width, FLAT_ACTION_DIM),
            seed=23 + layout_ver,
        )
        m = load_core_model(ckpt)
        spy = _with_legacy_obs_adapter(
            m.policy._replace(act_fn=_spy_act),
            obs_layout=layout_ver,
            has_macro=False,
            base_l0_v8=L0_WIDTH,
            num_rays=m.rays,
        )
        spy.act_fn(jnp.asarray(raw_v8))
        adapted = captured[0]
        np.testing.assert_allclose(adapted[:, 34], expected_counts, atol=1e-5)
        np.testing.assert_allclose(adapted[:, v7_allies_idx], expected_counts, atol=1e-5)


# Measured in the game: the old weapon, the new one, whether that is its first draw, the put-away and the draw.
SWITCHES: Final = (
    ("weapon_m590", "weapon_m9", True, 0.56, 1.27),
    ("weapon_m590", "weapon_m9", False, 0.56, 0.46),
    ("weapon_m9", "weapon_m590", False, 0.46, 0.71),
    ("weapon_m590", "weapon_kabar", False, 0.56, 0.63),
    ("weapon_kabar", "weapon_m590", False, 0.43, 0.71),
)


@pytest.mark.parametrize(("team", "rate"), [(TEAM_SECURITY, 1.0), (TEAM_INSURGENT, 3.0)])
def test_a_switch_is_told_as_one_time_tick_by_tick(
    spec: MapSpec, model: CoreModel, situation: SimState, team: int, rate: float
) -> None:
    me = reports(situation, spec)[0]
    # A puppet that stands still on the ground: nothing but the switch lowers its gun.
    body = replace(
        me.body or BodyState(),
        velocity=(0.0, 0.0, 0.0),
        stance=0,
        on_ground=True,
        on_ladder=False,
        stance_changing=False,
        crawl_blocks_reload=False,
    )
    meta = {**model.policy.meta, "extra_meta": {"obs_layout_version": 8, "action_layout_version": 4}}
    new_model = replace(model, policy=model.policy._replace(meta=meta))
    names = [field.name for field in core_inputs(model.rays) for _ in range(field.width)]
    for old_gun, new_gun, first, put_away, draw in SWITCHES:
        drawn = draw / rate
        total = put_away + drawn
        for tick in range(int(total / TICK) + 3):
            t = tick * TICK
            # What the plugin says: the put-away that is left, then the draw that is left.
            if t < put_away:
                said = replace(
                    body, fire_left=put_away - t, gun_lowered=False, drawing=False, draw_next=new_gun, draw_first=first
                )
            else:
                said = replace(
                    body, fire_left=max(total - t, 0.0), gun_lowered=False, drawing=t < total, draw_next=None
                )
            vector = np.asarray(input_vectors([replace(me, body=said)], team, spec, new_model))[0]
            # Core's course: one timer of the whole switch from the order on, and the lowered gun while it runs.
            left = max(total - t, 0.0)
            assert vector[names.index("weapon_ready")] == pytest.approx(left / READY_SECONDS, abs=2e-3), (old_gun, tick)
            assert vector[names.index("gun_lowered")] == float(left > 1e-9), (old_gun, tick)


def test_an_older_model_reads_a_switch_unchanged(spec: MapSpec, model: CoreModel, situation: SimState) -> None:
    me = reports(situation, spec)[0]
    body = replace(me.body or BodyState(), fire_left=0.3, gun_lowered=False)
    switching = replace(body, drawing=False, draw_next="weapon_m9", draw_first=True)
    meta = {**model.policy.meta, "extra_meta": {"obs_layout_version": 7, "action_layout_version": 3}}
    old = replace(model, policy=model.policy._replace(meta=meta))
    said = input_vectors([replace(me, body=switching)], TEAM_SECURITY, spec, old)
    plain = input_vectors([replace(me, body=body)], TEAM_SECURITY, spec, old)
    assert np.asarray(said).tolist() == np.asarray(plain).tolist()
