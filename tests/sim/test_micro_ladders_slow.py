"""Consolidated micro-tests: ladders slow."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, TypedDict, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.model.navgraph import LADDER_SPEED
from mapgen.sim import hullroutes, level0env, movementexam, rays, trainer
from mapgen.sim.clipcheck import clip_check
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.grenadestage import THROW_FEATURES, GrenadeEnvironment
from mapgen.sim.hullroutes import cut_off_stages, hull_links_path, with_hull_links
from mapgen.sim.jaxmotor import IntentArrays, idle_intents
from mapgen.sim.level0env import GOAL_FRACTION, Level0Config, reset, scripted_policy, step
from mapgen.sim.map import visibility_matrix
from mapgen.sim.micromaps import micro_map
from mapgen.sim.regions import RegionSource, load_sources
from mapgen.sim.trainer import TrainConfig, Trainer, feature_count, features
from tests.sim import parity_world as world
from tests.sim.test_hull_clip import _yard
from tests.sim.test_hullfall import _ledge_yard

# --- test_ladder_exam_share ---

BATCH = 256

SHARE = 0.35


def _ladder_starts(config: Level0Config, seed: int) -> int:
    state, _ = level0env.reset(jax.random.key(seed), config)
    maps = config.maps()
    route = np.asarray(state.route)
    count = 0
    for i, m in enumerate(int(x) for x in np.asarray(state.map_id)):
        areas = movementexam._area_walk(maps[m], route[i, :2])
        count += movementexam.route_terrain(maps[m], areas) == "ladder"
    return count


def test_a_rejected_ladder_setup_is_drawn_again_as_a_ladder_setup() -> None:
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=BATCH,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0), micro_map("corridor", 8, 0)),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": SHARE},
    )
    _, _, setups = level0env.reset_counted(jax.random.key(0), config)
    assert int(np.asarray(setups.rejected)[0]) >= 50
    counts = [_ladder_starts(config, seed) for seed in range(3)]
    assert min(counts) >= 70, counts


# --- test_ladder_fall_count ---


def _stand_still(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    return idle_intents(obs.time.shape[0])


def _ladder_fall_count_config() -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
    )


def test_a_bot_waiting_at_the_foot_while_the_route_climbs_has_not_fallen() -> None:
    episodes = movementexam.play(_stand_still, _ladder_fall_count_config(), 0)
    ladders = [e for e in episodes if e["kind"] == "ladder"]
    waiting = [e for e in ladders if not e["reached"]]
    assert len(waiting) >= 8
    assert not any(e["fell"] for e in waiting)


def test_an_exam_episode_on_a_ladder_route_that_walks_off_the_ledge_has_fallen() -> None:
    config = replace(
        Level0Config(
            stage=LEVEL0_MOVEMENT.stage,
            batch=8,
            episode_seconds=9.0,
            ladder_training=True,
            goal_ranges=True,
            with_target=False,
            terrain_shares={"ladder": 1.0},
        ),
        region_sources={"ledge_coop": _ledge_yard(True)},
        region_count=1,
        held_out=(),
    )
    episodes = movementexam.play(_walk_to_the_floor, config, 0)
    assert any(e["kind"] == "ladder" for e in episodes)
    assert any(e["fell"] for e in episodes if e["kind"] == "ladder")


def _walk_to_the_floor(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """Walks off the plateau's edge beside the ladder, not into it: a bot that moves into the ladder while its route
    takes it mounts it."""
    n = obs.time.shape[0]
    point = jnp.broadcast_to(jnp.array([400.0, 300.0, 0.0], jnp.float32), (n, 3))
    return idle_intents(n)._replace(has_move_point=jnp.ones(n, jnp.bool_), move_point=point)


# --- test_ladder_observation ---


class _LadderExtra(TypedDict, total=False):
    terrain_shares: dict[str, float]


def _ladder_observation_config(map_name: str, size: int, **extra: Unpack[_LadderExtra]) -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        ladder_training=True,
        fixed_maps=(micro_map(map_name, size, 0),),
        goal_ranges=True,
        with_target=False,
        **extra,
    )


def test_the_observation_names_a_ladder_as_the_next_link() -> None:
    config = _ladder_observation_config("ladder", 2, terrain_shares={"ladder": 1.0})
    state, obs = level0env.reset(jax.random.key(0), config)
    assert np.asarray(obs.next_link).shape == (config.batch, 4)
    link = np.zeros((config.batch, 4), np.float32)
    for k in jax.random.split(jax.random.key(1), 6):
        result = level0env.step(state, level0env.walking_policy(obs, k))
        state, obs = (result.state, result.observation)
        now = np.asarray(obs.next_link)
        link = np.where(now[:, :1] == 1.0, now, link)
    on_ladder = link[:, 0] == 1.0
    assert on_ladder.any()
    assert np.allclose(np.linalg.norm(link[on_ladder, 1:3], axis=-1), 1.0, atol=0.0001)
    assert set(link[on_ladder, 3]) <= {-1.0, 1.0}


def test_the_observation_has_no_ladder_next_link_on_a_flat_map() -> None:
    _, obs = level0env.reset(jax.random.key(0), _ladder_observation_config("corridor", 8))
    assert (np.asarray(obs.next_link) == 0.0).all()


def test_the_network_input_gains_the_ladder_inputs_only_with_ladder_training() -> None:
    _, obs = level0env.reset(jax.random.key(0), _ladder_observation_config("ladder", 2))
    plain = obs._replace(next_link=None)
    width = trainer.features(obs).shape[-1]
    assert width == trainer.features(plain).shape[-1] + trainer.LADDER_FEATURES
    assert trainer.feature_count(ladders=True) - trainer.feature_count() == trainer.LADDER_FEATURES
    assert trainer.feature_count(ladders=False) == trainer.feature_count()


# --- test_ladder_platform ---

FLOOR = (192.0, 0.0, 0.0)

TOP = (96.0, 0.0, world.PLATEAU)

RUNS = {"level0": world.run_level0, "level1": world.run_level1, "level2": world.run_level2}


@pytest.mark.parametrize("level", RUNS)
@pytest.mark.parametrize(("start", "goal"), [(FLOOR, TOP), (TOP, FLOOR)], ids=["up", "down"])
def test_a_bot_takes_the_ladder_between_the_floor_and_the_platform(
    level: str, start: world.Point, goal: world.Point
) -> None:
    trace = RUNS[level](world.yard(ladder=True, platform=True), start, goal, 60)
    x, z = (trace.positions[:, 0], trace.positions[:, 2])
    climbing = (z > 1.0) & (z < world.PLATEAU - 1.0)
    assert climbing.sum() >= world.PLATEAU / (LADDER_SPEED * world.TICK) - 2
    assert np.allclose(x[climbing], world.EDGE, atol=0.1)
    assert np.abs(np.diff(z)).max() <= LADDER_SPEED * world.TICK + 0.1
    after = np.flatnonzero(climbing)[-1] + 1
    assert np.abs(z[after:] - goal[2]).max() <= 1.0
    assert np.linalg.norm(trace.positions[-1] - np.asarray(goal)) <= 2.0
    assert trace.lost[-1] == 0.0


def _wide_platform() -> RegionSource:
    """The yard with the ladder at the corner of one wide platform area, and with a small area on the floor beside the
    foot of the ladder. The nearest centre to the ladder's end is that of another area at both ends, and a straight
    walk between the centres of the two areas passes the ladder by."""
    yard = world.yard(ladder=True, platform=True)
    half = world.SPACING / 2
    areas = {a.id: a for a in yard.sim.areas}
    wide, dropped = (world.SIDE, {world.SIDE + 1, world.SIDE + 2})
    top = 2.5 * world.SPACING
    x0, x1, z = (half, world.EDGE, world.PLATEAU)
    corners = ((x0, -half, z), (x1, -half, z), (x1, top, z), (x0, top, z))
    areas[wide] = replace(areas[wide], center=(96.0, (top - half) / 2, z), corners=corners)
    kept = [a for a in yard.sim.areas if a.id not in dropped]
    ids = {a.id: k for k, a in enumerate(kept)}
    edges = [
        replace(e, source=ids[e.source], target=ids[e.target])
        for e in yard.sim.edges
        if e.source in ids and e.target in ids
    ]
    everyone = {k: [k] for k in ids.values()}
    seen = visibility_matrix(list(ids.values()), everyone)
    sim = replace(
        yard.sim,
        areas=tuple(replace(areas[a.id], id=ids[a.id]) for a in kept),
        edges=tuple(edges),
        visibility=seen,
        ray_visibility=seen,
    )
    return RegionSource(sim, yard.mesh)


@pytest.mark.parametrize("up", [True, False], ids=["up", "down"])
def test_a_scripted_bot_finds_the_ladder_at_the_corner_of_a_wide_area(up: bool) -> None:
    source = _wide_platform()
    top = next(a.center for a in source.sim.areas if a.center[2] > 1.0 and a.corners[2][1] > 2 * world.SPACING)
    start, goal = (FLOOR, top) if up else (top, FLOOR)
    trace = world.run_level2(source, start, goal, 70)
    z = trace.positions[:, 2]
    assert ((z > 1.0) & (z < world.PLATEAU - 1.0)).sum() >= world.PLATEAU / (LADDER_SPEED * world.TICK) - 2
    assert np.linalg.norm(trace.positions[-1] - np.asarray(goal)) <= 2.0
    assert trace.lost[-1] == 0.0


def test_a_bot_at_the_foot_mounts_though_another_area_s_centre_is_nearer() -> None:
    rects = [(0.0, 0.0, 300.0, 300.0), (300.0, 130.0, 340.0, 170.0), (300.0, 90.0, 340.0, 130.0)]
    centers = [((a + c) / 2, (b + d) / 2, z) for (a, b, c, d), z in zip(rects, (0.0, 200.0, 0.0), strict=True)]
    ladders = level0env.EpisodeLadders(
        ends=jnp.asarray([[[(300.0, 150.0, 0.0), (300.0, 150.0, 200.0)]]], jnp.float32),
        links=jnp.asarray([[1]], jnp.int32),
        areas=jnp.asarray([0], jnp.int32),
        bounds=jnp.asarray(rects, jnp.float32),
        centers=jnp.asarray(centers, jnp.float32),
        area_count=jnp.int32(3),
        dt=jnp.float32(world.TICK),
    )
    place = jnp.asarray([[290.0, 150.0, 0.0]], jnp.float32)
    one = jnp.ones(1, jnp.bool_)
    _, link, _ = level0env.climb_on_ladders(
        ladders,
        place,
        ladders.centers[1:2],
        one,
        ladders.centers[1:2],
        ~one,
        jnp.asarray([jnp.nan]),
        jnp.asarray([-1]),
        jnp.asarray([0]),
    )
    assert int(link[0]) == 0


# --- test_ladder_stage_widths ---


def _ladder_stage_widths_config() -> TrainConfig:
    return TrainConfig(hidden=8, rollout_episodes=4, ladder_training=True)


def test_the_observation_is_as_wide_as_the_network_input_with_ladder_training(tmp_path: Path) -> None:
    config = _ladder_stage_widths_config()
    trainer = Trainer(tmp_path, config)
    _, obs = level0env.reset(jax.random.key(0), trainer._env(4))
    width = features(obs, config.senses).shape[-1]
    assert width == feature_count(config.senses, ladders=True) + rays.ray_features(config.rays)


def test_the_grenade_head_pads_to_the_input_width_with_ladder_training() -> None:
    env = GrenadeEnvironment(_ladder_stage_widths_config())
    params = env.trainer._initial().params
    assert env._trunk(params, jnp.zeros((2, THROW_FEATURES))).shape == (2, 8)


# --- test_ladderallowance ---


def test_scripted_mover_reaches_a_ladder_goal_within_the_share_of_the_episode_the_goal_is_set_for() -> None:
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=64,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
    )
    lengths: list[np.ndarray] = []

    def note(state: level0env.Level0State) -> level0env.Level0State:
        lengths.append(np.asarray(state.steps))
        return state

    episodes = movementexam.play(level0env.walking_policy, config, 0, arrange=note)
    assert {e["kind"] for e in episodes} == {"ladder"}
    assert all(e["reached"] for e in episodes)
    slack = [GOAL_FRACTION * n * config.dt - e["time"] for e, n in zip(episodes, lengths[0], strict=True)]
    assert min(slack) >= -0.005
    assert min(slack) <= config.dt * 1.5


def test_a_bot_waiting_at_a_ladder_foot_while_the_pace_point_climbs_is_not_charged_as_fallen() -> None:
    config = Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        ladder_training=True,
        fixed_maps=(micro_map("ladder", 2, 0),),
        goal_ranges=True,
        with_target=False,
        terrain_shares={"ladder": 1.0},
        reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 5.0, "time": 0.5, "fall": 20.0},
    )
    state, _ = level0env.reset(jax.random.key(0), config)
    idle = idle_intents(config.batch)
    fallen = np.zeros(config.batch, bool)
    for _ in range(config.steps):
        result = level0env.step(state, idle)
        state = result.state
        fallen |= np.asarray(result.info.fell)
    assert not fallen.any()


# --- test_hull_fall_corpus ---

_hull_fall_corpus_MAPS = ("ministry_coop", "market_coop")

BAR = 0.01


@pytest.mark.corpus
@pytest.mark.parametrize("name", _hull_fall_corpus_MAPS)
def test_bots_that_fall_over_time_clip_and_float_in_at_most_a_share_of_the_ticks(corpus_dir: Path, name: str) -> None:
    source = load_sources(corpus_dir, [name])[name]
    config = replace(
        Level0Config(batch=16, episode_seconds=20.0, falling=True),
        region_sources={name: source},
        region_count=4,
        held_out=(),
    )
    state, obs = reset(jax.random.key(5), config)
    stepper = jax.jit(step)
    feet, airborne = ([], [])
    for k in range(config.steps):
        result = stepper(state, scripted_policy(obs, jax.random.key(k)))
        state, obs = (result.state, result.observation)
        present = np.stack([np.ones(config.batch, bool), np.asarray(state.has_target)], axis=1)
        feet.append(np.asarray(state.motors.position)[present])
        airborne.append(np.asarray(state.fall_speed)[present] > 0.0)
    points, in_air = (np.concatenate(feet), np.concatenate(airborne))
    assert source.mesh is not None
    clipped, floating = clip_check(source.mesh, points, np.zeros(len(points), np.int64))
    print(
        f"{name}: {len(points)} positions, clipped {clipped.mean():.4f}, "
        f"floating {floating[~in_air].mean():.4f} of the {int((~in_air).sum())} on the ground, "
        f"{int(in_air.sum())} in the air"
    )
    assert clipped.mean() <= BAR
    assert floating[~in_air].mean() <= BAR


# --- test_hull_stage_walks ---

KNOWN_GAPS: dict[str, tuple[int, ...]] = {}

_hull_stage_walks_MAPS = ("buhriz_coop", "heights_coop", "ministry_coop", "sinjar_coop", "verticality_coop")


@pytest.mark.corpus
@pytest.mark.parametrize("name", _hull_stage_walks_MAPS)
def test_every_stage_has_a_hull_walk_from_spawn_to_objective(corpus_dir: Path, name: str) -> None:
    sim = load_sources(corpus_dir, [name])[name].sim
    without_hull = set(cut_off_stages(replace(sim, blocked_links=frozenset())))
    cut = [k for k in cut_off_stages(sim) if k not in without_hull and k not in KNOWN_GAPS.get(name, ())]
    assert cut == []


# --- test_hullroutes_transfers ---

FIXTURES = Path(__file__).parents[1] / "fixtures" / "hull_links"


def _count_transfers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    counts = [0]
    put, get = (jax.device_put, jax.device_get)

    def counting_put(*args: Any, **kwargs: Any) -> Any:
        counts[0] += 1
        return put(*args, **kwargs)

    def counting_get(*args: Any, **kwargs: Any) -> Any:
        counts[0] += 1
        return get(*args, **kwargs)

    monkeypatch.setattr(jax, "device_put", counting_put)
    monkeypatch.setattr(jax, "device_get", counting_get)
    return counts


def _transfers(monkeypatch: pytest.MonkeyPatch, tile: float) -> int:
    source = _yard("yard_coop")
    assert source.mesh is not None
    monkeypatch.setattr(hullroutes, "TILE", tile)
    monkeypatch.setattr(hullroutes, "_stack_bytes", lambda: 1 << 40)
    monkeypatch.setattr(hullroutes, "_fill_hits", lambda: 1 << 40)
    counts = _count_transfers(monkeypatch)
    with_hull_links(source.sim, source.mesh)
    return counts[0]


def test_transfers_do_not_grow_with_the_number_of_tiles(monkeypatch: pytest.MonkeyPatch) -> None:
    many = _transfers(monkeypatch, 64.0)
    one = _transfers(monkeypatch, 4096.0)
    assert many <= one + 12


def test_hull_links_of_the_yard_are_the_stored_ones_byte_for_byte(tmp_path: Path) -> None:
    source = _yard("yard_coop")
    assert source.mesh is not None
    with_hull_links(source.sim, source.mesh, tmp_path)
    built = hull_links_path(tmp_path, "yard_coop").read_bytes()
    assert built == (FIXTURES / "yard_coop.simhull.json").read_bytes()
