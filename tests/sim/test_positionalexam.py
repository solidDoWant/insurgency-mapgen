"""The positional sub-stage: its scenarios, the exam against a stronger and a weaker controller, the smoke run."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.analyze.output import dumps
from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import level0env, positionalexam, positionalstage, trainer
from mapgen.sim.jaxmotor import PEEK, IntentArrays
from mapgen.sim.level0env import Level0Config, Observation, Policy
from mapgen.sim.level0tables import _maps_fingerprint, map_tables
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.motorconstants import CORNER_RADIUS, PEEK_HOLD, PEEK_OFFSET
from mapgen.sim.positionalexam import scripted_positional
from mapgen.sim.regions import RegionSource
from mapgen.sim.trainer import TrainConfig

# Each test compiles its own loops; kept until the module ends they pile up.
# The cached plays are shared within this file: keep its tests on one worker under `--dist loadgroup`.
pytestmark = [pytest.mark.usefixtures("free_compiled_loops_each_test"), pytest.mark.xdist_group("positionalexam")]

COLUMNS = 8
SPACING = 96.0


def _area(i: int, x: float, y: float, z: float = 0.0) -> SimArea:
    h = 20.0
    corners = ((x - h, y - h, z), (x + h, y - h, z), (x + h, y + h, z), (x - h, y + h, z))
    return SimArea(i, (x, y, z), 0, corners, None)


def _map(name: str) -> SimMap:
    """A corridor along x with a cover area on each side of every column. A cover area sees its own column
    of the corridor only; the corridor sees all of itself."""
    # The last column is a floor higher, so that regions span some height as the exam asks.
    corridor = [_area(k, k * SPACING, 0.0, 80.0 if k == COLUMNS - 1 else 0.0) for k in range(COLUMNS)]
    covers = [
        _area(COLUMNS + 2 * k + s, k * SPACING, 40.0 * (1 if s == 0 else -1)) for k in range(COLUMNS) for s in (0, 1)
    ]
    areas = tuple(corridor + covers)
    edges = tuple(
        e
        for k in range(COLUMNS)
        for e in (
            *(
                [SimEdge(k, k + 1, SPACING, 1.0, "walk"), SimEdge(k + 1, k, SPACING, 1.0, "walk")]
                if k + 1 < COLUMNS
                else []
            ),
            *(
                f
                for s in (0, 1)
                for f in (
                    SimEdge(k, COLUMNS + 2 * k + s, 40.0, 1.0, "walk"),
                    SimEdge(COLUMNS + 2 * k + s, k, 40.0, 1.0, "walk"),
                )
            ),
        )
    )
    sees: dict[int, list[int]] = {}
    for a in areas:
        if a.id < COLUMNS:
            sees[a.id] = [*range(COLUMNS), *(COLUMNS + 2 * a.id, COLUMNS + 2 * a.id + 1)]
        else:
            column = (a.id - COLUMNS) // 2
            sees[a.id] = [column, a.id]
    return SimMap(name, None, areas, edges, visibility_matrix([a.id for a in areas], sees), ())


NAMES = ("a_coop", "b_coop", "c_coop", "d_coop")
HELD = ("b_coop", "d_coop")


def _training(mesh: CollisionMesh | None = None, **changes: object) -> Level0Config:
    config = Level0Config(
        batch=16,
        episode_seconds=3.0,
        region_sources={n: RegionSource(_map(n), mesh) for n in NAMES},
        region_count=4,
        held_out=HELD,
    )
    return replace(config, **changes)  # type: ignore[arg-type]


def _walker(obs: Observation, key: jax.Array) -> IntentArrays:
    """Walks into the opening and stays there, firing."""
    return scripted_positional(obs, key)._replace(primitive=jnp.zeros(obs.time.shape[0], jnp.int32))


def _dawdler(obs: Observation, key: jax.Array) -> IntentArrays:
    """Walks into the opening and stays there, never firing."""
    return _walker(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


def _never_fires(obs: Observation, key: jax.Array) -> IntentArrays:
    return scripted_positional(obs, key)._replace(fire=jnp.zeros(obs.time.shape[0], jnp.bool_))


@functools.cache
def _exam(policy: Policy, benchmark: Policy) -> dict[str, Any]:
    """Plays the exam once per controller pair; the report is read-only for the tests."""
    return positionalexam.run(policy, benchmark=benchmark, warm_start=_never_fires, training=_training(), batch=64)


def test_a_scenario_hides_the_bot_from_the_target_and_gives_the_opening_as_the_route() -> None:
    config = positionalexam.positional_config(_training(batch=32, holdout=True))
    for kind, distance in (("peek", PEEK_OFFSET), ("corner", CORNER_RADIUS)):
        kinds = jnp.full(32, positionalexam.KINDS.index(kind), jnp.int32)
        state, obs = positionalexam.reset_kinds(jax.random.key(5), config, kinds)
        away = np.linalg.norm(np.asarray(obs.waypoint - obs.position)[:, :2], axis=-1)
        assert np.allclose(away, distance, atol=1e-3)
        areas = np.asarray(state.centers)[np.asarray(state.map_id)]
        count = int(np.asarray(state.area_count)[0])
        assert count > 0
        assert not np.asarray(obs.target_visible).any()
        # The opening sees the target.
        near = np.linalg.norm(areas - np.asarray(obs.waypoint)[:, None, :], axis=-1)
        opening = near.argmin(axis=1)
        target = np.linalg.norm(areas - np.asarray(obs.target_position)[:, None, :], axis=-1).argmin(axis=1)
        assert np.asarray(state.visible)[np.asarray(state.map_id), opening, target].all()


def test_a_peek_and_a_corner_slice_expose_the_bot_less_than_walking_in() -> None:
    config = positionalexam.positional_config(_training(batch=32, holdout=True, knob_ranges=_fast_knobs()))
    for kind in positionalexam.KINDS:
        kinds = jnp.full(32, positionalexam.KINDS.index(kind), jnp.int32)
        key = jax.random.key(2)
        sliced = positionalexam.positional_scores(
            positionalexam.rollout(key, config, scripted_positional, kinds), config
        )
        walked = positionalexam.positional_scores(positionalexam.rollout(key, config, _walker, kinds), config)
        assert sliced["hit_rate"] > 0.0
        assert 0.0 < sliced["exposed_seconds"] < walked["exposed_seconds"]
        if kind == "peek":
            # The peek's time in the open (a hold, a short way out and back), not the rest of the episode.
            assert sliced["exposed_seconds"] <= PEEK_HOLD + 0.5


def _fast_knobs() -> dict[str, tuple[float, float]]:
    return {
        "reaction_time": (0.15, 0.15),
        "aim_spread": (0.5, 0.5),
        "tracking_lag": (0.05, 0.05),
        "decision_noise": (0.0, 0.0),
    }


def test_the_exam_passes_a_stronger_controller_and_fails_one_that_walks_in_against_it() -> None:
    assert _exam(scripted_positional, _dawdler)["passed"]
    failed = _exam(_walker, scripted_positional)
    assert not failed["passed"]
    assert not any(failed["near_benchmark"].values())


def test_the_exam_is_the_same_bytes_twice() -> None:
    def run() -> bytes:
        report = positionalexam.run(
            scripted_positional, benchmark=_walker, warm_start=_never_fires, training=_training(), batch=8
        )
        return dumps(report)

    assert run() == run()


def test_the_exam_results_carry_the_schema_and_both_kinds() -> None:
    report = _exam(scripted_positional, _dawdler)
    assert report["schema"] == positionalexam.SCHEMA_NAME
    assert report["schema_version"] == positionalexam.SCHEMA_VERSION
    assert set(report["results"]["policy"]) == {"peek", "corner"}


def test_the_earlier_stages_ignore_a_primitive_and_this_stage_acts_on_it() -> None:
    kinds = jnp.zeros(8, jnp.int32)
    plain = _training(batch=8, holdout=True)
    staged = positionalexam.positional_config(plain)

    def path(config: Level0Config, policy: Policy) -> np.ndarray:
        played = positionalexam.rollout(jax.random.key(4), config, policy, kinds)
        return np.asarray(played.observations.position)

    assert np.array_equal(path(plain, scripted_positional), path(plain, _walker))
    assert not np.array_equal(path(staged, scripted_positional), path(staged, _walker))


def _environment() -> positionalstage.PositionalEnvironment:
    config = TrainConfig(
        hidden=8, rollout_episodes=8, exam_episodes=8, episode_seconds=1.0, ppo_iterations=2, ppo_epochs=1
    )
    return positionalstage.PositionalEnvironment(config)


def test_the_smoke_run_gives_the_same_checkpoint_and_exam_for_a_seed() -> None:
    def run() -> tuple[bytes, dict[str, Any]]:
        env = _environment()
        state = env.start(None)
        for step in range(2):
            state = env.step(state, step)
        return env.save(state), env.exam(state)

    first, second = run(), run()
    assert first == second
    holdout = first[1]["holdout"]["policy"]
    assert {"hit_rate_peek", "exposed_seconds_peek", "hit_rate_corner", "exposed_seconds_corner"} <= set(holdout)


def test_the_positional_stage_records_a_replay_and_light_records_of_its_exam(tmp_path: Path) -> None:
    env = _environment()
    state = env.start(None)
    env.record(state, 7, tmp_path)
    replays = tmp_path / "replays"
    document = json.loads((replays / "step-00000007.json").read_text(encoding="utf-8"))
    assert document["step"] == 7
    assert len(document["bot"]) == 8
    assert (replays / "step-00000007.episode-7.light.json").is_file()


def test_a_scenario_reset_draws_the_same_episodes_and_compiles_once_per_configuration() -> None:
    from mapgen.sim.jaxcache import drain_compiles  # noqa: PLC0415

    config = positionalexam.positional_config(_training(batch=16, holdout=True))
    kinds = jnp.zeros(16, jnp.int32)
    jax.clear_caches()  # type: ignore[no-untyped-call]
    drain_compiles()
    positionalexam.reset_kinds(jax.random.key(1), config, kinds)
    # One program, not the few hundred small ones that an eager draw compiles on its first call.
    assert drain_compiles().get("compiles", 0) < 40  # type: ignore[operator]
    state, obs = positionalexam.reset_kinds(jax.random.key(2), config, kinds)
    assert drain_compiles() == {}
    with jax.disable_jit():
        eager, eager_obs = positionalexam.reset_kinds(jax.random.key(2), config, kinds)
    assert np.array_equal(np.asarray(state.motors.position), np.asarray(eager.motors.position))
    assert np.array_equal(np.asarray(obs.waypoint), np.asarray(eager_obs.waypoint))


def test_a_learned_peek_before_the_first_sighting_has_a_fixed_line_toward_the_opening() -> None:
    config = positionalexam.positional_config(_training(batch=32, holdout=True))
    kinds = jnp.full(32, positionalexam.KINDS.index("peek"), jnp.int32)
    _, obs = positionalexam.reset_kinds(jax.random.key(5), config, kinds)
    assert np.asarray(obs.target_never_seen).all()
    action = jnp.zeros((32, trainer.ACTION), jnp.float32).at[:, trainer.GAUSSIAN + 1].set(1.0)
    first = trainer.to_intent(obs, action)
    # The bot walks on, and its remembered "target" place (its own) walks with it: the line must not.
    # (The line is snapped to a few directions, so a small step leaves it as it is.)
    moved = obs._replace(position=obs.position + 0.01, target_seen=obs.target_seen + 0.01)
    second = trainer.to_intent(moved, action)
    assert np.array_equal(np.asarray(first.primitive_point), np.asarray(second.primitive_point))
    assert (np.asarray(first.primitive) == PEEK).all()
    # The scripted controller peeks along the same line.
    scripted = scripted_positional(obs, jax.random.key(0))
    peeking = np.asarray(scripted.primitive) == PEEK
    assert peeking.any()
    assert np.allclose(
        np.asarray(first.primitive_point)[peeking], np.asarray(scripted.primitive_point)[peeking], atol=1e-3
    )


def _ledge_mesh(near: float = 70.0, far: float = 70.0) -> CollisionMesh:
    """A walkway along x, 140 wide at z 0, with the floor 200 below on both sides."""

    def quad(
        y0: float, y1: float, z: float, base: int
    ) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
        v = [(-300.0, y0, z), (900.0, y0, z), (900.0, y1, z), (-300.0, y1, z)]
        return v, [(base, base + 1, base + 2), (base, base + 2, base + 3)]

    parts = [quad(-near, far, 0.0, 0), quad(far, 500.0, -200.0, 4), quad(-500.0, -near, -200.0, 8)]
    return CollisionMesh([v for p in parts for v in p[0]], [f for p in parts for f in p[1]])


def test_one_region_on_two_meshes_gets_its_own_tables_through_map_tables() -> None:
    wide = positionalexam.positional_config(_training(mesh=_ledge_mesh(), batch=32, holdout=True))
    narrow = positionalexam.positional_config(_training(mesh=_ledge_mesh(near=80.0, far=20.0), batch=32, holdout=True))
    first, second = map_tables(wide), map_tables(narrow)
    assert not np.array_equal(np.asarray(first.routes), np.asarray(second.routes))
    assert np.array_equal(np.asarray(first.routes), np.asarray(map_tables(wide).routes))


def test_the_tables_cache_key_names_the_mesh_of_each_region() -> None:
    # Two meshes can give identical region tables (same areas, sight and floors, different walls): the key still
    # tells them apart, so they never share hull heights or routes.
    config = positionalexam.positional_config(_training(mesh=_ledge_mesh(), batch=32, holdout=True))
    other = positionalexam.positional_config(_training(mesh=_ledge_mesh(near=80.0, far=20.0), batch=32, holdout=True))
    maps = tuple(config.maps())
    assert config.region_sources is not None
    assert other.region_sources is not None
    key = _maps_fingerprint(maps, config.region_sources)
    assert key != _maps_fingerprint(maps, other.region_sources)
    assert key == _maps_fingerprint(maps, config.region_sources)


def test_a_start_over_a_ledge_is_not_standable_on_a_mesh_map_and_no_scenario_starts_there() -> None:
    config = positionalexam.positional_config(_training(mesh=_ledge_mesh(), batch=32, holdout=True))
    kinds = jnp.arange(32) % len(positionalexam.KINDS)
    state, _ = positionalexam.reset_kinds(jax.random.key(5), config, kinds)
    assert np.asarray(state.has_hull).all()
    start = state.motors.position[:, :1]
    assert np.asarray(positionalexam.standing(state, start)).all()
    # The same spots 90 units to either side of the walkway's middle hang over the drop (200 down).
    for y in (90.0, -90.0):
        off = start.at[..., 1].set(y)
        assert not np.asarray(positionalexam.standing(state, off)).any()


def test_a_start_beside_a_ledge_is_drawn_again_so_no_start_falls_on_the_first_step() -> None:
    # The walkway ends 20 units from the middle on one side: a peek or a corner to that side hangs over the drop.
    config = positionalexam.positional_config(_training(mesh=_ledge_mesh(near=80.0, far=20.0), batch=32, holdout=True))
    kinds = jnp.arange(32) % len(positionalexam.KINDS)
    state, obs, setups = positionalexam.reset_counted(jax.random.key(2), config, kinds)
    # With the links the mesh really allows, the cover areas on the drop side hang over the drop and their links are
    # gone, so a few episodes find no valid setup in every draw and keep the last walk drawn. Every start stands.
    unmet = int(np.asarray(setups.unmet).sum())
    assert unmet <= 4
    assert int(np.asarray(setups.rejected).sum()) > 0
    standing = np.asarray(positionalexam.standing(state, state.motors.position[:, :1]))[:, 0]
    assert standing.all()
    stepped = level0env.step(state, scripted_positional(obs, jax.random.key(0)))
    before = np.asarray(state.motors.position)[:, 0, 2]
    after = np.asarray(stepped.state.motors.position)[:, 0, 2]
    assert np.abs(after - before).max() <= 18.0


def test_a_scenario_state_keeps_the_area_of_each_route_point_for_the_fall_rule() -> None:
    config = positionalexam.positional_config(_training(batch=32, holdout=True, urgency=True))
    kinds = jnp.arange(32, dtype=jnp.int32) % len(positionalexam.kinds_for(config))
    state, _ = positionalexam.reset_kinds(jax.random.key(5), config, kinds)
    centers = np.asarray(state.centers)[np.asarray(state.map_id)]
    route = np.asarray(state.route)
    count = np.asarray(state.area_count)
    expected = np.array(
        [
            [np.linalg.norm(centers[i, : count[i]] - point, axis=-1).argmin() for point in route[i]]
            for i in range(route.shape[0])
        ]
    )
    assert np.array_equal(np.asarray(state.route_areas), expected)
    # The route is one point, so the learner's place on it is its start whatever area the learner stands in.
    started = state._replace(route_at=jnp.zeros(32, jnp.int32))
    assert not np.asarray(level0env.map_episodes(level0env.fall_place, started)).any()
