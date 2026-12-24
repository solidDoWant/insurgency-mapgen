"""The grenade sub-stage: the throw model, the exam against a stronger and a cover-blind thrower, and the smoke run."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from flax import serialization

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim import curriculum, grenadeenv, grenadeexam, grenadestage
from mapgen.sim.explosive_use import ALL_KINDS
from mapgen.sim.flash import FLASH_RADIUS, FLASH_SECONDS, flash_duration
from mapgen.sim.flashlines import CORNER_SHARE
from mapgen.sim.grenadeenv import CHARGE, OPEN, OVER, THROW_SPEED, Action, Episode, aimed, cooking, cover_blind
from mapgen.sim.level0env import Level0Config
from mapgen.sim.regions import Region, RegionSource
from mapgen.sim.thrown import kinds
from mapgen.sim.trainer import TrainConfig, read_config
from tests.sim.test_regions import _line

# The scripted flash or incendiary over cover goes off high in the air and never succeeds, so only its distance gates.
THROW_RULES = {f"{n}_{k}" for n in ("success", "error") for k in curriculum.THROW_KINDS} - {
    "success_flash_over",
    "success_incendiary_over",
}
FRAG, SMOKE, FLASH, INCENDIARY = (grenadeenv.GRENADES.index(k) for k in ("frag", "smoke", "flash", "incendiary"))


def _box(low: tuple[float, float, float], high: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    # Every face is wound to look outward, as on a real map: the mesh finds what is inside a solid by that.
    x = np.array([[low[0], high[0]][i & 1] for i in range(8)])
    y = np.array([[low[1], high[1]][(i >> 1) & 1] for i in range(8)])
    z = np.array([[low[2], high[2]][(i >> 2) & 1] for i in range(8)])
    faces = [
        (0, 3, 1), (0, 2, 3), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
        (2, 7, 3), (2, 6, 7), (0, 6, 2), (0, 4, 6), (1, 3, 7), (1, 7, 5),
    ]  # fmt: skip
    return np.stack([x, y, z], axis=1), np.array(faces)


def _mesh(*boxes: tuple[np.ndarray, np.ndarray]) -> CollisionMesh:
    vertices = np.concatenate([v for v, _ in boxes])
    offsets = np.cumsum([0] + [len(v) for v, _ in boxes[:-1]])
    faces = np.concatenate([f + o for (_, f), o in zip(boxes, offsets, strict=True)])
    return CollisionMesh(vertices, faces)


FLOOR = _box((-5000.0, -5000.0, -20.0), (5000.0, 5000.0, 0.0))
WALL = _box((580.0, -400.0, 0.0), (620.0, 400.0, 260.0))
# Three areas in a row: the first two have the floor between them, the third lies behind the wall.
CENTERS = np.array([[0.0, 0.0, 0.0], [400.0, 0.0, 0.0], [1000.0, 0.0, 0.0]], np.float32)


# A room far from these areas, for the charges, which fly less than 300 units. A wall stands between its first two
# areas, and a charge clears it under the ceiling. The third area is open to the first. The high
# arcs of the grenades meet the ceiling, so no grenade is asked to go over this wall.
ROOM = (
    _box((-3405.0, -60.0, 0.0), (-3395.0, 60.0, 100.0)),
    _box((-3800.0, -500.0, 200.0), (-3000.0, 500.0, 220.0)),
)
ROOM_CENTERS = np.array([[-3500.0, 0.0, 0.0], [-3300.0, 0.0, 0.0], [-3500.0, -200.0, 0.0]], np.float32)


def _config(*boxes: tuple[np.ndarray, np.ndarray], batch: int = 8) -> Level0Config:
    centers = np.concatenate([CENTERS, ROOM_CENTERS])
    neighbours = ((1,), (0, 2), (1,), (5,), (5,), (3, 4))
    region = Region("m_coop", 0, tuple(range(6)), centers, neighbours, np.ones((6, 6), np.bool_))
    sources = {"m_coop": RegionSource(_line("m_coop"), _mesh(*boxes, *ROOM))}
    return Level0Config(batch=batch, fixed_maps=(region,), region_sources=sources)


def _episode(config: Level0Config, geometry: int, here: int, there: int, grenade: int = FRAG) -> Episode:
    del config
    origin = CENTERS[here].astype(np.float64) + np.array([0.0, 0.0, 64.0])
    target = CENTERS[there].astype(np.float64) + np.array([0.0, 0.0, 8.0])
    flat = target[:2] - origin[:2]
    return Episode(
        grenade=np.array([grenade]),
        geometry=np.array([geometry]),
        map_id=np.array([0]),
        origin=origin[None],
        target=target[None],
        bearing=np.array([np.arctan2(flat[1], flat[0])]),
        distance=np.array([np.linalg.norm(flat)]),
        rise=np.array([target[2] - origin[2]]),
    )


def _action(pitch: float, cook: float = 0.0, yaw: float = 0.0, underhand: bool = False) -> Action:
    return Action(np.array([yaw]), np.array([pitch]), np.array([underhand]), np.array([cook]))


def test_a_cook_moves_the_blast_to_the_landing() -> None:
    config = _config(FLOOR)
    ep = _episode(config, OPEN, 0, 1)
    uncooked = grenadeenv.throw(ep, aimed(ep, 0), config)
    cooked = grenadeenv.throw(ep, cooking(aimed)(ep, 0), config)
    assert float(uncooked.dwell[0]) > 2.0
    assert float(cooked.dwell[0]) < 0.3
    assert float(cooked.error[0]) <= grenadeenv.SUCCESS_RADIUS


def test_a_cook_shorter_than_the_release_time_changes_nothing() -> None:
    config = _config(FLOOR)
    ep = _episode(config, OPEN, 0, 1)
    pitch = float(aimed(ep, 0).pitch[0])
    first = grenadeenv.throw(ep, _action(pitch, cook=0.0), config)
    second = grenadeenv.throw(ep, _action(pitch, cook=grenadeenv.RELEASE[0] - grenadeenv.DELAYS[0][0]), config)
    assert float(first.error[0]) == float(second.error[0])
    assert float(first.dwell[0]) == float(second.dwell[0])


def test_a_flat_throw_into_a_wall_falls_short_and_a_high_arc_clears_it() -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OVER, 0, 2)
    low = grenadeenv.throw(ep, cooking(cover_blind)(ep, 0), config)
    high = grenadeenv.throw(ep, cooking(aimed)(ep, 0), config)
    assert not bool(low.success[0])
    assert float(low.error[0]) > 300.0
    assert bool(high.success[0])


def test_the_fuse_of_a_smoke_grenade_is_shorter_than_a_frags() -> None:
    config = _config(FLOOR)
    frag = grenadeenv.throw(_episode(config, OPEN, 0, 1, FRAG), aimed(_episode(config, OPEN, 0, 1), 0), config)
    smoke = grenadeenv.throw(_episode(config, OPEN, 0, 1, SMOKE), aimed(_episode(config, OPEN, 0, 1), 0), config)
    assert abs((float(frag.dwell[0]) - float(smoke.dwell[0])) - (grenadeenv.FUSES[0] - grenadeenv.FUSES[1])) < 0.05


def test_a_throw_beyond_the_range_of_the_arm_misses() -> None:
    config = _config(FLOOR)
    ep = _episode(config, OPEN, 0, 1)._replace(
        target=np.array([[3000.0, 0.0, 8.0]]), distance=np.array([3000.0]), rise=np.array([-56.0])
    )
    out = grenadeenv.throw(ep, aimed(ep, 0), config)
    assert not bool(out.success[0])


def test_a_reset_gives_each_geometry_the_pairs_the_mesh_decides() -> None:
    config = _config(FLOOR, WALL)
    ep = grenadeenv.reset(1, config, np.array([OPEN] * 4 + [OVER] * 4), np.arange(8) % CHARGE)
    across = (ep.origin[:, 0] - 600.0) * (ep.target[:, 0] - 600.0) < 0
    assert not across[:4].any()
    assert across[4:].all()


def _exam(
    policy: grenadeenv.Policy, benchmark: grenadeenv.Policy, warm: grenadeenv.Policy, batch: int = 8
) -> dict[str, Any]:
    return grenadeexam.run(policy, benchmark=benchmark, warm_start=warm, training=_config(FLOOR, WALL), batch=batch)


def _stronger(ep: Episode, seed: int) -> Action:
    """The aimed throw, held so that it goes off as it lands. An incendiary over cover takes a lower arc: on the high
    one it bursts so far above the target that it earns nothing, as a bad throw does."""
    action = cooking(aimed)(ep, seed)
    low = (np.asarray(ep.grenade) == INCENDIARY) & (np.asarray(ep.geometry) == OVER)
    far = np.asarray(ep.distance) > 800.0
    return Action(
        action.yaw,
        np.where(low, np.where(far, 0.61, 0.73), action.pitch),
        np.where(low, ~far, action.underhand),
        np.where(low, 0.0, action.cook),
    )


def test_the_exam_passes_a_stronger_thrower() -> None:
    # A molotov and a charge are not held, so a thrower that holds no grenade throws these two as well.
    # Half of the open throws of this map go to the thrower's own feet, where a wrong direction costs nothing.
    result = _exam(_stronger, aimed, _off_by(1.5), batch=32)
    judged = {(rule, kind): ok for rule in ("near_benchmark", "beats_warm_start") for kind, ok in result[rule].items()}
    failed = [each for each, ok in judged.items() if not ok]
    assert failed == []
    assert result["passed"]


def test_the_exam_fails_the_scripted_thrower_against_itself() -> None:
    result = _exam(aimed, aimed, aimed)
    assert all(result["near_benchmark"].values())
    assert not any(result["beats_warm_start"].values())
    assert not result["passed"]


def test_the_exam_fails_a_thrower_that_ignores_cover() -> None:
    result = _exam(cover_blind, aimed, cover_blind)
    assert not result["near_benchmark"]["frag_over"]
    assert not result["near_benchmark"]["smoke_over"]
    assert not result["passed"]


def test_the_exam_is_the_same_bytes_twice(tmp_path: Path) -> None:
    def run(name: str) -> bytes:
        report = _exam(cooking(aimed), aimed, cover_blind)
        return grenadeexam.write(report, tmp_path / name).read_bytes()

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert run("a") == run("b")


def test_the_exam_rules_match_the_declared_pass_rule() -> None:
    names = {m.key for m in curriculum.LEVEL0_GRENADES.metrics}
    declared = {f"{n}_{g}" for n in ("success", "error", "dwell") for g in curriculum.THROW_KINDS}
    # A molotov breaks at once and a charge has no fuse: their seconds on the ground are always 0.
    never = {f"dwell_{kind}_{way}" for kind in curriculum.NEVER_WAIT for way in curriculum.THROW_GEOMETRIES}
    assert names & declared == declared - never
    assert {r.metric for r in curriculum.LEVEL0_GRENADES.rules} >= {f"error_{g}" for g in curriculum.THROW_KINDS}
    assert curriculum.LEVEL0_GRENADES.starts_from == curriculum.LEVEL0_POSITIONAL.name
    assert set(curriculum.THROW_KINDS) == {f"{g}_{c}" for g in grenadeenv.ENTITIES for c in ("open", "over")}


def test_the_stage_throws_every_kind_that_a_kit_holds_and_a_hand_throws() -> None:
    thrown = {ALL_KINDS[kind] for kind in grenadestage.ORDER_KINDS}
    assert thrown == set(kinds().values()) - {"launcher"}
    assert tuple(grenadeenv.ENTITIES) == curriculum.THROW_GRENADES


# Where the reference's throw may end. The charge slides farthest: about 80 units past the point it is aimed at.
LANDS_WITHIN = grenadeenv.CHARGE_RADIUS


def _open_throw(kind: int) -> Episode:
    """An open throw of `kind` over 400 units, or over 200 for a charge."""
    ep = _episode(_config(FLOOR), OPEN, 0, 1, kind)
    if kind != CHARGE:
        return ep
    return ep._replace(target=np.array([[200.0, 0.0, 8.0]]), distance=np.array([200.0]))


def _missing(actions: list[Action]) -> set[str]:
    """The kinds that end farther than `LANDS_WITHIN` from the target of `_open_throw` with these throws."""
    config = _config(FLOOR)
    outcomes = [grenadeenv.throw(_open_throw(kind), action, config) for kind, action in enumerate(actions)]
    return {grenadeenv.GRENADES[kind] for kind, out in enumerate(outcomes) if float(out.error[0]) > LANDS_WITHIN}


def test_every_kind_ends_where_the_reference_aims_and_none_but_the_frag_with_the_frags_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kinds = range(len(grenadeenv.GRENADES))
    actions = [grenadestage.reference_thrower(_open_throw(kind), 0) for kind in kinds]
    assert _missing(actions) == set()
    # The planted fault: the reference aims by the true values of each kind, and every kind flies with the frag's.
    for name in ("GRAVITIES", "ALL_FUSES", "FUSE_STARTS", "RELEASES", "DELAYS", "IMPACT", "SHAPES"):
        values = getattr(grenadeenv, name)
        monkeypatch.setattr(grenadeenv, name, (values[FRAG],) * len(values))
    monkeypatch.setattr(grenadeenv, "throw_speeds", lambda grenade, _: np.full(np.shape(grenade), THROW_SPEED))
    monkeypatch.setattr(grenadeenv, "CHARGE", -1)
    assert _missing(actions) == set(grenadeenv.GRENADES) - {"frag"}


def test_the_network_tells_the_kinds_apart() -> None:
    config = _config(FLOOR)
    throws = [_episode(config, OPEN, 0, 1, kind) for kind in range(len(grenadeenv.GRENADES))]
    for orders in (False, True):
        inputs = np.concatenate([grenadestage.features(ep, orders) for ep in throws])
        own = inputs[:, 3 : 3 + len(throws)]
        np.testing.assert_array_equal(own, np.eye(len(throws)))
    order = inputs[:, grenadestage.THROW_FEATURES :]
    assert len(np.unique(order, axis=0)) == len(throws)


def test_a_charge_is_thrown_one_way_and_its_targets_are_in_its_reach() -> None:
    config = _config(FLOOR, WALL)
    kinds = np.full(16, CHARGE)
    ep = grenadeenv.reset(2, config, np.arange(16) % 2, kinds)
    assert float(np.max(ep.distance)) <= grenadeenv.CHARGE_REACH
    over = np.asarray(ep.geometry) == OVER
    assert ((np.abs(ep.origin[over, 0] + 3400.0) == 100.0) & (ep.distance[over] == 200.0)).all()
    action = grenadestage.reference_thrower(ep, 0)
    other = grenadeenv.throw(ep, action._replace(underhand=np.ones(16, np.bool_)), config)
    np.testing.assert_array_equal(other.error, grenadeenv.throw(ep, action, config).error)


def _environment(hidden: int = 8) -> grenadestage.GrenadeEnvironment:
    config = TrainConfig(hidden=hidden, rollout_episodes=8, exam_episodes=8, ppo_iterations=2)
    env = grenadestage.GrenadeEnvironment(config)
    env.train_config = replace(_config(FLOOR, WALL), batch=8)
    return env


def test_the_smoke_run_gives_the_same_checkpoint_and_exam_for_a_seed() -> None:
    def run() -> tuple[bytes, dict[str, Any]]:
        env = _environment()
        state = env.start(None)
        for step in range(2):
            state = env.step(state, step)
        return env.save(state), env.exam(state)

    first, second = run(), run()
    assert first == second
    exam = first[1]
    assert {f"success_{k}" for k in curriculum.THROW_KINDS} <= set(exam["holdout"]["policy"])
    assert "spread" in exam["training"]


def test_a_step_with_the_real_settings_trains_the_throws_of_every_kind() -> None:
    settings = read_config(Path("trainer/config.yaml")).model_copy(update={"rollout_episodes": 24, "exam_episodes": 4})
    env = grenadestage.GrenadeEnvironment(settings)
    env.train_config = replace(_config(FLOOR, WALL), batch=24)
    ep = env._episodes(env.base, env.train_config)
    asked = set(zip(np.asarray(ep.grenade).tolist(), np.asarray(ep.geometry).tolist(), strict=True))
    assert asked == {(kind, way) for kind in range(len(grenadeenv.GRENADES)) for way in (OPEN, OVER)}
    before = env.start(None)
    after = env.step(before, 0)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(after.params))
    kernel = np.asarray(after.params["throw"]["Dense_0"]["kernel"] - before.params["throw"]["Dense_0"]["kernel"])
    # The last inputs are the throw: its three numbers, the kind and the geometry. Each kind moves its own weights.
    kinds = kernel[-grenadestage.THROW_FEATURES :][3 : 3 + len(grenadeenv.GRENADES)]
    assert (np.abs(kinds).max(axis=1) > 0.0).all()


def _pool_environment(batches: int, steps: int) -> grenadestage.GrenadeEnvironment:
    config = TrainConfig(hidden=8, rollout_episodes=48, grenade_pool_batches=batches, grenade_pool_steps=steps)
    env = grenadestage.GrenadeEnvironment(config)
    env.train_config = replace(_config(FLOOR, WALL), batch=48)
    return env


def _rows(ep: Episode) -> list[tuple[Any, ...]]:
    """The throws of `ep`, each as its kind, geometry, hand and target."""
    fields = (ep.grenade[:, None], ep.geometry[:, None], ep.origin, ep.target)
    return [tuple(row) for row in np.concatenate(fields, axis=1).tolist()]


def test_each_step_picks_from_the_pool_with_the_shares_of_one_draw() -> None:
    env = _pool_environment(3, 4)
    for step in (0, 3, 4, 9):
        ep = env._pooled(step)
        drawn = [env._episodes(env.base + step // 4 + i, env.train_config) for i in range(3)]
        for name in ("grenade", "geometry"):
            np.testing.assert_array_equal(getattr(ep, name), getattr(drawn[0], name))
        pool = Counter(row for batch in drawn for row in _rows(batch))
        assert not Counter(_rows(ep)) - pool  # no throw comes more often than the pool holds it


def test_the_pool_follows_from_the_seed_and_the_step_alone() -> None:
    whole = _pool_environment(3, 4)
    steps = [_bytes(whole._pooled(step)) for step in range(10)]
    assert len({b"".join(step) for step in steps}) == len(steps)
    grenadeenv.clear_memory()
    resumed = _pool_environment(3, 4)
    assert [_bytes(resumed._pooled(step)) for step in range(7, 10)] == steps[7:]


def test_a_new_batch_is_drawn_every_so_many_steps_and_the_memory_has_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    grenadeenv.clear_memory()
    monkeypatch.setattr(grenadeenv, "KEPT_BATCHES", 4)
    env, before = _pool_environment(3, 4), grenadeenv.builds
    built = []
    for step in range(17):
        env._pooled(step)
        built.append(grenadeenv.builds - before)
        assert len(grenadeenv._MEMO) <= 4
    assert built == [3 + step // 4 for step in range(17)]


def test_a_pool_of_one_batch_for_one_step_trains_on_every_batch_as_it_is_drawn() -> None:
    env = _pool_environment(1, 1)
    for step in (0, 5):
        assert sorted(_rows(env._pooled(step))) == sorted(_rows(env._episodes(env.base + step, env.train_config)))


def test_a_level0_checkpoint_keeps_every_weight_it_has_and_training_never_changes_them() -> None:
    env = _environment()
    level0 = env.trainer._initial().params
    checkpoint = bytes(serialization.to_bytes({"params": level0}))
    state = env.start(checkpoint)
    for step in range(2):
        state = env.step(state, step)
    assert jax.tree.all(jax.tree.map(lambda a, b: bool(np.array_equal(a, b)), state.params["level0"], level0))
    assert set(state.params) == {"level0", "throw"}


def _throws(folder: Path | None, *boxes: tuple[np.ndarray, np.ndarray]) -> tuple[Episode, int]:
    """Build the throws as a new process would: nothing in memory, the folder kept."""
    grenadeenv.clear_memory()
    before = grenadeenv.builds
    config = replace(_config(*boxes), region_cache=folder)
    episode = grenadeenv.reset(3, config, np.array([OPEN] * 4 + [OVER] * 4))
    return episode, grenadeenv.builds - before


def _bytes(episode: Episode) -> list[bytes]:
    return [np.asarray(field).tobytes() for field in episode]


def test_a_second_run_folder_with_the_same_shared_cache_loads_the_throws(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    first, built = _throws(shared, FLOOR, WALL)
    assert built == 1
    second, built_again = _throws(shared, FLOOR, WALL)
    assert built_again == 0
    assert _bytes(second) == _bytes(first)
    assert len(list(shared.glob("throws-*.npz"))) == 1


def test_throws_are_built_again_when_the_collision_mesh_changes(tmp_path: Path) -> None:
    _throws(tmp_path, FLOOR, WALL)
    _, built = _throws(tmp_path, FLOOR, _box((580.0, -400.0, 0.0), (620.0, 400.0, 250.0)))
    assert built == 1
    assert len(list(tmp_path.glob("throws-*.npz"))) == 2


def test_damaged_saved_throws_are_built_again(tmp_path: Path) -> None:
    first, _ = _throws(tmp_path, FLOOR, WALL)
    (saved,) = tmp_path.glob("throws-*.npz")
    saved.write_bytes(b"not an archive")
    second, built = _throws(tmp_path, FLOOR, WALL)
    assert built == 1
    assert _bytes(second) == _bytes(first)


def test_a_frag_behind_a_wall_does_not_reach_a_target_inside_its_radius() -> None:
    ep = _episode(_config(FLOOR), OPEN, 0, 1)
    ran = np.zeros(1)
    # 150 units past the target's place, then with a wall 260 units high between the two.
    blast = ep.target + np.array([[150.0, 0.0, -8.0]])
    open_ground = grenadeenv.blast_share(ep, blast, ran, {0: _mesh(FLOOR)})
    assert float(open_ground[0]) == np.float64(1.0 - np.hypot(150.0, 66.0) / 750.0)
    far_wall = _box((440.0, -400.0, 0.0), (460.0, 400.0, 260.0))
    assert float(grenadeenv.blast_share(ep, blast, ran, {0: _mesh(FLOOR, far_wall)})[0]) == 0.0
    # A wall beside the blast stops it too: only an eye within the frag's penetration radius of 40 is hurt behind one.
    near_wall = _box((500.0, -400.0, 0.0), (520.0, 400.0, 260.0))
    assert float(grenadeenv.blast_share(ep, blast, ran, {0: _mesh(FLOOR, near_wall)})[0]) == 0.0
    # Glass stops it, and a fence does not.
    solid = _mesh(FLOOR, far_wall)
    marked = np.arange(len(solid.faces)) >= 12
    glass = CollisionMesh(solid.vertices, solid.faces, glass_faces=marked)
    fence = CollisionMesh(solid.vertices, solid.faces, grate_faces=marked)
    assert float(grenadeenv.blast_share(ep, blast, ran, {0: glass})[0]) == 0.0
    assert float(grenadeenv.blast_share(ep, blast, ran, {0: fence})[0]) == float(open_ground[0])
    low_wall = _box((440.0, -400.0, 0.0), (460.0, 400.0, 30.0))
    assert float(grenadeenv.blast_share(ep, blast, ran, {0: _mesh(FLOOR, low_wall)})[0]) == float(open_ground[0])


def test_a_flash_blinds_less_far_away_and_not_at_all_behind_a_wall() -> None:
    ep = _episode(_config(FLOOR), OPEN, 0, 1, FLASH)
    blast = ep.target + np.array([[150.0, 0.0, -8.0]])
    wall = _box((440.0, -400.0, 0.0), (460.0, 400.0, 260.0))

    def seconds(ran: float, *boxes: tuple[np.ndarray, np.ndarray]) -> float:
        share = grenadeenv.flash_share(ep, blast, np.full(1, ran), {0: _mesh(FLOOR, *boxes)})
        return FLASH_SECONDS * float(share[0])

    # The eye is 66 units above the flash, which lies on the floor.
    for ran in (0.0, 300.0):
        assert seconds(ran) == pytest.approx(flash_duration(float(np.hypot(150.0 + ran, 66.0)), 0.0, True))
    assert seconds(FLASH_RADIUS) == 0.0
    assert seconds(0.0, wall) == 0.0


def test_a_flash_reaches_over_a_low_wall_in_part_and_through_glass_and_a_fence_in_full() -> None:
    ep = _episode(_config(FLOOR), OPEN, 0, 1, FLASH)
    blast, ran = ep.target + np.array([[150.0, 0.0, -8.0]]), np.zeros(1)
    clear = float(grenadeenv.flash_share(ep, blast, ran, {0: _mesh(FLOOR)})[0])
    # Only the point 50 units above the flash sees the eye over this wall.
    low = _mesh(FLOOR, _box((440.0, -400.0, 0.0), (460.0, 400.0, 55.0)))
    assert float(grenadeenv.flash_share(ep, blast, ran, {0: low})[0]) == pytest.approx(CORNER_SHARE * clear)
    solid = _mesh(FLOOR, _box((440.0, -400.0, 0.0), (460.0, 400.0, 260.0)))
    marked = np.arange(len(solid.faces)) >= 12
    glass = CollisionMesh(solid.vertices, solid.faces, glass_faces=marked)
    fence = CollisionMesh(solid.vertices, solid.faces, grate_faces=marked)
    for mesh in (glass, fence):
        assert float(grenadeenv.flash_share(ep, blast, ran, {0: mesh})[0]) == clear


def test_a_flash_that_reaches_the_target_only_round_an_edge_scores_and_is_no_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    low = _box((440.0, -400.0, 0.0), (460.0, 400.0, 55.0))
    outcomes = []
    for config in (_config(FLOOR), _config(FLOOR, low)):
        ep = _episode(config, OPEN, 0, 1, FLASH)
        blast, still = ep.target + np.array([[150.0, 0.0, -8.0]]), np.ones(1)
        flight = grenadeenv.Flight(blast, blast, np.ones(1, bool), still, still, 1)
        monkeypatch.setattr(grenadeenv, "fly", lambda *_, flight=flight, **_kw: flight)
        outcomes.append(grenadeenv.throw(ep, grenadestage.reference_thrower(ep, 0), config))
    assert [bool(out.success[0]) for out in outcomes] == [True, False]
    assert float(outcomes[1].reward[0]) == pytest.approx(CORNER_SHARE * float(outcomes[0].reward[0]))


def test_a_flash_thrown_over_cover_goes_off_in_the_air_and_still_blinds() -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OVER, 0, 2, FLASH)
    out = grenadeenv.throw(ep, grenadestage.reference_thrower(ep, 0), config)
    assert float(out.dwell[0]) == 0.0
    assert not bool(out.success[0])
    assert float(out.reward[0]) > 0.5
    rules = {r.metric for r in curriculum.LEVEL0_GRENADES.rules}
    assert "error_flash_over" in rules
    assert "success_flash_over" not in rules
    assert {"success_flash_over", "success_incendiary_over"} <= {m.key for m in curriculum.LEVEL0_GRENADES.metrics}


@pytest.mark.parametrize(("here", "pitch", "underhand"), [(0, 0.61, False), (1, 0.73, True)])
def test_a_flash_on_a_lower_arc_over_cover_goes_off_near_the_target_and_succeeds(
    here: int, pitch: float, underhand: bool
) -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OVER, here, 2, FLASH)
    high = grenadeenv.throw(ep, grenadestage.reference_thrower(ep, 0), config)
    lower = grenadeenv.throw(ep, _action(pitch, underhand=underhand), config)
    assert bool(lower.success[0])
    assert float(lower.reward[0]) > float(high.reward[0]) + 0.1


def test_a_flash_throw_succeeds_when_it_blinds_the_target() -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OPEN, 0, 1, FLASH)
    aimed_well = grenadeenv.throw(ep, cooking(aimed)(ep, 0), config)
    assert bool(aimed_well.success[0])
    assert float(aimed_well.reward[0]) > 0.9
    away = grenadeenv.throw(ep, _action(0.7, yaw=float(np.pi)), config)
    assert float(away.reward[0]) < float(aimed_well.reward[0])
    behind = grenadeenv.throw(_episode(config, OVER, 0, 2, FLASH), _action(0.0), config)
    assert not bool(behind.success[0])  # it lands before the wall


def test_a_smoke_scores_by_where_it_is_and_not_by_cover() -> None:
    config = _config(FLOOR, WALL)
    ep = _episode(config, OPEN, 0, 1, SMOKE)
    out = grenadeenv.throw(ep, aimed(ep, 0), config)
    assert float(out.reward[0]) == float(1.0 - out.error[0] / grenadeenv.SCORE_RADIUS)


EPISODES = 64


def _stage_exam(learner: grenadeenv.Policy, episodes: int = EPISODES) -> dict[str, Any]:
    """The stage's own exam with `learner` in the network's place, against the stage's reference."""
    env = _environment()
    env.config = env.config.model_copy(update={"exam_episodes": episodes})
    own = env._table
    reference = grenadestage.reference_thrower

    def table(policy: grenadeenv.Policy, holdout: bool, seed: int) -> Any:
        return own(policy if policy is reference else learner, holdout, seed)

    env._table = table  # type: ignore[method-assign]
    return env.exam(env.start(None))


def _failed(exam: dict[str, Any]) -> set[str]:
    results = curriculum.LEVEL0_GRENADES.rule_results(exam, None)
    return {r["metric"] for r in results if r["gate"] and not r.get("ok")}


def _off_by(yaw: float) -> grenadeenv.Policy:
    def thrower(ep: Episode, seed: int) -> Action:
        action = grenadestage.reference_thrower(ep, seed)
        return action._replace(yaw=action.yaw + yaw)

    return thrower


def test_the_stage_passes_the_reference_and_fails_a_thrower_that_misses() -> None:
    assert _failed(_stage_exam(grenadestage.reference_thrower)) == set()
    failed = _failed(_stage_exam(_off_by(1.5)))
    assert failed >= THROW_RULES


def test_a_kind_thrown_wrong_fails_only_the_rules_of_that_kind() -> None:
    def no_smoke(ep: Episode, seed: int) -> Action:
        action = grenadestage.reference_thrower(ep, seed)
        return action._replace(yaw=action.yaw + np.where(np.asarray(ep.grenade) == SMOKE, 1.5, 0.0))

    failed = _failed(_stage_exam(no_smoke)) - {"return"}
    assert failed == {f"{n}_{k}" for n in ("success", "error") for k in ("smoke_open", "smoke_over")}


def test_a_stage_with_too_few_throws_of_a_kind_does_not_pass() -> None:
    exam = _stage_exam(grenadestage.reference_thrower, curriculum.MIN_RATE_EPISODES - 1)
    assert curriculum.LEVEL0_GRENADES.unmeasured_required(exam, None)


def test_the_seconds_on_the_ground_gate_nothing() -> None:
    gating = {r.metric for r in curriculum.LEVEL0_GRENADES.rules if r.gate}
    assert gating == THROW_RULES | {"return"}


def test_the_exam_gives_the_error_of_the_difference_on_the_same_throws() -> None:
    learner, exam = _off_by(0.1), _stage_exam(_off_by(0.1))
    config = replace(_environment().train_config, batch=EPISODES, holdout=True)
    seed = TrainConfig().exam_seed
    for kind in curriculum.THROW_KINDS:
        ours = grenadeexam.kind_table(learner, config, seed, kind)[0]
        theirs = grenadeexam.kind_table(grenadestage.reference_thrower, config, seed, kind)[0]
        for name in ("success", "error"):
            gap = ours[name] - theirs[name]
            wanted = gap.std(ddof=1) / np.sqrt(EPISODES)
            np.testing.assert_allclose(exam["holdout"]["se"][f"{name}_{kind}"], wanted, rtol=1e-9)
