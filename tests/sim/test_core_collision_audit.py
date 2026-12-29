"""Unit tests for the 3D collision auditor, mid-air freeze detector, and replay clip checker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.core.collision_audit import (
    CollisionAuditor,
    audit_replay_file,
    run_movement_stress_rollout,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.state import STANCE_CROUCH, STANCE_PRONE, STANCE_STAND, TEAM_INSURGENT, TEAM_SECURITY
from mapgen.sim.map import SimArea, SimDoor, SimEdge, SimMap, SimObjective, SimStage, SimZone
from mapgen.sim.regions import write_mesh


def _box_triangles(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return outward-facing ``(vertices, faces)`` for an axis-aligned box ``[lo, hi]``."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z
            [4, 5, 6],
            [4, 6, 7],  # +Z
            [0, 1, 5],
            [0, 5, 4],  # -Y
            [2, 3, 7],
            [2, 7, 6],  # +Y
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
        ],
        dtype=np.int64,
    )
    return verts, faces


def _merge_boxes(boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]]) -> CollisionMesh:
    """Combine axis-aligned solid boxes into a single ``CollisionMesh``."""
    v_parts: list[np.ndarray] = []
    f_parts: list[np.ndarray] = []
    offset = 0
    for lo, hi in boxes:
        v, f = _box_triangles(lo, hi)
        v_parts.append(v)
        f_parts.append(f + offset)
        offset += len(v)
    verts = np.concatenate(v_parts, axis=0)
    faces = np.concatenate(f_parts, axis=0)
    return CollisionMesh(verts, faces)


def _room_mesh(ceiling_z: float = 128.0) -> CollisionMesh:
    """Build a 400x400 room with floor at z=0, walls at x/y=+/-200, and ceiling at ``ceiling_z``."""
    return _merge_boxes(
        [
            ((-220.0, -220.0, -16.0), (220.0, 220.0, 0.0)),  # floor
            ((-220.0, -220.0, ceiling_z), (220.0, 220.0, ceiling_z + 16.0)),  # ceiling
            ((200.0, -220.0, 0.0), (220.0, 220.0, ceiling_z)),  # +X wall
            ((-220.0, -220.0, 0.0), (-200.0, 220.0, ceiling_z)),  # -X wall
            ((-220.0, 200.0, 0.0), (220.0, 220.0, ceiling_z)),  # +Y wall
            ((-220.0, -220.0, 0.0), (220.0, -200.0, ceiling_z)),  # -Y wall
        ]
    )


def _make_simple_sim_map(
    *,
    doors: tuple[SimDoor, ...] = (),
    edges: tuple[SimEdge, ...] | None = None,
) -> SimMap:
    """Construct a minimal two-area ``SimMap`` centered inside ``_room_mesh``."""
    a0 = SimArea(
        id=1,
        center=(-80.0, 0.0, 0.0),
        attributes=0,
        corners=((-120.0, -40.0, 0.0), (-40.0, -40.0, 0.0), (-40.0, 40.0, 0.0), (-120.0, 40.0, 0.0)),
        place="west",
    )
    a1 = SimArea(
        id=2,
        center=(80.0, 0.0, 0.0),
        attributes=0,
        corners=((40.0, -40.0, 0.0), (120.0, -40.0, 0.0), (120.0, 40.0, 0.0), (40.0, 40.0, 0.0)),
        place="east",
    )
    map_edges = (
        (
            SimEdge(source=1, target=2, distance=160.0, seconds=1.0, kind="walk"),
            SimEdge(source=2, target=1, distance=160.0, seconds=1.0, kind="walk"),
        )
        if edges is None
        else edges
    )
    stage = SimStage(
        index=0,
        objective=SimObjective(kind="capture_zone", position=(80.0, 0.0, 0.0), nav_areas=(2,)),
        attacker_spawn=SimZone(name="spawn_a", team=TEAM_SECURITY, spawn_points=((-80.0, 0.0, 0.0),), nav_areas=(1,)),
        defender_spawn=SimZone(name="spawn_d", team=TEAM_INSURGENT, spawn_points=((80.0, 0.0, 0.0),), nav_areas=(2,)),
    )
    return SimMap(
        map_name="test_room",
        nav_sha256="0" * 64,
        attacking_team=TEAM_SECURITY,
        areas=(a0, a1),
        edges=map_edges,
        stages=(stage,),
        visibility=np.ones((2, 1), dtype=np.uint8),
        doors=doors,
    )


def test_clean_bot_standing_on_floor_passes_with_zero_clips() -> None:
    """A bot standing on a floor or grazing a wall surface passes with zero clips."""
    auditor = CollisionAuditor.from_collision_mesh(_room_mesh())
    positions = np.array(
        [
            [0.0, 0.0, 0.0],  # center, stand
            [0.0, 0.0, 0.0],  # center, crouch
            [0.0, 0.0, 0.0],  # center, prone
            [184.0, 0.0, 0.0],  # hull outer face touching +X wall at x=200 (within inset)
            [-184.0, 184.0, 0.0],  # corner grazing two walls
        ],
        dtype=np.float64,
    )
    stances = np.array([STANCE_STAND, STANCE_CROUCH, STANCE_PRONE, STANCE_STAND, STANCE_STAND], dtype=np.int32)
    res = auditor.audit_positions(
        positions,
        stances,
        on_ground=np.ones(len(positions), dtype=np.bool_),
        vel=np.zeros((len(positions), 3), dtype=np.float32),
    )
    assert not bool(np.any(res.clipped))
    assert not bool(np.any(res.mid_air_frozen))
    np.testing.assert_allclose(auditor.floor_gap_below(positions), 0.0, atol=1e-4)


def test_bot_shifted_into_solid_wall_and_ceiling_flagged_as_clipped() -> None:
    """Shifting a bot into a solid wall or low ceiling flags the exact clipped hulls."""
    auditor = CollisionAuditor.from_collision_mesh(_room_mesh(ceiling_z=60.0))
    positions = np.array(
        [
            [192.0, 0.0, 0.0],  # penetrates +X wall at x=200 by 8u (> 2u inset)
            [0.0, -195.0, 0.0],  # penetrates -Y wall at y=-200 by 11u
            [0.0, 0.0, 0.0],  # standing (75u) hits 60u ceiling
            [0.0, 0.0, 0.0],  # crouching (49u) fits cleanly under 60u ceiling
            [0.0, 0.0, 0.0],  # prone (24u) fits cleanly under 60u ceiling
        ],
        dtype=np.float64,
    )
    stances = np.array([STANCE_CROUCH, STANCE_CROUCH, STANCE_STAND, STANCE_CROUCH, STANCE_PRONE], dtype=np.int32)
    clipped = auditor.check_mesh_clips(positions, stances)
    assert clipped.tolist() == [True, True, True, False, False]


def test_bot_frozen_mid_air_flagged_while_falling_and_grounded_pass() -> None:
    """An airborne zero-velocity bot suspended above the floor is flagged; falling, grounded, and ladder bots pass."""
    auditor = CollisionAuditor.from_collision_mesh(_room_mesh(ceiling_z=256.0))
    positions = np.array(
        [
            [0.0, 0.0, 0.0],  # grounded, zero vel -> clean
            [0.0, 0.0, 100.0],  # airborne, falling -> clean
            [0.0, 0.0, 100.0],  # airborne, zero vel -> frozen mid-air
            [0.0, 0.0, 100.0],  # airborne, zero vel, on ladder -> clean
        ],
        dtype=np.float64,
    )
    stances = np.full(4, STANCE_STAND, dtype=np.int32)
    on_ground = np.array([True, False, False, False], dtype=np.bool_)
    on_ladder = np.array([False, False, False, True], dtype=np.bool_)
    vel = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -250.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    res = auditor.audit_positions(positions, stances, on_ground=on_ground, on_ladder=on_ladder, vel=vel)
    assert not bool(np.any(res.clipped))
    assert res.mid_air_frozen.tolist() == [False, False, True, False]
    assert res.floor_gap[2] > 95.0

    # Trajectory streak filter: a 1-tick jump apex is ignored, while 2+ consecutive ticks are flagged.
    traj_pos = np.zeros((4, 2, 3), dtype=np.float64)
    traj_pos[:, :, 2] = 100.0
    traj_vel = np.zeros((4, 2, 3), dtype=np.float32)
    traj_vel[[0, 2, 3], 0, 2] = -150.0  # bot 0: zero vel only at tick 1 (jump apex)
    # bot 1: zero vel for all 4 ticks -> frozen
    traj_on_ground = np.zeros((4, 2), dtype=np.bool_)
    traj_stances = np.full((4, 2), STANCE_STAND, dtype=np.int32)
    report = auditor.audit_trajectory(
        traj_pos,
        traj_stances,
        on_ground=traj_on_ground,
        vel=traj_vel,
        min_freeze_ticks=2,
    )
    assert report.clip_count == 0
    assert report.mid_air_freeze_count == 1
    assert report.mid_air_freezes[0].bot == 1
    assert report.mid_air_freezes[0].tick == 1


def test_doors_and_breakables_excluded_from_solid_clip_check() -> None:
    """Openable doors and breakables are stripped via ``without_doors(..., breakables=True)``."""
    door_lo, door_hi = (-8.0, -24.0, 0.0), (8.0, 24.0, 96.0)
    crate_lo, crate_hi = (40.0, -20.0, 0.0), (80.0, 20.0, 48.0)
    mesh = _merge_boxes(
        [
            ((-220.0, -220.0, -16.0), (220.0, 220.0, 0.0)),  # floor
            (door_lo, door_hi),
            (crate_lo, crate_hi),
        ]
    )
    sim_map = _make_simple_sim_map(
        doors=(
            SimDoor(
                entity=10,
                kind="door",
                mins=door_lo,
                maxs=door_hi,
                opening_mode="use",
                locked=False,
                closed=True,
                crossings=((1, 2),),
                rotating=True,
            ),
            SimDoor(
                entity=11,
                kind="breakable",
                mins=crate_lo,
                maxs=crate_hi,
                opening_mode="none",
                locked=False,
                closed=True,
                crossings=(),
            ),
        )
    )
    pts = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]], dtype=np.float64)
    stances = np.array([STANCE_STAND, STANCE_STAND], dtype=np.int32)

    raw_auditor = CollisionAuditor.from_collision_mesh(mesh, sim_map=sim_map, exclude_doors=False)
    assert raw_auditor.check_mesh_clips(pts, stances).tolist() == [True, True]

    open_auditor = CollisionAuditor.from_collision_mesh(
        mesh,
        sim_map=sim_map,
        exclude_doors=True,
        exclude_breakables=True,
    )
    assert open_auditor.check_mesh_clips(pts, stances).tolist() == [False, False]


def test_audit_replay_file_and_cli_flag_clipped_frames(tmp_path: Path) -> None:
    """Replay audit flags alive clipped frames, ignores dead bots, and CLI exits non-zero on clips."""
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    write_mesh(maps_dir / "test_room.simmesh.npz", _room_mesh())

    clean_replay = tmp_path / "step-00000001.json"
    clean_doc = {
        "area_maps": [{"map_name": "test_room"}],
        "episode_map": [0],
        "players": [
            {
                "list": [
                    {
                        "track": [[0.0, 0.0, 0.0], [20.0, 10.0, 0.0]],
                        "stance": [STANCE_STAND, STANCE_CROUCH],
                        "alive": [1, 1],
                    }
                ]
            }
        ],
    }
    clean_replay.write_text(json.dumps(clean_doc), encoding="utf-8")
    clean_report = audit_replay_file(clean_replay, maps_dir)
    assert clean_report.episodes_checked == 1
    assert clean_report.frames_checked == 2
    assert clean_report.clip_count == 0

    clipped_replay = tmp_path / "step-00000002.json"
    clipped_doc = {
        "area_maps": [{"map_name": "test_room"}],
        "episode_map": [0],
        "players": [
            {
                "list": [
                    {
                        "track": [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]],
                        "stance": [0, 0, 0, 0],
                        "alive": [1, 1, 1, 1],
                    },
                    {
                        "track": [
                            [0.0, 0.0, 0.0],
                            [50.0, 0.0, 0.0],
                            [195.0, 0.0, 0.0],  # frame 2: alive and clipped into +X wall
                            [195.0, 0.0, 0.0],  # frame 3: dead inside wall -> ignored
                        ],
                        "stance": [0, 1, 1, 1],
                        "alive": [1, 1, 1, 0],
                    },
                ]
            }
        ],
    }
    clipped_replay.write_text(json.dumps(clipped_doc), encoding="utf-8")
    clipped_report = audit_replay_file(clipped_replay, maps_dir)
    assert clipped_report.clip_count == 1
    finding = clipped_report.clips[0]
    assert finding.episode == 0
    assert finding.bot == 1
    assert finding.frame == 2
    assert finding.stance == STANCE_CROUCH
    assert finding.stance_name == "crouch"

    script = Path(__file__).resolve().parents[2] / "scripts" / "sim" / "fuzz-collision.py"
    ok_proc = subprocess.run(
        [sys.executable, str(script), "--replay", str(clean_replay), str(maps_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr

    fail_proc = subprocess.run(
        [sys.executable, str(script), "--replay", str(clipped_replay), str(maps_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert fail_proc.returncode == 1
    assert "ep=0" in fail_proc.stdout
    assert "bot=1" in fail_proc.stdout
    assert "frame=2" in fail_proc.stdout


def test_map_spec_auditor_nav_links_and_stress_rollout() -> None:
    """Auditing a ``MapSpec`` and running a short movement stress rollout stays clip-free in an open room."""
    mesh = _room_mesh(ceiling_z=128.0)
    sim_map = _make_simple_sim_map()
    map_spec = map_spec_from_simmap(sim_map, collision_mesh=mesh, num_agents=4)

    auditor = CollisionAuditor.from_map_spec(map_spec)
    nav = auditor.audit_nav_links(sim_map)
    assert nav.walk_total == 2
    assert nav.walk_passable == 2
    assert nav.walk_clipped == 0
    assert nav.drop_total == 0

    rollout = run_movement_stress_rollout(map_spec, num_bots=4, num_ticks=25, seed=7)
    assert rollout.positions.shape == (25, 4, 3)
    report = auditor.audit_trajectory(
        rollout.positions,
        rollout.stances,
        alive=rollout.alive,
        on_ground=rollout.on_ground,
        on_ladder=rollout.on_ladder,
        vel=rollout.velocities,
    )
    assert report.total_samples == 100
    assert report.clip_count == 0
    assert report.mid_air_freeze_count == 0


def test_vectorized_batch_query_is_deterministic() -> None:
    """Batching 1,000 queries returns identical results across runs."""
    auditor = CollisionAuditor.from_collision_mesh(_room_mesh(ceiling_z=128.0))
    rng = np.random.default_rng(123)
    pts = np.column_stack(
        [
            rng.uniform(-210.0, 210.0, size=1000),
            rng.uniform(-210.0, 210.0, size=1000),
            np.zeros(1000, dtype=np.float64),
        ]
    )
    stances = rng.integers(0, 3, size=1000, dtype=np.int32)
    first = auditor.check_mesh_clips(pts, stances)
    second = auditor.check_mesh_clips(pts, stances)
    assert np.array_equal(first, second)
    # Interior points strictly within [-184, 184]^2 must never clip; points outside [-186, 186]^2 on the walls must.
    interior = (np.abs(pts[:, 0]) < 180.0) & (np.abs(pts[:, 1]) < 180.0)
    assert not bool(np.any(first[interior]))
    in_wall = (np.abs(pts[:, 0]) > 190.0) | (np.abs(pts[:, 1]) > 190.0)
    assert bool(np.all(first[in_wall]))


def test_fuzz_collision_cli_loads_sidecar_and_fuzzes_map(tmp_path: Path) -> None:
    """``fuzz-collision.py`` fuzz mode loads the map's blocked-links sidecar and exits 0 on a clip-free room."""
    from mapgen.sim.map import write_sim_map  # noqa: PLC0415

    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()
    sim_map = _make_simple_sim_map()
    write_sim_map(sim_map, maps_dir)
    write_mesh(maps_dir / f"{sim_map.map_name}.simmesh.npz", _room_mesh(ceiling_z=128.0))
    sidecar = {
        "schema_name": "mapgen.sim.hull-links",
        "schema_version": 13,
        "blocked": [],
    }
    (maps_dir / f"{sim_map.map_name}.simhull.json").write_text(json.dumps(sidecar), encoding="utf-8")

    script = Path(__file__).resolve().parents[2] / "scripts" / "sim" / "fuzz-collision.py"
    proc = subprocess.run(
        [sys.executable, str(script), str(maps_dir), "--map", sim_map.map_name, "--bots", "2", "--ticks", "5"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
