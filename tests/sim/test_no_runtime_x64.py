"""Ensure runtime simulation code never enables JAX 64-bit mode."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import numpy as np

from mapgen.geometry.collision import CollisionMesh
from mapgen.sim.hullfield import build_field


def test_no_enable_x64_calls_in_sim_package() -> None:
    sim_dir = Path(__file__).resolve().parents[2] / "src" / "mapgen" / "sim"
    py_files = sorted(sim_dir.glob("*.py"))
    assert py_files, f"Expected Python modules in {sim_dir}"
    offenders: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
                if name == "enable_x64":
                    offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"Found enable_x64 calls in src/mapgen/sim: {offenders}"


def test_jax_enable_x64_stays_false_during_hullfield_build() -> None:
    assert not bool(jax.config.jax_enable_x64)
    # A flat ground quad (two triangles) with a raised box sitting on it.
    vertices = np.array(
        [
            [-100.0, -100.0, 0.0],
            [100.0, -100.0, 0.0],
            [100.0, 100.0, 0.0],
            [-100.0, 100.0, 0.0],
            [0.0, 0.0, 0.0],
            [32.0, 0.0, 0.0],
            [32.0, 32.0, 0.0],
            [0.0, 32.0, 0.0],
            [0.0, 0.0, 48.0],
            [32.0, 0.0, 48.0],
            [32.0, 32.0, 48.0],
            [0.0, 32.0, 48.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 9],
            [4, 9, 8],
            [5, 6, 10],
            [5, 10, 9],
            [6, 7, 11],
            [6, 11, 10],
            [7, 4, 8],
            [7, 8, 11],
            [8, 9, 10],
            [8, 10, 11],
            [4, 7, 6],
            [4, 6, 5],
        ],
        dtype=np.int64,
    )
    mesh = CollisionMesh(vertices=vertices, faces=faces)
    box = np.array([-80.0, -80.0, 80.0, 80.0], dtype=np.float64)
    field = build_field(mesh, box, (-16.0, 96.0))
    assert not bool(jax.config.jax_enable_x64)
    assert field.floors.dtype == np.float32
    assert field.free.dtype == np.float32
    assert field.origin.dtype == np.float32
