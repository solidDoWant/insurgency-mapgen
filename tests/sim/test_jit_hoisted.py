"""Verify that `jax.jit(` calls in stage, trainer, and inference modules live at module level."""

from __future__ import annotations

import ast
from pathlib import Path

import jax
import pytest

from mapgen.sim import jaxcache
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import TrainConfig

TARGET_MODULES: tuple[str, ...] = (
    "src/mapgen/sim/aimstage.py",
    "src/mapgen/sim/movementstage.py",
    "src/mapgen/sim/positionalstage.py",
    "src/mapgen/sim/shootstage.py",
    "src/mapgen/sim/skillstage.py",
    "src/mapgen/sim/trainer.py",
    "src/mapgen/sim/inferlearned.py",
)

SMALL = TrainConfig(hidden=8, rollout_episodes=2, episode_seconds=2.0)


def _is_jax_jit_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "jit"
        and isinstance(func.value, ast.Name)
        and func.value.id == "jax"
    )


def _nested_jit_lines(path: Path) -> list[tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in ast.walk(node):
                if _is_jax_jit_call(inner):
                    found.append((node.name, getattr(inner, "lineno", 0)))
    return found


@pytest.mark.parametrize("rel_path", TARGET_MODULES)
def test_no_jax_jit_inside_functions_or_methods(rel_path: str) -> None:
    root = Path(__file__).resolve().parents[2]
    nested = _nested_jit_lines(root / rel_path)
    assert nested == [], f"{rel_path} still has jax.jit() inside functions/methods: {nested}"


def test_movement_stage_instances_share_compiled_reset(tmp_path: Path) -> None:
    first = MovementEnvironment(SMALL, tmp_path / "run_a")
    second = MovementEnvironment(SMALL, tmp_path / "run_b")

    assert first._reset._fn is second._reset._fn

    jaxcache.count_compiles()
    first.draw_episodes(jax.random.key(0), first.episode_config())
    after_first = jaxcache.compiles_so_far()

    second.draw_episodes(jax.random.key(1), second.episode_config())
    assert jaxcache.compiles_so_far() == after_first


def test_aim_stage_instances_share_compiled_reset() -> None:
    first = AimEnvironment(SMALL)
    second = AimEnvironment(SMALL)

    assert first._reset._fn is second._reset._fn

    jaxcache.count_compiles()
    first.draw_episodes(jax.random.key(0), first.episode_config())
    after_first = jaxcache.compiles_so_far()

    second.draw_episodes(jax.random.key(1), second.episode_config())
    assert jaxcache.compiles_so_far() == after_first
