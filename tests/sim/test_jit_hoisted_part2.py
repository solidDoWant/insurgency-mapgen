"""Verify that no `jax.jit` or bare `jit` calls remain nested inside functions across `src/mapgen/sim/`."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp

from mapgen.sim import (
    aimexam,
    env_contract,
    gpu_calibrate,
    grenadeconflicts,
    hlocount,
    jaxcache,
    jaxscripted,
    level0env,
    netlatency,
    positionalexam,
    rl_ppo,
)
from mapgen.sim.level0env import Level0Config
from mapgen.sim.level0hook import scripted_level0


def _nested_jit_calls(path: Path) -> list[tuple[str, str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[str, str, int]] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[str] = []

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.stack.append(node.name)
            self.generic_visit(node)
            self.stack.pop()

        def visit_Lambda(self, node: ast.Lambda) -> None:
            self.stack.append("<lambda>")
            self.generic_visit(node)
            self.stack.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if self.stack:
                func = node.func
                if isinstance(func, ast.Attribute) and func.attr == "jit":
                    found.append((".".join(self.stack), ast.unparse(func), node.lineno))
                elif isinstance(func, ast.Name) and func.id == "jit":
                    found.append((".".join(self.stack), func.id, node.lineno))
            self.generic_visit(node)

    _Visitor().visit(tree)
    return found


def test_no_nested_jit_calls_anywhere_in_sim() -> None:
    root = Path(__file__).resolve().parents[2]
    sim_root = root / "src" / "mapgen" / "sim"
    offenders: list[str] = []
    for path in sorted(sim_root.rglob("*.py")):
        for scope, expr, lineno in _nested_jit_calls(path):
            rel = path.relative_to(root)
            offenders.append(f"{rel}:{lineno} ({scope}) -> {expr}")
    assert offenders == [], f"Found nested jit() calls in src/mapgen/sim/: {offenders}"


def test_compiled_resets_share_module_level_jit_functions() -> None:
    cfg = Level0Config(batch=2, map_seeds=1)
    first_l0 = cast(Any, level0env._compiled_reset(cfg))
    second_l0 = cast(Any, level0env._compiled_reset(cfg))
    assert first_l0 is second_l0
    assert first_l0._fn is level0env._jit_draw

    first_aim = cast(Any, aimexam.compiled_reset(cfg))
    second_aim = cast(Any, aimexam.compiled_reset(cfg))
    assert first_aim is second_aim
    assert first_aim._fn is aimexam._jit_reset

    first_pos = cast(Any, positionalexam.compiled_reset(cfg))
    second_pos = cast(Any, positionalexam.compiled_reset(cfg))
    assert first_pos is second_pos
    assert first_pos._fn is positionalexam._jit_stripped_reset


def test_hlocount_matches_direct_jax_jit_lower() -> None:
    def _sample(x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.sum(x * y + 1.0)

    a = jnp.arange(8, dtype=jnp.float32)
    b = jnp.ones(8, dtype=jnp.float32)
    direct_text = jax.jit(_sample).lower(a, b).compile().as_text() or ""
    hoisted_text = hlocount._jit_call.lower(_sample, a, b).compile().as_text() or ""
    assert hlocount.count_launches(_sample, a, b)["fusions"] == len(hlocount._FUSION.findall(direct_text))
    assert hlocount.count_ops(_sample, a, b) == hlocount.count_ops(_sample, a, b)
    assert len(hlocount._FUSION.findall(hoisted_text)) == len(hlocount._FUSION.findall(direct_text))


def test_grenadeconflicts_play_reuses_module_level_compiled_fn() -> None:
    turns: list[grenadeconflicts.Turn] = [(grenadeconflicts._order(fire=True), {})]

    jaxcache.count_compiles()
    grenadeconflicts.play(scripted_level0, turns)
    after_first = jaxcache.compiles_so_far()

    grenadeconflicts.play(scripted_level0, turns)
    assert jaxcache.compiles_so_far() == after_first


def test_jax_team_policy_instances_share_module_level_jit_fn() -> None:
    def _policy(obs: Any, state: jax.Array, params: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        del obs, params, key
        return state, state + 1

    def _init(players: int, agents: int) -> jax.Array:
        del players, agents
        return jnp.zeros((1,), dtype=jnp.int32)

    first = jaxscripted.JaxTeamPolicy(_policy, _init, jnp.int32(0), [0, 1])
    second = jaxscripted.JaxTeamPolicy(_policy, _init, jnp.int32(1), [2, 3])
    assert first._call._fn is second._call._fn
    assert first._call._fn is jaxscripted._jit_batched_call


def test_netlatency_forward_reuses_compile_for_same_hidden_width() -> None:
    net = netlatency.Level0Net(hidden=8)
    params = net.init(jax.random.key(0), jnp.zeros((1, netlatency.FEATURES)))
    x = jnp.zeros((4, netlatency.FEATURES), jnp.float32)

    jaxcache.count_compiles()
    out1 = netlatency._jit_forward(8, params, x)
    jax.block_until_ready(out1)
    after_first = jaxcache.compiles_so_far()

    out2 = netlatency._jit_forward(8, params, x)
    jax.block_until_ready(out2)
    assert jaxcache.compiles_so_far() == after_first


def test_env_contract_and_rl_ppo_and_gpu_calibrate_reuse_hoisted_jits() -> None:
    env = env_contract.SyntheticGridEnv(batch_size=2)

    def _policy(
        key: jax.Array,
        policy_params: Any,
        policy_state: Any,
        obs: jax.Array,
    ) -> tuple[jax.Array, Any, dict[str, jax.Array]]:
        del key, policy_params
        return jnp.zeros(obs.shape[:-1], jnp.int32), policy_state, {}

    rollout_a = cast(Any, env_contract.make_jitted_rollout(env.step, _policy, horizon=2, donate_carry=True))
    rollout_b = cast(Any, env_contract.make_jitted_rollout(env.step, _policy, horizon=2, donate_carry=False))
    assert rollout_a._fn is env_contract._JIT_ROLLOUT_DONATED
    assert rollout_b._fn is env_contract._JIT_ROLLOUT_KEPT

    def _update(x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
        return x + 1.0, y + 2.0

    upd_a = cast(Any, rl_ppo.make_donated_update(_update, donate_argnums=(0, 1)))
    upd_b = cast(Any, rl_ppo.make_donated_update(_update, donate_argnums=(0, 1)))
    assert upd_a.func is upd_b.func
    assert upd_a.func is rl_ppo._JIT_UPDATES[(0, 1)]

    low = jnp.zeros((2,), dtype=jnp.float32)
    high = jnp.ones((2,), dtype=jnp.float32)

    def _sphere(x: jax.Array) -> jax.Array:
        return jnp.sum(x * x)

    jaxcache.count_compiles()
    gpu_calibrate.minimize_batched(_sphere, low, high, key=jax.random.key(0), generations=2, donate_state=False)
    after_first = jaxcache.compiles_so_far()
    gpu_calibrate.minimize_batched(_sphere, low, high, key=jax.random.key(1), generations=2, donate_state=False)
    assert jaxcache.compiles_so_far() == after_first
