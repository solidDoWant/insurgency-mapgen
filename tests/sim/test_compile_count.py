"""The compile counter counts what JAX compiles by function name; the run page lists the lines that compiled."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp

from mapgen.report import site
from mapgen.sim.jaxcache import drain_compiles


def test_a_new_program_is_counted_once_and_a_second_call_compiles_nothing() -> None:
    def counted_program(x: jax.Array) -> jax.Array:
        return x * 3 + 1

    fn = jax.jit(counted_program)
    x = jnp.ones(5)
    drain_compiles()
    fn(x)
    first = drain_compiles()
    fn(x)
    second = drain_compiles()
    assert first["compiled"] == {"jit(counted_program)": 1}
    assert first["compiles"] == 1
    assert second == {}


def test_a_new_input_shape_is_a_second_compile() -> None:
    fn = jax.jit(lambda x: x - 2)
    four, six = jnp.ones(4), jnp.ones(6)
    fn(four)
    drain_compiles()
    fn(six)
    assert drain_compiles()["compiles"] == 1


def test_the_run_page_lists_the_timing_lines_that_compiled(tmp_path: Path) -> None:
    lines = [
        {"step": 3, "time": 1.0, "compiles": 2, "compile_seconds": 1.5, "compiled": {"jit(a)": 2}},
        {"step": 6, "time": 2.0},
        {"step": 9, "time": 3.0, "compiles": 1, "compile_seconds": 0.5, "compiled": {"jit(<b>)": 1}},
        {"phase": "setup", "step": 9, "time": 4.0},
    ]
    (tmp_path / "timing.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + '\n{"step": 1', encoding="utf-8")
    assert site.compiles(tmp_path) == [(3, 2, 1.5, {"jit(a)": 2}), (9, 1, 0.5, {"jit(<b>)": 1})]
    table = site._compile_table(tmp_path)
    assert "jit(a) x2" in table
    assert "jit(&lt;b&gt;) x1" in table
