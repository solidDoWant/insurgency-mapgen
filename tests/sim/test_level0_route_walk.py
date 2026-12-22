"""The seeded walk that draws a route: the same areas from the CPU's loop and the GPU's unrolled steps."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.level0env import _walk

# A corridor 0-1-2 with a branch 1-3, and area 4, which no link leaves.
LINKS = jnp.asarray([[1, -1, -1], [0, 2, 3], [1, -1, -1], [1, -1, -1], [-1, -1, -1]], jnp.int32)
STEPS = 40


def _walks(start: int) -> np.ndarray:
    keys = jax.random.split(jax.random.key(7), 32)
    return np.asarray(jax.jit(jax.vmap(lambda k: _walk(k, jnp.int32(start), LINKS, STEPS)))(keys))


def _loops() -> int:
    program = jax.jit(lambda k: _walk(k, jnp.int32(0), LINKS, STEPS)).lower(jax.random.key(0))
    return program.as_text().count("stablehlo.while")


def test_the_gpu_walks_the_areas_the_cpu_walks(monkeypatch: pytest.MonkeyPatch) -> None:
    on_cpu = [_walks(start) for start in range(len(LINKS))]
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    on_gpu = [_walks(start) for start in range(len(LINKS))]
    for cpu, gpu in zip(on_cpu, on_gpu, strict=True):
        np.testing.assert_array_equal(cpu, gpu)
    assert len({walk.tobytes() for walk in on_cpu[0]}) > 1
    assert (on_cpu[4] == 4).all()


def test_only_the_gpu_program_unrolls_the_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    # The other loops of the program belong to the random generator.
    on_cpu = _loops()
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    assert _loops() == on_cpu - 1
