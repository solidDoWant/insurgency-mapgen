"""Runs code with its large compiled programs traced and not compiled.

Tracing finds wrong types, shapes and missing keys, in seconds. It says nothing about values: a large program
returns zeros.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

import jax
import numpy as np
import pytest
from jax._src import pjit

# Programs with more equations than this are traced only. Smaller ones build inputs (keys, tables), so they run.
LARGE = 150


def _equations(jaxpr: Any, limit: int) -> int:
    """The equations of `jaxpr` and of the programs inside it, counted up to `limit`."""
    count = 0
    for equation in jaxpr.eqns:
        count += 1
        for inner in _inner(equation.params):
            count += _equations(inner, limit - count)
        if count > limit:
            return count
    return count


def _inner(params: dict[str, Any]) -> Generator[Any]:
    for value in params.values():
        for part in value if isinstance(value, (tuple, list)) else (value,):
            if hasattr(part, "eqns"):
                yield part
            elif hasattr(part, "jaxpr"):
                yield part.jaxpr


def _zeros(aval: Any) -> Any:
    if jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key):
        raw = jax.eval_shape(jax.random.key_data, jax.ShapeDtypeStruct(aval.shape, aval.dtype))
        return jax.random.wrap_key_data(jax.device_put(np.zeros(raw.shape, raw.dtype)), impl=aval.dtype._impl.name)
    return jax.device_put(np.zeros(aval.shape, aval.dtype))


@contextlib.contextmanager
def trace_only(log: list[tuple[str, int]] | None = None) -> Generator[None]:
    """Inside, a call of a large jitted function returns zeros of the right shapes after JAX has traced it."""
    run = pjit._pjit_call_impl_python
    sizes: dict[int, tuple[Any, int]] = {}

    def call(*args: Any, jaxpr: Any, name: str, **rest: Any) -> Any:
        if id(jaxpr) not in sizes:
            sizes[id(jaxpr)] = jaxpr, _equations(jaxpr.jaxpr, LARGE)
            if log is not None and sizes[id(jaxpr)][1] > LARGE:
                log.append((name, sizes[id(jaxpr)][1]))
        if sizes[id(jaxpr)][1] <= LARGE:
            return run(*args, jaxpr=jaxpr, name=name, **rest)
        return [_zeros(v) for v in jaxpr.out_avals], None, None, []

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pjit, "_pjit_call_impl_python", call)
        yield
