"""Runs code with its large compiled programs traced and not compiled.

Tracing finds wrong types, shapes and missing keys, in seconds. It says nothing about values: a large program
returns zeros.
"""

from __future__ import annotations

import collections
import contextlib
from collections.abc import Generator
from typing import Any

import jax
import numpy as np
import pytest
from jax._src import pjit

from mapgen.sim import level1film, level2commanders
from mapgen.sim.jaxbatch import JaxBatch
from mapgen.sim.level1loop import Played

# Programs with more equations than this are traced only. Smaller ones build inputs (keys, tables), so they run.
LARGE = 150
# More calls of one traced program than this is a play that does not end: a program is called about once a tick, and
# the zeros leave a play that waits for its rounds to end nothing that moves.
CALLS = 2000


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
    """Inside, a call of a large jitted function returns zeros of the right shapes after JAX has traced it, and a
    batch ends its rounds after a call of `frames` that was traced only (or whose tick is one program): the zeros
    would hold its tick and its rounds where they are, so that a play until the rounds end never stops. A play that
    goes on all the same (a batch that steps on the host, or games stepped together) fails after `CALLS` calls of one
    program. The log of a level-1 play that was traced only counts as one of a play whose rounds end at the last
    decision: its zeros say that no decision was played, which no real play does. So does the log of a level-2 play,
    which counts as one of a second."""
    run = pjit._pjit_call_impl_python
    sizes: dict[int, tuple[Any, int]] = {}
    calls: collections.Counter[int] = collections.Counter()

    def call(*args: Any, jaxpr: Any, name: str, **rest: Any) -> Any:
        if id(jaxpr) not in sizes:
            sizes[id(jaxpr)] = jaxpr, _equations(jaxpr.jaxpr, LARGE)
            if log is not None and sizes[id(jaxpr)][1] > LARGE:
                log.append((name, sizes[id(jaxpr)][1]))
        if sizes[id(jaxpr)][1] <= LARGE:
            return run(*args, jaxpr=jaxpr, name=name, **rest)
        calls[id(jaxpr)] += 1
        if calls[id(jaxpr)] > CALLS:
            pytest.fail(
                f"trace_only: `{name}` was called more than {CALLS} times. The play does not end: the traced programs "
                "return zeros, so ticks, rounds and game time may never move. Bound the play by a number of steps."
            )
        return [_zeros(v) for v in jaxpr.out_avals], None, None, []

    frames = JaxBatch.frames

    def ending(batch: JaxBatch, count: int) -> Generator[int]:
        played = 0
        for tick in frames(batch, count):
            played += 1
            yield tick
        # A call that gave no tick was traced only: a play that counts its ticks would ask again for ever.
        if batch.one_program or not played:
            batch.state["round_over"] = np.ones(batch.state["round_over"].shape, np.bool_)

    read = level1film._once_per_play

    def read_whole(played: Played, first: int, step: int) -> level1film.Film:
        ran = np.asarray(played.played)
        if not ran.any():
            played = played._replace(played=np.ones_like(ran), tick=first + step * len(ran))
        return read(played, first, step)

    finished = level2commanders.Whole.finished

    def finished_whole(whole: Any, end: Any) -> Any:
        log = finished(whole, end)
        return log if np.asarray(log.seconds).any() else log._replace(seconds=np.ones_like(log.seconds))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(level2commanders.Whole, "finished", finished_whole)
        patch.setattr(level1film, "_once_per_play", read_whole)
        patch.setattr(pjit, "_pjit_call_impl_python", call)
        patch.setattr(JaxBatch, "frames", ending)
        yield
