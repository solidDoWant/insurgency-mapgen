"""The JAX device the level-1 and level-2 envs run on.

Both envs copy the whole game state from the device to the host on every tick, so a GPU makes them slower
(34 ms per tick on the CPU against 205 ms on a GPU, same results). They run on the CPU by default. Set
``MAPGEN_SIM_DEVICE=default`` to use JAX's own choice (the GPU when there is one); ``cpu`` is the default.
Only the env's own calls move: a trainer that updates its network outside the env keeps the GPU for that.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

DEVICE_ENV = "MAPGEN_SIM_DEVICE"
CHOICES = ("cpu", "default")
# `to_device` keeps arrays up to this size, and this many of them.
KEPT_BYTES = 4096
KEPT_ARRAYS = 4096


def device_choice(environ: dict[str, str] | os._Environ[str] | None = None) -> str:
    """The configured choice: ``cpu`` when unset, else ``cpu`` or ``default``."""
    env = os.environ if environ is None else environ
    value = env.get(DEVICE_ENV, "").strip().lower() or "cpu"
    if value not in CHOICES:
        raise ValueError(f"{DEVICE_ENV} must be one of {', '.join(CHOICES)}, not {value!r}")
    return value


def sim_device() -> AbstractContextManager[Any]:
    """A context that puts new arrays and jit calls on the configured device."""
    if device_choice() == "default":
        return nullcontext()
    context: AbstractContextManager[Any] = jax.default_device(jax.devices("cpu")[0])
    return context


def on_sim_device[C: type](cls: C) -> C:
    """Class decorator: every method (and ``__init__``) runs under :func:`sim_device`."""

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def inner(*args: Any, **kwargs: Any) -> Any:
            with sim_device():
                return fn(*args, **kwargs)

        return inner

    for name, value in list(vars(cls).items()):
        if (
            (name.startswith("__") and name != "__init__")
            or isinstance(value, (staticmethod, classmethod, type))
            or not callable(value)
        ):
            continue
        setattr(cls, name, wrap(value))
    return cls


@functools.lru_cache(maxsize=KEPT_ARRAYS)
def _kept(data: bytes, dtype: np.dtype[Any], shape: tuple[int, ...], device: Any) -> Any:
    del device  # part of the key: the array is on the default device of the call that made it
    return jnp.asarray(np.frombuffer(data, dtype).reshape(shape))


def to_device(value: Any) -> Any:
    """`jnp.asarray(value)`, with one device array for all small host arrays of the same content.

    An env's observation has some 70 small arrays, and nine in ten hold what they held a decision before. A transfer
    costs 30 to 90 us whatever the size, more than the reading itself. A device array never changes, so it is shared."""
    if not isinstance(value, np.ndarray) or value.nbytes > KEPT_BYTES:
        return jnp.asarray(value)
    return _kept(value.tobytes(), value.dtype, value.shape, jax.config.jax_default_device)
