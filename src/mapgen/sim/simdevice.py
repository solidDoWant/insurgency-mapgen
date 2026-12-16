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

DEVICE_ENV = "MAPGEN_SIM_DEVICE"
CHOICES = ("cpu", "default")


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
