"""Time one forward pass of the level-0 network for a batch of bots, at several widths, on the device JAX picks.

A live server runs about 50 bots, and the plugin, policy and plugin round trip has about 15 ms at 64 ticks per
second. Each call here copies the features to the device, runs the jitted network and copies the outputs back,
so it counts what a live decision costs. The numbers depend on the machine, so they are printed and never
written into a run folder.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.trainer import FEATURES, Level0Net

WARMUP: Final = 20


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_forward(hidden: int, params: Any, x: jax.Array) -> Any:
    return Level0Net(hidden=hidden).apply(params, x)


def latency(hidden: int, bots: int, repetitions: int) -> dict[str, Any]:
    """p50 and p99 in milliseconds of one forward pass for `bots` bots; the first calls compile and warm up."""
    net = Level0Net(hidden=hidden)
    params = net.init(jax.random.key(0), jnp.zeros((1, FEATURES)))
    features = np.zeros((bots, FEATURES), np.float32)

    def call() -> None:
        outputs = _jit_forward(hidden, params, jnp.asarray(features))
        [np.asarray(o) for o in outputs]

    for _ in range(WARMUP):
        call()
    samples = []
    for _ in range(repetitions):
        began = time.perf_counter()
        call()
        samples.append((time.perf_counter() - began) * 1000.0)
    return {
        "hidden": hidden,
        "bots": bots,
        "device": jax.devices()[0].platform,
        "repetitions": repetitions,
        "p50_ms": round(float(np.percentile(samples, 50)), 4),
        "p99_ms": round(float(np.percentile(samples, 99)), 4),
    }
