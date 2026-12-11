"""Count what a jitted function launches, from its compiled HLO, on any device (the CPU too).

On the GPU each fusion, loop body and other top-level kernel is one launch per iteration, so the counts are
a stand-in for launch cost that needs no GPU. The CPU and GPU compilers fuse differently: the `while` count
(sequential loops) carries over, the fusion count only roughly."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim import rays

_FUSION = re.compile(r"=\s*\S+\s+fusion\(")
_WHILE = re.compile(r"=\s*\S+\s+while\(")


def count_launches(fn: Callable[..., Any], *args: Any) -> dict[str, int]:
    """The `fusions` and `whiles` in the compiled HLO of `fn(*args)`, plus `instructions` (all lines that
    define a value). Fusions inside a loop body run once per iteration."""
    text = jax.jit(fn).lower(*args).compile().as_text() or ""
    return {
        "fusions": len(_FUSION.findall(text)),
        "whiles": len(_WHILE.findall(text)),
        "instructions": sum(" = " in line for line in text.splitlines()),
    }


def ray_cast_launches(rays_count: int = 32, *, crouch: bool = True) -> dict[str, int]:
    """The launch counts of one level-0 ray cast over an empty field (the default 24 samples)."""
    grid = (jnp.zeros((8, 8, 1), jnp.float32), jnp.full((8, 8, 1), 1e3, jnp.float32), jnp.zeros(3, jnp.float32))
    heights = rays.stance_heights(crouch)
    return count_launches(
        lambda g, p, y: rays.cast(g, p, y, rays_count, heights=heights), grid, jnp.zeros(3, jnp.float32), jnp.float32(0)
    )


if __name__ == "__main__":
    print(json.dumps(ray_cast_launches(), sort_keys=True))
