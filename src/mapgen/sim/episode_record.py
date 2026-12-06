"""The action code of the light replay record: one integer per bot per tick.

The level-0 policy's action is a move offset (three numbers, in units of the area spacing) and two yes or
no choices (aim at the target, fire). The exam plays the greedy policy with the offset snapped to a grid of
`1 / OFFSET_STEPS`, so the code below holds the action exactly: a re-run that forces the recorded codes plays
the same intents the exam played. The code packs three offsets of `OFFSET_BITS` each (signed, stored with a
bias), then the aim bit and the fire bit.
"""

from __future__ import annotations

from typing import Any, Final

import jax.numpy as jnp
import numpy as np

OFFSET_STEPS: Final = 256
OFFSET_BITS: Final = 10
_BIAS: Final = 1 << (OFFSET_BITS - 1)
_MASK: Final = (1 << OFFSET_BITS) - 1
# The greedy offsets are clipped to this range (in area spacings) before they are snapped.
OFFSET_LOW: Final = -_BIAS / OFFSET_STEPS
OFFSET_HIGH: Final = (_BIAS - 1) / OFFSET_STEPS
# A bot with no chosen action (the passive target) records this code.
NO_ACTION: Final = 0


def snap(offset: Any) -> Any:
    """The offsets of a greedy action on the grid of the record (a JAX array)."""
    return jnp.round(jnp.clip(offset, OFFSET_LOW, OFFSET_HIGH) * OFFSET_STEPS) / OFFSET_STEPS


def encode(offset: Any, aim: bool, fire: bool) -> int:
    """The code of a move offset (three numbers on the grid), the aim choice and the fire choice."""
    parts = [int(np.rint(float(c) * OFFSET_STEPS)) + _BIAS for c in offset]
    if len(parts) != 3 or any(not 0 <= p <= _MASK for p in parts):
        raise ValueError(f"move offset {list(offset)} is outside the range of the record")
    code = 0
    for p in parts:
        code = (code << OFFSET_BITS) | p
    return (code << 2) | (int(aim) << 1) | int(fire)


def decode(code: int) -> tuple[list[float], bool, bool]:
    """The move offset, the aim choice and the fire choice of a code."""
    if not 0 <= code < 1 << (3 * OFFSET_BITS + 2):
        raise ValueError(f"{code} is not an action code")
    fire, aim = bool(code & 1), bool(code >> 1 & 1)
    rest = code >> 2
    parts = [(rest >> (OFFSET_BITS * shift) & _MASK) - _BIAS for shift in (2, 1, 0)]
    return [p / OFFSET_STEPS for p in parts], aim, fire
