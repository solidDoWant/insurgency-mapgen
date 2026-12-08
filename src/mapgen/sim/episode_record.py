"""The action code of the light replay record: one integer per bot per tick.

The level-0 policy's action is a move offset (three numbers, in units of the area spacing), a view change
(yaw and pitch for the tick, in units of `VIEW_SCALE` degrees) and the fire choice. The exam plays the greedy
policy with the offset snapped to a grid of `1 / OFFSET_STEPS` and the view change to a grid of
`1 / VIEW_STEPS`, so the code below holds the action exactly: a re-run that forces the recorded codes plays the
same intents the exam played. The code packs three offsets of `OFFSET_BITS` each and two view changes of
`VIEW_BITS` each (signed, stored with a bias), then the fire bit. It stays below 2**53, so a JSON reader that
holds numbers as doubles reads it exactly.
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
# The view change: degrees per unit, grid steps per unit and bits of each of yaw and pitch (about +-80 degrees).
VIEW_SCALE: Final = 10.0
VIEW_STEPS: Final = 32
VIEW_BITS: Final = 9
_VIEW_BIAS: Final = 1 << (VIEW_BITS - 1)
_VIEW_MASK: Final = (1 << VIEW_BITS) - 1
VIEW_LOW: Final = -_VIEW_BIAS / VIEW_STEPS
VIEW_HIGH: Final = (_VIEW_BIAS - 1) / VIEW_STEPS
_BITS: Final = 3 * OFFSET_BITS + 2 * VIEW_BITS + 1
# A bot with no chosen action (the passive target) records this code.
NO_ACTION: Final = 0


def snap(offset: Any) -> Any:
    """The offsets of a greedy action on the grid of the record (a JAX array)."""
    return jnp.round(jnp.clip(offset, OFFSET_LOW, OFFSET_HIGH) * OFFSET_STEPS) / OFFSET_STEPS


def snap_view(view: Any) -> Any:
    """The view change of a greedy action on the grid of the record (a JAX array, in `VIEW_SCALE` degrees)."""
    return jnp.round(jnp.clip(view, VIEW_LOW, VIEW_HIGH) * VIEW_STEPS) / VIEW_STEPS


def encode(offset: Any, view: Any, fire: bool) -> int:
    """The code of a move offset (three numbers on the grid), a view change (two numbers on its grid) and the
    fire choice."""
    parts = [int(np.rint(float(c) * OFFSET_STEPS)) + _BIAS for c in offset]
    if len(parts) != 3 or any(not 0 <= p <= _MASK for p in parts):
        raise ValueError(f"move offset {list(offset)} is outside the range of the record")
    turns = [int(np.rint(float(c) * VIEW_STEPS)) + _VIEW_BIAS for c in view]
    if len(turns) != 2 or any(not 0 <= t <= _VIEW_MASK for t in turns):
        raise ValueError(f"view change {list(view)} is outside the range of the record")
    code = 0
    for p in parts:
        code = (code << OFFSET_BITS) | p
    for t in turns:
        code = (code << VIEW_BITS) | t
    return (code << 1) | int(fire)


def decode(code: int) -> tuple[list[float], list[float], bool]:
    """The move offset, the view change and the fire choice of a code."""
    if not 0 <= code < 1 << _BITS:
        raise ValueError(f"{code} is not an action code")
    fire = bool(code & 1)
    rest = code >> 1
    turns = [(rest >> (VIEW_BITS * shift) & _VIEW_MASK) - _VIEW_BIAS for shift in (1, 0)]
    rest >>= 2 * VIEW_BITS
    parts = [(rest >> (OFFSET_BITS * shift) & _MASK) - _BIAS for shift in (2, 1, 0)]
    return [p / OFFSET_STEPS for p in parts], [t / VIEW_STEPS for t in turns], fire
