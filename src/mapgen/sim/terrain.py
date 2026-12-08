"""The terrain kind of one route edge: the one place the level-0 movement exam and the episode sampler read it from."""

from __future__ import annotations

from typing import Final

# Walk edges below this rise (units) are flat; a slope has a rise per unit walked under `STAIRS_GRADE`.
FLAT_RISE: Final = 4.0
STAIRS_GRADE: Final = 0.5


def edge_terrain(kind: str, rise: float, run: float) -> str:
    """The terrain kind of one edge: its movement kind, the height gained or lost and the distance walked."""
    if kind in ("ladder", "drop"):
        return kind
    if kind == "jump":
        return "stairs"
    if abs(rise) < FLAT_RISE:
        return "flat"
    return "slope" if abs(rise) < STAIRS_GRADE * max(run, 1e-6) else "stairs"
