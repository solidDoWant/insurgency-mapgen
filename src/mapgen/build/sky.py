"""The sky the writer uses, and the skies the game ships.

The official maps name these skies in `worldspawn`, and none of them packs sky
materials into its BSP, so each one comes with the game. A `skyname` outside the list
may have no material, and the map then renders a black sky with ghosting.
"""

from __future__ import annotations

SHIPPED_SKIES = frozenset(
    {
        "mino_sky01",
        "ramadisky",
        "sky_ascari01",
        "sky_insurgency03",
        "sky_insurgency04",
        "sky_sandstorm01",
        "sky_uprising",
    }
)

DEFAULT_SKY = "sky_insurgency04"
