"""bsp-limits: each BSP lump and the entity count as a share of the engine limit.

Limits are the MAX_MAP_* values of the Source SDK 2013 `bspfile.h`. Insurgency
is built on that engine branch and no different limit is known for it. The
entity data limit is the size of the SDK's entity text buffer, which this
project could not confirm from the game, so treat that one row as approximate.
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from srctools.bsp import BSP_LUMPS

from mapgen.analyze import MapFiles, register
from mapgen.model.bsp_file import open_bsp

# Edicts the engine can hold. Insurgency needs room at run time for 30+ bots
# and their weapons, so a map must not fill the table.
EDICT_LIMIT = 2048
BOT_ROOM_NOTE = (
    "Entities in the BSP take edicts before the game starts. "
    "Insurgency needs the remaining edicts for 30+ bots, their weapons and effects, "
    "so a map close to the limit leaves too little room."
)
TOP_CONTRIBUTORS = 10


@dataclass(frozen=True)
class LumpLimit:
    name: str
    lump: BSP_LUMPS
    element_size: int  # bytes per element; 1 for byte-counted lumps
    limit: int
    unit: str


LUMP_LIMITS = (
    LumpLimit("brushes", BSP_LUMPS.BRUSHES, 12, 8192, "elements"),
    LumpLimit("brush_sides", BSP_LUMPS.BRUSHSIDES, 8, 65536, "elements"),
    LumpLimit("planes", BSP_LUMPS.PLANES, 20, 65536, "elements"),
    LumpLimit("faces", BSP_LUMPS.FACES, 56, 65536, "elements"),
    LumpLimit("vertices", BSP_LUMPS.VERTEXES, 12, 65536, "elements"),
    LumpLimit("leaves", BSP_LUMPS.LEAFS, 32, 65536, "elements"),
    LumpLimit("nodes", BSP_LUMPS.NODES, 32, 65536, "elements"),
    LumpLimit("texinfo", BSP_LUMPS.TEXINFO, 72, 12288, "elements"),
    LumpLimit("lightmap_data", BSP_LUMPS.LIGHTING, 1, 0x1000000, "bytes"),
    LumpLimit("entity_data", BSP_LUMPS.ENTITIES, 1, 0x60000, "bytes"),
)


def _row(name: str, used: int, limit: int, unit: str) -> dict[str, object]:
    return {"name": name, "used": used, "limit": limit, "unit": unit, "percent": 100.0 * used / limit}


@register(
    "bsp-limits",
    version=1,
    description="Each BSP lump and the edict count as percent of the engine limit, and the top entity classes.",
    inputs=["bsp"],
)
def bsp_limits(files: MapFiles) -> Mapping[str, object]:
    bsp = open_bsp(files.path("bsp"))
    rows = []
    for item in LUMP_LIMITS:
        size = len(bsp.lumps[item.lump].data)
        used = size // item.element_size
        rows.append(_row(item.name, used, item.limit, item.unit))
    classes = Counter(entity["classname"] for entity in bsp.ents.entities)
    edicts = sum(classes.values())
    top = sorted(classes.items(), key=lambda pair: (-pair[1], pair[0]))[:TOP_CONTRIBUTORS]
    return {
        "lumps": sorted(rows, key=lambda row: str(row["name"])),
        "edicts": {**_row("edicts", edicts, EDICT_LIMIT, "entities"), "note": BOT_ROOM_NOTE},
        "top_entity_classes": [{"classname": name, "count": count} for name, count in top],
    }
