"""entity-counts: how many entities of each class the BSP holds."""

from collections import Counter
from collections.abc import Mapping

from mapgen.analyze import MapFiles, register
from mapgen.model.bsp_file import open_bsp


@register(
    "entity-counts",
    version=1,
    description="Number of BSP entities of each classname, and the total.",
    inputs=["bsp"],
)
def entity_counts(files: MapFiles) -> Mapping[str, object]:
    bsp = open_bsp(files.path("bsp"))
    counts = Counter(entity["classname"] for entity in bsp.ents.entities)
    return {
        "by_class": [{"classname": name, "count": counts[name]} for name in sorted(counts)],
        "total": sum(counts.values()),
    }
