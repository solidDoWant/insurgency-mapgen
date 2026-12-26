"""Low cover on regions of stock maps: every wall lies inside its own area, on the ground, and clear of every
link, so the walls cut no route of the nav mesh."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mapgen.sim import lowcover
from mapgen.sim.climbs import ClimbFeatures, apply_climbs
from mapgen.sim.hullfield import HULL_HALF_WIDTH
from mapgen.sim.regions import STOCK_MAPS, Region, RegionSource, _corpus_source, sample_regions

pytestmark = pytest.mark.corpus

REGIONS_PER_MAP = 12
# Ground under a wall's corners is read from the area's floor grid; this much slack covers the grid's resolution.
GROUND_SLACK = 1.0


def _touches_link(region: Region, box: np.ndarray) -> bool:
    lo, hi = box[:2] - HULL_HALF_WIDTH, box[3:5] + HULL_HALF_WIDTH
    along = np.linspace(0.0, 1.0, 513)[:, None]
    for a, near in enumerate(region.neighbors):
        for b in near:
            p, q = region.centers[a][:2].astype(float), region.centers[b][:2].astype(float)
            walk = p + (q - p) * along
            if np.all((walk >= lo) & (walk <= hi), axis=1).any():
                return True
    return False


def test_every_wall_lies_inside_its_area_on_the_ground_and_clear_of_the_links(
    corpus_dir: Path, corpus_maps: list[str]
) -> None:
    names = [n for n in corpus_maps if n in STOCK_MAPS][:3]
    if not names:
        pytest.skip("no stock map among the corpus maps")
    # The hull links of a map are not needed to place walls, and building them is slow, so the sources skip them.
    sources = {}
    for name in names:
        sim, mesh = _corpus_source(corpus_dir, name)
        sources[name] = RegionSource(apply_climbs(sim, ClimbFeatures(ladders=True, surfaces=True)), mesh)
    regions = sample_regions(sources, REGIONS_PER_MAP, 3, holdout=False, held_out=())
    walls = 0
    for region in regions:
        assert region.bounds is not None
        for area, row in enumerate(lowcover.cover_boxes(region)):
            box = np.asarray(row)
            if np.isnan(box).any():
                continue
            walls += 1
            x0, y0, x1, y1 = region.bounds[area]
            assert (x0 <= box[0], box[3] <= x1, y0 <= box[1], box[4] <= y1) == (True,) * 4, (region.name, area)
            assert not _touches_link(region, box), (region.name, area)
            # The wall's foot is the lowest ground under it, and the ground can dip between its corners.
            spots = [(x, y) for x in (box[0], box[3]) for y in (box[1], box[4])]
            spots.append(((box[0] + box[3]) / 2, (box[1] + box[4]) / 2))
            feet = [lowcover._ground(region, area, np.array(spot)) for spot in spots]
            assert abs(box[2] - min(feet)) <= GROUND_SLACK, (region.name, area)
    assert walls > 0
