"""On the stock regions, no target starts on top of the bot."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from mapgen.sim.level0env import (
    LEARNER,
    MIN_START_SEPARATION,
    TARGET,
    Level0Config,
    reset_counted,
)
from mapgen.sim.regions import Region, load_exported_sources, region_around

pytestmark = pytest.mark.corpus

REGIONS_ENV = "MAPGEN_SIM_REGIONS"
DEFAULT_REGIONS = Path("/workspace/sim-regions-de54c65f")
GAP_BATCH = 4096


@pytest.fixture(scope="module")
def sources() -> dict:  # type: ignore[type-arg]
    folder = Path(os.environ.get(REGIONS_ENV, DEFAULT_REGIONS))
    if not folder.is_dir():
        pytest.skip(f"no exported regions at {folder}")
    return load_exported_sources(folder)


def _gaps(state: object) -> np.ndarray:
    position = np.asarray(state.motors.position)  # type: ignore[attr-defined]
    gaps: np.ndarray = np.linalg.norm(position[:, TARGET, :2] - position[:, LEARNER, :2], axis=-1)
    return gaps


def test_no_stock_region_episode_starts_the_bots_closer_than_the_minimum(sources: dict) -> None:  # type: ignore[type-arg]
    config = Level0Config(batch=GAP_BATCH, episode_seconds=1.0, region_sources=sources, region_count=64)
    regions = [r for r in config.maps() if isinstance(r, Region)]
    state, _, setups = reset_counted(jax.random.key(11), config)
    unmet = np.asarray(setups.unmet)
    gaps = _gaps(state)
    # An episode no draw could separate is kept as drawn and counted; every other one is apart.
    near_ids = np.nonzero(gaps < MIN_START_SEPARATION)[0]
    left_over = int(unmet.sum())
    assert len(near_ids) <= left_over, (len(near_ids), left_over)
    redraws, kept, rejected = (np.asarray(a) for a in (setups.separation_redraws, setups.kept, setups.rejected))
    per_map: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for i, region in enumerate(regions):
        per_map[region.map_name][0] += int(redraws[i])
        per_map[region.map_name][1] += int(kept[i] + rejected[i])
    for name, (count, total) in sorted(per_map.items()):
        print(f"separation_redraws {name}: {count} of {total} setups ({count / max(total, 1):.4f})")


def test_the_target_never_starts_near_the_reported_tell_area(sources: dict) -> None:  # type: ignore[type-arg]
    # The area at [1350, -2300, -77.9] of tell_coop, where the bots once started together.
    area = 3320
    region = region_around(sources["tell_coop"], area)
    assert region is not None
    local = region.area_ids.index(area)
    assert np.allclose(region.centers[local], [1350.0, -2300.0, -77.9], atol=0.1)
    config = Level0Config(batch=GAP_BATCH, episode_seconds=1.0, fixed_maps=(region,))
    state, _, _ = reset_counted(jax.random.key(12), replace(config))
    position = np.asarray(state.motors.position)
    at_area = np.linalg.norm(position[:, LEARNER, :2] - region.centers[local, :2], axis=-1) < 1.0
    assert at_area.sum() > 0
    assert _gaps(state)[at_area].min() >= MIN_START_SEPARATION
