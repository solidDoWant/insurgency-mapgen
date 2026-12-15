"""The fog of each official map against the owner's research table (`docs/design/game-mechanics.md`, Fog and rain)."""

from pathlib import Path

import pytest

from mapgen.sim.fog import read_fog

pytestmark = pytest.mark.corpus

# map: (start, end, max density) of its first controller, and how many controllers and volumes it has.
EXPECTED = {
    "buhriz_coop": (500, 8000, 1.0, 1, 0),
    "contact_coop": (-300, 8000, 0.4, 1, 0),
    "crash_course": (1500, 6500, 1.0, 1, 0),
    "district_coop": (-2000, 12000, 0.5, 1, 0),
    "drycanal_coop": (128, 5500, 1.0, 1, 0),
    "embassy_coop": (-200, 10000, 0.4, 1, 0),
    "hard_rain": (1000, 4000, 0.6, 3, 21),
    "heights_coop": (500, 7500, 1.0, 1, 0),
    "iron_express": (650, 3000, 0.7, 1, 0),
    "market_coop": (4000, 9000, 1.0, 1, 0),
    "ministry_coop": (-256, 22000, 0.4, 1, 0),
    "revolt_coop": (2500, 4800, 0.2, 1, 0),
    "siege_coop": (-300, 8000, 0.4, 1, 0),
    "sinjar_coop": (500, 8000, 1.0, 1, 0),
    "tell_coop": (0, 10975, 1.0, 1, 0),
    "the_sacrifice": (512, 10000, 0.5, 1, 0),
    "verticality_coop": (1500, 10000, 1.0, 1, 0),
}
NO_FOG = ("cs_assault", "karkar_b11")


def test_the_exported_fog_matches_the_research_table(corpus_dir: Path, corpus_maps: list[str]) -> None:
    checked = 0
    for name in corpus_maps:
        controllers, volumes = read_fog(corpus_dir / name / f"{name}.bsp")
        if name in NO_FOG:
            assert (controllers, volumes) == ((), ()), name
        elif name in EXPECTED:
            start, end, density, count, volume_count = EXPECTED[name]
            assert len(controllers) == count, name
            assert (controllers[0].start, controllers[0].end, controllers[0].max_density) == (start, end, density), name
            assert len(volumes) == volume_count, name
        else:
            continue
        checked += 1
    assert checked
