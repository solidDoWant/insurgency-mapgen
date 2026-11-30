"""The sight analyzers count static props as solid when the corpus holds their physics models."""

import shutil
from pathlib import Path

import pytest
from srctools.bsp import BSP, StaticProp, StaticPropVersion
from srctools.math import Angle, Vec

from mapgen.analyze import analyze, registered
from mapgen.model.nav import load_nav
from tests.geometry.test_phy import CUBE_TRIANGLES, ivp_cube, phy_bytes

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
MAP = "fixture_checkpoint"
# Taller than an eye and wide enough to hide one standing at its centre.
CRATE = phy_bytes([(ivp_cube((-40, -40, 0), (40, 40, 200)), CUBE_TRIANGLES)])


def corpus_with_crates(root: Path, *, models: bool) -> Path:
    """The checkpoint fixture with a large crate standing on every nav area,
    and the crate's physics model under ``models/`` when ``models`` is set."""
    (root / MAP).mkdir(parents=True)
    for suffix in ("nav", "txt"):
        shutil.copy(FIXTURE / f"{MAP}.{suffix}", root / MAP / f"{MAP}.{suffix}")
    nav = load_nav(FIXTURE / f"{MAP}.nav")
    bsp = BSP(FIXTURE / f"{MAP}.bsp")
    bsp.props = [
        StaticProp(
            "models/props/crate.mdl",
            Vec((area.north_west[0] + area.south_east[0]) / 2, (area.north_west[1] + area.south_east[1]) / 2, 0),
            Angle(0, 0, 0),
            solidity=6,
        )
        for area in nav.areas
    ]
    bsp.static_prop_version = StaticPropVersion.V10
    bsp.save(str(root / MAP / f"{MAP}.bsp"))
    if models:
        (root / "models" / "props").mkdir(parents=True)
        (root / "models" / "props" / "crate.phy").write_bytes(CRATE)
    return root


@pytest.mark.parametrize("name", ["exposure", "objective-profile", "sightlines", "spawn_safety"])
def test_sight_analyzers_see_props_only_with_their_physics_models(tmp_path: Path, name: str) -> None:
    analyzer = registered()[name]
    without = analyze(analyzer, corpus_with_crates(tmp_path / "without", models=False), MAP)
    with_props = analyze(analyzer, corpus_with_crates(tmp_path / "with", models=True), MAP)
    assert without["inputs"] == with_props["inputs"]
    assert without["results"] != with_props["results"]
