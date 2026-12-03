"""The simulator map of a stock map in the server clone, and the stock nav lookup."""

from __future__ import annotations

from pathlib import Path

import pytest
from srctools.vpk import VPK

from mapgen.build import playtest as pt
from mapgen.build.activities import BuildActivities
from mapgen.sim.map import build_sim_map

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"
NAME = "fixture_checkpoint"


def _clone(root: Path, *, packed_script: bool, nav_name: str = NAME) -> None:
    maps = root / "insurgency" / "maps"
    maps.mkdir(parents=True)
    (maps / f"{NAME}.bsp").write_bytes((FIXTURE / f"{NAME}.bsp").read_bytes())
    (maps / f"{nav_name}.nav").write_bytes((FIXTURE / f"{NAME}.nav").read_bytes())
    script = (FIXTURE / f"{NAME}.txt").read_bytes()
    if packed_script:
        vpk = VPK(root / "insurgency" / "insurgency_misc_dir.vpk", mode="w")
        vpk.add_file(f"maps/{NAME}.txt", script)
        vpk.write_dirfile()
    else:
        (maps / f"{NAME}.txt").write_bytes(script)


def test_a_script_only_inside_a_vpk_builds_the_same_sim_map_as_a_loose_one(tmp_path: Path) -> None:
    _clone(tmp_path / "packed", packed_script=True)
    sim = BuildActivities._build_puppet_sim_map(NAME, tmp_path / "packed")
    assert sim.areas == build_sim_map(FIXTURE / f"{NAME}.bsp").areas
    assert sim.stages == build_sim_map(FIXTURE / f"{NAME}.bsp").stages


def test_a_map_with_no_script_anywhere_fails_with_a_value_error(tmp_path: Path) -> None:
    _clone(tmp_path, packed_script=True)
    (tmp_path / "insurgency" / "insurgency_misc_dir.vpk").unlink()
    with pytest.raises(ValueError, match="cannot read file"):
        BuildActivities._build_puppet_sim_map(NAME, tmp_path)


def test_a_coop_map_uses_the_nav_of_its_base_map(tmp_path: Path) -> None:
    _clone(tmp_path, packed_script=False, nav_name="fixture_checkpoint_base")
    maps = tmp_path / "insurgency" / "maps"
    for suffix in ("bsp", "txt"):
        (maps / f"x_coop.{suffix}").write_bytes((maps / f"{NAME}.{suffix}").read_bytes())
    (maps / "x.nav").write_bytes((maps / "fixture_checkpoint_base.nav").read_bytes())
    assert pt.stock_nav(tmp_path, "x_coop") == maps / "x.nav"
    assert pt.stock_map_present(tmp_path, "x_coop")
    (maps / "x.nav").unlink()
    assert pt.stock_nav(tmp_path, "x_coop") is None
    assert not pt.stock_map_present(tmp_path, "x_coop")
