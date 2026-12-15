"""The fog of a map in the simulator map file: controllers, volumes and each area's volume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from srctools.bsp import BSP

from mapgen.sim.fog import FogController, FogError, FogVolume, read_fog
from mapgen.sim.map import build_sim_map, read_sim_map, sim_map_document, write_sim_map

FIXTURE = Path(__file__).parents[1] / "fixtures" / "fixture_checkpoint"


def _foggy_bsp(tmp_path: Path, **controller: str) -> Path:
    """`fixture_checkpoint` with one fog controller and its capture zone made a fog volume."""
    bsp = BSP(FIXTURE / "fixture_checkpoint.bsp")
    bsp.ents.create_ent("env_fog_controller", targetname="fog_a", **controller)
    block = next(e for e in bsp.ents.entities if e.get("targetname") == "cap1")
    block["classname"] = "fog_volume"
    block["fogname"] = "fog_a"
    path = tmp_path / "fixture_checkpoint.bsp"
    bsp.save(str(path))
    return path


def test_a_map_without_fog_has_no_controllers_or_volumes() -> None:
    assert read_fog(FIXTURE / "fixture_checkpoint.bsp") == ((), ())


def test_controller_keys_and_volume_bounds_are_read(tmp_path: Path) -> None:
    path = _foggy_bsp(tmp_path, fogstart="-256", fogend="9000.5", fogmaxdensity="0.4")
    controllers, volumes = read_fog(path)
    assert controllers == (FogController("fog_a", -256.0, 9000.5, 0.4),)
    assert volumes == (FogVolume("fog_a", (-64.0, -64.0, 0.0), (64.0, 64.0, 96.0)),)


def test_unset_keys_take_the_entity_defaults(tmp_path: Path) -> None:
    controllers, _ = read_fog(_foggy_bsp(tmp_path))
    assert controllers == (FogController("fog_a", 500.0, 2000.0, 1.0),)


@pytest.mark.parametrize("value", ["abc", "nan", "inf"])
def test_a_key_that_is_not_a_finite_number_is_refused(tmp_path: Path, value: str) -> None:
    with pytest.raises(FogError):
        read_fog(_foggy_bsp(tmp_path, fogend=value))


def _sim_files(tmp_path: Path, bsp: Path, out: str) -> Path:
    sim = build_sim_map(bsp, FIXTURE / "fixture_checkpoint.nav", FIXTURE / "fixture_checkpoint.txt")
    return write_sim_map(sim, tmp_path / out)


def test_the_map_file_holds_the_fog_and_each_area_volume(tmp_path: Path) -> None:
    path = _sim_files(tmp_path, _foggy_bsp(tmp_path, fogstart="100", fogend="4000", fogmaxdensity="0.6"), "fog")
    document = json.loads(path.read_bytes())
    assert document["fog"]["controllers"] == [{"name": "fog_a", "start": 100.0, "end": 4000.0, "max_density": 0.6}]
    (volume,) = document["fog"]["volumes"]
    assert volume["fog_name"] == "fog_a"
    inside = [a["fog_volume"] for a in document["areas"] if -64 <= a["center"][0] <= 64 and -64 <= a["center"][1] <= 64]
    assert inside
    assert all(v == 0 for v in inside)
    assert all(
        a["fog_volume"] is None
        for a in document["areas"]
        if not (-64 <= a["center"][0] <= 64 and -64 <= a["center"][1] <= 64)
    )
    again = read_sim_map(path)
    assert again.fog_controllers == (FogController("fog_a", 100.0, 4000.0, 0.6),)
    assert again.fog_volumes[0].maxs == (64.0, 64.0, 96.0)
    assert [a.fog_volume for a in again.areas] == [a["fog_volume"] for a in document["areas"]]


def test_a_map_without_fog_writes_an_empty_fog_block(tmp_path: Path) -> None:
    path = _sim_files(tmp_path, FIXTURE / "fixture_checkpoint.bsp", "plain")
    document = json.loads(path.read_bytes())
    assert document["fog"] == {"controllers": [], "volumes": []}
    assert all(a["fog_volume"] is None for a in document["areas"])


def test_the_fog_export_is_byte_identical_across_two_runs(tmp_path: Path) -> None:
    bsp = _foggy_bsp(tmp_path, fogend="4000")
    first = _sim_files(tmp_path, bsp, "a")
    second = _sim_files(tmp_path, bsp, "b")
    assert first.read_bytes() == second.read_bytes()
    assert sim_map_document(read_sim_map(first))["fog"] == json.loads(first.read_bytes())["fog"]
